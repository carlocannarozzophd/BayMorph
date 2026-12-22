# Point-Spread Function

The point-spread function (PSF) describes how the telescope, the
atmosphere and the detector blur a point of light. BayMorph convolves every
model with it before comparing the model with the image, so the PSF must
describe your image well: an error in the PSF becomes an error in the size
and concentration of the galaxy.

=== "Empirical (default)"

    ```yaml
    psf:
      type: empirical
    ```

    Built from isolated stars of the same image. This is the choice for a
    real image.

=== "Gaussian"

    ```yaml
    psf:
      type: gaussian
      gaussian:
        fwhm: 2.5        # pixels
    ```

    An analytic Gaussian, the PSF before the pixel: BayMorph integrates it
    over the pixels, so a star in the image is a little broader than
    `fwhm`. A FWHM measured on stars already includes the pixel; give
    `sqrt(fwhm**2 - 0.462)`. Useful for simulations and quick tests; a real
    PSF has wings that a Gaussian does not have. A point source, as in
    `sersic_point_source`, and the extended components are drawn through
    the same pixel-integrated Gaussian.

## Building an empirical PSF

```python
runner = BayMorphRunner("configs/galaxy.yaml")
runner.prepare_image()

candidates = runner.select_psf_candidates()
psf = runner.build_psf()
```

**Selecting the stars.** `select_psf_candidates()` keeps up to 30 sources
that look like isolated stars: compact, round, away from the image edges
and from other sources, with a peak between `min_peak` and `max_peak`, so
that saturated stars are left out. Each candidate is a `PSFCandidate`
record with its position, peak, flux and shape:

```python
len(candidates)              # 30
candidates[0].x, candidates[0].y, candidates[0].max_value
```

**Screening the stars.** Shape alone does not tell a star from a compact
galaxy, a cosmic ray or a hot pixel, and the check of the kernel's centroid
does not see them either. So every candidate that passes the shape cuts is
measured on its own stamp: its size, the second moment of its light within
a Gaussian window matched to it, which does not grow with its brightness,
and the shape of its profile. The stars are the smallest group of six or
more candidates of one size, within 5 per cent, provided that the group is
narrow and stands out from the sizes next to it. Sharper sources (cosmic
rays, hot pixels), larger ones (galaxies) and sources unlike the group are
rejected, and the next candidates take their places. Without such a group,
or with two, the selection stops, saves no candidate, and says why and what
can help; the error holds the measurement and verdict of every candidate
(`error.record` in Python), and `baymorph` prints an account of them.

**Building the kernel.** `build_psf()` combines the candidates whose peak
is at least 30 times the noise into one kernel of 129 x 129 pixels,
normalized to unit sum. The stars fall at different
positions within their pixels, and BayMorph uses this to describe the PSF
on a grid eleven times finer than the pixels, which the fit needs for
compact galaxies. The sky around each star is measured in a ring 80 to 160
pixels from it, and the faint wings of the PSF are continued to the edge of
the kernel from the profile of the stars. Each star is cut on a window as
large as the smallest cutout of the stars, about the pixel nearest its
centre as measured in its own cutout; the window may reach one pixel beyond
that cutout. A star that still cannot be cut, for example because its window
leaves the image, is left out: `psf/psf_metadata.json` lists it under
`dropped_stars` with the reason, and a warning names it.

```python
psf.shape          # (129, 129)
psf.sum()          # 1.0

from baymorph.plotting import plot_log_image

fig, ax = plot_log_image(psf, title="Empirical PSF", show=True)
```

A kernel that is not finite, non-negative, normalized and centred is
rejected, never repaired. So is a kernel with an even side, which has no
central pixel: the kernels that a configuration builds are odd, and a
kernel given through the Python API, to the convolution, to a PSF effect or
to the placement of a point source, must be odd too.

## The settings to check

| Setting | Default | Check |
| --- | --- | --- |
| `psf.empirical.candidate_selection.max_peak` | 80000 | Set it below the saturation level of your image, in image units: the default is not scaled to it. |
| `psf.empirical.candidate_selection.min_peak` | 20 | Not scaled to your image either; the Advisor proposes 30 times the noise sigma of the image. |
| `psf.empirical.candidate_selection.min_peak_snr` | 30 | Lower it only if the image has too few bright stars. |
| `psf.empirical.candidate_selection.galaxy_exclusion_box` | none | A box where candidates are refused, for example around a large galaxy. |
| `psf.empirical.candidate_selection.point_source_screen` | `size_sequence_v1` | `none` selects the stars by shape only, as earlier releases did. |
| `psf.empirical.construction.sky_inner_radius`, `sky_outer_radius` | 80, 160 | The ring where the sky of each star is measured, in pixels. |

Every option is in the [Configuration reference](../reference/CONFIGURATION.md#psf).

## Files

`select_psf_candidates()` writes the selected stars in
`psf/psf_candidates.json`, with their provenance in
`psf/psf_candidates_provenance.json`, and the screen of the stars in
`psf/psf_candidate_screen.json`. `build_psf()` writes `psf/psf.fits`,
`psf/psf_metadata.json` and two diagnostic figures in `psf/diagnostics/`:
the stamps of the stars and the profile of the kernel. Drawing them needs
LaTeX unless `BAYMORPH_USETEX=0` is set (see
[The BayMorph style](PLOTTING.md#the-baymorph-style)).

## Limits

- One kernel describes the whole image: a PSF that changes across the field
  is not modelled.
- A fit run from a configuration does not check the half-maximum width of the
  empirical PSF against the range in which the rendering of BayMorph was
  validated, 2.50 to 3.61 pixels. This width is the diameter of the circle with
  the area of the region where the effective PSF lies above half its peak; the
  two widths in `psf_metadata.json` are measured in other ways. The PSF stage of
  the new preparation checks the half-maximum width, and stops outside the range
  unless the limit is declared (`accept_outside_domain`).
- A Gaussian PSF whose FWHM lies outside 2 to 6 pixels only raises a warning.
- The screen needs at least six stars with a peak signal-to-noise of 30,
  and they must stand out from the sources just larger than them. Barely
  resolved galaxies, 5 to 16 per cent larger than the stars, stop it in
  most synthetic fields once they number half as many as the stars: with
  3 of them next to the stars the group needs 11 stars, with 4 it needs 12,
  and the message of the stop gives the count. Expect stops in deep fields,
  where such galaxies are many.
- It stops when the size of the PSF varies across the region searched by
  more than about ±4 per cent, and when sources smaller than the stars but
  above the floor of 0.6 pixels in size, such as cosmic rays smoothed by
  resampling, lie below them: six or more of one size, or more than two in
  all, or more than a fifth as many as the stars when that is more.
- On a PSF sampled with little more than two pixels per FWHM and not
  resampled, the profile of a bright star changes with its position within
  a pixel, and the screen can stop although every candidate is a star.
- Galaxies a few per cent larger than the PSF can be kept, at a low weight.
- Without stars, a crowd of barely resolved galaxies of nearly one size can
  be taken for them. In synthetic fields with at most three stars among 60
  compact galaxies whose median size is 3 to 10 per cent above that of the
  PSF, the screen returned a list in 25 of 48, with kernels up to 11.5 per
  cent too broad, and every one of them passed the check of the kernel's
  centroid. Check the size and the scatter of the stellar sequence that the
  Advisor reports: in those fields, sequences of stars of one PSF scattered
  by at most 0.010 in `ln s`, crowds of galaxies by 0.016 or more.
- The screen keeps galaxies out of the kernel; it does not make the check
  of the kernel's centroid pass. With few stars, one of which dominates,
  or with a PSF whose light is not symmetric about its peak, such as a JWST
  PSF, the kernel can fail that check although every star is a point
  source.
- Light beyond 64 pixels from the centre of a star is not in the kernel.
- The kernel was validated on fields with stars at least 50 pixels apart;
  a crowded field may need a stricter selection.

The [Point-Spread Functions](../models/PSF.md) page describes both PSF
models and how a galaxy is rendered with them.
