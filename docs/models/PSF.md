# Point-Spread Functions

The point-spread function belongs to the observation, not to the galaxy: it
maps the intrinsic light to the blurred light the detector records. Each PSF
declares whether its kernel already contains the response of a detector
pixel, and that declaration decides how a model is rendered with it.
`psf.type` selects one of two PSFs. Every kernel must be finite and
non-negative, with a positive sum and an odd number of pixels on each side,
so that it has a central pixel: the convolution and the placement of a
point source refuse any other kernel rather than repair it. A valid kernel
given through the Python API is scaled to unit sum.

## Gaussian PSF (`gaussian`)

**Definition.** A circular Gaussian before the detector,

$$
P(r) \propto \exp\left(-\frac{r^2}{2\sigma^2}\right),
\qquad
\sigma = \frac{\mathrm{FWHM}}{2\sqrt{2\ln 2}} = \frac{\mathrm{FWHM}}{2.3548},
$$

seen through square pixels: a pixel records the integral of $P$ over its
area, the effective PSF. Along each axis that integral is a difference of
error functions, so every kernel of this PSF is exact: the effective PSF at
integer offsets on a kernel of 25 x 25 px, normalized to unit sum, and at
any sub-pixel offset.

| Key | Meaning | Units |
| --- | --- | --- |
| `psf.gaussian.fwhm` | full width at half maximum of the Gaussian before the pixel | pixels |

A star in the image is broader than this Gaussian: the pixel adds 1/12
px² to its variance along each axis, and its FWHM is larger by 3.8 percent
at 2.5 px and by 10.7 percent at 1.5 px. A FWHM measured on the stars of the
image, or read from a seeing keyword, already includes the pixel: give
$\sqrt{\mathrm{FWHM}_\star^2 - 0.462}$ px, the Gaussian of the same second
moment, which is within 0.01 px of the exact value from 2 px up.
`baymorph config --psf gaussian` makes this conversion when it reads the FWHM
from the header, refuses a header FWHM of at most 0.68 px, which cannot include
the pixel, and states both values in a comment above the `psf` section of the
file it writes, or, with `--advise`, among the warnings of the proposal.

![The 25 by 25 pixel Gaussian kernel as an image, and its pixel values against radius with the Gaussian before the pixel and the half maximum](figures/gaussian_psf-light.png#gh-light-mode-only)
![The 25 by 25 pixel Gaussian kernel as an image, and its pixel values against radius with the Gaussian before the pixel and the half maximum](figures/gaussian_psf-dark.png#gh-dark-mode-only)

*A Gaussian PSF of 3 px FWHM: the kernel, the Gaussian integrated over each pixel, and its pixel values, normalized to the peak, against the Gaussian before the pixel, which they exceed slightly in the wings.*

**Rendering.** Since its kernels contain the pixel response, a model follows
the effective-PSF rendering of the empirical PSF below, with the sub-pixel
kernels computed exactly instead of measured. A point source is the
effective PSF at its exact sub-pixel position, on a 25 x 25 px kernel
normalized to unit sum, so a point source and a very compact component are
drawn alike. The axis ratio of every Sérsic-type component is at least 0.25,
as under an empirical PSF. On synthetic images this rendering agrees with an
exact rendering of the Gaussian and the pixel within $10^{-4}$ of the peak
for Gaussian profiles at a FWHM of 2 to 6 px; below 2 px the error grows, to
$2.6 \times 10^{-4}$ at 1.5 px and $1.5 \times 10^{-3}$ at 1.2 px. In earlier
versions the Gaussian was sampled at
the pixel centres, which left out the pixel for unresolved light and drew a
centred point source 7.6 percent too peaked at 2.5 px FWHM.

**Use and limits.** It suits simulations and images whose PSF is known to be
Gaussian. It is circular and constant across the image, and the pixel is a
perfect square with no charge diffusion between pixels. Its rendering is
tested from 2 to 6 px FWHM, where it agrees with an exact rendering within
$1.8 \times 10^{-3}$ of the peak for Sérsic profiles of index up to 6 and an
effective radius of at least 1 px, and configuration validation warns, without
refusing, outside that range. Below 2 px the error grows, on the same
profiles to $2.3 \times 10^{-3}$ of the peak at 1.5 px and
$3.3 \times 10^{-3}$ at 1 px, where flattened extended discs reach
$2.4 \times 10^{-3}$ too. Above 6 px the part of the Gaussian that the 25 px
kernel leaves out grows, from $1.9 \times 10^{-6}$ of its flux at 6 px to
$5.2 \times 10^{-5}$ at 7 px and $4.7 \times 10^{-4}$ at 8 px, and, since
the kernel is normalized, the core of a profile is drawn too high by about
the same fraction of its peak. It is not a substitute for an empirical PSF of
a real image.

**Python.** `baymorph.GaussianPSF(fwhm)`.

## Empirical PSF (`empirical`)

**Definition.** A kernel built from the stars of the image. Because it is
made of detector pixels, it samples the *effective* PSF, the optical PSF
convolved with the pixel response, as defined by
[Anderson & King (2000)][anderson-king2000]; the builder below is that of
BayMorph, not theirs. The product holds
the native kernel and the effective PSF at the eleven sub-pixel phases of
each axis; every phase is non-negative with unit sum, and the zero phase
equals the native kernel.

**Construction.** `select_psf_candidates()` selects isolated, round stars
whose area and peak lie within declared limits and, by default, keeps those
that form the stellar sequence of their sizes
(`psf.empirical.candidate_selection`); `build_psf()` then:

1. fits each kernel pixel as a weighted quadratic in the sub-pixel phase of
   the stars, with no interpolation;
2. measures the sky of each star in a ring between `sky_inner_radius` and
   `sky_outer_radius`, 80 and 160 px by default, with the other detected
   sources masked after growing them by `mask_growth_pixels`, 5 px;
3. continues the kernel beyond the stars' common footprint with their
   measured azimuthal profile, out to `support_half_size`, 64 px, so that
   the default kernel is 129 x 129 px.

**Rendering.** Since the kernel already contains the pixel response, a model
follows the effective-PSF rendering. A smooth window, one minus a
cumulative normal centred at 7 px with a width of 1 px and set to zero
beyond 14 px, splits the profile about each component centre. Within it the
profile is integrated over cells eleven times finer and convolved with the
sub-pixel kernels; outside it, it is sampled at pixel centres and convolved
with the native kernel. A point source is placed by interpolating between
the sub-pixel kernels. An empirical PSF without sub-pixel kernels, such as
one built by an earlier version of BayMorph, is rejected: build it again.

![Left: the window weight w and its complement 1 minus w against the distance from the component centre, crossing at 7 pixels and cut at 14 pixels. Right: the window as a map, with circles at 7 and 14 pixels](figures/effective_psf_window-light.png#gh-light-mode-only)
![Left: the window weight w and its complement 1 minus w against the distance from the component centre, crossing at 7 pixels and cut at 14 pixels. Right: the window as a map, with circles at 7 and 14 pixels](figures/effective_psf_window-dark.png#gh-dark-mode-only)

*The split of the effective-PSF rendering: the weight w goes to cells eleven times finer convolved with the sub-pixel kernels, and 1 − w to samples at pixel centres convolved with the native kernel. The two halves cross at 7 px and the window is cut at 14 px.*

**Validation.** On synthetic star fields of known PSF, the builder keeps the
bias of `n` and `re` within 1 percent, and the rendering recovers every
parameter of simulated galaxies within 0.09 standard deviations.
The validated domain is a circular PSF constant across the field, with a
Moffat core ([Moffat 1969][moffat1969]) of 2.2 to 3.5 px FWHM with or
without a halo, stars at least 50 px apart, no light beyond 64 px, and
profiles with an effective radius of
at least 1 px and an index up to 6. The extended wings leave a
field-to-field uncertainty of about 1 percent in `re`, which a fit with one
kernel cannot average away and must state as a systematic uncertainty.

**Limits.** One kernel describes the whole image; a PSF that varies across
the field is not modelled. Real PSFs may extend further than 64 px, and real
fields are more crowded than the validated ones.

**Python.** `baymorph.EmpiricalPSF(kernel_array, subpixel_kernels=...)`.

## References

- [Anderson J., King I. R., 2000, PASP, 112, 1360][anderson-king2000]: the effective PSF.
- [Moffat A. F. J., 1969, A&A, 3, 455][moffat1969]: the Moffat profile of the validated domain.

[anderson-king2000]: https://ui.adsabs.harvard.edu/abs/2000PASP..112.1360A/abstract
[moffat1969]: https://ui.adsabs.harvard.edu/abs/1969A%26A.....3..455M/abstract
