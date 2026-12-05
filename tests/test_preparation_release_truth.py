"""The release and the target sources on synthetic bodies, over many seeds.

These tests check the release of the stage, with its detection made on the
same image in one pass, as the stage makes it, against known answers that
only many noise realizations give:

- on smooth bodies without any contaminant, the target sources and the kept
  segments that the release leaves on the body number no more than the false
  segments that the same detection finds on pure sky over the same area;
- on a noise-free body with sky noise, centring the annuli up to 6 px off, or
  their axis ratio off by 0.05, adds no more target sources than the scatter
  of the count with centred annuli allows;
- on the n = 4 body, compact sources at a peak S/N of 20 in the smoothed image
  are found as target sources when the detection leaves them inside the
  target segment, the release masks them all, and no target source has a
  pixel inside the inner radius.

Each image is synthetic, made in the test from explicit seeds; the bodies are
convolved with a Gaussian PSF of FWHM 2.5 px, and their peak pixel has an S/N
of 500 for a sky scale of 1 and the variance 1 + m / 100 of a gain of 100. The
release is the one of the stage: the level of its first pass leaves out the
other detections, its second pass keeps the first ellipse, its far sky is
measured beyond the last complete annulus as the cutout stage measures it, and
the FWHM of the PSF comes from the header. The tests print what they measure
beyond their assertions; they run for several minutes, so the fast gate leaves
them out.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import time

import numpy as np
import pytest
from scipy import ndimage
from scipy.special import gammaincinv

import baymorph.preparation.contaminants as contaminants_module
from baymorph.preparation.contaminants import (
    OTHER_DETECTIONS,
    light_level,
    release_segments,
    segments_above_level,
)
from baymorph.preparation.cutout import DEBLEND_CONTRAST as STAGE_CONTRAST
from baymorph.preparation.detection import SMOOTHING_SIGMA, detect
from baymorph.preparation.profile import (
    SECTOR_HALF_SHARE,
    Ellipse,
    complete_radius,
    grown,
    reference_sky,
)
from baymorph.preparation.target import select_target_segment

FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
PSF_FWHM = 2.5
GAIN = 100.0
PEAK_SNR = 500.0
SEEDS = tuple(range(1000, 1020))
"""The seeds of the noise of the bodies, one image per seed."""

SKY_SEEDS = tuple(range(2000, 2020))
"""The seeds of the pure sky that counts the false segments of the detection."""

GROWTH = 20.0
"""The growth of the masks of the kept segments in the cutout stage (AD-051);
the target sources grow by their own ``growth``, two widths of a point source
in the smoothed image."""

RECURRENCE_PIXELS = 3.0
"""Two false sources closer than this, in pixels, are the same source."""

SMOOTHED_SKY = 1.0 / (4.0 * math.sqrt(math.pi))
"""The scale of white noise of unit scale smoothed by the kernel of the
detection, 1 / (2 sqrt(pi) SMOOTHING_SIGMA) = 0.1410."""


# --- The scenes -----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Component:
    """A Sérsic component of a body, of a share of its flux."""

    share: float
    n: float
    r_e: float
    q: float
    theta: float


BODIES = {
    "n = 4, q = 0.8": (Component(1.0, 4.0, 40.0, 0.8, 0.3),),
    "n = 4, q = 0.2": (Component(1.0, 4.0, 40.0, 0.2, 0.3),),
    "n = 1, q = 0.8": (Component(1.0, 1.0, 40.0, 0.8, 0.3),),
    # A bulge of B/T = 0.4 and a thin disc, at a position angle of 0.5 rad.
    "S0": (
        Component(0.4, 4.0, 8.0, 0.9, 0.5),
        Component(0.6, 1.0, 45.0, 0.3, 0.5),
    ),
    # A bulge of B/T = 0.2 and q = 0.8 and an edge-on disc, at 0.5 rad.
    "edge-on": (
        Component(0.2, 2.0, 6.0, 0.8, 0.5),
        Component(0.8, 1.0, 40.0, 0.15, 0.5),
    ),
}
"""The smooth bodies: R_e in pixels and position angles in radians."""


def _peak_for_snr(snr: float) -> float:
    """Return the value of a pixel of S/N ``snr`` for the variance 1 + m / GAIN."""
    k = snr**2 / GAIN

    return 0.5 * (k + math.sqrt(k**2 + 4.0 * snr**2))


def _sersic(side, centre, component, over=3):
    """Return a Sérsic profile of unit flux, averaged over 3 x 3 points a pixel."""
    rows, columns = np.indices((side * over, side * over), dtype=float)
    x = (columns + 0.5) / over - 0.5 - centre
    y = (rows + 0.5) / over - 0.5 - centre
    cosine, sine = math.cos(component.theta), math.sin(component.theta)
    along = x * cosine + y * sine
    across = (-x * sine + y * cosine) / component.q
    b = gammaincinv(2.0 * component.n, 0.5)
    radius = np.hypot(along, across) / component.r_e
    light = np.exp(-b * (radius ** (1.0 / component.n) - 1.0))
    light = light.reshape(side, over, side, over).mean(axis=(1, 3))

    return light / light.sum()


def _model(components, side):
    """Return a body at the centre of a square image, convolved with the PSF,
    its peak pixel at an S/N of PEAK_SNR."""
    centre = (side - 1) / 2.0
    light = sum(
        component.share * _sersic(side, centre, component) for component in components
    )
    model = ndimage.gaussian_filter(light, PSF_FWHM / FWHM_PER_SIGMA)

    return model * (_peak_for_snr(PEAK_SNR) / model.max())


def _body(name, smallest):
    """Return the model of a body on a side of at least ``smallest`` pixels and
    at least 2 r + 100, r the largest distance from the centre of a pixel of
    its 1 s isophote, so that the isophote fits with 50 px on each side."""
    side = smallest

    while True:
        model = _model(BODIES[name], side)
        centre = (side - 1) / 2.0
        rows, columns = np.nonzero(model >= 1.0)
        reach = float(np.max(np.hypot(columns - centre, rows - centre)))
        needed = int(math.ceil(2.0 * reach + 100.0)) | 1

        if needed <= side:
            return model

        side = needed


def _ellipse_of(component, side):
    """Return the ellipse of a component about the centre of the image."""
    centre = (side - 1) / 2.0

    return Ellipse(x0=centre, y0=centre, q=component.q, theta=component.theta)


def _noisy(model, seed, photons=True):
    """Return a model with the noise of the sky, of unit scale, and with
    ``photons`` that of its own light for a gain of GAIN."""
    variance = 1.0 + (np.clip(model, 0.0, None) / GAIN if photons else 0.0)
    noise = np.random.default_rng(seed).standard_normal(model.shape)

    return model + np.sqrt(variance) * noise


def _detection(image, contrast=STAGE_CONTRAST):
    """Return the detection of an image and the label of its target segment,
    at the centre of the image."""
    detection = detect(image, contrast=contrast)
    centre = (image.shape[1] - 1) / 2.0, (image.shape[0] - 1) / 2.0
    label = select_target_segment(
        detection.labels, centre, parents=detection.parents, flux=detection.smoothed
    ).label

    return detection, label


def _release(detection, label, image, x0, y0):
    """Return the release of the stage, with the far sky of the cutout stage:
    the plane of the pixels beyond the last complete annulus of each ellipse,
    outside every segment grown by GROWTH and the excluded pixels."""
    masked = grown(detection.labels > 0, GROWTH) | detection.excluded
    shape = image.shape

    def far_sky(ellipse):
        return reference_sky(
            image,
            masked,
            ellipse,
            radius=complete_radius(shape, ellipse),
            half_share=SECTOR_HALF_SHARE,
        )

    return release_segments(
        detection,
        label,
        image,
        x0=x0,
        y0=y0,
        passes=2,
        level_masks=OTHER_DETECTIONS,
        far_sky=far_sky,
        keep_first_ellipse=True,
        psf_fwhm=PSF_FWHM,
    )


@functools.lru_cache(maxsize=len(SKY_SEEDS))
def _sky_labels(side, seed):
    """Return the segments that the detection finds on pure sky of unit scale
    on a square image, once for every body of that side."""
    return detect(np.random.default_rng(seed).standard_normal((side, side))).labels


def _distance(shape, x0, y0):
    rows, columns = np.indices(shape, dtype=float)

    return np.hypot(columns - x0, rows - y0)


def _growth_stays_beyond_r_in(release):
    """Return whether the mask of the target sources enters r_in only with
    their own pixels: a source is masked whole, its growth only beyond r_in."""
    found = release.target_sources
    inside = _distance(found.pixels.shape, found.x0, found.y0) < found.r_in

    return not np.any(found.mask(found.growth) & inside & ~found.pixels)


def _taken_on(found, region):
    """Return the peaks of the target sources whose pixels, the part of the
    taken pixels connected to the peak, reach a region."""
    parts, _ = ndimage.label(found.pixels, structure=np.ones((3, 3), dtype=bool))
    peaks = []

    for group in found.groups:
        if not group["taken"]:
            continue

        part = parts[group["y"], group["x"]]

        if part and np.any(region[parts == part]):
            peaks.append((float(group["x"]), float(group["y"])))

    return peaks


def _segments_on(labels, numbers, region, smoothed):
    """Return the brightest pixel of each segment of ``numbers`` with a pixel
    in a region."""
    peaks = []

    for number in numbers:
        segment = labels == number

        if np.any(segment & region):
            flat = int(np.argmax(np.where(segment, smoothed, -np.inf)))
            row, column = np.unravel_index(flat, labels.shape)
            peaks.append((float(column), float(row)))

    return peaks


def _most_seeds_at_one_place(positions):
    """Return the largest number of seeds with a false source within
    RECURRENCE_PIXELS of one of them; ``positions`` holds one list per seed."""
    most = 0

    for seed, places in enumerate(positions):
        for x, y in places:
            seeds = {
                other
                for other, others in enumerate(positions)
                if any(
                    math.hypot(x - u, y - v) <= RECURRENCE_PIXELS for u, v in others
                )
            }
            most = max(most, len(seeds))

    return most


# --- Smooth bodies --------------------------------------------------------------------


@pytest.mark.parametrize("name", list(BODIES))
def test_a_smooth_body_gets_no_more_false_sources_than_the_sky(name) -> None:
    # The count on the body: the target sources and the kept segments with a
    # pixel inside the 1 s isophote, pooled over the seeds. The count on the
    # sky: the segments of the same detection on pure sky of unit scale, of
    # the same side, with a pixel inside the same isophote, pooled over as
    # many seeds; every such segment is false, and the release keeps it,
    # since far from a target the test is the detection itself.
    start = time.perf_counter()
    model = _body(name, 801)
    side = model.shape[0]
    centre = (side - 1) / 2.0
    region = model >= 1.0
    counts, positions, shares, fluxes, without = [], [], [], [], []

    for seed in SEEDS:
        image = _noisy(model, seed)
        detection, label = _detection(image)
        release = _release(detection, label, image, centre, centre)
        found = release.target_sources
        peaks = _taken_on(found, region)
        peaks += _segments_on(
            detection.labels, release.kept, region, detection.smoothed
        )
        counts.append(len(peaks))
        positions.append(peaks)
        masks = found.mask(found.growth) | grown(
            release.kept_segments(detection.labels), GROWTH
        )
        shares.append(np.count_nonzero(masks & region) / np.count_nonzero(region))
        fluxes.append(model[masks].sum() / model.sum())

        assert _growth_stays_beyond_r_in(release)

        # The detection without the local excess: the same level as the last
        # pass, the kept segments and the target sources with the excess of
        # the detection threshold at every pixel.
        level = light_level(
            detection.smoothed,
            release.ellipse,
            release.level_mask,
            sky=release.sky_plane,
            sky_radius=release.sky_radius,
        )
        labels = detection.labels
        others = np.unique(labels[(labels > 0) & (labels != label)])
        holds, _ = segments_above_level(
            detection.smoothed,
            labels,
            others,
            level=level,
            excess=detection.threshold,
            n_pixels=release.n_pixels,
        )
        scalar = contaminants_module._target_sources(
            detection.smoothed,
            level,
            np.full(labels.shape, detection.threshold),
            labels == label,
            detection.excluded,
            x0=centre,
            y0=centre,
            n_pixels=release.n_pixels,
            psf_fwhm=PSF_FWHM,
        )
        without.append(
            len(_taken_on(scalar, region))
            + len(_segments_on(labels, others[holds], region, detection.smoothed))
        )

    sky = 0

    for seed in SKY_SEEDS:
        labels = _sky_labels(side, seed)
        sky += len(np.unique(labels[(labels > 0) & region]))

    pooled = sum(counts)
    bound = sky + 3.0 * math.sqrt(sky)
    recurring = _most_seeds_at_one_place(positions)
    print(
        f"\n{name}: side {side} px, 1 s isophote {np.count_nonzero(region)} px; "
        f"false sources pooled {pooled} (per seed {counts}), sky {sky}, bound "
        f"{bound:.1f}; most seeds at one place {recurring}; body under the grown "
        f"masks: pixels mean {np.mean(shares):.4f} max {np.max(shares):.4f}, flux "
        f"mean {np.mean(fluxes):.4f} max {np.max(fluxes):.4f}; without the local "
        f"excess, pooled {sum(without)} ({np.mean(without):.2f} per seed); "
        f"{time.perf_counter() - start:.0f} s"
    )

    assert pooled <= bound
    assert recurring <= 2


# --- Centring and axis-ratio errors ---------------------------------------------------


def test_annuli_off_centre_or_off_in_axis_ratio_add_no_target_sources(
    monkeypatch,
) -> None:
    # The n = 4 body without noise, plus the noise of the sky alone, on 513 x
    # 513 pixels; one detection per seed for every variant. The annuli are
    # centred, or moved along x by 0.5, 3 or 6 px, or their axis ratio, as
    # the release measures it, is raised by 0.05.
    start = time.perf_counter()
    model = _model(BODIES["n = 4, q = 0.8"], 513)
    centre = (model.shape[0] - 1) / 2.0
    measure = contaminants_module.ellipse_of_segment

    def off_in_axis_ratio(*arguments, **keywords):
        ellipse = measure(*arguments, **keywords)

        return dataclasses.replace(ellipse, q=min(ellipse.q + 0.05, 1.0))

    variants = ("centred", "0.5 px off", "3 px off", "6 px off", "q off by 0.05")
    counts = {variant: [] for variant in variants}
    positions = {variant: [] for variant in variants}

    for seed in SEEDS:
        image = _noisy(model, seed, photons=False)
        detection, label = _detection(image)

        for variant in variants:
            offset = float(variant.split()[0]) if "px off" in variant else 0.0

            with monkeypatch.context() as patch:
                if variant == "q off by 0.05":
                    patch.setattr(
                        contaminants_module, "ellipse_of_segment", off_in_axis_ratio
                    )

                release = _release(detection, label, image, centre + offset, centre)

            peaks = [
                (float(group["x"]), float(group["y"]))
                for group in release.target_sources.groups
                if group["taken"]
            ]
            counts[variant].append(len(peaks))
            positions[variant].append(peaks)

            assert _growth_stays_beyond_r_in(release)

    centred = sum(counts["centred"])
    bound = centred + 3.0 * math.sqrt(centred + 1.0)
    print(f"\ncentred target sources pooled {centred}, bound {bound:.1f}")

    for variant in variants:
        print(
            f"{variant}: pooled {sum(counts[variant])} (per seed {counts[variant]}), "
            f"most seeds at one place {_most_seeds_at_one_place(positions[variant])}"
        )

    print(f"{time.perf_counter() - start:.0f} s")

    for variant in variants:
        assert sum(counts[variant]) <= bound, variant
        assert _most_seeds_at_one_place(positions[variant]) <= 2, variant


# --- Compact sources on the body ------------------------------------------------------

SOURCE_SIGMA = 1.7
"""The width of the injected Gaussian sources, in pixels."""

NO_DEBLENDING = 1.0
"""The deblending contrast that splits nothing, so that a source on the body
stays inside the target segment, where only the target sources can find it,
unless the detection finds it apart from the body."""


def _placements(model, component):
    """Return r_in of the noise-free body, the 1 s isophote along the major
    axis, and five radii between 1.5 r_in and that isophote that split the
    area between them into five equal parts, at the middle of each part."""
    side = model.shape[0]
    centre = (side - 1) / 2.0
    smoothed = ndimage.gaussian_filter(model, SMOOTHING_SIGMA)
    row = column = int(round(centre))
    regions, _ = ndimage.label(
        smoothed > 0.5 * smoothed[row, column], structure=np.ones((3, 3), dtype=bool)
    )
    area = np.count_nonzero(regions == regions[row, column])
    w_image = 2.0 * math.sqrt(area / math.pi)
    w_header = math.hypot(PSF_FWHM, FWHM_PER_SIGMA * SMOOTHING_SIGMA)
    r_in = 3.0 * max(w_header, w_image)
    radius, _ = _ellipse_of(component, side).coordinates(model.shape)
    isophote = float(radius[model >= 1.0].max())
    inner = 1.5 * r_in
    parts = (np.arange(5) + 0.5) / 5.0
    radii = np.sqrt(inner**2 + parts * (isophote**2 - inner**2))

    return r_in, isophote, radii


def _place_of(detection, label, release, row, column, hit):
    """Return where the release puts a source whose centre is in the pixel
    (row, column): among the target sources, in the target segment without
    being taken, in another segment that the release keeps or frees, or in no
    segment."""
    if hit:
        return "target sources"

    number = detection.labels[row, column]

    if number == label:
        return "target segment, not taken"

    if number in release.kept:
        return "kept segments"

    return "freed segments" if number > 0 else "no segment"


def _completeness(name, component, smallest, *, contrast, levels):
    """Return, for each peak S/N of ``levels``, the radius of each source,
    whether it was found as a target source and where the release puts it
    (:func:`_place_of`), and whether the release masks it (as a target
    source or inside a kept segment), on a body, 20 seeds x 5 radii, with the
    deblending ``contrast``; print the completeness by radius and where the
    release puts the sources."""
    model = _body(name, smallest)
    side = model.shape[0]
    centre = (side - 1) / 2.0
    r_in, isophote, radii = _placements(model, component)
    smoothed_model = ndimage.gaussian_filter(model, SMOOTHING_SIGMA)
    rows, columns = np.indices(model.shape, dtype=float)
    cosine, sine = math.cos(component.theta), math.sin(component.theta)
    found = {level: [] for level in levels}
    masked = {level: [] for level in levels}
    places = {level: {} for level in levels}
    distances = []

    for index, radius in enumerate(radii):
        for seed in SEEDS:
            rng = np.random.default_rng(5000 + 100 * index + seed - SEEDS[0])
            angle = rng.uniform(0.0, 2.0 * math.pi)
            along = radius * math.cos(angle)
            across = component.q * radius * math.sin(angle)
            x = centre + along * cosine - across * sine + rng.uniform(-0.5, 0.5)
            y = centre + along * sine + across * cosine + rng.uniform(-0.5, 0.5)
            row, column = int(round(y)), int(round(x))
            distances.append(math.hypot(x - centre, y - centre))
            source = np.exp(
                -((columns - x) ** 2 + (rows - y) ** 2) / (2.0 * SOURCE_SIGMA**2)
            )
            peak = ndimage.gaussian_filter(source, SMOOTHING_SIGMA)[row, column]
            local = SMOOTHED_SKY * math.sqrt(1.0 + smoothed_model[row, column] / GAIN)
            noise_seed = int(rng.integers(2**31))

            for snr in found:
                image = _noisy(model + source * snr * local / peak, noise_seed)
                detection, label = _detection(image, contrast)
                release = _release(detection, label, image, centre, centre)
                hit = any(
                    group["taken"]
                    and math.hypot(group["x"] - x, group["y"] - y) <= 3.0
                    for group in release.target_sources.groups
                )
                place = _place_of(detection, label, release, row, column, hit)
                found[snr].append((radius, hit, place))
                masked[snr].append(place in ("target sources", "kept segments"))
                places[snr][place] = places[snr].get(place, 0) + 1

                assert _growth_stays_beyond_r_in(release)

    r_e = max(component.r_e for component in BODIES[name])

    for snr, results in found.items():
        hits = sum(hit for _, hit, _ in results)
        bins = []

        for low, high, title in (
            (r_in, r_e, "r_in-1 R_e"),
            (r_e, 2.0 * r_e, "1-2 R_e"),
            (2.0 * r_e, np.inf, "beyond 2 R_e"),
        ):
            chosen = [hit for radius, hit, _ in results if low <= radius < high]
            bins.append(f"{title} {sum(chosen)}/{len(chosen)}")

        print(f"{name}, S/N {snr:g}: found {hits}/{len(results)}; " + ", ".join(bins))
        print(
            f"{name}, S/N {snr:g}, where the sources are: "
            + ", ".join(f"{place} {count}" for place, count in places[snr].items())
        )

    print(
        f"{name}: r_in {r_in:.1f} px, 1 s isophote {isophote:.1f} px, radii "
        + ", ".join(f"{radius:.1f}" for radius in radii)
        + f"; positions closer than r_in {sum(d < r_in for d in distances)}"
    )

    for snr, results in masked.items():
        print(f"{name}, S/N {snr:g}: masked by the release {sum(results)}/{len(results)}")

    return found, masked


def test_sources_inside_the_target_segment_are_found_as_target_sources() -> None:
    # One Gaussian source of 1.7 px per image on the n = 4 body, at a peak
    # S/N of 20 and of 10 in the smoothed image over the local smoothed noise
    # of the body, at a random angle and five elliptical radii between 1.5
    # r_in and the 1 s isophote, 20 seeds each, detected without deblending,
    # so that a source stays inside the target segment unless the detection
    # finds it apart from the body: the threshold of one pass, which the light
    # of the body raises, does so for a few at the outer radii, and the
    # release keeps their segments. A source inside the target segment is
    # found when a target source peaks within 3 px of it. At S/N 20, at least
    # 90 per cent stay inside, 95 per cent of those are found, and the
    # release masks 95 per cent of all.
    start = time.perf_counter()
    found, masked = _completeness(
        "n = 4, q = 0.8",
        BODIES["n = 4, q = 0.8"][0],
        513,
        contrast=NO_DEBLENDING,
        levels=(20.0, 10.0),
    )
    inside = [
        hit
        for _, hit, place in found[20.0]
        if place in ("target sources", "target segment, not taken")
    ]
    print(f"S/N 20: inside the target segment {len(inside)}, found {sum(inside)}")
    print(f"{time.perf_counter() - start:.0f} s")

    assert len(inside) >= 0.9 * len(found[20.0])
    assert sum(inside) >= 0.95 * len(inside)
    assert sum(masked[20.0]) >= 0.95 * len(masked[20.0])


def test_compact_sources_on_the_body_are_masked_by_the_release() -> None:
    # The same sources at S/N 20 with the deblending of the stage, which
    # splits many of them off the target segment into segments of their
    # own: a source counts when the release masks it, as a target source or
    # inside a segment it keeps; 95 per cent are.
    start = time.perf_counter()
    _, masked = _completeness(
        "n = 4, q = 0.8",
        BODIES["n = 4, q = 0.8"][0],
        513,
        contrast=STAGE_CONTRAST,
        levels=(20.0,),
    )
    print(f"{time.perf_counter() - start:.0f} s")

    assert sum(masked[20.0]) >= 0.95 * len(masked[20.0])


def test_compact_sources_on_an_s0_are_reported() -> None:
    # The same on the S0, placed along the ellipse of its disc, with the
    # deblending of the stage; a written limit, so its completeness is
    # printed, not asserted.
    start = time.perf_counter()
    _completeness(
        "S0", BODIES["S0"][1], 513, contrast=STAGE_CONTRAST, levels=(20.0, 10.0)
    )
    print(f"{time.perf_counter() - start:.0f} s")
