"""The PSF of an image, from its stars or from a file.

The PSF stage of the preparation delivers the effective PSF of an image, the
optical PSF convolved with the response of its pixels, at the 11 x 11
sub-pixel phases of the rendering: a native kernel and a cube of the same
kernel at every phase, the layout that the fit reads through
:class:`baymorph.simulation.psf.EmpiricalPSF`. The PSF is made either from the
stars of the image or from a model of the PSF in a file, and both ways end in
the same checks. The modules hold:

- :mod:`baymorph.preparation.psf.product`, what both ways share: the product,
  :class:`~baymorph.preparation.psf.product.ImagePSF`, its round trip through
  the product store
  (:func:`~baymorph.preparation.psf.product.psf_from_product`) and the
  empirical PSF that the fit reads from it
  (:func:`~baymorph.preparation.psf.product.as_empirical_psf`); the check of
  the structure of a kernel
  (:func:`~baymorph.preparation.psf.product.check_structure`): float64, an
  odd square, finite and non-negative, every phase of unit sum and the zero
  phase equal to the native kernel; the common end of both ways, which runs
  the checks, and the rules of the checks, which enter the identity of every
  product; the azimuthal profile of the stars, from which the wings of a PSF
  can be taken (:class:`~baymorph.preparation.psf.product.StarProfile`); and
  the stop of the stage
  (:class:`~baymorph.preparation.psf.product.PSFStageError`);
- :mod:`baymorph.preparation.psf.domain`, the rendering domain: the
  half-maximum width of the effective PSF
  (:func:`~baymorph.preparation.psf.domain.half_maximum_width`) and the check
  that it lies in the domain where the rendering of the effective PSF was
  validated (:func:`~baymorph.preparation.psf.domain.check_domain`); outside
  it the stage stops unless the user declares the limit, which the record
  keeps;
- :mod:`baymorph.preparation.psf.from_file`, the way from a model of the PSF
  in a FITS file (:func:`~baymorph.preparation.psf.from_file.psf_from_file`):
  the declarations of the file
  (:class:`~baymorph.preparation.psf.from_file.PSFFile`) and the values each
  of them admits, the resampling of an image read from its opening
  (:func:`~baymorph.preparation.psf.from_file.image_resampling`), and the
  wings of a PSF rescaled to the profile of the stars
  (:func:`~baymorph.preparation.psf.from_file.wings_from_stars`);
- :mod:`baymorph.preparation.psf.stars`, the selection of the stars of an
  image for the way from the stars
  (:func:`~baymorph.preparation.psf.stars.select_psf_stars`): the cuts of
  the shape, the isolation and the excluded pixels, the peak in units of the
  noise of the sky, the coverage, the size class of the target, the
  point-source screen, and the fate of every candidate, with its settings
  (:class:`~baymorph.preparation.psf.stars.StarSelectionSettings`) and its
  product (:class:`~baymorph.preparation.psf.stars.StarSelection`);
- :mod:`baymorph.preparation.psf.builder`, the way from the stars
  (:func:`~baymorph.preparation.psf.builder.build_psf_from_stars`): the
  weighted phase regression of the cores of the stars with its floor, its
  leverage, its robust clipping and the coverage of the phases, blended into
  the azimuthal profile of the stars
  (:func:`~baymorph.preparation.psf.builder.star_profile`), with its settings
  (:class:`~baymorph.preparation.psf.builder.StarsBuildSettings`) and its
  product (:class:`~baymorph.preparation.psf.builder.StarsBuild`), which
  holds the PSF and the state of its fit that the checks read
  (:class:`~baymorph.preparation.psf.builder.StarsFit`);
- :mod:`baymorph.preparation.psf.checks`, the checks of a PSF: the centring
  of every phase, which the common end of both ways runs
  (:func:`~baymorph.preparation.psf.checks.check_centring`), within 0.05 px
  and, for a PSF made from the stars, against the standard deviation of each
  offset; the comparison of a PSF with the stars of the image as modes of
  size, shear and wings in three states, pass, fail or inconclusive
  (:func:`~baymorph.preparation.psf.checks.check_psf_against_stars`, with its
  settings, :class:`~baymorph.preparation.psf.checks.StarCheckSettings`, and
  its product, :class:`~baymorph.preparation.psf.checks.PSFCheck`); the
  uncertainty of the size of the PSF at the target
  (:func:`~baymorph.preparation.psf.checks.psf_at_target`), with the variants
  of a PSF and the jackknife of a result over them
  (:func:`~baymorph.preparation.psf.checks.psf_variants`,
  :func:`~baymorph.preparation.psf.checks.jackknife_sd`); and the definitions
  that other comparisons of a PSF with stars may share: the effective PSF as
  a continuous function
  (:func:`~baymorph.preparation.psf.checks.effective_evaluator`), the
  templates of the modes of a kernel without noise
  (:func:`~baymorph.preparation.psf.checks.mode_templates`), which the
  comparison reads for a PSF from a file and for the common reference of a
  PSF made from the stars, while the kernels made from the stars are read
  with the templates of their smooth model, and the three states of a mean
  (:func:`~baymorph.preparation.psf.checks.three_states`).

The package exports the 39 names that a user of the stage needs: the
product, its checks and its use by the fit, the rendering domain, the way
from a file and the values of its declarations, the way from the stars with
its selection and their settings, and the checks against the stars and at
the target. The common end of both ways, the rules that enter the
identities, the numerical constants of the rules, the state of the fit of
the way from the stars, reached as the ``fit`` of its product, and the
definitions shared with other tools stay in their modules.

A kernel that fails a check stops the stage with a
:class:`~baymorph.preparation.psf.product.PSFStageError`, which carries the
cause, the numbers and the remedy, and the record of what was measured.

Nothing here is used by :class:`baymorph.runner.BayMorphRunner` or by the
command-line interface yet. The public behaviour of the package is unchanged
until the switch to the new preparation.
"""

from __future__ import annotations

from baymorph.preparation.psf.builder import (
    StarsBuild,
    StarsBuildSettings,
    build_psf_from_stars,
    star_profile,
)
from baymorph.preparation.psf.checks import (
    PSFCheck,
    StarCheckSettings,
    check_centring,
    check_psf_against_stars,
    jackknife_sd,
    psf_at_target,
    psf_variants,
)
from baymorph.preparation.psf.domain import (
    DOMAIN_HIGH,
    DOMAIN_LOW,
    DOMAIN_TOLERANCE,
    check_domain,
    half_maximum_width,
)
from baymorph.preparation.psf.from_file import (
    NORMALISATIONS,
    PIXEL_RESPONSES,
    RESAMPLINGS,
    ROTATIONS,
    SAMPLINGS,
    WINGS,
    PSFFile,
    image_resampling,
    psf_from_file,
    wings_from_stars,
)
from baymorph.preparation.psf.product import (
    DEFAULT_SUPPORT,
    PSF_STAGE,
    PSF_VERSION,
    ImagePSF,
    PSFStageError,
    StarProfile,
    as_empirical_psf,
    check_structure,
    psf_from_product,
)
from baymorph.preparation.psf.stars import (
    SCREENS,
    StarSelection,
    StarSelectionSettings,
    select_psf_stars,
)

__all__ = [
    "DEFAULT_SUPPORT",
    "DOMAIN_HIGH",
    "DOMAIN_LOW",
    "DOMAIN_TOLERANCE",
    "NORMALISATIONS",
    "PIXEL_RESPONSES",
    "PSF_STAGE",
    "PSF_VERSION",
    "RESAMPLINGS",
    "ROTATIONS",
    "SAMPLINGS",
    "SCREENS",
    "WINGS",
    "ImagePSF",
    "PSFCheck",
    "PSFFile",
    "PSFStageError",
    "StarCheckSettings",
    "StarProfile",
    "StarSelection",
    "StarSelectionSettings",
    "StarsBuild",
    "StarsBuildSettings",
    "as_empirical_psf",
    "build_psf_from_stars",
    "check_centring",
    "check_domain",
    "check_psf_against_stars",
    "check_structure",
    "half_maximum_width",
    "image_resampling",
    "jackknife_sd",
    "psf_at_target",
    "psf_from_file",
    "psf_from_product",
    "psf_variants",
    "select_psf_stars",
    "star_profile",
    "wings_from_stars",
]
