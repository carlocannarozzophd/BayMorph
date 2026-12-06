"""The PSF of an image, from its stars or from a file.

The PSF stage of the preparation delivers the effective PSF of an image, the
optical PSF convolved with the detector pixel, at the 11 x 11 sub-pixel phases
of the rendering: a native kernel and a cube of the same kernel at every
phase, the layout that the fit reads through
:class:`baymorph.simulation.psf.EmpiricalPSF`. The PSF is made either from the
stars of the image or from a model of the PSF in a file, and both ways end in
the same checks:

- :mod:`baymorph.preparation.psf.product` holds the product,
  :class:`~baymorph.preparation.psf.product.ImagePSF`, its round trip through
  the product store, its use by the fit
  (:func:`~baymorph.preparation.psf.product.effective_psf`), the azimuthal
  profile of the stars from which the wings of a PSF can be taken
  (:class:`~baymorph.preparation.psf.product.StarProfile`), and the check of
  the structure of a kernel
  (:func:`~baymorph.preparation.psf.product.check_structure`): float64, an odd
  square, finite and non-negative, every phase of unit sum and the zero phase
  equal to the native kernel;
- :mod:`baymorph.preparation.psf.domain` measures the half-maximum width of
  the effective PSF
  (:func:`~baymorph.preparation.psf.domain.half_maximum_width`) and checks
  that it lies in the domain where the rendering of the effective PSF was
  validated (:func:`~baymorph.preparation.psf.domain.check_domain`); outside
  it the stage stops unless the user declares the limit, which the record
  keeps.

A kernel that fails a check stops the stage with a
:class:`~baymorph.preparation.psf.product.PSFStageError`, which carries the
cause, the numbers and the remedy, and the record of what was measured.

Nothing here is used by :class:`baymorph.runner.BayMorphRunner` or by the
command-line interface yet. The public behaviour of the package is unchanged
until the switch to the new preparation.
"""

from __future__ import annotations

from baymorph.preparation.psf.domain import (
    DOMAIN_HIGH,
    DOMAIN_LOW,
    DOMAIN_TOLERANCE,
    HALF_MAXIMUM_RAYS,
    RAY_STEP,
    check_domain,
    half_maximum_width,
)
from baymorph.preparation.psf.product import (
    DEFAULT_SUPPORT,
    PSF_STAGE,
    PSF_VERSION,
    ImagePSF,
    PSFStageError,
    StarProfile,
    assemble_psf,
    check_structure,
    effective_psf,
    psf_from_product,
)

__all__ = [
    "DEFAULT_SUPPORT",
    "DOMAIN_HIGH",
    "DOMAIN_LOW",
    "DOMAIN_TOLERANCE",
    "HALF_MAXIMUM_RAYS",
    "PSF_STAGE",
    "PSF_VERSION",
    "RAY_STEP",
    "ImagePSF",
    "PSFStageError",
    "StarProfile",
    "assemble_psf",
    "check_domain",
    "check_structure",
    "effective_psf",
    "half_maximum_width",
    "psf_from_product",
]
