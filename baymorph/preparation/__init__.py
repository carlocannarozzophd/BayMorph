"""Preparation of observations for inference, rebuilt stage by stage.

This sub-package is under construction beside :mod:`baymorph.pipeline`. Each
stage of the preparation is a function that takes declared inputs and returns
one immutable product; :mod:`baymorph.preparation.store` saves, checks and
reuses every product in the same way, and :mod:`baymorph.preparation.identity`
gives each product an identity computed from the content of its inputs, never
from their paths. :mod:`baymorph.preparation.schema` checks the configuration
when it is read, and :mod:`baymorph.preparation.header` reads the calibration
of an observation from its FITS header. The stages built so far are the
opening, :mod:`baymorph.preparation.opening`, which reads the image of an
observation; the target, :mod:`baymorph.preparation.target`, which checks the
target position and selects the target segment of a detection; and the
cutout, :mod:`baymorph.preparation.cutout`, which measures where the light of
the galaxy falls below the sky and sets the cutout and the noise region from
it, with the detection of :mod:`baymorph.preparation.detection` and the
profile of :mod:`baymorph.preparation.profile`. The masks,
:mod:`baymorph.preparation.masks`, find the pixels excluded in every mode
before the sky and make the fitting mask after it; the sky,
:mod:`baymorph.preparation.sky`, measures the level and the scale of the sky
about the target. The noise, :mod:`baymorph.preparation.noise`, measures the
correlation of the sky with two estimators, tests it against simulated skies
and chooses the order of its Vecchia factorization; the gain,
:mod:`baymorph.preparation.gain`, compares every route to the effective gain
that the image allows, with the routes that a product records in
:mod:`baymorph.preparation.gain_routes`, and decides the gain or stops with
the numbers. The PSF, :mod:`baymorph.preparation.psf`, makes the
effective PSF of the image at the sub-pixel phases that the fit reads, from
a model of the PSF in a file or from the stars of the image, checks it,
compares it with the stars and gives the uncertainty of its size at the
target.

Nothing here is used by :class:`baymorph.runner.BayMorphRunner` or by the
command-line interface yet. The public behaviour of the package is unchanged
until the switch to the new preparation.
"""

from __future__ import annotations

__all__: list[str] = []
