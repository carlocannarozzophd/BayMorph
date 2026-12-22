"""First-order changes of the whitened residuals, drawing only what moves.

A climb by least squares needs the derivatives of the whitened residuals. By
finite differences they cost one render of the whole source for each parameter,
although most parameters move one component, and a flux or the background moves
nothing: it only scales or tilts an image. Here every component is drawn once at
unit flux, and the change of a parameter is drawn from the change of the surface
brightness of the components that it moves.

The changes are drawn by one fixed rule (:class:`_FixedRule`), without adaptive
integration, so that the difference over a tiny step is a derivative without
numerical noise. The rule is an approximation of the render of the likelihood,
and serves the direction of a step only: no value of the likelihood comes from it.

The functions cover the models of the package, seen through a PSF with sub-pixel
kernels, under the nearest-neighbour Gaussian likelihood, and any sum of them, each
about its own centre: a galaxy fitted together with the one beside it. A model from
outside the package that adds up several of these sources says which ones with a
single method, ``observed_sources()`` (see :func:`whitened_derivatives`). For
anything else they answer None, and the climb takes finite differences.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, NamedTuple
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from numpy.typing import NDArray
from scipy.fft import fft, irfft2, rfft, rfft2

from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models import (
    BrokenExponentialComponent,
    BulgeDiskModel,
    CompositeModel,
    CoreSersicComponent,
    DoubleSersicModel,
    ExponentialComponent,
    FerrersBarComponent,
    GaussianRingComponent,
    GeneralizedSersicComponent,
    LogSpiralDiskComponent,
    PointSourceModel,
    SersicModel,
)
from baymorph.observation.background import BackgroundAppliedModel
from baymorph.observation.composite import ObservedCompositeModel
from baymorph.observation.convolved import ConvolvedModel
from baymorph.observation.effects import render_shifted_psf
from baymorph.rendering.effective_psf import (
    WINDOW_HALF,
    PolyphaseConvolution,
    smooth_window,
    window_box,
)
from baymorph.simulation.psf import GaussianPSF

FloatArray = NDArray[np.float64]

PROFILES = (
    BrokenExponentialComponent,
    CoreSersicComponent,
    FerrersBarComponent,
    GaussianRingComponent,
    GeneralizedSersicComponent,
)
"""Components given by their surface brightness, proportional to their flux."""

CORE_HALF_WIDTH = 5
"""Fine cells on each side of the centre that take several nodes each."""

CORE_ORDER = 6
"""Gauss-Legendre nodes per axis in a fine cell about the centre."""

CORE_GRADING = 4
"""Power of the distance from the centre in which those nodes are spread.

They crowd towards the centre, where a Sérsic profile of high index gathers much
of its light within a fraction of a fine cell."""

KERNEL_TOLERANCE = 1.0e-4
"""Smallest singular value of the sub-pixel kernels kept, over the largest."""

CENTRE_STEP = 1.0e-4
"""Step, in pixels, of the derivative with the centre outside the fine cells."""

SUM_TOLERANCE = 1.0e-6
"""Largest difference between the image of a model from outside the package and the
sum of the sources that it lists, over the brightest pixel."""

_LEADING_KERNELS: WeakKeyDictionary = WeakKeyDictionary()

_CHECKED_SUMS: WeakSet = WeakSet()
"""Problems whose listed sources have been compared with the image of the model."""


class _Part(NamedTuple):
    """One additive part of a source: an amount times a component of unit flux."""

    component: Any
    amount: float


@dataclass(frozen=True)
class _Source:
    """The parts of an observed source behind one PSF.

    The extended parts share one centre. A point source is drawn about its own.
    """

    extended: tuple[_Part, ...]
    points: tuple[_Part, ...]
    psf: Any
    kernel_size: int

    @property
    def centre(self) -> tuple[float, float]:
        """Return the centre shared by the extended parts."""
        component = self.extended[0].component

        return float(component.x0), float(component.y0)

    @property
    def layout(self) -> tuple:
        """Return what two sources must have in common to take their difference.

        From one to the other the numbers of a part may change, not its profile
        nor the PSF. Two Gaussian PSFs of the same width are the same; any other
        PSF, which holds arrays, is the same only as an object.
        """
        return (
            tuple(type(part.component) for part in self.extended),
            len(self.points),
            self.psf if type(self.psf) is GaussianPSF else id(self.psf),
            self.kernel_size,
        )


def _component_parts(component: Any) -> tuple[_Part, ...] | None:
    """Return the parts of one intrinsic component, or None.

    The types are compared exactly: a subclass may draw another profile. An
    exponential disc is a Sérsic profile of index one, and the arms of a spiral
    disc are proportional to their amplitude.
    """
    kind = type(component)

    if kind is LogSpiralDiskComponent:
        arms = replace(component.modulation, flux=1.0, amplitude=1.0)

        return (
            *_component_parts(component.exponential),
            _Part(arms, component.flux * component.amplitude),
        )

    if kind is ExponentialComponent:
        unit = SersicModel(
            flux=1.0,
            re=component.re,
            n=1.0,
            q=component.q,
            theta=component.theta,
            x0=component.x0,
            y0=component.y0,
        )
    elif kind is SersicModel or kind in PROFILES:
        unit = replace(component, flux=1.0)
    else:
        return None

    return (_Part(unit, component.flux),)


def _source_of(model: Any) -> _Source | None:
    """Return the parts of an observed source, or None when they are not known."""
    points = {}

    if type(model) is ConvolvedModel:
        intrinsic = model.model
    elif type(model) is ObservedCompositeModel:
        intrinsic, points = model.extended_model, model.point_sources
    else:
        return None

    if not getattr(model.psf, "has_subpixel_kernels", False):
        return None

    if intrinsic is None:
        components = ()
    elif type(intrinsic) is CompositeModel:
        components = tuple(intrinsic.components.values())
    elif type(intrinsic) in (BulgeDiskModel, DoubleSersicModel):
        components = (intrinsic.bulge, intrinsic.disk)
    else:
        components = (intrinsic,)

    if getattr(intrinsic, "sky", 0.0) != 0.0:
        return None

    parts = [_component_parts(component) for component in components]

    if any(part is None for part in parts):
        return None

    source = _Source(
        extended=tuple(one for part in parts for one in part),
        points=tuple(
            _Part(PointSourceModel(flux=1.0, x0=one.x0, y0=one.y0), one.flux)
            for one in points.values()
        ),
        psf=model.psf,
        kernel_size=model.kernel_size,
    )
    centres = {(one.component.x0, one.component.y0) for one in source.extended}

    return source if len(centres) <= 1 else None


def _observed_sources(model: Any) -> tuple[Any, ...]:
    """Return the observed sources of the package that add up to a model.

    A source of the package stands for itself. A model from outside lists its
    sources with ``observed_sources()``, and one of them may do the same. Empty
    when a model does not say.
    """
    if type(model) in (ConvolvedModel, ObservedCompositeModel):
        return (model,)

    declare = getattr(model, "observed_sources", None)
    listed = declare() if callable(declare) else None
    found = [_observed_sources(one) for one in listed or ()]

    return tuple(one for part in found for one in part) if all(found) else ()


def _check_sum(problem: Any, model: Any) -> None:
    """Raise unless the sources that a model lists add up to its image.

    The derivatives would be those of another model, and nothing would show it.
    One comparison for each problem, at the first point where it is asked.
    """
    sources = _observed_sources(model)

    if sources == (model,) or problem in _CHECKED_SUMS:
        return

    image = np.asarray(model.render(problem.image_shape), dtype=float)
    total = np.sum([one.render(problem.image_shape) for one in sources], axis=0)

    if not np.max(np.abs(total - image)) <= SUM_TOLERANCE * np.max(np.abs(image)):
        raise ValueError(
            f"The sources that {type(model).__name__}.observed_sources() lists do "
            "not add up to the image of its render(). List every source that it "
            "draws, or remove the method."
        )

    _CHECKED_SUMS.add(problem)


class _Nodes:
    """The surface brightness of a component at fixed nodes, and its changes.

    Parameters
    ----------
    component : object
        Component of unit flux.
    grids : sequence of tuple of ndarray
        Coordinates ``(x, y)`` of the nodes, one pair for each grid.
    """

    def __init__(self, component: Any, grids: Sequence[tuple]) -> None:
        self.component = component
        self.grids = grids
        self.values = [_brightness(component, x, y) for x, y in grids]

    def change(self, other: Any) -> list[FloatArray]:
        """Return the change of the nodes to a nearby component, same centre."""
        return [
            _brightness(other, x, y) - value
            for (x, y), value in zip(self.grids, self.values, strict=True)
        ]


class _SersicNodes(_Nodes):
    r"""The nodes of a Sérsic profile, with its change to first order written out.

    With ``t = (R / Re)**(1 / n)`` the brightness is ``exp(L - b t)``, so that

    .. math::

        d \ln I = dL - t\,db
            - b t \left[\ln(R / Re)\, d(1/n) + (d\ln R - d\ln Re) / n\right].

    The logarithm, the power and the exponential are taken once, whatever the
    number of parameters.
    """

    def __init__(self, component: SersicModel, grids: Sequence[tuple]) -> None:
        self.component = component
        self.grids = grids
        self.values, self._terms = [], []

        for x, y in grids:
            square = np.maximum(_square_radius(component, x, y), 1.0e-300)
            logarithm = 0.5 * np.log(square) - np.log(component.re)
            power = np.exp(logarithm / component.n)
            self.values.append(
                np.exp(component.log_central_intensity - component.bn * power)
            )
            self._terms.append((square, logarithm, power))

    def change(self, other: SersicModel) -> list[FloatArray]:
        """Return the change of the nodes to a nearby component, same centre."""
        here = self.component
        level = other.log_central_intensity - here.log_central_intensity
        slope = other.bn - here.bn
        inverse_index = 1.0 / other.n - 1.0 / here.n
        size = np.log(other.re / here.re)
        turned = (other.q, other.theta) != (here.q, here.theta)
        changes = []

        for (x, y), value, (square, logarithm, power) in zip(
            self.grids, self.values, self._terms, strict=True
        ):
            stretch = -size / here.n

            if turned:
                stretch = stretch + (
                    0.5 * (_square_radius(other, x, y) / square - 1.0) / here.n
                )

            if inverse_index:
                stretch = stretch + inverse_index * logarithm

            changes.append(
                value * (level - power * (slope + here.bn * stretch))
            )

        return changes


def _square_radius(component: SersicModel, x, y) -> FloatArray:
    """Return the square of the elliptical radius at global coordinates."""
    dx, dy = x - component.x0, y - component.y0
    cosine, sine = np.cos(component.theta), np.sin(component.theta)
    major = dx * cosine + dy * sine
    minor = (dy * cosine - dx * sine) / component.q

    return major * major + minor * minor


def _brightness(component: Any, x, y) -> FloatArray:
    """Return the surface brightness of a component at global coordinates."""
    if isinstance(component, SersicModel):
        return np.exp(
            component.log_central_intensity
            - component.bn
            * (_square_radius(component, x, y) / component.re**2)
            ** (0.5 / component.n)
        )

    return component.intensity(x, y)


class _FixedRule:
    """Draw brightness through the PSF from its values at fixed nodes.

    The nodes are the pixel centres, weighted by one minus the window of the
    effective-PSF rendering, and the centres of its fine cells, weighted by the
    window, with several nodes in the cells about the centre. The render of the
    likelihood differs in the cells near the centre, where it integrates the
    profile adaptively, and in a filter of the fine cells beyond them. The nodes
    belong to one centre, and stay there while the parameters change.

    Parameters
    ----------
    source : _Source
        Source whose centre, PSF and kernel size the rule takes.
    shape : tuple of int
        Shape of the image.
    """

    def __init__(self, source: _Source, shape: tuple[int, int]) -> None:
        operator = ConvolvedModel(None, source.psf, source.kernel_size)
        extended, origin, pad_y, pad_x = operator._extended_domain(shape)
        x0, y0 = source.centre
        row, column = window_box(x0, y0)
        self.effect = operator.psf_effect
        self.convolution = operator._fine_convolution()
        self.kernels = _leading_kernels(self.convolution)
        self.extended = extended
        self.crop = (
            slice(pad_y, pad_y + shape[0]),
            slice(pad_x, pad_x + shape[1]),
        )
        shift = WINDOW_HALF + self.convolution.size // 2
        self.top, self.left = row - shift + pad_y, column - shift + pad_x

        self.factor = factor = self.convolution.factor
        x = (np.arange(extended[1]) + origin[1])[None, :]
        y = (np.arange(extended[0]) + origin[0])[:, None]
        cells = (np.arange(self.convolution.box * factor) + 0.5) / factor
        cells = cells - 0.5 - WINDOW_HALF
        fine_x, fine_y = (cells + column)[None, :], (cells + row)[:, None]
        self.core_x, node_x, self.mean_x = self._core(cells + column, x0)
        self.core_y, node_y, self.mean_y = self._core(cells + row, y0)
        self.grids = (
            (x, y),
            (fine_x, fine_y),
            (node_x[None, :], node_y[:, None]),
        )
        self.outer = 1.0 - smooth_window(*np.broadcast_arrays(x, y), x0, y0)
        self.window = smooth_window(
            *np.broadcast_arrays(fine_x, fine_y), x0, y0
        ) / factor**2

    def _core(self, cells, position) -> tuple[slice, FloatArray, FloatArray]:
        """Return the cells about a position on one axis, their nodes and weights.

        The cell that holds the position is cut there. In each piece the nodes
        are those of Gauss-Legendre in a power of the distance from the position.
        Row ``i`` of the weights gives the mean over cell ``i``.
        """
        middle = int(np.argmin(np.abs(cells - position)))
        core = slice(middle - CORE_HALF_WIDTH, middle + CORE_HALF_WIDTH + 1)
        nodes, weights = np.polynomial.legendre.leggauss(CORE_ORDER)
        half = 0.5 / self.factor
        places, means = [], []

        for index, cell in enumerate(cells[core]):
            cut = min(max(position, cell - half), cell + half)

            for low, high in ((cell - half, cut), (cut, cell + half)):
                if high <= low:
                    continue

                side = 1.0 if high > position else -1.0
                ends = np.abs(np.array([low, high]) - position)
                first, last = ends ** (1.0 / CORE_GRADING)
                root = 0.5 * (first + last) + 0.5 * (last - first) * nodes
                slope = CORE_GRADING * root ** (CORE_GRADING - 1)
                places.append(position + side * root**CORE_GRADING)
                mean = np.zeros((2 * CORE_HALF_WIDTH + 1, CORE_ORDER))
                mean[index] = (
                    0.5 * abs(last - first) * weights * slope * self.factor
                )
                means.append(mean)

        return core, np.concatenate(places), np.concatenate(means, axis=1)

    def nodes(self, component: Any) -> _Nodes:
        """Return the brightness of a component at the nodes."""
        kind = _SersicNodes if type(component) is SersicModel else _Nodes

        return kind(component, self.grids)

    def shift(self, component: Any, axis: int) -> FloatArray:
        """Return the image of the derivative with the centre, along x or y.

        Moving a profile changes the light of a cell by what crosses two of its
        edges. That is finite on a cusp too, where the brightness has no
        derivative.

        Parameters
        ----------
        component : object
            Component of unit flux.
        axis : int
            0 for ``x0``, 1 for ``y0``.
        """

        def light(along, across) -> FloatArray:
            """Return the brightness, its last axis along the shift."""
            if axis == 0:
                return _brightness(component, along[None, :], across[:, None])

            return _brightness(component, across[None, :], along[:, None]).T

        half = 0.5 / self.factor
        (point_along, point_across), (along, across), (_, node_across) = (
            (np.ravel(grid[axis]), np.ravel(grid[1 - axis])) for grid in self.grids
        )
        core = (self.core_x, self.core_y)[axis]
        mean_across = (self.mean_y, self.mean_x)[axis]
        edges = np.append(along - half, along[-1] + half)
        lines = light(edges, across)
        near = mean_across @ light(edges[core.start : core.stop + 1], node_across)
        point = (
            light(point_along - CENTRE_STEP, point_across)
            - light(point_along + CENTRE_STEP, point_across)
        ) / (2.0 * CENTRE_STEP)
        fine = (lines[:, :-1] - lines[:, 1:]) * self.factor
        inner = (near[:, :-1] - near[:, 1:]) * self.factor

        if axis == 1:
            point, fine, inner = point.T, fine.T, inner.T

        return self._through_psf(point, fine, inner)

    def draw(self, values: Sequence[FloatArray]) -> FloatArray:
        """Return the image of brightness given at the nodes."""
        point, fine, core = values

        return self._through_psf(point, fine, self.mean_y @ core @ self.mean_x.T)

    def _through_psf(self, point, fine, inner) -> FloatArray:
        """Return the image of samples, fine cells and cells about the centre."""
        coefficients, spectra = self.kernels
        factor, box = self.factor, self.convolution.box
        length, count = self.convolution._length, self.convolution.samples
        cells = np.array(fine)
        cells[self.core_y, self.core_x] = inner
        cells = (cells * self.window).reshape(box, factor, box, factor)
        cells = cells.transpose(1, 3, 0, 2).reshape(factor**2, box**2)
        cells = (coefficients @ cells).reshape(-1, box, box)
        transform = fft(rfft(cells, n=length, axis=-1), n=length, axis=-2)
        local = irfft2(
            np.einsum("ijk,ijk->jk", transform, spectra), s=(length, length)
        )
        image = np.array(self.effect.apply(point * self.outer))
        rows = slice(max(self.top, 0), min(self.top + count, self.extended[0]))
        columns = slice(max(self.left, 0), min(self.left + count, self.extended[1]))

        if rows.start < rows.stop and columns.start < columns.stop:
            image[rows, columns] += local[
                rows.start - self.top : rows.stop - self.top,
                columns.start - self.left : columns.stop - self.left,
            ]

        return image[self.crop]


def _leading_kernels(
    convolution: PolyphaseConvolution,
) -> tuple[FloatArray, NDArray[np.complex128]]:
    """Return the few kernels that span the sub-pixel ones, once for each PSF.

    The kernels of neighbouring sub-pixel positions are nearly alike, so a few
    combinations of them hold all of them to ``KERNEL_TOLERANCE``: one transform
    for each combination takes the place of one for each fine cell of a pixel.
    """
    kept = _LEADING_KERNELS.get(convolution)

    if kept is None:
        length = convolution._length
        kernels = irfft2(
            convolution._spectra.reshape(-1, length, length // 2 + 1),
            s=(length, length),
        )
        left, values, right = np.linalg.svd(
            kernels.reshape(len(kernels), -1), full_matrices=False
        )
        rank = int(np.sum(values > KERNEL_TOLERANCE * values[0]))
        leading = (values[:rank, None] * right[:rank]).reshape(rank, length, length)
        kept = left[:, :rank].T.copy(), rfft2(leading, axes=(-2, -1))
        _LEADING_KERNELS[convolution] = kept

    return kept


class _SourceChanges:
    """An observed source by its parts, and its first-order changes.

    Parameters
    ----------
    source : _Source
        Source at the point of the derivatives.
    shape : tuple of int
        Shape of the image.
    """

    def __init__(self, source: _Source, shape: tuple[int, int]) -> None:
        self.source = source
        self.shape = shape
        self.rule = _FixedRule(source, shape) if source.extended else None
        self.nodes = [self.rule.nodes(one.component) for one in source.extended]
        self.extended = [self.rule.draw(one.values) for one in self.nodes]
        self.points = [self._point(one.component) for one in source.points]
        self.shifts: dict[tuple[int, int], FloatArray] = {}

    @cached_property
    def image(self) -> FloatArray:
        """Return the image of the source by the fixed rule."""
        parts = (*self.source.extended, *self.source.points)
        image = np.zeros(self.shape)

        for part, unit in zip(parts, (*self.extended, *self.points), strict=True):
            image += part.amount * unit

        return image

    def _point(self, component: PointSourceModel) -> FloatArray:
        """Return the image of a point source of unit flux."""
        return render_shifted_psf(
            psf=self.source.psf,
            flux=1.0,
            x0=component.x0,
            y0=component.y0,
            shape=self.shape,
            kernel_size=self.source.kernel_size,
        )

    def _shift(self, index: int, axis: int) -> FloatArray:
        """Return the derivative of one part with its centre, drawn once."""
        if (index, axis) not in self.shifts:
            self.shifts[index, axis] = self.rule.shift(
                self.source.extended[index].component, axis
            )

        return self.shifts[index, axis]

    def toward(self, other: _Source) -> FloatArray:
        """Return the first-order change of the image to a nearby source."""
        change = np.zeros(self.shape)
        moving = None

        for index, (old, new) in enumerate(
            zip(self.source.extended, other.extended, strict=True)
        ):
            here, there = old.component, new.component

            if new.amount != old.amount:
                change += (new.amount - old.amount) * self.extended[index]

            for axis, distance in enumerate((there.x0 - here.x0, there.y0 - here.y0)):
                if distance and old.amount:
                    change += old.amount * distance * self._shift(index, axis)

            there = replace(there, x0=here.x0, y0=here.y0)

            if there != here and old.amount:
                values = self.nodes[index].change(there)
                moving = [
                    old.amount * value + (0.0 if moving is None else moving[grid])
                    for grid, value in enumerate(values)
                ]

        if moving is not None:
            change += self.rule.draw(moving)

        for old, new, unit in zip(
            self.source.points, other.points, self.points, strict=True
        ):
            if new.component != old.component:
                change += new.amount * self._point(new.component) - old.amount * unit
            elif new.amount != old.amount:
                change += (new.amount - old.amount) * unit

        return change


def whitened_derivatives(
    problem: Any,
    theta: FloatArray,
    displaced: FloatArray,
) -> tuple[FloatArray, FloatArray] | None:
    """Return the first-order changes of the whitened residuals, or None.

    Parameters
    ----------
    problem : ImageInferenceProblem
        Problem of one image. The source that its factory puts under the
        background is one of the package, or a model with the method
        ``observed_sources()`` described below.
    theta : ndarray
        Physical parameters of the point, shape ``(ndim,)``, in sampling order.
    displaced : ndarray
        Physical parameters of the displaced points, one per row, shape
        ``(count, ndim)``.

    Returns
    -------
    tuple of (ndarray, ndarray) or None
        The changes of ``w``, one column for each row of ``displaced``, and those
        of ``c``, in the notation of
        :meth:`~baymorph.fitting.problem.InferenceProblem.whitened_residuals`.
        None when the likelihood is not the nearest-neighbour Gaussian, when the
        problem convolves the image itself, or when the source is not a sum of
        components of the package behind a PSF with sub-pixel kernels.

    Raises
    ------
    ValueError
        If the sources that a model lists do not add up to its image.

    Notes
    -----
    A model from outside the package needs one method, ``observed_sources()``,
    without arguments. It returns the sources that ``render(shape)`` adds up, in an
    order that never changes: any number of ``ConvolvedModel`` and
    ``ObservedCompositeModel``, such as the factories of the registered models
    build, or of models with this method. Each has its own centre and its own
    parameters, and they may share some. The PSF of a source must be the same at
    every point: the same object, or a ``GaussianPSF`` of the same width. A model
    without the method, or whose method returns None, has no fast derivatives. The
    first time that a problem asks for them, the images of the listed sources are
    drawn and compared with that of the model. For a galaxy and its neighbour::

        class TwoGalaxies:
            def __init__(self, galaxy, neighbour):
                self.galaxy, self.neighbour = galaxy, neighbour

            def observed_sources(self):
                return self.galaxy, self.neighbour

            def render(self, shape):
                return self.galaxy.render(shape) + self.neighbour.render(shape)

    A change divided by the step that made it is a derivative. The changes are
    of first order in the shape and in the likelihood, so that the step may be as
    small as rounding allows: 1e-5 of the unit of a search coordinate leaves an
    error of the same order.
    """
    likelihood = problem.likelihood

    if (
        type(likelihood) is not VecchiaCorrelatedGaussianImageLikelihood
        or problem.psf is not None
    ):
        return None

    built = [
        problem.model_factory(**problem.parameter_values(vector))
        for vector in (theta, *displaced)
    ]

    if any(type(one) is not BackgroundAppliedModel for one in built):
        return None

    split = [
        [_source_of(source) for source in _observed_sources(one.model)]
        for one in built
    ]

    if any(not sources or None in sources for sources in split):
        return None

    here, *others = split
    layout = [source.layout for source in here]

    if any([source.layout for source in other] != layout for other in others):
        return None

    _check_sum(problem, built[0].model)
    shape = problem.image_shape
    changes = [_SourceChanges(source, shape) for source in here]
    background = built[0].background
    level = background.render(shape)
    total = np.sum([one.image for one in changes], axis=0)
    image = likelihood.prepare_model(total)
    scale = likelihood.marginal_scale(total if likelihood.requires_source else None)
    residual = (
        likelihood.data_values - image - likelihood.prepare_model(level)
    ) / scale
    sources = np.empty((image.size, len(others)))
    levels = np.zeros_like(sources)

    for index, (other, one) in enumerate(zip(others, built[1:], strict=True)):
        moved = [old.toward(new) for old, new in zip(changes, other, strict=True)]
        sources[:, index] = likelihood.prepare_model(np.sum(moved, axis=0))

        if one.background != background:
            levels[:, index] = likelihood.prepare_model(
                one.background.render(shape) - level
            )

    # The scale grows with the source where the source is positive.
    logarithms = np.zeros_like(sources)

    if likelihood.requires_source:
        variance = np.where(image > 0.0, 1.0 / likelihood.effective_gain, 0.0)
        logarithms = 0.5 * sources * (variance / scale**2)[:, None]

    standardized = (
        -(sources + levels) / scale[:, None] - residual[:, None] * logarithms
    )
    deviation = np.sqrt(likelihood.factorization.conditional_variances)

    return (
        likelihood._innovations(standardized) / deviation[:, None],
        -logarithms.sum(axis=0),
    )
