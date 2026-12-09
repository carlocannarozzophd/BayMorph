"""Build the JAX likelihood of one image inference problem.

The builder reads today's :class:`ImageInferenceProblem`: its production model
factory (model, background, PSF), its likelihood object and its priors. It
refuses anything the graph does not implement, takes every constant from
today's objects through today's NumPy code, and returns a
:class:`JaxLikelihood`.

Four models are implemented (:data:`MODELS`): ``single_sersic``,
``double_sersic``, ``sersic_point_source`` and ``bulge_disk``. Every Sérsic
component is rendered alike about the shared centre, the components are
summed in the order of today's models before the window and the
convolutions, and a point source is added after them.

Status bits. Inside a compiled function nothing can raise, so every
evaluation computes an integer status, zero when the evaluation is valid.
The bits of every component are combined:

- 1: a parameter is not finite;
- 2: a parameter is invalid (a flux, an ``re`` or a free Sérsic index not
  positive, a ``q`` outside ``(0, 1]``);
- 4: a parameter lies outside the range in which the graph is validated (a
  free index outside ``N_RANGE``, an ``re`` below ``RE_MINIMUM``, a ``q``
  below the lower end of ``Q_RANGE``, or a centre beyond the margin the graph
  was built with); the flux of a point source has no range;
- 8: a pixel of the model or of its source part is not finite;
- 16: a quadratic term of the likelihood, or their sum, is not finite or is
  negative.

The log-likelihood is NaN, never ``-inf``, when the status is not zero, and
so is its gradient: a failure cannot pass for a low likelihood. The graph is
then evaluated at a valid reference vector, so that the arithmetic stays
finite, and its value is discarded.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from baymorph.experimental.jax_likelihood import (
    _backend,
    batch,
    effective,
    noise,
    point_source,
    priors,
    sersic,
)
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.models.bulge_disk import BulgeDiskModel
from baymorph.models.double_sersic import DoubleSersicModel
from baymorph.models.exponential import ExponentialComponent
from baymorph.models.point_source import PointSourceModel
from baymorph.models.sersic import SersicModel
from baymorph.observation.background import BackgroundAppliedModel
from baymorph.observation.composite import ObservedCompositeModel
from baymorph.observation.convolved import ConvolvedModel
from baymorph.observation.point_source import PSFPointSourceRenderer
from baymorph.rendering.effective_psf import (
    RENDERING_CONVENTION,
    SUBPIXEL_FACTOR,
    WINDOW_HALF,
)
from baymorph.simulation.psf import (
    EmpiricalPSF,
    GaussianPSF,
    _PaddedKernelTransform,
)

__all__ = [
    "COMPOSITION_CONVENTION",
    "GRAPH_CONVENTION",
    "HESSIAN_METHOD",
    "HESSIAN_STEP",
    "JaxLikelihood",
    "MODELS",
    "ModelComponent",
    "ModelSpec",
    "N_RANGE",
    "Q_RANGE",
    "RE_MINIMUM",
    "STATUS_INVALID_PARAMETER",
    "STATUS_INVALID_QUADRATIC",
    "STATUS_NONFINITE_PARAMETER",
    "STATUS_NONFINITE_PIXEL",
    "STATUS_OUTSIDE_RANGE",
    "build",
]


@dataclass(frozen=True)
class ModelComponent:
    """One component of a model and the names of its parameters.

    Attributes
    ----------
    name : str
        Today's name of the component: ``"sersic"``, ``"bulge"``, ``"disk"``
        or ``"point_source"``.
    kind : str
        ``"sersic"``, a Sérsic profile with a free index; ``"exponential"``,
        a Sérsic profile whose index is 1 inside the model, so that it has
        no index parameter; or ``"point_source"``, drawn through the PSF.
    flux : str
        Name of its flux.
    re, n, q, angle : str or None
        Names of its effective radius, free index, axis ratio and position
        angle; None where the component has no such parameter.
    """

    name: str
    kind: str
    flux: str
    re: str | None = None
    n: str | None = None
    q: str | None = None
    angle: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    """A model the graph implements.

    Attributes
    ----------
    name : str
        Registered name of the model.
    morphology : tuple of str
        Its morphology parameters, in the order of today's factory.
    components : tuple of ModelComponent
        Its components, in the order in which today's model sums them.
    """

    name: str
    morphology: tuple[str, ...]
    components: tuple[ModelComponent, ...]

    @property
    def extended(self) -> tuple[ModelComponent, ...]:
        """Return the components rendered through the window and convolutions."""
        return tuple(
            component
            for component in self.components
            if component.kind != "point_source"
        )

    @property
    def point_source(self) -> ModelComponent | None:
        """Return the point source of the model, or None."""
        found = [
            component
            for component in self.components
            if component.kind == "point_source"
        ]

        return found[0] if found else None

    @property
    def fluxes(self) -> tuple[str, ...]:
        """Return the names of every flux, in component order."""
        return tuple(component.flux for component in self.components)

    @property
    def indices(self) -> tuple[str, ...]:
        """Return the names of the free Sérsic indices, in component order."""
        return tuple(
            component.n for component in self.components if component.n is not None
        )

    @property
    def index_positions(self) -> tuple[int, ...]:
        """Return the positions of the free indices in :attr:`morphology`."""
        return tuple(self.morphology.index(name) for name in self.indices)


MODELS: dict[str, ModelSpec] = {
    "single_sersic": ModelSpec(
        name="single_sersic",
        morphology=("flux", "re", "n", "q", "theta", "x0", "y0"),
        components=(
            ModelComponent("sersic", "sersic", "flux", "re", "n", "q", "theta"),
        ),
    ),
    "double_sersic": ModelSpec(
        name="double_sersic",
        morphology=(
            "flux_bulge",
            "re_bulge",
            "n_bulge",
            "q_bulge",
            "theta_bulge",
            "flux_disk",
            "re_disk",
            "n_disk",
            "q_disk",
            "theta_disk",
            "x0",
            "y0",
        ),
        components=(
            ModelComponent(
                "bulge",
                "sersic",
                "flux_bulge",
                "re_bulge",
                "n_bulge",
                "q_bulge",
                "theta_bulge",
            ),
            ModelComponent(
                "disk",
                "sersic",
                "flux_disk",
                "re_disk",
                "n_disk",
                "q_disk",
                "theta_disk",
            ),
        ),
    ),
    "sersic_point_source": ModelSpec(
        name="sersic_point_source",
        morphology=(
            "flux_sersic",
            "re",
            "n",
            "q",
            "theta",
            "flux_point_source",
            "x0",
            "y0",
        ),
        components=(
            ModelComponent("sersic", "sersic", "flux_sersic", "re", "n", "q", "theta"),
            ModelComponent("point_source", "point_source", "flux_point_source"),
        ),
    ),
    "bulge_disk": ModelSpec(
        name="bulge_disk",
        morphology=(
            "flux_bulge",
            "re_bulge",
            "n_bulge",
            "q_bulge",
            "theta_bulge",
            "flux_disk",
            "re_disk",
            "q_disk",
            "theta_disk",
            "x0",
            "y0",
        ),
        components=(
            ModelComponent(
                "bulge",
                "sersic",
                "flux_bulge",
                "re_bulge",
                "n_bulge",
                "q_bulge",
                "theta_bulge",
            ),
            ModelComponent(
                "disk",
                "exponential",
                "flux_disk",
                "re_disk",
                None,
                "q_disk",
                "theta_disk",
            ),
        ),
    ),
}
"""The models the graph implements: their parameters in today's order, their
components and kinds, and (:attr:`ModelSpec.index_positions`) where their free
Sérsic indices sit. A model outside this table is refused."""

_MORPHOLOGY_CLASSES = {
    "single_sersic": SersicModel,
    "double_sersic": DoubleSersicModel,
    "bulge_disk": BulgeDiskModel,
}
"""The class of today's intrinsic model inside the ConvolvedModel."""

_KINDS = {
    "sersic": "sersic",
    "exponential": "exponential, n = 1",
    "point_source": "point source",
}
"""The kinds of component, in words, for the identity record."""

N_RANGE = (0.2, 6.0)
"""Sérsic indices the graph accepts. The upper end is that of today's
validated domain. The lower end is the lowest index at which the quadrature
was measured: there, and at every larger index measured, the cells left to
the Gauss-Legendre rule of order 8 beyond four exact rings erred by at most
1e-10 of the flux per fine cell."""

RE_MINIMUM = 1.0
"""Smallest effective radius, in native pixels, the graph accepts."""

Q_RANGE = (0.2, 1.0)
"""Axis ratios the graph accepts."""

GAUSSIAN_KERNEL_SIDE = 25
"""Side of the kernels of a Gaussian PSF: that of ``ConvolvedModel`` and of
the point-source renderer."""

DISC_INDEX = 1.0
"""Sérsic index of the exponential disc of ``bulge_disk``, a constant."""

HESSIAN_STEP = 1.0e-5
"""Step ``h`` of the differences of the Hessian in ``n``, relative to ``n``:
central differences where ``n - h`` and ``n + h`` both lie in ``N_RANGE``,
and the second-order one-sided difference with the same step where one of
them leaves it. Each free index of a model takes its own step."""

HESSIAN_METHOD = (
    "exact automatic differentiation in every parameter but n, with n held "
    "fixed; the row and column of n by central differences of the exact "
    "gradient in n, with the step h = 1e-5 n, where n - h and n + h lie in "
    "the range of n, and otherwise by the second-order one-sided difference "
    "of the exact gradient at n, n + h and n + 2h at the lower end of the "
    "range, or at n, n - h and n - 2h at its upper end"
)

_STENCIL_CENTRAL = 0
_STENCIL_BACKWARD = 1
_STENCIL_FORWARD = 2

GRAPH_CONVENTION = (
    "fixed graph of the effective-PSF rendering: the cells within r_core "
    "Chebyshev rings of the fine cell of the centre take their exact "
    "integrals by Gauss-Legendre quadrature along their edges, edge_nodes "
    "nodes on each half of an edge cut at the foot of the perpendicular, "
    "with the edge geometry in the detector frame and a linear extension "
    "below 1e-10 fine cell from the edge line; the other cells of the "
    "central block take the tensor Gauss-Legendre rule of order gl_order; "
    "b_n by six Newton steps in log b"
)

COMPOSITION_CONVENTION = (
    "the components are rendered on the same grids about the shared centre "
    "and summed before the window and the convolutions, in the order of "
    "today's models; a point source is added after"
)

STATUS_NONFINITE_PARAMETER = 1
STATUS_INVALID_PARAMETER = 2
STATUS_OUTSIDE_RANGE = 4
STATUS_NONFINITE_PIXEL = 8
STATUS_INVALID_QUADRATIC = 16


def _setting(value: Any, name: str, minimum: int, maximum: int | None) -> int:
    """Return a validated static integer setting."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")

    if value < minimum or (maximum is not None and value > maximum):
        upper = "" if maximum is None else f" and at most {maximum}"
        raise ValueError(f"{name} must be at least {minimum}{upper}; got {value}.")

    return int(value)


def _r_core_setting(value: Any) -> int | dict[str, int]:
    """Return ``r_core``: one integer, or a mapping from component to integer."""
    if not isinstance(value, Mapping):
        return _setting(value, "r_core", 0, sersic.BLOCK_HALF_WIDTH)

    rings = {}

    for name, rings_of in value.items():
        if not isinstance(name, str):
            raise TypeError(
                "r_core maps component names to integers; got the key "
                f"{name!r}."
            )

        rings[name] = _setting(
            rings_of,
            f"r_core of {name!r}",
            0,
            sersic.BLOCK_HALF_WIDTH,
        )

    return rings


def _component_rings(
    r_core: int | dict[str, int],
    spec: ModelSpec,
) -> dict[str, int]:
    """Return the exact rings of every Sérsic component, or refuse them."""
    names = [component.name for component in spec.extended]

    if isinstance(r_core, int):
        return {name: r_core for name in names}

    missing = [name for name in names if name not in r_core]
    unknown = [name for name in r_core if name not in names]

    if missing or unknown:
        raise ValueError(
            f"r_core gives the rings of {sorted(r_core)}; the Sérsic components "
            f"of {spec.name!r} are {names}: missing {missing}, unknown "
            f"{unknown}. Give one integer, or one per component."
        )

    return {name: r_core[name] for name in names}


def _check_support(
    name: str,
    spec: priors.PriorSpec,
    lowest: float,
    highest: float,
) -> None:
    """Refuse a prior whose support leaves the range of the graph."""
    lower, upper = spec.support

    if lower < lowest or upper > highest:
        raise ValueError(
            f"The prior of {name} has support [{lower:g}, {upper:g}], which "
            f"leaves [{lowest:g}, {highest:g}], the range in which the JAX "
            f"graph is validated. Give {name} a prior inside that range; a "
            "normal prior, whose support is unbounded, is refused here."
        )


def _psf_kind(psf: Any) -> str:
    """Return ``"empirical"`` or ``"gaussian"``, or refuse the PSF."""
    if type(psf) is GaussianPSF:
        return "gaussian"

    if type(psf) is EmpiricalPSF and psf.has_subpixel_kernels:
        return "empirical"

    raise ValueError(
        "The JAX likelihood implements an EmpiricalPSF with sub-pixel kernels "
        f"or a GaussianPSF; this problem's PSF is {type(psf).__name__}"
        + (
            " without sub-pixel kernels"
            if type(psf) is EmpiricalPSF
            else ""
        )
        + ". Build the empirical PSF with its sub-pixel kernels."
    )


def _read_factory(
    problem: ImageInferenceProblem,
) -> tuple[ObservedModelFactory, ModelSpec]:
    """Return the problem's model factory and its model, or refuse them."""
    if problem.psf is not None:
        raise ValueError(
            "This problem convolves the rendered image with its own PSF; the "
            "JAX likelihood implements only the PSF bound to the model. Bind "
            "the PSF to the model factory and build the problem without one."
        )

    factory = problem.model_factory

    if type(factory) is not ObservedModelFactory:
        raise ValueError(
            "The JAX likelihood reads the production model factory, "
            f"ObservedModelFactory; this problem's factory is "
            f"{type(factory).__name__}. Build the problem with it."
        )

    spec = MODELS.get(factory.model_name)

    if spec is None:
        implemented = [repr(name) for name in MODELS]
        raise ValueError(
            "The JAX likelihood implements the models "
            f"{', '.join(implemented[:-1])} and {implemented[-1]}; this "
            f"problem fits {factory.model_name!r}. Fit it with today's "
            "likelihood."
        )

    if tuple(factory.morphology_parameter_names) != spec.morphology:
        raise ValueError(
            f"Today's factory of {spec.name!r} takes the parameters "
            f"{list(factory.morphology_parameter_names)}; the JAX graph was "
            f"written for {list(spec.morphology)}."
        )

    if factory.background_model not in ("constant", "plane"):
        raise ValueError(
            "The JAX likelihood implements the constant and plane backgrounds; "
            f"this problem's background is {factory.background_model!r}."
        )

    if factory.psf is None:
        raise ValueError(
            "This problem's model factory binds no PSF; the JAX likelihood "
            "needs the PSF bound at construction."
        )

    return factory, spec


def _read_likelihood(problem: ImageInferenceProblem):
    """Return the problem's likelihood, or refuse it."""
    likelihood = problem.likelihood

    if type(likelihood) is not VecchiaCorrelatedGaussianImageLikelihood:
        raise ValueError(
            "The JAX likelihood implements the correlated Gaussian likelihood "
            "with the nearest-neighbour factorization, "
            "VecchiaCorrelatedGaussianImageLikelihood; this problem's is "
            f"{type(likelihood).__name__}."
        )

    if not likelihood.include_normalization:
        raise ValueError(
            "This likelihood leaves out its normalization; every fit needs the "
            "completely normalized likelihood. Build it with "
            "include_normalization=True."
        )

    if len(likelihood.image_shape) != 2:
        raise ValueError("The JAX likelihood needs a two-dimensional image.")

    return likelihood


def _read_priors(
    problem: ImageInferenceProblem,
    factory: ObservedModelFactory,
    spec: ModelSpec,
) -> tuple[tuple[str, ...], tuple[priors.PriorSpec, ...]]:
    """Return the sampled names and their prior constants, or refuse them."""
    for parameter in problem.parameters.all_parameters:
        priors.prior_spec(parameter.name, parameter.prior)

    names = tuple(problem.parameter_names)
    expected = tuple(factory.parameter_names)
    unknown = [name for name in names if name not in expected]
    missing = [name for name in expected if name not in names]

    if unknown or missing:
        raise ValueError(
            f"The parameters of this problem, {list(names)}, are not those of "
            f"the model and background, {list(expected)}: unknown {unknown}, "
            f"missing {missing}."
        )

    specs = tuple(
        priors.prior_spec(parameter.name, parameter.prior)
        for parameter in problem.parameters.parameters
    )
    index = {name: position for position, name in enumerate(names)}

    for component in spec.extended:
        if component.n is not None:
            _check_support(component.n, specs[index[component.n]], *N_RANGE)

        _check_support(component.re, specs[index[component.re]], RE_MINIMUM, np.inf)
        _check_support(component.q, specs[index[component.q]], *Q_RANGE)

    return names, specs


def _today_models(
    factory: ObservedModelFactory,
    spec: ModelSpec,
    shape: tuple[int, int],
) -> tuple[ConvolvedModel, Any]:
    """Return today's convolved model and observed source, built by the factory.

    The parameter values only make the objects valid; the graph reads their
    constants (kernels, sub-pixel convolution, the disc's ``b_n``).
    """
    values: dict[str, float] = {}

    for component in spec.components:
        values[component.flux] = 1.0

        for name, value in (
            (component.re, 1.0),
            (component.n, 1.0),
            (component.q, 1.0),
            (component.angle, 0.0),
        ):
            if name is not None:
                values[name] = value

    values["x0"] = 0.5 * (shape[1] - 1)
    values["y0"] = 0.5 * (shape[0] - 1)
    values.update({name: 0.0 for name in factory.background_parameter_names})
    observed = factory(**values)

    if type(observed) is not BackgroundAppliedModel:
        raise ValueError(
            "The model factory did not build a background applied to a source "
            "model; the JAX likelihood implements that model only."
        )

    source = observed.model

    if spec.point_source is not None:
        if (
            type(source) is not ObservedCompositeModel
            or type(source.extended_model) is not SersicModel
            or list(source.point_sources) != [spec.point_source.name]
            or type(source.point_sources[spec.point_source.name])
            is not PointSourceModel
            or type(source.extended_renderer) is not ConvolvedModel
            or type(source.point_source_renderer) is not PSFPointSourceRenderer
        ):
            raise ValueError(
                "The model factory did not build a background applied to an "
                "ObservedCompositeModel of one SersicModel and one "
                f"PointSourceModel named {spec.point_source.name!r}; the JAX "
                "likelihood implements that model only."
            )

        return source.extended_renderer, source

    morphology = _MORPHOLOGY_CLASSES[spec.name]

    if type(source) is not ConvolvedModel or type(source.model) is not morphology:
        raise ValueError(
            "The model factory did not build a background applied to a "
            f"ConvolvedModel of a {morphology.__name__}; the JAX likelihood "
            "implements that model only."
        )

    model = source.model

    if spec.name == "double_sersic" and (
        model.sky != 0.0
        or type(model.bulge) is not SersicModel
        or type(model.disk) is not SersicModel
    ):
        raise ValueError(
            "The JAX likelihood implements a DoubleSersicModel of two "
            "SersicModel components without a constant level."
        )

    if spec.name == "bulge_disk" and (
        type(model.bulge) is not SersicModel
        or type(model.disk) is not ExponentialComponent
        or model.disk.n != DISC_INDEX
    ):
        raise ValueError(
            "The JAX likelihood implements a BulgeDiskModel of a SersicModel "
            "bulge and an ExponentialComponent disc of index 1."
        )

    return source, source


def _render_constants(
    convolved: ConvolvedModel,
    kind: str,
    shape: tuple[int, int],
    margin: int,
) -> tuple[effective.RenderConstants, dict[str, np.ndarray]]:
    """Return the rendering constants read from today's convolved model."""
    psf = convolved.psf

    if kind == "gaussian":
        if convolved.kernel_size != GAUSSIAN_KERNEL_SIDE:
            raise ValueError(
                "The JAX likelihood implements Gaussian kernels of side "
                f"{GAUSSIAN_KERNEL_SIDE}; this model uses "
                f"{convolved.kernel_size}."
            )

        kernel = psf.kernel(size=convolved.kernel_size)
    else:
        kernel = psf.kernel()

    kernel = np.asarray(kernel, dtype=float)
    side = int(kernel.shape[0])

    if kernel.ndim != 2 or kernel.shape[1] != side or side % 2 != 1:
        raise ValueError(
            "The JAX likelihood needs a square native kernel of odd side; got "
            f"shape {kernel.shape}."
        )

    normalized = kernel / kernel.sum()
    extended_shape, _, pad_y, pad_x = convolved._extended_domain(shape)

    if (pad_y, pad_x) != (side // 2, side // 2):
        raise ValueError("The extended domain does not match the kernel side.")

    transform = _PaddedKernelTransform(normalized, extended_shape)

    if transform.crop[0].start != (side - 1) // 2:
        raise ValueError("The crop of the native convolution is not centred.")

    convolution = convolved._fine_convolution()

    if (
        convolution.factor != SUBPIXEL_FACTOR
        or convolution.box != 2 * WINDOW_HALF + 1
        or convolution.size != side
    ):
        raise ValueError(
            "The sub-pixel convolution does not match the native kernel and "
            "the box of the window."
        )

    spectra = np.asarray(convolution._spectra)
    kernel_transform = np.asarray(transform.kernel_transform)
    constants = effective.RenderConstants(
        shape=shape,
        kernel_side=side,
        margin=margin,
        fft_shape=tuple(int(value) for value in transform.fft_shape),
        native_transform=_backend.constant(kernel_transform, name="kernel transform"),
        polyphase_spectra=_backend.constant(spectra, name="polyphase spectra"),
        polyphase_length=int(convolution._length),
        polyphase_samples=int(convolution.samples),
    )

    return constants, {
        "native_kernel": normalized,
        "kernel_transform": kernel_transform,
        "polyphase_spectra": spectra,
    }


def _disc_bn(convolved: ConvolvedModel, spec: ModelSpec) -> float | None:
    """Return ``b_n`` of the exponential disc as today's object gives it."""
    if not any(component.kind == "exponential" for component in spec.extended):
        return None

    return float(convolved.model.disk.bn)


def _point_source_constants(
    observed: Any,
    spec: ModelSpec,
    kind: str,
    render_constants: effective.RenderConstants,
) -> tuple[point_source.PointSourceConstants | None, dict[str, np.ndarray]]:
    """Return the constants of the point source, or refuse its kernel."""
    if spec.point_source is None:
        return None, {}

    renderer = observed.point_source_renderer

    if kind == "gaussian":
        side = int(renderer.kernel_size)

        if side != GAUSSIAN_KERNEL_SIDE:
            raise ValueError(
                "The JAX likelihood implements Gaussian kernels of side "
                f"{GAUSSIAN_KERNEL_SIDE}; this point source uses {side}."
            )
    else:
        side = int(np.shape(renderer.psf.subpixel_kernels)[-1])

    if side != render_constants.kernel_side:
        raise ValueError(
            f"The point-source kernel has side {side} and the native kernel "
            f"{render_constants.kernel_side}; the JAX likelihood places the "
            "point source on the canvas of the native kernel, so they must "
            "be equal."
        )

    return point_source.point_source_constants(renderer.psf, kind, side)


def _background(kind: str, shape: tuple[int, int], index: dict[str, int]):
    """Return the residual background of the stamp and its constant grids."""
    level = index["background_level"]

    if kind == "constant":

        def constant_background(theta: jax.Array) -> jax.Array:
            return jnp.full(shape, theta[level])

        return constant_background, {}

    rows, columns = shape
    y, x = np.indices(shape, dtype=float)
    x_offsets = x - 0.5 * (columns - 1)
    y_offsets = y - 0.5 * (rows - 1)
    x_grid = _backend.constant(x_offsets, name="plane x offsets")
    y_grid = _backend.constant(y_offsets, name="plane y offsets")
    gradient_x = index["background_gradient_x"]
    gradient_y = index["background_gradient_y"]

    def plane_background(theta: jax.Array) -> jax.Array:
        return theta[level] + theta[gradient_x] * x_grid + theta[gradient_y] * y_grid

    return plane_background, {"plane_x": x_offsets, "plane_y": y_offsets}


class JaxLikelihood:
    """The JAX functions of one image inference problem.

    Every function takes float64 arrays, refuses other dtypes, and works
    under ``jax.jit``, ``jax.vmap`` and differentiation. Built by
    :func:`build`; see the module docstring for the status bits.

    Attributes
    ----------
    parameter_names : tuple of str
        Parameters in the problem's sampling order.
    """

    def __init__(self, *, parameter_names, functions, identity) -> None:
        self.parameter_names = tuple(parameter_names)
        self._functions = functions
        self._identity = identity

    @property
    def identity(self) -> dict[str, Any]:
        """Return the identity record of the graph.

        The SHA-256 of every constant, the rendering conventions, the model
        and its components, the static settings ``r_core``, ``gl_order`` and
        ``edge_nodes``, the validated ranges, the margin, and the method and
        step of the Hessian.
        """
        return copy.deepcopy(self._identity)

    def _theta(self, theta: Any) -> jax.Array:
        return _backend.as_float64(
            theta,
            name="theta",
            shape=(len(self.parameter_names),),
        )

    def log_likelihood(self, theta: Any) -> jax.Array:
        """Return ``log L(theta)``, NaN when the status is not zero."""
        return self._functions["log_likelihood"](self._theta(theta))

    def value_and_grad(self, theta: Any) -> tuple[jax.Array, jax.Array]:
        """Return ``log L(theta)`` and its exact gradient.

        Both are NaN when the status is not zero.
        """
        return self._functions["value_and_grad"](self._theta(theta))

    def hessian(self, theta: Any) -> jax.Array:
        """Return the Hessian of ``log L`` at ``theta``.

        The block of every parameter but the free Sérsic indices is the exact
        Hessian by automatic differentiation, with the indices held fixed:
        JAX has no second derivative of the incomplete gamma function in its
        shape. The row and column of each index ``n`` are one vector, so the
        matrix is symmetric: a difference of the exact gradient ``g`` in
        ``n`` alone with the step ``h = 1e-5 n``. Where ``n - h`` and
        ``n + h``, as rounded, both lie in ``N_RANGE``, it is the central
        difference ``(g(n + h) - g(n - h)) / ((n + h) - (n - h))``. Where one
        of them leaves the range, near its ends, it is the derivative at
        ``n`` of the parabola through the gradient at ``n`` and at two nodes
        on the side inside the range, ``n - h`` and ``n - 2h`` at the upper
        end or ``n + h`` and ``n + 2h`` at the lower end, as rounded: for
        evenly spaced nodes ``(3 g(n) - 4 g(n - h) + g(n - 2h)) / (2h)`` and
        ``(-3 g(n) + 4 g(n + h) - g(n + 2h)) / (2h)``. Both differences err
        at second order in ``h``. With two indices ``k`` and ``l``, the entry
        between them is the mean of its two estimates, the difference in
        ``k`` of the derivative in ``l`` and the difference in ``l`` of the
        derivative in ``k``. The matrix is NaN when the status at ``theta``
        is not zero; the row and column of an index are NaN when a node of
        its difference has a status that is not zero.
        """
        return self._functions["hessian"](self._theta(theta))

    def status(self, theta: Any) -> jax.Array:
        """Return the status bits of the evaluation at ``theta``, an int32."""
        return self._functions["status"](self._theta(theta))

    def batch_log_likelihood(self, thetas: Any) -> jax.Array:
        """Return ``log L`` at each row of an ``(m, d)`` array.

        The rows are evaluated in chunks of the size given at build time; a
        row whose status is not zero gives NaN.
        """
        vectors = _backend.as_float64(
            thetas,
            name="thetas",
            trailing=(len(self.parameter_names),),
        )

        return self._functions["batch_log_likelihood"](vectors)

    def prior_transform(self, unit: Any) -> jax.Array:
        """Return the parameters of a unit-cube vector, today's transforms."""
        return self._functions["prior_transform"](
            _backend.as_float64(
                unit,
                name="unit-cube vector",
                shape=(len(self.parameter_names),),
            )
        )

    def log_posterior_logit(
        self,
        z: Any,
        shift: Any = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the fast mode's ``log p(z)`` and its gradient in ``z``.

        ``u = expit(z)`` is shifted by ``shift`` modulo one on the cyclic
        coordinates of the problem (the other entries of ``shift`` are not
        used), mapped by the prior transforms, and
        ``log p(z) = log L(theta) + sum_i log[expit(z_i) (1 - expit(z_i))]``.
        Where ``expit`` rounds to 0 or 1 or ``z`` is not finite, ``log p`` is
        ``-inf``, as in the fast mode, and the gradient NaN; where the status
        of ``theta`` is not zero, both are NaN.
        """
        dimension = len(self.parameter_names)
        z = _backend.as_float64(z, name="z", shape=(dimension,))
        shift = (
            jnp.zeros(dimension, dtype=jnp.float64)
            if shift is None
            else _backend.as_float64(shift, name="shift", shape=(dimension,))
        )

        return self._functions["log_posterior_logit"](z, shift)

    def render_prediction(self, theta: Any) -> tuple[jax.Array, jax.Array]:
        """Return the model image and its source part at ``theta``.

        Both are NaN when a parameter is not finite, invalid or outside the
        validated range.
        """
        return self._functions["render_prediction"](self._theta(theta))

    def render_components(self, theta: Any) -> dict[str, jax.Array]:
        """Return the source image of each component at ``theta``.

        The keys are today's names of the components: ``"sersic"``,
        ``"bulge"`` and ``"disk"``, ``"point_source"``. Each Sérsic component
        passes alone through the window and the convolutions, and the point
        source is drawn alone, as today's ``render_components`` does; without
        the background. Every image is NaN when a parameter is not finite,
        invalid or outside the validated range.
        """
        return self._functions["render_components"](self._theta(theta))


def build(
    problem: Any,
    *,
    r_core: int | Mapping[str, int],
    gl_order: int,
    edge_nodes: int,
    chunk: int | None,
) -> JaxLikelihood:
    """Return the :class:`JaxLikelihood` of an image inference problem.

    See :func:`baymorph.experimental.jax_likelihood.build_jax_likelihood`.
    """
    _backend.require_x64()
    r_core = _r_core_setting(r_core)
    gl_order = _setting(gl_order, "gl_order", 1, None)
    edge_nodes = _setting(edge_nodes, "edge_nodes", 1, None)
    chunk = 1 if chunk is None else _setting(chunk, "chunk", 1, None)

    if not isinstance(problem, ImageInferenceProblem):
        raise TypeError(
            "build_jax_likelihood takes an ImageInferenceProblem; got "
            f"{type(problem).__name__}."
        )

    factory, spec = _read_factory(problem)
    rings = _component_rings(r_core, spec)
    kind = _psf_kind(factory.psf)
    likelihood = _read_likelihood(problem)
    shape = (int(likelihood.image_shape[0]), int(likelihood.image_shape[1]))
    names, specs = _read_priors(problem, factory, spec)
    index = {name: position for position, name in enumerate(names)}
    x_reach = specs[index["x0"]].reach
    y_reach = specs[index["y0"]].reach
    margin = effective.required_margin(
        shape,
        (min(y_reach), max(y_reach)),
        (min(x_reach), max(x_reach)),
    )
    convolved, observed = _today_models(factory, spec, shape)
    render_constants, render_arrays = _render_constants(
        convolved,
        kind,
        shape,
        margin,
    )
    disc_bn = _disc_bn(convolved, spec)
    point_constants, point_arrays = _point_source_constants(
        observed,
        spec,
        kind,
        render_constants,
    )
    noise_constants = noise.noise_constants(likelihood)
    background, background_arrays = _background(
        factory.background_model,
        shape,
        index,
    )
    renderers = {
        component.name: effective.make_component_renderer(
            render_constants,
            r_core=rings[component.name],
            gl_order=gl_order,
            edge_nodes=edge_nodes,
        )
        for component in spec.extended
    }
    shared = effective.make_shared_renderer(render_constants)
    point_renderer = (
        None
        if point_constants is None
        else point_source.make_point_source_renderer(point_constants, shape, margin)
    )
    transform = priors.make_prior_transform(specs)
    cyclic = np.zeros(len(names), dtype=bool)
    cyclic[list(problem.cyclic_coordinates)] = True
    reference = np.asarray(
        problem.parameters.transform(np.full(len(names), 0.5)),
        dtype=np.float64,
    )

    for name in spec.fluxes:
        if not reference[index[name]] > 0.0:
            reference[index[name]] = 1.0

    functions = _functions(
        names=names,
        index=index,
        spec=spec,
        renderers=renderers,
        shared=shared,
        point_renderer=point_renderer,
        disc_bn=disc_bn,
        centre_range=render_constants.centre_range(),
        background=background,
        noise_constants=noise_constants,
        transform=transform,
        cyclic=cyclic,
        reference=_backend.constant(reference, name="reference parameters"),
        chunk=chunk,
    )
    _check_output_dtypes(functions, len(names), chunk)
    identity = _identity_record(
        names=names,
        specs=specs,
        spec=spec,
        kind=kind,
        psf=factory.psf,
        background_model=factory.background_model,
        shape=shape,
        margin=margin,
        rings=rings,
        gl_order=gl_order,
        edge_nodes=edge_nodes,
        chunk=chunk,
        reference=reference,
        cyclic=cyclic,
        render_arrays=render_arrays,
        background_arrays=background_arrays,
        disc_bn=disc_bn,
        point_constants=point_constants,
        point_arrays=point_arrays,
        likelihood=likelihood,
        noise_constants=noise_constants,
    )

    return JaxLikelihood(
        parameter_names=names,
        functions=functions,
        identity=identity,
    )


def _n_stencil(index_value: Any, step: Any) -> tuple[jax.Array, ...]:
    """Return the rule of the difference in ``n`` and its two nodes but ``n``.

    Parameters
    ----------
    index_value : float or jax.Array
        The Sérsic index ``n`` at which the Hessian is taken.
    step : float or jax.Array
        The step ``h``, ``HESSIAN_STEP * n``.

    Returns
    -------
    rule : jax.Array
        ``_STENCIL_CENTRAL`` when ``n - h`` and ``n + h``, as rounded, both
        lie in ``N_RANGE``; otherwise ``_STENCIL_BACKWARD`` when ``n + h``
        lies above it and ``_STENCIL_FORWARD`` when ``n - h`` lies below it.
    first, second : jax.Array
        The nodes besides ``n``: ``n + h`` and ``n - h`` for the central
        rule, ``n - h`` and ``n - 2h`` backward, ``n + h`` and ``n + 2h``
        forward. ``2h`` is exact, so each node is rounded once.
    """
    index_value = jnp.asarray(index_value, dtype=jnp.float64)
    step = jnp.asarray(step, dtype=jnp.float64)
    plus = index_value + step
    minus = index_value - step
    central = jnp.logical_and(minus >= N_RANGE[0], plus <= N_RANGE[1])
    backward = jnp.logical_and(jnp.logical_not(central), plus > N_RANGE[1])
    rule = jnp.where(
        central,
        _STENCIL_CENTRAL,
        jnp.where(backward, _STENCIL_BACKWARD, _STENCIL_FORWARD),
    )
    first = jnp.where(backward, minus, plus)
    second = jnp.where(
        central,
        minus,
        jnp.where(backward, index_value - 2.0 * step, index_value + 2.0 * step),
    )

    return rule, first, second


def _index_column(
    theta: jax.Array,
    position: int,
    value_and_gradient,
) -> tuple[jax.Array, jax.Array]:
    """Return the Hessian column of a free Sérsic index, and whether it holds.

    The difference of the exact gradient in the index at ``position`` alone,
    by the rule of :func:`_n_stencil`: the central quotient, or the
    derivative at the index of the parabola through the gradient there and at
    the two nodes, each product kept rounded before the sum. Only the branch
    taken runs. The column holds when the status at both nodes is zero.
    """
    here = theta[position]
    step = HESSIAN_STEP * here
    rule, first, second = _n_stencil(here, step)
    _, gradient_first, status_first = value_and_gradient(theta.at[position].set(first))
    _, gradient_second, status_second = value_and_gradient(
        theta.at[position].set(second)
    )

    def central_column() -> jax.Array:
        return _central_difference(first, second, gradient_first, gradient_second)

    def one_sided_column() -> jax.Array:
        gradient_here = value_and_gradient(theta)[1]

        return _one_sided_difference(
            here,
            first,
            second,
            gradient_here,
            gradient_first,
            gradient_second,
        )

    # Only the branch taken runs, so inside the range the column costs the
    # two gradients of the central difference.
    column = jax.lax.cond(
        rule == _STENCIL_CENTRAL,
        central_column,
        one_sided_column,
    )

    return column, (status_first == 0) & (status_second == 0)


def _central_difference(first, second, gradient_first, gradient_second):
    """Return the central quotient of the gradient between two nodes."""
    return (gradient_first - gradient_second) / (first - second)


def _one_sided_difference(
    here,
    first,
    second,
    gradient_here,
    gradient_first,
    gradient_second,
):
    """Return the derivative at ``here`` of the parabola through the gradients.

    The parabola passes through the gradients at ``here`` and at the two nodes;
    each product is rounded before it is summed.
    """
    weight_here = (2.0 * here - first - second) / ((here - first) * (here - second))
    weight_first = (here - second) / ((first - here) * (first - second))
    weight_second = (here - first) / ((second - here) * (second - first))

    return (
        _backend.keep_rounded(weight_here * gradient_here)
        + _backend.keep_rounded(weight_first * gradient_first)
        + _backend.keep_rounded(weight_second * gradient_second)
    )


def _index_columns(
    theta: jax.Array,
    positions: tuple[int, ...],
    value_and_gradient,
) -> list[tuple[jax.Array, jax.Array]]:
    """Return the Hessian columns of several free Sérsic indices.

    Each column is that of :func:`_index_column` for its index: the
    difference of the exact gradient in that index alone, with its own step,
    by the rule of :func:`_n_stencil`, through :func:`_central_difference` or
    :func:`_one_sided_difference`. The gradients at the two nodes of every
    index and at ``theta`` are taken by one map, so the graph holds one
    gradient instead of three per index; both differences are then formed
    and the rule selects one, so a column costs the gradient at ``theta``
    even inside the range.
    """
    stencils = []
    nodes = []

    for position in positions:
        here = theta[position]
        rule, first, second = _n_stencil(here, HESSIAN_STEP * here)
        stencils.append((here, rule, first, second))
        nodes += [theta.at[position].set(first), theta.at[position].set(second)]

    nodes.append(theta)
    _, gradients, statuses = jax.lax.map(value_and_gradient, jnp.stack(nodes))
    columns = []

    for slot, (here, rule, first, second) in enumerate(stencils):
        gradient_first = gradients[2 * slot]
        gradient_second = gradients[2 * slot + 1]
        central = _central_difference(first, second, gradient_first, gradient_second)
        one_sided = _one_sided_difference(
            here,
            first,
            second,
            gradients[-1],
            gradient_first,
            gradient_second,
        )
        columns.append(
            (
                jnp.where(rule == _STENCIL_CENTRAL, central, one_sided),
                (statuses[2 * slot] == 0) & (statuses[2 * slot + 1] == 0),
            )
        )

    return columns


def _any_of(conditions: list[jax.Array]) -> jax.Array:
    """Return the conditions combined by ``|``, left to right."""
    combined = conditions[0]

    for condition in conditions[1:]:
        combined = combined | condition

    return combined


def _functions(
    *,
    names,
    index,
    spec,
    renderers,
    shared,
    point_renderer,
    disc_bn,
    centre_range,
    background,
    noise_constants,
    transform,
    cyclic,
    reference,
    chunk,
) -> dict[str, Any]:
    """Return the jitted functions of the likelihood."""
    x0, y0 = index["x0"], index["y0"]
    lowest_row, highest_row, lowest_column, highest_column = centre_range
    dimension = len(names)
    # Positions of the free Sérsic indices in the sampling order; each
    # extended component carries the slot of its index among them, or None.
    free = tuple(index[name] for name in spec.indices)
    extended = tuple(
        (
            component.name,
            index[component.flux],
            index[component.re],
            None if component.n is None else spec.indices.index(component.n),
            index[component.q],
            index[component.angle],
        )
        for component in spec.extended
    )
    point_flux = (
        None if spec.point_source is None else index[spec.point_source.flux]
    )

    # The Sérsic indices enter as their own argument, so that the Hessian can
    # hold them fixed: a vector that carries n, even with a zero tangent,
    # would differentiate b_n twice, which JAX cannot do.
    def parameter_status(theta: jax.Array, index_values) -> jax.Array:
        finite = jnp.all(jnp.isfinite(theta))

        for value in index_values:
            finite = finite & jnp.isfinite(value)

        invalid = []

        for _, flux, re, slot, q, _ in extended:
            invalid.append(theta[flux] <= 0.0)
            invalid.append(theta[re] <= 0.0)

            if slot is not None:
                invalid.append(index_values[slot] <= 0.0)

            invalid.append(theta[q] <= 0.0)
            invalid.append(theta[q] > 1.0)

        if point_flux is not None:
            invalid.append(theta[point_flux] <= 0.0)

        row = jnp.floor(theta[y0] + 0.5)
        column = jnp.floor(theta[x0] + 0.5)
        outside = []

        for _, _, re, slot, q, _ in extended:
            if slot is not None:
                outside.append(index_values[slot] < N_RANGE[0])
                outside.append(index_values[slot] > N_RANGE[1])

            outside.append(theta[re] < RE_MINIMUM)
            outside.append(theta[q] < Q_RANGE[0])

        outside += [
            row < lowest_row,
            row > highest_row,
            column < lowest_column,
            column > highest_column,
        ]

        return (
            jnp.where(finite, 0, STATUS_NONFINITE_PARAMETER)
            | jnp.where(_any_of(invalid), STATUS_INVALID_PARAMETER, 0)
            | jnp.where(_any_of(outside), STATUS_OUTSIDE_RANGE, 0)
        ).astype(jnp.int32)

    def quantities_of(safe: jax.Array, safe_indices):
        # Each Sérsic component with its renderer and its quantities.
        components = []

        for name, flux, re, slot, q, angle in extended:
            if slot is None:
                # The exponential disc: index 1 and today's b_1, constants.
                n = jnp.asarray(DISC_INDEX, dtype=jnp.float64)
                bn = jnp.asarray(disc_bn, dtype=jnp.float64)
            else:
                n = safe_indices[slot]
                bn = sersic.sersic_bn(n)

            components.append(
                (
                    renderers[name],
                    effective.sersic_quantities(
                        safe[flux],
                        safe[re],
                        n,
                        safe[q],
                        safe[angle],
                        bn,
                    ),
                )
            )

        return components

    def source_image(safe: jax.Array, safe_indices) -> jax.Array:
        image = effective.render_source(
            quantities_of(safe, safe_indices),
            shared,
            safe[x0],
            safe[y0],
        )

        if point_flux is not None:
            image = image + point_renderer(safe[point_flux], safe[x0], safe[y0])

        return image

    def safe_values(theta: jax.Array, index_values, valid: jax.Array):
        safe = jnp.where(valid, theta, reference)
        safe_indices = tuple(
            jnp.where(valid, value, reference[position])
            for value, position in zip(index_values, free, strict=True)
        )

        return safe, safe_indices

    def evaluate_at_indices(theta: jax.Array, index_values):
        status = parameter_status(theta, index_values)
        valid = status == 0
        safe, safe_indices = safe_values(theta, index_values, valid)
        source = source_image(safe, safe_indices)
        model = source + background(safe)
        pixels_finite = jnp.all(jnp.isfinite(model)) & jnp.all(jnp.isfinite(source))
        value, terms_valid = noise.log_likelihood(noise_constants, model, source)
        status = (
            status
            | jnp.where(pixels_finite, 0, STATUS_NONFINITE_PIXEL)
            | jnp.where(terms_valid, 0, STATUS_INVALID_QUADRATIC)
        ).astype(jnp.int32)

        return value, (status, model, source)

    def evaluate(theta: jax.Array):
        return evaluate_at_indices(theta, tuple(theta[position] for position in free))

    def masked_value(theta: jax.Array) -> jax.Array:
        value, (status, _, _) = evaluate(theta)

        return jnp.where(status == 0, value, jnp.nan)

    def value_and_gradient(theta: jax.Array):
        (value, (status, _, _)), gradient = jax.value_and_grad(
            evaluate,
            has_aux=True,
        )(theta)
        valid = status == 0

        return (
            jnp.where(valid, value, jnp.nan),
            jnp.where(valid, gradient, jnp.nan),
            status,
        )

    rest = np.array(
        [position for position in range(dimension) if position not in free]
    )

    def hessian(theta: jax.Array) -> jax.Array:
        def value_without_indices(values: jax.Array) -> jax.Array:
            return evaluate_at_indices(
                theta.at[rest].set(values),
                tuple(theta[position] for position in free),
            )[0]

        gradient_without_indices = jax.grad(value_without_indices)
        origin = theta[rest]

        def column_of(direction: jax.Array) -> jax.Array:
            return jax.jvp(gradient_without_indices, (origin,), (direction,))[1]

        # One column at a time, forward over reverse: the memory of one
        # gradient instead of one per parameter. The map stacks the columns
        # as rows.
        block = jax.lax.map(column_of, jnp.eye(rest.size, dtype=jnp.float64)).T

        if len(free) == 1:
            columns = [_index_column(theta, free[0], value_and_gradient)]
        else:
            columns = _index_columns(theta, free, value_and_gradient)

        matrix = jnp.zeros((dimension, dimension), dtype=jnp.float64)
        matrix = matrix.at[np.ix_(rest, rest)].set(block)

        for position, (column, _) in zip(free, columns, strict=True):
            matrix = matrix.at[:, position].set(column)
            matrix = matrix.at[position, :].set(column)

        # Between two indices: the mean of the difference in the one of the
        # derivative in the other, and the converse.
        for slot, position in enumerate(free):
            for other_slot in range(slot + 1, len(free)):
                other = free[other_slot]
                estimate = columns[slot][0][other]
                converse = columns[other_slot][0][position]
                entry = 0.5 * (estimate + converse)
                matrix = matrix.at[position, other].set(entry)
                matrix = matrix.at[other, position].set(entry)

        status = evaluate(theta)[1][0]

        for position, (_, stencil_valid) in zip(free, columns, strict=True):
            in_index = np.zeros((dimension, dimension), dtype=bool)
            in_index[position, :] = True
            in_index[:, position] = True
            matrix = jnp.where(
                jnp.asarray(in_index) & ~stencil_valid,
                jnp.nan,
                matrix,
            )

        return jnp.where(status == 0, matrix, jnp.nan)

    def status_only(theta: jax.Array) -> jax.Array:
        return evaluate(theta)[1][0]

    def prediction(theta: jax.Array):
        _, (_, model, source) = evaluate(theta)
        valid = (
            parameter_status(theta, tuple(theta[position] for position in free)) == 0
        )

        return jnp.where(valid, model, jnp.nan), jnp.where(valid, source, jnp.nan)

    def component_images(theta: jax.Array) -> dict[str, jax.Array]:
        index_values = tuple(theta[position] for position in free)
        valid = parameter_status(theta, index_values) == 0
        safe, safe_indices = safe_values(theta, index_values, valid)
        images = {
            name: effective.render_source([component], shared, safe[x0], safe[y0])
            for (name, *_), component in zip(
                extended,
                quantities_of(safe, safe_indices),
                strict=True,
            )
        }

        if point_flux is not None:
            images[spec.point_source.name] = point_renderer(
                safe[point_flux],
                safe[x0],
                safe[y0],
            )

        return {
            name: jnp.where(valid, image, jnp.nan) for name, image in images.items()
        }

    def logit_posterior(z: jax.Array, shift: jax.Array):
        unit, inside = priors.logit_cube(z, shift, cyclic)
        value, (status, _, _) = evaluate(transform(unit))
        value = jnp.where(status == 0, value, jnp.nan)

        return (
            jnp.where(inside, value + priors.log_jacobian(z), -jnp.inf),
            (inside, status),
        )

    def logit_value_and_gradient(z: jax.Array, shift: jax.Array):
        (value, (inside, status)), gradient = jax.value_and_grad(
            logit_posterior,
            has_aux=True,
        )(z, shift)

        return value, jnp.where(inside & (status == 0), gradient, jnp.nan)

    return {
        "log_likelihood": jax.jit(masked_value),
        "value_and_grad": jax.jit(lambda theta: value_and_gradient(theta)[:2]),
        "hessian": jax.jit(hessian),
        "status": jax.jit(status_only),
        "batch_log_likelihood": batch.chunked(masked_value, chunk, reference),
        "prior_transform": jax.jit(transform),
        "log_posterior_logit": jax.jit(logit_value_and_gradient),
        "render_prediction": jax.jit(prediction),
        "render_components": jax.jit(component_images),
    }


def _check_output_dtypes(functions: dict[str, Any], dimension: int, chunk: int):
    """Refuse a graph whose outputs are not float64 (the status: int32)."""
    vector = jax.ShapeDtypeStruct((dimension,), jnp.float64)
    arguments = {
        "batch_log_likelihood": (
            jax.ShapeDtypeStruct((chunk + 1, dimension), jnp.float64),
        ),
        "log_posterior_logit": (vector, vector),
    }

    for name, function in functions.items():
        outputs = jax.eval_shape(function, *arguments.get(name, (vector,)))
        expected = jnp.int32 if name == "status" else jnp.float64

        for leaf in jax.tree_util.tree_leaves(outputs):
            if leaf.dtype != expected:
                raise RuntimeError(
                    f"The JAX function {name} returns {leaf.dtype} instead of "
                    f"{jnp.dtype(expected)}; enable jax_enable_x64 before "
                    "building."
                )


def _hessian_method(indices: tuple[str, ...]) -> str:
    """Return the method of the Hessian in words, for the free indices."""
    if indices == ("n",):
        return HESSIAN_METHOD

    named = " and ".join(indices)
    method = (
        "exact automatic differentiation in every parameter but the Sérsic "
        f"{'indices' if len(indices) > 1 else 'index'} {named}, held fixed; "
        "the row and column of each index by central differences of the "
        "exact gradient in that index alone, with the step h = 1e-5 times "
        "the index, where the index minus h and plus h lie in the range of "
        "n, and otherwise by the second-order one-sided difference of the "
        "exact gradient at the index and at one and two steps inside the "
        "range"
    )

    if len(indices) > 1:
        method += (
            "; the entry between two indices is the mean of its two "
            "difference estimates"
        )

    return method


def _identity_record(
    *,
    names,
    specs,
    spec,
    kind,
    psf,
    background_model,
    shape,
    margin,
    rings,
    gl_order,
    edge_nodes,
    chunk,
    reference,
    cyclic,
    render_arrays,
    background_arrays,
    disc_bn,
    point_constants,
    point_arrays,
    likelihood,
    noise_constants,
) -> dict[str, Any]:
    """Return the identity record of the graph.

    For ``single_sersic`` the record is that of the single-Sérsic graph with
    the keys ``components``, ``free_indices``, ``composition_convention``,
    ``disc_bn`` and ``point_source`` added; ``r_core`` is the integer shared
    by every Sérsic component, or the mapping when they differ.
    """
    nodes, weights = np.polynomial.legendre.leggauss(edge_nodes)
    arrays = {
        **render_arrays,
        **background_arrays,
        **point_arrays,
        "edge_nodes": nodes,
        "edge_weights": weights,
        "valid_pixels": np.asarray(noise_constants.valid_flat),
        "data": np.asarray(noise_constants.data),
        "link_indices": np.asarray(noise_constants.link_indices),
        "link_weights": np.asarray(noise_constants.link_weights),
        "conditional_variances": np.asarray(noise_constants.conditional_variances),
        "reference_parameters": reference,
        "sixth_order_filter": np.asarray(sersic.SIXTH_ORDER_FILTER),
    }

    if noise_constants.noise is not None:
        arrays["noise"] = np.asarray(noise_constants.noise)

    if noise_constants.sky_variance is not None:
        arrays["sky_variance"] = np.asarray(noise_constants.sky_variance)

    if kind == "empirical":
        arrays["psf_kernel_array"] = np.asarray(psf.kernel_array, dtype=float)
        arrays["psf_subpixel_kernels"] = np.asarray(psf.subpixel_kernels, dtype=float)

    shared_rings = set(rings.values())
    r_core = next(iter(shared_rings)) if len(shared_rings) == 1 else dict(rings)
    point = None

    if point_constants is not None:
        point = {
            "psf": point_constants.kind,
            "kernel_side": point_constants.side,
            "rule": (
                point_source.EMPIRICAL_RULE
                if point_constants.kind == "empirical"
                else point_source.GAUSSIAN_RULE
            ),
        }

        if point_constants.kind == "empirical":
            point["scipy"] = str(scipy.__version__)
        else:
            point["sigma"] = point_constants.sigma

    return {
        "rendering_convention": RENDERING_CONVENTION,
        "graph_convention": GRAPH_CONVENTION,
        "model": spec.name,
        "psf": kind,
        "gaussian_fwhm": float(psf.fwhm) if kind == "gaussian" else None,
        "background": background_model,
        "image_shape": list(shape),
        "parameter_names": list(names),
        "cyclic_coordinates": [int(value) for value in np.flatnonzero(cyclic)],
        "priors": [
            {"name": name, "kind": prior.kind, "values": list(prior.values)}
            for name, prior in zip(names, specs, strict=True)
        ],
        "r_core": r_core,
        "gl_order": gl_order,
        "edge_nodes": edge_nodes,
        "edge_linear_distance": sersic.EDGE_LINEAR_DISTANCE,
        "bn_newton_steps": sersic.BN_NEWTON_STEPS,
        "n_range": list(N_RANGE),
        "re_minimum": RE_MINIMUM,
        "q_range": list(Q_RANGE),
        "margin": margin,
        "chunk": chunk,
        "hessian_method": _hessian_method(spec.indices),
        "hessian_step_relative": HESSIAN_STEP,
        "effective_gain": noise_constants.gain,
        "normalization": noise_constants.normalization,
        "correlation_logdet": float(likelihood.correlation_logdet),
        "correlation_kernel_sha256": _backend.array_sha256(
            likelihood.correlation_kernel
        ),
        "links_per_pixel": noise_constants.links,
        "constants_sha256": {
            name: _backend.array_sha256(values)
            for name, values in sorted(arrays.items())
        },
        "versions": _backend.versions(),
        "components": [
            {
                "name": component.name,
                "kind": _KINDS[component.kind],
                "parameters": [
                    name
                    for name in (
                        component.flux,
                        component.re,
                        component.n,
                        component.q,
                        component.angle,
                    )
                    if name is not None
                ],
                "r_core": rings.get(component.name),
            }
            for component in spec.components
        ],
        "free_indices": list(spec.indices),
        "composition_convention": COMPOSITION_CONVENTION,
        "disc_bn": (
            None
            if disc_bn is None
            else {"value": disc_bn, "hex": float(disc_bn).hex()}
        ),
        "point_source": point,
    }
