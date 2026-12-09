"""Build the JAX likelihood of one image inference problem.

The builder reads today's :class:`ImageInferenceProblem`: its production model
factory (model, background, PSF), its likelihood object and its priors. It
refuses anything the graph does not implement, takes every constant from
today's objects through today's NumPy code, and returns a
:class:`JaxLikelihood`.

Status bits. Inside a compiled function nothing can raise, so every
evaluation computes an integer status, zero when the evaluation is valid:

- 1: a parameter is not finite;
- 2: a parameter is invalid (flux, ``re`` or ``n`` not positive, ``q``
  outside ``(0, 1]``);
- 4: a parameter lies outside the range in which the graph is validated
  (``n`` outside ``N_RANGE``, ``re`` below ``RE_MINIMUM``, ``q`` below the
  lower end of ``Q_RANGE``, or a centre beyond the margin the graph was
  built with);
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
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from baymorph.experimental.jax_likelihood import (
    _backend,
    batch,
    effective,
    noise,
    priors,
    sersic,
)
from baymorph.fitting.image_problem import ImageInferenceProblem
from baymorph.fitting.model_factories import ObservedModelFactory
from baymorph.likelihood.vecchia_gaussian import (
    VecchiaCorrelatedGaussianImageLikelihood,
)
from baymorph.observation.background import BackgroundAppliedModel
from baymorph.observation.convolved import ConvolvedModel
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
    "GRAPH_CONVENTION",
    "HESSIAN_METHOD",
    "HESSIAN_STEP",
    "JaxLikelihood",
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

MODEL_NAME = "single_sersic"
MORPHOLOGY = ("flux", "re", "n", "q", "theta", "x0", "y0")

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
"""Side of the kernels of a Gaussian PSF: that of ``ConvolvedModel``."""

HESSIAN_STEP = 1.0e-5
"""Step ``h`` of the differences of the Hessian in ``n``, relative to ``n``:
central differences where ``n - h`` and ``n + h`` both lie in ``N_RANGE``,
and the second-order one-sided difference with the same step where one of
them leaves it."""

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


def _read_factory(problem: ImageInferenceProblem) -> ObservedModelFactory:
    """Return the problem's model factory, or refuse it."""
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

    if factory.model_name != MODEL_NAME:
        raise ValueError(
            f"The JAX likelihood implements the model {MODEL_NAME!r} only; this "
            f"problem fits {factory.model_name!r}. Fit it with today's "
            "likelihood."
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

    return factory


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
    _check_support("n", specs[index["n"]], *N_RANGE)
    _check_support("re", specs[index["re"]], RE_MINIMUM, np.inf)
    _check_support("q", specs[index["q"]], *Q_RANGE)

    return names, specs


def _today_convolved_model(
    factory: ObservedModelFactory,
    shape: tuple[int, int],
) -> ConvolvedModel:
    """Return today's convolved model, built by the factory, for its constants."""
    values = {
        "flux": 1.0,
        "re": 1.0,
        "n": 1.0,
        "q": 1.0,
        "theta": 0.0,
        "x0": 0.5 * (shape[1] - 1),
        "y0": 0.5 * (shape[0] - 1),
    }
    values.update({name: 0.0 for name in factory.background_parameter_names})
    observed = factory(**values)

    if type(observed) is not BackgroundAppliedModel or type(
        observed.model
    ) is not ConvolvedModel:
        raise ValueError(
            "The model factory did not build a background applied to a "
            "ConvolvedModel; the JAX likelihood implements that model only."
        )

    return observed.model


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

        The SHA-256 of every constant, the rendering conventions, the static
        settings ``r_core``, ``gl_order`` and ``edge_nodes``, the validated
        ranges, the margin, and the method and step of the Hessian.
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

        The block of every parameter but ``n`` is the exact Hessian by
        automatic differentiation, with ``n`` held fixed: JAX has no second
        derivative of the incomplete gamma function in its shape. The row and
        column of ``n`` are one vector, so the matrix is symmetric: a
        difference of the exact gradient ``g`` in ``n`` with the step
        ``h = 1e-5 n``. Where ``n - h`` and ``n + h``, as rounded, both lie
        in ``N_RANGE``, it is the central difference
        ``(g(n + h) - g(n - h)) / ((n + h) - (n - h))``. Where one of them
        leaves the range, near its ends, it is the derivative at ``n`` of the
        parabola through the gradient at ``n`` and at two nodes on the side
        inside the range, ``n - h`` and ``n - 2h`` at the upper end or
        ``n + h`` and ``n + 2h`` at the lower end, as rounded: for evenly
        spaced nodes ``(3 g(n) - 4 g(n - h) + g(n - 2h)) / (2h)`` and
        ``(-3 g(n) + 4 g(n + h) - g(n + 2h)) / (2h)``. Both differences err
        at second order in ``h``. The matrix is NaN when the status at
        ``theta`` is not zero; the row and column of ``n`` are NaN when a
        node of the difference has a status that is not zero.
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


def build(
    problem: Any,
    *,
    r_core: int,
    gl_order: int,
    edge_nodes: int,
    chunk: int | None,
) -> JaxLikelihood:
    """Return the :class:`JaxLikelihood` of an image inference problem.

    See :func:`baymorph.experimental.jax_likelihood.build_jax_likelihood`.
    """
    _backend.require_x64()
    r_core = _setting(r_core, "r_core", 0, sersic.BLOCK_HALF_WIDTH)
    gl_order = _setting(gl_order, "gl_order", 1, None)
    edge_nodes = _setting(edge_nodes, "edge_nodes", 1, None)
    chunk = 1 if chunk is None else _setting(chunk, "chunk", 1, None)

    if not isinstance(problem, ImageInferenceProblem):
        raise TypeError(
            "build_jax_likelihood takes an ImageInferenceProblem; got "
            f"{type(problem).__name__}."
        )

    factory = _read_factory(problem)
    kind = _psf_kind(factory.psf)
    likelihood = _read_likelihood(problem)
    shape = (int(likelihood.image_shape[0]), int(likelihood.image_shape[1]))
    names, specs = _read_priors(problem, factory)
    index = {name: position for position, name in enumerate(names)}
    x_reach = specs[index["x0"]].reach
    y_reach = specs[index["y0"]].reach
    margin = effective.required_margin(
        shape,
        (min(y_reach), max(y_reach)),
        (min(x_reach), max(x_reach)),
    )
    convolved = _today_convolved_model(factory, shape)
    render_constants, render_arrays = _render_constants(
        convolved,
        kind,
        shape,
        margin,
    )
    noise_constants = noise.noise_constants(likelihood)
    background, background_arrays = _background(
        factory.background_model,
        shape,
        index,
    )
    render = effective.make_source_renderer(
        render_constants,
        r_core=r_core,
        gl_order=gl_order,
        edge_nodes=edge_nodes,
    )
    transform = priors.make_prior_transform(specs)
    cyclic = np.zeros(len(names), dtype=bool)
    cyclic[list(problem.cyclic_coordinates)] = True
    reference = np.asarray(
        problem.parameters.transform(np.full(len(names), 0.5)),
        dtype=np.float64,
    )

    if not reference[index["flux"]] > 0.0:
        reference[index["flux"]] = 1.0

    functions = _functions(
        names=names,
        index=index,
        render=render,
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
        kind=kind,
        psf=factory.psf,
        background_model=factory.background_model,
        shape=shape,
        margin=margin,
        r_core=r_core,
        gl_order=gl_order,
        edge_nodes=edge_nodes,
        chunk=chunk,
        reference=reference,
        cyclic=cyclic,
        render_arrays=render_arrays,
        background_arrays=background_arrays,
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


def _functions(
    *,
    names,
    index,
    render,
    centre_range,
    background,
    noise_constants,
    transform,
    cyclic,
    reference,
    chunk,
) -> dict[str, Any]:
    """Return the jitted functions of the likelihood."""
    flux, re, n, q, angle, x0, y0 = (index[name] for name in MORPHOLOGY)
    lowest_row, highest_row, lowest_column, highest_column = centre_range
    dimension = len(names)

    # The Sérsic index enters as its own argument, so that the Hessian can
    # hold it fixed: a vector that carries n, even with a zero tangent, would
    # differentiate b_n twice, which JAX cannot do.
    def parameter_status(theta: jax.Array, index_value: jax.Array) -> jax.Array:
        finite = jnp.all(jnp.isfinite(theta)) & jnp.isfinite(index_value)
        invalid = (
            (theta[flux] <= 0.0)
            | (theta[re] <= 0.0)
            | (index_value <= 0.0)
            | (theta[q] <= 0.0)
            | (theta[q] > 1.0)
        )
        row = jnp.floor(theta[y0] + 0.5)
        column = jnp.floor(theta[x0] + 0.5)
        outside = (
            (index_value < N_RANGE[0])
            | (index_value > N_RANGE[1])
            | (theta[re] < RE_MINIMUM)
            | (theta[q] < Q_RANGE[0])
            | (row < lowest_row)
            | (row > highest_row)
            | (column < lowest_column)
            | (column > highest_column)
        )

        return (
            jnp.where(finite, 0, STATUS_NONFINITE_PARAMETER)
            | jnp.where(invalid, STATUS_INVALID_PARAMETER, 0)
            | jnp.where(outside, STATUS_OUTSIDE_RANGE, 0)
        ).astype(jnp.int32)

    def evaluate_at_index(theta: jax.Array, index_value: jax.Array):
        status = parameter_status(theta, index_value)
        valid = status == 0
        safe = jnp.where(valid, theta, reference)
        source = render(
            safe[flux],
            safe[re],
            jnp.where(valid, index_value, reference[n]),
            safe[q],
            safe[angle],
            safe[x0],
            safe[y0],
        )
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
        return evaluate_at_index(theta, theta[n])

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

    rest = np.array([position for position in range(dimension) if position != n])

    def hessian(theta: jax.Array) -> jax.Array:
        def value_without_n(values: jax.Array) -> jax.Array:
            return evaluate_at_index(theta.at[rest].set(values), theta[n])[0]

        gradient_without_n = jax.grad(value_without_n)
        origin = theta[rest]

        def column_of(direction: jax.Array) -> jax.Array:
            return jax.jvp(gradient_without_n, (origin,), (direction,))[1]

        # One column at a time, forward over reverse: the memory of one
        # gradient instead of one per parameter. The map stacks the columns
        # as rows.
        block = jax.lax.map(column_of, jnp.eye(rest.size, dtype=jnp.float64)).T
        here = theta[n]
        step = HESSIAN_STEP * here
        rule, first, second = _n_stencil(here, step)
        _, gradient_first, status_first = value_and_gradient(theta.at[n].set(first))
        _, gradient_second, status_second = value_and_gradient(
            theta.at[n].set(second)
        )

        def central_column() -> jax.Array:
            return (gradient_first - gradient_second) / (first - second)

        def one_sided_column() -> jax.Array:
            # The derivative at n of the parabola through the gradients at n
            # and at the two nodes, each product rounded before it is summed.
            gradient_here = value_and_gradient(theta)[1]
            weight_here = (2.0 * here - first - second) / (
                (here - first) * (here - second)
            )
            weight_first = (here - second) / ((first - here) * (first - second))
            weight_second = (here - first) / ((second - here) * (second - first))

            return (
                _backend.keep_rounded(weight_here * gradient_here)
                + _backend.keep_rounded(weight_first * gradient_first)
                + _backend.keep_rounded(weight_second * gradient_second)
            )

        # Only the branch taken runs, so inside the range the Hessian costs
        # the two gradients of the central difference, as before.
        column = jax.lax.cond(
            rule == _STENCIL_CENTRAL,
            central_column,
            one_sided_column,
        )
        matrix = jnp.zeros((dimension, dimension), dtype=jnp.float64)
        matrix = matrix.at[np.ix_(rest, rest)].set(block)
        matrix = matrix.at[:, n].set(column)
        matrix = matrix.at[n, :].set(column)
        status = evaluate(theta)[1][0]
        in_n = np.zeros((dimension, dimension), dtype=bool)
        in_n[n, :] = True
        in_n[:, n] = True
        stencil_valid = (status_first == 0) & (status_second == 0)
        matrix = jnp.where(jnp.asarray(in_n) & ~stencil_valid, jnp.nan, matrix)

        return jnp.where(status == 0, matrix, jnp.nan)

    def status_only(theta: jax.Array) -> jax.Array:
        return evaluate(theta)[1][0]

    def prediction(theta: jax.Array):
        _, (_, model, source) = evaluate(theta)
        valid = parameter_status(theta, theta[n]) == 0

        return jnp.where(valid, model, jnp.nan), jnp.where(valid, source, jnp.nan)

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


def _identity_record(
    *,
    names,
    specs,
    kind,
    psf,
    background_model,
    shape,
    margin,
    r_core,
    gl_order,
    edge_nodes,
    chunk,
    reference,
    cyclic,
    render_arrays,
    background_arrays,
    likelihood,
    noise_constants,
) -> dict[str, Any]:
    """Return the identity record of the graph."""
    nodes, weights = np.polynomial.legendre.leggauss(edge_nodes)
    arrays = {
        **render_arrays,
        **background_arrays,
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

    return {
        "rendering_convention": RENDERING_CONVENTION,
        "graph_convention": GRAPH_CONVENTION,
        "model": MODEL_NAME,
        "psf": kind,
        "gaussian_fwhm": float(psf.fwhm) if kind == "gaussian" else None,
        "background": background_model,
        "image_shape": list(shape),
        "parameter_names": list(names),
        "cyclic_coordinates": [int(value) for value in np.flatnonzero(cyclic)],
        "priors": [
            {"name": name, "kind": spec.kind, "values": list(spec.values)}
            for name, spec in zip(names, specs, strict=True)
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
        "hessian_method": HESSIAN_METHOD,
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
    }
