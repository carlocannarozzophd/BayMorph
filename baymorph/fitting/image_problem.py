"""Backend-neutral inference problem for one astronomical image."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from baymorph.fitting.derivatives import whitened_derivatives
from baymorph.fitting.parameters import ParameterSet
from baymorph.fitting.problem import InferenceProblem
from baymorph.fitting.starting_points import ImageStartingPoints
from baymorph.likelihood import ImageLikelihood
from baymorph.models.definition import ComponentRoles
from baymorph.models.registry import get_model, registered_models
from baymorph.simulation.psf import convolve_with_psf

FloatArray = NDArray[np.float64]


class ImageInferenceProblem(InferenceProblem):
    """Bayesian inference problem for one image and one morphology model.

    Parameters
    ----------
    model_factory : callable
        Builds the morphology model from named parameter values.
    parameters : ParameterSet
        Sampled parameters, their priors and their order.
    likelihood : ImageLikelihood
        Likelihood of the image.
    psf : optional
        PSF applied to the rendered model, when the likelihood does not apply
        it: its kernel is convolved with the image the model renders. A PSF
        that includes the pixel response, such as ``GaussianPSF`` or
        ``EmpiricalPSF``, is refused, because the model has already integrated
        that image over the pixels; bind it to the model instead, with
        ``ConvolvedModel`` or the model factory.
    extension_domain : callable, optional
        ``f(samples, weights)`` returning a mapping with a bool ``inside``:
        the domain in which the fast backend may draw flagged first draws
        again (see :meth:`InferenceProblem.extension_domain`). It must be
        picklable for a fit in several processes. None declares no domain.
    components : sequence of ComponentRoles, optional
        Components of the model and the roles of their parameters, from which
        :meth:`starting_points` and :meth:`alternatives` read where a search
        may start. None, the default, takes those that the model named by
        ``model_factory.model_name`` declares in the registry, if any.

    Attributes
    ----------
    proposal_renders : int
        Number of times that :meth:`starting_points` and :meth:`alternatives`
        of this object have rendered the model.
    """

    def __init__(
        self,
        *,
        model_factory,
        parameters: ParameterSet,
        likelihood: ImageLikelihood,
        psf=None,
        extension_domain: Callable[[FloatArray, FloatArray], Mapping[str, Any]]
        | None = None,
        components: Sequence[ComponentRoles] | None = None,
    ) -> None:
        if not callable(model_factory):
            raise TypeError("model_factory must be callable.")

        if extension_domain is not None and not callable(extension_domain):
            raise TypeError("extension_domain must be callable or None.")

        if not isinstance(parameters, ParameterSet):
            raise TypeError(
                "parameters must be a ParameterSet instance."
            )

        if not isinstance(likelihood, ImageLikelihood):
            raise TypeError(
                "likelihood must be an ImageLikelihood instance."
            )

        if parameters.ndim < 1:
            raise ValueError(
                "ParameterSet must contain at least one parameter."
            )

        if psf is not None and getattr(psf, "includes_pixel_response", False):
            raise ValueError(
                "This PSF already includes the response of the pixel, while "
                "the model renders an image already integrated over the "
                "pixels, so convolving that image would apply the pixel twice. "
                "Bind the PSF to the model instead, with ConvolvedModel or the "
                "model factory."
            )

        if len(set(parameters.names)) != parameters.ndim:
            raise ValueError("Parameter names must be unique.")

        self.model_factory = model_factory
        self.parameters = parameters
        self.likelihood = likelihood
        self.psf = psf
        self._extension_domain = extension_domain
        self.components = (
            _registered_components(model_factory)
            if components is None
            else tuple(components)
        )
        self._starts: ImageStartingPoints | None = None
        self._starts_sought = False

    def __getstate__(self) -> dict[str, Any]:
        """Leave out of a pickle what the starting points read once."""
        return {**self.__dict__, "_starts": None, "_starts_sought": False}

    @property
    def ndim(self) -> int:
        """Return the number of sampled parameters."""
        return self.parameters.ndim

    @property
    def parameter_names(self) -> list[str]:
        """Return parameter names in sampling order."""
        return self.parameters.names

    @property
    def cyclic_coordinates(self) -> tuple[int, ...]:
        """Return the cyclic coordinates declared by the parameters."""
        return self.parameters.cyclic_coordinates

    @property
    def image_shape(self) -> tuple[int, ...]:
        """Return the image shape required by the likelihood."""
        return self.likelihood.image_shape

    def extension_domain(
        self,
        samples: FloatArray,
        weights: FloatArray,
    ) -> Mapping[str, Any] | None:
        """Return the record of the predicate given at construction, or None.

        See :meth:`InferenceProblem.extension_domain`.
        """
        if self._extension_domain is None:
            return None

        return self._extension_domain(samples, weights)

    def prior_transform(
        self,
        cube: FloatArray,
    ) -> FloatArray:
        """Transform one unit-cube vector to physical parameters."""
        unit_values = np.asarray(
            cube,
            dtype=float,
        )

        if unit_values.shape != (self.ndim,):
            raise ValueError(
                "Unit-cube sample must contain one value per parameter."
            )

        if not np.all(np.isfinite(unit_values)):
            raise ValueError(
                "Unit-cube sample values must be finite."
            )

        if np.any(
            (unit_values < 0.0)
            | (unit_values > 1.0)
        ):
            raise ValueError(
                "Unit-cube sample values must lie between zero and one."
            )

        transformed = np.asarray(
            self.parameters.transform(unit_values),
            dtype=float,
        )

        if transformed.shape != (self.ndim,):
            raise ValueError(
                "ParameterSet.transform() must return one value per "
                "parameter."
            )

        if not np.all(np.isfinite(transformed)):
            raise ValueError(
                "Transformed parameter values must be finite."
            )

        return transformed

    def parameter_values(
        self,
        theta: FloatArray,
    ) -> dict[str, float]:
        """Convert one parameter vector to named physical values."""
        theta_array = np.asarray(
            theta,
            dtype=float,
        )

        if theta_array.shape != (self.ndim,):
            raise ValueError(
                "Parameter vector must contain one value per parameter."
            )

        if not np.all(np.isfinite(theta_array)):
            raise ValueError(
                "Parameter values must be finite."
            )

        return {
            name: float(value)
            for name, value in zip(
                self.parameter_names,
                theta_array,
                strict=True,
            )
        }

    def render_model(
        self,
        theta: FloatArray,
    ) -> FloatArray:
        """Render the expected image for one physical parameter vector."""
        model = self.model_factory(
            **self.parameter_values(theta)
        )

        render = getattr(
            model,
            "render",
            None,
        )

        if not callable(render):
            raise TypeError(
                "model_factory must return an object with a callable "
                "render(shape=...) method."
            )

        return self._observed_image(
            render(shape=self.image_shape)
        )

    def render_prediction(
        self,
        theta: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Render the expected image and its source part (AD-047).

        The source part excludes the residual background; a model without a
        residual background is its own source part.
        """
        model = self.model_factory(
            **self.parameter_values(theta)
        )

        render_prediction = getattr(
            model,
            "render_prediction",
            None,
        )

        if callable(render_prediction):
            model_image, source_image = render_prediction(
                shape=self.image_shape
            )
        else:
            render = getattr(
                model,
                "render",
                None,
            )

            if not callable(render):
                raise TypeError(
                    "model_factory must return an object with a callable "
                    "render(shape=...) method."
                )

            model_image = render(shape=self.image_shape)
            source_image = model_image

        return (
            self._observed_image(model_image),
            self._observed_image(source_image),
        )

    def render_components(
        self,
        theta: FloatArray,
    ) -> dict[str, FloatArray] | None:
        """Render the expected image of every component of the source.

        Their sum is the source part of :meth:`render_prediction`. None when
        the model does not render its components.
        """
        render = getattr(
            self.model_factory(**self.parameter_values(theta)),
            "render_components",
            None,
        )

        if not callable(render):
            return None

        return {
            name: self._observed_image(image)
            for name, image in render(self.image_shape).items()
        }

    def render_background(
        self,
        theta: FloatArray,
    ) -> FloatArray | None:
        """Render the residual background alone, without the source.

        None when the model has none.
        """
        render = getattr(
            self.model_factory(**self.parameter_values(theta)),
            "render_background",
            None,
        )

        if not callable(render):
            return None

        return self._observed_image(render(self.image_shape))

    def _observed_image(
        self,
        image,
    ) -> FloatArray:
        """Apply the optional PSF and validate one rendered image."""
        model_image = np.asarray(
            image,
            dtype=float,
        )

        if self.psf is not None:
            model_image = np.asarray(
                convolve_with_psf(
                    model_image,
                    self.psf,
                ),
                dtype=float,
            )

        if model_image.shape != self.image_shape:
            raise ValueError(
                "Rendered model must have the same shape as the "
                "likelihood data."
            )

        if not np.all(np.isfinite(model_image)):
            raise ValueError(
                "Rendered model must contain only finite values."
            )

        return model_image

    def log_likelihood(
        self,
        theta: FloatArray,
    ) -> float:
        """Evaluate the image log-likelihood."""
        model_image, source_image = self._likelihood_images(theta)

        return float(
            self.likelihood(
                model_image,
                source=source_image,
            )
        )

    def whitened_residuals(
        self,
        theta: FloatArray,
    ) -> tuple[FloatArray, float] | None:
        """Return the whitened residuals of the image, or None.

        See :meth:`InferenceProblem.whitened_residuals`. The model is rendered
        once, and not at all when the likelihood has no whitened residuals.
        """
        if not self.likelihood.has_whitened_residuals:
            return None

        model_image, source_image = self._likelihood_images(theta)

        return self.likelihood.whitened_residuals(
            model_image,
            source=source_image,
        )

    def whitened_derivatives(
        self,
        theta: FloatArray,
        displaced: FloatArray,
    ) -> tuple[FloatArray, FloatArray] | None:
        """Return the first-order changes of the whitened residuals, or None.

        See :meth:`InferenceProblem.whitened_derivatives`. Each component of
        the source is drawn once, and again only for the parameters that move
        it, by the rule of :mod:`baymorph.fitting.derivatives`, which
        approximates the render of the likelihood. None for the models, the
        PSFs and the likelihoods that the module does not cover.
        """
        return whitened_derivatives(self, theta, displaced)

    def signal_to_noise(self) -> FloatArray | None:
        """Return the ratio of the data to their noise, or None.

        See :meth:`InferenceProblem.signal_to_noise`.
        """
        return self.likelihood.signal_to_noise()

    def starting_points(
        self,
        rng: np.random.Generator,
        count: int,
    ) -> list[FloatArray] | None:
        """Return points of the unit cube read from the image, or None.

        See :meth:`InferenceProblem.starting_points` and
        :mod:`baymorph.fitting.starting_points`. None for a model that declares
        no components and for a likelihood without whitened residuals.
        """
        starts = self._image_starts()

        return None if starts is None else starts.propose(rng, count)

    def alternatives(
        self,
        cube: FloatArray,
        rng: np.random.Generator,
    ) -> list[FloatArray]:
        """Return points from which a search may leave a false maximum.

        See :meth:`InferenceProblem.alternatives`: the best exchange of the
        places of two components, and the faintest component drawn again. Empty
        for a model of one component, and where :meth:`starting_points` is
        None.
        """
        starts = self._image_starts()

        return [] if starts is None else starts.alternatives(cube, rng)

    @property
    def proposal_renders(self) -> int:
        """Return the renders spent on proposing points."""
        return 0 if self._starts is None else self._starts.renders

    def _image_starts(self) -> ImageStartingPoints | None:
        """Read the image and the model once, at the first request."""
        if not self._starts_sought:
            self._starts = ImageStartingPoints.of(self, self.components)
            self._starts_sought = True

        return self._starts

    def _likelihood_images(
        self,
        theta: FloatArray,
    ) -> tuple[FloatArray, FloatArray | None]:
        """Render once the expected image and, if required, its source part."""
        if self.likelihood.requires_source:
            return self.render_prediction(theta)

        return self.render_model(theta), None


def _registered_components(model_factory) -> tuple[ComponentRoles, ...]:
    """Return the components declared by the model that a factory names."""
    name = getattr(model_factory, "model_name", None)

    return get_model(name).components if name in registered_models() else ()
