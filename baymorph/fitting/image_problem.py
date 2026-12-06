"""Backend-neutral inference problem for one astronomical image."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from baymorph.fitting.parameters import ParameterSet, periodic_parameter_ranges
from baymorph.fitting.problem import InferenceProblem, PrecisionQuantities
from baymorph.likelihood import ImageLikelihood
from baymorph.models.geometry import ellipticity_components, ellipticity_names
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
    ellipses : sequence of (str, str), optional
        The axis ratio and the position angle of each ellipse of the model,
        both sampled parameters. The precision rule of the fast backend
        judges the two components of the ellipticity of each
        (:func:`baymorph.models.geometry.ellipticity_components`) in place of
        its position angle (see :meth:`precision_quantities`). Empty by
        default: every parameter is judged.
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
        ellipses: Sequence[tuple[str, str]] = (),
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

        ellipses = tuple(tuple(pair) for pair in ellipses)
        names = parameters.names

        for pair in ellipses:
            if len(pair) != 2 or not all(name in names for name in pair):
                raise ValueError(
                    "Each ellipse must name a sampled axis ratio and a sampled "
                    f"position angle, got {pair!r}."
                )

        roles = [name for pair in ellipses for name in pair]

        if len(set(roles)) != len(roles):
            raise ValueError(
                "A parameter can belong to one ellipse and in one role only."
            )

        self.model_factory = model_factory
        self.parameters = parameters
        self.likelihood = likelihood
        self.psf = psf
        self._extension_domain = extension_domain
        self.ellipses = ellipses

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

    def precision_quantities(
        self,
        samples: FloatArray,
    ) -> PrecisionQuantities | None:
        """Return the parameters, each position angle of an ellipse replaced.

        The position angle of a nearly round ellipse is free, so its interval
        ends move with every draw even when the shape is well measured. Each
        position angle of :attr:`ellipses` is replaced, at its place, by the
        two components of the ellipticity, named as
        :func:`baymorph.models.geometry.ellipticity_names` names them; the
        other parameters are kept, a cyclic one with its period. See
        :meth:`InferenceProblem.precision_quantities`.

        Returns
        -------
        PrecisionQuantities or None
            None when the problem declares no ellipse.

        Raises
        ------
        ValueError
            If ``samples`` does not have one column per parameter, or a name of
            an ellipticity component is already a parameter.
        """
        if not self.ellipses:
            return None

        samples = np.asarray(samples, dtype=float)
        names = self.parameters.names

        if samples.ndim != 2 or samples.shape[1] != len(names):
            raise ValueError(
                "samples must have shape (count, ndim), one column per parameter."
            )

        index = {name: position for position, name in enumerate(names)}
        axis_ratio_of = {angle: ratio for ratio, angle in self.ellipses}
        ranges = periodic_parameter_ranges(self.parameters)
        labels: list[str] = []
        columns: list[FloatArray] = []
        periodic: dict[int, tuple[float, float]] = {}

        for position, name in enumerate(names):
            if name in axis_ratio_of:
                first, second = ellipticity_components(
                    samples[:, index[axis_ratio_of[name]]], samples[:, position]
                )
                labels.extend(ellipticity_names(name))
                columns.extend([first, second])
                continue

            if name in ranges:
                periodic[len(labels)] = (
                    ranges[name]["period"],
                    ranges[name]["lower"],
                )

            labels.append(name)
            columns.append(samples[:, position])

        clashes = sorted({label for label in labels if labels.count(label) > 1})

        if clashes:
            raise ValueError(
                "The names of the ellipticity components "
                f"{', '.join(clashes)} are already parameters."
            )

        return PrecisionQuantities(
            names=tuple(labels),
            values=np.column_stack(columns),
            periodic=periodic,
        )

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
        if self.likelihood.requires_source:
            model_image, source_image = self.render_prediction(
                theta
            )

            return float(
                self.likelihood(
                    model_image,
                    source=source_image,
                )
            )

        return float(
            self.likelihood(
                self.render_model(theta)
            )
        )
