"""Sersic morphology model."""

import warnings
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaincinv, gammaln

FloatArray = NDArray[np.float64]


@dataclass
class SersicModel:
    r"""Single-component Sérsic surface-brightness model.

    The elliptical radius is defined as

    .. math::

        R^2 = x'^2 + \left(\frac{y'}{q}\right)^2,

    and the surface-brightness profile is

    .. math::

        I(R) = I_e
        \exp\left\{
            -b_n
            \left[
                \left(\frac{R}{R_e}\right)^{1/n} - 1
            \right]
        \right\}.

    The normalization is computed analytically so that ``flux`` is the
    continuous total flux integrated over the full elliptical plane.

    Parameters
    ----------
    flux : float
        Total integrated flux over the full continuous profile.
    re : float
        Effective (half-light) radius, in pixels.
    n : float
        Sérsic index.
    q : float
        Projected axis ratio.
    theta : float
        Position angle, in radians.
    x0 : float
        X-coordinate of the model center, in pixels.
    y0 : float
        Y-coordinate of the model center, in pixels.
    """

    flux: float
    re: float
    n: float
    q: float
    theta: float
    x0: float
    y0: float

    def __post_init__(self) -> None:
        """Validate the physical model parameters."""
        if not np.isfinite(self.flux) or self.flux <= 0.0:
            raise ValueError("Sersic flux must be finite and positive.")

        if not np.isfinite(self.re) or self.re <= 0.0:
            raise ValueError(
                "Sersic effective radius must be finite and positive."
            )

        if not np.isfinite(self.n) or self.n <= 0.0:
            raise ValueError("Sersic index must be finite and positive.")

        if not np.isfinite(self.q) or self.q <= 0.0 or self.q > 1.0:
            raise ValueError(
                "Sersic axis ratio must be finite and satisfy 0 < q <= 1."
            )

        if not np.isfinite(self.theta):
            raise ValueError("Sersic position angle must be finite.")

        if not np.isfinite(self.x0) or not np.isfinite(self.y0):
            raise ValueError("Sersic center coordinates must be finite.")

    def centre(self) -> tuple[float, float]:
        """Return the centre ``(x0, y0)`` in pixel coordinates."""
        return float(self.x0), float(self.y0)

    def scaled(self, factor: int) -> "SersicModel":
        """Return this profile on a pixel grid finer by ``factor``.

        Cell ``J`` of the finer grid is centred at the coordinate
        ``(J + 0.5) / factor - 0.5`` of this grid, so the radius is
        multiplied by ``factor`` and the centre mapped accordingly. The total
        flux is unchanged: each fine cell holds the flux of this profile over
        that cell.
        """
        return replace(
            self,
            re=self.re * factor,
            x0=factor * (self.x0 + 0.5) - 0.5,
            y0=factor * (self.y0 + 0.5) - 0.5,
        )

    @property
    def bn(self) -> float:
        """Return the Sérsic constant enclosing half the total flux."""
        return float(gammaincinv(2.0 * self.n, 0.5))

    @property
    def log_central_intensity(self) -> float:
        r"""Return the logarithm of the central surface brightness.

        For the adopted elliptical-radius convention, the total flux is

        .. math::

            F =
            2 \pi q I_0 R_e^2 n
            b_n^{-2n}
            \Gamma(2n),

        where ``I_0`` is the central surface brightness.
        """
        bn = self.bn

        log_normalization = (
            np.log(2.0 * np.pi)
            + np.log(self.q)
            + 2.0 * np.log(self.re)
            + np.log(self.n)
            + gammaln(2.0 * self.n)
            - 2.0 * self.n * np.log(bn)
        )

        return float(np.log(self.flux) - log_normalization)

    def surface_brightness(
        self,
        radius: ArrayLike,
    ) -> FloatArray:
        """Evaluate the continuous Sérsic surface brightness."""
        radius_array = np.asarray(radius, dtype=float)

        if np.any(~np.isfinite(radius_array)):
            raise ValueError("Sersic radii must be finite.")

        if np.any(radius_array < 0.0):
            raise ValueError("Sersic radii must be non-negative.")

        log_intensity = self.log_central_intensity - self.bn * (
            radius_array / self.re
        ) ** (1.0 / self.n)

        return np.asarray(np.exp(log_intensity), dtype=float)

    def _elliptical_radius(
        self,
        x: FloatArray,
        y: FloatArray,
    ) -> FloatArray:
        """Return elliptical radii for Cartesian coordinates."""
        dx = x - self.x0
        dy = y - self.y0

        cos_theta = np.cos(self.theta)
        sin_theta = np.sin(self.theta)

        x_rotated = dx * cos_theta + dy * sin_theta
        y_rotated = -dx * sin_theta + dy * cos_theta

        return np.sqrt(
            x_rotated**2 + (y_rotated / self.q) ** 2
        )

    @staticmethod
    def _validate_shape(shape: tuple[int, int]) -> None:
        """Validate a requested image shape."""
        if (
            len(shape) != 2
            or any(
                not isinstance(size, (int, np.integer)) or size <= 0
                for size in shape
            )
        ):
            raise ValueError(
                "Sersic render shape must contain two positive integers."
            )

    @staticmethod
    def _validate_integration_order(integration_order: int) -> None:
        """Validate the Gauss-Legendre integration order."""
        if (
            not isinstance(integration_order, (int, np.integer))
            or integration_order <= 0
        ):
            raise ValueError(
                "Pixel integration order must be a positive integer."
            )

    def _integrate_rectangle(
        self,
        *,
        xmin: ArrayLike,
        xmax: ArrayLike,
        ymin: ArrayLike,
        ymax: ArrayLike,
        integration_order: int,
    ) -> FloatArray:
        """Integrate the profile over an arbitrary rectangular region."""
        nodes, weights = np.polynomial.legendre.leggauss(
            integration_order
        )

        xmin, xmax, ymin, ymax = np.broadcast_arrays(
            np.asarray(xmin, dtype=float),
            np.asarray(xmax, dtype=float),
            np.asarray(ymin, dtype=float),
            np.asarray(ymax, dtype=float),
        )

        half_width = 0.5 * (xmax - xmin)
        half_height = 0.5 * (ymax - ymin)

        x_center = 0.5 * (xmin + xmax)
        y_center = 0.5 * (ymin + ymax)

        integrated_flux = np.zeros_like(x_center)

        for xi, wx in zip(nodes, weights, strict=True):
            x = x_center + half_width * xi

            for yi, wy in zip(nodes, weights, strict=True):
                y = y_center + half_height * yi

                radius = self._elliptical_radius(
                    x=np.asarray(x, dtype=float),
                    y=np.asarray(y, dtype=float),
                )

                integrated_flux += (
                    wx
                    * wy
                    * self.surface_brightness(radius)
                )

        return integrated_flux * half_width * half_height

    def _integrate_refined_rectangle(
        self,
        *,
        xmin: ArrayLike,
        xmax: ArrayLike,
        ymin: ArrayLike,
        ymax: ArrayLike,
        integration_order: int,
    ) -> FloatArray:
        """Integrate a rectangle through its four equal subrectangles."""
        xmin_array, xmax_array, ymin_array, ymax_array = (
            np.broadcast_arrays(
                np.asarray(xmin, dtype=float),
                np.asarray(xmax, dtype=float),
                np.asarray(ymin, dtype=float),
                np.asarray(ymax, dtype=float),
            )
        )

        xmid = 0.5 * (xmin_array + xmax_array)
        ymid = 0.5 * (ymin_array + ymax_array)

        return (
            self._integrate_rectangle(
                xmin=xmin_array,
                xmax=xmid,
                ymin=ymin_array,
                ymax=ymid,
                integration_order=integration_order,
            )
            + self._integrate_rectangle(
                xmin=xmid,
                xmax=xmax_array,
                ymin=ymin_array,
                ymax=ymid,
                integration_order=integration_order,
            )
            + self._integrate_rectangle(
                xmin=xmin_array,
                xmax=xmid,
                ymin=ymid,
                ymax=ymax_array,
                integration_order=integration_order,
            )
            + self._integrate_rectangle(
                xmin=xmid,
                xmax=xmax_array,
                ymin=ymid,
                ymax=ymax_array,
                integration_order=integration_order,
            )
        )

    def _integrate_pixel_fixed(
        self,
        pixel_x: ArrayLike,
        pixel_y: ArrayLike,
        *,
        integration_order: int,
    ) -> FloatArray:
        """Integrate detector pixels using fixed quadrature."""
        return self._integrate_rectangle(
            xmin=np.asarray(pixel_x, dtype=float) - 0.5,
            xmax=np.asarray(pixel_x, dtype=float) + 0.5,
            ymin=np.asarray(pixel_y, dtype=float) - 0.5,
            ymax=np.asarray(pixel_y, dtype=float) + 0.5,
            integration_order=integration_order,
        )

    def _integrate_pixel_adaptive(
        self,
        pixel_x: ArrayLike,
        pixel_y: ArrayLike,
        *,
        integration_order: int,
        rtol: float,
        atol: float,
        max_depth: int,
        allow_unconverged: bool = False,
    ) -> FloatArray:
        """Integrate detector pixels using adaptive quadrature.

        Each pixel is integrated by
        :func:`baymorph.rendering.integrate_adaptively`. The pixels whose
        value it flags as not converged are counted, and the image is judged
        once: a ``ValueError`` by default, or, with ``allow_unconverged``,
        the image as computed with one ``RuntimeWarning``.
        """
        from baymorph.rendering import (
            IntegrationCell,
            integrate_adaptively,
        )

        pixel_x, pixel_y = np.broadcast_arrays(
            np.asarray(pixel_x, dtype=float),
            np.asarray(pixel_y, dtype=float),
        )

        image = np.empty(pixel_x.shape, dtype=float)
        unconverged = 0

        for index in np.ndindex(pixel_x.shape):
            cell = IntegrationCell(
                xmin=pixel_x[index] - 0.5,
                xmax=pixel_x[index] + 0.5,
                ymin=pixel_y[index] - 0.5,
                ymax=pixel_y[index] + 0.5,
            )

            def integrate(candidate: IntegrationCell) -> float:
                return float(
                    self._integrate_rectangle(
                        xmin=candidate.xmin,
                        xmax=candidate.xmax,
                        ymin=candidate.ymin,
                        ymax=candidate.ymax,
                        integration_order=integration_order,
                    )
                )

            # The image is judged once, below, instead of one warning of the
            # integrator for each pixel.
            result = integrate_adaptively(
                cell,
                integrate,
                rtol=rtol,
                atol=atol,
                max_depth=max_depth,
                warn_unconverged=False,
            )

            image[index] = result.value

            if not result.converged:
                unconverged += 1

        if unconverged:
            state = (
                f"Adaptive Sersic rendering is not converged in {unconverged} "
                f"of {image.size} pixels at max_depth={max_depth}, "
                f"rtol={rtol:g} and atol={atol:g}"
            )

            if not allow_unconverged:
                raise ValueError(
                    f"{state}. Raise max_depth, relax rtol or atol, or render "
                    "with the production 'hybrid' renderer; "
                    "allow_unconverged=True returns the image as computed, "
                    "with a warning."
                )

            warnings.warn(
                f"{state}; the image is returned as computed, as "
                "allow_unconverged=True asks.",
                RuntimeWarning,
                stacklevel=3,
            )

        return image

    def _point_sample(
        self,
        shape: tuple[int, int],
        origin: tuple[float, float],
    ) -> FloatArray:
        """Evaluate the continuous profile at the pixel centers of a grid.

        This is not a pixel-footprint integral: it is the surface brightness
        sampled exactly at each pixel center. It is the correct rendering
        mode when the PSF kernel already includes the detector pixel
        response (see ``renderer="point"`` on :meth:`render`), since
        integrating over the pixel footprint before convolving with such a
        kernel would apply the pixel response twice.

        The rotated coordinates are formed from one-dimensional vectors, and
        every pixel goes through the floating-point operations of
        :meth:`_elliptical_radius` and :meth:`surface_brightness` in the
        same order, so the result equals theirs bit for bit without the
        full-size intermediate arrays.
        """
        ny, nx = shape
        y_origin, x_origin = origin
        dx = np.arange(nx, dtype=float) + x_origin - self.x0
        dy = np.arange(ny, dtype=float) + y_origin - self.y0

        if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(dy))):
            raise ValueError("Sersic radii must be finite.")

        cos_theta = np.cos(self.theta)
        sin_theta = np.sin(self.theta)
        x_rotated = (dx * cos_theta)[None, :] + (dy * sin_theta)[:, None]
        y_rotated = (-dx * sin_theta)[None, :] + (dy * cos_theta)[:, None]
        y_rotated /= self.q
        np.square(x_rotated, out=x_rotated)
        np.square(y_rotated, out=y_rotated)
        x_rotated += y_rotated
        exponent = np.sqrt(x_rotated, out=x_rotated)
        exponent /= self.re
        np.power(exponent, 1.0 / self.n, out=exponent)
        exponent *= self.bn
        np.subtract(self.log_central_intensity, exponent, out=exponent)

        return np.exp(exponent, out=exponent)

    def render_components(
        self,
        shape: tuple[int, int],
        *,
        renderer: str = "hybrid",
        integration_order: int = 4,
        rtol: float = 1.0e-6,
        atol: float = 1.0e-12,
        max_depth: int = 6,
        origin: tuple[float, float] = (0.0, 0.0),
        allow_unconverged: bool = False,
    ) -> dict[str, FloatArray]:
        """Render the Sérsic model as a named single-component model.

        The keywords are those of :meth:`render`. With ``renderer="adaptive"``
        an image with pixels not converged at ``max_depth`` raises a
        ``ValueError`` unless ``allow_unconverged`` is True.
        """
        return {
            "sersic": self.render(
                shape=shape,
                renderer=renderer,
                integration_order=integration_order,
                rtol=rtol,
                atol=atol,
                max_depth=max_depth,
                origin=origin,
                allow_unconverged=allow_unconverged,
            )
        }

    def render(
        self,
        shape: tuple[int, int],
        *,
        renderer: str = "hybrid",
        integration_order: int = 4,
        rtol: float = 1.0e-6,
        atol: float = 1.0e-12,
        max_depth: int = 6,
        origin: tuple[float, float] = (0.0, 0.0),
        allow_unconverged: bool = False,
    ) -> FloatArray:
        """Render the continuous model on the requested pixel grid.

        ``hybrid`` is the production default for PSFs that do not already
        include the detector pixel response, which only a PSF object given
        through the Python API can be.
        It combines moderate-order Gauss-Legendre quadrature over the smooth
        outer image with automatic semi-analytic integration of the
        numerically difficult Sérsic core.

        ``fixed`` and ``adaptive`` remain available for numerical validation.
        ``adaptive`` refines each pixel until ``rtol`` and ``atol`` are met or
        ``max_depth`` is reached. When some pixels are not converged at
        ``max_depth``, it raises a ``ValueError`` that gives their count;
        with ``allow_unconverged=True`` it returns the image as computed,
        with one ``RuntimeWarning`` that gives the count. The other renderers
        do not use ``rtol``, ``atol``, ``max_depth`` or ``allow_unconverged``.

        ``point`` evaluates the continuous profile at pixel centers instead
        of integrating over each pixel footprint. It is the correct mode
        when the PSF kernel already includes the detector pixel response
        (for example ``EmpiricalPSF``), so that convolution does not apply
        the pixel response twice.

        ``hybrid_cusp`` applies ``hybrid`` only to the cells near the
        centre and takes the others from point samples corrected to sixth
        order; it is the cell rule of the effective-PSF rendering of AD-046
        on its finer grid. See
        :func:`baymorph.rendering.sersic_hybrid.render_sersic_cusp_hybrid`.
        """
        self._validate_shape(shape)
        self._validate_integration_order(
            integration_order
        )

        if not isinstance(allow_unconverged, (bool, np.bool_)):
            raise TypeError("allow_unconverged must be True or False.")

        if renderer not in {
            "hybrid",
            "hybrid_cusp",
            "fixed",
            "adaptive",
            "point",
        }:
            raise ValueError(
                "renderer must be 'hybrid', 'hybrid_cusp', 'fixed', "
                "'adaptive', or 'point'."
            )

        if renderer == "hybrid":
            from baymorph.rendering.sersic_hybrid import (
                render_sersic_hybrid,
            )

            return render_sersic_hybrid(
                self,
                shape,
                origin=origin,
                outer_integration_order=integration_order,
            )

        if renderer == "hybrid_cusp":
            from baymorph.rendering.sersic_hybrid import (
                render_sersic_cusp_hybrid,
            )

            return render_sersic_cusp_hybrid(
                self,
                shape,
                origin=origin,
                outer_integration_order=integration_order,
            )

        if renderer == "point":
            return self._point_sample(shape, origin)

        ny, nx = shape
        y_origin, x_origin = origin

        pixel_y, pixel_x = np.mgrid[
            0:ny,
            0:nx,
        ]
        pixel_y = (
            np.asarray(
                pixel_y,
                dtype=float,
            )
            + y_origin
        )
        pixel_x = (
            np.asarray(
                pixel_x,
                dtype=float,
            )
            + x_origin
        )

        if renderer == "fixed":
            return self._integrate_pixel_fixed(
                pixel_x=pixel_x,
                pixel_y=pixel_y,
                integration_order=integration_order,
            )

        return self._integrate_pixel_adaptive(
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            integration_order=integration_order,
            rtol=rtol,
            atol=atol,
            max_depth=max_depth,
            allow_unconverged=bool(allow_unconverged),
        )
