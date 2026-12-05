"""Synthetic observation generation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits

from baymorph.simulation.noise import (
    add_gaussian_noise,
    add_poisson_noise,
)
from baymorph.simulation.psf import GaussianPSF
from baymorph.simulation.sersic import SyntheticSersic


@dataclass
class SyntheticObservation:
    """Complete synthetic observation produced by BayMorph.

    Parameters
    ----------
    image : ndarray
        Final synthetic observation.
    intrinsic_image : ndarray
        Noise-free intrinsic galaxy image.
    psf_kernel : ndarray, optional
        PSF kernel used to convolve the intrinsic galaxy. This is ``None`` if
        no PSF convolution was applied.
    convolved_image : ndarray
        Intrinsic galaxy after PSF convolution.
    sky_image : ndarray
        Convolved image after adding the constant sky background.
    noise_realization : ndarray
        Difference between the final observed image and ``sky_image``.
    truth : dict
        Dictionary containing the true model parameters used to generate the
        observation. The position angle ``theta`` is reduced onto
        ``[-pi/2, pi/2)``, the period of the profile and the support of the
        default prior.
    """

    image: np.ndarray

    intrinsic_image: np.ndarray
    psf_kernel: np.ndarray | None
    convolved_image: np.ndarray
    sky_image: np.ndarray
    noise_realization: np.ndarray

    truth: dict[str, float]

    @property
    def shape(self):
        """tuple of int : Shape of the synthetic observation."""
        return self.image.shape

    @property
    def has_psf(self) -> bool:
        """bool : Whether PSF convolution was applied."""
        return self.psf_kernel is not None

    @property
    def sky_level(self) -> float:
        """float : Constant sky level added to the observation."""
        return float(np.nanmedian(self.sky_image - self.convolved_image))

    def to_fits(
        self,
        filename: str | Path,
        overwrite: bool = True,
    ) -> None:
        """Write the synthetic observation to a FITS file.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output FITS filename.
        overwrite : bool, default=True
            If True, overwrite an existing file.
        """
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)

        hdu = fits.PrimaryHDU(data=self.image)
        hdu.writeto(filename, overwrite=overwrite)


def _reduced_position_angle(
    theta: float,
) -> float:
    """Return a position angle reduced onto ``[-pi/2, pi/2)``.

    A Sersic profile is unchanged by a rotation of ``pi``, so ``theta`` and
    ``theta + k pi`` render the same image; the fit recovers the value on the
    support of the default prior. An angle already inside the interval is
    returned unchanged, bit for bit.
    """
    theta = float(theta)

    if not np.isfinite(theta):
        raise ValueError(
            f"The position angle must be finite; got {theta}."
        )

    half_turn = np.pi / 2.0

    if -half_turn <= theta < half_turn:
        return theta

    reduced = float(
        (theta + half_turn) % np.pi - half_turn
    )

    # The remainder can round up to pi itself for an angle just below the
    # lower end, which would land on the excluded upper end.
    if reduced >= half_turn:
        reduced -= np.pi

    return reduced


def make_observation(
    galaxy: SyntheticSersic,
    shape: tuple[int, int],
    sky: float = 0.0,
    psf_fwhm: float | None = None,
    poisson_noise: bool = True,
    read_noise_sigma: float | None = None,
    seed: int | None = None,
) -> SyntheticObservation:
    """Generate a complete synthetic observation.

    Parameters
    ----------
    galaxy : SyntheticSersic
        Synthetic galaxy model.
    shape : tuple of int
        Output image shape as ``(ny, nx)``.
    sky : float, default=0.0
        Constant sky background level.
    psf_fwhm : float, optional
        Full width at half maximum, in pixels, of a Gaussian PSF before the
        pixel (see :class:`GaussianPSF`). The galaxy is rendered through it as
        a fit renders a model. If None, no PSF convolution is performed.
    poisson_noise : bool, default=True
        If True, apply Poisson noise.
    read_noise_sigma : float, optional
        Gaussian read-noise standard deviation. If None, no read noise is
        added.
    seed : int, optional
        Random seed used for noise generation.

    Returns
    -------
    SyntheticObservation
        Complete synthetic observation together with all intermediate products.
        Its truth records ``theta`` reduced onto ``[-pi/2, pi/2)``; the image
        is rendered with the angle as given, which draws the same profile.
    """
    intrinsic_image = galaxy.render(shape)

    psf_kernel = None

    if psf_fwhm is not None:
        # Imported here: the observation package imports this one.
        from baymorph.observation.convolved import ConvolvedModel

        psf = GaussianPSF(psf_fwhm)
        psf_kernel = psf.kernel()

        # The same rendering as a fit with this PSF: the Gaussian integrated
        # over the pixels, on a domain extended by the half side of the kernel.
        convolved_image = ConvolvedModel(
            galaxy,
            psf,
        ).render(shape)
    else:
        convolved_image = intrinsic_image.copy()

    sky_image = convolved_image + sky

    image = sky_image.copy()

    if poisson_noise:
        image = add_poisson_noise(
            image,
            seed=seed,
        )

    if read_noise_sigma is not None:
        image = add_gaussian_noise(
            image,
            sigma=read_noise_sigma,
            seed=seed,
        )

    noise_realization = image - sky_image

    truth = {
        "flux": galaxy.flux,
        "re": galaxy.re,
        "n": galaxy.n,
        "q": galaxy.q,
        "theta": _reduced_position_angle(
            galaxy.theta
        ),
        "x0": galaxy.x0,
        "y0": galaxy.y0,
        "sky": sky,
    }

    return SyntheticObservation(
        image=image,
        intrinsic_image=intrinsic_image,
        psf_kernel=psf_kernel,
        convolved_image=convolved_image,
        sky_image=sky_image,
        noise_realization=noise_realization,
        truth=truth,
    )


def make_observation_from_config(config) -> SyntheticObservation:
    """Generate a synthetic observation from a resolved configuration.

    Parameters
    ----------
    config : dict
        Resolved BayMorph configuration containing a ``simulation`` section.

    Returns
    -------
    SyntheticObservation
        Generated synthetic observation.
    """
    sim = config["simulation"]
    truth = sim["truth"]

    galaxy = SyntheticSersic(
        flux=truth["flux"],
        re=truth["re"],
        n=truth["n"],
        q=truth["q"],
        theta=np.deg2rad(truth["theta_deg"]),
        x0=truth["x0"],
        y0=truth["y0"],
    )

    return make_observation(
        galaxy=galaxy,
        shape=tuple(sim["shape"]),
        sky=sim.get("sky", 0.0),
        psf_fwhm=sim.get("psf_fwhm"),
        poisson_noise=sim.get("poisson_noise", True),
        read_noise_sigma=sim.get("read_noise_sigma"),
        seed=sim.get("seed"),
    )