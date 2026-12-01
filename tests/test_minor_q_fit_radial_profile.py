"""RealFitProducts.radial_profile fails closed when nothing was measured."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from baymorph.results.fit import RealFitProducts  # noqa: E402


def _products(**profile) -> RealFitProducts:
    image = np.ones((5, 5))

    return RealFitProducts(
        posterior=None,
        best_parameters={"flux": 1.0},
        best_model_image=image,
        residual=0.0 * image,
        norm_residual=0.0 * image,
        chi2=25.0,
        ndof=24,
        reduced_chi2=25.0 / 24.0,
        model_name="single_sersic",
        **profile,
    )


def test_an_unmeasured_profile_raises() -> None:
    with pytest.raises(ValueError, match="runner.radial_profile"):
        _products().radial_profile()


def test_a_partly_measured_profile_raises() -> None:
    fit = _products(radius=np.arange(1.0, 6.0), profile_data=np.ones(5))

    with pytest.raises(ValueError, match="profile_model"):
        fit.radial_profile()


def test_a_measured_profile_is_drawn() -> None:
    radius = np.arange(1.0, 6.0)
    fit = _products(
        radius=radius,
        profile_data=np.exp(-radius),
        profile_model=np.exp(-radius),
    )

    figure, _ = fit.radial_profile()

    try:
        assert any(line.get_xdata().size for line in figure.axes[0].get_lines())
    finally:
        plt.close(figure)
