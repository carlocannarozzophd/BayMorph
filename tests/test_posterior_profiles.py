import numpy as np
import pytest

from baymorph.analysis import (
    PosteriorProfileResult,
    ProfileBand,
    compute_posterior_profile_bands,
)


class DummyModel:
    def __init__(self, amplitude_a, amplitude_b, names=("component_a", "component_b")):
        self.amplitude_a = float(amplitude_a)
        self.amplitude_b = float(amplitude_b)
        self.names = names

    def render_components(self, shape):
        return {
            self.names[0]: np.full(shape, self.amplitude_a, dtype=float),
            self.names[1]: np.full(shape, self.amplitude_b, dtype=float),
        }

    def render(self, shape):
        components = self.render_components(shape)
        image = np.zeros(shape, dtype=float)

        for component in components.values():
            image += component

        return image


def dummy_model_factory(sample):
    return DummyModel(
        amplitude_a=sample[0],
        amplitude_b=sample[1],
    )


def test_compute_posterior_profile_bands_returns_result_object():
    samples = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=np.arange(0.0, 6.0),
        center_x=10.0,
        center_y=10.0,
    )

    assert isinstance(result, PosteriorProfileResult)
    assert isinstance(result.total, ProfileBand)
    assert isinstance(result.components["component_a"], ProfileBand)
    assert isinstance(result.components["component_b"], ProfileBand)


def test_compute_posterior_profile_bands_returns_radius_bin_centers():
    samples = np.array(
        [
            [1.0, 2.0],
        ]
    )

    radii = np.array([0.0, 1.0, 3.0, 6.0])

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=radii,
        center_x=10.0,
        center_y=10.0,
    )

    np.testing.assert_allclose(
        result.radius,
        np.array([0.5, 2.0, 4.5]),
    )


def test_compute_posterior_profile_bands_profile_lengths():
    samples = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    radii = np.arange(0.0, 8.0)

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=radii,
        center_x=10.0,
        center_y=10.0,
    )

    expected_length = len(radii) - 1

    assert result.total.p16.shape == (expected_length,)
    assert result.total.p50.shape == (expected_length,)
    assert result.total.p84.shape == (expected_length,)

    for component in result.components.values():
        assert component.p16.shape == (expected_length,)
        assert component.p50.shape == (expected_length,)
        assert component.p84.shape == (expected_length,)


def test_compute_posterior_profile_bands_propagates_component_names():
    samples = np.array(
        [
            [1.0, 2.0],
        ]
    )

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=np.arange(0.0, 6.0),
        center_x=10.0,
        center_y=10.0,
    )

    assert set(result.components) == {
        "component_a",
        "component_b",
    }


def test_compute_posterior_profile_bands_percentiles_are_ordered():
    samples = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=np.arange(0.0, 6.0),
        center_x=10.0,
        center_y=10.0,
    )

    np.testing.assert_array_less(
        result.total.p16,
        result.total.p50 + 1e-12,
    )
    np.testing.assert_array_less(
        result.total.p50,
        result.total.p84 + 1e-12,
    )


def test_total_profile_is_not_smaller_than_component_profiles():
    samples = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=np.arange(0.0, 6.0),
        center_x=10.0,
        center_y=10.0,
    )

    for component in result.components.values():
        np.testing.assert_array_less(
            component.p50,
            result.total.p50 + 1e-12,
        )


def test_compute_posterior_profile_bands_accepts_mask():
    samples = np.array(
        [
            [1.0, 2.0],
        ]
    )

    mask = np.zeros((21, 21), dtype=bool)
    mask[0, 0] = True

    result = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(21, 21),
        radii=np.arange(0.0, 6.0),
        center_x=10.0,
        center_y=10.0,
        mask=mask,
    )

    assert isinstance(result, PosteriorProfileResult)


def test_compute_posterior_profile_bands_rejects_empty_samples():
    samples = np.empty((0, 2))

    with pytest.raises(ValueError):
        compute_posterior_profile_bands(
            posterior=samples,
            model_factory=dummy_model_factory,
            image_shape=(21, 21),
            radii=np.arange(0.0, 6.0),
            center_x=10.0,
            center_y=10.0,
        )


def test_compute_posterior_profile_bands_rejects_non_2d_samples():
    samples = np.ones(2)

    with pytest.raises(ValueError):
        compute_posterior_profile_bands(
            posterior=samples,
            model_factory=dummy_model_factory,
            image_shape=(21, 21),
            radii=np.arange(0.0, 6.0),
            center_x=10.0,
            center_y=10.0,
        )


def test_compute_posterior_profile_bands_rejects_changing_component_names():
    samples = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
        ]
    )

    def changing_factory(sample):
        if sample[0] < 2.0:
            return DummyModel(sample[0], sample[1], names=("a", "b"))

        return DummyModel(sample[0], sample[1], names=("a", "c"))

    with pytest.raises(ValueError):
        compute_posterior_profile_bands(
            posterior=samples,
            model_factory=changing_factory,
            image_shape=(21, 21),
            radii=np.arange(0.0, 6.0),
            center_x=10.0,
            center_y=10.0,
            max_samples=None,
        )

def test_posterior_profile_bands_use_reference_elliptical_geometry():
    from baymorph.analysis.radial_profiles import (
        elliptical_radius_map,
    )

    shape = (
        41,
        41,
    )

    source_radius = elliptical_radius_map(
        shape,
        center_x=20.0,
        center_y=20.0,
        axis_ratio=0.4,
        position_angle=0.5,
    )

    class FixedImageModel:
        def render_components(
            self,
            shape,
        ):
            assert shape == source_radius.shape

            return {
                "galaxy": source_radius,
            }

    samples = np.asarray(
        [
            [
                1.0,
            ],
        ]
    )

    radii = np.asarray(
        [
            0.0,
            3.0,
            6.0,
            9.0,
            12.0,
        ]
    )

    elliptical = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=lambda sample: FixedImageModel(),
        image_shape=shape,
        radii=radii,
        center_x=20.0,
        center_y=20.0,
        axis_ratio=0.4,
        position_angle=0.5,
    )

    circular = compute_posterior_profile_bands(
        posterior=samples,
        model_factory=lambda sample: FixedImageModel(),
        image_shape=shape,
        radii=radii,
        center_x=20.0,
        center_y=20.0,
        axis_ratio=1.0,
        position_angle=0.0,
    )

    assert not np.allclose(
        elliptical.total.p50,
        circular.total.p50,
        equal_nan=True,
    )


def test_posterior_profile_bands_match_reference_profile_extraction():
    from baymorph.analysis.radial_profiles import (
        radial_profile_from_image,
    )

    shape = (
        31,
        31,
    )

    radii = np.asarray(
        [
            0.0,
            2.0,
            5.0,
            9.0,
            14.0,
        ]
    )

    mask = np.zeros(
        shape,
        dtype=bool,
    )
    mask[15, 16] = True

    component_a = np.arange(
        shape[0] * shape[1],
        dtype=float,
    ).reshape(
        shape
    )

    component_b = np.full(
        shape,
        3.0,
        dtype=float,
    )

    component_a[10, 10] = np.nan

    class FixedModel:
        def render_components(
            self,
            image_shape,
        ):
            assert image_shape == shape

            return {
                "a": component_a,
                "b": component_b,
            }

    result = compute_posterior_profile_bands(
        posterior=np.asarray(
            [
                [
                    1.0,
                ],
            ]
        ),
        model_factory=lambda sample: FixedModel(),
        image_shape=shape,
        radii=radii,
        center_x=15.0,
        center_y=15.0,
        axis_ratio=0.7,
        position_angle=0.4,
        mask=mask,
    )

    expected_a = radial_profile_from_image(
        component_a,
        center_x=15.0,
        center_y=15.0,
        radii=radii,
        mask=mask,
        axis_ratio=0.7,
        position_angle=0.4,
    )

    expected_b = radial_profile_from_image(
        component_b,
        center_x=15.0,
        center_y=15.0,
        radii=radii,
        mask=mask,
        axis_ratio=0.7,
        position_angle=0.4,
    )

    expected_total = radial_profile_from_image(
        component_a + component_b,
        center_x=15.0,
        center_y=15.0,
        radii=radii,
        mask=mask,
        axis_ratio=0.7,
        position_angle=0.4,
    )

    np.testing.assert_allclose(
        result.components["a"].p50,
        expected_a,
        equal_nan=True,
    )

    np.testing.assert_allclose(
        result.components["b"].p50,
        expected_b,
        equal_nan=True,
    )

    np.testing.assert_allclose(
        result.total.p50,
        expected_total,
        equal_nan=True,
    )


def test_posterior_profile_geometry_is_computed_once(
    monkeypatch,
):
    import baymorph.analysis.radial_profiles as module

    original = module.elliptical_radius_map

    calls = 0

    def counting_radius_map(
        *args,
        **kwargs,
    ):
        nonlocal calls
        calls += 1

        return original(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        module,
        "elliptical_radius_map",
        counting_radius_map,
    )

    samples = np.asarray(
        [
            [
                1.0,
                2.0,
            ],
            [
                3.0,
                4.0,
            ],
            [
                5.0,
                6.0,
            ],
        ]
    )

    compute_posterior_profile_bands(
        posterior=samples,
        model_factory=dummy_model_factory,
        image_shape=(
            21,
            21,
        ),
        radii=np.arange(
            0.0,
            6.0,
        ),
        center_x=10.0,
        center_y=10.0,
    )

    assert calls == 1


@pytest.mark.filterwarnings(
    "ignore:All-NaN slice encountered:RuntimeWarning"
)
def test_posterior_bands_of_the_data_image_equal_the_data_profile():
    from baymorph.analysis.radial_profiles import (
        elliptical_radius_map,
        radial_profile_statistics_from_image,
    )

    shape = (
        33,
        45,
    )

    geometry = {
        "center_x": 21.3,
        "center_y": 15.8,
        "axis_ratio": 0.65,
        "position_angle": 0.8,
    }

    radius = elliptical_radius_map(
        shape,
        **geometry,
    )

    rng = np.random.default_rng(
        2026
    )

    data = 50.0 * np.exp(
        -radius
        / 4.0
    ) + rng.normal(
        0.0,
        0.3,
        shape,
    )

    data[
        rng.random(
            shape
        )
        < 0.05
    ] = np.nan

    mask = np.zeros(
        shape,
        dtype=bool,
    )
    mask[
        2:7,
        30:40,
    ] = True
    mask |= (
        rng.random(
            shape
        )
        < 0.05
    )

    radii = np.asarray(
        [
            0.0,
            2.0,
            4.0,
            7.0,
            11.0,
            float(
                radius.max()
            )
            + 1.0,
            float(
                radius.max()
            )
            + 3.0,
        ]
    )

    assert np.any(
        np.isnan(
            data
        )
        & ~mask
    )

    class DataModel:
        def render_components(
            self,
            image_shape,
        ):
            assert image_shape == shape

            return {
                "galaxy": data,
            }

    result = compute_posterior_profile_bands(
        posterior=np.asarray(
            [
                [
                    1.0,
                ],
            ]
        ),
        model_factory=lambda sample: DataModel(),
        image_shape=shape,
        radii=radii,
        mask=mask,
        **geometry,
    )

    expected = radial_profile_statistics_from_image(
        data,
        radii=radii,
        mask=mask,
        **geometry,
    ).median

    assert np.isnan(
        expected[-1]
    )

    for band in (
        result.components[
            "galaxy"
        ],
        result.total,
    ):
        for profile in (
            band.p16,
            band.p50,
            band.p84,
        ):
            np.testing.assert_array_equal(
                profile,
                expected,
            )

            assert np.isnan(
                profile[-1]
            )
