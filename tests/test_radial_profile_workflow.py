from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.pipeline.radial_profile import equal_weight_samples


def test_posterior_samples_prefers_equal_weight_samples():
    posterior = SimpleNamespace(
        equal_weight_samples=np.array([[1.0, 2.0]]),
        samples=np.array([[9.0, 9.0]]),
    )

    result = equal_weight_samples(posterior)

    assert np.array_equal(
        result,
        posterior.equal_weight_samples,
    )


def test_posterior_samples_refuses_raw_samples():
    # Their weights, if the object holds any, would be ignored.
    posterior = SimpleNamespace(
        samples=np.array([[3.0, 4.0]]),
    )

    with pytest.raises(TypeError, match="equal weight"):
        equal_weight_samples(posterior)
