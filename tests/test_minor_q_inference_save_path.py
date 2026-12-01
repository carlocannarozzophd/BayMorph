"""InferenceResult.save returns the path of the archive it wrote."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from baymorph.results import InferenceResult, PosteriorSamples


def _result() -> InferenceResult:
    return InferenceResult(
        posterior=PosteriorSamples(
            samples=np.asarray([[1.0, 2.0], [3.0, 4.0]]),
            weights=np.asarray([0.25, 0.75]),
            parameter_names=["x", "y"],
            log_likelihood=np.asarray([-2.0, -1.0]),
            log_prior=np.asarray([-0.5, -0.4]),
        ),
    )


@pytest.mark.parametrize(
    "name, written",
    [
        ("post.npz", "post.npz"),
        ("post", "post.npz"),
        ("post.v2", "post.v2.npz"),
        ("post.NPZ", "post.NPZ.npz"),
    ],
)
def test_the_returned_path_is_the_archive_written(
    tmp_path: Path, name: str, written: str
) -> None:
    result = _result()

    path = result.save(tmp_path / "run" / name)

    assert path == tmp_path / "run" / written
    assert path.is_file()
    assert sorted(item.name for item in (tmp_path / "run").iterdir()) == [written]

    loaded = InferenceResult.load(path)

    assert np.array_equal(loaded.samples, result.samples)
    assert np.array_equal(loaded.weights, result.weights)


def test_a_string_path_is_accepted(tmp_path: Path) -> None:
    path = _result().save(str(tmp_path / "post"))

    assert path == tmp_path / "post.npz"
    assert path.is_file()
