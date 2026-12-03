"""Values that the provenance of a fit cannot record are refused at validation.

The completion marker of a fit hashes its configuration, and the whole file
is held to that rule. A YAML date, set, non-finite number or non-string key,
which it cannot hash, is refused before any work, with its key path; null
stays legal.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from baymorph.pipeline.checkpoint_signing import checkpoint_signature_value
from baymorph.pipeline.config import load_config, resolve_config, validate_config

ROOT = Path(__file__).resolve().parents[1]

BASE = """\
object:
  name: PGC1
data:
  image_path: image.fits
outputs:
  root: runs
"""


def _load(tmp_path: Path, extra: str) -> dict:
    path = tmp_path / "config.yaml"
    path.write_text(BASE + extra, encoding="utf-8")

    return load_config(path)


@pytest.mark.parametrize(
    ("extra", "error", "where"),
    [
        (
            "diagnostics:\n  titles:\n    single_sersic: 2024-05-01\n",
            TypeError,
            "'diagnostics.titles.single_sersic'",
        ),
        ("simulation:\n  seed: .nan\n", ValueError, "'simulation.seed'"),
        (
            "fit:\n  sampler:\n    run:\n      timeout: .inf\n",
            ValueError,
            "'fit.sampler.run.timeout'",
        ),
        ("diagnostics:\n  titles:\n    1: First\n", TypeError, "'diagnostics.titles'"),
        (
            "simulation:\n  shape: [64, .inf]\n",
            ValueError,
            "'simulation.shape[1]'",
        ),
        ("simulation:\n  tags: !!set {a, b}\n", TypeError, "'simulation.tags'"),
    ],
    ids=["date", "nan", "inf", "integer-key", "inf-in-list", "set"],
)
def test_an_unrecordable_value_is_refused_with_its_key_path(
    tmp_path: Path, extra: str, error: type[Exception], where: str
) -> None:
    config = _load(tmp_path, extra)

    with pytest.raises(error) as raised:
        validate_config(config)

    assert where in str(raised.value)

    with pytest.raises(error):
        resolve_config(config)


def test_null_stays_legal(tmp_path: Path) -> None:
    config = _load(
        tmp_path,
        "data:\n  image_path: image.fits\n  hdu: null\n  pixel_scale: null\n",
    )

    validate_config(config)


@pytest.mark.parametrize(
    "path",
    [
        ROOT / "configs" / "simulated_galaxy.yaml",
        ROOT / "baymorph" / "resources" / "configs" / "simulated_galaxy.yaml",
    ],
    ids=lambda path: path.parent.name,
)
def test_packaged_configs_are_recordable(path: Path) -> None:
    resolved = resolve_config(load_config(path))

    validate_config(resolved)
    checkpoint_signature_value(resolved)
