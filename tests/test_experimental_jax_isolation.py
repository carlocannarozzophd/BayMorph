"""The experimental JAX likelihood stays out of the rest of the package.

These tests need no JAX: importing BayMorph, its command line or its runner
must import neither JAX nor ``baymorph.experimental``, importing the JAX
subpackage alone must not import JAX, and no module outside
``baymorph/experimental`` may import either.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "baymorph"
EXPERIMENTAL = PACKAGE / "experimental"
FORBIDDEN = ("jax", "jaxlib", "baymorph.experimental")


def _run(code: str) -> dict:
    """Run ``code`` in a fresh interpreter on this checkout; return its JSON."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr

    return json.loads(result.stdout.strip().splitlines()[-1])


def _loaded(prefixes: tuple[str, ...]) -> str:
    """Return code that lists the loaded modules named by ``prefixes``."""
    return (
        "sorted(name for name in sys.modules if any(name == prefix or "
        f"name.startswith(prefix + '.') for prefix in {prefixes!r}))"
    )


def _is_inside(path: str) -> bool:
    return Path(path).resolve().is_relative_to(PACKAGE)


def test_the_package_its_command_line_and_runner_import_no_jax() -> None:
    record = _run(
        "import json, sys\n"
        "import baymorph, baymorph.cli, baymorph.runner\n"
        "print(json.dumps({'file': baymorph.__file__, "
        f"'loaded': {_loaded(FORBIDDEN)}}}))"
    )

    # The installed environment may resolve baymorph to another checkout;
    # the check is meaningful only on this one.
    assert _is_inside(record["file"]), record["file"]
    assert record["loaded"] == []


def test_importing_the_jax_subpackage_imports_no_jax() -> None:
    record = _run(
        "import json, sys\n"
        "import baymorph.experimental.jax_likelihood as subpackage\n"
        "print(json.dumps({'file': subpackage.__file__, "
        "'callable': callable(subpackage.build_jax_likelihood), "
        f"'loaded': {_loaded(('jax', 'jaxlib'))}}}))"
    )

    assert _is_inside(record["file"]), record["file"]
    assert record["callable"] is True
    assert record["loaded"] == []


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)

    if parts[-1] == "__init__":
        parts.pop()

    return ".".join(parts)


def _imported_names(path: Path, root: Path = ROOT) -> set[str]:
    """Return the absolute names a source file imports, relative ones resolved.

    ``root`` is the directory that holds the top-level package. ``from
    package import name`` yields both ``package`` and ``package.name``, since
    the name may be a submodule.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module = _module_name(path, root)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - (node.level - 1)])
                source = ".".join(part for part in (base, node.module) if part)
            else:
                source = str(node.module)

            names.add(source)
            names.update(f"{source}.{alias.name}" for alias in node.names)

    return names


def _forbidden(names: set[str]) -> list[str]:
    return sorted(
        name
        for name in names
        if any(name == root or name.startswith(root + ".") for root in FORBIDDEN)
    )


def test_no_module_outside_the_subpackage_imports_jax_or_it() -> None:
    found = []

    for path in sorted(PACKAGE.rglob("*.py")):
        if path.is_relative_to(EXPERIMENTAL):
            continue

        hits = _forbidden(_imported_names(path))

        if hits:
            found.append(f"{path.relative_to(ROOT).as_posix()}: {hits}")

    assert found == []


def test_the_import_scan_sees_every_form_of_import(tmp_path: Path) -> None:
    """The scan of the previous test catches absolute and relative forms."""
    forms = {
        "import jax\n": "jax",
        "import jax.numpy as jnp\n": "jax.numpy",
        "from jax import numpy\n": "jax",
        "from jaxlib import xla_client\n": "jaxlib",
        "import baymorph.experimental.jax_likelihood\n": "baymorph.experimental",
        "from baymorph.experimental import jax_likelihood\n": "baymorph.experimental",
        "from . import experimental\n": "baymorph.experimental",
        "from .experimental import jax_likelihood\n": "baymorph.experimental",
    }
    package = tmp_path / "baymorph"
    package.mkdir()

    for source, root in forms.items():
        path = package / "__init__.py"
        path.write_text(source, encoding="utf-8")
        hits = _forbidden(_imported_names(path, tmp_path))

        assert any(hit == root or hit.startswith(root + ".") for hit in hits), source

    nested = package / "fitting"
    nested.mkdir()
    path = nested / "module.py"
    path.write_text("from ..experimental.jax_likelihood import x\n", encoding="utf-8")

    assert "baymorph.experimental.jax_likelihood" in _forbidden(
        _imported_names(path, tmp_path)
    )
