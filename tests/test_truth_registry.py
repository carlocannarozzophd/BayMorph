"""Checks of the truth-test registry, ``tests/truth_tests.txt``."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

DIGEST = re.compile(r"[0-9a-f]{12}")


def test_truth_registry_parses(truth_registry: SimpleNamespace) -> None:
    """Every entry has a key and a digest; keys are unique and sorted."""
    entries = truth_registry.read(truth_registry.path)
    keys = [key for key, _ in entries]

    unsorted = f"The entries of {truth_registry.path} are not sorted by key."

    assert entries, f"The truth-test registry {truth_registry.path} is empty."
    assert len(set(keys)) == len(keys)
    assert all(DIGEST.fullmatch(digest) for _, digest in entries)
    assert keys == sorted(keys), unsorted


def test_registered_truth_tests_exist(truth_registry: SimpleNamespace) -> None:
    """Every entry names a module-level function of a file under tests/."""
    missing = []

    for key, _ in truth_registry.read(truth_registry.path):
        file, _, name = key.partition("::")
        parts = PurePosixPath(file).parts
        path = truth_registry.root / file

        if parts[0] != "tests" or ".." in parts or not path.is_file():
            missing.append(f"{key}: {file} is not a file under tests/.")
            continue

        try:
            truth_registry.digest(path, name)
        except LookupError as error:
            missing.append(f"{key}: {error}")

    assert not missing, "Registered truth tests not found:\n" + "\n".join(missing)


def test_registered_truth_test_files_are_tracked(
    truth_registry: SimpleNamespace,
) -> None:
    """Every file of the registry is tracked by git."""
    git = shutil.which("git")

    if git is None:
        pytest.skip("git is not available, so file tracking cannot be checked.")

    root = truth_registry.root
    top = subprocess.run(
        [git, "rev-parse", "--show-toplevel"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
        pytest.skip(
            f"{root} is not the root of a git work tree, so file tracking "
            "cannot be checked."
        )

    entries = truth_registry.read(truth_registry.path)
    files = sorted({key.partition("::")[0] for key, _ in entries})
    tracked = subprocess.run(
        [git, "ls-files", "--error-unmatch", "--", *files],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert tracked.returncode == 0, (
        "Registered truth tests live in files that git does not track:\n"
        f"{tracked.stderr}"
    )


def test_registered_truth_tests_are_unchanged(
    truth_registry: SimpleNamespace,
) -> None:
    """The source of every registered truth test matches its digest."""
    changed = []

    for key, registered in truth_registry.read(truth_registry.path):
        file, _, name = key.partition("::")

        try:
            current = truth_registry.digest(truth_registry.root / file, name)
        except (OSError, LookupError) as error:
            changed.append(f"{key}: registered {registered}, not found ({error})")
            continue

        if current != registered:
            changed.append(f"{key}: registered {registered}, current {current}")

    assert not changed, (
        "These registered truth tests changed:\n"
        + "\n".join(changed)
        + "\nA truth test checks the code against an independent answer at a "
        "stated tolerance. Its line in tests/truth_tests.txt must be updated "
        "deliberately, in the same commit as the change, with the reason "
        "recorded."
    )
