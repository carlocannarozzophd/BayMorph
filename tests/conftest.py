"""Fixtures shared by several test modules."""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import re
import tokenize
import urllib.request
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from baymorph.pipeline import calibration_bridges
from baymorph.rendering.effective_psf import SUBPIXEL_FACTOR
from baymorph.simulation.psf import EmpiricalPSF

# The continuous-integration machines have no LaTeX, so the tests draw figures
# with Matplotlib's Computer Modern mathtext unless BAYMORPH_USETEX is already
# set: BAYMORPH_USETEX=1 runs them with LaTeX.
os.environ.setdefault("BAYMORPH_USETEX", "0")

ACS_ANSWER_HEADERS = [
    "Detector",
    "Filter",
    "PHOTLAM [Å]",
    "PHOTFLAM [erg cm⁻² Å⁻¹ e⁻¹]",
    "STmag",
    "VEGAmag",
    "ABmag",
]

ACS_ANSWERS = {
    "2007-01-22": {
        "headers": ACS_ANSWER_HEADERS,
        "rows": [["WFC", "F814W", "8045.2", "7.1337e-20", "26.767", "25.500", "25.931"]],
    },
    "2004-04-15": {
        "headers": ACS_ANSWER_HEADERS,
        "rows": [["WFC", "F814W", "8047.4", "6.9951e-20", "26.788", "25.520", "25.952"]],
    },
    "2006-06-20": {
        "headers": ACS_ANSWER_HEADERS,
        "rows": [["WFC", "F814W", "8048.0", "7.0186e-20", "26.784", "25.517", "25.948"]],
    },
    "2006-07-20": {
        "headers": ACS_ANSWER_HEADERS,
        "rows": [["WFC", "F814W", "8045.1", "7.1281e-20", "26.768", "25.501", "25.932"]],
    },
}
"""Answers of the ACS Zeropoint Calculator of STScI to WFC F814W, received on
2026-10-20."""

ANSWER_TIME = "2026-10-20T08:15:02Z"


@pytest.fixture(autouse=True)
def _no_calibration_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that would reach a calibration service on the network.

    The requests of the bridges are refused, and so is any request that
    urllib would send over HTTP or HTTPS; a test of the transport replaces
    the second guard with its own answers.
    """

    def refuse(url, body, *, timeout):
        pytest.fail(f"A test tried to reach a calibration service: {url}")

    def refuse_transport(handler, request):
        pytest.fail(f"A test tried to send a request: {request.full_url}")

    monkeypatch.setattr(calibration_bridges, "post_json", refuse)
    monkeypatch.setattr(calibration_bridges, "_utc_now", lambda: ANSWER_TIME)
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", refuse_transport)
    monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", refuse_transport)


class FakeCalculator:
    """Answer the requests of the calibration bridges as the calculator did.

    ``calls`` records each request; ``answer`` replaces the answer of every
    date, ``by_date`` adds answers for other dates, and ``error`` is raised
    instead of answering. ``answers`` holds the answers received from the
    calculator by date, and ``asked_at`` the time every test reads.
    """

    answers = ACS_ANSWERS
    asked_at = ANSWER_TIME

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, float]] = []
        self.answer: object | None = None
        self.by_date: dict[str, object] = {}
        self.error: Exception | None = None

    def __call__(self, url, body, *, timeout):
        self.calls.append((url, dict(body), timeout))

        if self.error is not None:
            raise self.error

        if self.answer is not None:
            return deepcopy(self.answer)

        if body["date"] in self.by_date:
            return deepcopy(self.by_date[body["date"]])

        return deepcopy(ACS_ANSWERS[body["date"]])


@pytest.fixture
def acs_calculator(monkeypatch: pytest.MonkeyPatch) -> FakeCalculator:
    """Answer as the ACS Zeropoint Calculator, without the network."""
    fake = FakeCalculator()
    monkeypatch.setattr(calibration_bridges, "post_json", fake)

    return fake


def gaussian_subpixel_psf(sigma: float = 1.1, half: int = 7) -> EmpiricalPSF:
    """Return a smooth empirical PSF with kernels at every sub-pixel phase.

    The kernels sample a circular Gaussian at the pixel centres displaced by
    each phase, normalized to unit sum: a valid sub-pixel product for tests
    of placement and rendering, not a pixel-integrated PSF.
    """
    factor = SUBPIXEL_FACTOR
    centre = (factor - 1) // 2
    offsets = np.arange(2 * half + 1, dtype=float) - half
    kernels = np.empty((factor, factor, 2 * half + 1, 2 * half + 1))

    for j in range(factor):
        for i in range(factor):
            x = offsets + (i - centre) / factor
            y = offsets + (j - centre) / factor
            kernel = np.exp(
                -(x[None, :] ** 2 + y[:, None] ** 2) / (2.0 * sigma**2)
            )
            kernels[j, i] = kernel / kernel.sum()

    return EmpiricalPSF(kernels[centre, centre], subpixel_kernels=kernels)


@pytest.fixture
def subpixel_gaussian_psf() -> EmpiricalPSF:
    """Return :func:`gaussian_subpixel_psf` with its default width."""
    return gaussian_subpixel_psf()


TRUTH_REGISTRY = Path(__file__).parent / "truth_tests.txt"
"""Registry of the truth tests: one module-level test function per line."""

_TRUTH_ENTRY = re.compile(
    r"(?P<key>[^\s:]+\.py::[A-Za-z_][A-Za-z0-9_]*)  (?P<digest>[0-9a-f]{12})"
)


def read_truth_registry(path: Path) -> list[tuple[str, str]]:
    """Return the entries of the truth-test registry in file order.

    Parameters
    ----------
    path : pathlib.Path
        Registry file. Lines that start with ``#`` are comments and blank
        lines are skipped. Every other line holds a key,
        ``<file>::<function>`` with the file relative to the repository root,
        two spaces and the 12-digit lowercase hexadecimal digest of the
        function.

    Returns
    -------
    list of tuple of str
        The key and the registered digest of every entry.

    Raises
    ------
    FileNotFoundError
        If the registry does not exist.
    ValueError
        If a line does not follow the format or a key is listed twice.
    """
    if not path.is_file():
        raise FileNotFoundError(f"The truth-test registry {path} does not exist.")

    entries: list[tuple[str, str]] = []
    keys: set[str] = set()
    lines = path.read_text(encoding="utf-8").split("\n")

    for number, line in enumerate(lines, start=1):
        if not line.strip() or line.startswith("#"):
            continue

        match = _TRUTH_ENTRY.fullmatch(line)

        if match is None:
            raise ValueError(
                f"Line {number} of the truth-test registry {path} is not "
                "'<file>::<function>', two spaces and a 12-digit lowercase "
                f"hexadecimal digest: {line!r}."
            )

        if match["key"] in keys:
            raise ValueError(
                f"The truth-test registry {path} lists {match['key']} twice."
            )

        keys.add(match["key"])
        entries.append((match["key"], match["digest"]))

    return entries


def truth_test_source(path: Path, name: str) -> str:
    """Return the source of a module-level function without importing it.

    The lines are read as :mod:`linecache` reads them and the block starts at
    the first decorator, so the result equals :func:`inspect.getsource` of
    the function. When ``name`` is defined more than once, the last
    definition, the one pytest collects, is returned.

    Parameters
    ----------
    path : pathlib.Path
        Python file that defines the function.
    name : str
        Name of the function.

    Returns
    -------
    str
        Source of the function, decorators included.

    Raises
    ------
    LookupError
        If the file defines no module-level function ``name``.
    """
    with tokenize.open(path) as stream:
        lines = stream.readlines()

    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"

    tree = ast.parse("".join(lines), filename=str(path))
    definitions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    ]

    if not definitions:
        raise LookupError(f"{path} defines no module-level function {name}.")

    node = definitions[-1]
    first = node.decorator_list[0].lineno if node.decorator_list else node.lineno

    return "".join(inspect.getblock(lines[first - 1 :]))


def truth_test_digest(path: Path, name: str) -> str:
    """Return the registry digest of a module-level test function.

    The digest is the first 12 hexadecimal digits of the SHA-256 of the
    function's source, decorators included, encoded in UTF-8 with ``"\\n"``
    line endings.

    Parameters
    ----------
    path : pathlib.Path
        Python file that defines the function.
    name : str
        Name of the function.

    Returns
    -------
    str
        The 12-digit lowercase hexadecimal digest.
    """
    source = truth_test_source(path, name)
    source = source.replace("\r\n", "\n").replace("\r", "\n")

    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Mark every collected item of a registered truth test with ``truth``.

    The parametrizations of a function share its key, the node id without
    the ``[...]`` suffix. The hook runs before the selection by ``-m`` and
    only adds markers: it neither deselects nor reorders items.
    """
    try:
        entries = read_truth_registry(TRUTH_REGISTRY)
    except (OSError, ValueError) as error:
        raise pytest.UsageError(f"The truth tests cannot be marked: {error}") from error

    registered = {key for key, _ in entries}

    for item in items:
        if item.nodeid.partition("[")[0] in registered:
            item.add_marker(pytest.mark.truth)


@pytest.fixture(scope="session")
def truth_registry(pytestconfig: pytest.Config) -> SimpleNamespace:
    """Return the truth-test registry and the helpers that read it.

    ``path`` is the registry file and ``root`` the repository root its keys
    are relative to. ``read`` is :func:`read_truth_registry` and ``digest``
    is :func:`truth_test_digest`.
    """
    return SimpleNamespace(
        path=TRUTH_REGISTRY,
        root=pytestconfig.rootpath,
        read=read_truth_registry,
        digest=truth_test_digest,
    )


def fourier_samples(
    transfer,
    *,
    step: float,
    size: int,
    shifts,
    aliases: int = 2,
    period: int = 256,
) -> np.ndarray:
    """Return exact samples of a function known by its Fourier transform.

    The function is ``f(x, y)``, the inverse Fourier transform of
    ``transfer(u, v)``, with ``u`` and ``v`` in cycles per image pixel.
    Element ``[s, b, a]`` of the result is ``step**2`` times ``f`` at
    ``((a - h) * step + dx, (b - h) * step + dy)``, ``h = size // 2`` and
    ``(dx, dy) = shifts[s]``, both in image pixels: the flux of a sample
    cell for a smooth ``f``, so that the samples sum to ``transfer(0, 0)``
    when they cover ``f``. They come from the Poisson summation of
    ``transfer`` over ``aliases`` alias orders per side on a periodic grid
    of ``period`` samples, so ``f`` must decay within half a period and
    ``transfer`` must be negligible beyond ``(aliases + 1 / 2) / step``.
    """
    if size % 2 != 1 or not 0 < size < period:
        raise ValueError("size must be odd and smaller than the period.")

    xi = np.fft.fftfreq(period)
    spectra = []

    for mx in range(-aliases, aliases + 1):
        for my in range(-aliases, aliases + 1):
            u = (xi[None, :] + mx) / step
            v = (xi[:, None] + my) / step
            spectra.append(((mx, my), np.asarray(transfer(u, v), dtype=complex)))

    centre = period // 2
    half = size // 2
    window = slice(centre - half, centre + half + 1)
    shifts = np.atleast_2d(np.asarray(shifts, dtype=float))
    samples = np.empty((len(shifts), size, size))

    for index, (dx, dy) in enumerate(shifts):
        total = np.zeros((period, period), dtype=complex)

        for (mx, my), spectrum in spectra:
            total += spectrum * np.exp(2j * np.pi * (mx * dx + my * dy) / step)

        total *= np.exp(2j * np.pi * xi[None, :] * dx / step)
        total *= np.exp(2j * np.pi * xi[:, None] * dy / step)
        image = np.fft.fftshift(np.real(np.fft.ifft2(total)))
        samples[index] = image[window, window]

    return samples


def moffat_transfer(fwhm: float, beta: float = 2.5):
    """Return the transfer function of a circular Moffat profile of index 2.5.

    ``fwhm`` is the full width at half maximum of the profile in image
    pixels; for ``beta = 2.5`` the transfer function is ``(1 + z) exp(-z)``
    with ``z = 2 pi alpha rho``, ``alpha = fwhm / (2 sqrt(2**(1/beta) - 1))``.
    """
    if beta != 2.5:
        raise ValueError("Only the Moffat index 2.5 has a closed form here.")

    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))

    def transfer(u, v):
        z = 2.0 * np.pi * alpha * np.hypot(u, v)
        return (1.0 + z) * np.exp(-z)

    return transfer


def gaussian_transfer(fwhm: float, axis_ratio: float = 1.0, angle: float = 0.0):
    """Return the transfer function of a Gaussian profile.

    ``fwhm`` is the full width at half maximum along the major axis, which
    makes the angle ``angle`` (radians) with the ``x`` axis; ``axis_ratio``
    is the minor over the major width.
    """
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    cosine, sine = np.cos(angle), np.sin(angle)

    def transfer(u, v):
        major = cosine * u + sine * v
        minor = -sine * u + cosine * v
        return np.exp(
            -2.0 * np.pi**2 * sigma**2 * (major**2 + (axis_ratio * minor) ** 2)
        )

    return transfer


def kolmogorov_transfer(fwhm: float):
    """Return the long-exposure transfer function of Kolmogorov turbulence.

    ``exp(-3.44 (rho fwhm / 0.976)**(5/3))``, with ``fwhm`` in image pixels.
    """

    def transfer(u, v):
        return np.exp(-3.44 * (np.hypot(u, v) * fwhm / 0.976) ** (5.0 / 3.0))

    return transfer


def airy_transfer(wavelength_over_diameter: float):
    """Return the transfer function of a clear circular aperture.

    ``wavelength_over_diameter`` is lambda / D in image pixels; the transfer
    function vanishes beyond the cutoff ``D / lambda``.
    """
    cutoff = 1.0 / wavelength_over_diameter

    def transfer(u, v):
        x = np.clip(np.hypot(u, v) / cutoff, 0.0, 1.0)
        return (2.0 / np.pi) * (np.arccos(x) - x * np.sqrt(1.0 - x * x))

    return transfer


def with_pixel(transfer, width: float = 1.0):
    """Return ``transfer`` times the transfer function of a square pixel."""

    def product(u, v):
        return transfer(u, v) * np.sinc(width * u) * np.sinc(width * v)

    return product


def moved(transfer, dx: float, dy: float):
    """Return the transfer function of the function moved by ``(dx, dy)``."""

    def product(u, v):
        return transfer(u, v) * np.exp(-2j * np.pi * (u * dx + v * dy))

    return product


def exact_effective_cube(transfer, *, support: int, aliases: int = 2) -> np.ndarray:
    """Return the effective PSF of ``transfer`` at every sub-pixel phase.

    The effective PSF is the profile of ``transfer`` convolved with the
    square pixel; element ``[j, i]`` is its kernel at the phase
    ``((i - c) / f, (j - c) / f)``, ``f = SUBPIXEL_FACTOR`` and
    ``c = (f - 1) / 2``, sampled at the integer offsets of a support of side
    ``support`` and normalized to unit sum, the layout of
    :class:`baymorph.simulation.psf.EmpiricalPSF`.
    """
    factor = SUBPIXEL_FACTOR
    centre = (factor - 1) // 2
    phases = [
        ((i - centre) / factor, (j - centre) / factor)
        for j in range(factor)
        for i in range(factor)
    ]
    period = max(256, 2 ** int(np.ceil(np.log2(2 * support))))
    samples = fourier_samples(
        with_pixel(transfer),
        step=1.0,
        size=support,
        shifts=phases,
        aliases=aliases,
        period=period,
    )
    samples /= samples.sum(axis=(-2, -1), keepdims=True)

    return samples.reshape(factor, factor, support, support)


@pytest.fixture(scope="session")
def psf_reference() -> SimpleNamespace:
    """Return exact references for tests of PSF products.

    ``samples`` is :func:`fourier_samples`, ``effective_cube`` is
    :func:`exact_effective_cube`; ``moffat``, ``gaussian``, ``kolmogorov``
    and ``airy`` build transfer functions; ``with_pixel`` and ``moved``
    multiply them by the transfer function of a pixel or of a shift.
    """
    return SimpleNamespace(
        samples=fourier_samples,
        effective_cube=exact_effective_cube,
        moffat=moffat_transfer,
        gaussian=gaussian_transfer,
        kolmogorov=kolmogorov_transfer,
        airy=airy_transfer,
        with_pixel=with_pixel,
        moved=moved,
    )
