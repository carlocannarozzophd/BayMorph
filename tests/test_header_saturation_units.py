"""The saturation level of a header is a level of the image only in counts."""

from __future__ import annotations

from pathlib import Path

import pytest
from astropy.io import fits

import baymorph
from baymorph.core.header_metadata import read_header
from baymorph.pipeline.advisor import _settle_psf_max_peak
from baymorph.pipeline.prior_proposals import propose_psf_max_peak

RESOURCES = Path(baymorph.__file__).parent / "resources"

# The conventions read by the advisor and those of the new preparation
# differ only in these files, for the reasons given.
DECLARED_DIFFERENCES = {
    # The new preparation names the detector keywords, not the raw frames.
    "eso_raw.yaml",
    # Whether BKGMED is in the units of a VST-Tube coadd is still open.
    "vst_tube.yaml",
}


def _header(unit: str | None) -> fits.Header:
    header = fits.Header()

    if unit is not None:
        header["BUNIT"] = unit

    header["EXPTIME"] = 600.0
    header["SATURATE"] = 60000.0
    return header


@pytest.mark.parametrize("unit", ["ADU", "adu", "DN", "COUNTS", "ELECTRONS"])
def test_saturation_of_an_image_in_counts_is_a_level_of_the_image(unit) -> None:
    saturation = read_header(_header(unit))["saturation"]

    assert saturation.status == "convention"
    assert saturation.value == pytest.approx(60000.0)
    assert saturation.unit == "image"
    assert propose_psf_max_peak(read_header(_header(unit)))[0] == pytest.approx(30000.0)


@pytest.mark.parametrize(
    "unit", ["adu/s", "electron/s", "nJy", "MJy/sr", "nanomaggy", None]
)
def test_saturation_of_a_rate_or_calibrated_image_is_ambiguous(unit) -> None:
    reading = read_header(_header(unit))
    saturation = reading["saturation"]

    assert saturation.status == "ambiguous"
    assert saturation.value is None
    assert saturation.raw_value == pytest.approx(60000.0)
    assert "only when the image unit is one of" in saturation.note

    peak, detail = propose_psf_max_peak(reading)

    assert peak is None
    assert "ambiguous" in detail


def test_the_advisor_warns_instead_of_taking_saturate_of_a_rate_image() -> None:
    record, warning = _settle_psf_max_peak(read_header(_header("adu/s")), {})

    assert record["value"] is None
    assert record["source"] == "default"
    assert warning is not None
    assert "not checked against the detector saturation" in warning

    options: dict = {}
    record, warning = _settle_psf_max_peak(read_header(_header("adu")), options)

    assert record == {
        "value": pytest.approx(30000.0),
        "source": "header",
        "detail": "0.5 times the saturation level 60000 (SATURATE, generic)",
    }
    assert warning is None
    assert options["psf_max_peak"] == pytest.approx(30000.0)


def test_a_declared_image_unit_decides_the_saturation_rule() -> None:
    counts = read_header(_header(None), declarations={"image_unit": "ADU"})

    assert counts["saturation"].status == "convention"
    assert counts["saturation"].value == pytest.approx(60000.0)

    rate = read_header(_header(None), declarations={"image_unit": "adu/s"})

    assert rate["saturation"].status == "ambiguous"


def test_one_of_rules_are_validated_and_described(tmp_path) -> None:
    from baymorph.core.header_metadata import load_header_conventions

    def write(rule: str) -> Path:
        path = tmp_path / "custom.yaml"
        path.write_text(
            "name: custom\n"
            "title: Custom\n"
            "priority: 10\n"
            "references: [A test convention.]\n"
            "match:\n"
            f"  - {rule}\n"
            "quantities:\n"
            "  telescope:\n"
            "    keywords: [TELESCOP]\n"
        )
        return path

    convention = load_header_conventions([write("{keyword: TELESCOP, one_of: [A, B]}")])
    rule = next(item for item in convention if item.name == "custom").rules[0]

    assert rule.one_of == ("A", "B")
    assert rule.describe() == "TELESCOP is one of 'A', 'B'"

    for bad in (
        "{keyword: TELESCOP, one_of: []}",
        "{keyword: TELESCOP, one_of: A}",
        "{keyword: TELESCOP, one_of: [A, '']}",
    ):
        with pytest.raises(ValueError, match="one_of must be a non-empty list"):
            load_header_conventions([write(bad)])

    with pytest.raises(ValueError, match="exactly one of present, equals"):
        load_header_conventions([write("{keyword: TELESCOP, one_of: [A], equals: A}")])


def test_the_two_convention_folders_differ_only_where_declared() -> None:
    advisor = RESOURCES / "header_conventions"
    preparation = RESOURCES / "preparation" / "header_conventions"
    names = sorted(path.name for path in advisor.glob("*.yaml"))

    assert names == sorted(path.name for path in preparation.glob("*.yaml"))

    differing = {
        name
        for name in names
        if (advisor / name).read_bytes() != (preparation / name).read_bytes()
    }

    assert differing == DECLARED_DIFFERENCES
