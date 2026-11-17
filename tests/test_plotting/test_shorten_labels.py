"""Tests for x-tick filename shortening in group plots."""
from waveanalysis.plotting.group_plotting import _shorten_labels

NAMES = [
    "MAX_415DCE_DC11-12_OCRL-0nM_c-001_raw_crop_diff12.tif",
    "MAX_415DCE_DC11-12_OCRL-0nM_c-002_raw_crop_diff12.tif",
    "MAX_415DCE_DC11-12_OCRL-100nM_c-003_raw_crop_diff12.tif",
]


def test_strips_common_prefix_and_suffix():
    assert _shorten_labels(NAMES) == ["0nM_c-001", "0nM_c-002", "100nM_c-003"]


def test_strips_group_name_when_given():
    assert _shorten_labels(NAMES, groups=["-0nM", "-0nM", "100nM"]) == ["c-001", "c-002", "c-003"]


def test_cuts_only_at_separators():
    # shared 'c-0' is cut back to the '-' rather than splitting '001'
    assert _shorten_labels(["img_c-001_x.tif", "img_c-011_x.tif"]) == ["001", "011"]


def test_single_name_and_identical_names():
    assert _shorten_labels(["only_one.tif"]) == ["only_one"]
    assert _shorten_labels(["x_same", "x_same"]) == ["same", "same"]


def test_group_not_stripped_mid_token():
    # '10nM' must not be stripped from '100nM_...'
    assert _shorten_labels(["100nM_a.tif", "100nM_b.tif", "z_c.tif"], groups=["10nM"] * 3) == \
        ["100nM_a", "100nM_b", "z_c"]


def test_long_label_elided():
    out = _shorten_labels(["a_" + "x" * 40 + "_1", "a_" + "y" * 40 + "_2"], max_len=12)
    assert all(len(s) == 12 and "…" in s for s in out)
