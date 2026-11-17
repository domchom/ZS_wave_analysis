"""Tests for per-image exclusions (waveanalysis/housekeeping/exclusions.py)."""
import math

import pandas as pd

from waveanalysis.housekeeping.exclusions import (
    ALL_METRICS,
    add_exclusion,
    apply_exclusions,
    count_exclusions,
    load_exclusions,
    load_notes,
    remove_exclusion,
    save_exclusions,
)

SHIFT = "Ch1-Ch2 Mean CCF % Phase Shift"


def _df():
    return pd.DataFrame({
        "File Name": ["a", "b", "c"],
        "Group Name": ["g1", "g1", "g2"],
        "Ch 1 Mean Period": [1.0, 2.0, 3.0],
        "Ch 1 StdDev Period": [0.1, 0.2, 0.3],
        SHIFT: [10.0, 20.0, 30.0],
        "Ch1-Ch2 StdDev CCF % Phase Shift": [1.0, 2.0, 3.0],
        "Ch1-Ch2 SEM CCF % Phase Shift": [0.5, 0.5, 0.5],
    })


def test_apply_no_exclusions_returns_same():
    df = _df()
    assert apply_exclusions(df, {}) is df


def test_exclude_all_metrics_drops_row():
    out = apply_exclusions(_df(), {"b": {ALL_METRICS}})
    assert out["File Name"].tolist() == ["a", "c"]


def test_exclude_single_metric_blanks_only_that_metric():
    out = apply_exclusions(_df(), {"b": {SHIFT}})
    row = out.loc[out["File Name"] == "b"].iloc[0]
    assert math.isnan(row[SHIFT])
    assert math.isnan(row["Ch1-Ch2 StdDev CCF % Phase Shift"])
    assert math.isnan(row["Ch1-Ch2 SEM CCF % Phase Shift"])
    assert row["Ch 1 Mean Period"] == 2.0
    assert len(out) == 3


def test_apply_does_not_mutate_input():
    df = _df()
    apply_exclusions(df, {"a": {ALL_METRICS}, "b": {SHIFT}})
    assert len(df) == 3 and df.loc[1, SHIFT] == 20.0


def test_unknown_file_and_metric_ignored():
    out = apply_exclusions(_df(), {"zzz": {ALL_METRICS}, "a": {"Not A Column"}})
    assert len(out) == 3


def test_all_metrics_supersedes_per_metric():
    ex = {}
    add_exclusion(ex, "a", SHIFT)
    add_exclusion(ex, "a", ALL_METRICS)
    assert ex == {"a": {ALL_METRICS}}
    add_exclusion(ex, "a", SHIFT)
    assert ex == {"a": {ALL_METRICS}}


def test_remove_and_count():
    ex = {}
    add_exclusion(ex, "a", SHIFT)
    add_exclusion(ex, "a", "Ch 1 Mean Period")
    add_exclusion(ex, "b")
    assert count_exclusions(ex) == 3
    remove_exclusion(ex, "a", SHIFT)
    remove_exclusion(ex, "b", ALL_METRICS)
    assert ex == {"a": {"Ch 1 Mean Period"}}


def test_save_load_roundtrip(tmp_path):
    ex = {"a": {SHIFT, "Ch 1 Mean Period"}, "b": {ALL_METRICS}}
    save_exclusions(str(tmp_path), ex)
    assert load_exclusions(str(tmp_path)) == ex
    save_exclusions(str(tmp_path), {})
    assert load_exclusions(str(tmp_path)) == {}
    assert not list(tmp_path.iterdir())


def test_load_corrupt_file_returns_empty(tmp_path):
    (tmp_path / "!excluded_images.json").write_text("{not json")
    assert load_exclusions(str(tmp_path)) == {}


def test_notes_roundtrip_and_kept_when_not_passed(tmp_path):
    save_exclusions(str(tmp_path), {"a": {ALL_METRICS}}, notes={"a": " drift ", "b": "  "})
    assert load_notes(str(tmp_path)) == {"a": "drift"}
    save_exclusions(str(tmp_path), {"a": {ALL_METRICS}, "c": {SHIFT}})
    assert load_notes(str(tmp_path)) == {"a": "drift"}


def test_notes_alone_keep_file(tmp_path):
    save_exclusions(str(tmp_path), {}, notes={"a": "check focus"})
    assert load_exclusions(str(tmp_path)) == {}
    assert load_notes(str(tmp_path)) == {"a": "check focus"}
