"""Tests for reading run settings used when regenerating group plots."""
from waveanalysis.data_workflows.regenerate_group_plots import (
    effective_settings, read_run_settings, save_viewer_settings,
)

LOG = """
2026-11-17 15:05
Group Names: ['-0nM', '10nM', '100nM']
Group Order: ['-0nM', '10nM', '100nM']
Group Display Names: {'-0nM': '0nM'}
Rise/Fall Landmark Height: 0.4
Dark Plots: True
Group Stats: True
Group Stats Test: parametric
"""


def test_read_run_settings_from_log(tmp_path):
    (tmp_path / "!log-202611171505.txt").write_text(LOG)
    s = read_run_settings(str(tmp_path))
    assert s["group_order"] == ['-0nM', '10nM', '100nM']
    assert s["group_labels"] == {'-0nM': '0nM'}
    assert s["dark_plots"] is True
    assert s["stats_test"] == "parametric"
    assert s["edge_height_fraction"] == 0.4
    assert s["channel_names"] is None


def test_defaults_without_log(tmp_path):
    s = read_run_settings(str(tmp_path))
    assert s["group_order"] is None and s["dark_plots"] is False


def test_viewer_overrides_and_channel_fallback(tmp_path):
    (tmp_path / "!log-202611171505.txt").write_text(LOG)
    save_viewer_settings(str(tmp_path), group_order=['100nM', '-0nM', '10nM'],
                         group_labels={'-0nM': 'Ctrl'})
    s = effective_settings(str(tmp_path), fallback_channel_names=["UtrCH", "rGBD", "", ""])
    assert s["group_order"] == ['100nM', '-0nM', '10nM']
    assert s["group_labels"] == {'-0nM': 'Ctrl'}
    assert s["channel_names"] == ["UtrCH", "rGBD", "", ""]
