"""Tests for the ROI crop (circle / polygon masks over the box-bin grid)."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from waveanalysis.data_workflows._helpers import _apply_roi_crop
from waveanalysis.data_workflows.combined_workflow import combined_workflow
from waveanalysis.data_workflows.rolling_workflow import rolling_workflow
from waveanalysis.image_props.image_bin_calc import create_multi_frame_bin_array
from waveanalysis.image_props.roi_mask import (
    expand_to_grid,
    is_valid_roi,
    load_rois,
    roi_bin_index,
    roi_bin_overlap,
    roi_pixel_mask,
    save_rois,
)

STANDARD_DIR = Path("tests/assets/standard")
CIRCLE = {"shape": "ellipse", "bbox": [20, 20, 72, 72]}


def test_is_valid_roi():
    assert is_valid_roi(CIRCLE)
    assert is_valid_roi({"shape": "polygon", "points": [[0, 0], [5, 0], [5, 5]]})
    assert not is_valid_roi({"shape": "polygon", "points": [[0, 0], [5, 0]]})
    assert not is_valid_roi({"shape": "ellipse", "bbox": [3, 3, 3, 9]})
    assert not is_valid_roi({"shape": "star"})


def test_pixel_mask_circle_area():
    mask = roi_pixel_mask({"shape": "ellipse", "bbox": [0, 0, 99, 99]}, (100, 100))
    assert mask.shape == (100, 100)
    assert mask[50, 50] and not mask[0, 0]
    assert abs(mask.sum() - np.pi * 50 ** 2) / (np.pi * 50 ** 2) < 0.03


def test_pixel_mask_polygon():
    mask = roi_pixel_mask({"shape": "polygon", "points": [[10, 10], [30, 10], [30, 20], [10, 20]]}, (40, 40))
    assert mask[15, 20] and not mask[25, 20]
    assert mask.sum() == 21 * 11


def test_overlap_grid_matches_bin_grid():
    """The overlap grid must line up 1:1 with create_multi_frame_bin_array's bins."""
    box, step = 20, 10
    image = np.random.default_rng(0).random((12, 1, 2, 93, 93))
    props = {"box_size": box, "step": step, "num_channels": 2, "num_frames": 12}
    _, num_bins, nx, ny = create_multi_frame_bin_array(image, props)
    overlap = roi_bin_overlap(CIRCLE, (93, 93), box, step)
    assert overlap.shape == (nx, ny)
    assert overlap.size == num_bins


def test_overlap_threshold():
    full = {"shape": "polygon", "points": [[0, 0], [92, 0], [92, 92], [0, 92]]}
    assert roi_bin_index(full, (93, 93), 20, 20, 1.0).size == 16
    # a box entirely inside the ROI is kept; corners of the grid are not
    idx = roi_bin_index(CIRCLE, (93, 93), 20, 20, 0.75)
    assert 0 < idx.size < 16
    assert 0 not in idx and 15 not in idx
    # a looser threshold keeps at least as many bins
    assert roi_bin_index(CIRCLE, (93, 93), 20, 20, 0.25).size >= idx.size


def test_expand_to_grid_round_trip():
    props = {"roi_bin_index": np.array([1, 2, 5]), "num_x_bins": 2, "num_y_bins": 3}
    values = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
    full = expand_to_grid(values, props)
    assert full.shape == (2, 6)
    np.testing.assert_array_equal(full[0, [1, 2, 5]], [10, 20, 30])
    assert np.isnan(full[0, [0, 3, 4]]).all()
    # no ROI -> unchanged
    assert expand_to_grid(values, {}) is values


def test_save_load_round_trip(tmp_path):
    assert load_rois(tmp_path) == {}
    save_rois(tmp_path, {"a.tif": CIRCLE, "bad.tif": {"shape": "polygon", "points": []}})
    assert load_rois(tmp_path) == {"a.tif": CIRCLE}
    save_rois(tmp_path, {})
    assert not (tmp_path / "wave_rois.json").exists()


def test_apply_roi_crop():
    bin_values = np.arange(5 * 2 * 16, dtype=float).reshape(5, 2, 16)
    props = {"box_size": 20, "step": 20, "num_x_bins": 4, "num_y_bins": 4}
    log = {}
    cropped, n = _apply_roi_crop(bin_values, props, {"x.tif": CIRCLE}, "x.tif", (93, 93), 0.75, log)
    idx = props["roi_bin_index"]
    assert n == idx.size == cropped.shape[-1]
    np.testing.assert_array_equal(cropped, bin_values[..., idx])
    assert props["num_grid_bins"] == 16

    # file without an ROI is left untouched
    props2 = {"box_size": 20, "step": 20}
    same, n2 = _apply_roi_crop(bin_values, props2, {"x.tif": CIRCLE}, "other.tif", (93, 93), 0.75, log)
    assert same is bin_values and n2 == 16 and "roi_bin_index" not in props2

    # an ROI too small for any box raises a clear error
    tiny = {"shape": "ellipse", "bbox": [40, 40, 44, 44]}
    with pytest.raises(ValueError, match="No bins overlap"):
        _apply_roi_crop(bin_values, {"box_size": 20, "step": 20}, {"x.tif": tiny}, "x.tif", (93, 93), 0.75, log)


def _log_params():
    return {"Files Processed": [], "Files Not Processed": [], "Errors": [],
            "Frame Interval": [], "Pixel Size": []}


@pytest.fixture
def roi_folder(tmp_path):
    for name in ("1_Group1.tif", "1_Group2.tif"):
        shutil.copy(STANDARD_DIR / name, tmp_path / name)
    # ROI on one file only; the other is analyzed whole
    save_rois(tmp_path, {"1_Group1.tif": CIRCLE})
    return tmp_path


def _run_standard(folder, use_roi, log, plots=False):
    flags = {k: False for k in ("plot_summary_ACFs", "plot_summary_CCFs", "plot_summary_peaks",
                                 "plot_metric_correlations", "plot_indv_ACFs", "plot_indv_CCFs",
                                 "plot_indv_peaks", "plot_heatmaps", "plot_fts", "dark_plots")}
    flags["calc_phase_lag"] = False
    if plots:
        flags.update(plot_heatmaps=True, plot_indv_peaks=True, plot_summary_ACFs=True,
                     calc_phase_lag=True)
    return combined_workflow(
        folder_path=str(folder), group_names=[""], log_params=log, analysis_type="standard",
        acf_peak_thresh=0.1, ccf_peak_thresh=0.1, small_shifts_correction=True,
        plot_flags=flags, box_size=20, bin_shift=20, test=not plots,
        smoothing_params=None, smoothing=False, use_roi=use_roi, roi_min_overlap=0.75,
    )


def test_standard_workflow_with_roi(roi_folder):
    log = _log_params()
    with_roi = _run_standard(roi_folder, True, log).set_index("File Name")
    without = _run_standard(roi_folder, False, _log_params()).set_index("File Name")
    assert not log["Errors"]

    expected = roi_bin_index(CIRCLE, (93, 93), 20, 20, 0.75).size
    assert with_roi.loc["1_Group1.tif", "Num Bins"] == expected < 16
    assert with_roi.loc["1_Group2.tif", "Num Bins"] == without.loc["1_Group2.tif", "Num Bins"]
    pd.testing.assert_series_equal(with_roi.loc["1_Group2.tif"], without.loc["1_Group2.tif"])
    assert any("1_Group1.tif" in line and "bins kept" in line for line in log["ROI"])


def test_standard_workflow_with_roi_plots(roi_folder):
    """Heatmaps / phase-lag maps / per-bin plots must work with a cropped grid."""
    log = _log_params()
    _run_standard(roi_folder, True, log, plots=True)
    assert not log["Errors"], log["Errors"]
    out = next(roi_folder.glob("0_signalProcessing-*"))
    assert (out / "1_Group1" / "Metric_Heatmaps" / "Bin Reference Chart.png").exists()
    n_kept = roi_bin_index(CIRCLE, (93, 93), 20, 20, 0.75).size
    peak_plots = list((out / "1_Group1" / "Individual_peak_plots").rglob("*.png"))
    assert len(peak_plots) == 2 * n_kept


def test_rolling_workflow_with_roi(roi_folder):
    log = _log_params()
    log.update({"Submovies Used": [], "Plotting errors": []})
    result = rolling_workflow(
        folder_path=str(roi_folder), log_params=log, box_size=20, bin_shift=20,
        subframe_size=100, subframe_roll=100, acf_peak_thresh=0.1, ccf_peak_thresh=0.1,
        small_shifts_correction=True, test=True, smoothing=False,
        use_roi=True, roi_min_overlap=0.75,
    )
    assert not log["Errors"], log["Errors"]
    assert any("1_Group1.tif" in line and "bins kept" in line for line in log["ROI"])
    assert result is not None
