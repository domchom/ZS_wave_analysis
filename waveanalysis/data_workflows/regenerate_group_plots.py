"""
Re-make the group-level outputs of a finished run after the user changes
per-image exclusions (see waveanalysis.housekeeping.exclusions).

Run settings (group order, display names, channel names, stats, dark mode) are
read back from the run's ``!log-*.txt`` so regenerated plots match the
originals. The Plot Viewer can override group order / display names; those
overrides are stored in ``!plot_viewer_settings.json`` in the results folder.
"""
import ast
import glob
import os

import matplotlib.pyplot as plt

import waveanalysis.plotting as pt
import waveanalysis.housekeeping.housekeeping_functions as hf
from waveanalysis.housekeeping.exclusions import (
    ALL_METRICS, apply_exclusions, count_exclusions,
)
from waveanalysis.summarize_save.save_stats import save_parameter_means_to_csv

VIEWER_SETTINGS_FILENAME = "!plot_viewer_settings.json"

GROUP_COMPARISON_DIR = "group_comparison_graphs"
QUALITY_DIR = "quality_assessment_graphs"
CORRELATIONS_DIR = "group_metric_correlations"
MEANS_DIR = "mean_parameter_measurements"

# log key -> (settings key, default)
_LOG_KEYS = {
    "Group Names": ("group_names", None),
    "Group Order": ("group_order", None),
    "Group Display Names": ("group_labels", None),
    "Channel Names": ("channel_names", None),
    "Rise/Fall Landmark Height": ("edge_height_fraction", 0.5),
    "Dark Plots": ("dark_plots", False),
    "Group Stats": ("add_stats", True),
    "Group Stats Test": ("stats_test", "nonparametric"),
    "Group Zero Axis": ("zero_axis", False),
}


def _parse_value(text: str):
    text = text.strip()
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def read_run_settings(results_path: str) -> dict:
    """Plotting settings recorded in the run's newest log, with defaults."""
    settings = {key: default for key, default in _LOG_KEYS.values()}
    logs = sorted(glob.glob(os.path.join(results_path, "!log-*.txt")))
    if logs:
        try:
            with open(logs[-1]) as f:
                for line in f:
                    name, sep, value = line.partition(":")
                    if sep and name in _LOG_KEYS:
                        settings[_LOG_KEYS[name][0]] = _parse_value(value)
        except OSError:
            pass
    return settings


def read_viewer_settings(results_path: str) -> dict:
    import json
    path = os.path.join(results_path, VIEWER_SETTINGS_FILENAME)
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_viewer_settings(results_path: str, **updates) -> None:
    import json
    data = read_viewer_settings(results_path)
    data.update(updates)
    with open(os.path.join(results_path, VIEWER_SETTINGS_FILENAME), "w") as f:
        json.dump(data, f, indent=2)


def effective_settings(results_path: str, fallback_channel_names=None) -> dict:
    """Run-log settings, overridden by Plot Viewer choices (order, names, stats)."""
    settings = read_run_settings(results_path)
    viewer = read_viewer_settings(results_path)
    for key in ("group_order", "group_labels", "add_stats", "stats_test", "zero_axis"):
        if key in viewer:
            settings[key] = viewer[key]
    if not settings.get("channel_names") and fallback_channel_names:
        settings["channel_names"] = list(fallback_channel_names)
    return settings


def _exclusion_note(exclusions: dict) -> str:
    n_all = sum(1 for m in exclusions.values() if ALL_METRICS in m)
    n_partial = len(exclusions) - n_all
    parts = []
    if n_all:
        parts.append(f"{n_all} image(s) excluded")
    if n_partial:
        parts.append(f"{n_partial} image(s) excluded from some metrics")
    return "; ".join(parts)


def _stamp(figs: dict, note: str) -> None:
    if not note:
        return
    for fig in figs.values():
        fig.text(0.995, 0.005, note, ha="right", va="bottom", fontsize=7,
                 color="#888888", alpha=0.9)


def _save_replacing(figs: dict, out_dir: str, group_by_metric: bool = False) -> int:
    """Save figures, then delete PNGs in ``out_dir`` this pass did not write
    (e.g. a metric left with no data after exclusions) so no stale plot remains."""
    os.makedirs(out_dir, exist_ok=True)
    written = set()
    for name, fig in figs.items():
        target = out_dir
        if group_by_metric:
            target = os.path.join(out_dir, hf.categorize_metric(name))
            os.makedirs(target, exist_ok=True)
        path = os.path.join(target, f"{hf.sanitize_filename(name)}.png")
        fig.savefig(path)
        plt.close(fig)
        written.add(os.path.abspath(path))
    for root, _dirs, files in os.walk(out_dir):
        for f in files:
            path = os.path.abspath(os.path.join(root, f))
            if f.lower().endswith(".png") and path not in written:
                os.remove(path)
    return len(written)


def regenerate_group_plots(
    results_path: str,
    summary_df,
    exclusions: dict,
    settings: dict,
    include_correlations: bool = None,
) -> dict:
    """
    Re-make group comparison, quality-assessment (incl. per-image reliability)
    and, when present, group correlation plots plus the per-metric means
    tables, using ``summary_df`` with ``exclusions`` applied.

    Returns ``{output folder name: number of files written}``.
    """
    filtered = apply_exclusions(summary_df, exclusions)
    note = _exclusion_note(exclusions)
    log_params = {"Plotting errors": []}
    common = dict(
        dark_plots=bool(settings.get("dark_plots")),
        group_order=settings.get("group_order"),
        group_labels=settings.get("group_labels"),
    )
    stats = dict(add_stats=bool(settings.get("add_stats", True)),
                 stats_test=settings.get("stats_test") or "nonparametric",
                 zero_axis=bool(settings.get("zero_axis", False)))
    names = dict(channel_names=settings.get("channel_names"),
                 edge_height_fraction=settings.get("edge_height_fraction") or 0.5)
    written = {}

    if "Group Name" in filtered.columns:
        figs = pt.generate_group_comparison(summary_df=filtered, log_params=log_params,
                                            **common, **stats, **names)
        _stamp(figs, note)
        written[GROUP_COMPARISON_DIR] = _save_replacing(
            figs, os.path.join(results_path, GROUP_COMPARISON_DIR), group_by_metric=True)

        quality = {}
        quality.update(pt.generate_group_detection_quality(summary_df=filtered, log_params=log_params,
                                                           **common, **stats, **names))
        quality.update(pt.generate_group_coverage(summary_df=filtered, log_params=log_params,
                                                  **common, **stats))
        _stamp(quality, note)
        # Reliability plots use the unfiltered data so excluded images show greyed out.
        quality.update(pt.generate_group_per_image_reliability(
            summary_df=summary_df, log_params=log_params, exclusions=exclusions, **common, **names))
        written[QUALITY_DIR] = _save_replacing(quality, os.path.join(results_path, QUALITY_DIR))

        corr_dir = os.path.join(results_path, CORRELATIONS_DIR)
        if include_correlations is None:
            include_correlations = os.path.isdir(corr_dir)
        if include_correlations:
            corr = pt.generate_group_metric_correlations(
                summary_df=filtered, dark_plots=common["dark_plots"], **names)
            _stamp(corr, note)
            written[CORRELATIONS_DIR] = _save_replacing(corr, corr_dir)

    group_names = settings.get("group_names")
    if group_names and "File Name" in filtered.columns:
        tables = save_parameter_means_to_csv(summary_df=filtered, group_names=group_names)
        means_dir = os.path.join(results_path, MEANS_DIR)
        for filename, table in tables.items():
            category_dir = os.path.join(means_dir, hf.categorize_metric(filename))
            os.makedirs(category_dir, exist_ok=True)
            table.to_csv(os.path.join(category_dir, filename), index=False)
        written[MEANS_DIR] = len(tables)

    written["_count"] = count_exclusions(exclusions)
    return written
