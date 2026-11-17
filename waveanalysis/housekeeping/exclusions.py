"""
Per-image exclusions for group-level plots.

Users can flag images whose data is unreliable, either for every metric or
only for specific metrics. Exclusions are stored next to the summary CSV as
``!excluded_images.json`` so they persist between Plot Viewer sessions, and are
applied to the summary DataFrame before group comparison / correlation /
scatter plots are built. The summary CSV itself is never modified.

File format::

    {"version": 1,
     "exclusions": {"<File Name>": ["*"] | ["<Mean column>", ...]},
     "notes": {"<File Name>": "<why it was excluded>"}}

``"*"`` means "exclude this image from every metric". Metric entries are the
summary CSV's ``Mean`` column names (e.g. ``"Ch1-Ch2 Mean CCF % Phase Shift"``);
the matching Median/StdDev/SEM columns are excluded with them.
"""
import json
import os

import numpy as np
import pandas as pd

EXCLUSIONS_FILENAME = "!excluded_images.json"
ALL_METRICS = "*"
_STAT_WORDS = ("Mean", "Median", "StdDev", "SEM")


def exclusions_path(results_path: str) -> str:
    return os.path.join(results_path, EXCLUSIONS_FILENAME)


def _read(results_path: str) -> dict:
    path = exclusions_path(results_path)
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def load_exclusions(results_path: str) -> dict:
    """Return ``{file_name: set(metrics)}``; empty if no file or unreadable."""
    raw = _read(results_path).get("exclusions", {})
    return {str(k): set(v) for k, v in raw.items() if v} if isinstance(raw, dict) else {}


def load_notes(results_path: str) -> dict:
    """Return ``{file_name: note}`` (why each image was excluded)."""
    raw = _read(results_path).get("notes", {})
    return {str(k): str(v) for k, v in raw.items() if str(v).strip()} if isinstance(raw, dict) else {}


def save_exclusions(results_path: str, exclusions: dict, notes: dict = None) -> None:
    """Write exclusions (and notes; existing notes are kept when ``notes`` is
    None). Removes the file when there is nothing left to store."""
    path = exclusions_path(results_path)
    if notes is None:
        notes = load_notes(results_path)
    cleaned = {k: sorted(v) for k, v in exclusions.items() if v}
    cleaned_notes = {k: v.strip() for k, v in notes.items() if v and v.strip()}
    if not cleaned and not cleaned_notes:
        if os.path.exists(path):
            os.remove(path)
        return
    with open(path, "w") as f:
        json.dump({"version": 1, "exclusions": cleaned, "notes": cleaned_notes},
                  f, indent=2, sort_keys=True)


def add_exclusion(exclusions: dict, file_name: str, metric: str = ALL_METRICS) -> None:
    """Add one exclusion in place. Excluding all metrics supersedes per-metric ones."""
    current = exclusions.setdefault(file_name, set())
    if ALL_METRICS in current:
        return
    if metric == ALL_METRICS:
        current.clear()
    current.add(metric)


def remove_exclusion(exclusions: dict, file_name: str, metric: str) -> None:
    current = exclusions.get(file_name)
    if not current:
        return
    current.discard(metric)
    if not current:
        exclusions.pop(file_name, None)


def related_stat_columns(mean_col: str, columns) -> list:
    """The Mean column plus its Median/StdDev/SEM siblings that exist in ``columns``."""
    if "Mean" not in mean_col:
        return [mean_col] if mean_col in columns else []
    out = []
    for stat in _STAT_WORDS:
        col = mean_col.replace("Mean", stat, 1)
        if col in columns:
            out.append(col)
    return out


def count_exclusions(exclusions: dict) -> int:
    return sum(len(v) for v in exclusions.values())


def apply_exclusions(summary_df: pd.DataFrame, exclusions: dict) -> pd.DataFrame:
    """
    Return a copy of ``summary_df`` with exclusions applied.

    Images excluded from all metrics are dropped. Per-metric exclusions blank
    (NaN) that metric's stat columns for the image so it drops out of only
    those plots.
    """
    if not exclusions or summary_df is None or "File Name" not in summary_df.columns:
        return summary_df
    df = summary_df.copy()
    names = df["File Name"].astype(str)

    drop_all = [f for f, m in exclusions.items() if ALL_METRICS in m]
    if drop_all:
        df = df.loc[~names.isin(drop_all)].copy()
        names = df["File Name"].astype(str)

    for file_name, metrics in exclusions.items():
        if ALL_METRICS in metrics:
            continue
        mask = names == file_name
        if not mask.any():
            continue
        for metric in metrics:
            cols = related_stat_columns(metric, df.columns)
            if cols:
                df.loc[mask, cols] = np.nan
    return df.reset_index(drop=True)
