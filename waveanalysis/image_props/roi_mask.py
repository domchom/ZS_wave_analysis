"""
Region-of-interest (ROI) crop for standard / rolling (box-bin) analysis.

An ROI is a shape drawn over the image (circle, ellipse, polygon or freehand
outline). The usual box grid is still laid out over the whole image, but only
boxes that overlap the ROI by at least ``min_overlap`` are analyzed. Those bins
are numbered 1..N in grid order, so per-bin outputs (CSVs, individual plots)
only describe bins inside the crop; heatmaps map them back onto the full grid.

ROIs are stored per folder in ``wave_rois.json``::

    {
      "version": 1,
      "rois": {
        "cell1.tif": {"shape": "ellipse", "bbox": [x0, y0, x1, y1]},
        "cell2.tif": {"shape": "polygon", "points": [[x, y], ...]}
      }
    }

Coordinates are image pixels (x = column, y = row). "circle" is stored as an
ellipse with a square bbox.
"""
import json
import os

import numpy as np
import scipy.ndimage as nd

ROI_FILE_NAME = "wave_rois.json"
_SHAPES = ("ellipse", "polygon")


def roi_file_path(folder_path: str) -> str:
    return os.path.join(folder_path, ROI_FILE_NAME)


def load_rois(folder_path: str) -> dict:
    """Return {file_name: roi} for a folder, or {} when no ROI file exists."""
    path = roi_file_path(folder_path)
    if not os.path.isfile(path):
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    rois = data.get("rois", {}) if isinstance(data, dict) else {}
    return {name: roi for name, roi in rois.items() if is_valid_roi(roi)}


def save_rois(folder_path: str, rois: dict) -> str:
    """Write {file_name: roi} to the folder's ROI file (removing it when empty)."""
    path = roi_file_path(folder_path)
    clean = {name: roi for name, roi in rois.items() if is_valid_roi(roi)}
    if not clean:
        if os.path.isfile(path):
            os.remove(path)
        return path
    with open(path, "w") as f:
        json.dump({"version": 1, "rois": clean}, f, indent=2)
    return path


def is_valid_roi(roi) -> bool:
    if not isinstance(roi, dict) or roi.get("shape") not in _SHAPES:
        return False
    if roi["shape"] == "ellipse":
        bbox = roi.get("bbox")
        return (isinstance(bbox, (list, tuple)) and len(bbox) == 4
                and abs(bbox[2] - bbox[0]) >= 1 and abs(bbox[3] - bbox[1]) >= 1)
    points = roi.get("points")
    return isinstance(points, (list, tuple)) and len(points) >= 3


def roi_pixel_mask(roi: dict, shape: tuple) -> np.ndarray:
    """Rasterize an ROI into a boolean (height, width) mask."""
    from PIL import Image, ImageDraw

    height, width = shape
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    if roi["shape"] == "ellipse":
        x0, y0, x1, y1 = roi["bbox"]
        draw.ellipse((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), fill=1)
    else:
        draw.polygon([tuple(map(float, p)) for p in roi["points"]], fill=1)
    return np.asarray(img, dtype=bool)


def roi_bin_overlap(roi: dict, shape: tuple, box_size: int, step: int) -> np.ndarray:
    """
    Fraction (0-1) of each box that lies inside the ROI, shaped (num_x_bins, num_y_bins).

    Uses exactly the same filter + slicing as ``create_multi_frame_bin_array`` so
    the grid lines up bin-for-bin with the analyzed box values.
    """
    mask = roi_pixel_mask(roi, shape).astype(float)
    ind = box_size // 2
    return nd.uniform_filter(mask, size=box_size)[ind:-ind:step, ind:-ind:step]


def roi_bin_index(roi: dict, shape: tuple, box_size: int, step: int, min_overlap: float) -> np.ndarray:
    """Flat grid indices (row-major, matching bin order) of boxes kept by the ROI."""
    overlap = roi_bin_overlap(roi, shape, box_size, step)
    # small epsilon so e.g. 100% still keeps boxes that are fully inside
    return np.flatnonzero(overlap.ravel() >= min_overlap - 1e-9)


def expand_to_grid(values: np.ndarray, img_props: dict) -> np.ndarray:
    """
    Map per-bin values (last axis = analyzed bins) back onto the full box grid,
    filling bins outside the ROI with NaN. A no-op when no ROI was applied.
    """
    index = img_props.get("roi_bin_index")
    if index is None:
        return values
    values = np.asarray(values, dtype=float)
    total = img_props["num_x_bins"] * img_props["num_y_bins"]
    full = np.full(values.shape[:-1] + (total,), np.nan)
    full[..., index] = values
    return full


def roi_outline(roi: dict, num_points: int = 200) -> np.ndarray:
    """Closed outline of the ROI as an (N, 2) array of (x, y) points for plotting."""
    if roi["shape"] == "ellipse":
        x0, y0, x1, y1 = roi["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        rx, ry = abs(x1 - x0) / 2, abs(y1 - y0) / 2
        t = np.linspace(0, 2 * np.pi, num_points)
        return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])
    pts = np.asarray(roi["points"], dtype=float)
    return np.vstack([pts, pts[:1]])
