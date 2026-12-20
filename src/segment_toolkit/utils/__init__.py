"""
This module initializes the utilities package of Segment Toolkit, exposing file I/O, directory management, image math, metrics, and visual overlays.
"""
from .logger import logger
from .io import safe_read_image
from .helpers import (
    ensure_dir,
    get_contours,
    get_largest_contour,
    calculate_bbox,
    calculate_obb_corners,
    normalize_coordinates,
    denormalize_coordinates,
    normalize_polygon_points,
)
from .visualization import draw_bbox_on_image
from .metrics import compute_iou, compute_dice
from .ground_truth import load_ground_truth, resolve_class_id, load_class_names
from .dataset import split_dataset

__all__ = [
    "logger",
    "safe_read_image",
    "ensure_dir",
    "get_contours",
    "get_largest_contour",
    "calculate_bbox",
    "calculate_obb_corners",
    "normalize_coordinates",
    "denormalize_coordinates",
    "normalize_polygon_points",
    "draw_bbox_on_image",
    "compute_iou",
    "compute_dice",
    "load_ground_truth",
    "resolve_class_id",
    "load_class_names",
    "split_dataset",
]
