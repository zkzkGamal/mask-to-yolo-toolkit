"""
This package initializes the Segment Toolkit and exposes all primary classes, transforms, and utility functions at the top level.
The components exposed in this package include:
- Converters: BaseConverter, MaskToYoloConverter, YoloToMaskConverter, MaskToPolygonConverter, PolygonToMaskConverter
- Whole datasets: build_yolo_dataset, ConversionResult, validate_dataset, ValidationReport, Issue, preview_dataset
- Transforms: BaseTransform, Compose, Resize, Normalize
- Utilities: logger, safe_read_image, ensure_dir, get_contours, get_largest_contour, calculate_bbox, calculate_obb_corners, normalize_coordinates, denormalize_coordinates, normalize_polygon_points, draw_bbox_on_image, compute_iou, compute_dice, load_ground_truth, resolve_class_id, load_class_names, split_dataset
"""
from .__version__ import __version__

from .core import (
    BaseConverter,
    MaskToYoloConverter,
    YoloToMaskConverter,
    MaskToPolygonConverter,
    PolygonToMaskConverter,
    ConversionResult,
    build_yolo_dataset,
    Issue,
    ValidationReport,
    validate_dataset,
    preview_dataset,
)
from .transforms import (
    BaseTransform,
    Compose,
    Resize,
    Normalize,
)
from .utils import (
    logger,
    safe_read_image,
    ensure_dir,
    get_contours,
    get_largest_contour,
    calculate_bbox,
    calculate_obb_corners,
    normalize_coordinates,
    denormalize_coordinates,
    normalize_polygon_points,
    draw_bbox_on_image,
    compute_iou,
    compute_dice,
    load_ground_truth,
    resolve_class_id,
    load_class_names,
    split_dataset,
)

__all__ = [
    "__version__",
    "BaseConverter",
    "MaskToYoloConverter",
    "YoloToMaskConverter",
    "MaskToPolygonConverter",
    "PolygonToMaskConverter",
    "ConversionResult",
    "build_yolo_dataset",
    "Issue",
    "ValidationReport",
    "validate_dataset",
    "preview_dataset",
    "BaseTransform",
    "Compose",
    "Resize",
    "Normalize",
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
