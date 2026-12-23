"""
This module initializes the core package of Segment Toolkit, exposing the base converter and all specialized format converters.
The converters exposed here are:
- BaseConverter: The abstract base class defining the converter interface.
- MaskToYoloConverter: For converting binary segmentation masks to YOLO bounding boxes.
- YoloToMaskConverter: For reconstructing binary masks from YOLO bounding boxes.
- MaskToPolygonConverter: For converting segmentation masks to YOLO polygon coordinates.
- PolygonToMaskConverter: For reconstructing masks from YOLO polygon coordinates.
- build_yolo_dataset: For turning a folder of images and masks into a training-ready YOLO dataset.
- validate_dataset: For checking a YOLO dataset, or a folder of images and masks, before training.
- preview_dataset: For drawing a contact sheet of a YOLO dataset with its labels.
"""
from .base_converter import BaseConverter
from .mask_to_yolo import MaskToYoloConverter
from .yolo_to_mask import YoloToMaskConverter
from .mask_to_polygon import MaskToPolygonConverter
from .polygon_to_mask import PolygonToMaskConverter
from .dataset_builder import ConversionResult, build_yolo_dataset
from .dataset_validator import Issue, ValidationReport, validate_dataset
from .dataset_preview import preview_dataset

__all__ = [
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
]
