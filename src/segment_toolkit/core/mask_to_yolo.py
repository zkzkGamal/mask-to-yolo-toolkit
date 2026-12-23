"""
This module provides the MaskToYoloConverter class, which converts binary segmentation masks to YOLO bounding box coordinates.
It supports standard axis-aligned bounding boxes, minimum-area rotated OBB bounding boxes, multi-object masks,
dynamic class mapping using ground truth metadata, and dataset splitting.
"""
import os
import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List
from .base_converter import BaseConverter
from ..utils.io import safe_read_image
from ..utils.helpers import (
    get_contours,
    calculate_bbox,
    calculate_obb_corners,
    normalize_coordinates,
    normalize_polygon_points,
    ensure_dir,
)
from ..utils.ground_truth import load_ground_truth
from ..utils.masks import check_black_and_white, check_mask_shape, convert_folder
from ..utils.dataset import split_dataset
from ..transforms.geometric import Resize
from ..utils.logger import logger

class MaskToYoloConverter(BaseConverter):
    """
    Converts binary segmentation masks into YOLO bounding box labels.
    Supports single file conversion, full dataset directory batch conversion,
    ground truth CSV classification mapping, and train/test dataset splitting.
    """

    def __init__(self, target_size: Tuple[int, int] = (640, 640), bbox_type: str = "standard"):
        self.target_size = target_size
        self.bbox_type = bbox_type
        self.resize_transform = Resize(target_size)

    def convert_single(
        self, image_path: str, mask_path: str, output_txt_path: str, class_id: int = 0
    ) -> bool:
        try:
            # Read image to obtain original shape
            image = safe_read_image(image_path)

            # Read and process mask
            mask = safe_read_image(mask_path)
            check_mask_shape(image, mask)
            check_black_and_white(cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY), mask_path)
            image_h, image_w = image.shape[:2]

            # Preprocess image and mask to the target size
            resized_image, resized_mask = self.resize_transform(image, mask)

            # Get all contours from the resized mask (one YOLO object per contour)
            contours = get_contours(resized_mask)
            if not contours:
                logger.warning(f"No contour/objects found in mask: {mask_path}")
                return False

            # Ensure output directory exists
            ensure_dir(os.path.dirname(os.path.abspath(output_txt_path)))

            # Write to YOLO label format
            with open(output_txt_path, "w", encoding="utf-8") as f:
                for contour in contours:
                    if self.bbox_type == "rotated":
                        # YOLO OBB format: class_id + 4 normalized corner points (8 coordinates)
                        # Fit the box in the image's own proportions: a box fitted on the resized
                        # mask is no longer a rectangle once it is stretched back.
                        scale = np.array(
                            [image_w / self.target_size[0], image_h / self.target_size[1]], dtype=np.float32
                        )
                        corners = calculate_obb_corners(contour.astype(np.float32) * scale)
                        normalized_corners = normalize_polygon_points(corners, image_w, image_h)
                        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in normalized_corners)
                        f.write(f"{class_id} {coords}\n")
                    else:
                        # Calculate bbox on resized coordinates
                        x_center, y_center, w, h = calculate_bbox(contour, bbox_type=self.bbox_type)

                        # Normalize coordinates using the target dimensions
                        x_norm, y_norm, w_norm, h_norm = normalize_coordinates(
                            x_center, y_center, w, h, self.target_size[0], self.target_size[1]
                        )
                        f.write(f"{class_id} {x_norm:.6f} {y_norm:.6f} {w_norm:.6f} {h_norm:.6f}\n")

            logger.info(
                f"Successfully generated label: {output_txt_path} ({len(contours)} object(s))"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to convert mask {mask_path} to YOLO label: {str(e)}")
            return False

    def _load_ground_truth(self, file_path: str) -> Dict[str, int]:
        return load_ground_truth(file_path)

    def convert_dataset(
        self,
        images_dir: str,
        masks_dir: str,
        output_labels_dir: str,
        default_class_id: int = 0,
        ground_truth: Optional[str] = None,
    ) -> int:
        try:
            return convert_folder(
                images_dir, masks_dir, output_labels_dir, self.convert_single, default_class_id, ground_truth
            )

        except Exception as e:
            logger.error(f"Error during dataset batch conversion: {str(e)}")
            raise

    def split_dataset(
        self,
        images_dir: str,
        labels_dir: str,
        output_dataset_dir: str,
        split_ratio: float = 0.8,
        seed: int = 42,
        class_names: Optional[List[str]] = None,
        ground_truth: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Splits image/label pairs into train/test folders and writes data.yaml.
        See segment_toolkit.utils.dataset.split_dataset.
        """
        return split_dataset(
            images_dir, labels_dir, output_dataset_dir, split_ratio, seed, class_names, ground_truth
        )
