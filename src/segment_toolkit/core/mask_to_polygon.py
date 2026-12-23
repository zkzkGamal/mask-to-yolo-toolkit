"""
This module provides the MaskToPolygonConverter class, which converts segmentation masks (binary or multi-class color-coded) to YOLO polygon format annotations.
It extracts contours, normalizes coordinates to polygon points, and maps colors to class IDs.
"""
import os
import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List
from .base_converter import BaseConverter
from ..utils.io import safe_read_image
from ..utils.helpers import ensure_dir
from ..utils.masks import check_black_and_white, check_mask_shape, convert_folder
from ..utils.dataset import split_dataset
from ..utils.logger import logger
from ..transforms.geometric import Resize

class MaskToPolygonConverter(BaseConverter):
    """
    Converts segmentation masks (binary or multi-class RGB) into YOLO polygon label files.
    Supports optional polygon simplification via approxPolyDP and ground truth CSV/JSON class mapping.
    """

    def __init__(
        self, target_size: Tuple[int, int] = (640, 640), epsilon: float = 0.0, min_area: float = 0.0
    ):
        self.target_size = target_size
        self.epsilon = epsilon
        # Objects of this many square pixels or fewer (at target_size) are dropped.
        self.min_area = min_area
        self.resize_transform = Resize(target_size)

    def _extract_polygon(
        self, contour: np.ndarray, width: int, height: int
    ) -> Optional[List[float]]:
        """
        Simplifies a contour (when epsilon > 0) and normalizes its points to [0, 1].
        """
        if self.epsilon > 0:
            contour = cv2.approxPolyDP(contour, self.epsilon, True)
        if len(contour) < 3:
            return None
        polygon = []
        for point in contour:
            x, y = point[0]
            polygon.append(x / width)
            polygon.append(y / height)
        return polygon

    def _mask_to_polygons(self, binary: np.ndarray, mask_path: str) -> List[List[float]]:
        """
        Turns each object of a black-and-white mask into a normalized polygon,
        and warns about dropped objects and filled holes.
        """
        height, width = binary.shape
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = 0 if hierarchy is None else int((hierarchy[0][:, 3] >= 0).sum())
        if holes:
            logger.warning(
                f"{mask_path}: {holes} hole(s) will be filled, because a YOLO polygon is a single outline."
            )

        polygons = []
        dropped = 0
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            polygon = None
            if cv2.contourArea(contour) > self.min_area:
                polygon = self._extract_polygon(contour, width, height)
            if polygon is None:
                dropped += 1
            else:
                polygons.append(polygon)
        if dropped:
            logger.warning(
                f"{mask_path}: Dropped {dropped} object(s) too small for a polygon "
                f"(min_area={self.min_area:g}, epsilon={self.epsilon:g})."
            )
        return polygons

    def convert_single(
        self,
        image_path: str,
        mask_path: str,
        output_txt_path: str,
        class_id: int = 0,
        classes: Optional[List[Tuple[Tuple[int, int, int], str]]] = None,
    ) -> bool:
        try:
            # Read image to obtain shape
            image = safe_read_image(image_path)

            polygons = []

            if classes:
                # Multi-class colored mask mode
                mask = cv2.imread(mask_path, cv2.IMREAD_COLOR)
                if mask is None:
                    raise ValueError(f"Unable to read mask image: {mask_path}")
                check_mask_shape(image, mask)
                mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
                mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

                # Find unique RGB tuples efficiently
                unique_colors = np.unique(mask_rgb.reshape(-1, 3), axis=0)
                unique_rgb_tuples = [tuple(c) for c in unique_colors]

                # Filter out tuples not present in classes list
                valid_rgb_tuples = [rgb_tuple for rgb_tuple in unique_rgb_tuples if rgb_tuple in [c[0] for c in classes]]

                for rgb_tuple in valid_rgb_tuples:
                    class_name = [c[1] for c in classes if c[0] == rgb_tuple][0]
                    lower_bound = np.array([rgb_tuple[2], rgb_tuple[1], rgb_tuple[0]], dtype=np.uint8)
                    upper_bound = np.array([rgb_tuple[2], rgb_tuple[1], rgb_tuple[0]], dtype=np.uint8)
                    mask_binary = cv2.inRange(mask, lower_bound, upper_bound)
                    polygons += [(p, class_name) for p in self._mask_to_polygons(mask_binary, mask_path)]
            else:
                # Grayscale binary mask mode
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"Unable to read mask image: {mask_path}")
                check_mask_shape(image, mask)
                check_black_and_white(mask, mask_path)
                mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
                _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                polygons = [(p, class_id) for p in self._mask_to_polygons(mask_binary, mask_path)]

            if polygons:
                ensure_dir(os.path.dirname(os.path.abspath(output_txt_path)))
                with open(output_txt_path, "w", encoding="utf-8") as f:
                    for polygon, cls in polygons:
                        if classes:
                            class_number = [c[1] for c in classes].index(cls)
                        else:
                            class_number = cls
                        f.write(f"{class_number} " + " ".join(f"{p:.6f}" for p in polygon) + "\n")
                logger.info(f"Successfully generated polygon label: {output_txt_path}")
                return True
            else:
                logger.warning(f"No polygons/contours found in mask: {mask_path}")
                return False

        except Exception as e:
            logger.error(f"Failed to convert mask {mask_path} to polygon label: {str(e)}")
            return False

    def convert_dataset(
        self,
        images_dir: str,
        masks_dir: str,
        output_labels_dir: str,
        default_class_id: int = 0,
        classes: Optional[List[Tuple[Tuple[int, int, int], str]]] = None,
        ground_truth: Optional[str] = None,
    ) -> int:
        try:
            def convert_one(image_path: str, mask_path: str, output_txt: str, class_id: int) -> bool:
                return self.convert_single(image_path, mask_path, output_txt, class_id=class_id, classes=classes)

            return convert_folder(
                images_dir, masks_dir, output_labels_dir, convert_one, default_class_id, ground_truth
            )

        except Exception as e:
            logger.error(f"Error during polygon dataset batch conversion: {str(e)}")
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
