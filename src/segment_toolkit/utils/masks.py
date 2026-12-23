"""
This module pairs images with their masks, checks that a mask can be converted safely, and runs the
batch loop shared by both mask converters.
"""
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .ground_truth import find_class_id, load_ground_truth
from .helpers import ensure_dir
from .logger import logger

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
MASK_EXTENSIONS = (".png", ".jpg", ".jpeg")
MASK_SUFFIXES = tuple(
    sep + word
    for word in ("segmentation", "mask", "masks", "seg", "label", "labels", "gt")
    for sep in ("_", "-", ".")
)

def index_masks(masks_dir: str) -> Dict[Tuple[str, str], str]:
    """
    Maps (file name without extension, lowercase extension) to the path of each mask in a folder.
    """
    index = {}
    for name in sorted(os.listdir(masks_dir)):
        stem, ext = os.path.splitext(name)
        if ext.lower() in MASK_EXTENSIONS:
            index.setdefault((stem, ext.lower()), os.path.join(masks_dir, name))
            # "a_Mask.png" is found as "a_mask" too.
            for suffix in MASK_SUFFIXES:
                if stem.lower().endswith(suffix):
                    index.setdefault((stem[: -len(suffix)] + suffix, ext.lower()), os.path.join(masks_dir, name))
    return index

def find_mask(base_name: str, index: Dict[Tuple[str, str], str]) -> Optional[str]:
    """
    Finds the mask of an image: the same name, or the same name plus a known suffix such as _mask.
    Never matches on a shared prefix, so img_1 cannot get the mask of img_10.
    """
    stems = [base_name] + [base_name + suffix for suffix in MASK_SUFFIXES]
    if base_name.endswith("_segmentation"):
        stems.append(base_name[: -len("_segmentation")])
    for ext in MASK_EXTENSIONS:
        for stem in stems:
            if (stem, ext) in index:
                return index[(stem, ext)]
    return None

def check_mask_shape(image: np.ndarray, mask: np.ndarray) -> None:
    """
    Raises ValueError if the mask's proportions differ from the image's. A mask saved at another
    resolution is fine; one pixel of rounding is allowed.
    """
    image_h, image_w = image.shape[:2]
    mask_h, mask_w = mask.shape[:2]
    ratio = image_w / image_h
    if abs(mask_w - mask_h * ratio) > max(1.0, ratio) + 1e-6:
        raise ValueError(
            f"mask is {mask_w}x{mask_h} but the image is {image_w}x{image_h}; "
            "their proportions differ, so the labels would not line up with the image"
        )

def check_black_and_white(gray_mask: np.ndarray, mask_path: str) -> None:
    """
    Raises ValueError if a mask has content but nothing bright enough to count as white
    (indexed masks with values 1, 2, 3, or dark colors). Warns if most of its content is that dark.
    """
    content = gray_mask[gray_mask > 0]
    dark = content[content <= 127]
    if dark.size == 0:
        return
    values = np.unique(dark)
    shown = ", ".join(str(v) for v in values[:5]) + (", ..." if len(values) > 5 else "")
    if dark.size == content.size:
        raise ValueError(
            f"mask is not black and white: its gray values are {shown}, and white must be above 127. "
            "It looks like an indexed mask (pixel value = class number) or a colored one. Indexed masks are "
            "not supported yet; for colored masks use mask-to-polygon with --classes"
        )
    if dark.size > content.size / 2:
        logger.warning(
            f"Most of {mask_path} is neither black nor white (gray values {shown}); those pixels are "
            "treated as background. Check that it is a black-and-white mask."
        )

def convert_folder(
    images_dir: str,
    masks_dir: str,
    output_labels_dir: str,
    convert_one: Callable[[str, str, str, int], bool],
    default_class_id: int = 0,
    ground_truth: Optional[str] = None,
) -> int:
    """
    Calls convert_one(image, mask, label, class_id) for each image and returns the number of labels written.
    Images without a mask, or missing from the ground truth, are skipped with a warning.
    """
    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not os.path.exists(masks_dir):
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    ensure_dir(output_labels_dir)
    class_lookup = load_ground_truth(ground_truth) if ground_truth else None
    masks = index_masks(masks_dir)
    image_files: List[str] = [
        f
        for f in os.listdir(images_dir)
        if os.path.isfile(os.path.join(images_dir, f)) and f.lower().endswith(IMAGE_EXTENSIONS)
    ]
    logger.info(f"Found {len(image_files)} images to convert.")

    converted = no_mask = no_class = failed = 0
    for img_file in image_files:
        base_name = os.path.splitext(img_file)[0]

        mask_file = find_mask(base_name, masks)
        if mask_file is None:
            logger.warning(
                f"No matching mask found for image: {img_file} "
                f"(expected {base_name}.png, {base_name}_mask.png or {base_name}_segmentation.png)"
            )
            no_mask += 1
            continue

        class_id = default_class_id
        if class_lookup is not None:
            class_id = find_class_id(base_name, class_lookup)
            if class_id is None:
                logger.warning(f"Skipping {img_file}: no class for it in {ground_truth}")
                no_class += 1
                continue

        output_txt = os.path.join(output_labels_dir, f"{base_name}.txt")
        if convert_one(os.path.join(images_dir, img_file), mask_file, output_txt, class_id):
            converted += 1
        else:
            failed += 1

    logger.info(f"Dataset conversion completed. Generated {converted} label files.")
    if converted < len(image_files):
        logger.warning(
            f"Converted {converted} of {len(image_files)} images. Not converted: {no_mask} without a mask, "
            f"{no_class} without a class in the ground truth, {failed} with an empty or unusable mask."
        )
    return converted
