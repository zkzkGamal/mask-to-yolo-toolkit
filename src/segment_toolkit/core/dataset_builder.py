"""
This module builds a training-ready YOLO dataset from a folder of images and masks: it finds the pairs,
writes the labels, splits the images and writes data.yaml. It is the engine of the `convert` command.
"""
import os
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from ..utils.dataset import write_data_yaml
from ..utils.ground_truth import find_class_id, load_class_names, load_ground_truth
from ..utils.helpers import calculate_obb_corners, ensure_dir, normalize_polygon_points
from ..utils.io import safe_read_image
from ..utils.masks import IMAGE_EXTENSIONS, check_black_and_white, check_mask_shape, find_mask, index_masks

FORMATS = ("seg", "box", "obb")
SPLIT_FOLDERS = {"train": ("train",), "val": ("val", "valid", "validation"), "test": ("test",)}
IGNORED_INDEX = 255  # The usual "border / don't care" value of indexed masks.
LAYOUT_HELP = (
    "Expected images/ and masks/ inside the input folder, or train/, val/ and test/ folders that each hold "
    "images/ and masks/. For other folder names use --images and --masks."
)

# (color, class name) pairs. A color named None is ignored, like the border in Pascal VOC masks.
ColorClasses = List[Tuple[Tuple[int, int, int], Optional[str]]]

class _NoClass(Exception):
    """The ground truth has no class for this image."""

@dataclass
class ConversionResult:
    """What build_yolo_dataset did. skipped and failed hold (file, reason) pairs."""

    output_dir: str
    names: List[str]
    total: int = 0
    converted: int = 0
    background: List[str] = field(default_factory=list)
    skipped: List[Tuple[str, str]] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)
    masks_without_image: List[str] = field(default_factory=list)
    holes_filled: List[str] = field(default_factory=list)
    objects_dropped: int = 0
    objects_per_class: Dict[str, int] = field(default_factory=dict)
    splits: Dict[str, int] = field(default_factory=dict)

def _find_folders(
    input_dir: Optional[str], images_dir: Optional[str], masks_dir: Optional[str]
) -> Dict[Optional[str], Tuple[str, str]]:
    """
    Returns {split: (images folder, masks folder)}; the split is None if the dataset is not split yet.
    """
    if images_dir or masks_dir:
        if input_dir or not (images_dir and masks_dir):
            raise ValueError("Use either --input, or both --images and --masks.")
        for folder in (images_dir, masks_dir):
            if not os.path.isdir(folder):
                raise ValueError(f"Folder not found: {folder}")
        return {None: (images_dir, masks_dir)}
    if not input_dir:
        raise ValueError("Give the dataset folder with --input, or use --images and --masks.")
    if not os.path.isdir(input_dir):
        raise ValueError(f"Folder not found: {input_dir}")

    def pair(folder: str) -> Optional[Tuple[str, str]]:
        images, masks = os.path.join(folder, "images"), os.path.join(folder, "masks")
        return (images, masks) if os.path.isdir(images) and os.path.isdir(masks) else None

    found = {}
    for split, folder_names in SPLIT_FOLDERS.items():
        matches = [n for n in folder_names if pair(os.path.join(input_dir, n))]
        if len(matches) > 1:
            raise ValueError(f"{input_dir} has more than one {split} folder: {', '.join(matches)}")
        if matches:
            found[split] = pair(os.path.join(input_dir, matches[0]))
    root = pair(input_dir)
    if root and found:
        raise ValueError(f"{input_dir} has both images/ + masks/ and split folders ({', '.join(found)}). {LAYOUT_HELP}")
    if root:
        return {None: root}
    if not found:
        raise ValueError(f"No dataset found in {input_dir}. {LAYOUT_HELP}")
    if "train" not in found or len(found) < 2:
        raise ValueError(
            f"{input_dir} only has {', '.join(found)}. A split dataset needs train/ and val/ (or test/). {LAYOUT_HELP}"
        )
    return found

def _check_split(split: Sequence[int]) -> Tuple[int, int, int]:
    parts = tuple(split) + (0,) * (3 - len(split))
    if len(split) not in (2, 3) or sum(parts) != 100 or min(parts) < 0 or parts[0] == 0 or parts[1] == 0:
        raise ValueError(
            "--split needs train,val or train,val,test percentages that add up to 100, for example 80,20 or 70,20,10."
        )
    return parts

def _split_items(items: list, split: Tuple[int, int, int], seed: int) -> Dict[str, list]:
    """
    Shuffles and splits. Every requested part gets at least one image.
    """
    items = sorted(items)
    random.Random(seed).shuffle(items)
    n_val = max(1, round(len(items) * split[1] / 100))
    n_test = max(1, round(len(items) * split[2] / 100)) if split[2] else 0
    n_train = len(items) - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Only {len(items)} image(s) converted: too few to split into train, val and test.")
    parts = {"train": items[:n_train], "val": items[n_train : n_train + n_val]}
    if n_test:
        parts["test"] = items[n_train + n_val :]
    return parts

def _read_indexed_mask(path: str) -> np.ndarray:
    """
    Reads the raw pixel values. OpenCV would turn a palette PNG into colors, so this uses Pillow.
    """
    if path.lower().endswith((".jpg", ".jpeg")):
        raise ValueError("an indexed mask can't be a JPEG: its compression changes the pixel values")
    with Image.open(path) as image:
        values = np.array(image)
    if values.ndim == 3:
        if values.shape[2] < 3 or not (values[..., :1] == values[..., :3]).all():
            raise ValueError("this is a colored mask, not an indexed one; use --classes")
        values = values[..., 0]
    return values.astype(np.int64)

def _indexed_layers(path: str, image: np.ndarray, names: List[str]) -> List[Tuple[int, np.ndarray]]:
    values = _read_indexed_mask(path)
    check_mask_shape(image, values)
    present = [int(v) for v in np.unique(values) if v not in (0, IGNORED_INDEX)]
    unknown = [v for v in present if not 1 <= v <= len(names)]
    if unknown:
        raise ValueError(
            f"pixel value(s) {', '.join(map(str, unknown[:5]))} have no name: --names gives {len(names)}, "
            f"for values 1 to {len(names)}"
        )
    return [(v - 1, values == v) for v in present]

def _colored_layers(path: str, image: np.ndarray, classes: ColorClasses) -> List[Tuple[int, np.ndarray]]:
    mask = safe_read_image(path)
    check_mask_shape(image, mask)
    rgb = mask[..., ::-1].astype(np.int64)
    codes = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
    def code_of(color: Tuple[int, int, int]) -> int:
        return color[0] * 65536 + color[1] * 256 + color[2]

    ignored = [code_of(color) for color, name in classes if name is None]
    codes[np.isin(codes, ignored)] = 0
    class_codes = [code_of(color) for color, name in classes if name is not None]
    unknown = codes[(codes != 0) & ~np.isin(codes, class_codes)]
    # A few blended pixels on the edges are normal; more means a color is missing from the classes file.
    if unknown.size > 0.01 * np.count_nonzero(codes):
        code = Counter(unknown.tolist()).most_common(1)[0][0]
        raise ValueError(
            f"color [{code // 65536}, {code // 256 % 256}, {code % 256}] is not in the classes file"
            + (
                " (JPEG masks change colors; use PNG)"
                if path.lower().endswith((".jpg", ".jpeg"))
                else ". Add it, or give it the name null to ignore it"
            )
        )
    return [(i, codes == code) for i, code in enumerate(class_codes) if (codes == code).any()]

def _binary_layers(path: str, image: np.ndarray, get_class: Callable[[], int]) -> List[Tuple[int, np.ndarray]]:
    mask = cv2.cvtColor(safe_read_image(path), cv2.COLOR_BGR2GRAY)
    check_mask_shape(image, mask)
    check_black_and_white(mask, path)
    white = mask > 127
    return [(get_class(), white)] if white.any() else []

def _object_line(contour: np.ndarray, class_id: int, label_format: str, width: int, height: int, epsilon: float) -> str:
    if label_format == "box":
        x, y, w, h = cv2.boundingRect(contour)
        numbers = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
    else:
        if label_format == "obb":
            points = calculate_obb_corners(contour)
        else:
            simple = cv2.approxPolyDP(contour, epsilon, True) if epsilon > 0 else contour
            # Simplifying must not make a small object disappear.
            points = (simple if len(simple) >= 3 else contour).reshape(-1, 2).tolist()
        numbers = [n for point in normalize_polygon_points(points, width, height) for n in point]
    return f"{class_id} " + " ".join(f"{n:.6f}" for n in numbers)

def prepare_dataset(
    input_dir: Optional[str] = None,
    images_dir: Optional[str] = None,
    masks_dir: Optional[str] = None,
    label_format: str = "seg",
    names: Optional[List[str]] = None,
    classes: Optional[ColorClasses] = None,
    ground_truth: Optional[str] = None,
    indexed: bool = False,
    split: Optional[Sequence[int]] = None,
    seed: int = 42,
    epsilon: float = 1.0,
    min_area: float = 0.0,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[ConversionResult, Dict[str, List[Tuple[str, str, List[str]]]]]:
    """
    Does everything build_yolo_dataset does except writing. Returns the result and, for each split, the
    (image path, name without extension, label lines) of its images. The validate command uses it as a dry run.
    """
    if label_format not in FORMATS:
        raise ValueError(f"Unknown format {label_format!r}. Use one of: {', '.join(FORMATS)}.")
    folders = _find_folders(input_dir, images_dir, masks_dir)
    if None not in folders and split is not None:
        raise ValueError(f"The dataset is already split ({', '.join(folders)}), so --split can't be used.")
    percentages = _check_split(split if split is not None else (70, 20, 10))
    # Where do the classes come from?
    if sum([indexed, classes is not None, ground_truth is not None]) > 1:
        raise ValueError("Use only one of --indexed, --classes and --ground-truth.")
    class_lookup: Dict[str, int] = {}
    if classes is not None:
        if names:
            raise ValueError("--classes already names the classes; remove --names.")
        names = [name for _, name in classes if name is not None]
        if not names:
            raise ValueError("The classes file has no class: every color in it is ignored.")
    elif ground_truth is not None:
        if not os.path.isfile(ground_truth):
            raise ValueError(f"Ground truth file not found: {ground_truth}")
        class_lookup = load_ground_truth(ground_truth)
        names = names or load_class_names(ground_truth)
        if not names:
            raise ValueError(f"{ground_truth} has class numbers but no names. Add them with --names, in class ID order.")
        too_big = sorted({c for c in class_lookup.values() if c >= len(names)})
        if too_big:
            raise ValueError(f"{ground_truth} uses class ID(s) {too_big}, but there are only {len(names)} class names.")
    elif not names:
        raise ValueError(
            "What are the classes? For black-and-white masks give the object's name (--names lesion). "
            "For colored masks use --classes, for indexed masks --indexed with --names, and for one class "
            "per image --ground-truth."
        )
    elif not indexed and len(names) > 1:
        raise ValueError(
            "A black-and-white mask holds one class, but --names has several. If the pixel values are class numbers, "
            "add --indexed; for colored masks use --classes; for one class per image use --ground-truth."
        )
    if len(set(names)) != len(names):
        raise ValueError(f"Two classes have the same name: {', '.join(names)}")

    result = ConversionResult(output_dir="", names=list(names))
    work = []
    for part, (part_images, part_masks) in folders.items():
        files = sorted(
            f for f in os.listdir(part_images)
            if f.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(part_images, f))
        )
        if not files:
            raise ValueError(f"No images found in {part_images} (subfolders are not searched).")
        masks = index_masks(part_masks)
        same_stem = Counter(os.path.splitext(f)[0] for f in files)
        unused = set(masks.values())
        for name in files:
            stem = os.path.splitext(name)[0]
            mask_path = find_mask(stem, masks)
            unused.discard(mask_path)
            work.append((part, os.path.join(part_images, name), stem, mask_path, same_stem[stem] > 1))
        result.masks_without_image += sorted(unused)
    result.total = len(work)

    labels: Dict[Optional[str], List[Tuple[str, str, List[str]]]] = {part: [] for part in folders}
    objects: Counter = Counter()
    for done, (part, image_path, stem, mask_path, duplicate) in enumerate(work, 1):
        try:
            if duplicate:
                raise ValueError(f"another image has the same name ({stem}), so their labels would collide")
            if mask_path is None:
                result.skipped.append((image_path, f"no mask (expected {stem}.png, {stem}_mask.png, ...)"))
                continue
            image = safe_read_image(image_path)
            if indexed:
                layers = _indexed_layers(mask_path, image, names)
            elif classes is not None:
                layers = _colored_layers(mask_path, image, classes)
            else:
                def get_class() -> int:
                    if ground_truth is None:
                        return 0
                    class_id = find_class_id(stem, class_lookup)
                    if class_id is None:
                        raise _NoClass
                    return class_id

                layers = _binary_layers(mask_path, image, get_class)

            lines, line_classes, dropped, holes = [], [], 0, False
            for class_id, layer in layers:
                height, width = layer.shape
                contours, hierarchy = cv2.findContours(
                    layer.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
                )
                holes = holes or bool((hierarchy[0][:, 3] >= 0).any())
                contours, _ = cv2.findContours(layer.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    # A one-pixel dot or line has no area: fine as a box, but not as a polygon.
                    if cv2.contourArea(contour) <= min_area and (min_area > 0 or label_format != "box"):
                        dropped += 1
                        continue
                    lines.append(_object_line(contour, class_id, label_format, width, height, epsilon))
                    line_classes.append(names[class_id])
            if layers and not lines and min_area == 0:
                raise ValueError("its objects are only dots or lines one pixel wide")

            if not lines:
                result.background.append(image_path)
            if holes and label_format == "seg":
                result.holes_filled.append(image_path)
            result.objects_dropped += dropped
            objects.update(line_classes)
            labels[part].append((image_path, stem, lines))
        except _NoClass:
            result.skipped.append((image_path, "no class for it in the ground truth"))
        except Exception as e:  # One bad file must not stop the whole dataset.
            result.failed.append((image_path, str(e)))
        finally:
            if progress:
                progress(done, result.total)

    result.converted = sum(len(items) for items in labels.values())
    result.objects_per_class = {name: objects[name] for name in names}
    if not objects:
        reasons = result.failed + result.skipped
        raise ValueError(
            f"No objects found in any of the {result.total} images, so no dataset was written."
            + (f" First problem: {os.path.basename(reasons[0][0])}: {reasons[0][1]}" if reasons else "")
        )
    parts = _split_items(labels[None], percentages, seed) if None in labels else labels
    empty = [part for part, items in parts.items() if not items]
    if empty:
        raise ValueError(f"No image of {', '.join(empty)} could be converted, so no dataset was written.")
    return result, parts

def build_yolo_dataset(
    output_dir: str,
    input_dir: Optional[str] = None,
    images_dir: Optional[str] = None,
    masks_dir: Optional[str] = None,
    label_format: str = "seg",
    names: Optional[List[str]] = None,
    classes: Optional[ColorClasses] = None,
    ground_truth: Optional[str] = None,
    indexed: bool = False,
    split: Optional[Sequence[int]] = None,
    seed: int = 42,
    epsilon: float = 1.0,
    min_area: float = 0.0,
    progress: Optional[Callable[[int, int], None]] = None,
) -> ConversionResult:
    """
    Turns images and masks into <output>/<split>/images, <output>/<split>/labels and <output>/data.yaml.

    The classes come from one of: names with one name (black-and-white masks), names with indexed=True
    (pixel value 1 is the first name), classes (colored masks; a color named None is ignored), or ground_truth (one class per image).
    An existing train/val/test split is kept; otherwise split gives the percentages (default 70, 20, 10).
    epsilon and min_area are in mask pixels. progress is called with (done, total).

    Raises ValueError if the options or the dataset can't be used, and then writes nothing. Problems with
    single images don't stop the run; they are listed in the result.
    """
    if os.path.exists(output_dir) and (not os.path.isdir(output_dir) or os.listdir(output_dir)):
        raise ValueError(f"The output folder {output_dir} is not empty. Use a new folder, so old labels can't mix in.")

    result, parts = prepare_dataset(
        input_dir, images_dir, masks_dir, label_format, names, classes, ground_truth, indexed, split, seed,
        epsilon, min_area, progress,
    )
    result.output_dir = os.path.abspath(output_dir)

    for part, items in parts.items():
        for folder in ("images", "labels"):
            ensure_dir(os.path.join(output_dir, part, folder))
        for image_path, stem, lines in items:
            shutil.copy2(image_path, os.path.join(output_dir, part, "images", os.path.basename(image_path)))
            with open(os.path.join(output_dir, part, "labels", f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.writelines(line + "\n" for line in lines)
        result.splits[part] = len(items)
    write_data_yaml(output_dir, result.names, val="val" if "val" in parts else "test", test="test" if "test" in parts else None)
    return result
