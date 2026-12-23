"""
This module checks a dataset before training. For a YOLO dataset it looks for what makes Ultralytics fail,
drop images or train on wrong labels without saying so clearly. For a folder of images and masks it does a
dry run of the `convert` command.
"""
import hashlib
import io
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from .dataset_builder import ColorClasses, prepare_dataset

# error: training fails or loses data. warning: probably a mistake. note: good to know.
ISSUES = {
    "bad_config": ("error", "data.yaml can't be used"),
    "missing_folder": ("error", "Image folder not found or empty"),
    "no_labels": ("error", "No image of this split has a label file"),
    "bad_image": ("error", "Unreadable image; training skips it"),
    "bad_label": ("error", "Invalid label line; training usually skips the whole image"),
    "mixed_labels": ("error", "Boxes and polygons are mixed; training misreads or drops the polygons"),
    "bad_mask": ("error", "This image can't be converted"),
    "relative_path": ("warning", "data.yaml has no absolute 'path:', so Ultralytics may not find the images"),
    "other_copy": ("warning", "data.yaml uses the images of another folder, not the ones next to it"),
    "missing_test": ("warning", "Test folder not found or empty; only needed to test the finished model"),
    "missing_label": ("warning", "No label file; training treats the image as empty"),
    "leak": ("warning", "The same image is in more than one split, which makes the scores look too good"),
    "small_val": ("warning", "Very few validation images, so the scores from training say little"),
    "copy": ("warning", "Copies of the same image; a random split can put them in both train and val"),
    "shared_label": ("warning", "Two images use the same label file"),
    "outside_point": ("warning", "Polygon point outside the image"),
    "duplicate_line": ("warning", "The same object is listed twice"),
    "no_area": ("warning", "Object without any area"),
    "unused_class": ("warning", "Class without objects in the training images"),
    "imbalance": ("warning", "Far fewer training objects of some classes; the model may rarely find them"),
    "duplicate_name": ("warning", "Two classes have the same name"),
    "orphan_label": ("warning", "Label file without an image"),
    "skipped_image": ("warning", "convert would skip this image"),
    "orphan_mask": ("warning", "Mask without an image"),
    "background": ("note", "Images without objects (background images)"),
    "holes": ("note", "Images whose masks have holes; a YOLO polygon fills them"),
}
# A rule of thumb: warn if val has less than this share of the images and also fewer than this many.
SMALL_VAL_SHARE, SMALL_VAL_COUNT = 0.05, 100
# Also a rule of thumb: warn about classes with less than this share of the most common class's objects.
IMBALANCE_SHARE = 0.1
# The formats Ultralytics reads.
YOLO_IMAGE_EXTENSIONS = (
    ".bmp", ".dng", ".heic", ".jpeg", ".jpg", ".mpo", ".pfm", ".png", ".tif", ".tiff", ".webp",
)

@dataclass
class Issue:
    """One finding. file is relative to the dataset if possible; line counts from 1."""

    level: str
    code: str
    detail: str = ""
    file: str = ""
    line: Optional[int] = None

    @property
    def location(self) -> str:
        return f"{self.file}:{self.line}" if self.line else self.file

@dataclass
class ValidationReport:
    """What validate_dataset found. kind is "yolo" or "masks"."""

    dataset: str
    kind: str
    images: Dict[str, int] = field(default_factory=dict)
    objects_per_class: Dict[str, int] = field(default_factory=dict)
    issues: List[Issue] = field(default_factory=list)

    @property
    def errors(self) -> List[Issue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> List[Issue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    @property
    def ok(self) -> bool:
        """True if there are no errors. Warnings are allowed."""
        return not self.errors

    def add(self, code: str, detail: str = "", file: str = "", line: Optional[int] = None) -> None:
        if file:
            relative = os.path.relpath(file, self.dataset)
            file = file if relative.startswith("..") else relative
        self.issues.append(Issue(ISSUES[code][0], code, detail, file, line))

    def to_dict(self) -> dict:
        return {"ok": self.ok, **asdict(self)}

# --- data.yaml ---------------------------------------------------------------

def _read_config(
    yaml_path: str, report: ValidationReport
) -> Tuple[List[str], Dict[str, List[str]], Optional[Tuple[int, int]]]:
    """
    Returns the class names, the train/val/test folders and, for a keypoint (pose) dataset, its kpt_shape.
    """
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        report.add("bad_config", " ".join(str(e).split()), yaml_path)
        return [], {}, None
    if not isinstance(data, dict):
        report.add("bad_config", "it must hold keys such as train, val and names", yaml_path)
        return [], {}, None

    names, nc = data.get("names"), data.get("nc")
    if isinstance(names, dict):
        by_id = {int(key) if str(key).isdigit() else key: name for key, name in names.items()}
        if set(by_id) == set(range(len(names))):
            names = [by_id[i] for i in range(len(names))]
        else:
            report.add("bad_config", f"the class IDs in names must be 0 to {len(names) - 1} without gaps", yaml_path)
            names = list(names.values())
    if names is None and isinstance(nc, int):
        names = [f"class_{i}" for i in range(nc)]
    if not isinstance(names, list) or not names:
        report.add("bad_config", "it has no class names", yaml_path)
        names = []
    elif nc is not None and nc != len(names):
        report.add("bad_config", f"nc is {nc}, but there are {len(names)} names", yaml_path)
    names = [str(name) for name in names]
    for name, count in Counter(names).items():
        if count > 1:
            report.add("duplicate_name", name, yaml_path)

    if "val" not in data and "validation" in data:
        data["val"] = data["validation"]
    for key in ("train", "val"):
        if not data.get(key):
            report.add("bad_config", f"it has no {key}: entry", yaml_path)

    root = str(data.get("path") or "")
    if not os.path.isabs(root):
        detail = f"path is {root!r}" if root else "give training the full path of data.yaml, or add a path: entry"
        report.add("relative_path", detail, yaml_path)
    root = os.path.join(os.path.dirname(yaml_path), root)
    splits, here = {}, []
    for key in ("train", "val", "test"):
        entries = data.get(key)
        if entries:
            entries = [str(e) for e in (entries if isinstance(entries, list) else [entries])]
            splits[key] = [_resolve(root, entry) for entry in entries]
            here += [path for path in (_resolve(os.path.dirname(yaml_path), entry) for entry in entries) if os.path.exists(path)]
    # A copied or moved dataset still has the path of the original in its data.yaml.
    used = {os.path.realpath(path) for paths in splits.values() for path in paths}
    if here and not used & {os.path.realpath(path) for path in here}:
        report.add("other_copy", f"path is {os.path.abspath(root)}", yaml_path)
    keypoints = data.get("kpt_shape")
    if keypoints is not None:
        valid = isinstance(keypoints, list) and len(keypoints) == 2 and all(isinstance(n, int) for n in keypoints)
        if valid and keypoints[0] > 0 and keypoints[1] in (2, 3):
            return names, splits, (keypoints[0], keypoints[1])
        report.add("bad_config", "kpt_shape must be [number of keypoints, 2 or 3]", yaml_path)
    return names, splits, None

def _resolve(root: str, entry: str) -> str:
    path = os.path.abspath(os.path.join(root, entry))
    # Roboflow writes ../train/images for a folder next to data.yaml; Ultralytics accepts that too.
    if not os.path.exists(path) and entry.startswith("../"):
        path = os.path.abspath(os.path.join(root, entry[3:]))
    return path

def _list_images(path: str) -> List[str]:
    """
    The images of a folder and its subfolders, or those listed in a .txt file.
    """
    if os.path.isdir(path):
        found = [os.path.join(folder, name) for folder, _, names in os.walk(path) for name in names]
    elif os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        found = [os.path.abspath(os.path.join(os.path.dirname(path), line)) for line in lines]
    else:
        found = []
    return sorted(name for name in found if name.lower().endswith(YOLO_IMAGE_EXTENSIONS))

def _label_path(image_path: str) -> str:
    """
    Where Ultralytics looks for the label: the last /images/ folder becomes /labels/.
    """
    images, labels = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    return os.path.splitext(labels.join(image_path.rsplit(images, 1)))[0] + ".txt"

# --- files -------------------------------------------------------------------

def _check_image(path: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Decodes the whole image. Returns (hash of the file, problem).
    """
    try:
        with open(path, "rb") as f:
            content = f.read()
    except OSError as e:
        return None, e.strerror or str(e)
    digest = hashlib.sha256(content).hexdigest()
    if path.lower().endswith((".dng", ".heic", ".pfm")):
        return digest, None  # Pillow can't read these by itself.
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            if min(image.size) < 10:
                return digest, f"it is only {image.size[0]}x{image.size[1]} pixels"
    except Exception as e:  # Pillow raises many kinds of errors for broken files.
        return digest, "the file is damaged or not an image" if "cannot identify" in str(e) else str(e)
    return digest, None

def _check_label(
    path: str, class_count: int, report: ValidationReport, keypoints: Optional[Tuple[int, int]] = None
) -> Tuple[List[int], set]:
    """
    Checks each line of a label file. Returns the class IDs and the kinds of label found ("box", "polygon", "pose").
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError):
        report.add("bad_label", "the file can't be read as text", path)
        return [], set()

    class_ids, kinds, seen = [], set(), {}
    for number, line in enumerate(lines, 1):
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(part) for part in parts]
        except ValueError:
            report.add("bad_label", "it has text where numbers belong", path, number)
            continue
        if not all(math.isfinite(value) for value in values):
            report.add("bad_label", "it has a value that is not a number", path, number)
            continue
        if keypoints:
            expected = 5 + keypoints[0] * keypoints[1]
            if len(values) != expected:
                report.add(
                    "bad_label", f"it has {len(values)} values; kpt_shape {list(keypoints)} needs {expected}", path, number
                )
                continue
        elif len(values) != 5 and (len(values) < 7 or len(values) % 2 == 0):
            report.add(
                "bad_label", f"it has {len(values)} values; a box has 5, a polygon 7 or more (an odd number)", path, number
            )
            continue
        if values[0] != int(values[0]) or values[0] < 0:
            report.add("bad_label", f"{parts[0]} is not a class ID", path, number)
            continue
        class_id = int(values[0])
        if class_count and class_id >= class_count:
            report.add("bad_label", f"class {class_id} is not in data.yaml, which has 0 to {class_count - 1}", path, number)
            continue

        # Compare as float32, like Ultralytics, so 1.00000001 is still 1.
        numbers = np.array(values[1:], dtype=np.float32)
        kind = "pose" if keypoints else "box" if len(numbers) == 4 else "polygon"
        if kind != "polygon":
            box = numbers[:4]
        else:
            points = numbers.reshape(-1, 2)
            low, high = points.min(0), points.max(0)
            box = np.concatenate([(low + high) / 2, high - low])
        if box.min() < 0 or box.max() > 1:
            report.add("bad_label", "its coordinates are not between 0 and 1", path, number)
            continue
        if kind == "pose":
            points = numbers[4:].reshape(-1, keypoints[1])
            if points.min() < 0 or points[:, :2].max() > 1:
                report.add("bad_label", "it has a keypoint outside the image", path, number)
                continue
        if kind == "polygon" and (numbers.min() < 0 or numbers.max() > 1):
            report.add("outside_point", "", path, number)
        if min(box[2:]) == 0:
            report.add("no_area", "", path, number)
        key = tuple(values)
        if key in seen:
            report.add("duplicate_line", f"same as line {seen[key]}", path, number)
        seen.setdefault(key, number)
        class_ids.append(class_id)
        kinds.add(kind)
    return class_ids, kinds

def _find_copies(images: Dict[str, List[Tuple[str, str]]], split: bool, report: ValidationReport) -> None:
    """
    Reports exact copies, given {split: [(path, hash)]}: across splits, or anywhere if not split yet.
    """
    places = defaultdict(list)
    for part, files in images.items():
        for path, digest in files:
            places[digest].append((part, path))
    for found in places.values():
        first_part, first = found[0]
        for part, path in found[1:]:
            if not split:
                report.add("copy", f"same as {os.path.basename(first)}", path)
            elif part != first_part:
                report.add("leak", f"same as {os.path.basename(first)} in {first_part}", path)

def _check_val_size(report: ValidationReport) -> None:
    train, val = report.images.get("train", 0), report.images.get("val", 0)
    if 0 < val < SMALL_VAL_COUNT and val < SMALL_VAL_SHARE * (train + val):
        report.add("small_val", f"{val} for {train} training images; 10 to 20% is common")

def _check_balance(objects: Dict[str, int], report: ValidationReport) -> None:
    most = max(objects, key=lambda name: objects[name], default=None)
    # Classes without any object have their own warning.
    rare = [name for name, count in objects.items() if 0 < count < IMBALANCE_SHARE * objects[most]]
    if rare:
        rare.sort(key=lambda name: objects[name])
        listed = ", ".join(f"{name}: {objects[name]}" for name in rare[:5])
        more = f" and {len(rare) - 5} more" if len(rare) > 5 else ""
        report.add("imbalance", f"{listed}{more}; the most common is {most}: {objects[most]}")

# --- the two kinds of dataset ------------------------------------------------

def _validate_yolo(yaml_path: str, progress: Optional[Callable[[int, int], None]]) -> ValidationReport:
    yaml_path = os.path.abspath(yaml_path)
    report = ValidationReport(dataset=os.path.dirname(yaml_path), kind="yolo")
    names, splits, keypoints = _read_config(yaml_path, report)

    images: Dict[str, List[str]] = {}
    for part, folders in splits.items():
        images[part] = []
        for folder in folders:
            found = _list_images(folder)
            if not found:
                report.add("missing_test" if part == "test" else "missing_folder", f"{part}: {folder}")
            images[part] += found
        report.images[part] = len(images[part])
    _check_val_size(report)
    if images.get("val") and images.get("val") == images.get("test"):
        del images["test"]  # One folder used for both, as the split command writes it.

    total, done = sum(map(len, images.values())), 0
    hashes: Dict[str, List[Tuple[str, str]]] = {part: [] for part in images}
    objects: Dict[str, Counter] = {part: Counter() for part in images}
    label_users: Dict[str, str] = {}
    kind_example: Dict[str, str] = {}
    checked: Dict[str, Optional[str]] = {}  # {image: hash}, so a file used in two splits is checked once
    backgrounds = 0
    for part, files in images.items():
        missing = []
        for path in files:
            done += 1
            if progress:
                progress(done, total)
            if path in checked:
                if checked[path]:
                    hashes[part].append((path, checked[path]))
                continue
            digest, problem = _check_image(path)
            checked[path] = digest
            if digest:
                hashes[part].append((path, digest))
            if problem:
                report.add("bad_image", problem, path)

            label = _label_path(path)
            if label_users.setdefault(label, path) != path:
                report.add("shared_label", f"with {os.path.basename(label_users[label])}", path)
            if not os.path.isfile(label):
                missing.append(path)
            else:
                before = len(report.issues)
                class_ids, kinds = _check_label(label, len(names), report, keypoints)
                objects[part].update(class_ids)
                if len(kinds) > 1:
                    report.add("mixed_labels", "both in one file", label)
                else:
                    for kind in kinds:
                        kind_example.setdefault(kind, label)
                if not class_ids and len(report.issues) == before:
                    backgrounds += 1
        if files and len(missing) == len(files):
            report.add("no_labels", f"{part}: expected files like {_label_path(files[0])}")
        else:
            for path in missing:
                report.add("missing_label", "", path)

    if len(kind_example) > 1:
        report.add(
            "mixed_labels",
            f"this file has polygons, but {os.path.relpath(kind_example['box'], report.dataset)} has boxes",
            kind_example["polygon"],
        )
    if objects.get("train"):
        for class_id, name in enumerate(names):
            if not objects["train"][class_id]:
                report.add("unused_class", name)
        _check_balance({name: objects["train"][i] for i, name in enumerate(names)}, report)
    for folder in sorted({os.path.dirname(label) for label in label_users}):
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            path = os.path.join(folder, name)
            if name.endswith(".txt") and name != "classes.txt" and path not in label_users:
                report.add("orphan_label", "", path)
    if backgrounds:
        report.add("background", str(backgrounds))
    _find_copies(hashes, True, report)
    counts: Counter = sum(objects.values(), Counter())
    report.objects_per_class = {f"{name}": counts[i] for i, name in enumerate(names)}
    return report

def _validate_masks(
    folder: str, progress: Optional[Callable[[int, int], None]], options: dict
) -> ValidationReport:
    report = ValidationReport(dataset=os.path.abspath(folder), kind="masks")
    result, parts = prepare_dataset(input_dir=folder, progress=progress, **options)
    already_split = not os.path.isdir(os.path.join(folder, "images"))
    for path, reason in result.failed:
        report.add("bad_mask", reason, os.path.abspath(path))
    for path, reason in result.skipped:
        report.add("skipped_image", reason, os.path.abspath(path))
    for path in result.masks_without_image:
        report.add("orphan_mask", "", os.path.abspath(path))
    if result.background:
        report.add("background", str(len(result.background)))
    if result.holes_filled:
        report.add("holes", str(len(result.holes_filled)))

    images = {part: [os.path.abspath(path) for path, _, _ in items] for part, items in parts.items()}
    if not already_split:
        images = {"not split yet": sorted(path for paths in images.values() for path in paths)}
    report.images = {part: len(paths) for part, paths in images.items()}
    _check_val_size(report)
    report.objects_per_class = result.objects_per_class
    for name, count in result.objects_per_class.items():
        if not count:
            report.add("unused_class", name)
    _check_balance(result.objects_per_class, report)
    hashes: Dict[str, List[Tuple[str, str]]] = {part: [] for part in images}
    for part, paths in images.items():
        for path in paths:
            digest, problem = _check_image(path)
            if digest:
                hashes[part].append((path, digest))
            if problem:
                report.add("bad_image", problem, path)
    _find_copies(hashes, already_split, report)
    return report

def validate_dataset(
    dataset: str,
    label_format: str = "seg",
    names: Optional[List[str]] = None,
    classes: Optional[ColorClasses] = None,
    ground_truth: Optional[str] = None,
    indexed: bool = False,
    progress: Optional[Callable[[int, int], None]] = None,
) -> ValidationReport:
    """
    Checks a YOLO dataset (its folder or its data.yaml), or a folder of images and masks.

    The other options are for masks and mean the same as in build_yolo_dataset. Nothing is written.
    Raises ValueError if there is no dataset to check or the options can't be used.
    """
    if not os.path.exists(dataset):
        raise ValueError(f"Not found: {dataset}")
    yaml_path = dataset if os.path.isfile(dataset) else os.path.join(dataset, "data.yaml")
    if os.path.isfile(yaml_path):
        if not yaml_path.lower().endswith((".yaml", ".yml")):
            raise ValueError(f"{dataset} is not a data.yaml file or a dataset folder.")
        if names or classes or ground_truth or indexed:
            raise ValueError("The class options are only for images and masks; a YOLO dataset has its names in data.yaml.")
        return _validate_yolo(yaml_path, progress)
    if not any(os.path.isdir(os.path.join(dataset, name)) for name in ("images", "masks", "train", "val", "valid", "test")):
        raise ValueError(
            f"No dataset found in {dataset}. Give a YOLO dataset (a folder with data.yaml, or the data.yaml itself), "
            "or a folder with images/ and masks/."
        )
    options = dict(
        label_format=label_format, names=names, classes=classes, ground_truth=ground_truth, indexed=indexed
    )
    return _validate_masks(dataset, progress, options)
