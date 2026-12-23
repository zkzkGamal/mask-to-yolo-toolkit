"""
This module provides split_dataset, shared by both mask converters. It splits image/label pairs
into YOLO train/test folders and writes a data.yaml that Ultralytics can train on from any folder.
"""
import json
import os
import random
import shutil
from typing import Dict, Iterable, List, Optional, Set

from .ground_truth import load_class_names
from .helpers import ensure_dir
from .logger import logger

def _read_class_ids(label_paths: Iterable[str]) -> Set[int]:
    """
    Collects the class IDs (first field of each line) used in YOLO label files.
    """
    class_ids = set()
    for path in label_paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if parts:
                        class_ids.add(int(parts[0]))
        except (OSError, ValueError) as e:
            logger.warning(f"Could not read class IDs from {path}: {e}")
    return class_ids

def resolve_class_names(
    class_ids: Set[int],
    class_names: Optional[List[str]] = None,
    ground_truth: Optional[str] = None,
) -> List[str]:
    """
    Picks the data.yaml class names: class_names first, then the ground truth file's names,
    else generic class_0, class_1, ... Raises ValueError if a label uses a class ID the names don't cover.
    """
    names = class_names
    if names is None and ground_truth:
        names = load_class_names(ground_truth)
        if names is None:
            logger.warning(f"No class names found in {ground_truth}; using generic class names.")
    if names is None:
        return [f"class_{i}" for i in range(max(class_ids) + 1 if class_ids else 1)]

    uncovered = sorted(i for i in class_ids if i < 0 or i >= len(names))
    if uncovered:
        raise ValueError(
            f"Labels use class ID(s) {uncovered}, but only {len(names)} class names were given "
            f"({', '.join(names)}). Class IDs must be 0 to {len(names) - 1}."
        )
    return list(names)

def write_data_yaml(dataset_dir: str, names: List[str], val: str, test: Optional[str] = None) -> None:
    """
    Writes <dataset_dir>/data.yaml. val and test are the folders those splits use; train is always train/.
    The absolute 'path:' lets Ultralytics find the images whatever folder training runs from.
    """
    # JSON strings are valid YAML, so paths and names with spaces or colons stay safe.
    with open(os.path.join(dataset_dir, "data.yaml"), "w", encoding="utf-8") as yaml_file:
        yaml_file.write(f"path: {json.dumps(os.path.abspath(dataset_dir))}\n")
        yaml_file.write("train: ./train/images\n")
        yaml_file.write(f"val: ./{val}/images\n")
        if test:
            yaml_file.write(f"test: ./{test}/images\n")
        yaml_file.write(f"\nnc: {len(names)}\n")
        yaml_file.write(f"names: {json.dumps(names)}\n")

def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dataset_dir: str,
    split_ratio: float = 0.8,
    seed: int = 42,
    class_names: Optional[List[str]] = None,
    ground_truth: Optional[str] = None,
) -> Dict[str, int]:
    """
    Copies image/label pairs into <output>/train and <output>/test and writes <output>/data.yaml.
    data.yaml gets an absolute 'path:' so Ultralytics finds the images whatever folder training runs from.
    Class names come from class_names, else from the ground_truth CSV/JSON, else class_0, class_1, ...
    """
    try:
        if not os.path.exists(images_dir):
            raise FileNotFoundError(f"Images directory not found: {images_dir}")
        if not os.path.exists(labels_dir):
            raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

        pairs = []
        for img_file in os.listdir(images_dir):
            base_name, _ = os.path.splitext(img_file)
            label_file = f"{base_name}.txt"
            if os.path.exists(os.path.join(labels_dir, label_file)):
                pairs.append((img_file, label_file))
            else:
                logger.warning(f"Skipping split for {img_file}: label file {label_file} not found.")

        if not pairs:
            raise ValueError("No matching image and label file pairs found to split.")

        # Check the class names before copying anything.
        class_ids = _read_class_ids(os.path.join(labels_dir, lbl) for _, lbl in pairs)
        names = resolve_class_names(class_ids, class_names, ground_truth)

        random.Random(seed).shuffle(pairs)
        split_idx = int(len(pairs) * split_ratio)
        splits = {"train": pairs[:split_idx], "test": pairs[split_idx:]}

        for split, split_pairs in splits.items():
            ensure_dir(os.path.join(output_dataset_dir, split, "images"))
            ensure_dir(os.path.join(output_dataset_dir, split, "labels"))
            for img, lbl in split_pairs:
                shutil.copy2(os.path.join(images_dir, img), os.path.join(output_dataset_dir, split, "images", img))
                shutil.copy2(os.path.join(labels_dir, lbl), os.path.join(output_dataset_dir, split, "labels", lbl))

        write_data_yaml(output_dataset_dir, names, val="test", test="test")

        logger.info(f"Splitting done. Train: {len(splits['train'])}, Test: {len(splits['test'])}.")
        return {"train": len(splits["train"]), "test": len(splits["test"])}

    except Exception as e:
        logger.error(f"Error splitting dataset: {str(e)}")
        raise
