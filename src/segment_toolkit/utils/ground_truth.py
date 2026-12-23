"""
This module provides utilities to parse CSV/JSON ground truth metadata and map image identifiers to diagnostic class IDs.
"""
import json
from typing import Dict, List, Optional
import pandas as pd
from .logger import logger

ISIC_CLASS_MAPPING = {
    "AKIEC": 0,
    "BCC": 1,
    "BKL": 2,
    "DF": 3,
    "MEL": 4,
    "NV": 5,
    "VASC": 6,
}

def _find_class_column(columns: List[str]) -> Optional[str]:
    """
    Returns the CSV column that holds each image's class itself (class_id, class or label),
    or None if the CSV has one 0/1 column per class.
    """
    if any(col in ISIC_CLASS_MAPPING for col in columns):
        return None
    for name in ("class_id", "class", "label"):
        for col in columns:
            if str(col).strip().lower() == name:
                return col
    return None

def _parse_class(value: str) -> Optional[int]:
    """
    Reads a class written as a whole number (3 or 3.0) or an ISIC name; None for anything else.
    """
    value = value.strip()
    if value.endswith(".0"):
        value = value[:-2]
    return int(value) if value.isdigit() else ISIC_CLASS_MAPPING.get(value)

def _columns_to_class_ids(columns: List[str]) -> Dict[str, int]:
    """
    Maps CSV class columns to class IDs: ISIC names keep their ISIC IDs,
    other columns are numbered in the order they appear.
    """
    col_to_class = {}
    for col in columns:
        col_to_class[col] = ISIC_CLASS_MAPPING.get(col, len(col_to_class))
    return col_to_class

def load_ground_truth(file_path: str) -> Dict[str, int]:
    """
    Parses a CSV or JSON ground truth file and returns a mapping of image IDs to class IDs.
    """
    class_lookup = {}
    isic_mapping = ISIC_CLASS_MAPPING

    def get_class_id_from_indicators(indicators: dict) -> Optional[int]:
        for col, val in indicators.items():
            if val == 1 or val == 1.0 or str(val).strip() == "1":
                if col in isic_mapping:
                    return isic_mapping[col]
        for key in ["class_id", "class", "label"]:
            if key in indicators:
                v = indicators[key]
                if isinstance(v, int):
                    return v
                elif str(v).isdigit():
                    return int(v)
                elif str(v) in isic_mapping:
                    return isic_mapping[str(v)]
        return None

    if file_path.endswith(".json"):
        logger.info(f"Parsing ground truth metadata JSON: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            for img_id, val in data.items():
                img_id = str(img_id).strip()
                if isinstance(val, dict):
                    class_lookup[img_id] = get_class_id_from_indicators(val)
                elif isinstance(val, int):
                    class_lookup[img_id] = val
                elif str(val).isdigit():
                    class_lookup[img_id] = int(val)
                elif str(val) in isic_mapping:
                    class_lookup[img_id] = isic_mapping[str(val)]
                else:
                    class_lookup[img_id] = None
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                keys = list(item.keys())
                if not keys:
                    continue
                id_key = keys[0]
                for k in keys:
                    if any(x in k.lower() for x in ["image", "file", "name", "id"]):
                        id_key = k
                        break
                img_id = str(item[id_key]).strip()
                remaining = {k: v for k, v in item.items() if k != id_key}
                class_lookup[img_id] = get_class_id_from_indicators(remaining)
    else:
        logger.info(f"Parsing ground truth metadata CSV: {file_path}")
        # Read image IDs as text, so an ID like 007 keeps its zeros.
        df = pd.read_csv(file_path, dtype={pd.read_csv(file_path, nrows=0).columns[0]: str})
        id_col = df.columns[0]
        class_cols = list(df.columns[1:])
        class_col = _find_class_column(class_cols)
        if class_col is not None:
            class_lookup = {
                str(img_id).strip(): _parse_class(str(value)) for img_id, value in zip(df[id_col], df[class_col])
            }
            class_cols = []
        col_to_class = _columns_to_class_ids(class_cols)

        for _, row in df.iterrows():
            img_id = str(row[id_col]).strip()
            for col in class_cols:
                if row[col] == 1 or row[col] == 1.0 or str(row[col]).strip() == "1":
                    class_lookup[img_id] = col_to_class[col]
                    break

    unknown = [img_id for img_id, class_id in class_lookup.items() if class_id is None]
    if unknown:
        logger.warning(
            f"{len(unknown)} image(s) in {file_path} have no class this tool knows, e.g. {unknown[0]}. "
            "Classes must be whole numbers or ISIC names; for your own names use a CSV with one 0/1 column per class."
        )
    return {img_id: class_id for img_id, class_id in class_lookup.items() if class_id is not None}

def load_class_names(file_path: str) -> Optional[List[str]]:
    """
    Returns the class names of a CSV/JSON ground truth file, ordered by class ID,
    using the same class IDs as load_ground_truth. Returns None if the file names no classes.
    """
    id_to_name = {}
    if file_path.endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.values() if isinstance(data, dict) else data if isinstance(data, list) else []
        labels = set()
        for entry in entries:
            if isinstance(entry, dict):
                labels.update(str(k) for k in entry.keys())
                labels.update(v for v in entry.values() if isinstance(v, str))
            else:
                labels.add(str(entry))
        # load_ground_truth maps JSON classes only through the ISIC names.
        if any(label in ISIC_CLASS_MAPPING for label in labels):
            id_to_name = {v: k for k, v in ISIC_CLASS_MAPPING.items()}
    else:
        columns = list(pd.read_csv(file_path, nrows=0).columns[1:])
        class_col = _find_class_column(columns)
        if class_col is not None:
            # The names, if any, are the column's values.
            values = pd.read_csv(file_path, usecols=[class_col])[class_col]
            columns = [v for v in set(values.astype(str).str.strip()) if v in ISIC_CLASS_MAPPING]
        if any(col in ISIC_CLASS_MAPPING for col in columns):
            id_to_name = {v: k for k, v in ISIC_CLASS_MAPPING.items()}
        for col, class_id in _columns_to_class_ids(columns).items():
            id_to_name.setdefault(class_id, col)

    if not id_to_name:
        return None
    return [id_to_name.get(i, f"class_{i}") for i in range(max(id_to_name) + 1)]

def find_class_id(base_name: str, class_lookup: Dict[str, int]) -> Optional[int]:
    """
    Finds the class ID of an image, or None if the ground truth doesn't have it. IDs match exactly, apart
    from a file extension in the ground truth or a _segmentation / _mask ending on the image name.
    """
    names = [base_name]
    for suffix in ("_segmentation", "_mask"):
        if base_name.endswith(suffix):
            names.append(base_name[: -len(suffix)])
    for name in names:
        for key in [name] + [name + ext for ext in (".jpg", ".jpeg", ".png", ".bmp")]:
            if key in class_lookup:
                return class_lookup[key]
    return None

def resolve_class_id(
    base_name: str, class_lookup: Dict[str, int], default_class_id: int = 0
) -> int:
    """
    Like find_class_id, but returns default_class_id if the image is not in the ground truth.
    """
    class_id = find_class_id(base_name, class_lookup)
    return default_class_id if class_id is None else class_id
