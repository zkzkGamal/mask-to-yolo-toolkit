"""
This module contains unit tests for split_dataset: the train/test copy, the data.yaml path line,
and the class names taken from --names or a ground truth file.
"""
import json
import os
import tempfile

import pytest
from typer.testing import CliRunner

from segment_toolkit import MaskToPolygonConverter, MaskToYoloConverter, split_dataset
from segment_toolkit.cli.main import app

ISIC_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

def _make_pairs(tmpdir, class_ids):
    """
    Creates one empty image and one YOLO label file per class ID (split only copies files).
    """
    images_dir = os.path.join(tmpdir, "images")
    labels_dir = os.path.join(tmpdir, "labels")
    os.makedirs(images_dir)
    os.makedirs(labels_dir)
    for i, class_id in enumerate(class_ids):
        open(os.path.join(images_dir, f"img_{i}.jpg"), "wb").close()
        with open(os.path.join(labels_dir, f"img_{i}.txt"), "w", encoding="utf-8") as f:
            f.write(f"{class_id} 0.5 0.5 0.2 0.2\n")
    return images_dir, labels_dir

def _read_data_yaml(output_dir):
    """
    Reads data.yaml without PyYAML: path and names are JSON, the rest is plain text.
    """
    values = {}
    with open(os.path.join(output_dir, "data.yaml"), "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                key, value = line.rstrip("\n").split(": ", 1)
                values[key] = json.loads(value) if key in ("path", "names") else value
    return values

def test_split_writes_absolute_path_and_generic_names():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [0, 2, 2, 0, 2])
        output_dir = os.path.join(tmpdir, "data set: v1")  # space and colon must survive

        counts = split_dataset(images_dir, labels_dir, output_dir, split_ratio=0.8)

        assert counts == {"train": 4, "test": 1}
        assert len(os.listdir(os.path.join(output_dir, "train", "labels"))) == 4
        assert len(os.listdir(os.path.join(output_dir, "test", "images"))) == 1
        data = _read_data_yaml(output_dir)
        assert data["path"] == os.path.abspath(output_dir)
        assert data["train"] == "./train/images"
        assert data["val"] == "./test/images"
        assert data["nc"] == "3"
        assert data["names"] == ["class_0", "class_1", "class_2"]

def test_split_no_isic_guess_for_seven_classes():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [0, 6])
        output_dir = os.path.join(tmpdir, "dataset")

        MaskToYoloConverter().split_dataset(images_dir, labels_dir, output_dir)

        assert _read_data_yaml(output_dir)["names"] == [f"class_{i}" for i in range(7)]

def test_split_names_from_isic_csv_ground_truth():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [4, 5])
        gt_path = os.path.join(tmpdir, "GroundTruth.csv")
        with open(gt_path, "w", encoding="utf-8") as f:
            f.write("image,MEL,NV\nimg_0,1.0,0.0\nimg_1,0.0,1.0\n")
        output_dir = os.path.join(tmpdir, "dataset")

        MaskToPolygonConverter().split_dataset(images_dir, labels_dir, output_dir, ground_truth=gt_path)

        data = _read_data_yaml(output_dir)
        assert data["nc"] == "7"
        assert data["names"] == ISIC_NAMES

def test_split_names_from_custom_csv_and_isic_json():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [0, 1])
        csv_path = os.path.join(tmpdir, "gt.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("image,cat,dog\nimg_0,1,0\nimg_1,0,1\n")
        json_path = os.path.join(tmpdir, "gt.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"img_0": {"MEL": 1, "NV": 0}, "img_1": {"MEL": 0, "NV": 1}}, f)

        split_dataset(images_dir, labels_dir, os.path.join(tmpdir, "csv_out"), ground_truth=csv_path)
        split_dataset(images_dir, labels_dir, os.path.join(tmpdir, "json_out"), ground_truth=json_path)

        assert _read_data_yaml(os.path.join(tmpdir, "csv_out"))["names"] == ["cat", "dog"]
        assert _read_data_yaml(os.path.join(tmpdir, "json_out"))["names"] == ISIC_NAMES

def test_split_class_names_win_over_ground_truth():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [0, 1])
        gt_path = os.path.join(tmpdir, "gt.csv")
        with open(gt_path, "w", encoding="utf-8") as f:
            f.write("image,cat,dog\nimg_0,1,0\nimg_1,0,1\n")
        output_dir = os.path.join(tmpdir, "dataset")

        split_dataset(images_dir, labels_dir, output_dir, class_names=["a", "b"], ground_truth=gt_path)

        data = _read_data_yaml(output_dir)
        assert data["nc"] == "2"
        assert data["names"] == ["a", "b"]

def test_split_stops_when_names_do_not_cover_class_ids():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [0, 5])
        output_dir = os.path.join(tmpdir, "dataset")

        with pytest.raises(ValueError, match=r"class ID\(s\) \[5\]"):
            split_dataset(images_dir, labels_dir, output_dir, class_names=["a", "b", "c"])

        assert not os.path.exists(output_dir)  # nothing copied or written

def test_cli_split_names_option():
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, labels_dir = _make_pairs(tmpdir, [0, 1])
        output_dir = os.path.join(tmpdir, "dataset")

        result = CliRunner().invoke(
            app,
            ["split", "--images", images_dir, "--labels", labels_dir, "--output", output_dir, "--names", "cat, dog"],
        )

        assert result.exit_code == 0, result.output
        assert _read_data_yaml(output_dir)["names"] == ["cat", "dog"]
