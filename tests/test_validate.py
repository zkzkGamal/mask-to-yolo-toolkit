"""
Tests for the validate command and validate_dataset.
"""
import json
import shutil

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from segment_toolkit import build_yolo_dataset, split_dataset, validate_dataset
from segment_toolkit.cli.main import app
from segment_toolkit.core.dataset_validator import ValidationReport, _check_balance, _check_val_size

BOX = "0 0.5 0.5 0.2 0.2\n"
POLYGON = "1 0.1 0.1 0.5 0.1 0.5 0.5\n"


def write_image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.random.default_rng(seed).integers(0, 255, (32, 32, 3), np.uint8))


@pytest.fixture
def dataset(tmp_path):
    """A correct YOLO dataset: 3 training and 2 validation images, classes cat and dog."""
    root = tmp_path / "data"
    for i, (part, name) in enumerate([("train", "a"), ("train", "b"), ("train", "c"), ("val", "d"), ("val", "e")]):
        write_image(root / part / "images" / f"{name}.png", i)
        (root / part / "labels").mkdir(parents=True, exist_ok=True)
        (root / part / "labels" / f"{name}.txt").write_text(POLYGON + POLYGON.replace("1 ", "0 ", 1))
    write_yaml(root)
    return root


def write_yaml(root, **changes):
    data = {"path": str(root), "train": "train/images", "val": "val/images", "nc": 2, "names": ["cat", "dog"], **changes}
    (root / "data.yaml").write_text(yaml.safe_dump({k: v for k, v in data.items() if v is not None}))


def found(report):
    return sorted((issue.code, issue.location) for issue in report.issues)


def test_correct_dataset_has_no_findings(dataset):
    for target in (dataset, dataset / "data.yaml"):
        report = validate_dataset(str(target))
        assert report.ok and report.issues == []
        assert report.images == {"train": 3, "val": 2} and report.objects_per_class == {"cat": 5, "dog": 5}


@pytest.mark.parametrize(
    "line, code",
    [
        ("0 0.5 0.5 0.2", "bad_label"),
        ("0 0.5 0.5 0.2 0.2 0.9", "bad_label"),
        ("0 0.1 0.1 0.5 0.1 0.5 0.5 0.3", "bad_label"),
        ("cat 0.1 0.1 0.5 0.1 0.5 0.5", "bad_label"),
        ("0 nan 0.1 0.5 0.1 0.5 0.5", "bad_label"),
        ("1.5 0.1 0.1 0.5 0.1 0.5 0.5", "bad_label"),
        ("-1 0.1 0.1 0.5 0.1 0.5 0.5", "bad_label"),
        ("2 0.1 0.1 0.5 0.1 0.5 0.5", "bad_label"),
        ("0 10 10 50 10 50 50", "bad_label"),
        ("0 -0.01 0.1 0.5 0.1 0.5 0.5", "outside_point"),
        ("0 0.1 0.1 0.5 0.1 0.9 0.1", "no_area"),
        ("0 0.1 0.1 0.5 0.1 0.5 0.5", "duplicate_line"),
    ],
)
def test_label_lines(dataset, line, code):
    (dataset / "train/labels/a.txt").write_text(f"0 0.1 0.1 0.5 0.1 0.5 0.5\n{POLYGON}{line}\n")
    report = validate_dataset(str(dataset))
    assert found(report) == [(code, "train/labels/a.txt:3")]
    assert report.ok == (code != "bad_label")


def test_rounding_just_above_one_is_accepted(dataset):
    (dataset / "train/labels/a.txt").write_text("0 0.1 0.1 1.00000001 0.1 0.5 0.5\n" + POLYGON)
    assert validate_dataset(str(dataset)).issues == []


def test_mixed_boxes_and_polygons(dataset):
    (dataset / "train/labels/a.txt").write_text(POLYGON + BOX)
    assert ("mixed_labels", "train/labels/a.txt") in found(validate_dataset(str(dataset)))
    (dataset / "train/labels/a.txt").write_text(BOX)
    assert [i.code for i in validate_dataset(str(dataset)).errors] == ["mixed_labels"]


def test_missing_empty_and_orphan_labels(dataset):
    (dataset / "train/labels/a.txt").unlink()
    (dataset / "train/labels/b.txt").write_text("")
    (dataset / "val/labels/gone.txt").write_text(POLYGON)
    (dataset / "val/labels/classes.txt").write_text("cat\ndog\n")
    report = validate_dataset(str(dataset))
    assert found(report) == [
        ("background", ""), ("missing_label", "train/images/a.png"), ("orphan_label", "val/labels/gone.txt"),
    ]
    assert report.ok


def test_split_without_any_label_is_one_error(dataset):
    shutil.rmtree(dataset / "val/labels")
    assert [i.code for i in validate_dataset(str(dataset)).issues] == ["no_labels"]


def test_broken_and_tiny_images(dataset):
    (dataset / "train/images/a.png").write_bytes((dataset / "train/images/a.png").read_bytes()[:900])
    (dataset / "train/images/b.png").write_text("not an image")
    cv2.imwrite(str(dataset / "train/images/c.png"), np.zeros((5, 50, 3), np.uint8))
    assert found(validate_dataset(str(dataset))) == [("bad_image", f"train/images/{n}.png") for n in "abc"]


def test_renamed_copy_across_splits_is_a_leak(dataset):
    shutil.copy(dataset / "train/images/a.png", dataset / "val/images/d.png")
    report = validate_dataset(str(dataset))
    assert found(report) == [("leak", "val/images/d.png")] and "a.png in train" in report.issues[0].detail


def test_class_without_training_objects(dataset):
    write_yaml(dataset, nc=3, names=["cat", "dog", "bird"])
    report = validate_dataset(str(dataset))
    assert [(i.code, i.detail) for i in report.issues] == [("unused_class", "bird")]


@pytest.mark.parametrize(
    "changes, codes",
    [
        ({"nc": 3}, ["bad_config"]),
        ({"names": {0: "cat", 1: "dog"}}, []),
        ({"names": {1: "cat", 2: "dog"}}, ["bad_config"]),
        ({"names": None}, []),
        ({"val": None}, ["bad_config"]),
        ({"val": None, "validation": "val/images"}, []),
        ({"val": "nowhere/images"}, ["missing_folder"]),
        ({"test": "nowhere/images"}, ["missing_test"]),
        ({"kpt_shape": [0, 3]}, ["bad_config"]),
        ({"path": None}, ["relative_path"]),
        ({"path": None, "train": "../train/images"}, ["relative_path"]),
        ({"names": ["cat", "cat"]}, ["duplicate_name"]),
        ({"train": ["train/images"]}, []),
    ],
)
def test_data_yaml(dataset, changes, codes):
    write_yaml(dataset, **changes)
    assert [i.code for i in validate_dataset(str(dataset)).issues] == codes


def test_keypoint_dataset(dataset):
    """A pose label is a box and then x, y, visibility for each point, as Roboflow exports it."""
    write_yaml(dataset, kpt_shape=[2, 3])
    good = "{} 0.5 0.5 0.4 0.4 0.4 0.4 2 0 0 0\n"
    for path in dataset.glob("*/labels/*.txt"):
        path.write_text(good.format(0) + good.format(1))
    assert validate_dataset(str(dataset)).issues == []
    (dataset / "train/labels/a.txt").write_text(
        "0 0.5 0.5 0.4 0.4 0.4 0.4 2\n" + BOX + "0 0.5 0.5 0.4 0.4 1.2 0.4 2 0 0 0\n"
    )
    assert found(validate_dataset(str(dataset))) == [("bad_label", f"train/labels/a.txt:{n}") for n in (1, 2, 3)]


def test_broken_yaml(dataset):
    (dataset / "data.yaml").write_text("train: [unclosed")
    assert "bad_config" in [i.code for i in validate_dataset(str(dataset)).errors]


@pytest.mark.parametrize(
    "train, val, warns",
    [(2503, 1, True), (95, 5, False), (96, 4, True), (118287, 5000, False), (5000, 99, True), (5000, 100, False),
     (14, 4, False), (10, 0, False), (0, 5, False)],
)
def test_small_validation_set(train, val, warns):
    report = ValidationReport("d", "yolo", images={"train": train, "val": val})
    _check_val_size(report)
    assert [i.code for i in report.issues] == ["small_val"] * warns


def test_small_validation_set_is_reported(dataset):
    (dataset / "val/images/e.png").unlink()
    (dataset / "val/labels/e.txt").unlink()
    for i in range(30):
        write_image(dataset / "train/images" / f"n{i}.png", 100 + i)
        (dataset / "train/labels" / f"n{i}.txt").write_text(POLYGON + POLYGON.replace("1 ", "0 ", 1))
    assert [i.code for i in validate_dataset(str(dataset)).issues] == ["small_val"]


@pytest.mark.parametrize(
    "objects, detail",
    [
        ({"a": 100, "b": 10}, None),
        ({"a": 100, "b": 9, "c": 50}, "b: 9; the most common is a: 100"),
        ({"a": 100, "b": 0}, None),  # reported as unused_class
        ({}, None),
        ({"x": 1000, **{f"c{i}": 7 - i for i in range(7)}}, "c6: 1, c5: 2, c4: 3, c3: 4, c2: 5 and 2 more; the most common is x: 1000"),
    ],
)
def test_class_imbalance(objects, detail):
    report = ValidationReport("d", "yolo")
    _check_balance(objects, report)
    assert [(i.code, i.detail) for i in report.issues] == ([("imbalance", detail)] if detail else [])


def test_class_imbalance_is_reported(dataset):
    lines = [f"0 0.{i} 0.1 0.9{i} 0.1 0.5 0.5\n" for i in range(1, 10)]
    for name in "abc":
        (dataset / f"train/labels/{name}.txt").write_text("".join(lines) + (POLYGON if name == "a" else ""))
    assert found(validate_dataset(str(dataset))) == [("imbalance", "")]


def test_copied_dataset_that_still_uses_the_original(dataset, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(dataset, copy)
    report = validate_dataset(str(copy))
    assert found(report) == [("other_copy", "data.yaml")] and str(dataset) in report.issues[0].detail
    dataset.rename(tmp_path / "gone")  # moved instead of copied
    assert {i.code for i in validate_dataset(str(copy)).issues} == {"other_copy", "missing_folder"}


def test_data_yaml_kept_apart_from_the_images_is_fine(dataset, tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.move(dataset / "data.yaml", tmp_path / "configs/data.yaml")
    assert validate_dataset(str(tmp_path / "configs/data.yaml")).issues == []


def test_txt_image_list(dataset):
    (dataset / "train.txt").write_text("./train/images/a.png\n./train/images/b.png\n")
    write_yaml(dataset, train="train.txt")
    assert validate_dataset(str(dataset)).images["train"] == 2


# --- datasets made by this tool ----------------------------------------------

def make_masks(root, count=10):
    for i in range(count):
        write_image(root / "images" / f"i{i}.png", i)
        mask = np.zeros((32, 32), np.uint8)
        mask[5:20, 5:20] = 255
        (root / "masks").mkdir(exist_ok=True)
        cv2.imwrite(str(root / "masks" / f"i{i}.png"), mask)
    return root


@pytest.mark.parametrize("label_format", ["seg", "box", "obb"])
def test_convert_output_passes(tmp_path, label_format):
    build_yolo_dataset(str(tmp_path / "o"), str(make_masks(tmp_path / "in")), names=["x"], label_format=label_format)
    assert validate_dataset(str(tmp_path / "o")).issues == []


def test_split_output_is_not_called_a_leak(dataset, tmp_path):
    split_dataset(str(dataset / "train/images"), str(dataset / "train/labels"), str(tmp_path / "o"), 0.7)
    assert validate_dataset(str(tmp_path / "o")).issues == []


# --- images and masks --------------------------------------------------------

def test_mask_folder(tmp_path):
    root = make_masks(tmp_path / "in")
    assert validate_dataset(str(root), names=["x"]).issues == []

    shutil.copy(root / "images/i0.png", root / "images/i1.png")
    (root / "masks/i2.png").unlink()
    cv2.imwrite(str(root / "masks/i3.png"), np.ones((32, 32), np.uint8))
    cv2.imwrite(str(root / "masks/orphan.png"), np.zeros((32, 32), np.uint8))
    before = sorted(root.rglob("*"))
    report = validate_dataset(str(root), names=["x"])
    assert found(report) == [
        ("bad_mask", "images/i3.png"), ("copy", "images/i1.png"),
        ("orphan_mask", "masks/orphan.png"), ("skipped_image", "images/i2.png"),
    ]
    assert report.images == {"not split yet": 8}
    assert sorted(root.rglob("*")) == before  # nothing written


# --- command line ------------------------------------------------------------

def run(*args):
    return CliRunner().invoke(app, ["validate", *map(str, args)])


def test_cli_exit_codes_and_json(dataset, tmp_path):
    assert run(dataset).exit_code == 0
    (dataset / "train/labels/a.txt").unlink()
    assert run(dataset).exit_code == 0
    assert run(dataset, "--strict").exit_code == 1
    (dataset / "train/labels/b.txt").write_text("9 0.1 0.1 0.5 0.1 0.5 0.5\n")
    done = run(dataset, "--json", tmp_path / "r.json")
    assert done.exit_code == 1
    assert "b.txt:1: class 9" in done.output and "1 error(s), 1 warning(s)" in done.output
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["ok"] is False and {i["code"] for i in saved["issues"]} == {"bad_label", "missing_label"}


def test_cli_wrong_use(dataset, tmp_path):
    (tmp_path / "empty").mkdir()
    for args in ([tmp_path / "nope"], [tmp_path / "empty"], [dataset, "--names", "x"], [make_masks(tmp_path / "in")]):
        assert run(*args).exit_code == 1
