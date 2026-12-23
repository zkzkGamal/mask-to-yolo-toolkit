"""
Regression tests for conversions that used to write wrong labels, or drop objects, without saying so.
"""
import json
import logging

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from segment_toolkit import MaskToPolygonConverter, MaskToYoloConverter, load_class_names, load_ground_truth
from segment_toolkit.cli.main import app

CONVERTERS = [MaskToYoloConverter, MaskToPolygonConverter]


def square_mask(width=640, height=640, value=255):
    mask = np.zeros((height, width), np.uint8)
    mask[100:300, 100:300] = value
    return mask


@pytest.fixture
def warnings(caplog):
    """Collects the toolkit's log text, whether or not its logger propagates."""
    toolkit_logger = logging.getLogger("segment_toolkit")
    toolkit_logger.addHandler(caplog.handler)
    yield lambda: caplog.text
    toolkit_logger.removeHandler(caplog.handler)


@pytest.fixture
def convert(tmp_path):
    """Writes images and masks, runs a batch conversion, returns {label file name: lines}."""

    def run(converter, images, masks, size=(640, 640), **kwargs):
        for folder in ("images", "masks"):
            (tmp_path / folder).mkdir()
        for name in images:
            cv2.imwrite(str(tmp_path / "images" / name), np.zeros((size[1], size[0], 3), np.uint8))
        for name, mask in masks.items():
            cv2.imwrite(str(tmp_path / "masks" / name), mask)
        out = tmp_path / "labels"
        count = converter.convert_dataset(
            str(tmp_path / "images"), str(tmp_path / "masks"), str(out), **kwargs
        )
        labels = {f.name: f.read_text().splitlines() for f in out.iterdir()}
        assert count == len(labels)
        return labels

    return run


def write_csv(tmp_path, text):
    path = tmp_path / "gt.csv"
    path.write_text(text)
    return str(path)


# --- rotated boxes -----------------------------------------------------------

@pytest.mark.parametrize("size", [(640, 640), (600, 450), (1280, 640), (480, 800)])
def test_rotated_box_is_a_true_rectangle_on_any_image_shape(convert, size):
    width, height = size
    true_box = ((width / 2, height / 2), (300, 120), 30)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [cv2.boxPoints(true_box).round().astype(np.int32)], 255)

    labels = convert(MaskToYoloConverter(bbox_type="rotated"), ["a.png"], {"a.png": mask}, size=size)

    corners = np.array(labels["a.txt"][0].split()[1:], float).reshape(4, 2) * [width, height]
    side1, side2 = corners[1] - corners[0], corners[2] - corners[1]
    cosine = side1 @ side2 / (np.linalg.norm(side1) * np.linalg.norm(side2))
    assert abs(np.degrees(np.arccos(cosine)) - 90) < 0.1
    assert sorted([np.linalg.norm(side1), np.linalg.norm(side2)]) == pytest.approx([120, 300], abs=5)


# --- mask and image shapes ---------------------------------------------------

@pytest.mark.parametrize("converter", CONVERTERS)
def test_mask_with_another_shape_than_the_image_is_refused(convert, warnings, converter):
    assert convert(converter(), ["a.png"], {"a.png": square_mask(640, 320)}) == {}
    assert "640x320" in warnings() and "640x640" in warnings()


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize("mask_size", [(320, 240), (333, 250), (333, 249), (1280, 960)])
def test_mask_scaled_with_the_same_proportions_is_accepted(convert, converter, mask_size):
    mask = np.zeros((mask_size[1], mask_size[0]), np.uint8)
    mask[60:180, 60:180] = 255
    assert list(convert(converter(), ["a.png"], {"a.png": mask}, size=(640, 480))) == ["a.txt"]


# --- finding the mask of an image --------------------------------------------

@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize("other", ["img_10.png", "img_1_2.png", "img_1b.png", "img_10_mask.png"])
def test_another_images_mask_is_never_used(convert, warnings, converter, other):
    assert convert(converter(), ["img_1.png"], {other: square_mask()}) == {}
    assert "img_1.png" in warnings()


@pytest.mark.parametrize("converter", CONVERTERS)
@pytest.mark.parametrize(
    "mask", ["a.png", "a.PNG", "a.jpg", "a_segmentation.png", "a_mask.png", "a_mask.jpg", "a-seg.png", "a_Mask.png"]
)
def test_usual_mask_names_are_found(convert, converter, mask):
    assert list(convert(converter(), ["a.png"], {mask: square_mask()})) == ["a.txt"]


# --- ground truth classes ----------------------------------------------------

@pytest.mark.parametrize("converter", CONVERTERS)
def test_images_missing_from_the_ground_truth_are_skipped(convert, tmp_path, warnings, converter):
    csv = write_csv(tmp_path, "image,cat,dog\nimg_10,0,1\n")
    names = ["img_1.png", "img_10.png", "zzz.png"]
    labels = convert(converter(), names, {n: square_mask() for n in names}, ground_truth=csv)
    assert list(labels) == ["img_10.txt"]
    assert labels["img_10.txt"][0].startswith("1 ")
    assert "img_1.png" in warnings() and "zzz.png" in warnings()
    assert "1 of 3" in warnings()


@pytest.mark.parametrize("csv_id, image", [("a.jpg", "a.png"), ("a", "a_segmentation.png"), ("007", "007.png")])
def test_ground_truth_ids_still_match(convert, tmp_path, csv_id, image):
    csv = write_csv(tmp_path, f"image,cat,dog\n{csv_id},0,1\n")
    labels = convert(MaskToYoloConverter(), [image], {image: square_mask()}, ground_truth=csv)
    assert [lines[0][:2] for lines in labels.values()] == ["1 "]


def test_unknown_json_class_is_left_out_instead_of_class_0(tmp_path):
    path = tmp_path / "gt.json"
    path.write_text(json.dumps({"a": "MEL", "b": "unknown", "c": {"cat": 1}, "d": 0, "e": {"class_id": 0}}))
    assert load_ground_truth(str(path)) == {"a": 4, "d": 0, "e": 0}


# --- masks that are not black and white --------------------------------------

@pytest.mark.parametrize("converter", CONVERTERS)
def test_indexed_mask_gives_a_clear_error(convert, warnings, converter):
    mask = square_mask(value=1)
    mask[400:500, 400:500] = 2
    assert convert(converter(), ["a.png"], {"a.png": mask}) == {}
    assert "indexed" in warnings() and "1, 2" in warnings()


@pytest.mark.parametrize("converter", CONVERTERS)
def test_empty_mask_is_not_called_indexed(convert, warnings, converter):
    assert convert(converter(), ["a.png"], {"a.png": square_mask(value=0)}) == {}
    assert "indexed" not in warnings()


# --- small objects and holes -------------------------------------------------

def two_objects():
    mask = square_mask()
    mask[400:414, 400:414] = 255
    return mask


def test_polygons_keep_small_objects_by_default(convert):
    assert len(convert(MaskToPolygonConverter(), ["a.png"], {"a.png": two_objects()})["a.txt"]) == 2


def test_min_area_drops_small_objects_and_says_so(convert, warnings):
    labels = convert(MaskToPolygonConverter(min_area=200), ["a.png"], {"a.png": two_objects()})
    assert len(labels["a.txt"]) == 1
    assert "Dropped 1" in warnings()


def test_cli_min_area_option(tmp_path):
    image, mask, out = (str(tmp_path / n) for n in ("i.png", "m.png", "o.txt"))
    cv2.imwrite(image, np.zeros((640, 640, 3), np.uint8))
    cv2.imwrite(mask, two_objects())
    args = ["mask-to-polygon", "--image", image, "--mask", mask, "--output-txt", out]
    for extra, expected in ([], 2), (["--min-area", "200"], 1):
        assert CliRunner().invoke(app, args + extra).exit_code == 0
        with open(out, encoding="utf-8") as f:
            assert len(f.readlines()) == expected


def test_filled_hole_is_reported(convert, warnings):
    mask = square_mask()
    mask[150:250, 150:250] = 0
    assert len(convert(MaskToPolygonConverter(), ["a.png"], {"a.png": mask})["a.txt"]) == 1
    assert "1 hole" in warnings()


def test_solid_mask_reports_no_hole(convert, warnings):
    convert(MaskToPolygonConverter(), ["a.png"], {"a.png": square_mask()})
    assert "hole" not in warnings()


# --- ground truth CSV with one class column ----------------------------------

@pytest.mark.parametrize("column", ["class_id", "class", "label", "Label"])
def test_csv_class_column_holds_the_class_itself(tmp_path, column):
    csv = write_csv(tmp_path, f"image,{column}\na,0\nb,1\nc,5\nd,MEL\n")
    assert load_ground_truth(csv) == {"a": 0, "b": 1, "c": 5, "d": 4}


def test_csv_class_column_with_a_gap_or_unknown_name_is_left_out(tmp_path, warnings):
    csv = write_csv(tmp_path, "image,class_id\na,2\nb,\n")
    assert load_ground_truth(csv) == {"a": 2}
    csv = write_csv(tmp_path, "image,label\na,2\nb,cat\n")
    assert load_ground_truth(csv) == {"a": 2}
    assert "e.g. b" in warnings()


def test_csv_class_column_is_not_used_as_a_class_name(tmp_path):
    assert load_class_names(write_csv(tmp_path, "image,class_id\na,0\nb,1\n")) is None
    assert load_class_names(write_csv(tmp_path, "image,label\na,MEL\n"))[4] == "MEL"


# --- broken --classes file ---------------------------------------------------

@pytest.mark.parametrize(
    "content",
    [None, "not json", "[]", '{"cat": [255, 0, 0]}', '[[[255, 0, 0], "cat"], ["dog"]]', '[[[255, 0], "cat"]]'],
)
def test_cli_stops_when_the_classes_file_is_unusable(tmp_path, content):
    image, mask, out, classes = (str(tmp_path / n) for n in ("i.png", "m.png", "o.txt", "c.json"))
    cv2.imwrite(image, np.zeros((640, 640, 3), np.uint8))
    cv2.imwrite(mask, square_mask())
    if content is not None:
        (tmp_path / "c.json").write_text(content)
    args = ["mask-to-polygon", "--image", image, "--mask", mask, "--output-txt", out, "--classes", classes]
    assert CliRunner().invoke(app, args).exit_code == 1
    assert not (tmp_path / "o.txt").exists()
