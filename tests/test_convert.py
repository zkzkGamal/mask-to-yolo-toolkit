"""
Tests for the convert command and build_yolo_dataset.
"""
import json

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from segment_toolkit import build_yolo_dataset
from segment_toolkit.cli.main import app


def square(value=255, size=100):
    mask = np.zeros((size, size), np.uint8)
    mask[20:60, 20:60] = value
    return mask


def make(folder, masks, extra_images=()):
    """Writes images/ and masks/ in folder: one image per mask, plus images without a mask."""
    for sub in ("images", "masks"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    for name, mask in masks.items():
        cv2.imwrite(str(folder / "masks" / f"{name}.png"), mask)
        cv2.imwrite(str(folder / "images" / f"{name}.png"), np.zeros(mask.shape[:2] + (3,), np.uint8))
    for name in extra_images:
        cv2.imwrite(str(folder / "images" / f"{name}.png"), np.zeros((100, 100, 3), np.uint8))
    return str(folder)


def read_labels(out):
    return {p.stem: p.read_text().splitlines() for p in out.glob("*/labels/*.txt")}


def ten(value=255):
    return {f"img{i}": square(value) for i in range(10)}


# --- output ------------------------------------------------------------------

def test_unsplit_dataset_becomes_70_20_10(tmp_path):
    out = tmp_path / "out"
    result = build_yolo_dataset(str(out), make(tmp_path / "in", ten()), names=["lesion"])
    assert result.splits == {"train": 7, "val": 2, "test": 1}
    for part, n in result.splits.items():
        images = {p.stem for p in (out / part / "images").iterdir()}
        assert images == {p.stem for p in (out / part / "labels").iterdir()} and len(images) == n
    yaml = (out / "data.yaml").read_text()
    assert f"path: {json.dumps(str(out))}" in yaml
    assert "train: ./train/images\nval: ./val/images\ntest: ./test/images\n" in yaml
    assert 'nc: 1\nnames: ["lesion"]' in yaml
    assert result.objects_per_class == {"lesion": 10}


def test_split_is_repeatable_and_two_parts_have_no_test(tmp_path):
    source = make(tmp_path / "in", ten())
    runs = []
    for name in ("a", "b"):
        build_yolo_dataset(str(tmp_path / name), source, names=["x"], split=(80, 20))
        runs.append(sorted(p.name for p in (tmp_path / name / "train/images").iterdir()))
    assert runs[0] == runs[1] and len(runs[0]) == 8
    assert not (tmp_path / "a/test").exists()
    assert "test:" not in (tmp_path / "a/data.yaml").read_text()


def test_small_dataset_gets_an_image_in_every_part(tmp_path):
    source = make(tmp_path / "in", {n: square() for n in "abc"})
    assert build_yolo_dataset(str(tmp_path / "o"), source, names=["x"]).splits == {"train": 1, "val": 1, "test": 1}


@pytest.mark.parametrize("val_name", ["val", "valid", "validation"])
def test_existing_split_is_kept(tmp_path, val_name):
    make(tmp_path / "in/train", {"a": square(), "b": square()})
    make(tmp_path / f"in/{val_name}", {"c": square()})
    result = build_yolo_dataset(str(tmp_path / "out"), str(tmp_path / "in"), names=["x"])
    assert result.splits == {"train": 2, "val": 1}
    assert (tmp_path / "out/val/labels/c.txt").exists()
    with pytest.raises(ValueError, match="already split"):
        build_yolo_dataset(str(tmp_path / "o2"), str(tmp_path / "in"), names=["x"], split=(80, 20))


def test_formats(tmp_path):
    source = make(tmp_path / "in", {n: square() for n in "abc"})
    fields = {}
    for fmt in ("seg", "box", "obb"):
        build_yolo_dataset(str(tmp_path / fmt), source, names=["x"], label_format=fmt)
        fields[fmt] = read_labels(tmp_path / fmt)["a"][0].split()
    assert fields["box"] == ["0", "0.400000", "0.400000", "0.400000", "0.400000"]
    assert len(fields["obb"]) == len(fields["seg"]) == 9


def test_obb_is_a_true_rectangle_on_a_wide_image(tmp_path):
    mask = np.zeros((300, 900), np.uint8)
    cv2.fillPoly(mask, [cv2.boxPoints(((450, 150), (300, 100), 30)).round().astype(np.int32)], 255)
    source = make(tmp_path / "in", {n: mask for n in "abc"})
    build_yolo_dataset(str(tmp_path / "out"), source, names=["x"], label_format="obb")
    p = np.array(read_labels(tmp_path / "out")["a"][0].split()[1:], float).reshape(4, 2) * [900, 300]
    a, b = p[1] - p[0], p[2] - p[1]
    assert abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)) < 0.001
    assert sorted([np.linalg.norm(a), np.linalg.norm(b)]) == pytest.approx([100, 300], abs=4)


# --- classes -----------------------------------------------------------------

@pytest.mark.parametrize("palette", [False, True])
def test_indexed_masks(tmp_path, palette):
    mask = np.zeros((100, 100), np.uint8)
    mask[10:30, 10:30], mask[50:90, 50:90], mask[0:5, :] = 1, 2, 255
    source = make(tmp_path / "in", {n: mask for n in "abc"})
    if palette:
        for name in "abc":
            image = Image.fromarray(mask, mode="P")
            image.putpalette([0, 0, 0, 200, 30, 30, 30, 200, 30] + [90] * 759)
            image.save(tmp_path / f"in/masks/{name}.png")
    build_yolo_dataset(str(tmp_path / "out"), source, names=["cat", "dog"], indexed=True, label_format="box")
    assert sorted(read_labels(tmp_path / "out")["a"]) == [
        "0 0.200000 0.200000 0.200000 0.200000",
        "1 0.700000 0.700000 0.400000 0.400000",
    ]


def test_indexed_value_without_a_name_fails_that_image(tmp_path):
    source = make(tmp_path / "in", {**{n: square(1) for n in "abc"}, "bad": square(3)})
    result = build_yolo_dataset(str(tmp_path / "out"), source, names=["cat", "dog"], indexed=True)
    assert result.converted == 3
    assert "bad.png" in result.failed[0][0] and "3" in result.failed[0][1]


def test_colored_masks_and_unknown_color(tmp_path):
    def colored(rgb):
        mask = np.zeros((100, 100, 3), np.uint8)
        mask[20:60, 20:60] = rgb[::-1]
        return mask

    masks = {"a": colored((255, 0, 0)), "b": colored((0, 0, 255)), "c": colored((0, 0, 255)), "d": colored((9, 200, 7))}
    classes = [((255, 0, 0), "cat"), ((0, 0, 255), "dog")]
    result = build_yolo_dataset(str(tmp_path / "out"), make(tmp_path / "in", masks), classes=classes)
    assert result.objects_per_class == {"cat": 1, "dog": 2}
    assert read_labels(tmp_path / "out")["a"][0].startswith("0 ")
    assert "[9, 200, 7]" in result.failed[0][1]


def test_ground_truth(tmp_path):
    csv = tmp_path / "gt.csv"
    csv.write_text("image,mild,severe\na,0,1\nb,1,0\nc,1,0\n")
    source = make(tmp_path / "in", {n: square() for n in "abcd"})
    result = build_yolo_dataset(str(tmp_path / "out"), source, ground_truth=str(csv))
    assert result.names == ["mild", "severe"]
    assert read_labels(tmp_path / "out")["a"][0].startswith("1 ")
    assert [(r[0][-5:], r[1]) for r in result.skipped] == [("d.png", "no class for it in the ground truth")]


# --- reports -----------------------------------------------------------------

def test_problem_images_are_reported_not_hidden(tmp_path):
    folder = tmp_path / "in"
    make(folder, {**{n: square() for n in "abc"}, "black": square(0), "indexed": square(1)}, extra_images=["nomask"])
    cv2.imwrite(str(folder / "masks/orphan.png"), square())
    cv2.imwrite(str(folder / "masks/wide.png"), np.full((50, 100), 255, np.uint8))
    cv2.imwrite(str(folder / "images/wide.png"), np.zeros((100, 100, 3), np.uint8))
    (folder / "images/broken.png").write_text("not an image")
    cv2.imwrite(str(folder / "masks/broken.png"), square())
    result = build_yolo_dataset(str(tmp_path / "out"), str(folder), names=["x"])

    names = lambda items: sorted(str(i[0] if isinstance(i, tuple) else i).rsplit("/", 1)[1] for i in items)
    assert result.total == 8 and result.converted == 4
    assert names(result.background) == ["black.png"]
    assert read_labels(tmp_path / "out")["black"] == []
    assert names(result.skipped) == ["nomask.png"]
    assert names(result.failed) == ["broken.png", "indexed.png", "wide.png"]
    assert names(result.masks_without_image) == ["orphan.png"]


def test_two_images_with_one_name_fail(tmp_path):
    source = make(tmp_path / "in", {n: square() for n in "abcd"})
    cv2.imwrite(str(tmp_path / "in/images/d.jpg"), np.zeros((100, 100, 3), np.uint8))
    result = build_yolo_dataset(str(tmp_path / "out"), source, names=["x"])
    assert len(result.failed) == 2 and "d" not in read_labels(tmp_path / "out")


def test_small_objects_and_holes(tmp_path):
    mask = square()
    mask[30:40, 30:40] = 0
    mask[80:83, 80:83] = 255
    source = make(tmp_path / "in", {n: mask for n in "abc"})
    result = build_yolo_dataset(str(tmp_path / "all"), source, names=["x"], epsilon=5)
    assert result.objects_per_class == {"x": 6} and len(result.holes_filled) == 3
    result = build_yolo_dataset(str(tmp_path / "big"), source, names=["x"], min_area=50)
    assert result.objects_per_class == {"x": 3} and result.objects_dropped == 3


# --- refusals: an error, and nothing written ---------------------------------

@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "What are the classes"),
        ({"names": ["a", "b"]}, "--indexed"),
        ({"names": ["a", "a"], "indexed": True}, "same name"),
        ({"names": ["a"], "label_format": "coco"}, "Unknown format"),
        ({"names": ["a"], "split": (80, 30)}, "add up to 100"),
        ({"names": ["a"], "split": (100, 0)}, "add up to 100"),
        ({"names": ["a"], "indexed": True, "ground_truth": "x.csv"}, "only one"),
        ({"ground_truth": "missing.csv"}, "not found"),
    ],
)
def test_unclear_options_are_refused(tmp_path, options, message):
    source = make(tmp_path / "in", ten())
    with pytest.raises(ValueError, match=message):
        build_yolo_dataset(str(tmp_path / "out"), source, **options)
    assert not (tmp_path / "out").exists()


def test_unusable_folders_are_refused(tmp_path):
    source = make(tmp_path / "in", ten())
    (tmp_path / "full").mkdir()
    (tmp_path / "full/old.txt").write_text("old")
    with pytest.raises(ValueError, match="not empty"):
        build_yolo_dataset(str(tmp_path / "full"), source, names=["x"])
    with pytest.raises(ValueError, match="No dataset found"):
        build_yolo_dataset(str(tmp_path / "out"), str(tmp_path / "full"), names=["x"])
    make(tmp_path / "in/train", {"a": square()})
    with pytest.raises(ValueError, match="both"):
        build_yolo_dataset(str(tmp_path / "out"), source, names=["x"])


def test_all_masks_unusable_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="indexed"):
        build_yolo_dataset(str(tmp_path / "out"), make(tmp_path / "in", ten(1)), names=["x"])
    assert not (tmp_path / "out").exists()


# --- command line ------------------------------------------------------------

def test_cli_summary_and_errors(tmp_path):
    source = make(tmp_path / "in", ten(), extra_images=["nomask"])
    args = ["convert", "--input", source, "--output", str(tmp_path / "out")]
    done = CliRunner().invoke(app, args + ["--names", "lesion", "--split", "80,20"])
    assert done.exit_code == 0, done.output
    for text in ("10 of 11 images", "nomask.png: no mask", "lesion: 10", "train: 8, val: 2", "data.yaml"):
        assert text in done.output
    assert CliRunner().invoke(app, args + ["--names", "lesion"]).exit_code == 1  # output is not empty now
    args[-1] = str(tmp_path / "out2")
    assert CliRunner().invoke(app, args).exit_code == 1
    assert CliRunner().invoke(app, args + ["--names", "x", "--split", "a,b"]).exit_code == 1


def test_cli_images_and_masks_folders(tmp_path):
    source = make(tmp_path / "in", ten())
    args = ["convert", "--images", source + "/images", "--masks", source + "/masks", "--names", "x"]
    assert CliRunner().invoke(app, args + ["--output", str(tmp_path / "out")]).exit_code == 0


# --- ignored colors ----------------------------------------------------------

def bordered_mask():
    """A blue square with a white border, as in Pascal VOC."""
    mask = np.zeros((100, 100, 3), np.uint8)
    mask[15:65, 15:65] = (192, 224, 224)
    mask[20:60, 20:60] = (255, 0, 0)
    return mask


CLASSES_WITH_BORDER = [[[224, 224, 192], None], [[255, 0, 0], "cat"], [[0, 0, 255], "dog"]]


def test_a_color_named_null_is_ignored_and_takes_no_class_id(tmp_path):
    source = make(tmp_path / "in", {n: bordered_mask() for n in "abc"})
    (tmp_path / "c.json").write_text(json.dumps(CLASSES_WITH_BORDER))
    args = ["convert", "--input", source, "--classes", str(tmp_path / "c.json"), "--format", "box"]
    done = CliRunner().invoke(app, args + ["--output", str(tmp_path / "out")])
    assert done.exit_code == 0, done.output
    assert read_labels(tmp_path / "out")["a"] == ["1 0.400000 0.400000 0.400000 0.400000"]
    assert 'names: ["cat", "dog"]' in (tmp_path / "out/data.yaml").read_text()


def test_an_unlisted_border_color_says_how_to_ignore_it(tmp_path):
    source = make(tmp_path / "in", {n: bordered_mask() for n in "abc"})
    with pytest.raises(ValueError, match=r"\[224, 224, 192\].*null"):
        build_yolo_dataset(str(tmp_path / "out"), source, classes=[((0, 0, 255), "dog")])


def test_mask_to_polygon_accepts_the_same_classes_file(tmp_path):
    source = make(tmp_path / "in", {"a": bordered_mask()})
    (tmp_path / "c.json").write_text(json.dumps(CLASSES_WITH_BORDER))
    args = ["mask-to-polygon", "--image", f"{source}/images/a.png", "--mask", f"{source}/masks/a.png"]
    args += ["--output-txt", str(tmp_path / "a.txt"), "--classes", str(tmp_path / "c.json")]
    assert CliRunner().invoke(app, args).exit_code == 0
    assert [line[:2] for line in (tmp_path / "a.txt").read_text().splitlines()] == ["1 "]


def test_classes_file_with_only_ignored_colors_is_refused(tmp_path):
    source = make(tmp_path / "in", {n: bordered_mask() for n in "abc"})
    with pytest.raises(ValueError, match="no class"):
        build_yolo_dataset(str(tmp_path / "out"), source, classes=[((224, 224, 192), None)])
