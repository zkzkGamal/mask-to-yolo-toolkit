"""
Tests for the preview command and preview_dataset.
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from segment_toolkit import preview_dataset
from segment_toolkit.cli.main import app
from segment_toolkit.core.dataset_preview import BACKGROUND, PALETTE

BOX = "{} 0.5 0.5 0.5 0.5\n"


def add(root, part, name, label, size=(60, 40)):
    for folder in ("images", "labels"):
        (root / part / folder).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / part / "images" / f"{name}.png"), np.full((size[1], size[0], 3), 128, np.uint8))
    if label is not None:
        (root / part / "labels" / f"{name}.txt").write_text(label)


@pytest.fixture
def dataset(tmp_path):
    """40 training images of class 0, one of class 1, one of class 2, and 2 validation images."""
    root = tmp_path / "data"
    for i in range(40):
        add(root, "train", f"common{i:02}", BOX.format(0))
    add(root, "train", "rare1", BOX.format(1))
    add(root, "train", "rare2", BOX.format(2))
    add(root, "val", "v1", BOX.format(0))
    add(root, "val", "v2", "")
    config = {"path": str(root), "train": "train/images", "val": "val/images", "names": ["cat", "dog", "قطة"]}
    (root / "data.yaml").write_text(yaml.safe_dump(config))
    return root


def names(paths):
    return [Path(p).stem for p in paths]


def test_every_class_and_split_is_shown(dataset, tmp_path):
    for seed in range(20):
        shown = preview_dataset(str(dataset), str(tmp_path / "s.png"), count=4, seed=seed)
        assert len(shown) == 4 and {"rare1", "rare2"} <= set(names(shown))
        assert any("/val/" in Path(p).as_posix() for p in shown)


def test_seed_repeats_and_changes_the_choice(dataset, tmp_path):
    runs = [preview_dataset(str(dataset), str(tmp_path / "s.png"), seed=seed) for seed in (1, 1, 2)]
    assert runs[0] == runs[1] != runs[2] and len(runs[0]) == 12


def test_split_only_and_count(dataset, tmp_path):
    out = str(tmp_path / "s.png")
    assert names(preview_dataset(str(dataset), out, split="val")) == ["v1", "v2"]
    assert names(preview_dataset(str(dataset / "data.yaml"), out, only=["rare2", "v2.png"])) == ["rare2", "v2"]
    assert len(preview_dataset(str(dataset), out, count=500)) == 44


def test_label_is_drawn_where_it_belongs(dataset, tmp_path):
    out = str(tmp_path / "s.png")
    preview_dataset(str(dataset), out, only=["rare1"])
    sheet = cv2.imread(out)[..., ::-1].astype(int)
    # The picture is 400 wide and 267 high; the box covers its middle half, outlined in the class color.
    near = np.abs(sheet - PALETTE[1]).sum(axis=2) < 40
    gray = (np.abs(sheet - 128).sum(axis=2) < 12)
    picture_rows = np.where(gray.sum(axis=1) > 150)[0]
    top = picture_rows[0]
    rows, columns = np.where(near[top:top + 267])
    assert abs(columns.min() - (12 + 100)) <= 2 and abs(columns.max() - (12 + 300)) <= 2
    assert abs(rows.max() - 200) <= 2


def test_keypoints_are_drawn(dataset, tmp_path):
    out = str(tmp_path / "s.png")
    config = yaml.safe_load((dataset / "data.yaml").read_text())
    (dataset / "data.yaml").write_text(yaml.safe_dump({**config, "kpt_shape": [2, 3]}))
    # One visible point outside the box, one that is not labeled.
    (dataset / "train/labels/rare1.txt").write_text("1 0.5 0.5 0.5 0.5 0.9 0.5 2 0.1 0.5 0\n")
    preview_dataset(str(dataset), out, only=["rare1"])
    near = np.abs(cv2.imread(out)[..., ::-1].astype(int) - PALETTE[1]).sum(axis=2) < 40
    columns = np.where(near[100:].any(axis=0))[0] - 12
    assert 358 <= columns.max() <= 364 and columns.min() >= 98


def test_side_by_side_is_wider(dataset, tmp_path):
    one, two = str(tmp_path / "1.png"), str(tmp_path / "2.jpg")
    preview_dataset(str(dataset), one, only=["rare1"])
    preview_dataset(str(dataset), two, only=["rare1"], side_by_side=True)
    assert cv2.imread(two).shape[1] == cv2.imread(one).shape[1] + 404


def test_default_sheet_is_four_columns(dataset, tmp_path):
    out = str(tmp_path / "s.png")
    preview_dataset(str(dataset), out)
    sheet = cv2.imread(out)
    assert sheet.shape[1] == 4 * 400 + 5 * 12
    assert tuple(sheet[-1, 0][::-1]) == BACKGROUND


def test_problem_files_do_not_stop_the_sheet(dataset, tmp_path):
    add(dataset, "val", "nolabel", None)
    add(dataset, "val", "bad", "9 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.1 0.1\nx\n")
    add(dataset, "val", "crowded", "0 0.5 0.5 0.1 0.1\n" * 200)
    add(dataset, "val", "broken", BOX.format(0))
    (dataset / "val/images/broken.png").write_text("not an image")
    (dataset / "val/labels/v1.txt").write_bytes(b"\xff\xfe\x00")
    assert len(preview_dataset(str(dataset), str(tmp_path / "s.png"), split="val")) == 6


@pytest.mark.parametrize(
    "options, message",
    [
        ({"split": "test"}, "no 'test' split"),
        ({"only": ["nope"]}, "Not in the dataset: nope"),
        ({"count": 0}, "at least 1"),
        ({"output": "sheet.gif"}, "must end in"),
    ],
)
def test_wrong_options(dataset, tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        preview_dataset(str(dataset), **{"output": str(tmp_path / "s.png"), **options})


def test_copied_dataset_gives_a_warning(dataset, tmp_path, caplog):
    shutil.copytree(dataset, tmp_path / "copy")
    preview_dataset(str(dataset), str(tmp_path / "s.png"))
    assert "another folder" not in caplog.text
    preview_dataset(str(tmp_path / "copy"), str(tmp_path / "s.png"))
    assert "another folder" in caplog.text


def test_never_overwrites_a_dataset_image(dataset):
    target = dataset / "train/images/rare1.png"
    before = target.read_bytes()
    with pytest.raises(ValueError, match="image of the dataset"):
        preview_dataset(str(dataset), str(target))
    assert target.read_bytes() == before


def test_cli(dataset, tmp_path):
    out = tmp_path / "new/sheet.png"
    done = CliRunner().invoke(app, ["preview", str(dataset), "--output", str(out), "--count", "5"])
    assert done.exit_code == 0 and "Saved 5 image(s)" in done.output and out.exists()
    assert CliRunner().invoke(app, ["preview", str(tmp_path), "--output", str(out)]).exit_code == 1
