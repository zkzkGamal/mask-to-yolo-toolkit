"""
Tests that previews keep the image's proportions.
"""
import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from segment_toolkit.cli.main import app


@pytest.mark.parametrize(
    "size, options, expected",
    [
        ((600, 450), [], (640, 480)),
        ((450, 600), [], (480, 640)),
        ((300, 300), [], (640, 640)),
        ((600, 450), ["--resize-width", "300", "--resize-height", "300"], (300, 225)),
        ((2000, 1), [], (640, 1)),
    ],
)
@pytest.mark.parametrize("command", ["visualize", "visualize-polygon", "visualize-mask"])
def test_preview_keeps_proportions(tmp_path, command, size, options, expected):
    width, height = size
    image, mask, label, out = (str(tmp_path / n) for n in ("i.png", "m.png", "l.txt", "o.png"))
    cv2.imwrite(image, np.zeros((height, width, 3), np.uint8))
    cv2.imwrite(mask, np.full((height, width), 255, np.uint8))
    with open(label, "w", encoding="utf-8") as f:
        f.write("0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n")
    source = ["--mask", mask] if command == "visualize-mask" else ["--label", label]
    done = CliRunner().invoke(app, [command, "--image", image, *source, "--output", out, *options])
    assert done.exit_code == 0
    assert cv2.imread(out).shape[1::-1] == expected


def test_label_is_drawn_in_the_right_place(tmp_path):
    image, label, out = (str(tmp_path / n) for n in ("i.png", "l.txt", "o.png"))
    cv2.imwrite(image, np.zeros((320, 640, 3), np.uint8))
    with open(label, "w", encoding="utf-8") as f:
        f.write("0 0.5 0.5 0.5 0.5\n")
    assert CliRunner().invoke(app, ["visualize", "--image", image, "--label", label, "--output", out]).exit_code == 0
    preview = cv2.imread(out)
    assert preview[160, 160].any() and preview[160, 480].any()  # left and right edges
    assert preview[240, 320].any() and not preview[300, 320].any()  # bottom edge, and nothing below it
