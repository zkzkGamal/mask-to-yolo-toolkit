"""
This module draws a contact sheet of a YOLO dataset: one picture with a sample of its images and the labels
that training will really use, read from the label files.
"""
import colorsys
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
from PIL import Image, ImageDraw, ImageFont

from ..utils.helpers import ensure_dir, fit_size
from .dataset_validator import ValidationReport, _check_label, _label_path, _list_images, _read_config

logger = logging.getLogger(__name__)

PICTURE_SIZE = 400
GAP = 12
CAPTION_HEIGHT = 42
MAX_NAME_TAGS = 12  # With more objects than this, names would hide the image; the legend still has them.
BACKGROUND, PANEL, TEXT, MUTED, ALERT = (24, 26, 30), (44, 47, 54), (240, 240, 240), (165, 170, 178), (255, 140, 90)
PALETTE = [
    (255, 209, 0), (0, 200, 255), (255, 85, 105), (90, 220, 110), (190, 130, 255),
    (255, 150, 40), (60, 140, 255), (255, 130, 210), (0, 215, 180), (200, 220, 60),
]

@dataclass
class _Sample:
    split: str
    path: str
    objects: List[Tuple[int, List[float]]] = field(default_factory=list)
    invalid_lines: int = 0
    has_label: bool = True

def _color(class_id: int) -> Tuple[int, int, int]:
    if class_id < len(PALETTE):
        return PALETTE[class_id]
    # Golden-ratio steps keep neighboring hues apart.
    red, green, blue = colorsys.hsv_to_rgb(class_id * 0.618034 % 1, 0.65, 1.0)
    return int(red * 255), int(green * 255), int(blue * 255)

def _font(size: int) -> ImageFont.FreeTypeFont:
    import matplotlib  # Imported here because it is slow and no other command needs it.

    # This font ships with matplotlib, so names look the same on every system. It has no Chinese, Japanese or Korean.
    return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)

def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom

def _shorten(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> str:
    """Cuts the middle out of a text that is too wide; the end of a file name often matters."""
    if _text_size(draw, text, font)[0] <= width:
        return text
    keep = len(text) - 1
    while keep > 2:
        short = text[: (keep + 1) // 2] + "…" + text[-(keep // 2):]
        if _text_size(draw, short, font)[0] <= width:
            return short
        keep -= 1
    return "…"

def _read_sample(split: str, path: str, class_count: int, keypoints: Optional[Tuple[int, int]]) -> _Sample:
    label = _label_path(path)
    sample = _Sample(split, path)
    if not os.path.isfile(label):
        sample.has_label = False
        return sample
    report = ValidationReport(dataset="", kind="yolo")
    _check_label(label, class_count, report, keypoints)
    invalid = {issue.line for issue in report.errors}
    sample.invalid_lines = len(invalid)
    if None in invalid:  # The whole file is unreadable.
        return sample
    with open(label, "r", encoding="utf-8") as f:
        for number, line in enumerate(f.read().splitlines(), 1):
            parts = line.split()
            if parts and number not in invalid:
                sample.objects.append((int(float(parts[0])), [float(part) for part in parts[1:]]))
    return sample

def _choose(samples: List[_Sample], count: int, seed: int) -> List[_Sample]:
    """
    Picks random samples, but first one for each class (rarest first) and each split, as far as they fit.
    """
    pool = list(samples)
    random.Random(seed).shuffle(pool)
    classes = [{class_id for class_id, _ in sample.objects} for sample in pool]
    frequency: Dict[int, int] = {}
    for found in classes:
        for class_id in found:
            frequency[class_id] = frequency.get(class_id, 0) + 1

    chosen: List[int] = []
    for class_id in sorted(frequency, key=lambda c: (frequency[c], c)):
        if len(chosen) < count and not any(class_id in classes[i] for i in chosen):
            chosen.append(next(i for i, found in enumerate(classes) if class_id in found))
    for split in dict.fromkeys(sample.split for sample in samples):
        if len(chosen) < count and not any(pool[i].split == split for i in chosen):
            chosen.append(next(i for i, sample in enumerate(pool) if sample.split == split))
    chosen += [i for i in range(len(pool)) if i not in set(chosen)][: count - len(chosen)]
    picked = {id(pool[i]) for i in chosen}
    return [sample for sample in samples if id(sample) in picked]

def _load(path: str) -> Optional[Image.Image]:
    image = cv2.imread(path)
    if image is None:
        return None
    image = cv2.resize(
        image, fit_size(image.shape[1], image.shape[0], (PICTURE_SIZE, PICTURE_SIZE)), interpolation=cv2.INTER_AREA
    )
    return Image.fromarray(image[..., ::-1])

def _draw_labels(
    picture: Image.Image, sample: _Sample, names: Sequence[str], keypoints: Optional[Tuple[int, int]] = None
) -> Image.Image:
    """
    Draws the outlines at three times the size and shrinks them, which gives smooth lines.
    """
    width, height = picture.size
    zoom = 3
    layer = Image.new("RGBA", (width * zoom, height * zoom), (0, 0, 0, 0))
    tags = []
    # Large objects first, so small ones on top of them stay visible.
    shapes = []
    dots = []
    for class_id, values in sample.objects:
        if keypoints:
            step = keypoints[1]
            for i in range(4, len(values), step):
                x, y = values[i:i + 2]
                # Points that are not labeled have visibility 0 or are written as 0 0.
                if (x or y) and (step == 2 or values[i + 2]):
                    dots.append((x * width * zoom, y * height * zoom, class_id))
            values = values[:4]
        if len(values) == 4:
            x, y, w, h = values
            points = [(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)]
        else:
            points = list(zip(values[::2], values[1::2]))
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        shapes.append(((max(xs) - min(xs)) * (max(ys) - min(ys)), class_id, points, len(values) == 4))
        tags.append((min(xs) * width, min(ys) * height, class_id))
    for _, class_id, points, is_box in sorted(shapes, key=lambda shape: -shape[0]):
        scaled = [(x * width * zoom, y * height * zoom) for x, y in points]
        shape = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(shape)
        if not is_box:
            draw.polygon(scaled, fill=_color(class_id) + (80,))
        draw.line(scaled + scaled[:2], fill=_color(class_id) + (255,), width=2 * zoom, joint="curve")
        layer = Image.alpha_composite(layer, shape)
    draw = ImageDraw.Draw(layer)
    for x, y, class_id in dots:
        r = 3 * zoom
        draw.ellipse([x - r, y - r, x + r, y + r], fill=_color(class_id) + (255,), outline=(0, 0, 0, 255), width=zoom)
    picture = Image.alpha_composite(picture.convert("RGBA"), layer.resize((width, height), Image.LANCZOS)).convert("RGB")

    if len(tags) <= MAX_NAME_TAGS:
        draw, font = ImageDraw.Draw(picture), _font(13)
        for x, y, class_id in tags:
            text = _shorten(draw, names[class_id], font, max(20, width - 8))
            tag_w, tag_h = _text_size(draw, text, font)
            left = int(min(max(x, 0), max(0, width - tag_w - 8)))
            top = int(min(max(y - tag_h - 4, 0), max(0, height - tag_h - 4)))
            draw.rectangle([left, top, left + tag_w + 7, top + tag_h + 3], fill=_color(class_id))
            draw.text((left + 4, top + 1), text, font=font, fill=(0, 0, 0))
    return picture

def _status(sample: _Sample, readable: bool) -> Tuple[str, Tuple[int, int, int]]:
    if not readable:
        return "the image can't be read", ALERT
    if not sample.has_label:
        return "no label file", ALERT
    text = f"{len(sample.objects)} object{'' if len(sample.objects) == 1 else 's'}"
    if sample.invalid_lines:
        return f"{text}, {sample.invalid_lines} invalid line{'' if sample.invalid_lines == 1 else 's'}", ALERT
    return text, MUTED

def _legend(draw: ImageDraw.ImageDraw, entries: List[Tuple[int, str]], width: int, font) -> List[Tuple[int, int, int, str]]:
    """Places the legend entries in lines. Returns (x, line, class ID, text)."""
    placed, x, line = [], 0, 0
    for class_id, name in entries:
        text = _shorten(draw, name, font, width - 24)
        needed = 22 + _text_size(draw, text, font)[0]
        if x and x + needed > width:
            x, line = 0, line + 1
        placed.append((x, line, class_id, text))
        x += needed + 18
    return placed

def preview_dataset(
    dataset: str,
    output: str,
    count: int = 12,
    split: Optional[str] = None,
    only: Optional[Sequence[str]] = None,
    side_by_side: bool = False,
    columns: int = 4,
    seed: int = 42,
) -> List[str]:
    """
    Writes a contact sheet of a YOLO dataset (its folder or data.yaml) and returns the image paths on it.

    The samples are random, but every class and split appears if there is room. split limits them to train, val or
    test; only names the images to show instead. side_by_side adds the plain image next to each labeled one.
    Raises ValueError if the dataset or the options can't be used.
    """
    yaml_path = os.path.abspath(dataset if os.path.isfile(dataset) else os.path.join(dataset, "data.yaml"))
    if not os.path.isfile(yaml_path) or not yaml_path.lower().endswith((".yaml", ".yml")):
        raise ValueError(f"No YOLO dataset found at {dataset}. Give a folder with data.yaml, or the data.yaml itself.")
    if not output.lower().endswith((".png", ".jpg", ".jpeg")):
        raise ValueError("The output file must end in .png or .jpg.")
    if count < 1 or columns < 1:
        raise ValueError("--count and --columns must be at least 1.")

    report = ValidationReport(dataset=os.path.dirname(yaml_path), kind="yolo")
    names, folders, keypoints = _read_config(yaml_path, report)
    if not names or not folders:
        problem = report.errors[0].detail if report.errors else "it has no names or images"
        raise ValueError(f"Can't use {yaml_path}: {problem}. Run the validate command for details.")
    for issue in report.issues:
        if issue.code == "other_copy":
            logger.warning(f"{yaml_path} uses the images of another folder, not the ones next to it: {issue.detail}")
    if split is not None and split not in folders:
        raise ValueError(f"This dataset has no {split!r} split. It has: {', '.join(folders)}.")

    images: Dict[str, str] = {}  # {path: split}; a file used by two splits is shown once
    for part, paths in folders.items():
        if split in (None, part):
            for path in (image for folder in paths for image in _list_images(folder)):
                images.setdefault(path, part)
    if not images:
        raise ValueError(f"No images found for {split or ', '.join(folders)}. Run the validate command for details.")
    if os.path.abspath(output) in images:
        raise ValueError(f"{output} is an image of the dataset; choose another output file.")

    if only:
        missing = [n for n in only if not any(n in (os.path.basename(p), os.path.splitext(os.path.basename(p))[0]) for p in images)]
        if missing:
            raise ValueError(f"Not in the dataset: {', '.join(missing)}")
        images = {
            path: part for path, part in images.items()
            if os.path.basename(path) in only or os.path.splitext(os.path.basename(path))[0] in only
        }
    samples = [_read_sample(part, path, len(names), keypoints) for path, part in images.items()]
    chosen = samples if only else _choose(samples, count, seed)

    # Draw every picture first; the tallest one sets the height of the rows.
    pictures = []
    for sample in chosen:
        plain = _load(sample.path)
        labeled = _draw_labels(plain, sample, names, keypoints) if plain else None
        pictures.append(([plain, labeled] if side_by_side else [labeled], _status(sample, plain is not None)))
    row_height = max([p.size[1] for shown, _ in pictures for p in shown if p] or [PICTURE_SIZE // 2])

    per_sample = 2 if side_by_side else 1
    columns = min(max(1, columns // per_sample), len(chosen))
    cell_width = per_sample * PICTURE_SIZE + (per_sample - 1) * 4
    width = columns * cell_width + (columns + 1) * GAP
    title_font, font, small = _font(18), _font(14), _font(12)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    shown_classes = sorted({class_id for sample in chosen for class_id, _ in sample.objects})
    legend = _legend(measure, [(c, names[c]) for c in shown_classes], width - 2 * GAP, font)
    legend_height = (legend[-1][1] + 1) * 24 if legend else 0
    header = GAP + 30 + legend_height + 4
    rows = (len(chosen) + columns - 1) // columns
    sheet = Image.new("RGB", (width, header + rows * (row_height + CAPTION_HEIGHT + GAP)), BACKGROUND)
    draw = ImageDraw.Draw(sheet)

    title = f"{os.path.basename(report.dataset)}: {len(chosen)} of {len(samples)} images"
    draw.text((GAP, GAP), _shorten(draw, title, title_font, width - 2 * GAP), font=title_font, fill=TEXT)
    for x, line, class_id, text in legend:
        top = GAP + 32 + line * 24
        draw.rectangle([GAP + x, top + 2, GAP + x + 14, top + 16], fill=_color(class_id))
        draw.text((GAP + x + 20, top), text, font=font, fill=TEXT)

    for i, (sample, (shown, (status, status_color))) in enumerate(zip(chosen, pictures)):
        left = GAP + i % columns * (cell_width + GAP)
        top = header + i // columns * (row_height + CAPTION_HEIGHT + GAP)
        for j, picture in enumerate(shown):
            x = left + j * (PICTURE_SIZE + 4)
            draw.rectangle([x, top, x + PICTURE_SIZE - 1, top + row_height - 1], fill=PANEL)
            if picture:
                sheet.paste(picture, (x + (PICTURE_SIZE - picture.size[0]) // 2, top + (row_height - picture.size[1]) // 2))
        caption = f"{sample.split}: {os.path.basename(sample.path)}"
        draw.text((left, top + row_height + 4), _shorten(draw, caption, font, cell_width), font=font, fill=TEXT)
        draw.text((left, top + row_height + 23), status, font=small, fill=status_color)

    ensure_dir(os.path.dirname(os.path.abspath(output)))
    sheet.save(output)
    return [sample.path for sample in chosen]
