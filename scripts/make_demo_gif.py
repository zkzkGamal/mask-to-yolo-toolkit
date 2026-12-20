"""
Rebuilds assets/demo.gif, the demo at the top of the README.

Runs the real converters on one ISIC sample (class taken from files/GroundTruth.csv), then joins
the outputs into a short GIF: image, mask, YOLO box, YOLO-OBB box, YOLO polygon.

Usage (from the repository root): python scripts/make_demo_gif.py
"""
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from segment_toolkit import (
    MaskToPolygonConverter,
    MaskToYoloConverter,
    PolygonToMaskConverter,
    YoloToMaskConverter,
    load_class_names,
    load_ground_truth,
    resolve_class_id,
)

REPO = Path(__file__).resolve().parent.parent
NAME = "ISIC_0024310"  # a melanoma (MEL) in files/GroundTruth.csv
IMAGE = REPO / "files" / "images" / f"{NAME}.jpg"
MASK = REPO / "files" / "mask" / f"{NAME}_segmentation.png"
GROUND_TRUTH = REPO / "files" / "GroundTruth.csv"
OUTPUT = REPO / "assets" / "demo.gif"

SIZE, BAR = 480, 56
BG, WHITE, YELLOW = (24, 24, 27), (255, 255, 255), (250, 204, 21)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

# A GIF frame has 256 colors. Give the photo 233 of them and keep the rest for the caption bar
# (background, plus 11 blend steps to white and to yellow), so the text keeps its colors.
BAR_COLORS = list(BG)
for fg in (WHITE, YELLOW):
    for step in range(1, 12):
        a = step / 11
        BAR_COLORS += [round(BG[i] * (1 - a) + fg[i] * a) for i in range(3)]

def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)  # Pillow 10.1+
        except TypeError:
            return ImageFont.load_default()

TITLE, CMD = font(22), font(15)

def frame(path, title, cmd):
    """
    One GIF frame: the picture under a caption bar with a title and a command.
    """
    pic = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    canvas = Image.new("RGB", (SIZE, SIZE + BAR), BG)
    canvas.paste(pic, (0, BAR))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 6), title, font=TITLE, fill=WHITE)
    draw.text((12, 33), cmd, font=CMD, fill=YELLOW)

    palette = Image.new("P", (1, 1))
    palette.putpalette(pic.quantize(colors=233).getpalette()[: 233 * 3] + BAR_COLORS)
    return canvas.quantize(palette=palette, dither=Image.Dither.NONE)

def main():
    class_id = resolve_class_id(NAME, load_ground_truth(str(GROUND_TRUTH)))
    class_name = load_class_names(str(GROUND_TRUTH))[class_id]

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        box_txt, obb_txt, poly_txt = out / "box.txt", out / "obb.txt", out / "poly.txt"
        image, mask = str(IMAGE), str(MASK)

        # Run the toolkit itself, so the GIF shows its real output.
        assert MaskToYoloConverter().convert_single(image, mask, str(box_txt), class_id)
        assert MaskToYoloConverter(bbox_type="rotated").convert_single(image, mask, str(obb_txt), class_id)
        assert MaskToPolygonConverter(epsilon=2.0).convert_single(image, mask, str(poly_txt), class_id)

        viz = YoloToMaskConverter()
        assert viz.visualize_label(image, str(box_txt), str(out / "box.png"))
        assert viz.visualize_label(image, str(obb_txt), str(out / "obb.png"))
        assert PolygonToMaskConverter().visualize_polygon(image, str(poly_txt), str(out / "poly.png"))

        frames = [
            frame(IMAGE, "1. Your image", f"{NAME}.jpg ({class_name})"),
            frame(MASK, "2. Your mask", f"{NAME}_segmentation.png"),
            frame(out / "box.png", "3. YOLO bounding box", "segment-toolkit mask-to-yolo"),
            frame(out / "obb.png", "4. YOLO-OBB rotated box", "segment-toolkit mask-to-yolo --rotated"),
            frame(out / "poly.png", "5. YOLO polygon", "segment-toolkit mask-to-polygon --epsilon 2"),
        ]

    frames[0].save(
        OUTPUT,
        save_all=True,
        append_images=frames[1:],
        duration=[1400, 1400, 1800, 1800, 2600],
        loop=0,
        optimize=True,
    )
    print(f"Wrote {OUTPUT.relative_to(REPO)}: {OUTPUT.stat().st_size // 1024} KB, class {class_id} ({class_name})")

if __name__ == "__main__":
    main()
