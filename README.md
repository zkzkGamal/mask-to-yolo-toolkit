# Segment Toolkit

**Convert segmentation masks to YOLO labels: bounding boxes, OBB and polygons, both directions.**

[![PyPI version](https://img.shields.io/pypi/v/segment-toolkit)](https://pypi.org/project/segment-toolkit/)
[![Downloads](https://static.pepy.tech/badge/segment-toolkit)](https://pepy.tech/project/segment-toolkit)
[![Tests](https://github.com/zkzkGamal/segment-toolkit/actions/workflows/test.yml/badge.svg)](https://github.com/zkzkGamal/segment-toolkit/actions/workflows/test.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/segment-toolkit)](https://pypi.org/project/segment-toolkit/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/zkzkGamal/segment-toolkit/blob/main/LICENSE)

![Demo: one ISIC mask turned into a YOLO box, a YOLO-OBB box and a YOLO polygon](https://raw.githubusercontent.com/zkzkGamal/segment-toolkit/main/assets/demo.gif)

**Watch it work (3 min):** masks to boxes, rotated boxes and polygons, then a YOLO model trained on the result. Short on time? Here is the [33-second version](https://www.youtube.com/shorts/6JJMUwyWbqY).

<a href="https://youtu.be/P0uAtsPkEIQ"><img src="https://img.youtube.com/vi/P0uAtsPkEIQ/maxresdefault.jpg" alt="Video: segmentation masks to YOLO labels in one command" width="480"></a>

A modern, robust, and premium Python package designed to bridge the gap between pixel-level binary/colored segmentation masks and YOLO labels. It provides a bidirectional pipeline for both standard **Bounding Boxes** (YOLO object detection) and **Polygon Coordinates** (YOLO instance segmentation format). 

Equipped with a flexible image-mask transform pipeline, exception handling, extensive logging, a CLI, and a clean Python API.

---

## Features

- **Bidirectional Conversions**:
  - **Bounding Boxes**: Convert binary masks with one or multiple objects to YOLO format labels (supports standard axis-aligned boxes and real YOLO-OBB 8-point rotated boxes) and vice versa.
  - **Polygon Segmentation**: Convert binary or multi-class color-coded masks to YOLO instance segmentation polygon coordinates with optional contour simplification (`cv2.approxPolyDP`) and vice versa.
- **Transform Pipeline (`Compose`, `Resize`, `Normalize`)**: Jointly apply spatial and pixel transforms (like resizing and normalizations) on both images and masks.
- **Segmentation Metrics**: Evaluate mask overlap with built-in `compute_iou` and `compute_dice` utilities.
- **Robust Exception Handling**: Prevents crashes on corrupted, missing, or empty files.
- **Dynamic Dataset Matching**: Parse Ground Truth CSV or JSON files (supports multiple indicator formats) to automatically map filenames to diagnostic class IDs (e.g. standard ISIC classes) for both bounding box and polygon datasets.
- **Polygon Simplification**: Reduce oversized polygon labels by simplifying contours with `cv2.approxPolyDP` while preserving shape.
- **YOLO Dataset Splitting**: Automatically partitions images and label files into standard `train` and `test` structures and generates the `data.yaml` configuration file.
- **Visualization Overlays**: 
  - Overlay bounding boxes onto source images.
  - Blend masks onto source images.
  - Render colored segmentation polygons with class tags onto source images.
- **Dual Interface**: Use as a command-line application (`segment-toolkit`) or import as a Python library (`import segment_toolkit`).

---

## Installation

### 1. Standard Installation (via PyPI)
```bash
pip install segment-toolkit
```

### 2. Local Development Installation
```bash
# Clone the repository
git clone https://github.com/zkzkGamal/segment-toolkit.git
cd segment-toolkit

# Install in editable mode
pip install -e .
```

---

## Command Line Interface (CLI)

The package installs a console script called `segment-toolkit`.

### Convert a Whole Dataset in One Command
`convert` finds the images and their masks, writes the labels, splits the images and writes `data.yaml`:
```bash
segment-toolkit convert --input my_dataset --output yolo_dataset --names lesion
yolo segment train data=yolo_dataset/data.yaml model=yolo11n-seg.pt
```
`my_dataset` holds `images/` and `masks/`, or `train/`, `val/` and `test/` folders that each hold both (that split is kept). For other folder names use `--images` and `--masks`.

Say what the classes are, depending on your masks:

| Masks | Options |
|---|---|
| Black and white, one class | `--names lesion` |
| Black and white, one class per image | `--ground-truth classes.csv` |
| Colored, one color per class | `--classes classes.json` |
| Indexed (pixel value 1, 2, 3 = class) | `--indexed --names "cat,dog,bird"` |

`classes.json` lists each color (red, green, blue) and its class. A color named `null` is ignored, such as the border in Pascal VOC masks:
```json
[[[255, 0, 0], "cat"], [[0, 0, 255], "dog"], [[224, 224, 192], null]]
```

*Options:*
- `--format seg|box|obb`: Polygons (default), boxes or rotated boxes.
- `--split 70,20,10`: Train, val and test percentages (this is the default). `--split 80,20` makes no test part.
- `--epsilon 1.0`: Polygon simplification in mask pixels (0 keeps every point).
- `--min-area AREA`: Drop objects of this many mask pixels or fewer.

It ends with a summary of converted, skipped and failed images, and why. Images whose mask is empty are kept as background images. Objects of the same class that touch each other in a mask become one object. Unclear input stops with an error instead of a guess, and an output folder that is not empty is refused.

In Python:
```python
from segment_toolkit import build_yolo_dataset

result = build_yolo_dataset("yolo_dataset", input_dir="my_dataset", names=["lesion"])
print(result.converted, result.skipped, result.failed)
```

---

### Check a Dataset Before Training
`validate` finds problems that Ultralytics skips over during training, such as an image dropped because of one bad label line:
```bash
# A YOLO dataset from any tool: its folder or its data.yaml
segment-toolkit validate yolo_dataset

# A folder of images and masks: a dry run of convert, with the same class options
segment-toolkit validate my_dataset --names lesion
```
- **Errors** make training fail or lose data: invalid label lines, damaged images, boxes mixed with polygons, a broken `data.yaml`.
- **Warnings** are probably mistakes: missing label files, the same image in train and val, duplicate objects, classes without training images, very few validation images, unbalanced classes, a copied dataset whose `data.yaml` still points to the original.

It exits with code 1 if there are errors, so it can guard a training script or CI. `--strict` fails on warnings too, and `--json report.json` saves every finding. In Python: `validate_dataset("yolo_dataset").ok`.

It reads boxes, rotated boxes, polygons and keypoints (`kpt_shape` in `data.yaml`).

### See Your Labels in One Picture
`preview` draws a contact sheet: random images of a YOLO dataset with their labels on top, so you can see at a glance if a conversion worked:
```bash
segment-toolkit preview yolo_dataset --output sheet.png
```
Every class and split appears if there is room. The caption under each image gives its split, its number of objects, and any missing label file or invalid line.

- `--count 24`: Number of images (default 12). `--columns` sets how many fit in a row.
- `--side-by-side`: Put the plain image next to each labeled one.
- `--split val`: Show only one split.
- `--only img_01,img_07`: Show these images, for example ones that `validate` reported.
- `--seed 7`: Pick other images. The same seed always gives the same sheet.

If you see tiny extra objects, such as slivers at the image edge, convert again with `--min-area`.

---

### 1. Bounding Box Conversions

#### Convert Masks to YOLO Bounding Boxes
```bash
# Single File
segment-toolkit mask-to-yolo \
  --image images/sample.jpg \
  --mask masks/sample.png \
  --output-txt labels/sample.txt \
  --class-id 4

# Batch Directory
segment-toolkit mask-to-yolo \
  --image-dir images/ \
  --mask-dir masks/ \
  --output-dir labels/ \
  --ground-truth GroundTruth.csv
```
*Options:*
- Standard mode writes one YOLO label line per external contour, ordered from largest to smallest (supports multi-object masks).
- `--rotated`: Use rotated minimum area rectangles (`cv2.minAreaRect`) written as YOLO-OBB 8-point corner coordinates (`<class_id> x1 y1 x2 y2 x3 y3 x4 y4`) instead of standard axis-aligned boxes.
- `--ground-truth PATH`: CSV/JSON ground truth metadata for automatic class ID mapping in batch mode.
- `--resize-width WIDTH` / `--resize-height HEIGHT`: Set target size for resizing (default: 640 640).

*Masks:*
- A mask must be named like its image, or with a `_mask`, `_masks`, `_seg`, `_segmentation`, `_label`, `_labels` or `_gt` ending (`cat.jpg` and `cat_mask.png`).
- A mask must have the same proportions as its image, and be black and white (0 and 255). Indexed masks (pixel values 1, 2, 3, ...) give an error here; use `convert --indexed`.

#### Convert YOLO Bounding Boxes to Masks
Supports standard 5-field YOLO bounding boxes as well as YOLO-OBB / polygon lines.
```bash
# Single File
segment-toolkit yolo-to-mask \
  --label labels/sample.txt \
  --output-mask reconstructed/sample.png

# Batch Directory
segment-toolkit yolo-to-mask \
  --label-dir labels/ \
  --output-dir reconstructed/
```

#### Visualize Bounding Boxes
```bash
segment-toolkit visualize \
  --image images/sample.jpg \
  --label labels/sample.txt \
  --output visualization.png
```
Previews keep the image's proportions and fit inside 640x640; change that with `--resize-width` and `--resize-height`.

---

### 2. Polygon Segmentation Conversions

#### Convert Masks to YOLO Polygon Labels
Supports standard black-and-white masks or multi-class colored masks (requires passing a `--classes` JSON config mapping colors to class names).
```bash
# Single binary mask
segment-toolkit mask-to-polygon \
  --image images/sample.jpg \
  --mask masks/sample.png \
  --output-txt labels/sample.txt \
  --class-id 1

# Batch directory of multi-class colored masks
segment-toolkit mask-to-polygon \
  --image-dir images/ \
  --mask-dir masks/ \
  --output-dir labels/ \
  --classes classes.json

# Batch directory with ground truth mapping and polygon simplification
segment-toolkit mask-to-polygon \
  --image-dir images/ \
  --mask-dir masks/ \
  --output-dir labels/ \
  --ground-truth GroundTruth.csv \
  --epsilon 3.0
```
*Options:*
- `--epsilon EPSILON` / `--simplify EPSILON`: Simplify polygon contours with `cv2.approxPolyDP` using this pixel tolerance (0 disables simplification).
- `--min-area AREA`: Drop objects of this many square pixels or fewer, measured after resizing (default 0 keeps all).
- `--ground-truth PATH`: CSV/JSON ground truth metadata for automatic class ID mapping in batch mode. Images missing from it are skipped with a warning.
- Holes in an object are filled, with a warning, because a YOLO polygon is a single outline.
- `--classes PATH`: JSON class/color configuration for multi-class color-coded masks.

#### Convert YOLO Polygons back to Masks
```bash
# Single file (creates color mask if classes.json is provided)
segment-toolkit polygon-to-mask \
  --label labels/sample.txt \
  --output-mask reconstructed/sample.png \
  --classes classes.json

# Batch directory
segment-toolkit polygon-to-mask \
  --label-dir labels/ \
  --output-dir reconstructed/
```

#### Visualize Polygon Segmentation
```bash
segment-toolkit visualize-polygon \
  --image images/sample.jpg \
  --label labels/sample.txt \
  --output polygon_overlay.png \
  --classes classes.json
```

---

### 3. Dataset Utilities

#### Split Dataset
Partitions image-label pairs into YOLO-compliant subfolders (`train/`, `test/`) and generates `data.yaml`:
```bash
segment-toolkit split \
  --images images/ \
  --labels labels/ \
  --output dataset/ \
  --ratio 0.8 \
  --ground-truth GroundTruth.csv
```
*Options:*
- `--ground-truth PATH`: CSV/JSON ground truth metadata; its class columns become the `data.yaml` names (ISIC columns give `AKIEC, BCC, BKL, DF, MEL, NV, VASC`).
- `--names "cat,dog"`: class names in class ID order. Wins over `--ground-truth`.
- Without either, names are `class_0`, `class_1`, ... If a label uses a class ID the names don't cover, `split` stops with an error before writing anything.

`data.yaml` includes an absolute `path:` to the dataset, so Ultralytics finds the images whatever folder you train from:
```bash
yolo segment train data=dataset/data.yaml model=yolo11n-seg.pt epochs=50 imgsz=640
```

---

## Train a Model: HAM10000 Notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zkzkGamal/segment-toolkit/blob/main/notebooks/train_ham10000_yolo.ipynb)

[`notebooks/train_ham10000_yolo.ipynb`](https://github.com/zkzkGamal/segment-toolkit/blob/main/notebooks/train_ham10000_yolo.ipynb) runs the whole pipeline on a free Colab or Kaggle GPU: it downloads the HAM10000 skin lesion images, masks and labels, picks a class-balanced subset, converts the masks to YOLO polygons with `--ground-truth`, splits the dataset, trains a YOLO11 segmentation model, and saves the weights.

The HAM10000 data is CC BY-NC 4.0: non-commercial use only, with credit to its authors (listed in the notebook).

---

## Validation Overlays

To verify the pipeline, check out the visualization overlays generated by running the test suite under the `scripts/` folder:

### Bounding Box Overlay (ISIC Skin Lesion)
![ISIC Bounding Box Validation Overlay](https://raw.githubusercontent.com/zkzkGamal/segment-toolkit/main/assets/scratch_val_isic_vis.png)

### Bounding Box Overlay (Plant Disease)
![Plant Leaf Bounding Box Validation Overlay](https://raw.githubusercontent.com/zkzkGamal/segment-toolkit/main/assets/scratch_val_plant_vis.png)

### Polygon Segmentation Overlay (ISIC Skin Lesion)
![Polygon Segmentation Validation Overlay](https://raw.githubusercontent.com/zkzkGamal/segment-toolkit/main/assets/val_polygon_vis.png)

### Reconstructed Mask Overlay (Multi-class Color Mask)
![Multi-class Colored Mask Reconstruction](https://raw.githubusercontent.com/zkzkGamal/segment-toolkit/main/assets/mock_reconstructed_mask.png)

---

## Python API

Programmatically build custom preprocessing and conversion pipelines:

```python
from segment_toolkit import MaskToYoloConverter, YoloToMaskConverter
from segment_toolkit import MaskToPolygonConverter, PolygonToMaskConverter
from segment_toolkit.transforms import Compose, Resize, Normalize

# 1. Image & Mask Joint Transforms Pipeline
transform_pipeline = Compose([
    Resize((640, 640)),
    Normalize()
])

# 2. Bounding Box Converter (multi-object; rotated writes YOLO-OBB 8-point corners)
bbox_converter = MaskToYoloConverter(target_size=(640, 640), bbox_type="rotated")
bbox_converter.convert_single(
    image_path="images/sample.jpg",
    mask_path="masks/sample.png",
    output_txt_path="labels/sample.txt",
    class_id=0
)

# 3. Multi-class Colored Mask to Polygon Converter with simplification
classes = [
    ((255, 0, 0), "lesion_red"),
    ((0, 255, 0), "lesion_green")
]
poly_converter = MaskToPolygonConverter(target_size=(640, 640), epsilon=2.0)
poly_converter.convert_single(
    image_path="images/sample.jpg",
    mask_path="masks/sample_colored.png",
    output_txt_path="labels/sample_poly.txt",
    classes=classes
)

# 4. Batch Polygon Conversion with Ground Truth Class Mapping
poly_batch_converter = MaskToPolygonConverter(target_size=(640, 640), epsilon=3.0)
poly_batch_converter.convert_dataset(
    images_dir="images/",
    masks_dir="masks/",
    output_labels_dir="labels/",
    ground_truth="GroundTruth.csv"
)
```

---

## Classes Configuration JSON Format
To feed multi-class color configurations to CLI commands using `--classes`, prepare a JSON file listing color lists and class names:
```json
[
  [[255, 0, 0], "lesion_red"],
  [[0, 255, 0], "lesion_green"]
]
```

## Ground Truth Metadata Formats (CSV / JSON)
Ground truth files used with `--ground-truth` can be CSV files with one-hot indicator columns or JSON dictionaries/lists.

```csv
image,MEL,NV,BCC
ISIC_0024306,0.0,1.0,0.0
ISIC_0024307,1.0,0.0,0.0
```

```json
{
  "ISIC_0024306": {"MEL": 0, "NV": 1, "BCC": 0},
  "ISIC_0024307": {"MEL": 1, "NV": 0, "BCC": 0}
}
```

Built-in ISIC mapping: `AKIEC=0, BCC=1, BKL=2, DF=3, MEL=4, NV=5, VASC=6`.
Custom columns are assigned sequential class IDs when the ISIC names are not present.

---

## Testing
Run the unit tests and validation pipelines locally:

```bash
python -m pytest -q tests
python scripts/validate_toolkit.py
python scripts/validate_polygon.py
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/zkzkGamal/segment-toolkit/blob/main/LICENSE) file for details.

---

## Author

**Zakria Gamal**
- Computer Vision and AI Engineer
- LinkedIn: [Zakria Gamal](https://www.linkedin.com/in/zkaria-gamal-82b486267/)
