# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.1.1] - 2026-12-20

### Added
- Demo GIF (`assets/demo.gif`) at the top of the README: one ISIC mask turned into a YOLO box, a YOLO-OBB box and a YOLO polygon by the toolkit itself.
- README badges: PyPI version, downloads, CI tests, Python versions, license.
- PyPI `keywords` and Python 3.9–3.12 classifiers in `pyproject.toml`.

### Fixed
- README images and the LICENSE link now use full URLs, so they also show on the PyPI page.
- Added the missing `assets/mock_reconstructed_mask.png` used by the README.

### Changed
- Clearer one-line package description.

---

## [2.1.0] - 2026-12-20

### Added
- Polygon simplification via `cv2.approxPolyDP` (`MaskToPolygonConverter(..., epsilon=...)`, CLI `--epsilon` / `--simplify`).
- Ground truth CSV/JSON class mapping for polygon batch conversion (`ground_truth` option and CLI `--ground-truth`).
- Shared `load_ground_truth` and `resolve_class_id` utilities in `utils/ground_truth.py`.

---

## [2.0.0] - 2026-12-20

### Added
- Multi-object mask-to-YOLO bounding box conversion: one label line per external contour (ordered largest to smallest).
- Real YOLO-OBB output for `--rotated` mode (`<class_id> x1 y1 x2 y2 x3 y3 x4 y4` normalized corners).
- `get_contours`, `calculate_obb_corners`, and `normalize_polygon_points` helpers.
- `YoloToMaskConverter` support for reading and visualizing OBB/polygon label lines.

### Fixed
- Added missing `typer[all]` dependency to `requirements.txt`.
- Removed import-time auto `pip install` side effect from `segment_toolkit/__init__.py`.

---

## [1.2.0] - 2026-06-11

### Added
- **YOLO Polygon Segmentation Support**: 
  - Added `MaskToPolygonConverter` for extracting polygon outlines from binary and multi-class RGB masks.
  - Added `PolygonToMaskConverter` for reconstructing binary/colored masks from YOLO polygon labels.
  - Robust handling of mixed label formats (can read both standard bounding boxes and polygons in label files).
  - Visualization support for polygons (`visualize-polygon` command and overlay method).
- **Transform Pipeline**:
  - Implemented pipeline-first `Compose` design pattern.
  - Added `Resize` and `Normalize` transforms.
- **Metrics utility**:
  - Added mask validation metrics (`compute_iou` and `compute_dice`).
- **Modern CLI**:
  - Rewrote command line interface using `typer` for clean, colorized interface options.

### Changed
- **Packaging Structure Restructuring**:
  - Migrated codebase to standard `/src` layout (`src/segment_toolkit/`).
  - Switched packaging system from `setup.py` to `pyproject.toml`.
  - Moved original conversion functions from monolithic `source.py` to separate module files under `core/`.
  - Moved validation scripts to the `scripts/` folder.
  - Moved unit and integration tests into the `tests/` folder.

---

## [1.1.0] - 2026-06-10

### Added
- Standard and rotated minimum-area bounding box conversions.
- Dataset train/test splitting functionality.
- Automatic missing package installer on load.
- Overlay visualizers for bounding box and binary masks.
- Support for ISIC ground-truth CSV/JSON class mapping schemas.
