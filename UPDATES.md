# Segment Toolkit — Update Checklist

A tracked list of updates for **segment-toolkit** (current version: `2.3.0`).
Items are ordered by impact for new users and package adoption.

## Already shipped

### v1.1.0
- [x] Standard and rotated minimum-area bounding box conversion
- [x] Dataset train/test splitting with `data.yaml` generation
- [x] Bounding-box and binary-mask overlay visualizers
- [x] ISIC CSV/JSON ground-truth class mapping

### v1.2.0
- [x] YOLO polygon segmentation support (`MaskToPolygonConverter`, `PolygonToMaskConverter`)
- [x] Transform pipeline (`Compose`, `Resize`, `Normalize`)
- [x] Mask validation metrics (`compute_iou`, `compute_dice`)
- [x] Typer-based CLI with detailed missing-argument diagnostics
- [x] Packaging migrated to `pyproject.toml` + `src/` layout
- [x] CI: pytest on Python 3.8-3.12 + PyPI trusted publishing on `v*` tags

## High-value updates

- [x] **1. Fix `requirements.txt`**
  - Added missing `typer[all]>=0.9.0` dependency so local installs match `pyproject.toml`.
- [x] **2. Remove import-time auto-install**
  - Removed `_ensure_dependencies()` / `subprocess` `pip install` side effect from `segment_toolkit/__init__.py`.
  - Dependencies are now handled by `pip` via `pyproject.toml` / `requirements.txt`.
- [x] **3. True multi-object bounding boxes**
  - `MaskToYoloConverter.convert_single` now writes one YOLO label line per external contour (ordered largest to smallest).
  - Added reusable `get_contours` helper in `utils/helpers.py`; `get_largest_contour` reuses it.
- [x] **4. Real YOLO-OBB support**
  - `--rotated` now writes YOLO OBB 8-point format: `<class_id> x1 y1 x2 y2 x3 y3 x4 y4` with normalized corners.
  - Added `calculate_obb_corners` and `normalize_polygon_points` helpers (exported from `segment_toolkit`).
  - `YoloToMaskConverter` now reads and visualizes OBB/polygon lines in addition to standard boxes.

## Follow-up updates

- [x] **5. Polygon simplification**
  - Added `epsilon` parameter to `MaskToPolygonConverter` and `cv2.approxPolyDP` contour simplification (0 disables).
  - Added CLI aliases `--epsilon` / `--simplify` to `mask-to-polygon`.
  - Degenerate simplified contours with fewer than 3 points are skipped.
  - Added test confirming reduced point count and preserved reconstructed shape.
- [x] **6. Multi-class ground truth for polygons**
  - Moved shared CSV/JSON ground truth parsing to `utils/ground_truth.py` (`load_ground_truth`, `resolve_class_id`).
  - Added `ground_truth` option to `MaskToPolygonConverter.convert_dataset` and CLI `mask-to-polygon` (`--ground-truth`).
  - `MaskToYoloConverter` now delegates to the same shared ground truth utilities.
  - Added CSV and JSON batch polygon mapping tests.
- [x] **7. Deduplicate `split_dataset`**
  - Moved the duplicated split logic into `utils/dataset.py`; both converters and the CLI use it.
  - `data.yaml` gets an absolute `path:` and real class names from `--names` or `--ground-truth` (v2.1.2).
- [ ] **8. More annotation formats**
  - Add import/export for COCO JSON, Pascal VOC XML, and LabelMe JSON.
- [ ] **9. Expand test coverage**
  - Add tests for batch dataset mode, splitting, CLI commands, JSON/CSV ground truth, multi-class colored masks, error paths.
- [x] **10. Optimize batch mask matching** (v2.1.3)
  - Cache mask directory listings instead of rescanning per image.
- [ ] **11. Improve docs and examples**
  - Add `classes.json` sample, quickstart notebook, API reference for metrics/transforms, and PyPI keywords/badges.
