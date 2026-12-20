"""
This module contains unit tests for MaskToPolygonConverter and PolygonToMaskConverter, validating correct point scaling and reconstruction.
"""
import os
import tempfile
import json
import numpy as np
import cv2
from segment_toolkit import MaskToPolygonConverter, PolygonToMaskConverter

def _create_batch_fixtures(tmpdir):
    """
    Creates a mini image/mask dataset for polygon batch conversion tests.
    """
    images_dir = os.path.join(tmpdir, "images")
    masks_dir = os.path.join(tmpdir, "masks")
    labels_dir = os.path.join(tmpdir, "labels")
    os.makedirs(images_dir)
    os.makedirs(masks_dir)

    for base_name in ["mock_mel", "mock_nv"]:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(images_dir, f"{base_name}.jpg"), img)
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 255
        cv2.imwrite(os.path.join(masks_dir, f"{base_name}.png"), mask)

    return images_dir, masks_dir, labels_dir

def _first_class_id(label_path):
    with open(label_path, "r", encoding="utf-8") as f:
        return int(f.read().strip().split()[0])

def test_polygon_conversions():
    """
    Test polygon mask-to-polygon and polygon-to-mask conversions.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "img.jpg")
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(img_path, img)

        mask_path = os.path.join(tmpdir, "mask.png")
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 255
        cv2.imwrite(mask_path, mask)

        # 1. Mask to Polygon
        out_lbl = os.path.join(tmpdir, "label.txt")
        m2p = MaskToPolygonConverter(target_size=(100, 100))
        success = m2p.convert_single(img_path, mask_path, out_lbl, class_id=2)
        assert success
        assert os.path.exists(out_lbl)

        # 2. Check content
        with open(out_lbl, "r") as f:
            content = f.read().strip()
            parts = content.split()
            assert parts[0] == "2"
            assert len(parts) >= 7

        # 3. Polygon to Mask
        out_mask = os.path.join(tmpdir, "reconstructed.png")
        p2m = PolygonToMaskConverter(target_size=(100, 100))
        success = p2m.convert_single(out_lbl, out_mask)
        assert success
        assert os.path.exists(out_mask)

        reconstructed = cv2.imread(out_mask, cv2.IMREAD_GRAYSCALE)
        assert reconstructed[50, 50] == 255
        assert reconstructed[5, 5] == 0


def test_polygon_simplification():
    """
    Test that polygon simplification reduces point count while preserving shape.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "img.jpg")
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imwrite(img_path, img)

        # Curved mask with many contour points
        mask_path = os.path.join(tmpdir, "mask.png")
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 40, 255, thickness=-1)
        cv2.imwrite(mask_path, mask)

        full_lbl = os.path.join(tmpdir, "full_label.txt")
        m2p_full = MaskToPolygonConverter(target_size=(100, 100))
        assert m2p_full.convert_single(img_path, mask_path, full_lbl, class_id=1)
        with open(full_lbl, "r", encoding="utf-8") as f:
            full_parts = f.read().strip().split()
        full_points = (len(full_parts) - 1) // 2

        simplified_lbl = os.path.join(tmpdir, "simplified_label.txt")
        m2p_simple = MaskToPolygonConverter(target_size=(100, 100), epsilon=5.0)
        assert m2p_simple.convert_single(img_path, mask_path, simplified_lbl, class_id=1)
        with open(simplified_lbl, "r", encoding="utf-8") as f:
            simplified_parts = f.read().strip().split()
        simplified_points = (len(simplified_parts) - 1) // 2

        assert int(simplified_parts[0]) == 1
        assert simplified_points >= 3
        assert simplified_points < full_points

        # Simplified polygon still reconstructs the main region
        out_mask = os.path.join(tmpdir, "reconstructed_simplified.png")
        p2m = PolygonToMaskConverter(target_size=(100, 100))
        assert p2m.convert_single(simplified_lbl, out_mask)
        reconstructed = cv2.imread(out_mask, cv2.IMREAD_GRAYSCALE)
        assert reconstructed[50, 50] == 255
        assert reconstructed[5, 5] == 0


def test_polygon_dataset_ground_truth_csv():
    """
    Test ground truth CSV class mapping during polygon batch conversion.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, masks_dir, labels_dir = _create_batch_fixtures(tmpdir)
        gt_path = os.path.join(tmpdir, "GroundTruth.csv")
        with open(gt_path, "w", encoding="utf-8") as f:
            f.write("image,MEL,NV\nmock_mel,1.0,0.0\nmock_nv,0.0,1.0\n")

        converter = MaskToPolygonConverter(target_size=(100, 100))
        count = converter.convert_dataset(
            images_dir, masks_dir, labels_dir, ground_truth=gt_path
        )
        assert count == 2
        assert _first_class_id(os.path.join(labels_dir, "mock_mel.txt")) == 4  # MEL
        assert _first_class_id(os.path.join(labels_dir, "mock_nv.txt")) == 5  # NV


def test_polygon_dataset_ground_truth_json():
    """
    Test ground truth JSON class mapping during polygon batch conversion.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        images_dir, masks_dir, labels_dir = _create_batch_fixtures(tmpdir)
        gt_path = os.path.join(tmpdir, "GroundTruth.json")
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mock_mel": {"MEL": 1, "NV": 0},
                    "mock_nv": {"MEL": 0, "NV": 1},
                },
                f,
            )

        converter = MaskToPolygonConverter(target_size=(100, 100))
        count = converter.convert_dataset(
            images_dir, masks_dir, labels_dir, ground_truth=gt_path
        )
        assert count == 2
        assert _first_class_id(os.path.join(labels_dir, "mock_mel.txt")) == 4  # MEL
        assert _first_class_id(os.path.join(labels_dir, "mock_nv.txt")) == 5  # NV
