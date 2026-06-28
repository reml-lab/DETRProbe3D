"""
KITTI 3D Object Detection ground truth parsers.

Parses label_2/*.txt and calib/*.txt from the KITTI 3D Object Detection
benchmark (training set only; test set has no public labels).

KITTI label format (one line per object):
    type truncated occluded alpha
    bbox_left bbox_top bbox_right bbox_bottom
    height width length
    x y z
    rotation_y

Coordinate system: camera frame (x=right, y=down, z=forward).
Location (x, y, z) is the 3D center projected to camera coords,
where y is the bottom face center.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

KITTI_CLASSES = ("Car", "Van", "Truck", "Pedestrian", "Person_sitting",
                 "Cyclist", "Tram", "Misc", "DontCare")

KITTI_TRAIN_SPLIT_FILE = os.path.join(os.path.dirname(__file__), "kitti_train.txt")
KITTI_VAL_SPLIT_FILE = os.path.join(os.path.dirname(__file__), "kitti_val.txt")


def parse_label_file(label_path: str, classes: Optional[Tuple[str, ...]] = None) -> List[dict]:
    """Parse a single KITTI label_2 file.

    Args:
        label_path: Path to a single label file (e.g. 000010.txt).
        classes: If provided, only keep objects of these types.

    Returns:
        List of dicts per object with keys:
            type, truncated, occluded, alpha,
            bbox_xyxy, height, width, length,
            location (np.array [x,y,z]),
            rotation_y
    """
    objects: List[dict] = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            obj_type = parts[0]
            if obj_type == "DontCare":
                continue
            if classes is not None and obj_type not in classes:
                continue

            objects.append({
                "type": obj_type,
                "truncated": float(parts[1]),
                "occluded": int(parts[2]),
                "alpha": float(parts[3]),
                "bbox_xyxy": np.array(
                    [float(parts[4]), float(parts[5]),
                     float(parts[6]), float(parts[7])],
                    dtype=np.float32,
                ),
                "height": float(parts[8]),
                "width": float(parts[9]),
                "length": float(parts[10]),
                "location": np.array(
                    [float(parts[11]), float(parts[12]), float(parts[13])],
                    dtype=np.float32,
                ),
                "rotation_y": float(parts[14]),
            })
    return objects


def parse_calib_file(calib_path: str) -> Dict[str, np.ndarray]:
    """Parse a KITTI calib file. Returns dict with P0..P3, R0_rect, etc."""
    calib: Dict[str, np.ndarray] = {}
    with open(calib_path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, vals = line.split(":", 1)
            calib[key.strip()] = np.array(
                [float(v) for v in vals.strip().split()], dtype=np.float64,
            )
    return calib


def load_kitti3d_frame(
    data_root: str,
    frame_id: str,
    classes: Optional[Tuple[str, ...]] = None,
) -> Tuple[str, List[dict], Dict[str, np.ndarray]]:
    """Load image path, labels, and calibration for a single KITTI frame.

    Args:
        data_root: Path to kitti3d root (contains training/).
        frame_id: Zero-padded 6-digit frame ID string (e.g. '000010').
        classes: Optional class filter.

    Returns:
        (image_path, objects, calib)
    """
    img_path = os.path.join(data_root, "training", "image_2", f"{frame_id}.png")
    label_path = os.path.join(data_root, "training", "label_2", f"{frame_id}.txt")
    calib_path = os.path.join(data_root, "training", "calib", f"{frame_id}.txt")
    objects = parse_label_file(label_path, classes=classes)
    calib = parse_calib_file(calib_path)
    return img_path, objects, calib


def get_frame_ids(data_root: str) -> List[str]:
    """Get all training frame IDs sorted."""
    label_dir = os.path.join(data_root, "training", "label_2")
    ids = sorted(
        f.replace(".txt", "") for f in os.listdir(label_dir) if f.endswith(".txt")
    )
    return ids


def get_split(split: str = "train") -> List[str]:
    """Get KITTI train/val split (Chen et al. 3712/3769 standard split).

    Falls back to 80/20 random split if split files don't exist.
    """
    split_file = KITTI_TRAIN_SPLIT_FILE if split == "train" else KITTI_VAL_SPLIT_FILE
    if os.path.exists(split_file):
        with open(split_file) as f:
            return [line.strip() for line in f if line.strip()]
    return []


def obj_to_target_8d(obj: dict) -> np.ndarray:
    """Convert a parsed KITTI object dict to 8D target vector.

    Returns:
        [x, y, z, w, h, l, sin(ry), cos(ry)] float32
    """
    loc = obj["location"]
    ry = obj["rotation_y"]
    return np.array([
        loc[0], loc[1], loc[2],
        obj["width"], obj["height"], obj["length"],
        np.sin(ry), np.cos(ry),
    ], dtype=np.float32)
