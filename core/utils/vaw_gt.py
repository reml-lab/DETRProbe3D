"""
Utilities for loading VAW annotations and Visual Genome image paths.

This module provides:
  - VAW split loading helpers
  - Color attribute vocabulary helpers
  - Visual Genome image path resolution
  - Bounding box conversion utilities
"""

import json
import os
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np


VAW_SPLIT_FILES = {
    "train_part1": "train_part1.json",
    "train_part2": "train_part2.json",
    "val": "val.json",
    "test": "test.json",
}


def load_json(path: str):
    """Load a JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def load_vaw_split(vaw_root: str, split: str) -> List[dict]:
    """Load one VAW split as a list of instance-level annotations."""
    if split not in VAW_SPLIT_FILES:
        raise ValueError(f"Unknown split: {split}. Allowed: {sorted(VAW_SPLIT_FILES)}")
    path = os.path.join(vaw_root, "data", VAW_SPLIT_FILES[split])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing VAW split file: {path}")
    return load_json(path)


def load_color_attribute_set(vaw_root: str) -> Set[str]:
    """Load VAW color attribute vocabulary (normalized lowercase strings)."""
    path = os.path.join(vaw_root, "data", "attribute_types.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing attribute_types.json: {path}")
    data = load_json(path)
    color_attrs = data.get("color", [])
    return {str(a).strip().lower() for a in color_attrs}


def normalize_color_name(name: str) -> str:
    """Normalize a raw attribute name to a canonical color token."""
    x = name.strip().lower().replace("-", " ")
    alias = {
        "grey": "gray",
        "silver color": "silver",
        "golden": "gold",
        "golden brown": "brown",
        "light grey": "light gray",
        "dark grey": "dark gray",
        "reddish": "red",
        "bluish": "blue",
        "green tinted": "green",
        "cream colored": "cream",
        "lime green": "green",
        "navy blue": "blue",
        "bright blue": "blue",
        "bright green": "green",
        "bright red": "red",
        "bright yellow": "yellow",
        "dark blue": "blue",
        "dark brown": "brown",
        "dark gray": "gray",
        "dark green": "green",
        "dark pink": "pink",
        "dark purple": "purple",
        "dark red": "red",
        "light blue": "blue",
        "light brown": "brown",
        "light green": "green",
        "light gray": "gray",
        "light red": "red",
        "light yellow": "yellow",
    }
    return alias.get(x, x)


def choose_primary_color(
    positive_attributes: Iterable[str],
    color_attribute_set: Set[str],
    canonicalize: bool = True,
) -> Optional[str]:
    """Choose one color label from positive attributes.

    Returns None if no color attribute is present.
    """
    candidates: List[str] = []
    for a in positive_attributes:
        raw = str(a).strip().lower()
        if raw in color_attribute_set:
            candidates.append(raw)
    if not candidates:
        return None

    normalized = [
        normalize_color_name(c) if canonicalize else c
        for c in candidates
    ]
    normalized = sorted(normalized)
    return normalized[0]


def xywh_to_xyxy(box_xywh: Iterable[float]) -> np.ndarray:
    """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
    x, y, w, h = [float(v) for v in box_xywh]
    x1 = x
    y1 = y
    x2 = x + max(0.0, w)
    y2 = y + max(0.0, h)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def resolve_vg_image_path(vg_root: str, image_id: str) -> Optional[str]:
    """Resolve a Visual Genome image path from an image id string."""
    fname = f"{image_id}.jpg"
    p1 = os.path.join(vg_root, "VG_100K", fname)
    p2 = os.path.join(vg_root, "VG_100K_2", fname)
    if os.path.exists(p1):
        return p1
    if os.path.exists(p2):
        return p2
    return None


def build_image_to_split_map(vaw_root: str, splits: List[str]) -> Dict[str, str]:
    """Build a mapping image_id -> split name."""
    out: Dict[str, str] = {}
    for split in splits:
        items = load_vaw_split(vaw_root, split)
        for item in items:
            img_id = str(item["image_id"])
            out[img_id] = split
    return out

