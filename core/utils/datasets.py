"""Dataset loading utilities for VKITTI2 and NYU Depth V2."""

import os
from glob import glob
from typing import List, Tuple

import cv2
import numpy as np


# ===========================================================================
# VKITTI2
# ===========================================================================

VKITTI2_DEPTH_SCALE = 100.0  # 16-bit pixel value / 100 = meters
VKITTI2_SCENES = ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"]
VKITTI2_VARIANTS = [
    "clone", "fog", "morning", "overcast", "rain", "sunset",
    "15-deg-left", "15-deg-right", "30-deg-left", "30-deg-right",
]


def get_vkitti2_pairs(
    data_root: str,
    scenes: List[str] = None,
    variants: List[str] = None,
    camera: str = "Camera_0",
) -> List[Tuple[str, str]]:
    """Collect (rgb_path, depth_path) pairs from VKITTI2.

    Args:
        data_root: Root directory of VKITTI2 dataset.
        scenes: Scenes to include (default: all 5).
        variants: Rendering variants (default: ["clone"]).
            Pass ["all"] to include every variant.
        camera: Camera name.

    Returns:
        Sorted list of (rgb_path, depth_path) tuples.
    """
    scenes = scenes or VKITTI2_SCENES
    variants = variants or ["clone"]
    if "all" in variants:
        variants = VKITTI2_VARIANTS

    pairs: List[Tuple[str, str]] = []
    for scene in scenes:
        for variant in variants:
            rgb_dir = os.path.join(
                data_root, scene, variant, "frames", "rgb", camera,
            )
            depth_dir = os.path.join(
                data_root, scene, variant, "frames", "depth", camera,
            )
            if not os.path.isdir(rgb_dir) or not os.path.isdir(depth_dir):
                continue

            for rgb_path in sorted(glob(os.path.join(rgb_dir, "rgb_*.jpg"))):
                frame_num = (
                    os.path.basename(rgb_path)
                    .replace("rgb_", "")
                    .replace(".jpg", "")
                )
                depth_path = os.path.join(depth_dir, f"depth_{frame_num}.png")
                if os.path.exists(depth_path):
                    pairs.append((rgb_path, depth_path))

    print(f"  VKITTI2: {len(pairs)} RGB-Depth pairs "
          f"({len(scenes)} scenes, {len(variants)} variants)")
    return pairs


def load_vkitti2_depth(depth_path: str) -> np.ndarray:
    """Load a VKITTI2 16-bit depth PNG and convert to meters.

    Args:
        depth_path: Path to the 16-bit depth PNG file.

    Returns:
        Depth map [H, W] float32 in meters.
    """
    raw = cv2.imread(depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise ValueError(f"Failed to load depth image: {depth_path}")
    return raw.astype(np.float32) / VKITTI2_DEPTH_SCALE


# ===========================================================================
# NYU Depth V2
# ===========================================================================


class NYUv2Dataset:
    """Lazy-loading wrapper for the NYU Depth V2 labeled .mat file.

    The .mat file stores images as (3, H, W, N) uint8 and depths as
    (H, W, N) float64 in meters.  We transpose on the fly so callers
    receive standard (H, W, 3) BGR and (H, W) float32 arrays.

    Args:
        mat_path: Path to ``nyu_depth_v2_labeled.mat``.
    """

    def __init__(self, mat_path: str):
        import h5py

        self._f = h5py.File(mat_path, "r")
        self._images = self._f["images"]   # h5py: (N, 3, W, H)
        self._depths = self._f["depths"]   # h5py: (N, W, H)
        self._n = self._images.shape[0]
        h, w = self._images.shape[3], self._images.shape[2]
        print(f"  NYU v2: {self._n} RGB-Depth pairs, resolution {w}x{h}")

    def __len__(self) -> int:
        return self._n

    def get_rgb(self, idx: int) -> np.ndarray:
        """Return RGB image [H, W, 3] as BGR uint8 (OpenCV convention)."""
        rgb = np.array(self._images[idx])            # (3, W, H)
        rgb = np.transpose(rgb, (2, 1, 0))           # (H, W, 3)
        rgb = np.ascontiguousarray(rgb)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr

    def get_depth(self, idx: int) -> np.ndarray:
        """Return depth map [H, W] float32 in meters."""
        depth = np.array(self._depths[idx])           # (W, H)
        depth = depth.T.astype(np.float32)            # (H, W)
        return depth

    def close(self):
        self._f.close()
