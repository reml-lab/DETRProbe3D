"""
3D IoU utilities for yaw-only oriented cuboids (KITTI/VKITTI style).

Assumptions:
- Box center is the bottom-face center (x, y, z).
- Size is (w, h, l).
- Orientation is yaw around Y-axis.
"""

from typing import Iterable, List, Tuple

import numpy as np


def _poly_area(poly: np.ndarray) -> float:
    """Shoelace area for polygon points [N, 2]."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _poly_signed_area(poly: np.ndarray) -> float:
    """Signed shoelace area (CCW>0, CW<0)."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _inside(p: np.ndarray, a: np.ndarray, b: np.ndarray, clip_sign: float) -> bool:
    """Orientation-aware inside test for clipping edge a->b."""
    cross = float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
    return clip_sign * cross >= 0.0


def _intersection(
    s: np.ndarray, e: np.ndarray, a: np.ndarray, b: np.ndarray,
) -> np.ndarray:
    """Line segment intersection between s->e and a->b (infinite lines)."""
    se = e - s
    ab = b - a
    denom = se[0] * ab[1] - se[1] * ab[0]
    if abs(float(denom)) < 1e-8:
        return e.copy()
    t = ((a[0] - s[0]) * ab[1] - (a[1] - s[1]) * ab[0]) / denom
    return s + t * se


def _polygon_clip(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping for convex polygons."""
    output = subject.copy()
    clip_sign = 1.0 if _poly_signed_area(clipper) >= 0.0 else -1.0
    for i in range(len(clipper)):
        a = clipper[i]
        b = clipper[(i + 1) % len(clipper)]
        if len(output) == 0:
            break
        input_list = output
        output = []
        s = input_list[-1]
        for e in input_list:
            if _inside(e, a, b, clip_sign):
                if not _inside(s, a, b, clip_sign):
                    output.append(_intersection(s, e, a, b))
                output.append(e)
            elif _inside(s, a, b, clip_sign):
                output.append(_intersection(s, e, a, b))
            s = e
        output = np.array(output, dtype=np.float64)
    return output


def bev_corners(x: float, z: float, w: float, l: float, yaw: float) -> np.ndarray:
    """Compute 4 BEV corners [4,2] in (x,z), counter-clockwise."""
    # KITTI-style: at yaw=0, length is along +x, width along +z.
    local = np.array(
        [
            [l / 2.0, w / 2.0],
            [l / 2.0, -w / 2.0],
            [-l / 2.0, -w / 2.0],
            [-l / 2.0, w / 2.0],
        ],
        dtype=np.float64,
    )
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    pts = local @ rot.T
    pts[:, 0] += x
    pts[:, 1] += z
    return pts


def iou3d_yaw_bottom_center(
    box1: Tuple[float, float, float, float, float, float, float],
    box2: Tuple[float, float, float, float, float, float, float],
) -> float:
    """3D IoU for two yaw-oriented boxes.

    Args:
        box*: (x, y, z, w, h, l, yaw)
    """
    x1, y1, z1, w1, h1, l1, yaw1 = box1
    x2, y2, z2, w2, h2, l2, yaw2 = box2

    if w1 <= 0 or h1 <= 0 or l1 <= 0 or w2 <= 0 or h2 <= 0 or l2 <= 0:
        return 0.0

    poly1 = bev_corners(x1, z1, w1, l1, yaw1)
    poly2 = bev_corners(x2, z2, w2, l2, yaw2)
    inter_poly = _polygon_clip(poly1, poly2)
    inter_area = _poly_area(inter_poly) if len(inter_poly) > 0 else 0.0
    if inter_area <= 0.0:
        return 0.0

    # bottom-center convention => vertical interval [y-h, y]
    y1_min, y1_max = y1 - h1, y1
    y2_min, y2_max = y2 - h2, y2
    inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    if inter_h <= 0.0:
        return 0.0

    inter_vol = inter_area * inter_h
    vol1 = w1 * h1 * l1
    vol2 = w2 * h2 * l2
    union = vol1 + vol2 - inter_vol
    if union <= 0.0:
        return 0.0
    return float(inter_vol / union)


def batch_iou3d_yaw_bottom_center(
    boxes1: np.ndarray, boxes2: np.ndarray,
) -> np.ndarray:
    """Pairwise 1:1 IoU for [N,7] arrays, returns [N]."""
    assert boxes1.shape == boxes2.shape and boxes1.shape[1] == 7
    out: List[float] = []
    for b1, b2 in zip(boxes1, boxes2):
        out.append(iou3d_yaw_bottom_center(tuple(map(float, b1)), tuple(map(float, b2))))
    return np.array(out, dtype=np.float32)
