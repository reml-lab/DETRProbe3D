"""
IoU (Intersection over Union) utilities for bounding box matching.

Provides pairwise IoU computation and greedy one-to-one matching,
used primarily for aligning detections across different DETR models.
"""

from typing import List, Tuple

import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of bounding boxes.

    Args:
        boxes_a: [M, 4] boxes in (x1, y1, x2, y2) pixel coords.
        boxes_b: [N, 4] boxes in (x1, y1, x2, y2) pixel coords.

    Returns:
        IoU matrix of shape [M, N].
    """
    boxes_a = boxes_a.astype(np.float32)
    boxes_b = boxes_b.astype(np.float32)

    # Intersection corners: broadcast [M,1] vs [1,N]
    inter_x1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0:1].T)
    inter_y1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1:2].T)
    inter_x2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2:3].T)
    inter_y2 = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3:4].T)

    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter

    return inter / (union + 1e-8)


def greedy_match(
    iou_matrix: np.ndarray, threshold: float = 0.5,
) -> List[Tuple[int, int]]:
    """Greedy one-to-one matching above an IoU threshold.

    Iterates through all (row, col) pairs in descending IoU order,
    greedily assigning each row to at most one column (and vice versa).

    Args:
        iou_matrix: [M, N] pairwise IoU values.
        threshold: Minimum IoU to accept a match.

    Returns:
        List of (row_idx, col_idx) matched pairs, sorted by row_idx.
    """
    M, N = iou_matrix.shape
    if M == 0 or N == 0:
        return []

    flat_order = np.argsort(-iou_matrix.ravel())

    used_rows: set = set()
    used_cols: set = set()
    matched: List[Tuple[int, int]] = []

    for flat_idx in flat_order:
        r, c = divmod(int(flat_idx), N)

        if iou_matrix[r, c] < threshold:
            break

        if r not in used_rows and c not in used_cols:
            matched.append((r, c))
            used_rows.add(r)
            used_cols.add(c)

    matched.sort(key=lambda x: x[0])
    return matched
