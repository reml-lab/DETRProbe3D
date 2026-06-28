"""
Extract KITTI 3D regression targets from DETR query embeddings.

Runs a DETR model on KITTI 3D Object Detection training images,
matches 2D detections to GT labels via IoU, and saves
(embedding, 8D-target) pairs for linear probe evaluation.

Target: [x, y, z, w, h, l, sin(ry), cos(ry)]

Usage:
    python -m experiments.three_d_probe.extract_kitti3d \
        --model SenseTime/deformable-detr \
        --data_root data/kitti3d
"""

import argparse
import os
from typing import List

import cv2
import numpy as np

from core.extractors.hf_extractor import HFDETRExtractor
from core.utils.iou import compute_iou_matrix
from core.utils.kitti3d_gt import (
    get_frame_ids,
    get_split,
    load_kitti3d_frame,
    obj_to_target_8d,
)

VEHICLE_CLASSES = ("Car", "Van", "Truck")


def match_dets_to_gt(
    pred_boxes: np.ndarray,
    gt_objects: List[dict],
    iou_threshold: float = 0.5,
) -> List[int]:
    """Match predicted 2D bboxes to GT via IoU. Returns index into gt_objects (-1 if unmatched)."""
    if len(gt_objects) == 0 or len(pred_boxes) == 0:
        return [-1] * len(pred_boxes)

    gt_boxes = np.stack([o["bbox_xyxy"] for o in gt_objects])
    iou_mat = compute_iou_matrix(
        pred_boxes.astype(np.float32), gt_boxes.astype(np.float32),
    )

    matched: List[int] = []
    used_gt = set()
    for i in range(len(pred_boxes)):
        best_j = int(np.argmax(iou_mat[i]))
        if iou_mat[i, best_j] >= iou_threshold and best_j not in used_gt:
            matched.append(best_j)
            used_gt.add(best_j)
        else:
            matched.append(-1)
    return matched


def main():
    parser = argparse.ArgumentParser(
        description="Extract KITTI 3D targets from DETR embeddings",
    )
    parser.add_argument(
        "--model", type=str, default="SenseTime/deformable-detr",
        help="HuggingFace model ID.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--data_root", type=str,
        default="data/kitti3d",
    )
    parser.add_argument(
        "--classes", type=str, nargs="+", default=["Car"],
        help="KITTI GT classes to use as targets.",
    )
    parser.add_argument("--conf_threshold", type=float, default=0.7)
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    target_classes = tuple(args.classes)

    safe_name = args.model.split("/")[-1]
    if args.output is None:
        args.output = f"./outputs/three_d_probe/kitti3d_{safe_name}.npz"

    extractor = HFDETRExtractor(args.model, device=args.device)
    extractor.load_model()

    target_label = "car"
    target_class_id = extractor.get_class_id(target_label)
    print(f"  Target DETR class: '{target_label}' -> id={target_class_id}")

    all_frame_ids = get_frame_ids(args.data_root)
    train_ids = set(get_split("train"))
    val_ids = set(get_split("val"))
    print(f"  Total frames: {len(all_frame_ids)}")
    print(f"  Train split: {len(train_ids)}, Val split: {len(val_ids)}")

    all_embeddings: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_boxes: List[np.ndarray] = []
    all_img_hw: List[np.ndarray] = []
    all_scores: List[float] = []
    all_frame_id_list: List[str] = []
    all_splits: List[str] = []
    all_gt_types: List[str] = []
    all_gt_obj_indices: List[int] = []
    all_gt_match_keys: List[str] = []

    n_matched = 0
    n_unmatched = 0

    for idx, fid in enumerate(all_frame_ids):
        if idx % 200 == 0:
            print(f"  [{idx}/{len(all_frame_ids)}] matched={n_matched} ...")

        img_path, gt_objects, calib = load_kitti3d_frame(
            args.data_root, fid, classes=target_classes,
        )
        if not os.path.exists(img_path):
            continue

        rgb_img = cv2.imread(img_path)
        if rgb_img is None:
            continue

        result = extractor.extract(rgb_img)
        filtered = result.filter(
            target_class=target_class_id, min_score=args.conf_threshold,
        )
        if len(filtered) == 0:
            continue

        matches = match_dets_to_gt(
            filtered.boxes_xyxy, gt_objects, args.iou_threshold,
        )

        split_label = "train" if fid in train_ids else ("val" if fid in val_ids else "unknown")

        for det_i, gt_j in enumerate(matches):
            if gt_j < 0:
                n_unmatched += 1
                continue

            obj = gt_objects[gt_j]
            target = obj_to_target_8d(obj)

            all_embeddings.append(filtered.embeddings[det_i])
            all_targets.append(target)
            all_boxes.append(filtered.boxes_xyxy[det_i])
            all_img_hw.append([rgb_img.shape[0], rgb_img.shape[1]])
            all_scores.append(float(filtered.scores[det_i]))
            all_frame_id_list.append(fid)
            all_splits.append(split_label)
            all_gt_types.append(obj["type"])
            all_gt_obj_indices.append(int(gt_j))
            all_gt_match_keys.append(f"{fid}:{int(gt_j)}")
            n_matched += 1

    if n_matched == 0:
        raise ValueError("No matched detections found.")

    print(f"\n  Matched: {n_matched}, Unmatched: {n_unmatched}")
    print(f"  Train detections: {sum(1 for s in all_splits if s == 'train')}")
    print(f"  Val detections:   {sum(1 for s in all_splits if s == 'val')}")

    targets_arr = np.array(all_targets, dtype=np.float32)
    print(f"\n  Target ranges:")
    print(f"    center X/Y/Z min: {targets_arr[:, :3].min(axis=0)}")
    print(f"    center X/Y/Z max: {targets_arr[:, :3].max(axis=0)}")
    print(f"    size w/h/l min:   {targets_arr[:, 3:6].min(axis=0)}")
    print(f"    size w/h/l max:   {targets_arr[:, 3:6].max(axis=0)}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        embeddings=np.array(all_embeddings, dtype=np.float32),
        targets_8d=targets_arr,
        boxes_xyxy=np.array(all_boxes, dtype=np.float32),
        img_hw=np.array(all_img_hw, dtype=np.int32),
        scores=np.array(all_scores, dtype=np.float32),
        frame_ids=np.array(all_frame_id_list),
        splits=np.array(all_splits),
        gt_types=np.array(all_gt_types),
        gt_obj_indices=np.array(all_gt_obj_indices, dtype=np.int32),
        gt_match_keys=np.array(all_gt_match_keys, dtype=object),
        extractor_name=safe_name,
        embedding_dim=int(extractor.embedding_dim),
        iou_threshold=float(args.iou_threshold),
        conf_threshold=float(args.conf_threshold),
        target_classes=np.array(target_classes),
        dataset="kitti3d",
    )
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
