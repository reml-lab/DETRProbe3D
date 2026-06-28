"""
Align NYUv2 detections across multiple DETR models using IoU matching.

NYUv2 Stage 1 files store `img_indices` (index in the .mat dataset)
instead of `rgb_paths`. This script aligns detections per image index.

Usage:
    python -m experiments.depth.align_nyuv2 \
        --stage1 outputs/depth/nyuv2_stage1_deformable-detr.npz \
                 outputs/depth/nyuv2_stage1_rtdetr_v2_r50vd.npz \
                 outputs/depth/nyuv2_stage1_detr-resnet-50.npz \
        --iou_threshold 0.5 \
        --output_dir outputs/depth/nyuv2_aligned/
"""

import argparse
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from core.utils.iou import compute_iou_matrix, greedy_match


def group_by_img_index(img_indices: np.ndarray) -> Dict[int, List[int]]:
    """Group detection indices by NYUv2 image index."""
    groups: Dict[int, List[int]] = defaultdict(list)
    for i, img_idx in enumerate(img_indices):
        groups[int(img_idx)].append(i)
    return dict(groups)


def main():
    parser = argparse.ArgumentParser(
        description="Align NYUv2 detections across DETR models via IoU matching",
    )
    parser.add_argument(
        "--stage1", type=str, nargs="+", required=True,
        help="NYUv2 Stage 1 npz files. First file is used as anchor.",
    )
    parser.add_argument(
        "--iou_threshold", type=float, default=0.5,
        help="Minimum IoU to consider a valid match (default: 0.5).",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/depth/nyuv2_aligned/",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    n_models = len(args.stage1)
    if n_models < 2:
        raise ValueError("Need at least 2 Stage 1 files for alignment.")

    print(f"\nLoading {n_models} NYUv2 Stage 1 files...")
    data = []
    names = []
    for path in args.stage1:
        s = np.load(path, allow_pickle=True)
        name = str(s["extractor_name"])

        required = {"boxes_xyxy", "img_indices", "centers", "img_hw", "scores", "classes"}
        missing = sorted(k for k in required if k not in s)
        if missing:
            raise ValueError(f"Missing keys in {path}: {missing}")

        print(f"  {name}: {len(s['embeddings'])} detections")
        data.append(s)
        names.append(name)

    anchor_name = names[0]
    print(f"\nAnchor model: {anchor_name}")
    print(f"IoU threshold: {args.iou_threshold}")

    groups = [group_by_img_index(s["img_indices"]) for s in data]

    common_images = set(groups[0].keys())
    for g in groups[1:]:
        common_images &= set(g.keys())
    common_images = sorted(common_images)

    print(f"  Images in anchor:     {len(groups[0])}")
    print(f"  Images in all models: {len(common_images)}")

    kept_indices: List[List[int]] = [[] for _ in range(n_models)]

    n_anchor_candidates = 0
    n_matched = 0
    iou_values: List[float] = []

    for img_idx in common_images:
        anchor_idxs = groups[0][img_idx]
        anchor_boxes = data[0]["boxes_xyxy"][anchor_idxs]
        n_anchor_candidates += len(anchor_idxs)

        matches_per_model: List[Dict[int, int]] = []
        ious_per_model: List[Dict[int, float]] = []

        for m in range(1, n_models):
            other_idxs = groups[m][img_idx]
            other_boxes = data[m]["boxes_xyxy"][other_idxs]

            iou_mat = compute_iou_matrix(anchor_boxes, other_boxes)
            pairs = greedy_match(iou_mat, args.iou_threshold)

            match_dict = {a: b for a, b in pairs}
            iou_dict = {a: float(iou_mat[a, b]) for a, b in pairs}
            matches_per_model.append(match_dict)
            ious_per_model.append(iou_dict)

        for local_a in range(len(anchor_idxs)):
            if all(local_a in mp for mp in matches_per_model):
                kept_indices[0].append(anchor_idxs[local_a])

                for m in range(1, n_models):
                    other_local = matches_per_model[m - 1][local_a]
                    other_global = groups[m][img_idx][other_local]
                    kept_indices[m].append(other_global)
                    iou_values.append(ious_per_model[m - 1][local_a])

                n_matched += 1

    print(f"\n  Anchor detections considered: {n_anchor_candidates}")
    print(f"  Matched across all models:    {n_matched}")
    if n_anchor_candidates > 0:
        print(f"  Match rate:                   {n_matched / n_anchor_candidates * 100:.1f}%")
    if iou_values:
        print(f"  Mean IoU of matches:          {np.mean(iou_values):.3f}")
        print(f"  Min  IoU of matches:          {np.min(iou_values):.3f}")

    if n_matched == 0:
        print("\n  [ERROR] No matched detections. Try lowering --iou_threshold.")
        return

    anchor_kept = np.array(kept_indices[0], dtype=np.int64)
    unified_gt = data[0]["gt_depths"][anchor_kept]

    print(f"\nSaving aligned files to {args.output_dir}/")
    for m in range(n_models):
        s = data[m]
        idx = np.array(kept_indices[m], dtype=np.int64)

        out_path = os.path.join(args.output_dir, f"aligned_nyuv2_{names[m]}.npz")
        payload = dict(
            embeddings=s["embeddings"][idx],
            gt_depths=unified_gt,
            centers=s["centers"][idx],
            boxes_xyxy=s["boxes_xyxy"][idx],
            img_hw=s["img_hw"][idx],
            scores=s["scores"][idx],
            classes=s["classes"][idx],
            img_indices=s["img_indices"][idx],
            extractor_name=names[m],
            embedding_dim=int(s["embedding_dim"]),
            dataset="nyuv2",
        )
        if "mat_path" in s:
            payload["mat_path"] = s["mat_path"]
        if "layer_embeddings" in s:
            payload["layer_embeddings"] = s["layer_embeddings"][:, idx, :]
        if "layer_names" in s:
            payload["layer_names"] = s["layer_names"]
        if "model_id" in s:
            payload["model_id"] = s["model_id"]

        np.savez(out_path, **payload)
        print(f"  {names[m]}: {len(idx)} detections -> {out_path}")

    print(f"\nAlignment summary:")
    print(f"  {'Model':<30} {'Original':>10} {'Aligned':>10} {'Kept':>8}")
    print(f"  {'-'*30} {'-'*10} {'-'*10} {'-'*8}")
    for m in range(n_models):
        orig = len(data[m]["embeddings"])
        aligned = len(kept_indices[m])
        pct = aligned / max(orig, 1) * 100
        print(f"  {names[m]:<30} {orig:>10} {aligned:>10} {pct:>7.1f}%")


if __name__ == "__main__":
    main()
