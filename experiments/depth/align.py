"""
Align detections across multiple DETR models using IoU matching.

Uses the first Stage 1 file as the anchor model. For each image, matches
anchor detections to every other model's detections via greedy IoU matching.
Only keeps detections found by ALL models (intersection), ensuring a fair
apples-to-apples comparison when training depth probes.

Ground truth depth is taken from the anchor model's bbox centers so that
all models are evaluated against identical targets.

Usage:
    python -m experiments.depth.align \
        --stage1 outputs/depth/stage1_deformable-detr.npz \
                 outputs/depth/stage1_rtdetr_v2_r50vd.npz \
                 outputs/depth/stage1_detr-resnet-50.npz \
        --iou_threshold 0.5 \
        --output_dir outputs/depth/aligned/
"""

import argparse
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np

from core.utils.iou import compute_iou_matrix, greedy_match


def group_by_image(rgb_paths: np.ndarray) -> Dict[str, List[int]]:
    """Group detection indices by their source image path.

    Args:
        rgb_paths: [N] array of image file paths (one per detection).

    Returns:
        Mapping from image path string to list of detection indices.
    """
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, path in enumerate(rgb_paths):
        groups[str(path)].append(i)
    return dict(groups)


def main():
    parser = argparse.ArgumentParser(
        description="Align detections across DETR models via IoU matching",
    )
    parser.add_argument(
        "--stage1", type=str, nargs="+", required=True,
        help="Stage 1 npz files. First file is used as anchor.",
    )
    parser.add_argument(
        "--iou_threshold", type=float, default=0.5,
        help="Minimum IoU to consider a valid match (default: 0.5).",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/depth/aligned/",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    n_models = len(args.stage1)
    if n_models < 2:
        raise ValueError("Need at least 2 Stage 1 files for alignment.")

    # ---- Load all Stage 1 files ----
    print(f"\nLoading {n_models} Stage 1 files...")
    data = []
    names = []
    for path in args.stage1:
        s = np.load(path, allow_pickle=True)
        name = str(s["extractor_name"])

        if "boxes_xyxy" not in s:
            raise ValueError(
                f"No boxes_xyxy in {path}. Re-run extract.py to include bbox data.",
            )

        print(f"  {name}: {len(s['embeddings'])} detections")
        data.append(s)
        names.append(name)

    anchor_name = names[0]
    print(f"\nAnchor model: {anchor_name}")
    print(f"IoU threshold: {args.iou_threshold}")

    # ---- Group detections by image ----
    groups = [group_by_image(s["rgb_paths"]) for s in data]

    # Images present in ALL models
    common_images = set(groups[0].keys())
    for g in groups[1:]:
        common_images &= set(g.keys())
    common_images = sorted(common_images)

    print(f"  Images in anchor:     {len(groups[0])}")
    print(f"  Images in all models: {len(common_images)}")

    # ---- Anchor-based IoU matching ----
    kept_indices: List[List[int]] = [[] for _ in range(n_models)]

    n_anchor_candidates = 0
    n_matched = 0
    iou_values: List[float] = []

    for img_path in common_images:
        anchor_idxs = groups[0][img_path]
        anchor_boxes = data[0]["boxes_xyxy"][anchor_idxs]
        n_anchor_candidates += len(anchor_idxs)

        # Match anchor detections to each non-anchor model
        # matches_per_model[m]: dict mapping anchor_local_idx -> other_local_idx
        matches_per_model: List[Dict[int, int]] = []
        ious_per_model: List[Dict[int, float]] = []

        for m in range(1, n_models):
            other_idxs = groups[m][img_path]
            other_boxes = data[m]["boxes_xyxy"][other_idxs]

            iou_mat = compute_iou_matrix(anchor_boxes, other_boxes)
            pairs = greedy_match(iou_mat, args.iou_threshold)

            match_dict = {a: b for a, b in pairs}
            iou_dict = {a: float(iou_mat[a, b]) for a, b in pairs}
            matches_per_model.append(match_dict)
            ious_per_model.append(iou_dict)

        # Keep only anchor detections matched in ALL other models
        for local_a in range(len(anchor_idxs)):
            if all(local_a in mp for mp in matches_per_model):
                kept_indices[0].append(anchor_idxs[local_a])

                for m in range(1, n_models):
                    other_local = matches_per_model[m - 1][local_a]
                    other_global = groups[m][img_path][other_local]
                    kept_indices[m].append(other_global)
                    iou_values.append(ious_per_model[m - 1][local_a])

                n_matched += 1

    print(f"\n  Anchor detections considered: {n_anchor_candidates}")
    print(f"  Matched across all models:    {n_matched}")
    if n_anchor_candidates > 0:
        print(f"  Match rate:                   "
              f"{n_matched / n_anchor_candidates * 100:.1f}%")
    if iou_values:
        print(f"  Mean IoU of matches:          {np.mean(iou_values):.3f}")
        print(f"  Min  IoU of matches:          {np.min(iou_values):.3f}")

    if n_matched == 0:
        print("\n  [ERROR] No matched detections. Try lowering --iou_threshold.")
        return

    # ---- Save aligned npz files ----
    # Use anchor's GT depth as unified ground truth for all models
    anchor_kept = np.array(kept_indices[0])
    unified_gt = data[0]["gt_depths"][anchor_kept]

    print(f"\nSaving aligned files to {args.output_dir}/")
    for m in range(n_models):
        s = data[m]
        idx = np.array(kept_indices[m])

        out_path = os.path.join(args.output_dir, f"aligned_{names[m]}.npz")
        payload = dict(
            embeddings=s["embeddings"][idx],
            gt_depths=unified_gt,
            centers=s["centers"][idx],
            boxes_xyxy=s["boxes_xyxy"][idx],
            img_hw=s["img_hw"][idx],
            scores=s["scores"][idx],
            classes=s["classes"][idx],
            rgb_paths=s["rgb_paths"][idx],
            img_indices=s["img_indices"][idx],
            extractor_name=names[m],
            embedding_dim=int(s["embedding_dim"]),
        )
        if "layer_embeddings" in s:
            payload["layer_embeddings"] = s["layer_embeddings"][:, idx, :]
        if "layer_names" in s:
            payload["layer_names"] = s["layer_names"]
        if "dataset" in s:
            payload["dataset"] = s["dataset"]
        if "model_id" in s:
            payload["model_id"] = s["model_id"]

        np.savez(out_path, **payload)
        print(f"  {names[m]}: {len(idx)} detections -> {out_path}")

    # ---- Summary table ----
    print(f"\nAlignment summary:")
    print(f"  {'Model':<30} {'Original':>10} {'Aligned':>10} {'Kept':>8}")
    print(f"  {'-'*30} {'-'*10} {'-'*10} {'-'*8}")
    for m in range(n_models):
        orig = len(data[m]["embeddings"])
        aligned = len(kept_indices[m])
        pct = aligned / max(orig, 1) * 100
        print(f"  {names[m]:<30} {orig:>10} {aligned:>10} {pct:>7.1f}%")

    # ---- Usage hint ----
    aligned_paths = " \\\n             ".join(
        f"outputs/depth/aligned/aligned_{names[m]}.npz"
        for m in range(n_models)
    )
    print(f"\nDone. Run comparison with aligned files:")
    print(f"  python -m experiments.depth.compare \\")
    print(f"      --stage1 {aligned_paths}")


if __name__ == "__main__":
    main()
