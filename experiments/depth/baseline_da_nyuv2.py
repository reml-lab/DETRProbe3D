"""
Stage 2 (NYU v2): Run depth baseline on NYU v2 images at detection centers.

Reads Stage 1 .npz (which stores img_indices instead of rgb_paths),
loads images from the original .mat file, runs DA inference, and samples
depth at each center point.

Usage:
    python -m experiments.depth.baseline_da_nyuv2 \
        --stage1 outputs/depth/nyuv2_stage1_rtdetr_v2_r50vd.npz
"""

import argparse
import os
from collections import defaultdict

import numpy as np

from core.baselines.depth_anything import DepthAnythingPredictor
from core.baselines.depth_anything_v1 import DepthAnythingV1Predictor
from core.baselines.dpt import DPTPredictor
from core.baselines.zoedepth import ZoeDepthPredictor
from core.utils.datasets import NYUv2Dataset
from experiments.depth.baseline_da import (
    PATCH_STAT_NAMES,
    bbox_oracle_prediction,
    extract_center_depth_patch,
    extract_depth_patch_features,
)


def build_predictor(backend: str, model_name: str, device: str):
    """Create the requested depth predictor backend."""
    backend = backend.lower()
    if backend == "v1":
        return DepthAnythingV1Predictor(model_name=model_name, device=device)
    if backend == "v2":
        return DepthAnythingPredictor(model_name=model_name, device=device)
    if backend == "dpt":
        return DPTPredictor(model_name=model_name, device=device)
    if backend == "zoe":
        return ZoeDepthPredictor(model_name=model_name, device=device)
    raise ValueError(f"Unsupported backend: {backend}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 (NYU v2): Depth baseline",
    )
    parser.add_argument("--stage1", type=str, required=True)
    parser.add_argument(
        "--backend", type=str, default=None, choices=["v1", "v2", "dpt", "zoe"],
        help="Baseline backend. If omitted, falls back to --da_backend (default: v2).",
    )
    parser.add_argument(
        "--da_backend", type=str, default="v2", choices=["v1", "v2"],
        help="Legacy alias for --backend (v1/v2 only).",
    )
    parser.add_argument(
        "--da_model", type=str,
        default="depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
        help="Model name for Depth Anything backends.",
    )
    parser.add_argument(
        "--dpt_model", type=str,
        default="Intel/dpt-swinv2-tiny-256",
        help="Model name for DPT backend.",
    )
    parser.add_argument(
        "--zoe_model", type=str,
        default="Intel/zoedepth-nyu",
        help="Model name for ZoeDepth backend.",
    )
    parser.add_argument(
        "--mat_path", type=str,
        default="data/nyuv2/nyu_depth_v2_labeled.mat",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--save_patch_features",
        action="store_true",
        help="Save bbox depth-patch features from the predicted dense depth map.",
    )
    parser.add_argument(
        "--patch_grid_size",
        type=int,
        default=16,
        help="Resize each bbox depth patch to GxG before flattening (default: 16).",
    )
    parser.add_argument(
        "--save_center_patch_targets",
        action="store_true",
        help=(
            "Save KxK GT and baseline depth patches around each bbox center for "
            "patch-target probing."
        ),
    )
    parser.add_argument(
        "--center_patch_sizes",
        type=int,
        nargs="+",
        default=[5, 11],
        help="Odd K values for center patch targets (default: 5 11).",
    )
    parser.add_argument(
        "--save_bbox_oracle",
        action="store_true",
        help="Save DA-style bbox oracle prediction for scalar center-depth target.",
    )
    args = parser.parse_args()

    backend = (args.backend or args.da_backend).lower()
    if backend in ("v1", "v2"):
        model_name = args.da_model
    elif backend == "dpt":
        model_name = args.dpt_model
    elif backend == "zoe":
        model_name = args.zoe_model
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    if args.output is None:
        stage1_dir = os.path.dirname(args.stage1) or "."
        s1_base = os.path.basename(args.stage1).replace("nyuv2_stage1_", "").replace(".npz", "")
        if backend == "v1":
            args.output = os.path.join(stage1_dir, f"nyuv2_stage2_da_v1_{s1_base}.npz")
        elif backend == "v2":
            args.output = os.path.join(stage1_dir, f"nyuv2_stage2_da_{s1_base}.npz")
        elif backend == "zoe":
            args.output = os.path.join(stage1_dir, f"nyuv2_stage2_zoedepth_{s1_base}.npz")
        else:
            args.output = os.path.join(stage1_dir, f"nyuv2_stage2_dpt_{s1_base}.npz")

    print(f"\nLoading Stage 1: {args.stage1}")
    s1 = np.load(args.stage1, allow_pickle=True)
    img_indices = s1["img_indices"]
    centers = s1["centers"]
    boxes_xyxy = s1["boxes_xyxy"] if "boxes_xyxy" in s1 else None
    mat_path = str(s1.get("mat_path", args.mat_path))
    n_det = len(img_indices)
    print(f"  Detections: {n_det}")
    if (args.save_patch_features or args.save_bbox_oracle) and boxes_xyxy is None:
        raise ValueError(
            f"{args.stage1} does not contain boxes_xyxy required for bbox-based outputs.",
        )
    if args.save_center_patch_targets:
        for size in args.center_patch_sizes:
            if size <= 0 or size % 2 == 0:
                raise ValueError(f"All --center_patch_sizes must be positive odd integers, got {size}")

    idx_to_dets = defaultdict(list)
    for det_i, img_idx in enumerate(img_indices):
        idx_to_dets[int(img_idx)].append(det_i)

    n_images = len(idx_to_dets)
    print(f"  Unique images: {n_images}")

    print(f"\nLoading NYU v2 from: {mat_path}")
    ds = NYUv2Dataset(mat_path)

    predictor = build_predictor(backend, model_name, args.device)
    predictor.load_model()

    baseline_depths = np.zeros(n_det, dtype=np.float32)
    patch_grid = None
    patch_stats = None
    patch_valid = None
    gt_center_patches = {}
    baseline_center_patches = {}
    center_patch_valid = {}
    bbox_oracle_depths = None
    bbox_oracle_abs_errors = None
    bbox_oracle_valid = None
    if args.save_patch_features:
        patch_dim = args.patch_grid_size * args.patch_grid_size
        patch_grid = np.zeros((n_det, patch_dim), dtype=np.float32)
        patch_stats = np.zeros((n_det, len(PATCH_STAT_NAMES)), dtype=np.float32)
        patch_valid = np.zeros(n_det, dtype=bool)
    if args.save_center_patch_targets:
        for size in args.center_patch_sizes:
            dim = size * size
            gt_center_patches[size] = np.zeros((n_det, dim), dtype=np.float32)
            baseline_center_patches[size] = np.zeros((n_det, dim), dtype=np.float32)
            center_patch_valid[size] = np.zeros((n_det, dim), dtype=bool)
    if args.save_bbox_oracle:
        bbox_oracle_depths = np.full(n_det, np.nan, dtype=np.float32)
        bbox_oracle_abs_errors = np.full(n_det, np.nan, dtype=np.float32)
        bbox_oracle_valid = np.zeros(n_det, dtype=bool)
    processed = 0

    for img_idx, det_indices in idx_to_dets.items():
        if processed % 100 == 0:
            print(f"  [{processed}/{n_images}] ...")

        bgr = ds.get_rgb(img_idx)
        gt_depth_map = ds.get_depth(img_idx) if args.save_center_patch_targets else None
        depth_map = predictor.predict(bgr)

        for det_i in det_indices:
            cx, cy = int(centers[det_i, 0]), int(centers[det_i, 1])
            baseline_depths[det_i] = depth_map[cy, cx]
            if args.save_center_patch_targets:
                for size in args.center_patch_sizes:
                    pred_patch, _pred_valid = extract_center_depth_patch(
                        depth_map,
                        centers[det_i],
                        size,
                        valid_positive=False,
                    )
                    gt_patch, gt_valid = extract_center_depth_patch(
                        gt_depth_map,
                        centers[det_i],
                        size,
                        valid_positive=True,
                    )
                    baseline_center_patches[size][det_i] = pred_patch
                    gt_center_patches[size][det_i] = gt_patch
                    center_patch_valid[size][det_i] = gt_valid
            if args.save_patch_features:
                grid, stats, is_valid = extract_depth_patch_features(
                    depth_map,
                    boxes_xyxy[det_i],
                    centers[det_i],
                    args.patch_grid_size,
                )
                patch_grid[det_i] = grid
                patch_stats[det_i] = stats
                patch_valid[det_i] = is_valid
            if args.save_bbox_oracle:
                pred, err, is_valid = bbox_oracle_prediction(
                    depth_map,
                    boxes_xyxy[det_i],
                    float(s1["gt_depths"][det_i]) if "gt_depths" in s1 else np.nan,
                )
                bbox_oracle_depths[det_i] = pred
                bbox_oracle_abs_errors[det_i] = err
                bbox_oracle_valid[det_i] = is_valid

        processed += 1

    ds.close()

    valid = np.isfinite(baseline_depths)
    print(f"\n  Done: {valid.sum()} valid, {(~valid).sum()} NaN")
    if valid.any():
        print(f"  Depth range: [{baseline_depths[valid].min():.2f}, "
              f"{baseline_depths[valid].max():.2f}]")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    save_kwargs = dict(
        baseline_depths=baseline_depths,
        baseline_backend=backend,
        baseline_model_name=model_name,
        # Legacy compatibility keys for existing scripts/notebooks
        da_depths=baseline_depths,
        da_backend=backend,
        da_model_name=model_name,
        stage1_path=os.path.abspath(args.stage1),
    )
    if args.save_patch_features:
        save_kwargs.update(
            baseline_patch_grid=patch_grid,
            baseline_patch_stats=patch_stats,
            baseline_patch_valid=patch_valid,
            baseline_patch_grid_size=int(args.patch_grid_size),
            baseline_patch_stat_names=np.array(PATCH_STAT_NAMES, dtype=object),
        )
        print(
            "  Patch features: "
            f"grid={patch_grid.shape}, stats={patch_stats.shape}, "
            f"valid={int(patch_valid.sum())}/{len(patch_valid)}",
        )
    if args.save_center_patch_targets:
        for size in args.center_patch_sizes:
            save_kwargs[f"gt_center_patch_{size}"] = gt_center_patches[size]
            save_kwargs[f"baseline_center_patch_{size}"] = baseline_center_patches[size]
            save_kwargs[f"center_patch_{size}_valid"] = center_patch_valid[size]
            print(
                f"  Center patch {size}x{size}: "
                f"gt={gt_center_patches[size].shape}, "
                f"baseline={baseline_center_patches[size].shape}, "
                f"valid_pixels={int(center_patch_valid[size].sum())}"
            )
    if args.save_bbox_oracle:
        save_kwargs.update(
            baseline_bbox_oracle_depths=bbox_oracle_depths,
            baseline_bbox_oracle_abs_errors=bbox_oracle_abs_errors,
            baseline_bbox_oracle_valid=bbox_oracle_valid,
        )
        print(
            "  Bbox oracle: "
            f"valid={int(bbox_oracle_valid.sum())}/{len(bbox_oracle_valid)}"
        )
    np.savez(
        args.output,
        **save_kwargs,
    )
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
