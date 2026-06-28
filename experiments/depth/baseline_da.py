"""
Stage 2: Run depth baseline on the same images and centers.

Reads Stage 1 .npz, runs baseline depth inference, samples depth at each center.
Output is a .npz aligned 1-to-1 with Stage 1.

Usage:
    python -m experiments.depth.baseline_da \
        --stage1 ./outputs/depth/stage1_rtdetr_v2_r50vd.npz

    # Different DA model size
    python -m experiments.depth.baseline_da \
        --stage1 ./outputs/depth/stage1_rtdetr_v2_r50vd.npz \
        --da_model depth-anything/Depth-Anything-V2-Metric-Outdoor-Large

    # DPT baseline (default: Intel/dpt-swinv2-tiny-256)
    python -m experiments.depth.baseline_da \
        --stage1 ./outputs/depth/stage1_rtdetr_v2_r50vd.npz \
        --backend dpt \
        --dpt_model Intel/dpt-large
"""

import argparse
import os
from typing import Dict, List

import cv2
import numpy as np

from core.baselines.depth_anything import DepthAnythingPredictor
from core.baselines.depth_anything_v1 import DepthAnythingV1Predictor
from core.baselines.dpt import DPTPredictor
from core.baselines.zoedepth import ZoeDepthPredictor
from core.utils.datasets import load_vkitti2_depth


PATCH_STAT_NAMES = [
    "mean",
    "median",
    "std",
    "min",
    "max",
    "p10",
    "p25",
    "p75",
    "p90",
    "center",
]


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


def extract_depth_patch_features(
    depth_map: np.ndarray,
    box_xyxy: np.ndarray,
    center_xy: np.ndarray,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Convert a predicted depth crop inside one bbox into fixed features.

    The grid feature is the bbox crop resized to grid_size x grid_size and
    flattened. The stats feature summarizes the finite values in the same crop.
    If the crop is empty or non-finite, we fall back to the center pixel so the
    downstream probe can still use the sample.
    """
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")

    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = np.asarray(box_xyxy).astype(np.int64).tolist()
    x1 = int(np.clip(x1, 0, max(w - 1, 0)))
    y1 = int(np.clip(y1, 0, max(h - 1, 0)))
    x2 = int(np.clip(x2, x1 + 1, w))
    y2 = int(np.clip(y2, y1 + 1, h))

    crop = depth_map[y1:y2, x1:x2].astype(np.float32, copy=False)
    valid = crop.size > 0 and np.isfinite(crop).any()

    cx = int(np.clip(int(center_xy[0]), 0, max(w - 1, 0)))
    cy = int(np.clip(int(center_xy[1]), 0, max(h - 1, 0)))
    center_depth = float(depth_map[cy, cx])

    if not valid:
        fallback = center_depth if np.isfinite(center_depth) else 0.0
        crop = np.full((1, 1), fallback, dtype=np.float32)
        finite_vals = crop.reshape(-1)
    else:
        finite_vals = crop[np.isfinite(crop)].astype(np.float32)

    fill_value = float(np.median(finite_vals)) if len(finite_vals) > 0 else 0.0
    crop_filled = np.where(np.isfinite(crop), crop, fill_value).astype(np.float32)
    grid = cv2.resize(
        crop_filled,
        (grid_size, grid_size),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32).reshape(-1)

    center_stat = center_depth if np.isfinite(center_depth) else fill_value
    stats = np.array(
        [
            float(np.mean(finite_vals)),
            float(np.median(finite_vals)),
            float(np.std(finite_vals)),
            float(np.min(finite_vals)),
            float(np.max(finite_vals)),
            float(np.percentile(finite_vals, 10)),
            float(np.percentile(finite_vals, 25)),
            float(np.percentile(finite_vals, 75)),
            float(np.percentile(finite_vals, 90)),
            float(center_stat),
        ],
        dtype=np.float32,
    )
    return grid, stats, bool(valid)


def infer_vkitti2_depth_path(rgb_path: str) -> str:
    """Infer VKITTI2 depth PNG path from an RGB frame path."""
    norm = str(rgb_path)
    base = os.path.basename(norm)
    frame = base.replace("rgb_", "").replace(".jpg", "").replace(".png", "")
    depth_path = norm.replace(os.sep + "rgb" + os.sep, os.sep + "depth" + os.sep)
    depth_path = os.path.join(os.path.dirname(depth_path), f"depth_{frame}.png")
    return depth_path


def extract_center_depth_patch(
    depth_map: np.ndarray,
    center_xy: np.ndarray,
    patch_size: int,
    valid_positive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a fixed KxK patch around the bbox center.

    Pixels outside the image are marked invalid and filled with 0. For GT maps,
    valid_positive=True treats non-positive depths as invalid.
    """
    if patch_size <= 0 or patch_size % 2 == 0:
        raise ValueError(f"patch_size must be a positive odd integer, got {patch_size}")

    h, w = depth_map.shape[:2]
    cx = int(round(float(center_xy[0])))
    cy = int(round(float(center_xy[1])))
    radius = patch_size // 2

    patch = np.zeros((patch_size, patch_size), dtype=np.float32)
    valid = np.zeros((patch_size, patch_size), dtype=bool)
    for yy in range(patch_size):
        src_y = cy + yy - radius
        if src_y < 0 or src_y >= h:
            continue
        for xx in range(patch_size):
            src_x = cx + xx - radius
            if src_x < 0 or src_x >= w:
                continue
            val = float(depth_map[src_y, src_x])
            is_valid = np.isfinite(val)
            if valid_positive:
                is_valid = is_valid and val > 0
            if is_valid:
                patch[yy, xx] = val
                valid[yy, xx] = True
    return patch.reshape(-1), valid.reshape(-1)


def bbox_oracle_prediction(
    pred_depth_map: np.ndarray,
    box_xyxy: np.ndarray,
    target_depth: float,
) -> tuple[float, float, bool]:
    """Return the bbox pixel whose predicted depth is closest to target_depth."""
    if not np.isfinite(target_depth):
        return np.nan, np.nan, False

    h, w = pred_depth_map.shape[:2]
    x1, y1, x2, y2 = np.asarray(box_xyxy).astype(np.int64).tolist()
    x1 = int(np.clip(x1, 0, max(w - 1, 0)))
    y1 = int(np.clip(y1, 0, max(h - 1, 0)))
    x2 = int(np.clip(x2, x1 + 1, w))
    y2 = int(np.clip(y2, y1 + 1, h))
    crop = pred_depth_map[y1:y2, x1:x2].astype(np.float32, copy=False)
    finite = np.isfinite(crop)
    if crop.size == 0 or not finite.any():
        return np.nan, np.nan, False

    vals = crop[finite]
    errors = np.abs(vals.astype(np.float64) - float(target_depth))
    best = int(np.argmin(errors))
    return float(vals[best]), float(errors[best]), True


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Depth baseline")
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
        default="depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
        help="Model name for Depth Anything backends.",
    )
    parser.add_argument(
        "--dpt_model", type=str,
        default="Intel/dpt-swinv2-tiny-256",
        help="Model name for DPT backend.",
    )
    parser.add_argument(
        "--zoe_model", type=str,
        default="Intel/zoedepth-kitti",
        help="Model name for ZoeDepth backend.",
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
        # Derive name from stage1: stage1_xxx.npz -> stage2_<backend>_xxx.npz
        s1_base = os.path.basename(args.stage1).replace("stage1_", "").replace(".npz", "")
        if backend == "v1":
            args.output = os.path.join(stage1_dir, f"stage2_da_v1_{s1_base}.npz")
        elif backend == "v2":
            args.output = os.path.join(stage1_dir, f"stage2_da_{s1_base}.npz")
        elif backend == "zoe":
            args.output = os.path.join(stage1_dir, f"stage2_zoedepth_{s1_base}.npz")
        else:
            args.output = os.path.join(stage1_dir, f"stage2_dpt_{s1_base}.npz")

    # Load Stage 1 data
    print(f"\nLoading Stage 1: {args.stage1}")
    s1 = np.load(args.stage1, allow_pickle=True)
    rgb_paths = s1["rgb_paths"]
    centers = s1["centers"]
    boxes_xyxy = s1["boxes_xyxy"] if "boxes_xyxy" in s1 else None
    n_det = len(rgb_paths)
    print(f"  Detections: {n_det}")
    if (args.save_patch_features or args.save_bbox_oracle) and boxes_xyxy is None:
        raise ValueError(
            f"{args.stage1} does not contain boxes_xyxy required for bbox-based outputs.",
        )
    if args.save_center_patch_targets:
        for size in args.center_patch_sizes:
            if size <= 0 or size % 2 == 0:
                raise ValueError(f"All --center_patch_sizes must be positive odd integers, got {size}")

    # Group by image for efficiency
    img_to_indices: Dict[str, List[int]] = {}
    for i, path in enumerate(rgb_paths):
        p = str(path)
        if p not in img_to_indices:
            img_to_indices[p] = []
        img_to_indices[p].append(i)

    n_images = len(img_to_indices)
    print(f"  Unique images: {n_images}")

    # Load baseline model
    predictor = build_predictor(backend, model_name, args.device)
    predictor.load_model()

    # Extract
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

    for img_path, indices in img_to_indices.items():
        if processed % 100 == 0:
            print(f"  [{processed}/{n_images}] ...")

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            for idx in indices:
                baseline_depths[idx] = np.nan
                if args.save_patch_features:
                    patch_valid[idx] = False
            processed += 1
            continue

        depth_map = predictor.predict(img_bgr)
        gt_depth_map = None
        if args.save_center_patch_targets:
            depth_path = infer_vkitti2_depth_path(img_path)
            try:
                gt_depth_map = load_vkitti2_depth(depth_path)
            except ValueError:
                gt_depth_map = None

        for idx in indices:
            cx, cy = int(centers[idx, 0]), int(centers[idx, 1])
            baseline_depths[idx] = depth_map[cy, cx]
            if args.save_center_patch_targets:
                for size in args.center_patch_sizes:
                    pred_patch, _pred_valid = extract_center_depth_patch(
                        depth_map,
                        centers[idx],
                        size,
                        valid_positive=False,
                    )
                    baseline_center_patches[size][idx] = pred_patch
                    if gt_depth_map is not None:
                        gt_patch, gt_valid = extract_center_depth_patch(
                            gt_depth_map,
                            centers[idx],
                            size,
                            valid_positive=True,
                        )
                        gt_center_patches[size][idx] = gt_patch
                        center_patch_valid[size][idx] = gt_valid
            if args.save_patch_features:
                grid, stats, is_valid = extract_depth_patch_features(
                    depth_map,
                    boxes_xyxy[idx],
                    centers[idx],
                    args.patch_grid_size,
                )
                patch_grid[idx] = grid
                patch_stats[idx] = stats
                patch_valid[idx] = is_valid
            if args.save_bbox_oracle:
                pred, err, is_valid = bbox_oracle_prediction(
                    depth_map,
                    boxes_xyxy[idx],
                    float(s1["gt_depths"][idx]) if "gt_depths" in s1 else np.nan,
                )
                bbox_oracle_depths[idx] = pred
                bbox_oracle_abs_errors[idx] = err
                bbox_oracle_valid[idx] = is_valid

        processed += 1

    valid = np.isfinite(baseline_depths)
    print(f"\n  Done: {valid.sum()} valid, {(~valid).sum()} NaN")
    if valid.any():
        print(f"  Depth range: [{baseline_depths[valid].min():.2f}, "
              f"{baseline_depths[valid].max():.2f}]")

    # Save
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
