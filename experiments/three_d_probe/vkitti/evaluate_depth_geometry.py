"""
Evaluate depth-derived geometric 3D baseline on VKITTI2.

Pipeline:
    - Load 3D probe targets from `three_d_probe` extraction output.
    - Load a depth baseline output (`baseline_da` / `baseline_da_nyuv2` style file).
    - Reconstruct 3D centers from bbox centers and camera intrinsics.
    - Use size/yaw priors and evaluate 3D metrics.
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

from core.utils.iou_3d import batch_iou3d_yaw_bottom_center
from core.utils.vkitti2_gt import load_scene_calib


def build_scene_split(
    scenes: np.ndarray,
    train_scenes: List[str],
    test_scenes: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Train/test split by VKITTI2 scene names."""
    train_idx = np.where(np.isin(scenes, list(set(train_scenes))))[0]
    test_idx = np.where(np.isin(scenes, list(set(test_scenes))))[0]
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def build_random_split(
    n_samples: int, test_size: float, seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reproducible random split."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0,1), got {test_size}")
    n_test = int(round(n_samples * test_size))
    n_test = max(1, min(n_samples - 1, n_test))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_samples)
    test_idx = np.sort(perm[:n_test]).astype(np.int64)
    train_idx = np.sort(perm[n_test:]).astype(np.int64)
    return train_idx, test_idx


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def orientation_metrics_deg(
    y_true_sincos: np.ndarray, y_pred_sincos: np.ndarray,
) -> Dict[str, float]:
    pred_norm = y_pred_sincos / (
        np.linalg.norm(y_pred_sincos, axis=1, keepdims=True) + 1e-8
    )
    true_norm = y_true_sincos / (
        np.linalg.norm(y_true_sincos, axis=1, keepdims=True) + 1e-8
    )
    yaw_pred = np.arctan2(pred_norm[:, 0], pred_norm[:, 1])
    yaw_true = np.arctan2(true_norm[:, 0], true_norm[:, 1])
    err = wrap_to_pi(yaw_pred - yaw_true)
    err_deg = np.degrees(np.abs(err))
    err_pi = np.minimum(np.abs(err), np.pi - np.abs(err))
    err_pi_deg = np.degrees(err_pi)
    return {
        "ang_mae_deg": float(np.mean(err_deg)),
        "ang_rmse_deg": float(np.sqrt(np.mean(err_deg ** 2))),
        "ang_pi_sym_mae_deg": float(np.mean(err_pi_deg)),
        "ang_pi_sym_rmse_deg": float(np.sqrt(np.mean(err_pi_deg ** 2))),
    }


def evaluate_prediction(y_true_8d: np.ndarray, y_pred_8d: np.ndarray) -> Dict[str, float]:
    """Compute center/size/orientation metrics from 8D regression outputs."""
    y_true_center = y_true_8d[:, 0:3]
    y_pred_center = y_pred_8d[:, 0:3]
    y_true_size = y_true_8d[:, 3:6]
    y_pred_size = y_pred_8d[:, 3:6]
    y_true_ori = y_true_8d[:, 6:8]
    y_pred_ori = y_pred_8d[:, 6:8]
    ori = orientation_metrics_deg(y_true_ori, y_pred_ori)

    axis_labels = ["x", "y", "z"]
    center_per_axis = {
        f"center_{ax}_mae_m": float(np.mean(np.abs(y_true_center[:, i] - y_pred_center[:, i])))
        for i, ax in enumerate(axis_labels)
    }
    size_labels = ["w", "h", "l"]
    size_per_axis = {
        f"size_{s}_mae_m": float(np.mean(np.abs(y_true_size[:, i] - y_pred_size[:, i])))
        for i, s in enumerate(size_labels)
    }

    return {
        "center_mae_m": mae(y_true_center, y_pred_center),
        "center_rmse_m": rmse(y_true_center, y_pred_center),
        **center_per_axis,
        "size_mae_m": mae(y_true_size, y_pred_size),
        "size_rmse_m": rmse(y_true_size, y_pred_size),
        **size_per_axis,
        "yaw_mae_deg": ori["ang_mae_deg"],
        "yaw_rmse_deg": ori["ang_rmse_deg"],
        "yaw_pi_sym_mae_deg": ori["ang_pi_sym_mae_deg"],
        "yaw_pi_sym_rmse_deg": ori["ang_pi_sym_rmse_deg"],
    }


def _to_box7(y_8d: np.ndarray) -> np.ndarray:
    """Convert [N,8] to [N,7] with yaw = atan2(sin, cos)."""
    yaw = np.arctan2(y_8d[:, 6], y_8d[:, 7]).reshape(-1, 1)
    return np.concatenate([y_8d[:, 0:6], yaw], axis=1).astype(np.float32)


def compute_ap3d_metrics(
    y_true_8d: np.ndarray,
    y_pred_8d: np.ndarray,
    conf_scores: np.ndarray,
    thresholds: List[float],
) -> Dict[str, float]:
    gt_box7 = _to_box7(y_true_8d)
    pred_box7 = _to_box7(y_pred_8d)
    iou3d = batch_iou3d_yaw_bottom_center(pred_box7, gt_box7)
    out: Dict[str, float] = {
        "iou3d_mean": float(np.mean(iou3d)),
        "iou3d_median": float(np.median(iou3d)),
    }
    for t in thresholds:
        labels = (iou3d >= t).astype(np.int32)
        key_ap = f"ap3d@{t:.2f}"
        key_m = f"match@{t:.2f}"
        out[key_m] = float(np.mean(labels))
        if np.unique(labels).size < 2:
            out[key_ap] = float(labels.mean())
        else:
            out[key_ap] = float(average_precision_score(labels, conf_scores))
    return out


def compute_ap3d_metrics_with_gt_yaw(
    y_true_8d: np.ndarray,
    y_pred_8d: np.ndarray,
    conf_scores: np.ndarray,
    thresholds: List[float],
) -> Dict[str, float]:
    gt_box7 = _to_box7(y_true_8d)
    pred_box7 = _to_box7(y_pred_8d)
    pred_box7[:, 6] = gt_box7[:, 6]
    iou3d = batch_iou3d_yaw_bottom_center(pred_box7, gt_box7)
    out: Dict[str, float] = {
        "iou3d_gt_yaw_mean": float(np.mean(iou3d)),
        "iou3d_gt_yaw_median": float(np.median(iou3d)),
    }
    for t in thresholds:
        labels = (iou3d >= t).astype(np.int32)
        key_ap = f"ap3d_gt_yaw@{t:.2f}"
        key_m = f"match_gt_yaw@{t:.2f}"
        out[key_m] = float(np.mean(labels))
        if np.unique(labels).size < 2:
            out[key_ap] = float(labels.mean())
        else:
            out[key_ap] = float(average_precision_score(labels, conf_scores))
    return out


def resolve_depth_array(
    s2: np.lib.npyio.NpzFile,
    n_stage1: int,
    stage1_indices: np.ndarray,
) -> np.ndarray:
    """Resolve depth baseline vector to one value per 3D probe sample."""
    if "baseline_depths" in s2:
        base_full = s2["baseline_depths"]
    elif "da_depths" in s2:
        base_full = s2["da_depths"]
    else:
        raise ValueError("Stage2 file missing baseline_depths / da_depths.")

    base_full = base_full.astype(np.float32)
    if base_full.ndim != 1:
        raise ValueError(f"Expected 1D depth array, got shape {base_full.shape}")

    if len(base_full) == n_stage1:
        if len(stage1_indices) > n_stage1:
            raise ValueError(
                f"Invalid stage1_indices length {len(stage1_indices)} for stage1 length {n_stage1}"
            )
        if np.max(stage1_indices) >= len(base_full):
            raise ValueError("stage1_indices has values outside Stage1 depth vector.")
        return base_full[stage1_indices]

    if len(base_full) == len(stage1_indices):
        return base_full[stage1_indices]

    if len(base_full) == 0 or len(stage1_indices) == 0:
        raise ValueError(
            "Empty input arrays; cannot align baseline depth and 3D probe."
        )

    raise ValueError(
        f"Cannot align stage2 depth vector (len={len(base_full)}) with 3D probe mapping."
    )


def mean_yaw_from_sincos(yaw_sincos: np.ndarray) -> float:
    if len(yaw_sincos) == 0:
        return 0.0
    s = float(np.mean(yaw_sincos[:, 0]))
    c = float(np.mean(yaw_sincos[:, 1]))
    return float(np.arctan2(s, c))


def build_size_prior(
    y_size: np.ndarray,
    source: str,
    train_idx: Optional[np.ndarray],
) -> np.ndarray:
    if source == "zero":
        return np.zeros(3, dtype=np.float32)
    if source == "global":
        return np.mean(y_size, axis=0).astype(np.float32)
    if source == "train":
        if train_idx is None or len(train_idx) == 0:
            return np.mean(y_size, axis=0).astype(np.float32)
        return np.mean(y_size[train_idx], axis=0).astype(np.float32)
    raise ValueError(f"Unknown size_prior: {source}")


def build_yaw_prior(
    source: str,
    y_sincos: np.ndarray,
    train_idx: Optional[np.ndarray],
) -> float:
    if source == "zero":
        return 0.0
    if source == "global":
        return mean_yaw_from_sincos(y_sincos)
    if source == "train":
        if train_idx is None or len(train_idx) == 0:
            return mean_yaw_from_sincos(y_sincos)
        return mean_yaw_from_sincos(y_sincos[train_idx])
    raise ValueError(f"Unknown yaw_prior: {source}")


def build_scene_k_cache(data_root: str, scenes_arr: np.ndarray, variants_arr: np.ndarray):
    cache: Dict[Tuple[str, str], Dict[int, np.ndarray]] = {}
    for scene, variant in set(zip(scenes_arr.tolist(), variants_arr.tolist())):
        try:
            frame_k_map, _ = load_scene_calib(data_root, scene, variant)
            cache[(scene, variant)] = frame_k_map
        except FileNotFoundError as e:
            print(f"  [WARN] {e}")
            cache[(scene, variant)] = {}
    return cache


def _to_xy_center_from_xyxy(boxes_xyxy: np.ndarray) -> np.ndarray:
    if boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        raise ValueError(
            f"boxes_xyxy must have shape [N, 4], got {boxes_xyxy.shape}"
        )
    x1, y1, x2, y2 = (
        boxes_xyxy[:, 0],
        boxes_xyxy[:, 1],
        boxes_xyxy[:, 2],
        boxes_xyxy[:, 3],
    )
    centers = np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0], axis=1)
    return np.round(centers).astype(np.int32)


def main():
    parser = argparse.ArgumentParser(
        description="3D geometric baseline from depth + calibration + box geometry.",
    )
    parser.add_argument("--input", type=str, required=True, help="3D probe npz file.")
    parser.add_argument("--stage2", type=str, required=True, help="Depth baseline npz file.")
    parser.add_argument(
        "--data_root", type=str, default="data/vkitti2",
    )
    parser.add_argument(
        "--split_mode", type=str, default="random", choices=["random", "scene"],
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument(
        "--train_scenes", type=str, nargs="+", default=["Scene01", "Scene02", "Scene06"],
    )
    parser.add_argument(
        "--test_scenes", type=str, nargs="+", default=["Scene18", "Scene20"],
    )
    parser.add_argument("--size_prior", type=str, default="train", choices=["train", "global", "zero"])
    parser.add_argument("--yaw_prior", type=str, default="zero", choices=["zero", "train", "global"])
    parser.add_argument(
        "--ap3d_thresholds", type=float, nargs="+", default=[0.25, 0.50, 0.70],
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/three_d_probe/results_depth_geometry",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nInput 3D probe: {args.input}")
    s1 = np.load(args.input, allow_pickle=True)
    print(f"Input depth baseline: {args.stage2}\n")

    required = ["targets_8d", "scenes", "variants", "frames"]
    for key in required:
        if key not in s1:
            raise ValueError(f"Missing key in 3D probe file: {key}")

    n_total = len(s1["targets_8d"])
    if "centers" in s1:
        print("  Found centers key: using centers from probe output.")
        centers = s1["centers"].astype(np.int32)
    elif "boxes_xyxy" in s1:
        print("  Missing centers; deriving centers from boxes_xyxy.")
        centers = _to_xy_center_from_xyxy(s1["boxes_xyxy"])
    else:
        raise ValueError("Missing key in 3D probe file: centers (or fallback boxes_xyxy)")

    scenes = s1["scenes"].astype(str)
    variants = s1["variants"].astype(str)
    frames = s1["frames"].astype(int)
    targets_8d = s1["targets_8d"].astype(np.float32)
    if "scores" in s1:
        conf_scores = s1["scores"].astype(np.float32)
    else:
        print("  Missing key in 3D probe file: scores -> using ones.")
        conf_scores = np.ones(n_total, dtype=np.float32)
    y_size_full = targets_8d[:, 3:6]
    y_yaw_sincos_full = targets_8d[:, 6:8]

    print(f"  Model: {str(s1['extractor_name'])}")
    print(f"  Samples: {n_total}")
    print(f"  Target dim: {targets_8d.shape[1]}")
    print(f"  Split mode: {args.split_mode}")

    stage1_indices = s1.get("stage1_indices", np.arange(n_total))
    n_stage1 = int(np.max(stage1_indices) + 1) if len(stage1_indices) > 0 else 0

    s2 = np.load(args.stage2, allow_pickle=True)
    base_full = resolve_depth_array(s2, n_stage1, np.asarray(stage1_indices, dtype=np.int64))
    base_name = str(s2.get("baseline_model_name", s2.get("da_model_name", "unknown")))
    base_backend = str(s2.get("baseline_backend", s2.get("da_backend", "unknown")))
    print(f"  Baseline: {base_backend} / {base_name}")

    if len(base_full) != len(targets_8d):
        raise ValueError(
            f"Aligned stage2 depth length {len(base_full)} does not match 3D probe length {len(targets_8d)}."
        )
    stage2_for_probe = base_full

    valid = np.isfinite(stage2_for_probe) & (stage2_for_probe > 0.0)
    valid &= np.isfinite(targets_8d).all(axis=1)
    n_valid = int(valid.sum())
    print(f"  Valid depth samples: {n_valid}/{n_total}")
    if n_valid == 0:
        raise ValueError("No valid depth samples to evaluate.")

    centers = centers[valid]
    scenes = scenes[valid]
    variants = variants[valid]
    frames = frames[valid]
    y_size = y_size_full[valid]
    y_yaw_sincos = y_yaw_sincos_full[valid]
    targets_8d = targets_8d[valid]
    conf_scores = conf_scores[valid]
    stage2_for_probe = stage2_for_probe[valid]

    if args.split_mode == "scene":
        train_idx, test_idx = build_scene_split(scenes, args.train_scenes, args.test_scenes)
        print(f"  Train scenes: {', '.join(args.train_scenes)}")
        print(f"  Test scenes: {', '.join(args.test_scenes)}")
    else:
        train_idx, test_idx = build_random_split(len(targets_8d), args.test_size, args.seed)
        print(f"  Test fraction: {args.test_size:.2f}")

    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Empty train/test split. Adjust split options.")

    size_prior = build_size_prior(y_size, args.size_prior, train_idx)
    yaw_prior = build_yaw_prior(args.yaw_prior, y_yaw_sincos, train_idx)
    print(f"  Size prior ({args.size_prior}): {size_prior}")
    print(f"  Yaw prior ({args.yaw_prior}): {yaw_prior:.6f} rad")

    calib_cache = build_scene_k_cache(args.data_root, scenes, variants)
    pred_8d = np.zeros_like(targets_8d, dtype=np.float32)
    invalid_idx = []

    for i in range(len(targets_8d)):
        k_map = calib_cache[(str(scenes[i]), str(variants[i]))]
        k = k_map.get(int(frames[i])) if isinstance(k_map, dict) else None
        if k is None or len(k) < 4 or not np.isfinite(k).all():
            invalid_idx.append(i)
            continue

        fx, fy, cx, cy = [float(v) for v in k]
        if fx <= 0 or fy <= 0:
            invalid_idx.append(i)
            continue

        z = float(stage2_for_probe[i])
        u = float(centers[i, 0])
        v = float(centers[i, 1])
        pred_8d[i, 0] = (u - cx) * z / fx
        pred_8d[i, 1] = (v - cy) * z / fy
        pred_8d[i, 2] = z
        pred_8d[i, 3:6] = size_prior
        pred_8d[i, 6] = float(np.sin(yaw_prior))
        pred_8d[i, 7] = float(np.cos(yaw_prior))

    if invalid_idx:
        keep = np.ones(len(pred_8d), dtype=bool)
        keep[invalid_idx] = False
        if keep.sum() != len(pred_8d):
            pred_8d = pred_8d[keep]
            targets_8d = targets_8d[keep]
            conf_scores = conf_scores[keep]
            if args.split_mode == "scene":
                train_idx, test_idx = build_scene_split(
                    scenes[keep], args.train_scenes, args.test_scenes,
                )
            else:
                train_idx, test_idx = build_random_split(len(pred_8d), args.test_size, args.seed)
            print(
                f"  [WARN] Removed {len(invalid_idx)} invalid geometry samples "
                f"(missing/invalid calibration)."
            )

    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Empty split after removing invalid calibration samples.")

    y_true_test = targets_8d[test_idx]
    y_pred_test = pred_8d[test_idx]
    test_scores = conf_scores[test_idx]

    met = evaluate_prediction(y_true_test, y_pred_test)
    met.update(
        compute_ap3d_metrics(
            y_true_test, y_pred_test, test_scores, args.ap3d_thresholds,
        )
    )
    met.update(
        compute_ap3d_metrics_with_gt_yaw(
            y_true_test, y_pred_test, test_scores, args.ap3d_thresholds,
        )
    )

    print(f"  Yaw target: {str(s1['yaw_target'])}")
    print(f"  Train detections: {len(train_idx)}")
    print(f"  Test detections:  {len(test_idx)}")
    print(f"  center MAE/RMSE (m): {met['center_mae_m']:.4f} / {met['center_rmse_m']:.4f}")
    print(f"  size   MAE/RMSE (m): {met['size_mae_m']:.4f} / {met['size_rmse_m']:.4f}")
    print(f"  yaw    MAE/RMSE (d): {met['yaw_mae_deg']:.4f} / {met['yaw_rmse_deg']:.4f}")
    print(
        f"  yaw(pi-sym) MAE/RMSE (d): "
        f"{met['yaw_pi_sym_mae_deg']:.4f} / {met['yaw_pi_sym_rmse_deg']:.4f}"
    )
    print(f"  3D IoU mean/med: {met['iou3d_mean']:.4f} / {met['iou3d_median']:.4f}")
    print(
        f"  3D IoU (GT yaw) mean/med: "
        f"{met['iou3d_gt_yaw_mean']:.4f} / {met['iou3d_gt_yaw_median']:.4f}"
    )
    for t in args.ap3d_thresholds:
        print(
            f"  AP3D@{t:.2f}: {met[f'ap3d@{t:.2f}']:.4f} "
            f"(match={met[f'match@{t:.2f}']:.4f})"
        )
        print(
            f"  AP3D(GT yaw)@{t:.2f}: {met[f'ap3d_gt_yaw@{t:.2f}']:.4f} "
            f"(match={met[f'match_gt_yaw@{t:.2f}']:.4f})"
        )

    out = {
        "model": str(s1["extractor_name"]),
        "three_d_probe_input": os.path.abspath(args.input),
        "stage2_input": os.path.abspath(args.stage2),
        "stage2_backend": base_backend,
        "stage2_model": base_name,
        "split_mode": args.split_mode,
        "test_size": float(args.test_size),
        "train_scenes": args.train_scenes if args.split_mode == "scene" else None,
        "test_scenes": args.test_scenes if args.split_mode == "scene" else None,
        "size_prior": args.size_prior,
        "yaw_prior": args.yaw_prior,
        "size_prior_value": size_prior.tolist(),
        "yaw_prior_value_rad": float(yaw_prior),
        "n_total_after_valid": int(len(targets_8d)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "metrics": met,
    }

    out_path = os.path.join(args.output_dir, "three_d_depth_geometry_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved: {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()
