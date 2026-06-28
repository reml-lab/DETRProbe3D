"""
Evaluate 3D regression probes on VKITTI2 object targets.

Trains a linear probe on query embeddings to predict 8D 3D targets:
    [X, Y, Z, w, h, l, sin(yaw), cos(yaw)]

Primary evaluation is all-in-one regression; reported metrics are split into:
    - center: MAE / RMSE in meters
    - size: MAE / RMSE in meters
    - orientation: angular MAE / RMSE in degrees

Optionally compares with geometric baseline (normalized 2D bbox features).

Usage:
    python -m experiments.three_d_probe.vkitti.evaluate \
        --input outputs/three_d_probe/three_d_probe_deformable-detr.npz
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

from core.probes.linear_probe import train_probe
from core.utils.iou_3d import batch_iou3d_yaw_bottom_center


DEFAULT_TRAIN_SCENES = ["Scene01", "Scene02", "Scene06"]
DEFAULT_TEST_SCENES = ["Scene18", "Scene20"]


def build_scene_split(
    scenes: np.ndarray,
    train_scenes: List[str],
    test_scenes: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute train/test index arrays from per-detection scene labels."""
    train_idx = np.where(np.isin(scenes, list(set(train_scenes))))[0]
    test_idx = np.where(np.isin(scenes, list(set(test_scenes))))[0]
    return train_idx, test_idx


def build_random_split(
    n_samples: int,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random train/test split indices with reproducible seed."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0,1), got {test_size}")
    n_test = int(round(n_samples * test_size))
    n_test = max(1, min(n_samples - 1, n_test))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_samples)
    test_idx = np.sort(perm[:n_test]).astype(np.int64)
    train_idx = np.sort(perm[n_test:]).astype(np.int64)
    return train_idx, test_idx


def build_bbox_features(boxes_xyxy: np.ndarray, img_hw: np.ndarray) -> np.ndarray:
    """Build normalized geometric features [cx, cy, w, h] from bboxes."""
    x1 = boxes_xyxy[:, 0].astype(np.float32)
    y1 = boxes_xyxy[:, 1].astype(np.float32)
    x2 = boxes_xyxy[:, 2].astype(np.float32)
    y2 = boxes_xyxy[:, 3].astype(np.float32)

    img_h = img_hw[:, 0].astype(np.float32)
    img_w = img_hw[:, 1].astype(np.float32)

    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h

    return np.stack([cx, cy, w, h], axis=-1)


def zscore_by_train_split(
    X: np.ndarray, train_idx: np.ndarray, eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score normalize features using train split statistics only."""
    mu = X[train_idx].mean(axis=0, keepdims=True)
    sigma = X[train_idx].std(axis=0, keepdims=True)
    sigma = np.where(sigma < eps, 1.0, sigma)
    Xn = (X - mu) / sigma
    return Xn.astype(np.float32), mu.squeeze(0), sigma.squeeze(0)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def orientation_metrics_deg(
    y_true_sincos: np.ndarray, y_pred_sincos: np.ndarray,
) -> Dict[str, float]:
    """Compute angular metrics in degrees from sin/cos predictions.

    Returns both:
      - raw angle error (wrap-aware)
      - pi-symmetric error (treats theta and theta+pi as equivalent)
    """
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

    # pi-symmetric error: front/back ambiguity tolerant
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

    metrics = {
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
    return metrics


def _to_box7(y_8d: np.ndarray) -> np.ndarray:
    """Convert [N,8] target/pred array to [N,7] (x,y,z,w,h,l,yaw)."""
    yaw = np.arctan2(y_8d[:, 6], y_8d[:, 7]).reshape(-1, 1)
    return np.concatenate([y_8d[:, 0:6], yaw], axis=1).astype(np.float32)


def compute_ap3d_metrics(
    y_true_8d: np.ndarray,
    y_pred_8d: np.ndarray,
    conf_scores: np.ndarray,
    thresholds: List[float],
) -> Dict[str, float]:
    """Compute paired 3D IoU stats and AP3D@threshold.

    Note:
        This is a paired AP proxy for the current pipeline (one prediction per
        sample after matching), not a full detector benchmark AP.
    """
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
        # If all labels are one class, AP is degenerate; still return a stable value.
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
    """Ablation #1: use GT yaw with predicted center/size for 3D IoU/AP3D."""
    gt_box7 = _to_box7(y_true_8d)
    pred_box7 = _to_box7(y_pred_8d)
    pred_box7[:, 6] = gt_box7[:, 6]  # overwrite yaw with GT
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


def train_and_eval_all_in_one(
    features: np.ndarray,
    targets_8d: np.ndarray,
    split: Tuple[np.ndarray, np.ndarray],
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    probe: str = "linear",
    hidden_dim: int = 256,
) -> Dict[str, float]:
    """Train one 8D head and evaluate center/size/yaw metrics."""
    result = train_probe(
        features, targets_8d,
        output_dim=8,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        lr=lr,
        loss_fn="mse",
        split_indices=split,
        probe=probe,
        hidden_dim=hidden_dim,
    )
    return evaluate_prediction(result["y_true"], result["y_pred"])


def train_and_eval_separate(
    features: np.ndarray,
    targets_8d: np.ndarray,
    split: Tuple[np.ndarray, np.ndarray],
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    probe: str = "linear",
    hidden_dim: int = 256,
) -> Dict[str, float]:
    """Train three independent heads: center(3), size(3), yaw_sincos(2)."""
    center = targets_8d[:, 0:3]
    size = targets_8d[:, 3:6]
    ori = targets_8d[:, 6:8]

    center_result = train_probe(
        features, center,
        output_dim=3,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        lr=lr,
        loss_fn="mse",
        split_indices=split,
        probe=probe,
        hidden_dim=hidden_dim,
    )
    size_result = train_probe(
        features, size,
        output_dim=3,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        lr=lr,
        loss_fn="mse",
        split_indices=split,
        probe=probe,
        hidden_dim=hidden_dim,
    )
    ori_result = train_probe(
        features, ori,
        output_dim=2,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        lr=lr,
        loss_fn="angular",
        split_indices=split,
        probe=probe,
        hidden_dim=hidden_dim,
    )

    # Keep metric keys consistent with all-in-one mode (includes per-axis MAE).
    y_true_8d = np.concatenate(
        [center_result["y_true"], size_result["y_true"], ori_result["y_true"]], axis=1,
    )
    y_pred_8d = np.concatenate(
        [center_result["y_pred"], size_result["y_pred"], ori_result["y_pred"]], axis=1,
    )
    return evaluate_prediction(y_true_8d, y_pred_8d)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VKITTI2 3D probe from DETR embeddings",
    )
    parser.add_argument(
        "--input", type=str, nargs="+", required=True,
        help="Input .npz files from experiments.three_d_probe.extract",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--use_calib_concat", action="store_true",
        help="Concatenate per-sample calibration features to embeddings.",
    )
    parser.add_argument(
        "--zscore_features", action="store_true",
        help="Apply z-score normalization to features using train split stats.",
    )
    parser.add_argument(
        "--mode", type=str, default="all",
        choices=["all", "separate", "both"],
        help=(
            "Probe training mode: "
            "'all' = single 8D head, "
            "'separate' = independent heads for center/size/yaw, "
            "'both' = run both."
        ),
    )
    parser.add_argument(
        "--split_mode", type=str, default="random",
        choices=["random", "scene"],
        help="Train/test split mode. 'random' uses random 8:2 by default.",
    )
    parser.add_argument(
        "--test_size", type=float, default=0.2,
        help="Test fraction for random split mode.",
    )
    parser.add_argument(
        "--train_scenes", type=str, nargs="+", default=None,
        help="Scenes for training (default: Scene01 Scene02 Scene06).",
    )
    parser.add_argument(
        "--test_scenes", type=str, nargs="+", default=None,
        help="Scenes for testing (default: Scene18 Scene20).",
    )
    parser.add_argument(
        "--no_geometric", action="store_true",
        help="Skip geometric (bbox-only) baseline.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/three_d_probe/results",
    )
    parser.add_argument(
        "--ap3d_thresholds", type=float, nargs="+", default=[0.25, 0.50, 0.70],
        help="3D IoU thresholds for AP3D/match reporting.",
    )
    parser.add_argument(
        "--probe", type=str, default="linear", choices=["linear", "mlp"],
        help="Probe architecture: 'linear' or 'mlp' (2-layer with ReLU).",
    )
    parser.add_argument("--hidden_dim", type=int, default=256)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    all_results: Dict[str, dict] = {}

    for input_path in args.input:
        print(f"\n{'='*70}")
        print(f"Input: {input_path}")
        print(f"{'='*70}")

        data = np.load(input_path, allow_pickle=True)
        embeddings = data["embeddings"]
        targets_8d = data["targets_8d"]
        scenes = data["scenes"]
        name = str(data["extractor_name"])
        yaw_target = str(data["yaw_target"]) if "yaw_target" in data else "ry"
        if "scores" in data and len(data["scores"]) == len(embeddings):
            conf_scores = data["scores"].astype(np.float32)
        else:
            conf_scores = np.ones(len(embeddings), dtype=np.float32)

        print(f"  Model: {name}")
        print(f"  Samples: {len(embeddings)}")
        print(f"  Embedding dim: {embeddings.shape[1]}")
        print(f"  Target dim: {targets_8d.shape[1]}")
        print(f"  Yaw target: {yaw_target}")
        print(f"  LR: {args.lr}")

        if args.use_calib_concat:
            if "calib_features" not in data:
                raise ValueError(
                    "No calib_features in input file. Re-run extract with --include_calib.",
                )
            calib = data["calib_features"].astype(np.float32)
            if calib.ndim != 2 or len(calib) != len(embeddings):
                raise ValueError("Invalid calib_features shape in input file.")
            model_features = np.concatenate([embeddings, calib], axis=1)
            print(f"  Calib feature dim: {calib.shape[1]}")
            print(f"  Model input dim (emb+calib): {model_features.shape[1]}")
        else:
            model_features = embeddings

        unique_scenes = sorted(set(scenes))
        print(f"  Available scenes: {', '.join(unique_scenes)}")

        train_scenes = None
        test_scenes = None
        if args.split_mode == "scene":
            train_scenes = args.train_scenes or DEFAULT_TRAIN_SCENES
            test_scenes = args.test_scenes or DEFAULT_TEST_SCENES
            print("  Split mode: scene")
            print(f"  Train scenes: {', '.join(train_scenes)}")
            print(f"  Test scenes:  {', '.join(test_scenes)}")
            train_idx, test_idx = build_scene_split(scenes, train_scenes, test_scenes)
        else:
            print("  Split mode: random")
            print(f"  Test fraction: {args.test_size:.2f}")
            train_idx, test_idx = build_random_split(len(embeddings), args.test_size, args.seed)

        split = (train_idx, test_idx)

        print(f"  Train detections: {len(train_idx)}")
        print(f"  Test detections:  {len(test_idx)}")
        if len(train_idx) == 0 or len(test_idx) == 0:
            print("  [ERROR] Empty train or test set. Check scene names.")
            continue

        if args.zscore_features:
            model_features, mu, sigma = zscore_by_train_split(model_features, train_idx)
            print(f"  Applied z-score normalization to model features (dim={model_features.shape[1]}).")
            print(f"    mean(abs(mu))={np.mean(np.abs(mu)):.4f}, mean(sigma)={np.mean(sigma):.4f}")

        emb_metrics_all = None
        emb_metrics_sep = None
        geo_metrics_all = None
        geo_metrics_sep = None

        if args.mode in ("all", "both"):
            print("\n  --- Embedding probe (all-in-one 8D regression) ---")
            emb_result_all = train_probe(
                model_features, targets_8d,
                output_dim=8,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                lr=args.lr,
                loss_fn="mse",
                split_indices=split,
                probe=args.probe,
                hidden_dim=args.hidden_dim,
            )
            test_scores_all = conf_scores[emb_result_all["test_indices"]]
            emb_metrics_all = evaluate_prediction(emb_result_all["y_true"], emb_result_all["y_pred"])
            emb_ap3d_all = compute_ap3d_metrics(
                emb_result_all["y_true"], emb_result_all["y_pred"], test_scores_all, args.ap3d_thresholds,
            )
            emb_metrics_all.update(emb_ap3d_all)
            emb_metrics_all.update(
                compute_ap3d_metrics_with_gt_yaw(
                    emb_result_all["y_true"], emb_result_all["y_pred"], test_scores_all, args.ap3d_thresholds,
                ),
            )
            for k, v in emb_metrics_all.items():
                print(f"    {k:<16}: {v:.4f}")

        if args.mode in ("separate", "both"):
            print("\n  --- Embedding probe (separate heads: center/size/yaw) ---")
            emb_metrics_sep = train_and_eval_separate(
                model_features, targets_8d, split,
                epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, lr=args.lr,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            # AP3D needs paired predictions; re-run once to fetch per-sample predictions.
            # Build pseudo 8D by stitching three separate predictions on identical split.
            center_res = train_probe(
                model_features, targets_8d[:, 0:3], output_dim=3,
                epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                lr=args.lr, loss_fn="mse", split_indices=split,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            size_res = train_probe(
                model_features, targets_8d[:, 3:6], output_dim=3,
                epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                lr=args.lr, loss_fn="mse", split_indices=split,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            yaw_res = train_probe(
                model_features, targets_8d[:, 6:8], output_dim=2,
                epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                lr=args.lr, loss_fn="angular", split_indices=split,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            y_true_sep = np.concatenate(
                [center_res["y_true"], size_res["y_true"], yaw_res["y_true"]], axis=1,
            )
            y_pred_sep = np.concatenate(
                [center_res["y_pred"], size_res["y_pred"], yaw_res["y_pred"]], axis=1,
            )
            test_scores_sep = conf_scores[center_res["test_indices"]]
            emb_ap3d_sep = compute_ap3d_metrics(
                y_true_sep, y_pred_sep, test_scores_sep, args.ap3d_thresholds,
            )
            emb_metrics_sep.update(emb_ap3d_sep)
            emb_metrics_sep.update(
                compute_ap3d_metrics_with_gt_yaw(
                    y_true_sep, y_pred_sep, test_scores_sep, args.ap3d_thresholds,
                ),
            )
            for k, v in emb_metrics_sep.items():
                print(f"    {k:<16}: {v:.4f}")

        has_bbox = "boxes_xyxy" in data and "img_hw" in data and len(data["img_hw"]) > 0
        if has_bbox and not args.no_geometric:
            bbox_features = build_bbox_features(data["boxes_xyxy"], data["img_hw"])
            if args.zscore_features:
                bbox_features, _, _ = zscore_by_train_split(bbox_features, train_idx)
                print("  Applied z-score normalization to geometric bbox features.")

            if args.mode in ("all", "both"):
                print("\n  --- Geometric baseline (bbox -> 8D all-in-one) ---")
                geo_result_all = train_probe(
                    bbox_features, targets_8d,
                    output_dim=8,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    seed=args.seed,
                    lr=args.lr,
                    loss_fn="mse_angular_yaw",
                    split_indices=split,
                    probe=args.probe,
                    hidden_dim=args.hidden_dim,
                )
                test_scores_geo_all = conf_scores[geo_result_all["test_indices"]]
                geo_metrics_all = evaluate_prediction(geo_result_all["y_true"], geo_result_all["y_pred"])
                geo_ap3d_all = compute_ap3d_metrics(
                    geo_result_all["y_true"], geo_result_all["y_pred"], test_scores_geo_all, args.ap3d_thresholds,
                )
                geo_metrics_all.update(geo_ap3d_all)
                geo_metrics_all.update(
                    compute_ap3d_metrics_with_gt_yaw(
                        geo_result_all["y_true"], geo_result_all["y_pred"], test_scores_geo_all, args.ap3d_thresholds,
                    ),
                )
                for k, v in geo_metrics_all.items():
                    print(f"    {k:<16}: {v:.4f}")

            if args.mode in ("separate", "both"):
                print("\n  --- Geometric baseline (bbox -> separate heads) ---")
                geo_metrics_sep = train_and_eval_separate(
                    bbox_features, targets_8d, split,
                    epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, lr=args.lr,
                    probe=args.probe, hidden_dim=args.hidden_dim,
                )
                center_res = train_probe(
                    bbox_features, targets_8d[:, 0:3], output_dim=3,
                    epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                    lr=args.lr, loss_fn="mse", split_indices=split,
                    probe=args.probe, hidden_dim=args.hidden_dim,
                )
                size_res = train_probe(
                    bbox_features, targets_8d[:, 3:6], output_dim=3,
                    epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                    lr=args.lr, loss_fn="mse", split_indices=split,
                    probe=args.probe, hidden_dim=args.hidden_dim,
                )
                yaw_res = train_probe(
                    bbox_features, targets_8d[:, 6:8], output_dim=2,
                    epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                    lr=args.lr, loss_fn="angular", split_indices=split,
                    probe=args.probe, hidden_dim=args.hidden_dim,
                )
                y_true_sep = np.concatenate(
                    [center_res["y_true"], size_res["y_true"], yaw_res["y_true"]], axis=1,
                )
                y_pred_sep = np.concatenate(
                    [center_res["y_pred"], size_res["y_pred"], yaw_res["y_pred"]], axis=1,
                )
                test_scores_geo_sep = conf_scores[center_res["test_indices"]]
                geo_ap3d_sep = compute_ap3d_metrics(
                    y_true_sep, y_pred_sep, test_scores_geo_sep, args.ap3d_thresholds,
                )
                geo_metrics_sep.update(geo_ap3d_sep)
                geo_metrics_sep.update(
                    compute_ap3d_metrics_with_gt_yaw(
                        y_true_sep, y_pred_sep, test_scores_geo_sep, args.ap3d_thresholds,
                    ),
                )
                for k, v in geo_metrics_sep.items():
                    print(f"    {k:<16}: {v:.4f}")
        elif not args.no_geometric:
            print("  [WARN] No bbox data available; skipping geometric baseline.")

        primary_emb = emb_metrics_sep if args.mode in ("separate", "both") else emb_metrics_all
        primary_geo = geo_metrics_sep if args.mode in ("separate", "both") else geo_metrics_all

        all_results[name] = {
            "model": name,
            "n_samples": int(len(embeddings)),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "split_mode": args.split_mode,
            "test_size": float(args.test_size),
            "train_scenes": train_scenes,
            "test_scenes": test_scenes,
            "yaw_target": yaw_target,
            "mode": args.mode,
            "use_calib_concat": bool(args.use_calib_concat),
            "zscore_features": bool(args.zscore_features),
            "embedding_probe": primary_emb,
            "geometric_probe": primary_geo,
            "embedding_probe_all_in_one": emb_metrics_all,
            "embedding_probe_separate": emb_metrics_sep,
            "geometric_probe_all_in_one": geo_metrics_all,
            "geometric_probe_separate": geo_metrics_sep,
        }

        print(f"\n  {'='*50}")
        print(f"  Summary: {name}")
        print(f"  {'='*50}")
        if emb_metrics_all is not None:
            print("    Embedding probe (all-in-one):")
            print(f"      center MAE/RMSE (m): {emb_metrics_all['center_mae_m']:.4f} / "
                  f"{emb_metrics_all['center_rmse_m']:.4f}")
            print(f"      size   MAE/RMSE (m): {emb_metrics_all['size_mae_m']:.4f} / "
                  f"{emb_metrics_all['size_rmse_m']:.4f}")
            print(f"      yaw    MAE/RMSE (d): {emb_metrics_all['yaw_mae_deg']:.4f} / "
                  f"{emb_metrics_all['yaw_rmse_deg']:.4f}")
            print(f"      yaw(pi-sym) MAE/RMSE (d): {emb_metrics_all['yaw_pi_sym_mae_deg']:.4f} / "
                  f"{emb_metrics_all['yaw_pi_sym_rmse_deg']:.4f}")
            print(f"      3D IoU mean/med: {emb_metrics_all['iou3d_mean']:.4f} / "
                  f"{emb_metrics_all['iou3d_median']:.4f}")
            print(f"      3D IoU (GT yaw) mean/med: {emb_metrics_all['iou3d_gt_yaw_mean']:.4f} / "
                  f"{emb_metrics_all['iou3d_gt_yaw_median']:.4f}")
            for t in args.ap3d_thresholds:
                print(f"      AP3D@{t:.2f}: {emb_metrics_all[f'ap3d@{t:.2f}']:.4f} "
                      f"(match={emb_metrics_all[f'match@{t:.2f}']:.4f})")
                print(f"      AP3D(GT yaw)@{t:.2f}: {emb_metrics_all[f'ap3d_gt_yaw@{t:.2f}']:.4f} "
                      f"(match={emb_metrics_all[f'match_gt_yaw@{t:.2f}']:.4f})")
        if emb_metrics_sep is not None:
            print("    Embedding probe (separate):")
            print(f"      center MAE/RMSE (m): {emb_metrics_sep['center_mae_m']:.4f} / "
                  f"{emb_metrics_sep['center_rmse_m']:.4f}")
            print(f"      size   MAE/RMSE (m): {emb_metrics_sep['size_mae_m']:.4f} / "
                  f"{emb_metrics_sep['size_rmse_m']:.4f}")
            print(f"      yaw    MAE/RMSE (d): {emb_metrics_sep['yaw_mae_deg']:.4f} / "
                  f"{emb_metrics_sep['yaw_rmse_deg']:.4f}")
            print(f"      yaw(pi-sym) MAE/RMSE (d): {emb_metrics_sep['yaw_pi_sym_mae_deg']:.4f} / "
                  f"{emb_metrics_sep['yaw_pi_sym_rmse_deg']:.4f}")
            print(f"      3D IoU mean/med: {emb_metrics_sep['iou3d_mean']:.4f} / "
                  f"{emb_metrics_sep['iou3d_median']:.4f}")
            print(f"      3D IoU (GT yaw) mean/med: {emb_metrics_sep['iou3d_gt_yaw_mean']:.4f} / "
                  f"{emb_metrics_sep['iou3d_gt_yaw_median']:.4f}")
            for t in args.ap3d_thresholds:
                print(f"      AP3D@{t:.2f}: {emb_metrics_sep[f'ap3d@{t:.2f}']:.4f} "
                      f"(match={emb_metrics_sep[f'match@{t:.2f}']:.4f})")
                print(f"      AP3D(GT yaw)@{t:.2f}: {emb_metrics_sep[f'ap3d_gt_yaw@{t:.2f}']:.4f} "
                      f"(match={emb_metrics_sep[f'match_gt_yaw@{t:.2f}']:.4f})")

        if geo_metrics_all is not None:
            print("    Geometric probe (all-in-one):")
            print(f"      center MAE/RMSE (m): {geo_metrics_all['center_mae_m']:.4f} / "
                  f"{geo_metrics_all['center_rmse_m']:.4f}")
            print(f"      size   MAE/RMSE (m): {geo_metrics_all['size_mae_m']:.4f} / "
                  f"{geo_metrics_all['size_rmse_m']:.4f}")
            print(f"      yaw    MAE/RMSE (d): {geo_metrics_all['yaw_mae_deg']:.4f} / "
                  f"{geo_metrics_all['yaw_rmse_deg']:.4f}")
            print(f"      yaw(pi-sym) MAE/RMSE (d): {geo_metrics_all['yaw_pi_sym_mae_deg']:.4f} / "
                  f"{geo_metrics_all['yaw_pi_sym_rmse_deg']:.4f}")
            print(f"      3D IoU mean/med: {geo_metrics_all['iou3d_mean']:.4f} / "
                  f"{geo_metrics_all['iou3d_median']:.4f}")
            print(f"      3D IoU (GT yaw) mean/med: {geo_metrics_all['iou3d_gt_yaw_mean']:.4f} / "
                  f"{geo_metrics_all['iou3d_gt_yaw_median']:.4f}")
            for t in args.ap3d_thresholds:
                print(f"      AP3D@{t:.2f}: {geo_metrics_all[f'ap3d@{t:.2f}']:.4f} "
                      f"(match={geo_metrics_all[f'match@{t:.2f}']:.4f})")
                print(f"      AP3D(GT yaw)@{t:.2f}: {geo_metrics_all[f'ap3d_gt_yaw@{t:.2f}']:.4f} "
                      f"(match={geo_metrics_all[f'match_gt_yaw@{t:.2f}']:.4f})")
        if geo_metrics_sep is not None:
            print("    Geometric probe (separate):")
            print(f"      center MAE/RMSE (m): {geo_metrics_sep['center_mae_m']:.4f} / "
                  f"{geo_metrics_sep['center_rmse_m']:.4f}")
            print(f"      size   MAE/RMSE (m): {geo_metrics_sep['size_mae_m']:.4f} / "
                  f"{geo_metrics_sep['size_rmse_m']:.4f}")
            print(f"      yaw    MAE/RMSE (d): {geo_metrics_sep['yaw_mae_deg']:.4f} / "
                  f"{geo_metrics_sep['yaw_rmse_deg']:.4f}")
            print(f"      yaw(pi-sym) MAE/RMSE (d): {geo_metrics_sep['yaw_pi_sym_mae_deg']:.4f} / "
                  f"{geo_metrics_sep['yaw_pi_sym_rmse_deg']:.4f}")
            print(f"      3D IoU mean/med: {geo_metrics_sep['iou3d_mean']:.4f} / "
                  f"{geo_metrics_sep['iou3d_median']:.4f}")
            print(f"      3D IoU (GT yaw) mean/med: {geo_metrics_sep['iou3d_gt_yaw_mean']:.4f} / "
                  f"{geo_metrics_sep['iou3d_gt_yaw_median']:.4f}")
            for t in args.ap3d_thresholds:
                print(f"      AP3D@{t:.2f}: {geo_metrics_sep[f'ap3d@{t:.2f}']:.4f} "
                      f"(match={geo_metrics_sep[f'match@{t:.2f}']:.4f})")
                print(f"      AP3D(GT yaw)@{t:.2f}: {geo_metrics_sep[f'ap3d_gt_yaw@{t:.2f}']:.4f} "
                      f"(match={geo_metrics_sep[f'match_gt_yaw@{t:.2f}']:.4f})")
        print(f"  {'='*50}")

    if len(all_results) > 1:
        print(f"\n{'='*86}")
        print("Cross-model 3D probe comparison (Embedding probe)")
        print(f"{'='*86}")
        print(f"  {'Model':<25} {'Ctr MAE':>10} {'Ctr RMSE':>10} "
              f"{'Size MAE':>10} {'Size RMSE':>10} {'Yaw MAE':>10} {'YawPi MAE':>10}")
        print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        for name, res in all_results.items():
            m = res["embedding_probe"]
            if m is None:
                continue
            print(f"  {name:<25} {m['center_mae_m']:>10.3f} {m['center_rmse_m']:>10.3f} "
                  f"{m['size_mae_m']:>10.3f} {m['size_rmse_m']:>10.3f} "
                  f"{m['yaw_mae_deg']:>10.3f} {m['yaw_pi_sym_mae_deg']:>10.3f}")
        print(f"{'='*86}")

    json_path = os.path.join(args.output_dir, "three_d_probe_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved: {json_path}")
    print("Done.")


if __name__ == "__main__":
    main()
