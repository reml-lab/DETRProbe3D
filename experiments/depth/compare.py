"""
Stage 3: Train probes and compare with Depth Anything.

Loads Stage 1 + optional Stage 2, trains probes, generates comparison
metrics and plots. Supports multiple Stage 1 files for multi-variant comparison.

When Stage 1 files contain bounding box data (boxes_xyxy, img_hw), a geometric
baseline probe is automatically trained using only [cx, cy, w, h] (normalized)
to quantify how much depth information comes from box geometry alone vs. the
learned query embeddings.

Usage:
    # Single model + DA
    python -m experiments.depth.compare \
        --stage1 outputs/depth/stage1_rtdetr_v2_r50vd.npz \
        --stage2 outputs/depth/stage2_da_depth.npz

    # Multiple DETR variants
    python -m experiments.depth.compare \
        --stage1 outputs/depth/stage1_rtdetr_v2_r50vd.npz \
                 outputs/depth/stage1_rtdetr_v2_r101vd.npz \
        --stage2 outputs/depth/stage2_da_depth.npz

    # Disable geometric baseline
    python -m experiments.depth.compare \
        --stage1 outputs/depth/stage1_rtdetr_v2_r50vd.npz \
        --no_geometric

    # Non-linear probe (MLP)
    python -m experiments.depth.compare \
        --stage1 outputs/depth/stage1_rtdetr_v2_r50vd.npz \
        --probe mlp --hidden_dim 512
"""

import argparse
import csv
import json
import os
import re
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

from core.probes.checkpoint import probe_checkpoint_name, save_probe_checkpoint
from core.probes.linear_probe import train_probe
from core.utils.metrics import depth_metrics, print_metrics_table
from core.utils.plotting import save_all_comparison_plots


def build_bbox_features(boxes_xyxy: np.ndarray, img_hw: np.ndarray) -> np.ndarray:
    """Build normalized geometric features from bounding boxes.

    Constructs a 4-dimensional feature vector per detection:
        [cx_norm, cy_norm, w_norm, h_norm]
    where each coordinate is normalized by the source image dimensions.

    This serves as a baseline to test whether depth can be predicted
    purely from object location and size (e.g. "bigger box = closer").

    Args:
        boxes_xyxy: Bounding boxes [N, 4] in pixel coords (x1, y1, x2, y2).
        img_hw: Per-detection image dimensions [N, 2] as (height, width).

    Returns:
        Normalized bbox features [N, 4] as float32.
    """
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


def fit_affine_depth_map(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    """Fit y_true ~= a * y_pred + b with least squares."""
    y_true = np.asarray(y_true).astype(np.float64).flatten()
    y_pred = np.asarray(y_pred).astype(np.float64).flatten()

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if valid.sum() < 2:
        return 1.0, 0.0

    x = y_pred[valid]
    y = y_true[valid]
    A = np.stack([x, np.ones_like(x)], axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = float(sol[0]), float(sol[1])
    return a, b


def safe_inverse(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Numerically safe signed inverse."""
    x = np.asarray(x, dtype=np.float64)
    denom = np.where(np.abs(x) < eps, np.nan, x)
    return 1.0 / denom


def infer_scene_from_rgb_path(rgb_path: str) -> str:
    """Extract VKITTI2 scene name (e.g., Scene01) from an RGB path."""
    norm = str(rgb_path).replace("\\", "/")
    match = re.search(r"/(Scene\d{2})/", norm)
    if match is None:
        raise ValueError(
            f"Could not infer scene from path: {rgb_path}. "
            "Expected VKITTI2-style path containing '/SceneXX/'.",
        )
    return match.group(1)


def build_scene_split_indices(
    rgb_paths: np.ndarray,
    train_scenes: List[str],
    test_scenes: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build train/test index arrays from per-detection scene names."""
    scenes = np.array([infer_scene_from_rgb_path(p) for p in rgb_paths], dtype=object)
    train_mask = np.isin(scenes, train_scenes)
    test_mask = np.isin(scenes, test_scenes)
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    if len(train_idx) == 0 or len(test_idx) == 0:
        available = sorted(set(scenes.tolist()))
        raise ValueError(
            "Scene split produced an empty train/test partition. "
            f"Available scenes: {available}, train={train_scenes}, test={test_scenes}",
        )
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def sanitize_feature_matrix(features: np.ndarray) -> np.ndarray:
    """Ensure probe inputs are finite float32 arrays."""
    x = np.asarray(features, dtype=np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def paired_t_test(metric_a: np.ndarray, metric_b: np.ndarray) -> Dict:
    """Two-sided paired t-test over per-instance metric values."""
    a = np.asarray(metric_a, dtype=np.float64).reshape(-1)
    b = np.asarray(metric_b, dtype=np.float64).reshape(-1)
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    diff = a - b
    if len(diff) < 2:
        return {
            "n": int(len(diff)),
            "mean_a": None,
            "mean_b": None,
            "mean_diff_a_minus_b": None,
            "t_statistic": None,
            "p_value_two_sided": None,
        }
    test = stats.ttest_rel(a, b, nan_policy="omit")
    return {
        "n": int(len(diff)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff_a_minus_b": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
        "t_statistic": float(test.statistic),
        "p_value_two_sided": float(test.pvalue),
    }


def per_instance_depth_values(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
    """Return per-instance values corresponding to the aggregate depth metrics."""
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    abs_error = np.abs(pred - true)
    abs_rel_percent = 100.0 * abs_error / np.maximum(np.abs(true), 1e-8)
    ratio = np.maximum(
        pred / np.maximum(true, 1e-8),
        true / np.maximum(pred, 1e-8),
    )
    delta1_success = (ratio < 1.25).astype(np.float64)
    return {
        "abs_error_m": abs_error,
        "abs_rel_percent": abs_rel_percent,
        "delta1_success": delta1_success,
    }


def save_paired_statistics(
    y_true: np.ndarray,
    all_results: Dict[str, Tuple[np.ndarray, Dict]],
    output_dir: str,
) -> None:
    """Save pairwise paired t-tests and per-instance errors for all methods."""
    method_values = {
        name: per_instance_depth_values(y_true, pred)
        for name, (pred, _) in all_results.items()
    }
    method_names = list(method_values.keys())
    metric_names = ["abs_error_m", "abs_rel_percent", "delta1_success"]

    pairwise_rows = []
    pairwise_json = {}
    for i, method_a in enumerate(method_names):
        for method_b in method_names[i + 1:]:
            pair_key = f"{method_a} vs {method_b}"
            pairwise_json[pair_key] = {}
            for metric_name in metric_names:
                test = paired_t_test(
                    method_values[method_a][metric_name],
                    method_values[method_b][metric_name],
                )
                pairwise_json[pair_key][metric_name] = test
                pairwise_rows.append({
                    "method_a": method_a,
                    "method_b": method_b,
                    "metric": metric_name,
                    **test,
                })

    json_path = os.path.join(output_dir, "paired_t_tests.json")
    with open(json_path, "w") as f:
        json.dump(pairwise_json, f, indent=2)

    csv_path = os.path.join(output_dir, "paired_t_tests.csv")
    fieldnames = [
        "method_a",
        "method_b",
        "metric",
        "n",
        "mean_a",
        "mean_b",
        "mean_diff_a_minus_b",
        "std_diff",
        "t_statistic",
        "p_value_two_sided",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pairwise_rows)

    instance_path = os.path.join(output_dir, "per_instance_errors.csv")
    with open(instance_path, "w", newline="") as f:
        fieldnames = ["instance", "gt_depth"]
        for method_name in method_names:
            safe_name = method_name.replace(" ", "_")
            fieldnames.extend([
                f"{safe_name}_pred",
                f"{safe_name}_abs_error_m",
                f"{safe_name}_abs_rel_percent",
                f"{safe_name}_delta1_success",
            ])
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, true_value in enumerate(np.asarray(y_true).reshape(-1)):
            row = {"instance": idx, "gt_depth": float(true_value)}
            for method_name, (pred, _) in all_results.items():
                safe_name = method_name.replace(" ", "_")
                vals = method_values[method_name]
                row[f"{safe_name}_pred"] = float(np.asarray(pred).reshape(-1)[idx])
                row[f"{safe_name}_abs_error_m"] = float(vals["abs_error_m"][idx])
                row[f"{safe_name}_abs_rel_percent"] = float(vals["abs_rel_percent"][idx])
                row[f"{safe_name}_delta1_success"] = float(vals["delta1_success"][idx])
            writer.writerow(row)

    print(f"  Saved: {json_path}")
    print(f"  Saved: {csv_path}")
    print(f"  Saved: {instance_path}")


def train_depth_feature_probe(
    label: str,
    features: np.ndarray,
    targets: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    probe: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, Dict]:
    """Train a depth probe from arbitrary fixed features on a fixed split."""
    linear_solver = args.patch_linear_solver if probe == "linear" else "sgd"
    ridge_lambda = args.patch_ridge_lambda if probe == "linear" else 0.0
    print(f"\n  Patch baseline: {label}")
    result = train_probe(
        sanitize_feature_matrix(features),
        targets,
        epochs=args.patch_epochs or args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_warmup_epochs=args.lr_warmup_epochs,
        lr_decay=args.lr_decay,
        lr_min=args.lr_min,
        seed=args.seed,
        split_indices=(train_idx, test_idx),
        probe=probe,
        hidden_dim=args.hidden_dim,
        linear_solver=linear_solver,
        ridge_lambda=ridge_lambda,
    )
    met = depth_metrics(result["y_true"], result["y_pred"])
    print(f"    RMSE={met['rmse']:.4f}  MAE={met['mae']:.4f}  R2={met['r2']:.4f}")
    return result["y_pred"], met


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Compare depth methods")
    parser.add_argument("--stage1", type=str, nargs="+", required=True)
    parser.add_argument("--stage2", type=str, default=None)
    parser.add_argument(
        "--output_dir", type=str, default="./outputs/depth/comparison",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_warmup_epochs", type=int, default=0)
    parser.add_argument(
        "--lr_decay", type=str, default="none", choices=["none", "cosine"],
        help="Learning-rate decay after warmup.",
    )
    parser.add_argument(
        "--lr_min", type=float, default=1e-6,
        help="Minimum LR used by cosine decay.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--probe", type=str, default="linear", choices=["linear", "mlp"],
        help="Probe architecture for embedding/geometric probes.",
    )
    parser.add_argument(
        "--hidden_dim", type=int, default=256,
        help="Hidden layer size for MLP probe (when --probe mlp).",
    )
    parser.add_argument(
        "--linear_solver", type=str, default="sgd", choices=["sgd", "closed_form"],
        help="Training solver for linear probe.",
    )
    parser.add_argument(
        "--ridge_lambda", type=float, default=0.0,
        help="L2 regularization for closed-form linear solver.",
    )
    parser.add_argument(
        "--no_geometric", action="store_true",
        help="Skip geometric (bbox-only) baseline probes.",
    )
    parser.add_argument(
        "--fit_affine_baseline", action="store_true",
        help="Fit y=a*x+b on Stage2 train split and report affine-corrected baseline metrics.",
    )
    parser.add_argument(
        "--fit_inverse_affine_baseline", action="store_true",
        help="Fit y=a*(1/x)+b on Stage2 train split and report inverse-affine baseline metrics.",
    )
    parser.add_argument(
        "--train_scenes", type=str, nargs="+", default=None,
        help="Optional VKITTI2 scene list for train split (e.g., Scene01 Scene02 Scene06).",
    )
    parser.add_argument(
        "--test_scenes", type=str, nargs="+", default=None,
        help="Optional VKITTI2 scene list for test split (e.g., Scene18 Scene20).",
    )
    parser.add_argument(
        "--save_probe_dir", type=str, default=None,
        help="Optional directory where trained embedding probe checkpoints are saved.",
    )
    parser.add_argument(
        "--run_patch_baseline",
        action="store_true",
        help="Train learned readouts from Stage2 bbox depth-patch features.",
    )
    parser.add_argument(
        "--patch_feature_sets",
        type=str,
        nargs="+",
        default=["grid", "stats", "grid_bbox", "stats_bbox"],
        choices=["grid", "stats", "grid_bbox", "stats_bbox"],
        help="Stage2 patch feature variants to evaluate.",
    )
    parser.add_argument(
        "--patch_probes",
        type=str,
        nargs="+",
        default=["linear", "mlp"],
        choices=["linear", "mlp"],
        help="Probe architectures for Stage2 patch baselines.",
    )
    parser.add_argument(
        "--patch_epochs",
        type=int,
        default=None,
        help="Epochs for patch MLP/linear SGD probes. Defaults to --epochs.",
    )
    parser.add_argument(
        "--patch_linear_solver",
        type=str,
        default="closed_form",
        choices=["sgd", "closed_form"],
        help="Solver for linear patch baselines.",
    )
    parser.add_argument(
        "--patch_ridge_lambda",
        type=float,
        default=0.0,
        help="Ridge regularization for closed-form linear patch baselines.",
    )
    args = parser.parse_args()

    use_scene_split = args.train_scenes is not None or args.test_scenes is not None
    if use_scene_split and (args.train_scenes is None or args.test_scenes is None):
        raise ValueError("When using scene split, provide both --train_scenes and --test_scenes.")
    if args.linear_solver == "closed_form" and args.probe != "linear":
        raise ValueError("--linear_solver closed_form is only valid when --probe linear.")

    os.makedirs(args.output_dir, exist_ok=True)
    print(
        "Probe: "
        f"{args.probe} (hidden_dim={args.hidden_dim}, lr={args.lr}, "
        f"warmup={args.lr_warmup_epochs}, decay={args.lr_decay}, lr_min={args.lr_min}, "
        f"linear_solver={args.linear_solver}, ridge_lambda={args.ridge_lambda})"
    )

    all_results: Dict[str, Tuple[np.ndarray, Dict]] = {}
    gt_test_ref = None
    train_indices_ref = None
    test_indices_ref = None
    gt_full_ref = None
    bbox_features_ref = None

    # ---- Process each Stage 1 (DETR variant) ----
    for s1_path in args.stage1:
        print(f"\n{'='*60}")
        print(f"Stage 1: {s1_path}")
        print(f"{'='*60}")

        s1 = np.load(s1_path, allow_pickle=True)
        embeddings = s1["embeddings"]
        gt_depths = s1["gt_depths"]
        name = str(s1["extractor_name"])

        print(f"  Model: {name}")
        print(f"  Dim: {int(s1['embedding_dim'])}")
        print(f"  Detections: {len(embeddings)}")

        split_indices = None
        if use_scene_split:
            if "rgb_paths" not in s1:
                raise ValueError(
                    f"{s1_path} does not contain rgb_paths required for scene split.",
                )
            split_indices = build_scene_split_indices(
                s1["rgb_paths"], args.train_scenes, args.test_scenes,
            )
            print(f"  Split mode: scene")
            print(f"    train scenes: {', '.join(args.train_scenes)}")
            print(f"    test scenes:  {', '.join(args.test_scenes)}")
            print(f"    train detections: {len(split_indices[0])}")
            print(f"    test detections:  {len(split_indices[1])}")
        else:
            print("  Split mode: random")

        # -- Embedding probe --
        probe_result = train_probe(
            embeddings, gt_depths,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            lr_warmup_epochs=args.lr_warmup_epochs,
            lr_decay=args.lr_decay,
            lr_min=args.lr_min,
            seed=args.seed,
            split_indices=split_indices,
            probe=args.probe,
            hidden_dim=args.hidden_dim,
            linear_solver=args.linear_solver,
            ridge_lambda=args.ridge_lambda,
        )

        met = depth_metrics(probe_result["y_true"], probe_result["y_pred"])
        label = f"{name} Probe"
        all_results[label] = (probe_result["y_pred"], met)

        print(f"    RMSE={met['rmse']:.4f}  MAE={met['mae']:.4f}  R2={met['r2']:.4f}")

        if args.save_probe_dir:
            dataset = str(s1.get("dataset", "vkitti2"))
            ckpt_name = probe_checkpoint_name(
                dataset=dataset,
                detector=name,
                task="depth_center",
                probe=args.probe,
            )
            ckpt_path = os.path.join(args.save_probe_dir, ckpt_name)
            save_probe_checkpoint(
                ckpt_path,
                probe_result["model"],
                task="depth_center",
                dataset=dataset,
                detector=name,
                probe=args.probe,
                input_dim=int(embeddings.shape[1]),
                output_dim=1,
                hidden_dim=int(args.hidden_dim),
                train_config={
                    "epochs": int(args.epochs),
                    "batch_size": int(args.batch_size),
                    "lr": float(args.lr),
                    "lr_warmup_epochs": int(args.lr_warmup_epochs),
                    "lr_decay": str(args.lr_decay),
                    "lr_min": float(args.lr_min),
                    "seed": int(args.seed),
                    "split_mode": "scene" if use_scene_split else "random",
                    "train_scenes": args.train_scenes if use_scene_split else None,
                    "test_scenes": args.test_scenes if use_scene_split else None,
                    "linear_solver": str(args.linear_solver),
                    "ridge_lambda": float(args.ridge_lambda),
                },
                metrics=met,
                source={
                    "stage1": os.path.abspath(s1_path),
                    "stage2": os.path.abspath(args.stage2) if args.stage2 else None,
                },
                extra={"test_indices": probe_result["test_indices"]},
            )
            print(f"    Saved probe checkpoint: {ckpt_path}")

        if gt_test_ref is None:
            gt_test_ref = probe_result["y_true"]
            test_indices_ref = probe_result["test_indices"]
            gt_full_ref = gt_depths
            if split_indices is not None:
                train_indices_ref = split_indices[0]
            else:
                train_indices_ref = np.setdiff1d(
                    np.arange(len(gt_depths)),
                    test_indices_ref,
                )

        # -- Geometric baseline probe (bbox-only) --
        has_bbox = "boxes_xyxy" in s1 and "img_hw" in s1
        if has_bbox and not args.no_geometric:
            bbox_features = build_bbox_features(s1["boxes_xyxy"], s1["img_hw"])
            if bbox_features_ref is None:
                bbox_features_ref = bbox_features
            print(f"\n  Geometric baseline ({name}): bbox features dim={bbox_features.shape[1]}")

            geo_result = train_probe(
                bbox_features, gt_depths,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                lr_warmup_epochs=args.lr_warmup_epochs,
                lr_decay=args.lr_decay,
                lr_min=args.lr_min,
                seed=args.seed,
                split_indices=split_indices,
                probe=args.probe,
                hidden_dim=args.hidden_dim,
                linear_solver=args.linear_solver,
                ridge_lambda=args.ridge_lambda,
            )

            geo_met = depth_metrics(geo_result["y_true"], geo_result["y_pred"])
            geo_label = f"{name} Geometric"
            all_results[geo_label] = (geo_result["y_pred"], geo_met)

            print(f"    RMSE={geo_met['rmse']:.4f}  MAE={geo_met['mae']:.4f}  R2={geo_met['r2']:.4f}")
        elif not has_bbox and not args.no_geometric:
            print(f"  [WARN] No bbox data in {s1_path}, skipping geometric baseline.")
            print(f"         Re-run extract.py to include boxes_xyxy and img_hw.")
        elif has_bbox and bbox_features_ref is None:
            bbox_features_ref = build_bbox_features(s1["boxes_xyxy"], s1["img_hw"])

    # ---- Add baseline depth model (Stage 2) ----
    if args.stage2 is not None:
        print(f"\n{'='*60}")
        print(f"Stage 2: {args.stage2}")
        print(f"{'='*60}")

        s2 = np.load(args.stage2, allow_pickle=True)
        if "baseline_depths" in s2:
            base_full = s2["baseline_depths"]
            base_name = str(s2.get("baseline_model_name", "Depth Baseline"))
            base_backend = str(s2.get("baseline_backend", "unknown"))
        else:
            base_full = s2["da_depths"]
            base_name = str(s2.get("da_model_name", "Depth Anything"))
            base_backend = str(s2.get("da_backend", "v2"))

        base_test = base_full[test_indices_ref]
        base_met = depth_metrics(gt_test_ref, base_test)

        short_name = base_name.split("/")[-1] if "/" in base_name else base_name
        all_results[short_name] = (base_test, base_met)

        print(f"  Backend: {base_backend}")
        print(f"  Model: {base_name}")
        print(f"  RMSE={base_met['rmse']:.4f}  MAE={base_met['mae']:.4f}  R2={base_met['r2']:.4f}")

        if args.fit_affine_baseline:
            if gt_full_ref is None or test_indices_ref is None:
                raise RuntimeError("Missing split references for affine baseline fitting.")
            if len(base_full) != len(gt_full_ref):
                raise ValueError(
                    "Stage2 length does not match Stage1 length; cannot fit affine baseline."
                )

            all_idx = np.arange(len(base_full))
            train_idx = np.setdiff1d(all_idx, test_indices_ref)
            gt_train = gt_full_ref[train_idx]
            base_train = base_full[train_idx]

            a, b = fit_affine_depth_map(gt_train, base_train)
            base_test_affine = (a * base_test + b).astype(np.float32)
            base_affine_met = depth_metrics(gt_test_ref, base_test_affine)
            affine_name = f"{short_name} (affine)"
            all_results[affine_name] = (base_test_affine, base_affine_met)

            print(f"  Affine fit (train split): a={a:.6f}, b={b:.6f}")
            print(
                f"  Affine test: RMSE={base_affine_met['rmse']:.4f}  "
                f"MAE={base_affine_met['mae']:.4f}  R2={base_affine_met['r2']:.4f}"
            )

        if args.fit_inverse_affine_baseline:
            if gt_full_ref is None or test_indices_ref is None:
                raise RuntimeError("Missing split references for inverse-affine baseline fitting.")
            if len(base_full) != len(gt_full_ref):
                raise ValueError(
                    "Stage2 length does not match Stage1 length; cannot fit inverse-affine baseline."
                )

            all_idx = np.arange(len(base_full))
            train_idx = np.setdiff1d(all_idx, test_indices_ref)
            gt_train = gt_full_ref[train_idx]
            base_train = base_full[train_idx]

            inv_base_train = safe_inverse(base_train)
            a_inv, b_inv = fit_affine_depth_map(gt_train, inv_base_train)

            inv_base_test = safe_inverse(base_test)
            base_test_inv_affine = (a_inv * inv_base_test + b_inv).astype(np.float32)
            inv_valid = np.isfinite(base_test_inv_affine) & np.isfinite(gt_test_ref)
            inv_met = depth_metrics(gt_test_ref[inv_valid], base_test_inv_affine[inv_valid])
            inv_name = f"{short_name} (inv-affine)"
            all_results[inv_name] = (base_test_inv_affine, inv_met)

            print(f"  Inverse-affine fit (train split): a={a_inv:.6f}, b={b_inv:.6f}")
            print(
                f"  Inverse-affine test: RMSE={inv_met['rmse']:.4f}  "
                f"MAE={inv_met['mae']:.4f}  R2={inv_met['r2']:.4f}"
            )

        if args.run_patch_baseline:
            if gt_full_ref is None or train_indices_ref is None or test_indices_ref is None:
                raise RuntimeError("Missing reference split for patch baselines.")
            if len(base_full) != len(gt_full_ref):
                raise ValueError(
                    "Stage2 length does not match Stage1 length; cannot train patch baselines."
                )
            if "baseline_patch_grid" not in s2 or "baseline_patch_stats" not in s2:
                raise ValueError(
                    f"{args.stage2} does not contain patch features. "
                    "Re-run baseline_da.py/baseline_da_nyuv2.py with --save_patch_features."
                )

            patch_grid = s2["baseline_patch_grid"]
            patch_stats = s2["baseline_patch_stats"]
            if len(patch_grid) != len(gt_full_ref) or len(patch_stats) != len(gt_full_ref):
                raise ValueError(
                    "Stage2 patch feature length does not match Stage1 targets."
                )

            patch_features = {
                "grid": patch_grid,
                "stats": patch_stats,
            }
            if bbox_features_ref is not None:
                patch_features["grid_bbox"] = np.concatenate(
                    [patch_grid, bbox_features_ref],
                    axis=1,
                )
                patch_features["stats_bbox"] = np.concatenate(
                    [patch_stats, bbox_features_ref],
                    axis=1,
                )

            valid = s2["baseline_patch_valid"] if "baseline_patch_valid" in s2 else None
            if valid is not None:
                print(f"  Patch valid crops: {int(np.sum(valid))}/{len(valid)}")
            grid_size = int(s2.get("baseline_patch_grid_size", 0))
            if grid_size:
                print(f"  Patch grid size: {grid_size}x{grid_size}")

            for feature_set in args.patch_feature_sets:
                if feature_set not in patch_features:
                    print(
                        f"  [WARN] Skipping patch feature set '{feature_set}' "
                        "(missing bbox reference features).",
                    )
                    continue
                feature_matrix = patch_features[feature_set]
                for patch_probe in args.patch_probes:
                    probe_label = "Linear" if patch_probe == "linear" else "MLP"
                    feature_label = feature_set.replace("_", "+")
                    label = f"{short_name} patch-{feature_label} {probe_label}"
                    pred, met = train_depth_feature_probe(
                        label,
                        feature_matrix,
                        gt_full_ref,
                        train_indices_ref,
                        test_indices_ref,
                        patch_probe,
                        args,
                    )
                    all_results[label] = (pred, met)

    # ---- Summary ----
    all_met = {name: met for name, (_, met) in all_results.items()}
    print_metrics_table(all_met)

    # Save JSON
    summary = {
        "n_test": int(len(gt_test_ref)),
        "gt_range": [float(gt_test_ref.min()), float(gt_test_ref.max())],
        "probe": args.probe,
        "hidden_dim": int(args.hidden_dim),
        "linear_solver": str(args.linear_solver),
        "ridge_lambda": float(args.ridge_lambda),
        "lr": float(args.lr),
        "lr_warmup_epochs": int(args.lr_warmup_epochs),
        "lr_decay": str(args.lr_decay),
        "lr_min": float(args.lr_min),
        "split_mode": ("scene" if use_scene_split else "random"),
        "train_scenes": (args.train_scenes if use_scene_split else None),
        "test_scenes": (args.test_scenes if use_scene_split else None),
        "run_patch_baseline": bool(args.run_patch_baseline),
        "patch_feature_sets": args.patch_feature_sets,
        "patch_probes": args.patch_probes,
        "patch_epochs": args.patch_epochs,
        "patch_linear_solver": args.patch_linear_solver,
        "patch_ridge_lambda": float(args.patch_ridge_lambda),
        "methods": all_met,
    }
    json_path = os.path.join(args.output_dir, "comparison_metrics.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {json_path}")
    save_paired_statistics(gt_test_ref, all_results, args.output_dir)

    # ---- Plots ----
    save_all_comparison_plots(gt_test_ref, all_results, args.output_dir)

    print(f"\nAll outputs: {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
