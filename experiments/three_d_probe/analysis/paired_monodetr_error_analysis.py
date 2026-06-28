"""
Paired DETR-probe vs MonoDETR center-error analysis on KITTI 3D.

This script compares DETR query-embedding probes and MonoDETR on the exact
same matched KITTI objects. It is intended for rebuttal analysis of whether the
raw meter gap (e.g. 0.5m vs 0.3m) overstates the practical difference by
ignoring object distance and paired variability.

Outputs:
  - paired_summary.json
  - paired_errors.csv
  - paired_error_histogram.png
  - paired_relative_error_boxplot.png

Usage:
  python -m experiments.three_d_probe.analysis.paired_monodetr_error_analysis \
      --probe_input outputs/three_d_probe/kitti3d_all_aligned_common/aligned_kitti3d_detr-resnet-50.npz \
      --monodetr_pred_dir third_party/MonoDETR/outputs/monodetr/outputs/data \
      --probe mlp \
      --epochs 1000 \
      --output_dir outputs/three_d_probe/paired_monodetr_analysis/detr_mlp
"""

import argparse
import csv
import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from experiments.three_d_probe.compare_kitti_center import (
    VEHICLE_CLASSES,
    make_frame_target6_key,
    match_pred_to_gt,
    parse_kitti_pred_file,
)
from core.probes.linear_probe import train_probe
from core.utils.kitti3d_gt import get_split, parse_label_file


def center_error_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-object absolute and relative center errors."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    diff = y_pred - y_true
    abs_diff = np.abs(diff)
    l2 = np.linalg.norm(diff, axis=1)
    distance = np.linalg.norm(y_true, axis=1)
    z_abs = abs_diff[:, 2]

    return {
        "x_abs": abs_diff[:, 0],
        "y_abs": abs_diff[:, 1],
        "z_abs": z_abs,
        "center_l1_mean": abs_diff.mean(axis=1),
        "center_l2": l2,
        "distance": distance,
        "relative_center_l2": l2 / np.maximum(distance, 1e-6),
        "relative_z": z_abs / np.maximum(np.abs(y_true[:, 2]), 1e-6),
    }


def summarize_errors(errors: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Aggregate a per-object error dictionary."""
    out = {}
    for key, vals in errors.items():
        vals = np.asarray(vals, dtype=np.float64)
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_median"] = float(np.median(vals))
        out[f"{key}_std"] = float(np.std(vals))
    out["n"] = int(len(next(iter(errors.values()))))
    return out


def paired_stats(
    a: np.ndarray,
    b: np.ndarray,
    seed: int,
    n_bootstrap: int,
) -> Dict[str, float]:
    """Stats for paired difference a - b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean = float(np.mean(diff))
    median = float(np.median(diff))
    std = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(max(n, 1))
    t_stat = mean / se if se > 0 else float("nan")
    dz = mean / std if std > 0 else float("nan")

    p_ttest = None
    p_wilcoxon = None
    try:
        from scipy import stats

        p_ttest = float(stats.ttest_rel(a, b).pvalue)
        p_wilcoxon = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
    except Exception:
        pass

    rng = np.random.default_rng(seed)
    boot_means = []
    if n > 0 and n_bootstrap > 0:
        for _ in range(n_bootstrap):
            sample = rng.choice(diff, size=n, replace=True)
            boot_means.append(float(np.mean(sample)))
    if boot_means:
        ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "n": int(n),
        "mean_diff": mean,
        "median_diff": median,
        "std_diff": std,
        "t_stat": float(t_stat),
        "paired_ttest_p": p_ttest,
        "wilcoxon_p": p_wilcoxon,
        "cohens_dz": float(dz),
        "bootstrap_ci95_low": float(ci_low),
        "bootstrap_ci95_high": float(ci_high),
        "fraction_detr_better": float(np.mean(a < b)) if n > 0 else float("nan"),
        "fraction_monodetr_better": float(np.mean(b < a)) if n > 0 else float("nan"),
        "fraction_tie": float(np.mean(np.isclose(a, b))) if n > 0 else float("nan"),
    }


def build_monodetr_predictions_by_key(
    pred_dir: str,
    kitti_root: str,
    split: str,
    iou_thr: float,
    score_thr: float,
    classes: Tuple[str, ...],
    key_decimals: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Match MonoDETR predictions to KITTI GT and return key -> pred center."""
    frame_ids = get_split(split)
    pred_by_key: Dict[str, np.ndarray] = {}
    counts = {
        "frames_total": len(frame_ids),
        "frames_with_gt": 0,
        "frames_missing_pred": 0,
        "matched": 0,
        "duplicate_keys": 0,
    }

    for fid in frame_ids:
        label_path = os.path.join(kitti_root, "training", "label_2", f"{fid}.txt")
        gt_objects = parse_label_file(label_path, classes=classes)
        if len(gt_objects) == 0:
            continue
        counts["frames_with_gt"] += 1

        pred_path = os.path.join(pred_dir, f"{fid}.txt")
        preds = parse_kitti_pred_file(pred_path, score_thr=score_thr, allowed_classes=classes)
        if len(preds) == 0:
            counts["frames_missing_pred"] += 1
            continue

        pairs = match_pred_to_gt(preds, gt_objects, iou_thr=iou_thr)
        for pi, gi in pairs:
            gt_obj = gt_objects[gi]
            key = make_frame_target6_key(
                fid,
                np.array(
                    [
                        gt_obj["location"][0],
                        gt_obj["location"][1],
                        gt_obj["location"][2],
                        gt_obj["width"],
                        gt_obj["height"],
                        gt_obj["length"],
                    ],
                    dtype=np.float32,
                ),
                decimals=key_decimals,
            )
            if key in pred_by_key:
                counts["duplicate_keys"] += 1
                continue
            pred_by_key[key] = preds[pi]["location"].astype(np.float32)
            counts["matched"] += 1

    return pred_by_key, counts


def write_paired_csv(
    path: str,
    keys: List[str],
    y_true: np.ndarray,
    detr_pred: np.ndarray,
    mono_pred: np.ndarray,
    detr_errors: Dict[str, np.ndarray],
    mono_errors: Dict[str, np.ndarray],
) -> None:
    fields = [
        "key",
        "gt_x",
        "gt_y",
        "gt_z",
        "detr_x",
        "detr_y",
        "detr_z",
        "monodetr_x",
        "monodetr_y",
        "monodetr_z",
        "detr_center_l2",
        "monodetr_center_l2",
        "diff_center_l2",
        "detr_relative_center_l2",
        "monodetr_relative_center_l2",
        "diff_relative_center_l2",
        "detr_relative_z",
        "monodetr_relative_z",
        "diff_relative_z",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, key in enumerate(keys):
            writer.writerow(
                {
                    "key": key,
                    "gt_x": float(y_true[i, 0]),
                    "gt_y": float(y_true[i, 1]),
                    "gt_z": float(y_true[i, 2]),
                    "detr_x": float(detr_pred[i, 0]),
                    "detr_y": float(detr_pred[i, 1]),
                    "detr_z": float(detr_pred[i, 2]),
                    "monodetr_x": float(mono_pred[i, 0]),
                    "monodetr_y": float(mono_pred[i, 1]),
                    "monodetr_z": float(mono_pred[i, 2]),
                    "detr_center_l2": float(detr_errors["center_l2"][i]),
                    "monodetr_center_l2": float(mono_errors["center_l2"][i]),
                    "diff_center_l2": float(detr_errors["center_l2"][i] - mono_errors["center_l2"][i]),
                    "detr_relative_center_l2": float(detr_errors["relative_center_l2"][i]),
                    "monodetr_relative_center_l2": float(mono_errors["relative_center_l2"][i]),
                    "diff_relative_center_l2": float(
                        detr_errors["relative_center_l2"][i] - mono_errors["relative_center_l2"][i]
                    ),
                    "detr_relative_z": float(detr_errors["relative_z"][i]),
                    "monodetr_relative_z": float(mono_errors["relative_z"][i]),
                    "diff_relative_z": float(detr_errors["relative_z"][i] - mono_errors["relative_z"][i]),
                }
            )


def plot_outputs(
    output_dir: str,
    detr_errors: Dict[str, np.ndarray],
    mono_errors: Dict[str, np.ndarray],
) -> None:
    diff_rel = detr_errors["relative_center_l2"] - mono_errors["relative_center_l2"]
    diff_l2 = detr_errors["center_l2"] - mono_errors["center_l2"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(diff_l2, bins=60, color="#4C78A8", alpha=0.85)
    axes[0].axvline(0.0, color="black", linewidth=1.0)
    axes[0].set_title("Paired L2 Error Difference")
    axes[0].set_xlabel("DETR - MonoDETR (m)")
    axes[0].set_ylabel("Count")

    axes[1].hist(diff_rel * 100.0, bins=60, color="#F58518", alpha=0.85)
    axes[1].axvline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("Paired Relative Error Difference")
    axes[1].set_xlabel("DETR - MonoDETR (%)")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "paired_error_histogram.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(
        [
            detr_errors["relative_center_l2"] * 100.0,
            mono_errors["relative_center_l2"] * 100.0,
        ],
        labels=["DETR probe", "MonoDETR"],
        showfliers=False,
    )
    ax.set_ylabel("Relative center L2 error (%)")
    ax.set_title("Paired Relative Error on Common Objects")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "paired_relative_error_boxplot.png"), dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired DETR vs MonoDETR error analysis")
    parser.add_argument("--probe_input", type=str, required=True)
    parser.add_argument(
        "--monodetr_pred_dir",
        type=str,
        default="third_party/MonoDETR/outputs/monodetr/outputs/data",
    )
    parser.add_argument("--kitti_root", type=str, default="data/kitti3d")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--probe", type=str, default="mlp", choices=["linear", "mlp", "transformer"])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_warmup_epochs", type=int, default=0)
    parser.add_argument("--lr_decay", type=str, default="none", choices=["none", "cosine"])
    parser.add_argument("--lr_min", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--linear_solver", type=str, default="closed_form", choices=["sgd", "closed_form"])
    parser.add_argument("--ridge_lambda", type=float, default=0.0)
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument("--score_threshold", type=float, default=0.2)
    parser.add_argument("--key_decimals", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data = np.load(args.probe_input, allow_pickle=True)
    embeddings = data["embeddings"].astype(np.float32)
    targets_center = data["targets_8d"][:, :3].astype(np.float32)
    targets6 = data["targets_8d"][:, :6].astype(np.float32)
    frame_ids = data["frame_ids"].astype(object)
    splits = data["splits"].astype(object)
    model_name = str(data["extractor_name"])

    train_idx = np.where(splits == "train")[0].astype(np.int64)
    test_idx = np.where(splits == args.split)[0].astype(np.int64)
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Empty train/test split in {args.probe_input}: "
            f"train={len(train_idx)}, {args.split}={len(test_idx)}"
        )

    print(f"Model: {model_name}")
    print(f"Probe input: {args.probe_input}")
    print(f"Train: {len(train_idx)}, {args.split}: {len(test_idx)}")

    linear_solver = args.linear_solver if args.probe == "linear" else "sgd"
    probe_out = train_probe(
        embeddings,
        targets_center,
        output_dim=3,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_warmup_epochs=args.lr_warmup_epochs,
        lr_decay=args.lr_decay,
        lr_min=args.lr_min,
        seed=args.seed,
        loss_fn="mse",
        split_indices=(train_idx, test_idx),
        probe=args.probe,
        hidden_dim=args.hidden_dim,
        linear_solver=linear_solver,
        ridge_lambda=args.ridge_lambda,
    )

    detr_pred_by_key: Dict[str, np.ndarray] = {}
    gt_by_key: Dict[str, np.ndarray] = {}
    duplicate_detr_keys = 0
    for local_i, global_i in enumerate(probe_out["test_indices"]):
        key = make_frame_target6_key(
            str(frame_ids[global_i]),
            targets6[global_i],
            decimals=args.key_decimals,
        )
        if key in detr_pred_by_key:
            duplicate_detr_keys += 1
            continue
        detr_pred_by_key[key] = probe_out["y_pred"][local_i].astype(np.float32)
        gt_by_key[key] = targets_center[global_i].astype(np.float32)

    mono_pred_by_key, mono_counts = build_monodetr_predictions_by_key(
        pred_dir=args.monodetr_pred_dir,
        kitti_root=args.kitti_root,
        split=args.split,
        iou_thr=args.iou_threshold,
        score_thr=args.score_threshold,
        classes=VEHICLE_CLASSES,
        key_decimals=args.key_decimals,
    )

    common_keys = sorted(set(detr_pred_by_key) & set(mono_pred_by_key))
    if not common_keys:
        raise ValueError("No common paired objects found between DETR probe and MonoDETR.")

    y_true = np.stack([gt_by_key[k] for k in common_keys], axis=0).astype(np.float32)
    detr_pred = np.stack([detr_pred_by_key[k] for k in common_keys], axis=0).astype(np.float32)
    mono_pred = np.stack([mono_pred_by_key[k] for k in common_keys], axis=0).astype(np.float32)

    detr_errors = center_error_arrays(y_true, detr_pred)
    mono_errors = center_error_arrays(y_true, mono_pred)

    stats = {
        "center_l2": paired_stats(
            detr_errors["center_l2"],
            mono_errors["center_l2"],
            seed=args.seed,
            n_bootstrap=args.bootstrap,
        ),
        "relative_center_l2": paired_stats(
            detr_errors["relative_center_l2"],
            mono_errors["relative_center_l2"],
            seed=args.seed,
            n_bootstrap=args.bootstrap,
        ),
        "relative_z": paired_stats(
            detr_errors["relative_z"],
            mono_errors["relative_z"],
            seed=args.seed,
            n_bootstrap=args.bootstrap,
        ),
    }

    summary = {
        "config": {
            "probe_input": args.probe_input,
            "monodetr_pred_dir": args.monodetr_pred_dir,
            "kitti_root": args.kitti_root,
            "split": args.split,
            "probe": args.probe,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lr_warmup_epochs": args.lr_warmup_epochs,
            "lr_decay": args.lr_decay,
            "lr_min": args.lr_min,
            "seed": args.seed,
            "hidden_dim": args.hidden_dim,
            "linear_solver": linear_solver,
            "ridge_lambda": args.ridge_lambda,
            "iou_threshold": args.iou_threshold,
            "score_threshold": args.score_threshold,
            "key_decimals": args.key_decimals,
            "bootstrap": args.bootstrap,
        },
        "counts": {
            "model_name": model_name,
            "n_train": int(len(train_idx)),
            "n_probe_eval": int(len(test_idx)),
            "n_detr_unique_keys": int(len(detr_pred_by_key)),
            "n_monodetr_unique_keys": int(len(mono_pred_by_key)),
            "n_common": int(len(common_keys)),
            "duplicate_detr_keys": int(duplicate_detr_keys),
            "monodetr": mono_counts,
        },
        "detr_probe": summarize_errors(detr_errors),
        "monodetr": summarize_errors(mono_errors),
        "paired_stats_detr_minus_monodetr": stats,
    }

    json_path = os.path.join(args.output_dir, "paired_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = os.path.join(args.output_dir, "paired_errors.csv")
    write_paired_csv(
        csv_path,
        common_keys,
        y_true,
        detr_pred,
        mono_pred,
        detr_errors,
        mono_errors,
    )
    plot_outputs(args.output_dir, detr_errors, mono_errors)

    print("\nPaired DETR - MonoDETR Summary")
    print("=" * 80)
    print(f"Common objects: {len(common_keys)}")
    print(
        "Center L2 mean (m): "
        f"DETR={summary['detr_probe']['center_l2_mean']:.4f}, "
        f"MonoDETR={summary['monodetr']['center_l2_mean']:.4f}, "
        f"diff={stats['center_l2']['mean_diff']:.4f}"
    )
    print(
        "Relative center L2 mean (%): "
        f"DETR={summary['detr_probe']['relative_center_l2_mean'] * 100.0:.2f}, "
        f"MonoDETR={summary['monodetr']['relative_center_l2_mean'] * 100.0:.2f}, "
        f"diff={stats['relative_center_l2']['mean_diff'] * 100.0:.2f} "
        f"[{stats['relative_center_l2']['bootstrap_ci95_low'] * 100.0:.2f}, "
        f"{stats['relative_center_l2']['bootstrap_ci95_high'] * 100.0:.2f}]"
    )
    print(
        "Relative z mean (%): "
        f"DETR={summary['detr_probe']['relative_z_mean'] * 100.0:.2f}, "
        f"MonoDETR={summary['monodetr']['relative_z_mean'] * 100.0:.2f}, "
        f"diff={stats['relative_z']['mean_diff'] * 100.0:.2f}"
    )
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Plots: {args.output_dir}")


if __name__ == "__main__":
    main()
