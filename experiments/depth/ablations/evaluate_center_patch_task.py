"""
Evaluate a DA2-favorable center-patch depth prediction task.

Task:
  - DETR probe input: one object query embedding
  - Target: KxK GT depth patch centered at the predicted bbox center
  - DA2 baseline: direct KxK dense prediction patch at the same pixels

Also reports a scalar bbox oracle upper bound for DA2 on the original
object-center depth target when available in Stage 2.
"""

import argparse
import csv
import json
import os
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from experiments.depth.compare import build_scene_split_indices
from core.probes.linear_probe import train_probe
from core.utils.metrics import depth_metrics


def sanitize(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def make_split(
    s1: np.lib.npyio.NpzFile,
    seed: int,
    test_size: float,
    train_scenes: List[str] | None,
    test_scenes: List[str] | None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    if train_scenes is not None or test_scenes is not None:
        if train_scenes is None or test_scenes is None:
            raise ValueError("Provide both --train_scenes and --test_scenes.")
        if "rgb_paths" not in s1:
            raise ValueError("Scene split requires rgb_paths in the Stage1 npz.")
        train_idx, test_idx = build_scene_split_indices(s1["rgb_paths"], train_scenes, test_scenes)
        return train_idx, test_idx, "scene"
    indices = np.arange(len(s1["gt_depths"]), dtype=np.int64)
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    return train_idx.astype(np.int64), test_idx.astype(np.int64), "random"


def remap_split_for_usable(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    usable: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    usable_idx = np.where(usable)[0].astype(np.int64)
    pos = {int(orig): i for i, orig in enumerate(usable_idx.tolist())}
    train_sub = np.asarray([pos[int(i)] for i in train_idx if int(i) in pos], dtype=np.int64)
    test_sub = np.asarray([pos[int(i)] for i in test_idx if int(i) in pos], dtype=np.int64)
    if len(train_sub) == 0 or len(test_sub) == 0:
        raise ValueError("No usable train/test samples after applying patch validity mask.")
    return usable_idx, train_sub, test_sub


def masked_patch_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid: np.ndarray,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0)
    if not valid.any():
        raise ValueError("No valid patch pixels for metric computation.")

    diff = y_pred - y_true
    abs_err = np.abs(diff)
    pixel_mae = float(abs_err[valid].mean())
    pixel_rmse = float(np.sqrt(np.mean((diff[valid]) ** 2)))
    pixel_mape = float((abs_err[valid] / np.maximum(np.abs(y_true[valid]), 1e-8)).mean() * 100.0)

    per_obj_mae = []
    per_obj_mape = []
    for i in range(len(y_true)):
        m = valid[i]
        if not m.any():
            continue
        per_obj_mae.append(float(abs_err[i, m].mean()))
        per_obj_mape.append(float((abs_err[i, m] / np.maximum(np.abs(y_true[i, m]), 1e-8)).mean() * 100.0))

    return {
        "pixel_mae": pixel_mae,
        "pixel_rmse": pixel_rmse,
        "pixel_mape": pixel_mape,
        "object_mae_mean": float(np.mean(per_obj_mae)),
        "object_mae_median": float(np.median(per_obj_mae)),
        "object_mape_mean": float(np.mean(per_obj_mape)),
        "object_mape_median": float(np.median(per_obj_mape)),
        "n_objects": int(len(per_obj_mae)),
        "n_valid_pixels": int(valid.sum()),
        "valid_pixel_fraction": float(valid.mean()),
    }


def scalar_metrics_from_prediction(y_true: np.ndarray, y_pred: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    valid = np.asarray(valid, dtype=bool) & np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0)
    met = depth_metrics(y_true[valid].astype(np.float32), y_pred[valid].astype(np.float32))
    abs_rel = np.abs(y_pred[valid] - y_true[valid]) / np.maximum(np.abs(y_true[valid]), 1e-8)
    met.update(
        {
            "mape": float(abs_rel.mean() * 100.0),
            "mape_percent": float(abs_rel.mean() * 100.0),
            "n_eval": int(valid.sum()),
        }
    )
    return met


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate center-patch depth target task.")
    parser.add_argument("--stage1", type=str, nargs="+", required=True)
    parser.add_argument("--stage2", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--patch_sizes", type=int, nargs="+", default=[5, 11])
    parser.add_argument("--probes", type=str, nargs="+", default=["linear", "mlp"], choices=["linear", "mlp"])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_warmup_epochs", type=int, default=20)
    parser.add_argument("--lr_decay", type=str, default="cosine", choices=["none", "cosine"])
    parser.add_argument("--lr_min", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--linear_solver", type=str, default="closed_form", choices=["sgd", "closed_form"])
    parser.add_argument("--ridge_lambda", type=float, default=0.0)
    parser.add_argument("--train_scenes", type=str, nargs="+", default=None)
    parser.add_argument("--test_scenes", type=str, nargs="+", default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    s2 = np.load(args.stage2, allow_pickle=True)
    rows: List[Dict] = []
    summary = {
        "config": vars(args),
        "stage2": args.stage2,
        "results": [],
        "oracle_scalar": [],
    }

    first_s1 = np.load(args.stage1[0], allow_pickle=True)
    base_train_idx, base_test_idx, split_mode = make_split(
        first_s1,
        seed=args.seed,
        test_size=args.test_size,
        train_scenes=args.train_scenes,
        test_scenes=args.test_scenes,
    )

    # Scalar DA2 oracle on the same split, independent of patch size.
    if "baseline_bbox_oracle_depths" in s2:
        y_true = first_s1["gt_depths"].astype(np.float32)
        oracle_pred = s2["baseline_bbox_oracle_depths"].astype(np.float32)
        oracle_valid = s2.get("baseline_bbox_oracle_valid", np.isfinite(oracle_pred))
        oracle_met = scalar_metrics_from_prediction(
            y_true[base_test_idx],
            oracle_pred[base_test_idx],
            oracle_valid[base_test_idx],
        )
        oracle_row = {
            "method": "DA2 bbox oracle",
            "split_mode": split_mode,
            **{k: float(v) if isinstance(v, (np.floating, float)) else int(v) for k, v in oracle_met.items()},
        }
        summary["oracle_scalar"].append(oracle_row)
        print(
            "DA2 bbox oracle scalar: "
            f"MAE={oracle_met['mae']:.4f}, RMSE={oracle_met['rmse']:.4f}, "
            f"MAPE={oracle_met['mape']:.2f}%, n={oracle_met['n_eval']}"
        )

    for patch_size in args.patch_sizes:
        gt_key = f"gt_center_patch_{patch_size}"
        base_key = f"baseline_center_patch_{patch_size}"
        valid_key = f"center_patch_{patch_size}_valid"
        for key in [gt_key, base_key, valid_key]:
            if key not in s2:
                raise ValueError(f"{args.stage2} missing required key for patch task: {key}")

        gt_patch_full = s2[gt_key].astype(np.float32)
        da_patch_full = s2[base_key].astype(np.float32)
        valid_full = s2[valid_key].astype(bool)
        usable = valid_full.any(axis=1)
        usable_idx, train_idx, test_idx = remap_split_for_usable(base_train_idx, base_test_idx, usable)

        gt_patch = gt_patch_full[usable_idx]
        da_patch = da_patch_full[usable_idx]
        valid_patch = valid_full[usable_idx]

        da_met = masked_patch_metrics(
            gt_patch[test_idx],
            da_patch[test_idx],
            valid_patch[test_idx],
        )
        da_row = {
            "dataset": str(first_s1.get("dataset", "unknown")),
            "model": str(s2.get("baseline_model_name", "Depth Baseline")).split("/")[-1],
            "method": "DA2 direct dense patch",
            "probe": "direct",
            "patch_size": int(patch_size),
            "split_mode": split_mode,
            **da_met,
        }
        rows.append(da_row)
        summary["results"].append(da_row)
        print(
            f"\nPatch {patch_size}x{patch_size} DA2 direct: "
            f"pixel_MAE={da_met['pixel_mae']:.4f}, "
            f"object_MAE={da_met['object_mae_mean']:.4f}, "
            f"MAPE={da_met['pixel_mape']:.2f}%"
        )

        for s1_path in args.stage1:
            s1 = np.load(s1_path, allow_pickle=True)
            model_name = str(s1["extractor_name"])
            features = s1["embeddings"].astype(np.float32)[usable_idx]
            if len(s1["embeddings"]) != len(gt_patch_full):
                raise ValueError(
                    f"Length mismatch: {s1_path} has {len(s1['embeddings'])}, "
                    f"stage2 has {len(gt_patch_full)}"
                )

            for probe in args.probes:
                linear_solver = args.linear_solver if probe == "linear" else "sgd"
                ridge_lambda = args.ridge_lambda if probe == "linear" else 0.0
                print(
                    f"  Train {model_name} {probe} for {patch_size}x{patch_size} "
                    f"patch target"
                )
                result = train_probe(
                    sanitize(features),
                    sanitize(gt_patch),
                    output_dim=patch_size * patch_size,
                    epochs=args.epochs,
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
                met = masked_patch_metrics(
                    result["y_true"],
                    result["y_pred"],
                    valid_patch[result["test_indices"]],
                )
                row = {
                    "dataset": str(s1.get("dataset", "unknown")),
                    "model": model_name,
                    "method": "DETR query patch probe",
                    "probe": probe,
                    "patch_size": int(patch_size),
                    "split_mode": split_mode,
                    **met,
                }
                rows.append(row)
                summary["results"].append(row)
                print(
                    f"    pixel_MAE={met['pixel_mae']:.4f}, "
                    f"object_MAE={met['object_mae_mean']:.4f}, "
                    f"MAPE={met['pixel_mape']:.2f}%"
                )

    csv_path = os.path.join(args.output_dir, "center_patch_task_metrics.csv")
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(args.output_dir, "center_patch_task_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
