"""
Evaluate bbox-dense depth prediction on a fixed 16x16 bbox grid.

Task:
  - Target: GT dense depth inside each detected bbox, resized to GxG.
  - DA2 baseline: saved dense DA2 bbox crop grid from Stage 2.
  - DETR probe: one object query embedding -> GxG depth grid.

This is a DA2-favorable comparison because DA2 is evaluated on its natural
dense bbox depth output rather than only at a scalar center depth.
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from experiments.depth.ablations.evaluate_center_patch_task import (
    masked_patch_metrics,
    remap_split_for_usable,
)
from experiments.depth.baseline_da import infer_vkitti2_depth_path
from experiments.depth.compare import build_scene_split_indices
from core.probes.linear_probe import train_probe
from core.utils.datasets import NYUv2Dataset, load_vkitti2_depth


def sanitize(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def clip_box(box_xyxy: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = np.asarray(box_xyxy).astype(np.int64).tolist()
    x1 = int(np.clip(x1, 0, max(width - 1, 0)))
    y1 = int(np.clip(y1, 0, max(height - 1, 0)))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    return x1, y1, x2, y2


def resize_depth_bbox(
    depth_map: np.ndarray,
    box_xyxy: np.ndarray,
    grid_size: int,
    valid_positive: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return resized bbox depth grid and valid mask, both flattened."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = clip_box(box_xyxy, w, h)
    crop = depth_map[y1:y2, x1:x2].astype(np.float32, copy=False)
    valid = np.isfinite(crop)
    if valid_positive:
        valid = valid & (crop > 0)

    if crop.size == 0 or not valid.any():
        grid = np.zeros((grid_size, grid_size), dtype=np.float32)
        valid_grid = np.zeros((grid_size, grid_size), dtype=bool)
        return grid.reshape(-1), valid_grid.reshape(-1)

    fill_value = float(np.median(crop[valid]))
    crop_filled = np.where(valid, crop, fill_value).astype(np.float32)
    valid_float = valid.astype(np.float32)
    grid = cv2.resize(crop_filled, (grid_size, grid_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    valid_grid = cv2.resize(valid_float, (grid_size, grid_size), interpolation=cv2.INTER_AREA) > 0.5
    return grid.reshape(-1), valid_grid.reshape(-1)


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


def infer_dataset(first_s1: np.lib.npyio.NpzFile, requested: str) -> str:
    if requested != "auto":
        return requested
    dataset = str(first_s1.get("dataset", "")).lower()
    if dataset in {"nyuv2", "vkitti2"}:
        return dataset
    if "mat_path" in first_s1 and "img_indices" in first_s1:
        return "nyuv2"
    if "rgb_paths" in first_s1:
        return "vkitti2"
    raise ValueError("Could not infer dataset; pass --dataset nyuv2 or --dataset vkitti2.")


def build_gt_grids_nyuv2(
    first_s1: np.lib.npyio.NpzFile,
    grid_size: int,
    mat_path_override: str | None,
) -> Tuple[np.ndarray, np.ndarray]:
    mat_path = mat_path_override or str(first_s1.get("mat_path", "data/nyuv2/nyu_depth_v2_labeled.mat"))
    ds = NYUv2Dataset(mat_path)
    n = len(first_s1["boxes_xyxy"])
    dim = grid_size * grid_size
    gt_grid = np.zeros((n, dim), dtype=np.float32)
    valid_grid = np.zeros((n, dim), dtype=bool)

    idx_to_dets: Dict[int, List[int]] = defaultdict(list)
    for det_i, img_idx in enumerate(first_s1["img_indices"].astype(int)):
        idx_to_dets[int(img_idx)].append(det_i)

    for img_i, det_indices in idx_to_dets.items():
        depth = ds.get_depth(img_i)
        for det_i in det_indices:
            grid, valid = resize_depth_bbox(depth, first_s1["boxes_xyxy"][det_i], grid_size)
            gt_grid[det_i] = grid
            valid_grid[det_i] = valid
    ds.close()
    return gt_grid, valid_grid


def build_gt_grids_vkitti2(
    first_s1: np.lib.npyio.NpzFile,
    grid_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(first_s1["boxes_xyxy"])
    dim = grid_size * grid_size
    gt_grid = np.zeros((n, dim), dtype=np.float32)
    valid_grid = np.zeros((n, dim), dtype=bool)

    path_to_dets: Dict[str, List[int]] = defaultdict(list)
    for det_i, rgb_path in enumerate(first_s1["rgb_paths"].astype(object)):
        path_to_dets[str(rgb_path)].append(det_i)

    for rgb_path, det_indices in path_to_dets.items():
        depth = load_vkitti2_depth(infer_vkitti2_depth_path(rgb_path))
        for det_i in det_indices:
            grid, valid = resize_depth_bbox(depth, first_s1["boxes_xyxy"][det_i], grid_size)
            gt_grid[det_i] = grid
            valid_grid[det_i] = valid
    return gt_grid, valid_grid


def save_table(rows: List[Dict], output_dir: str) -> None:
    metric_rows = sorted(rows, key=lambda r: (str(r["dataset"]), float(r["object_mape_mean"])))
    path = Path(output_dir) / "bbox_dense_depth_task_table.md"
    lines = [
        "# Bbox-Dense Depth Prediction (16x16)",
        "",
        "Target: GT depth inside each detected bbox, resized to 16x16 (256 values).",
        "DA2 direct uses its saved dense bbox depth crop resized to the same 16x16 grid.",
        "",
        "| Dataset | Method | Model | Probe | Object MAPE (%) | Object MAE (m) | N Objects |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['model']} | {row['probe']} | "
            f"{float(row['object_mape_mean']):.2f} | {float(row['object_mae_mean']):.3f} | {int(row['n_objects'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_plot(rows: List[Dict], output_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_rows = sorted(rows, key=lambda r: float(r["object_mape_mean"]))
    labels = [f"{r['model']}\n{r['probe']}" if r["probe"] != "direct" else "DA2\ndirect" for r in plot_rows]
    values = [float(r["object_mape_mean"]) for r in plot_rows]
    fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * len(labels)), 4.2))
    bars = ax.bar(np.arange(len(labels)), values, color="#4C78A8")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Object MAPE (%)")
    ax.set_title("Bbox-dense depth target: 16x16 GT bbox crop")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "bbox_dense_depth_task_mape.png", dpi=220, bbox_inches="tight")
    fig.savefig(Path(output_dir) / "bbox_dense_depth_task_mape.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=str, nargs="+", required=True)
    parser.add_argument("--stage2", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="auto", choices=["auto", "nyuv2", "vkitti2"])
    parser.add_argument("--grid_size", type=int, default=16)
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
    parser.add_argument("--mat_path", type=str, default=None)
    parser.add_argument("--save_targets", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    s2 = np.load(args.stage2, allow_pickle=True)
    if "baseline_patch_grid" not in s2:
        raise ValueError(f"{args.stage2} lacks baseline_patch_grid.")
    da_grid_full = s2["baseline_patch_grid"].astype(np.float32)
    da_valid = s2.get("baseline_patch_valid", np.isfinite(da_grid_full).all(axis=1)).astype(bool)
    stage2_grid_size = int(s2.get("baseline_patch_grid_size", args.grid_size))
    if stage2_grid_size != args.grid_size:
        raise ValueError(f"Stage2 grid size is {stage2_grid_size}, but --grid_size={args.grid_size}.")

    first_s1 = np.load(args.stage1[0], allow_pickle=True)
    dataset = infer_dataset(first_s1, args.dataset)
    base_train_idx, base_test_idx, split_mode = make_split(
        first_s1,
        seed=args.seed,
        test_size=args.test_size,
        train_scenes=args.train_scenes,
        test_scenes=args.test_scenes,
    )

    if dataset == "nyuv2":
        gt_grid_full, gt_valid_full = build_gt_grids_nyuv2(first_s1, args.grid_size, args.mat_path)
    else:
        gt_grid_full, gt_valid_full = build_gt_grids_vkitti2(first_s1, args.grid_size)

    if len(gt_grid_full) != len(da_grid_full):
        raise ValueError(f"Length mismatch: GT grids={len(gt_grid_full)}, DA2 grids={len(da_grid_full)}")
    usable = gt_valid_full.any(axis=1) & da_valid
    usable_idx, train_idx, test_idx = remap_split_for_usable(base_train_idx, base_test_idx, usable)

    gt_grid = gt_grid_full[usable_idx]
    da_grid = da_grid_full[usable_idx]
    valid_grid = gt_valid_full[usable_idx]
    rows: List[Dict] = []
    summary: Dict = {
        "config": vars(args),
        "dataset": dataset,
        "stage2": args.stage2,
        "split_mode": split_mode,
        "n_total": int(len(gt_grid_full)),
        "n_usable": int(len(usable_idx)),
        "results": [],
    }

    da_met = masked_patch_metrics(gt_grid[test_idx], da_grid[test_idx], valid_grid[test_idx])
    da_row = {
        "dataset": dataset,
        "model": str(s2.get("baseline_model_name", "Depth Baseline")).split("/")[-1],
        "method": "DA2 direct bbox dense 16x16",
        "probe": "direct",
        "grid_size": int(args.grid_size),
        "split_mode": split_mode,
        **da_met,
    }
    rows.append(da_row)
    summary["results"].append(da_row)
    print(f"DA2 direct bbox dense: MAPE={da_met['object_mape_mean']:.2f}%, MAE={da_met['object_mae_mean']:.4f}")

    for s1_path in args.stage1:
        s1 = np.load(s1_path, allow_pickle=True)
        if len(s1["embeddings"]) != len(gt_grid_full):
            raise ValueError(f"{s1_path} length does not match target grids.")
        model_name = str(s1["extractor_name"])
        features = s1["embeddings"].astype(np.float32)[usable_idx]
        for probe in args.probes:
            linear_solver = args.linear_solver if probe == "linear" else "sgd"
            ridge_lambda = args.ridge_lambda if probe == "linear" else 0.0
            print(f"Train {model_name} {probe} for bbox dense {args.grid_size}x{args.grid_size}")
            result = train_probe(
                sanitize(features),
                sanitize(gt_grid),
                output_dim=args.grid_size * args.grid_size,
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
            met = masked_patch_metrics(result["y_true"], result["y_pred"], valid_grid[result["test_indices"]])
            row = {
                "dataset": dataset,
                "model": model_name,
                "method": "DETR query bbox dense probe",
                "probe": probe,
                "grid_size": int(args.grid_size),
                "split_mode": split_mode,
                **met,
            }
            rows.append(row)
            summary["results"].append(row)
            print(f"  {probe}: MAPE={met['object_mape_mean']:.2f}%, MAE={met['object_mae_mean']:.4f}")

    csv_path = Path(args.output_dir) / "bbox_dense_depth_task_metrics.csv"
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = Path(args.output_dir) / "bbox_dense_depth_task_summary.json"
    with json_path.open("w") as f:
        json.dump(summary, f, indent=2)

    if args.save_targets:
        np.savez(
            Path(args.output_dir) / "bbox_dense_depth_targets.npz",
            gt_bbox_dense_grid=gt_grid_full.astype(np.float32),
            gt_bbox_dense_valid=gt_valid_full.astype(bool),
            usable=usable.astype(bool),
            grid_size=np.asarray(args.grid_size, dtype=np.int64),
        )

    save_table(rows, args.output_dir)
    save_plot(rows, args.output_dir)
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
