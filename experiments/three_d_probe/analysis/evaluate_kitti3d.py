"""
Evaluate 3D regression probes on KITTI 3D Object Detection.

Same evaluation logic as evaluate.py but uses KITTI train/val image split
instead of VKITTI2 scene split.

Usage:
    python -m experiments.three_d_probe.analysis.evaluate_kitti3d \
        --input outputs/three_d_probe/kitti3d_deformable-detr.npz \
        --mode all --epochs 2000
"""

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

from core.probes.linear_probe import train_probe
from core.utils.iou_3d import batch_iou3d_yaw_bottom_center

from experiments.three_d_probe.vkitti.evaluate import (
    build_bbox_features,
    compute_ap3d_metrics,
    evaluate_prediction,
    orientation_metrics_deg,
)


def build_kitti_split(
    splits: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build train/test index arrays from per-detection split labels."""
    train_idx = np.where(splits == "train")[0]
    test_idx = np.where(splits == "val")[0]
    return train_idx, test_idx


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate KITTI 3D probe from DETR embeddings",
    )
    parser.add_argument(
        "--input", type=str, nargs="+", required=True,
        help="Input .npz files from extract_kitti.",
    )
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode", type=str, default="all",
        choices=["all", "separate", "both"],
    )
    parser.add_argument(
        "--no_geometric", action="store_true",
        help="Skip geometric (bbox-only) baseline.",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="./outputs/three_d_probe/results_kitti",
    )
    parser.add_argument(
        "--ap3d_thresholds", type=float, nargs="+", default=[0.25, 0.50, 0.70],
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
        splits = data["splits"]
        name = str(data["extractor_name"])

        if "scores" in data and len(data["scores"]) == len(embeddings):
            conf_scores = data["scores"].astype(np.float32)
        else:
            conf_scores = np.ones(len(embeddings), dtype=np.float32)

        print(f"  Model: {name}")
        print(f"  Dataset: KITTI 3D")
        print(f"  Total detections: {len(embeddings)}")
        print(f"  Embedding dim: {embeddings.shape[1]}")
        print(f"  Target dim: {targets_8d.shape[1]}")

        train_idx, test_idx = build_kitti_split(splits)
        split = (train_idx, test_idx)
        test_scores = conf_scores[test_idx]

        print(f"  Train detections: {len(train_idx)}")
        print(f"  Val detections:   {len(test_idx)}")
        if len(train_idx) == 0 or len(test_idx) == 0:
            print("  [ERROR] Empty train or test set.")
            continue

        emb_metrics_all = None
        geo_metrics_all = None

        if args.mode in ("all", "both"):
            print("\n  --- Embedding probe (all-in-one 8D) ---")
            emb_result_all = train_probe(
                embeddings, targets_8d,
                output_dim=8,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                loss_fn="mse",
                split_indices=split,
                probe=args.probe,
                hidden_dim=args.hidden_dim,
            )
            emb_metrics_all = evaluate_prediction(
                emb_result_all["y_true"], emb_result_all["y_pred"],
            )
            emb_ap3d_all = compute_ap3d_metrics(
                emb_result_all["y_true"], emb_result_all["y_pred"],
                test_scores, args.ap3d_thresholds,
            )
            emb_metrics_all.update(emb_ap3d_all)
            for k, v in emb_metrics_all.items():
                print(f"    {k:<20}: {v:.4f}")

        if args.mode in ("separate", "both"):
            print("\n  --- Embedding probe (separate: center/size/yaw) ---")
            center_res = train_probe(
                embeddings, targets_8d[:, 0:3], output_dim=3,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                loss_fn="mse", split_indices=split,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            size_res = train_probe(
                embeddings, targets_8d[:, 3:6], output_dim=3,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                loss_fn="mse", split_indices=split,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            yaw_res = train_probe(
                embeddings, targets_8d[:, 6:8], output_dim=2,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                loss_fn="angular", split_indices=split,
                probe=args.probe, hidden_dim=args.hidden_dim,
            )
            y_true_sep = np.concatenate(
                [center_res["y_true"], size_res["y_true"], yaw_res["y_true"]], axis=1,
            )
            y_pred_sep = np.concatenate(
                [center_res["y_pred"], size_res["y_pred"], yaw_res["y_pred"]], axis=1,
            )
            emb_metrics_sep = evaluate_prediction(y_true_sep, y_pred_sep)
            emb_ap3d_sep = compute_ap3d_metrics(
                y_true_sep, y_pred_sep, test_scores, args.ap3d_thresholds,
            )
            emb_metrics_sep.update(emb_ap3d_sep)
            for k, v in emb_metrics_sep.items():
                print(f"    {k:<20}: {v:.4f}")

        has_bbox = "boxes_xyxy" in data and "img_hw" in data and len(data["img_hw"]) > 0
        if has_bbox and not args.no_geometric:
            bbox_features = build_bbox_features(data["boxes_xyxy"], data["img_hw"])

            if args.mode in ("all", "both"):
                print("\n  --- Geometric baseline (bbox -> 8D all-in-one) ---")
                geo_result_all = train_probe(
                    bbox_features, targets_8d,
                    output_dim=8,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=args.seed,
                    loss_fn="mse",
                    split_indices=split,
                    probe=args.probe,
                    hidden_dim=args.hidden_dim,
                )
                geo_metrics_all = evaluate_prediction(
                    geo_result_all["y_true"], geo_result_all["y_pred"],
                )
                geo_ap3d_all = compute_ap3d_metrics(
                    geo_result_all["y_true"], geo_result_all["y_pred"],
                    test_scores, args.ap3d_thresholds,
                )
                geo_metrics_all.update(geo_ap3d_all)
                for k, v in geo_metrics_all.items():
                    print(f"    {k:<20}: {v:.4f}")

        print(f"\n  {'='*50}")
        print(f"  Summary: {name} (KITTI 3D)")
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
            for t in args.ap3d_thresholds:
                print(f"      AP3D@{t:.2f}: {emb_metrics_all[f'ap3d@{t:.2f}']:.4f} "
                      f"(match={emb_metrics_all[f'match@{t:.2f}']:.4f})")
        if geo_metrics_all is not None:
            print("    Geometric baseline (all-in-one):")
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
            for t in args.ap3d_thresholds:
                print(f"      AP3D@{t:.2f}: {geo_metrics_all[f'ap3d@{t:.2f}']:.4f} "
                      f"(match={geo_metrics_all[f'match@{t:.2f}']:.4f})")
        print(f"  {'='*50}")

        all_results[name] = {
            "model": name,
            "dataset": "kitti3d",
            "n_total": int(len(embeddings)),
            "n_train": int(len(train_idx)),
            "n_val": int(len(test_idx)),
            "mode": args.mode,
            "embedding_probe_all": emb_metrics_all,
            "geometric_probe_all": geo_metrics_all,
        }

    json_path = os.path.join(args.output_dir, "kitti3d_probe_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved: {json_path}")
    print("Done.")


if __name__ == "__main__":
    main()
