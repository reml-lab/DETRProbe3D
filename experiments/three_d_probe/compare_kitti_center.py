"""
Compare KITTI 3D center prediction performance:
- Ours: probe on DETR embeddings (linear / mlp)
- MonoDETR: prediction txt files (optional)

Primary metrics:
  - x_mae_m, y_mae_m, z_mae_m
  - center_mae_m (L1 over xyz)
  - center_rmse_m
  - center_l2_mean_m

Usage:
  python -m experiments.three_d_probe.compare_kitti_center \
      --probe_input outputs/three_d_probe/kitti3d_deformable-detr.npz \
      --probe_mode both \
      --monodetr_pred_dir third_party/MonoDETR/outputs/monodetr/outputs/data \
      --kitti_root data/kitti3d
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from core.probes.checkpoint import probe_checkpoint_name, save_probe_checkpoint
from core.probes.linear_probe import train_probe
from core.utils.iou import compute_iou_matrix
from core.utils.kitti3d_gt import get_split, parse_label_file


VEHICLE_CLASSES = ("Car", "Van", "Truck")


def make_frame_target6_key(
    frame_id: str,
    target6: np.ndarray,
    decimals: int = 4,
) -> str:
    arr = np.asarray(target6, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 6:
        raise ValueError(f"target6 must have shape [6], got {arr.shape}")
    vals = ",".join(f"{float(v):.{decimals}f}" for v in arr)
    return f"{str(frame_id)}:{vals}"


def build_allowed_keys_from_npz(
    npz_path: str,
    split: Optional[str],
    decimals: int = 4,
) -> Set[str]:
    data = np.load(npz_path, allow_pickle=True)
    if "frame_ids" not in data or "targets_8d" not in data:
        raise ValueError(
            f"{npz_path} must contain frame_ids and targets_8d for aligned-key filtering.",
        )
    frame_ids = data["frame_ids"].astype(object)
    targets = data["targets_8d"][:, :6].astype(np.float32)

    if split is not None and "splits" in data:
        splits = data["splits"].astype(object)
        mask = splits == split
        frame_ids = frame_ids[mask]
        targets = targets[mask]

    allowed: Set[str] = set()
    for i in range(len(frame_ids)):
        allowed.add(make_frame_target6_key(str(frame_ids[i]), targets[i], decimals=decimals))
    return allowed


def center_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    diff = y_true - y_pred
    abs_diff = np.abs(diff)
    l2 = np.linalg.norm(diff, axis=1)

    return {
        "x_mae_m": float(abs_diff[:, 0].mean()),
        "y_mae_m": float(abs_diff[:, 1].mean()),
        "z_mae_m": float(abs_diff[:, 2].mean()),
        "center_mae_m": float(abs_diff.mean()),
        "center_rmse_m": float(np.sqrt(np.mean(diff ** 2))),
        "center_l2_mean_m": float(l2.mean()),
        "n_eval": int(len(y_true)),
    }


def build_bbox_features(boxes_xyxy: np.ndarray, img_hw: np.ndarray) -> np.ndarray:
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


def train_eval_probe_center(
    npz_path: str,
    probe: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    linear_solver: str,
    ridge_lambda: float,
    hidden_dim: int,
    transformer_layers: int,
    transformer_heads: int,
    transformer_tokens: int,
    transformer_dropout: float,
    run_geometric: bool,
    save_probe_dir: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    data = np.load(npz_path, allow_pickle=True)

    embeddings = data["embeddings"].astype(np.float32)
    targets_center = data["targets_8d"][:, 0:3].astype(np.float32)
    splits = data["splits"]
    model_name = str(data["extractor_name"])

    train_idx = np.where(splits == "train")[0]
    val_idx = np.where(splits == "val")[0]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError(f"Empty train/val split in {npz_path}")

    split = (train_idx.astype(np.int64), val_idx.astype(np.int64))

    results: Dict[str, Dict[str, float]] = {}

    probe_out = train_probe(
        embeddings,
        targets_center,
        output_dim=3,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        loss_fn="mse",
        split_indices=split,
        probe=probe,
        hidden_dim=hidden_dim,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        transformer_tokens=transformer_tokens,
        transformer_dropout=transformer_dropout,
        linear_solver=linear_solver,
        ridge_lambda=ridge_lambda,
    )
    probe_metrics = center_metrics(probe_out["y_true"], probe_out["y_pred"])
    results[f"Probe ({probe})"] = probe_metrics

    if save_probe_dir:
        dataset = str(data.get("dataset", "kitti3d"))
        ckpt_name = probe_checkpoint_name(
            dataset=dataset,
            detector=model_name,
            task="kitti3d_center",
            probe=probe,
        )
        ckpt_path = os.path.join(save_probe_dir, ckpt_name)
        save_probe_checkpoint(
            ckpt_path,
            probe_out["model"],
            task="kitti3d_center",
            dataset=dataset,
            detector=model_name,
            probe=probe,
            input_dim=int(embeddings.shape[1]),
            output_dim=3,
            hidden_dim=int(hidden_dim),
            train_config={
                "epochs": int(epochs),
                "batch_size": int(batch_size),
                "lr": float(lr),
                "seed": int(seed),
                "split_mode": "kitti3d_train_val",
                "linear_solver": str(linear_solver),
                "ridge_lambda": float(ridge_lambda),
                "transformer_layers": int(transformer_layers),
                "transformer_heads": int(transformer_heads),
                "transformer_tokens": int(transformer_tokens),
                "transformer_dropout": float(transformer_dropout),
            },
            metrics=probe_metrics,
            source={"probe_input": os.path.abspath(npz_path)},
            extra={
                "test_indices": probe_out["test_indices"],
                "transformer_layers": int(transformer_layers),
                "transformer_heads": int(transformer_heads),
                "transformer_tokens": int(transformer_tokens),
                "transformer_dropout": float(transformer_dropout),
            },
        )
        print(f"  Saved probe checkpoint: {ckpt_path}")

    if run_geometric:
        if "boxes_xyxy" not in data or "img_hw" not in data:
            raise ValueError(f"Missing boxes_xyxy/img_hw in {npz_path} for geometric baseline.")
        geo_features = build_bbox_features(data["boxes_xyxy"], data["img_hw"])
        geo_out = train_probe(
            geo_features,
            targets_center,
            output_dim=3,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            loss_fn="mse",
            split_indices=split,
            probe=probe,
            hidden_dim=hidden_dim,
            transformer_layers=transformer_layers,
            transformer_heads=transformer_heads,
            transformer_tokens=transformer_tokens,
            transformer_dropout=transformer_dropout,
            linear_solver=linear_solver,
            ridge_lambda=ridge_lambda,
        )
        results[f"Geometric ({probe})"] = center_metrics(geo_out["y_true"], geo_out["y_pred"])

    return {model_name: results}


def parse_kitti_pred_file(
    pred_path: str,
    score_thr: float,
    allowed_classes: Tuple[str, ...],
) -> List[dict]:
    preds: List[dict] = []
    if not os.path.exists(pred_path):
        return preds

    with open(pred_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 16:
                continue
            cls = parts[0]
            if cls not in allowed_classes:
                continue

            score = float(parts[15])
            if score < score_thr:
                continue

            x1, y1, x2, y2 = map(float, parts[4:8])
            h, w, l = map(float, parts[8:11])
            x, y, z = map(float, parts[11:14])
            ry = float(parts[14])

            preds.append(
                {
                    "class": cls,
                    "score": score,
                    "bbox_xyxy": np.array([x1, y1, x2, y2], dtype=np.float32),
                    "dimensions_hwl": np.array([h, w, l], dtype=np.float32),
                    "location": np.array([x, y, z], dtype=np.float32),
                    "rotation_y": ry,
                }
            )

    preds.sort(key=lambda d: d["score"], reverse=True)
    return preds


def match_pred_to_gt(
    preds: List[dict],
    gts: List[dict],
    iou_thr: float,
) -> List[Tuple[int, int]]:
    if len(preds) == 0 or len(gts) == 0:
        return []

    pred_boxes = np.stack([p["bbox_xyxy"] for p in preds], axis=0)
    gt_boxes = np.stack([g["bbox_xyxy"] for g in gts], axis=0)
    iou = compute_iou_matrix(pred_boxes, gt_boxes)

    matches: List[Tuple[int, int]] = []
    used_gt = set()
    for pi in range(len(preds)):
        gj = int(np.argmax(iou[pi]))
        if iou[pi, gj] >= iou_thr and gj not in used_gt:
            matches.append((pi, gj))
            used_gt.add(gj)
    return matches


def eval_monodetr_center(
    pred_dir: str,
    kitti_root: str,
    split: str,
    iou_thr: float,
    score_thr: float,
    classes: Tuple[str, ...],
    allowed_keys: Optional[Set[str]] = None,
    key_decimals: int = 4,
) -> Dict[str, float]:
    frame_ids = get_split(split)
    if len(frame_ids) == 0:
        raise ValueError(f"No frame IDs found for split='{split}'.")

    gt_locations: List[np.ndarray] = []
    pred_locations: List[np.ndarray] = []

    n_missing_pred = 0
    n_frames_with_gt = 0
    n_matched = 0
    n_filtered_by_aligned = 0

    for fid in frame_ids:
        label_path = os.path.join(kitti_root, "training", "label_2", f"{fid}.txt")
        gt_objects = parse_label_file(label_path, classes=classes)
        if len(gt_objects) == 0:
            continue

        n_frames_with_gt += 1

        pred_path = os.path.join(pred_dir, f"{fid}.txt")
        preds = parse_kitti_pred_file(pred_path, score_thr=score_thr, allowed_classes=classes)
        if len(preds) == 0:
            n_missing_pred += 1
            continue

        pairs = match_pred_to_gt(preds, gt_objects, iou_thr=iou_thr)
        if len(pairs) == 0:
            continue

        for pi, gi in pairs:
            gt_obj = gt_objects[gi]
            gt_key = make_frame_target6_key(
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

            if allowed_keys is not None and gt_key not in allowed_keys:
                n_filtered_by_aligned += 1
                continue

            pred_locations.append(preds[pi]["location"])
            gt_locations.append(gt_obj["location"])
            n_matched += 1

    if len(gt_locations) == 0:
        raise ValueError(
            "MonoDETR evaluation produced no matched predictions. "
            "Check pred_dir/iou_threshold/score_threshold."
        )

    y_true = np.stack(gt_locations, axis=0).astype(np.float32)
    y_pred = np.stack(pred_locations, axis=0).astype(np.float32)
    out = center_metrics(y_true, y_pred)
    out.update(
        {
            "split": split,
            "iou_threshold": float(iou_thr),
            "score_threshold": float(score_thr),
            "n_frames_total": int(len(frame_ids)),
            "n_frames_with_gt": int(n_frames_with_gt),
            "n_frames_missing_pred": int(n_missing_pred),
            "n_matched": int(n_matched),
            "n_filtered_by_aligned": int(n_filtered_by_aligned),
            "aligned_filter_enabled": bool(allowed_keys is not None),
        }
    )
    return out


def print_results(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    print("\n" + "=" * 96)
    print("KITTI 3D Center Comparison")
    print("=" * 96)
    for model_name, methods in results.items():
        print(f"\n[{model_name}]")
        for method, met in methods.items():
            print(
                f"  {method:<22} "
                f"x/y/z MAE={met['x_mae_m']:.3f}/{met['y_mae_m']:.3f}/{met['z_mae_m']:.3f}  "
                f"center_rmse={met['center_rmse_m']:.3f}  "
                f"center_l2={met['center_l2_mean_m']:.3f}  "
                f"n={int(met['n_eval'])}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare KITTI center prediction with MonoDETR")
    parser.add_argument("--probe_input", type=str, nargs="+", required=True)
    parser.add_argument("--kitti_root", type=str, default="data/kitti3d")
    parser.add_argument("--output_dir", type=str, default="./outputs/three_d_probe/results_kitti_center")
    parser.add_argument(
        "--save_probe_dir", type=str, default=None,
        help="Optional directory where trained embedding probe checkpoints are saved.",
    )

    parser.add_argument(
        "--probe_mode",
        type=str,
        default="both",
        choices=["linear", "mlp", "transformer", "both", "all"],
        help="Probe architectures to run for DETR embeddings.",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--transformer_layers", type=int, default=2)
    parser.add_argument("--transformer_heads", type=int, default=8)
    parser.add_argument("--transformer_tokens", type=int, default=8)
    parser.add_argument("--transformer_dropout", type=float, default=0.1)
    parser.add_argument("--with_geometric", action="store_true")

    parser.add_argument("--linear_solver", type=str, default="closed_form", choices=["sgd", "closed_form"])
    parser.add_argument("--ridge_lambda", type=float, default=0.0)

    parser.add_argument("--monodetr_pred_dir", type=str, default=None)
    parser.add_argument(
        "--monodetr_align_npz",
        type=str,
        default=None,
        help="Optional aligned probe npz path. If set, MonoDETR matches are filtered to GT keys present in this npz (same split).",
    )
    parser.add_argument(
        "--monodetr_align_decimals",
        type=int,
        default=4,
        help="Rounding decimals for (frame, target6) aligned key matching.",
    )
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument("--score_threshold", type=float, default=0.2)

    args = parser.parse_args()

    if args.output_dir is None or str(args.output_dir).strip() == "":
        args.output_dir = "./outputs/three_d_probe/results_kitti_center"

    probe_inputs = [p for p in args.probe_input if p is not None and str(p).strip() != ""]
    if not probe_inputs:
        raise ValueError("No valid --probe_input paths provided.")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.probe_mode == "both":
        probe_list = ["linear", "mlp"]
    elif args.probe_mode == "all":
        probe_list = ["linear", "mlp", "transformer"]
    else:
        probe_list = [args.probe_mode]

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for npz_path in probe_inputs:
        model_agg: Dict[str, Dict[str, float]] = {}
        model_name = None

        for probe in probe_list:
            linear_solver = args.linear_solver if probe == "linear" else "sgd"
            model_res = train_eval_probe_center(
                npz_path=npz_path,
                probe=probe,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                linear_solver=linear_solver,
                ridge_lambda=args.ridge_lambda,
                hidden_dim=args.hidden_dim,
                transformer_layers=args.transformer_layers,
                transformer_heads=args.transformer_heads,
                transformer_tokens=args.transformer_tokens,
                transformer_dropout=args.transformer_dropout,
                run_geometric=args.with_geometric,
                save_probe_dir=args.save_probe_dir,
            )
            model_name = next(iter(model_res.keys()))
            for method, met in model_res[model_name].items():
                model_agg[method] = met

        if model_name is None:
            continue
        all_results[model_name] = model_agg

    if args.monodetr_pred_dir:
        allowed_keys = None
        if args.monodetr_align_npz:
            allowed_keys = build_allowed_keys_from_npz(
                args.monodetr_align_npz,
                split=args.split,
                decimals=args.monodetr_align_decimals,
            )
            print(
                f"\n[MonoDETR aligned filter] npz={args.monodetr_align_npz}  "
                f"split={args.split}  keys={len(allowed_keys)}  "
                f"decimals={args.monodetr_align_decimals}",
            )

        monodetr_metrics = eval_monodetr_center(
            pred_dir=args.monodetr_pred_dir,
            kitti_root=args.kitti_root,
            split=args.split,
            iou_thr=args.iou_threshold,
            score_thr=args.score_threshold,
            classes=VEHICLE_CLASSES,
            allowed_keys=allowed_keys,
            key_decimals=args.monodetr_align_decimals,
        )
        all_results["MonoDETR"] = {"MonoDETR": monodetr_metrics}

    print_results(all_results)

    out = {
        "config": {
            "probe_input": probe_inputs,
            "kitti_root": args.kitti_root,
            "probe_mode": args.probe_mode,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "hidden_dim": args.hidden_dim,
            "transformer_layers": args.transformer_layers,
            "transformer_heads": args.transformer_heads,
            "transformer_tokens": args.transformer_tokens,
            "transformer_dropout": args.transformer_dropout,
            "with_geometric": bool(args.with_geometric),
            "save_probe_dir": args.save_probe_dir,
            "linear_solver": args.linear_solver,
            "ridge_lambda": args.ridge_lambda,
            "monodetr_pred_dir": args.monodetr_pred_dir,
            "monodetr_align_npz": args.monodetr_align_npz,
            "monodetr_align_decimals": args.monodetr_align_decimals,
            "split": args.split,
            "iou_threshold": args.iou_threshold,
            "score_threshold": args.score_threshold,
        },
        "results": all_results,
    }

    out_path = os.path.join(args.output_dir, "kitti_center_compare.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
