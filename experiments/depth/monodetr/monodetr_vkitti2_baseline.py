"""
Build a MonoDETR depth baseline on VKITTI2 aligned detections and merge results
into an existing depth comparison JSON (without re-training other probes).

Pipeline:
1) Load aligned Stage-1 detections (e.g., outputs/depth/aligned_all/aligned_deformable-detr.npz).
2) Run MonoDETR once per unique image using per-frame VKITTI2 calibration.
3) Match each aligned bbox to MonoDETR predictions by best IoU and assign depth.
4) Save Stage-2 baseline .npz aligned 1:1 with Stage-1.
5) Evaluate on the same random split protocol (seed/test_size) and append a row
   to an existing comparison_metrics.json.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.utils.metrics import depth_metrics, print_metrics_table
from core.utils.vkitti2_gt import load_scene_calib, parse_rgb_path


def sync_cuda_if_needed(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def preprocess_image(
    image_bgr: np.ndarray,
    fixed_height: int,
    fixed_width: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[float, float]]:
    h0, w0 = image_bgr.shape[:2]
    if fixed_height is not None and fixed_width is not None:
        image_bgr = cv2.resize(image_bgr, (fixed_width, fixed_height), interpolation=cv2.INTER_LINEAR)
    h1, w1 = image_bgr.shape[:2]
    sx = float(w1) / float(w0)
    sy = float(h1) / float(h0)

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    chw = np.transpose(rgb, (2, 0, 1))
    x = torch.from_numpy(chw).unsqueeze(0).to(device)
    return x, (h1, w1), (sx, sy)


def build_p2_from_vkitti_k(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    device: torch.device,
) -> torch.Tensor:
    # If resized, scale intrinsics into the resized image plane.
    fx_s = fx * sx
    fy_s = fy * sy
    cx_s = cx * sx
    cy_s = cy * sy
    p2 = np.array(
        [
            [fx_s, 0.0, cx_s, 0.0],
            [0.0, fy_s, cy_s, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    return torch.from_numpy(p2[None, :, :]).to(device)


def load_monodetr_model(
    monodetr_root: str,
    config_path: str,
    checkpoint_path: str,
    device: torch.device,
):
    mono_root = os.path.abspath(monodetr_root)
    if mono_root not in sys.path:
        sys.path.insert(0, mono_root)

    import yaml
    from lib.helpers.model_helper import build_model

    with open(config_path, "r") as f:
        cfg = yaml.load(f, Loader=yaml.Loader)
    cfg.setdefault("model", {})
    cfg["model"]["backbone_pretrained"] = False

    model, _criterion = build_model(cfg["model"])
    model = model.to(device).eval()

    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    return model


def decode_monodetr_predictions(
    out: Dict[str, torch.Tensor],
    img_h: int,
    img_w: int,
    score_thr: float,
    car_class_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # MonoDETR uses sigmoid logits. pred_boxes are normalized cxcylrtb.
    logits = out["pred_logits"][0].detach().cpu().float()  # [Q, C]
    boxes = out["pred_boxes"][0].detach().cpu().float()    # [Q, 6]
    depths = out["pred_depth"][0, :, 0].detach().cpu().float()  # [Q]

    probs = torch.sigmoid(logits)
    scores, classes = torch.max(probs, dim=-1)

    keep = scores >= float(score_thr)
    if keep.any():
        scores = scores[keep]
        classes = classes[keep]
        boxes = boxes[keep]
        depths = depths[keep]
    else:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    # Prefer car predictions if available.
    car_mask = classes == int(car_class_id)
    if car_mask.any():
        scores = scores[car_mask]
        classes = classes[car_mask]
        boxes = boxes[car_mask]
        depths = depths[car_mask]

    xc = boxes[:, 0] * img_w
    yc = boxes[:, 1] * img_h
    l = boxes[:, 2] * img_w
    r = boxes[:, 3] * img_w
    t = boxes[:, 4] * img_h
    b = boxes[:, 5] * img_h
    x1 = (xc - l).clamp(0, img_w - 1)
    y1 = (yc - t).clamp(0, img_h - 1)
    x2 = (xc + r).clamp(0, img_w - 1)
    y2 = (yc + b).clamp(0, img_h - 1)
    boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1).numpy().astype(np.float32)

    return (
        boxes_xyxy,
        depths.numpy().astype(np.float32),
        classes.numpy().astype(np.int32),
    )


def pairwise_iou_xyxy(one_box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(one_box[0], boxes[:, 0])
    y1 = np.maximum(one_box[1], boxes[:, 1])
    x2 = np.minimum(one_box[2], boxes[:, 2])
    y2 = np.minimum(one_box[3], boxes[:, 3])
    iw = np.maximum(0.0, x2 - x1)
    ih = np.maximum(0.0, y2 - y1)
    inter = iw * ih
    area1 = max(0.0, float(one_box[2] - one_box[0])) * max(0.0, float(one_box[3] - one_box[1]))
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = np.maximum(1e-8, area1 + area2 - inter)
    return (inter / union).astype(np.float32)


def build_stage2_monodetr(args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    s1 = np.load(args.stage1, allow_pickle=True)
    rgb_paths = s1["rgb_paths"].astype(object)
    boxes_xyxy = s1["boxes_xyxy"].astype(np.float32)
    gt_depths = s1["gt_depths"].astype(np.float32)

    img_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(rgb_paths):
        img_to_indices[str(p)].append(i)

    device = torch.device(args.device)
    model = load_monodetr_model(
        monodetr_root=args.monodetr_root,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=device,
    )
    sync_cuda_if_needed(args.device)

    calib_cache: Dict[Tuple[str, str], Dict[int, np.ndarray]] = {}
    baseline_depths = np.full((len(rgb_paths),), np.nan, dtype=np.float32)
    all_pred_depths: List[np.ndarray] = []
    matched_iou: List[float] = []

    print("\n" + "=" * 88)
    print("MonoDETR VKITTI2 baseline generation")
    print("=" * 88)
    print(f"  Stage1: {args.stage1}")
    print(f"  Unique images: {len(img_to_indices)}")
    print(f"  Score threshold: {args.score_threshold}")
    print(f"  Car class id: {args.car_class_id}")
    if args.fixed_height is not None:
        print(f"  Fixed resize (W x H): {args.fixed_width} x {args.fixed_height}")

    for n, (img_path, det_indices) in enumerate(img_to_indices.items()):
        if n % 100 == 0:
            print(f"  [{n}/{len(img_to_indices)}] assigned={np.isfinite(baseline_depths).sum()}")

        bgr = cv2.imread(img_path)
        if bgr is None:
            continue

        try:
            scene, variant, frame = parse_rgb_path(img_path)
        except Exception:
            # If not parseable, skip with NaN fallback later.
            continue

        key = (scene, variant)
        if key not in calib_cache:
            frame_k, _frame_ext = load_scene_calib(args.vkitti_root, scene, variant)
            calib_cache[key] = frame_k
        frame_k = calib_cache[key]
        if frame not in frame_k:
            continue
        fx, fy, cx, cy = frame_k[frame].tolist()

        x, (h, w), (sx, sy) = preprocess_image(
            bgr,
            fixed_height=args.fixed_height,
            fixed_width=args.fixed_width,
            device=device,
        )
        calibs = build_p2_from_vkitti_k(
            fx=fx, fy=fy, cx=cx, cy=cy,
            sx=sx, sy=sy, device=device,
        )
        img_sizes = torch.tensor([[w, h]], dtype=torch.float32, device=device)

        with torch.no_grad():
            out = model(x, calibs, targets=None, img_sizes=img_sizes, dn_args=0)
        sync_cuda_if_needed(args.device)

        pred_boxes, pred_depth, _pred_cls = decode_monodetr_predictions(
            out,
            img_h=h,
            img_w=w,
            score_thr=args.score_threshold,
            car_class_id=args.car_class_id,
        )
        if len(pred_depth) > 0:
            all_pred_depths.append(pred_depth)

        for idx in det_indices:
            tbox = boxes_xyxy[idx].copy()
            # Keep target box in the same space as inference image.
            tbox[0] *= sx
            tbox[2] *= sx
            tbox[1] *= sy
            tbox[3] *= sy

            if pred_boxes.shape[0] == 0:
                continue
            ious = pairwise_iou_xyxy(tbox, pred_boxes)
            j = int(np.argmax(ious))
            baseline_depths[idx] = float(pred_depth[j])
            matched_iou.append(float(ious[j]))

    # Fill any remaining NaNs with a robust prediction-side default.
    nan_mask = ~np.isfinite(baseline_depths)
    if np.any(nan_mask):
        if all_pred_depths:
            global_med = float(np.median(np.concatenate(all_pred_depths)))
        else:
            global_med = 10.0
        baseline_depths[nan_mask] = global_med

    print("\n[MonoDETR assignment summary]")
    print(f"  Assigned detections: {len(baseline_depths)} / {len(baseline_depths)}")
    print(f"  Filled from fallback: {int(np.sum(nan_mask))}")
    if matched_iou:
        arr = np.array(matched_iou, dtype=np.float32)
        print(f"  Match IoU mean/median: {arr.mean():.4f} / {np.median(arr):.4f}")
    print(
        f"  Pred depth range: [{float(np.min(baseline_depths)):.3f}, "
        f"{float(np.max(baseline_depths)):.3f}]"
    )

    os.makedirs(os.path.dirname(args.stage2_out) or ".", exist_ok=True)
    np.savez(
        args.stage2_out,
        baseline_depths=baseline_depths.astype(np.float32),
        baseline_backend="monodetr",
        baseline_model_name="MonoDETR-checkpoint_best_1",
        stage1_path=os.path.abspath(args.stage1),
    )
    print(f"\nSaved stage2 baseline: {args.stage2_out}")
    return gt_depths, baseline_depths


def append_metrics_row(
    gt_depths: np.ndarray,
    pred_depths: np.ndarray,
    base_metrics_json: str,
    out_json: str,
    row_name: str,
    seed: int,
    test_size: float,
) -> Dict[str, float]:
    n = len(gt_depths)
    indices = np.arange(n, dtype=np.int64)
    _train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    y_true = gt_depths[test_idx]
    y_pred = pred_depths[test_idx]
    monodetr_metrics = depth_metrics(y_true, y_pred)

    with open(base_metrics_json, "r") as f:
        base = json.load(f)
    methods = dict(base.get("methods", {}))
    methods[row_name] = monodetr_metrics
    base["methods"] = methods

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(base, f, indent=2)

    print("\n[Comparison with MonoDETR]")
    print_metrics_table({k: methods[k] for k in methods.keys()})
    print(f"\nSaved merged metrics JSON: {out_json}")
    return monodetr_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MonoDETR baseline on VKITTI2 aligned data + merge into existing comparison JSON",
    )
    parser.add_argument(
        "--stage1",
        type=str,
        default="outputs/depth/aligned_all/aligned_deformable-detr.npz",
        help="Aligned VKITTI2 Stage-1 anchor npz.",
    )
    parser.add_argument(
        "--stage2_out",
        type=str,
        default="outputs/depth/aligned_all/stage2_monodetr_aligned_deformable-detr.npz",
        help="Output npz path for MonoDETR baseline depth (aligned 1:1 with stage1).",
    )
    parser.add_argument(
        "--base_metrics_json",
        type=str,
        default="outputs/depth/comparison_aligned_all/comparison_metrics.json",
        help="Existing comparison JSON to append MonoDETR row.",
    )
    parser.add_argument(
        "--merged_metrics_out",
        type=str,
        default="outputs/depth/comparison_aligned_all/comparison_metrics_with_monodetr.json",
        help="Output JSON with appended MonoDETR row.",
    )
    parser.add_argument(
        "--row_name",
        type=str,
        default="MonoDETR (VKITTI2)",
    )

    parser.add_argument("--monodetr-root", type=str, default="third_party/MonoDETR")
    parser.add_argument("--config", type=str, default="third_party/MonoDETR/configs/monodetr.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="third_party/MonoDETR/checkpoint_best_1.pth",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--score_threshold", type=float, default=0.2)
    parser.add_argument("--car_class_id", type=int, default=0)
    parser.add_argument("--vkitti_root", type=str, default="data/vkitti2")
    parser.add_argument("--fixed_height", type=int, default=None)
    parser.add_argument("--fixed_width", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.fixed_height is None) ^ (args.fixed_width is None):
        raise ValueError("Use --fixed_height and --fixed_width together.")

    gt_depths, mono_depths = build_stage2_monodetr(args)
    append_metrics_row(
        gt_depths=gt_depths,
        pred_depths=mono_depths,
        base_metrics_json=args.base_metrics_json,
        out_json=args.merged_metrics_out,
        row_name=args.row_name,
        seed=args.seed,
        test_size=args.test_size,
    )


if __name__ == "__main__":
    main()

