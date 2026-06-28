"""
Build a MonoDETR probe dataset on VKITTI2 by aligning MonoDETR queries to an
existing aligned Stage-1 depth file.

This script does NOT retrain MonoDETR. It:
1) Loads a reference aligned Stage-1 file (e.g., aligned_deformable-detr.npz).
2) Runs MonoDETR once per unique image.
3) Captures last decoder query features (dim=256) via forward hook.
4) Matches each reference bbox to MonoDETR detections by best IoU.
5) Saves matched query embeddings + GT center depth in Stage-1 format so
   experiments.depth.compare can train/evaluate probe layers.

Example:
  python -m experiments.depth.monodetr.extract_monodetr_probe_vkitti2 \
      --reference_stage1 outputs/depth/aligned_all/aligned_deformable-detr.npz \
      --output outputs/depth/aligned_all/aligned_monodetr_probe_on_vkitti2.npz \
      --score_threshold 0.2 \
      --match_iou_threshold 0.3
"""

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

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
    target_class_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits = out["pred_logits"][0].detach().cpu().float()  # [Q, C]
    boxes = out["pred_boxes"][0].detach().cpu().float()    # [Q, 6] cxcylrtb
    depth = out["pred_depth"][0, :, 0].detach().cpu().float()  # [Q]

    probs = torch.sigmoid(logits)
    scores, classes = torch.max(probs, dim=-1)
    query_indices = torch.arange(logits.shape[0], dtype=torch.long)

    keep = scores >= float(score_thr)
    if int(target_class_id) >= 0:
        keep = keep & (classes == int(target_class_id))

    if not keep.any():
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    boxes = boxes[keep]
    depth = depth[keep]
    classes = classes[keep]
    scores = scores[keep]
    query_indices = query_indices[keep]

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
        depth.numpy().astype(np.float32),
        classes.numpy().astype(np.int32),
        scores.numpy().astype(np.float32),
        query_indices.numpy().astype(np.int64),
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


def _require_keys(data: np.lib.npyio.NpzFile, path: str, keys: List[str]) -> None:
    for k in keys:
        if k not in data:
            raise ValueError(f"Missing key '{k}' in reference stage1 file: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract MonoDETR query embeddings aligned to VKITTI2 reference detections",
    )
    parser.add_argument(
        "--reference_stage1",
        type=str,
        default="outputs/depth/aligned_all/aligned_deformable-detr.npz",
        help="Reference aligned Stage-1 npz (defines GT depth targets + bboxes to match).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/depth/aligned_all/aligned_monodetr_probe_on_vkitti2.npz",
        help="Output Stage-1 npz with MonoDETR embeddings.",
    )
    parser.add_argument("--monodetr_root", type=str, default="third_party/MonoDETR")
    parser.add_argument("--config", type=str, default="third_party/MonoDETR/configs/monodetr.yaml")
    parser.add_argument("--checkpoint", type=str, default="third_party/MonoDETR/checkpoint_best_1.pth")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--vkitti_root", type=str, default="data/vkitti2")
    parser.add_argument("--score_threshold", type=float, default=0.2)
    parser.add_argument(
        "--target_class_id",
        type=int,
        default=1,
        help="Class ID filter for MonoDETR predictions (use -1 to keep all classes).",
    )
    parser.add_argument("--match_iou_threshold", type=float, default=0.3)
    parser.add_argument("--min_depth", type=float, default=0.5)
    parser.add_argument("--max_depth", type=float, default=100.0)
    parser.add_argument("--fixed_height", type=int, default=None)
    parser.add_argument("--fixed_width", type=int, default=None)
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Optional cap on unique images to process (for quick tests).",
    )
    parser.add_argument("--progress_every", type=int, default=100)
    args = parser.parse_args()

    if (args.fixed_height is None) ^ (args.fixed_width is None):
        raise ValueError("Use --fixed_height and --fixed_width together.")

    ref = np.load(args.reference_stage1, allow_pickle=True)
    _require_keys(
        ref,
        args.reference_stage1,
        ["rgb_paths", "boxes_xyxy", "gt_depths"],
    )
    rgb_paths = ref["rgb_paths"].astype(object)
    boxes_ref = ref["boxes_xyxy"].astype(np.float32)
    gt_depths_ref = ref["gt_depths"].astype(np.float32)

    centers_ref = ref["centers"].astype(np.int32) if "centers" in ref else None
    img_hw_ref = ref["img_hw"].astype(np.int32) if "img_hw" in ref else None
    if "img_indices" in ref:
        img_indices_ref = ref["img_indices"].astype(np.int32)
    else:
        img_indices_ref = np.arange(len(rgb_paths), dtype=np.int32)

    img_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(rgb_paths):
        img_to_indices[str(p)].append(i)
    img_items = list(img_to_indices.items())
    if args.max_images is not None:
        img_items = img_items[: max(1, int(args.max_images))]

    device = torch.device(args.device)
    model = load_monodetr_model(
        monodetr_root=args.monodetr_root,
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=device,
    )
    sync_cuda_if_needed(args.device)

    # Capture last decoder query features feeding the final class head.
    captured: Dict[str, torch.Tensor] = {}
    class_head = model.class_embed[-1] if isinstance(model.class_embed, torch.nn.ModuleList) else model.class_embed

    def _capture_pre_hook(module: torch.nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
        captured["queries"] = inputs[0].detach()

    hook_handle = class_head.register_forward_pre_hook(_capture_pre_hook)

    all_embeddings: List[np.ndarray] = []
    all_gt_depths: List[float] = []
    all_centers: List[np.ndarray] = []
    all_boxes: List[np.ndarray] = []
    all_img_hw: List[np.ndarray] = []
    all_scores: List[float] = []
    all_classes: List[int] = []
    all_rgb_paths: List[str] = []
    all_img_indices: List[int] = []
    all_match_iou: List[float] = []

    calib_cache: Dict[Tuple[str, str], Dict[int, np.ndarray]] = {}
    n_total_ref = len(rgb_paths)
    n_matched = 0

    print("\n" + "=" * 88)
    print("MonoDETR probe extraction on VKITTI2")
    print("=" * 88)
    print(f"  Reference stage1: {args.reference_stage1}")
    print(f"  Reference detections: {n_total_ref}")
    print(f"  Unique images (selected): {len(img_items)} / {len(img_to_indices)}")
    print(f"  score_threshold: {args.score_threshold}")
    print(f"  target_class_id: {args.target_class_id}")
    print(f"  match_iou_threshold: {args.match_iou_threshold}")

    try:
        for img_n, (img_path, det_indices) in enumerate(img_items):
            if img_n % max(1, args.progress_every) == 0:
                print(f"  [{img_n}/{len(img_items)}] matched={n_matched}")

            bgr = cv2.imread(img_path)
            if bgr is None:
                continue

            try:
                scene, variant, frame = parse_rgb_path(img_path)
            except Exception:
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

            if "queries" not in captured:
                continue
            query_embeddings = captured.pop("queries")[0].detach().cpu().numpy().astype(np.float32)  # [Q, D]

            pred_boxes, _pred_depth, pred_classes, pred_scores, pred_qidx = decode_monodetr_predictions(
                out=out,
                img_h=h,
                img_w=w,
                score_thr=args.score_threshold,
                target_class_id=args.target_class_id,
            )
            if pred_boxes.shape[0] == 0:
                continue

            for idx in det_indices:
                gt_d = float(gt_depths_ref[idx])
                if not np.isfinite(gt_d) or not (args.min_depth < gt_d < args.max_depth):
                    continue

                ious = pairwise_iou_xyxy(boxes_ref[idx], pred_boxes)
                if ious.shape[0] == 0:
                    continue
                j = int(np.argmax(ious))
                best_iou = float(ious[j])
                if best_iou < args.match_iou_threshold:
                    continue

                q = int(pred_qidx[j])
                if q < 0 or q >= query_embeddings.shape[0]:
                    continue

                all_embeddings.append(query_embeddings[q])
                all_gt_depths.append(gt_d)
                all_boxes.append(boxes_ref[idx].astype(np.int32))

                if centers_ref is not None:
                    ctr = centers_ref[idx].astype(np.int32)
                else:
                    x1, y1, x2, y2 = boxes_ref[idx]
                    ctr = np.array(
                        [int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5))],
                        dtype=np.int32,
                    )
                all_centers.append(ctr)

                if img_hw_ref is not None:
                    hw = img_hw_ref[idx].astype(np.int32)
                else:
                    hw = np.array([int(bgr.shape[0]), int(bgr.shape[1])], dtype=np.int32)
                all_img_hw.append(hw)

                all_scores.append(float(pred_scores[j]))
                all_classes.append(int(pred_classes[j]))
                all_rgb_paths.append(str(rgb_paths[idx]))
                all_img_indices.append(int(img_indices_ref[idx]))
                all_match_iou.append(best_iou)
                n_matched += 1
    finally:
        hook_handle.remove()

    if n_matched == 0:
        raise ValueError(
            "No matched samples found. Try lowering --match_iou_threshold "
            "or using --target_class_id -1.",
        )

    embeddings = np.stack(all_embeddings, axis=0).astype(np.float32)
    gt_depths = np.array(all_gt_depths, dtype=np.float32)
    centers = np.stack(all_centers, axis=0).astype(np.int32)
    boxes_xyxy = np.stack(all_boxes, axis=0).astype(np.int32)
    img_hw = np.stack(all_img_hw, axis=0).astype(np.int32)
    scores = np.array(all_scores, dtype=np.float32)
    classes = np.array(all_classes, dtype=np.int32)
    rgb_paths_out = np.array(all_rgb_paths, dtype=object)
    img_indices = np.array(all_img_indices, dtype=np.int32)
    match_iou = np.array(all_match_iou, dtype=np.float32)

    ckpt_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    extractor_name = f"MonoDETR-{ckpt_name}"

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        embeddings=embeddings,
        gt_depths=gt_depths,
        centers=centers,
        boxes_xyxy=boxes_xyxy,
        img_hw=img_hw,
        scores=scores,
        classes=classes,
        rgb_paths=rgb_paths_out,
        img_indices=img_indices,
        match_iou=match_iou,
        extractor_name=extractor_name,
        embedding_dim=int(embeddings.shape[1]),
        source_stage1=os.path.abspath(args.reference_stage1),
        score_threshold=float(args.score_threshold),
        target_class_id=int(args.target_class_id),
        match_iou_threshold=float(args.match_iou_threshold),
    )

    uniq_imgs = len(np.unique(img_indices))
    print("\n" + "=" * 88)
    print("Extraction summary")
    print("=" * 88)
    print(f"  Output: {args.output}")
    print(f"  Matched detections: {len(embeddings)} / {n_total_ref} ({100.0 * len(embeddings) / max(1, n_total_ref):.2f}%)")
    print(f"  Unique images kept: {uniq_imgs}")
    print(f"  Embedding dim: {embeddings.shape[1]}")
    print(f"  Match IoU mean/median: {match_iou.mean():.4f} / {np.median(match_iou):.4f}")
    print(f"  Depth range: [{gt_depths.min():.3f}, {gt_depths.max():.3f}]")


if __name__ == "__main__":
    main()
