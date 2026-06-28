"""
Extract decoder-layer DETR query embeddings for object-center depth probes.

This is a layer-wise version of experiments.depth.extract / extract_nyuv2.
It saves the usual Stage-1 fields plus:

  - layer_embeddings: [L, N, D] float32
  - layer_names:      [L] object/string array

The regular "embeddings" key is kept as the final decoder representation so
existing depth tools can still read the output.
"""

import argparse
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.extractors.hf_extractor import HFDETRExtractor
from core.utils.datasets import NYUv2Dataset, get_vkitti2_pairs, load_vkitti2_depth


def _append_layer_states(
    layer_store: Dict[str, List[np.ndarray]],
    hidden_states: Optional[Dict[str, np.ndarray]],
    det_idx: int,
) -> None:
    if not hidden_states:
        raise ValueError(
            "Extractor returned no hidden states. "
            "Check that the model supports output_hidden_states=True.",
        )
    for name, states in hidden_states.items():
        layer_store.setdefault(name, []).append(states[det_idx])


def _finalize_layer_embeddings(
    layer_store: Dict[str, List[np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    if not layer_store:
        raise ValueError("No layer embeddings were collected.")

    def sort_key(name: str):
        if name == "final":
            return (10_000, name)
        if name.startswith("layer_"):
            try:
                return (int(name.split("_", 1)[1]), name)
            except ValueError:
                pass
        return (9_000, name)

    layer_names = sorted(layer_store.keys(), key=sort_key)
    lengths = {name: len(layer_store[name]) for name in layer_names}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Layer stores have mismatched lengths: {lengths}")

    layer_embeddings = np.stack(
        [np.asarray(layer_store[name], dtype=np.float32) for name in layer_names],
        axis=0,
    )
    return np.asarray(layer_names, dtype=object), layer_embeddings


def extract_vkitti2(args: argparse.Namespace, extractor: HFDETRExtractor) -> Dict:
    target_class = extractor.get_class_id(args.target_label)
    print(f"\n  Target: '{args.target_label}' -> class_id={target_class}")

    print("\nCollecting VKITTI2 image pairs...")
    pairs = get_vkitti2_pairs(
        args.data_root,
        scenes=args.scenes,
        variants=args.variants,
    )
    if not pairs:
        raise ValueError("No VKITTI2 image pairs found.")

    all_embeddings = []
    all_gt_depths = []
    all_centers = []
    all_boxes = []
    all_img_hw = []
    all_scores = []
    all_classes = []
    all_rgb_paths = []
    all_img_indices = []
    layer_store: Dict[str, List[np.ndarray]] = {}

    print(f"\nExtracting VKITTI2 with {extractor.model_name}...")
    print(
        f"  Images: {len(pairs)}, label='{args.target_label}' (id={target_class}), "
        f"conf>{args.conf_threshold}"
    )

    for idx, (rgb_path, depth_path) in enumerate(pairs):
        if args.max_images is not None and idx >= args.max_images:
            break
        if idx % 100 == 0:
            print(f"  [{idx}/{len(pairs)}] detections so far: {len(all_embeddings)}")

        rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            continue
        try:
            gt_depth_map = load_vkitti2_depth(depth_path)
        except ValueError:
            continue

        result = extractor.extract(rgb_img, return_hidden_states=True)
        filtered = result.filter(target_class=target_class, min_score=args.conf_threshold)

        for i in range(len(filtered)):
            cx, cy = int(filtered.centers[i, 0]), int(filtered.centers[i, 1])
            gt_d = float(gt_depth_map[cy, cx])
            if args.min_depth < gt_d < args.max_depth:
                all_embeddings.append(filtered.embeddings[i])
                _append_layer_states(layer_store, filtered.hidden_states, i)
                all_gt_depths.append(gt_d)
                all_centers.append([cx, cy])
                all_boxes.append(filtered.boxes_xyxy[i])
                all_img_hw.append([rgb_img.shape[0], rgb_img.shape[1]])
                all_scores.append(filtered.scores[i])
                all_classes.append(filtered.classes[i])
                all_rgb_paths.append(rgb_path)
                all_img_indices.append(idx)

    return {
        "embeddings": np.asarray(all_embeddings, dtype=np.float32),
        "gt_depths": np.asarray(all_gt_depths, dtype=np.float32),
        "centers": np.asarray(all_centers, dtype=np.int32),
        "boxes_xyxy": np.asarray(all_boxes, dtype=np.int32),
        "img_hw": np.asarray(all_img_hw, dtype=np.int32),
        "scores": np.asarray(all_scores, dtype=np.float32),
        "classes": np.asarray(all_classes, dtype=np.int32),
        "rgb_paths": np.asarray(all_rgb_paths, dtype=object),
        "img_indices": np.asarray(all_img_indices, dtype=np.int32),
        "layer_store": layer_store,
        "dataset": "vkitti2",
    }


def extract_nyuv2(args: argparse.Namespace, extractor: HFDETRExtractor) -> Dict:
    print("\nLoading NYU Depth V2...")
    ds = NYUv2Dataset(args.mat_path)

    all_embeddings = []
    all_gt_depths = []
    all_centers = []
    all_boxes = []
    all_img_hw = []
    all_scores = []
    all_classes = []
    all_img_indices = []
    layer_store: Dict[str, List[np.ndarray]] = {}

    n_images = len(ds)
    n_iter = min(n_images, args.max_images) if args.max_images is not None else n_images
    print(f"\nExtracting NYUv2 with {extractor.model_name}...")
    print(
        f"  Images: {n_iter}/{n_images}, conf>{args.conf_threshold}, "
        f"depth=[{args.min_depth}, {args.max_depth}]m"
    )

    skipped_depth = 0
    for idx in range(n_iter):
        if idx % 100 == 0:
            print(f"  [{idx}/{n_iter}] detections so far: {len(all_embeddings)}")

        bgr = ds.get_rgb(idx)
        gt_depth_map = ds.get_depth(idx)

        result = extractor.extract(bgr, return_hidden_states=True)
        filtered = result.filter(min_score=args.conf_threshold)

        for i in range(len(filtered)):
            cx, cy = int(filtered.centers[i, 0]), int(filtered.centers[i, 1])
            if cy >= gt_depth_map.shape[0] or cx >= gt_depth_map.shape[1]:
                continue

            gt_d = float(gt_depth_map[cy, cx])
            if gt_d <= 0:
                skipped_depth += 1
                continue
            if args.min_depth < gt_d < args.max_depth:
                all_embeddings.append(filtered.embeddings[i])
                _append_layer_states(layer_store, filtered.hidden_states, i)
                all_gt_depths.append(gt_d)
                all_centers.append([cx, cy])
                all_boxes.append(filtered.boxes_xyxy[i])
                all_img_hw.append([bgr.shape[0], bgr.shape[1]])
                all_scores.append(filtered.scores[i])
                all_classes.append(filtered.classes[i])
                all_img_indices.append(idx)

    ds.close()
    print(f"  Skipped zero-depth detections: {skipped_depth}")
    return {
        "embeddings": np.asarray(all_embeddings, dtype=np.float32),
        "gt_depths": np.asarray(all_gt_depths, dtype=np.float32),
        "centers": np.asarray(all_centers, dtype=np.int32),
        "boxes_xyxy": np.asarray(all_boxes, dtype=np.int32),
        "img_hw": np.asarray(all_img_hw, dtype=np.int32),
        "scores": np.asarray(all_scores, dtype=np.float32),
        "classes": np.asarray(all_classes, dtype=np.int32),
        "img_indices": np.asarray(all_img_indices, dtype=np.int32),
        "layer_store": layer_store,
        "dataset": "nyuv2",
        "mat_path": args.mat_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract decoder-layer DETR query embeddings for depth probes.",
    )
    parser.add_argument("--dataset", type=str, required=True, choices=["vkitti2", "nyuv2"])
    parser.add_argument("--model", type=str, default="PekingU/rtdetr_v2_r50vd")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/vkitti2",
        help="VKITTI2 root; used only when --dataset vkitti2.",
    )
    parser.add_argument(
        "--mat_path",
        type=str,
        default="data/nyuv2/nyu_depth_v2_labeled.mat",
        help="NYUv2 .mat path; used only when --dataset nyuv2.",
    )
    parser.add_argument("--scenes", type=str, nargs="+", default=None)
    parser.add_argument("--variants", type=str, nargs="+", default=["clone"])
    parser.add_argument("--target_label", type=str, default="car")
    parser.add_argument("--conf_threshold", type=float, default=None)
    parser.add_argument("--min_depth", type=float, default=None)
    parser.add_argument("--max_depth", type=float, default=None)
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Optional smoke-test cap.",
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.conf_threshold is None:
        args.conf_threshold = 0.7 if args.dataset == "vkitti2" else 0.5
    if args.min_depth is None:
        args.min_depth = 0.5 if args.dataset == "vkitti2" else 0.1
    if args.max_depth is None:
        args.max_depth = 100.0 if args.dataset == "vkitti2" else 10.0

    safe_name = args.model.split("/")[-1]
    if args.output is None:
        prefix = "stage1_layers" if args.dataset == "vkitti2" else "nyuv2_stage1_layers"
        args.output = f"./outputs/depth/{prefix}_{safe_name}.npz"

    extractor = HFDETRExtractor(args.model, device=args.device)
    extractor.load_model()

    if args.dataset == "vkitti2":
        payload = extract_vkitti2(args, extractor)
    else:
        payload = extract_nyuv2(args, extractor)

    n_det = len(payload["embeddings"])
    if n_det == 0:
        raise ValueError("No valid detections found.")

    layer_names, layer_embeddings = _finalize_layer_embeddings(payload.pop("layer_store"))
    final_idx = int(np.where(layer_names == "final")[0][0])
    if not np.allclose(payload["embeddings"], layer_embeddings[final_idx], atol=1e-5):
        print("  [WARN] Final layer embeddings differ from the standard embeddings key.")

    print(f"\n  Done: {n_det} detections")
    print(f"  Layers: {', '.join(str(x) for x in layer_names.tolist())}")
    print(f"  Layer tensor: {layer_embeddings.shape}")

    gt_arr = payload["gt_depths"]
    print(f"  GT depth range: [{gt_arr.min():.2f}, {gt_arr.max():.2f}] m")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        **payload,
        layer_embeddings=layer_embeddings,
        layer_names=layer_names,
        extractor_name=extractor.model_name,
        embedding_dim=int(extractor.embedding_dim),
        model_id=args.model,
        conf_threshold=float(args.conf_threshold),
        min_depth=float(args.min_depth),
        max_depth=float(args.max_depth),
        scenes=np.asarray(args.scenes if args.scenes is not None else [], dtype=object),
        variants=np.asarray(args.variants, dtype=object),
        target_label=args.target_label,
    )
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
