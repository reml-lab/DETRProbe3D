"""
Stage 1: Extract DETR embeddings + GT depth at bounding box centers.

Runs a HuggingFace DETR model on VKITTI2 and saves embeddings, GT depth,
bounding box centers, and image paths to a .npz file.

Usage:
    # Default: RT-DETR v2 R50-VD
    python -m experiments.depth.extract

    # Different backbone
    python -m experiments.depth.extract --model PekingU/rtdetr_v2_r101vd

    # Quick test with one scene
    python -m experiments.depth.extract --scenes Scene01 --variants clone
"""

import argparse
import os

import cv2
import numpy as np

from core.extractors.hf_extractor import HFDETRExtractor
from core.utils.datasets import get_vkitti2_pairs, load_vkitti2_depth


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Extract DETR depth data")
    parser.add_argument(
        "--model", type=str, default="PekingU/rtdetr_v2_r50vd",
        help="HuggingFace model ID",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--data_root", type=str,
        default="data/vkitti2",
    )
    parser.add_argument("--scenes", type=str, nargs="+", default=None)
    parser.add_argument("--variants", type=str, nargs="+", default=["clone"])
    parser.add_argument(
        "--target_label", type=str, default="car",
        help="Target class name (resolved via model's label map)",
    )
    parser.add_argument("--conf_threshold", type=float, default=0.7)
    parser.add_argument("--min_depth", type=float, default=0.5)
    parser.add_argument("--max_depth", type=float, default=100.0)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # Default output path based on model name
    if args.output is None:
        safe_name = args.model.split("/")[-1]
        args.output = f"./outputs/depth/stage1_{safe_name}.npz"

    # Load extractor
    extractor = HFDETRExtractor(args.model, device=args.device)
    extractor.load_model()

    # Resolve class name -> model-specific ID
    target_class = extractor.get_class_id(args.target_label)
    print(f"\n  Target: '{args.target_label}' -> class_id={target_class}")

    # Collect image pairs
    print("\nCollecting VKITTI2 image pairs...")
    pairs = get_vkitti2_pairs(
        args.data_root, scenes=args.scenes, variants=args.variants,
    )
    if not pairs:
        raise ValueError("No image pairs found.")

    # Extract
    all_embeddings = []
    all_gt_depths = []
    all_centers = []
    all_boxes = []
    all_img_hw = []
    all_scores = []
    all_classes = []
    all_rgb_paths = []
    all_img_indices = []

    n_images = len(pairs)
    print(f"\nExtracting with {extractor.model_name}...")
    print(f"  Images: {n_images}, label='{args.target_label}' (id={target_class}), "
          f"conf>{args.conf_threshold}")

    for idx, (rgb_path, depth_path) in enumerate(pairs):
        if idx % 100 == 0:
            print(f"  [{idx}/{n_images}] ...")

        rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            continue

        try:
            gt_depth_map = load_vkitti2_depth(depth_path)
        except ValueError:
            continue

        result = extractor.extract(rgb_img)
        filtered = result.filter(
            target_class=target_class, min_score=args.conf_threshold,
        )

        for i in range(len(filtered)):
            cx, cy = int(filtered.centers[i, 0]), int(filtered.centers[i, 1])
            gt_d = float(gt_depth_map[cy, cx])

            if args.min_depth < gt_d < args.max_depth:
                all_embeddings.append(filtered.embeddings[i])
                all_gt_depths.append(gt_d)
                all_centers.append([cx, cy])
                all_boxes.append(filtered.boxes_xyxy[i])
                all_img_hw.append([rgb_img.shape[0], rgb_img.shape[1]])
                all_scores.append(filtered.scores[i])
                all_classes.append(filtered.classes[i])
                all_rgb_paths.append(rgb_path)
                all_img_indices.append(idx)

    n_det = len(all_embeddings)
    if n_det == 0:
        raise ValueError("No valid detections found.")

    print(f"\n  Done: {n_det} detections from {n_images} images")

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        embeddings=np.array(all_embeddings, dtype=np.float32),
        gt_depths=np.array(all_gt_depths, dtype=np.float32),
        centers=np.array(all_centers, dtype=np.int32),
        boxes_xyxy=np.array(all_boxes, dtype=np.int32),
        img_hw=np.array(all_img_hw, dtype=np.int32),
        scores=np.array(all_scores, dtype=np.float32),
        classes=np.array(all_classes, dtype=np.int32),
        rgb_paths=np.array(all_rgb_paths, dtype=object),
        img_indices=np.array(all_img_indices, dtype=np.int32),
        extractor_name=extractor.model_name,
        embedding_dim=extractor.embedding_dim,
    )
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
