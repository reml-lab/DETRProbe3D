"""
Stage 1 (NYU Depth V2): Extract DETR embeddings + GT depth at bbox centers.

Runs a HuggingFace DETR model on NYU v2 indoor scenes and saves
embeddings, GT depth, bounding box data to a .npz file.
Output format is identical to ``extract.py`` so that ``compare.py`` and
``baseline_da.py`` work without modification.

NYU v2 depth is already in meters — no scale conversion needed.

Usage:
    python -m experiments.depth.extract_nyuv2

    python -m experiments.depth.extract_nyuv2 \
        --model SenseTime/deformable-detr

    python -m experiments.depth.extract_nyuv2 \
        --model facebook/detr-resnet-50
"""

import argparse
import os

import numpy as np

from core.extractors.hf_extractor import HFDETRExtractor
from core.utils.datasets import NYUv2Dataset


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1 (NYU v2): Extract DETR depth data",
    )
    parser.add_argument(
        "--model", type=str, default="PekingU/rtdetr_v2_r50vd",
        help="HuggingFace model ID",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--mat_path", type=str,
        default="data/nyuv2/nyu_depth_v2_labeled.mat",
    )
    parser.add_argument("--conf_threshold", type=float, default=0.5)
    parser.add_argument("--min_depth", type=float, default=0.1)
    parser.add_argument("--max_depth", type=float, default=10.0)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        safe_name = args.model.split("/")[-1]
        args.output = f"./outputs/depth/nyuv2_stage1_{safe_name}.npz"

    extractor = HFDETRExtractor(args.model, device=args.device)
    extractor.load_model()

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

    n_images = len(ds)
    print(f"\nExtracting with {extractor.model_name}...")
    print(f"  Images: {n_images}, conf>{args.conf_threshold}, "
          f"depth=[{args.min_depth}, {args.max_depth}]m")

    skipped_depth = 0
    for idx in range(n_images):
        if idx % 100 == 0:
            print(f"  [{idx}/{n_images}] detections so far: {len(all_embeddings)}")

        bgr = ds.get_rgb(idx)
        gt_depth_map = ds.get_depth(idx)

        result = extractor.extract(bgr)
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
                all_gt_depths.append(gt_d)
                all_centers.append([cx, cy])
                all_boxes.append(filtered.boxes_xyxy[i])
                all_img_hw.append([bgr.shape[0], bgr.shape[1]])
                all_scores.append(filtered.scores[i])
                all_classes.append(filtered.classes[i])
                all_img_indices.append(idx)

    ds.close()

    n_det = len(all_embeddings)
    if n_det == 0:
        raise ValueError(
            "No valid detections found. "
            "Try lowering --conf_threshold or adjusting depth range.",
        )

    print(f"\n  Done: {n_det} detections from {n_images} images")
    print(f"  Skipped (zero depth): {skipped_depth}")

    gt_arr = np.array(all_gt_depths, dtype=np.float32)
    print(f"  GT depth range: [{gt_arr.min():.2f}, {gt_arr.max():.2f}] m")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # rgb_paths not available (data comes from .mat), store index instead
    np.savez(
        args.output,
        embeddings=np.array(all_embeddings, dtype=np.float32),
        gt_depths=gt_arr,
        centers=np.array(all_centers, dtype=np.int32),
        boxes_xyxy=np.array(all_boxes, dtype=np.int32),
        img_hw=np.array(all_img_hw, dtype=np.int32),
        scores=np.array(all_scores, dtype=np.float32),
        classes=np.array(all_classes, dtype=np.int32),
        img_indices=np.array(all_img_indices, dtype=np.int32),
        extractor_name=extractor.model_name,
        embedding_dim=extractor.embedding_dim,
        dataset="nyuv2",
        mat_path=args.mat_path,
    )
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
