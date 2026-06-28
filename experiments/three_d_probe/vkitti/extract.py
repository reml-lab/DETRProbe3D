"""
Extract VKITTI2 3D regression targets for existing DETR detections.

Takes a Stage 1 depth .npz (embeddings + predicted 2D boxes + rgb_paths),
matches each detection to VKITTI2 GT boxes via IoU, then reads 3D targets
from pose.txt using matched track IDs.

Targets per detection:
    - center_xyz_cam: (X, Y, Z)
    - size_whl: (width, height, length)
    - yaw_sincos: (sin(yaw), cos(yaw)), where yaw is configurable:
        * ry: rotation_camera_space_y
        * alpha: KITTI observation angle
Combined 8D target: [X, Y, Z, w, h, l, sin(yaw), cos(yaw)]

Usage:
    python -m experiments.three_d_probe.vkitti.extract \
        --stage1 outputs/depth/stage1_deformable-detr.npz
"""

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np

from core.utils.iou import compute_iou_matrix
from core.utils.vkitti2_gt import load_scene_3d_gt, load_scene_calib, parse_rgb_path


def match_detections_to_gt(
    pred_boxes: np.ndarray,
    gt_dets: List[dict],
    iou_threshold: float = 0.5,
) -> List[int]:
    """Match predicted bboxes to GT bboxes and return track IDs."""
    if len(gt_dets) == 0:
        return [-1] * len(pred_boxes)

    gt_boxes = np.stack([d["bbox_xyxy"] for d in gt_dets])
    gt_track_ids = [d["track_id"] for d in gt_dets]

    iou_mat = compute_iou_matrix(
        pred_boxes.astype(np.float32), gt_boxes.astype(np.float32),
    )

    track_ids = []
    for i in range(len(pred_boxes)):
        best_j = int(np.argmax(iou_mat[i]))
        if iou_mat[i, best_j] >= iou_threshold:
            track_ids.append(gt_track_ids[best_j])
        else:
            track_ids.append(-1)
    return track_ids


def main():
    parser = argparse.ArgumentParser(
        description="Extract VKITTI2 3D targets for DETR detections",
    )
    parser.add_argument(
        "--stage1", type=str, required=True,
        help="Stage 1 depth .npz file with embeddings, boxes_xyxy, rgb_paths.",
    )
    parser.add_argument(
        "--data_root", type=str,
        default="data/vkitti2",
        help="VKITTI2 root directory.",
    )
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument(
        "--include_calib", action="store_true",
        help="If set, attach per-frame camera calibration features [fx,fy,cx,cy,extrinsic(12)].",
    )
    parser.add_argument(
        "--yaw_target", type=str, default="ry", choices=["ry", "alpha"],
        help="Yaw target definition for orientation probe.",
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        s1_base = os.path.basename(args.stage1).replace("stage1_", "").replace(".npz", "")
        args.output = f"./outputs/three_d_probe/three_d_probe_{s1_base}.npz"

    print(f"\nLoading Stage 1: {args.stage1}")
    s1 = np.load(args.stage1, allow_pickle=True)
    if "boxes_xyxy" not in s1:
        raise ValueError("Stage 1 file missing boxes_xyxy. Re-run depth.extract.")
    if "rgb_paths" not in s1:
        raise ValueError("Stage 1 file missing rgb_paths. Re-run depth.extract.")

    embeddings = s1["embeddings"]
    boxes_xyxy = s1["boxes_xyxy"]
    rgb_paths = s1["rgb_paths"]
    scores = s1["scores"] if "scores" in s1 and len(s1["scores"]) == len(embeddings) else None
    name = str(s1["extractor_name"])
    n_det = len(embeddings)

    print(f"  Model: {name}")
    print(f"  Detections: {n_det}")
    print(f"  Matching IoU threshold: {args.iou_threshold}")
    print(f"  Yaw target: {args.yaw_target}")
    print(f"  Include calib: {args.include_calib}")

    gt_cache: Dict[Tuple[str, str], Tuple] = {}
    calib_cache: Dict[Tuple[str, str], Tuple] = {}
    det_groups: Dict[Tuple[str, str, int], List[int]] = {}

    for i in range(n_det):
        scene, variant, frame = parse_rgb_path(str(rgb_paths[i]))
        key = (scene, variant, frame)
        if key not in det_groups:
            det_groups[key] = []
        det_groups[key].append(i)

    print(f"  Unique (scene, variant, frame): {len(det_groups)}")

    keep_indices: List[int] = []
    targets_all: List[np.ndarray] = []
    targets_center: List[np.ndarray] = []
    targets_size: List[np.ndarray] = []
    targets_yaw: List[float] = []
    targets_yaw_sincos: List[np.ndarray] = []
    all_scenes: List[str] = []
    all_variants: List[str] = []
    all_frames: List[int] = []
    all_track_ids: List[int] = []
    all_calib: List[np.ndarray] = []

    missing_gt_files = 0
    unmatched_or_missing_pose = 0

    processed = 0
    for (scene, variant, frame), det_indices in det_groups.items():
        sv_key = (scene, variant)
        if sv_key not in gt_cache:
            try:
                gt_cache[sv_key] = load_scene_3d_gt(args.data_root, scene, variant)
            except FileNotFoundError as e:
                print(f"  [WARN] {e}")
                gt_cache[sv_key] = ({}, {}, {})
                missing_gt_files += 1

        frame_dets, _track_info, frame_pose = gt_cache[sv_key]
        gt_for_frame = frame_dets.get(frame, [])
        pose_for_frame = frame_pose.get(frame, {})

        if args.include_calib:
            if sv_key not in calib_cache:
                try:
                    calib_cache[sv_key] = load_scene_calib(args.data_root, scene, variant)
                except FileNotFoundError as e:
                    print(f"  [WARN] {e}")
                    calib_cache[sv_key] = ({}, {})
            frame_k_map, frame_ext_map = calib_cache[sv_key]
            frame_k = frame_k_map.get(frame)
            frame_ext = frame_ext_map.get(frame)
        else:
            frame_k = None
            frame_ext = None

        pred_boxes = boxes_xyxy[det_indices].astype(np.float32)
        track_ids = match_detections_to_gt(pred_boxes, gt_for_frame, args.iou_threshold)

        for det_idx, tid in zip(det_indices, track_ids):
            if tid < 0 or tid not in pose_for_frame:
                unmatched_or_missing_pose += 1
                continue

            pose = pose_for_frame[tid]
            center = pose["center_xyz_cam"].astype(np.float32)
            size = pose["size_whl"].astype(np.float32)
            yaw = float(pose["yaw_cam"] if args.yaw_target == "ry" else pose["alpha"])
            yaw_sincos = np.array(
                [np.sin(yaw), np.cos(yaw)],
                dtype=np.float32,
            )
            target_8d = np.concatenate([center, size, yaw_sincos], axis=0)

            keep_indices.append(det_idx)
            targets_all.append(target_8d)
            targets_center.append(center)
            targets_size.append(size)
            targets_yaw.append(yaw)
            targets_yaw_sincos.append(yaw_sincos)
            all_scenes.append(scene)
            all_variants.append(variant)
            all_frames.append(frame)
            all_track_ids.append(tid)
            if args.include_calib:
                if frame_k is None or frame_ext is None:
                    # Fall back to zeros to keep array aligned when calib is missing.
                    all_calib.append(np.zeros(16, dtype=np.float32))
                else:
                    all_calib.append(
                        np.concatenate([frame_k, frame_ext], axis=0).astype(np.float32),
                    )

        processed += 1
        if processed % 500 == 0:
            print(f"  [{processed}/{len(det_groups)}] frames processed...")

    if not keep_indices:
        raise ValueError("No matched detections with valid 3D pose targets.")

    keep_indices_arr = np.array(keep_indices, dtype=np.int64)
    targets_all_arr = np.array(targets_all, dtype=np.float32)
    targets_center_arr = np.array(targets_center, dtype=np.float32)
    targets_size_arr = np.array(targets_size, dtype=np.float32)
    targets_yaw_arr = np.array(targets_yaw, dtype=np.float32)
    targets_yaw_sincos_arr = np.array(targets_yaw_sincos, dtype=np.float32)
    calib_features_arr = (
        np.array(all_calib, dtype=np.float32)
        if args.include_calib
        else np.array([], dtype=np.float32)
    )

    print(f"\n  Matched with valid 3D targets: {len(keep_indices_arr)}/{n_det} "
          f"({len(keep_indices_arr) / n_det * 100:.1f}%)")
    print(f"  Unmatched or missing pose: {unmatched_or_missing_pose}")
    if missing_gt_files > 0:
        print(f"  Missing GT files in {missing_gt_files} scene/variant groups.")

    print("\n  Target ranges:")
    print(f"    center X/Y/Z min: {targets_center_arr.min(axis=0)}")
    print(f"    center X/Y/Z max: {targets_center_arr.max(axis=0)}")
    print(f"    size w/h/l min:   {targets_size_arr.min(axis=0)}")
    print(f"    size w/h/l max:   {targets_size_arr.max(axis=0)}")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    np.savez(
        args.output,
        embeddings=embeddings[keep_indices_arr],
        stage1_indices=keep_indices_arr,
        targets_8d=targets_all_arr,
        targets_center=targets_center_arr,
        targets_size=targets_size_arr,
        targets_yaw=targets_yaw_arr,
        targets_yaw_sincos=targets_yaw_sincos_arr,
        scenes=np.array(all_scenes),
        variants=np.array(all_variants),
        frames=np.array(all_frames, dtype=np.int32),
        track_ids=np.array(all_track_ids, dtype=np.int32),
        boxes_xyxy=boxes_xyxy[keep_indices_arr],
        scores=scores[keep_indices_arr] if scores is not None else np.ones(len(keep_indices_arr), dtype=np.float32),
        img_hw=s1["img_hw"][keep_indices_arr] if "img_hw" in s1 else np.array([]),
        calib_features=calib_features_arr,
        calib_feature_dim=(int(calib_features_arr.shape[1]) if args.include_calib else 0),
        include_calib=bool(args.include_calib),
        extractor_name=name,
        embedding_dim=int(s1["embedding_dim"]),
        source_stage1=os.path.abspath(args.stage1),
        iou_threshold=float(args.iou_threshold),
        yaw_target=str(args.yaw_target),
    )
    print(f"  Saved: {args.output}")


if __name__ == "__main__":
    main()
