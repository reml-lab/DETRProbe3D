"""
VKITTI2 ground truth text file parsers.

Parses bbox.txt (per-frame GT bounding boxes with track IDs) and
info.txt (per-track metadata including vehicle color) from the
textgt annotation files distributed with Virtual KITTI 2.

File formats:
    bbox.txt: frame cameraID trackID left right top bottom ...
    info.txt: trackID label model color
"""

import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


def parse_bbox_txt(bbox_path: str, camera_id: int = 0) -> Dict[int, List[dict]]:
    """Parse a VKITTI2 bbox.txt file into per-frame GT detections.

    Args:
        bbox_path: Path to bbox.txt (one per scene/variant).
        camera_id: Which camera to use (default: 0 = Camera_0).

    Returns:
        Mapping from frame number to list of dicts, each containing:
            track_id (int), bbox_xyxy (np.ndarray [4] as x1,y1,x2,y2).
    """
    frame_to_dets: Dict[int, List[dict]] = defaultdict(list)

    with open(bbox_path) as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue

            frame = int(parts[0])
            cam = int(parts[1])
            if cam != camera_id:
                continue

            track_id = int(parts[2])
            left = float(parts[3])
            right = float(parts[4])
            top = float(parts[5])
            bottom = float(parts[6])

            # Convert to standard (x1, y1, x2, y2) format
            bbox_xyxy = np.array([left, top, right, bottom], dtype=np.float32)

            frame_to_dets[frame].append({
                "track_id": track_id,
                "bbox_xyxy": bbox_xyxy,
            })

    return dict(frame_to_dets)


def parse_info_txt(info_path: str) -> Dict[int, dict]:
    """Parse a VKITTI2 info.txt file into per-track metadata.

    Args:
        info_path: Path to info.txt (one per scene/variant).

    Returns:
        Mapping from track_id to dict with keys: label, model, color.
    """
    track_info: Dict[int, dict] = {}

    with open(info_path) as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue

            track_id = int(parts[0])
            track_info[track_id] = {
                "label": parts[1],
                "model": parts[2],
                "color": parts[3],
            }

    return track_info


def parse_intrinsic_txt(
    intrinsic_path: str, camera_id: int = 0,
) -> Dict[int, np.ndarray]:
    """Parse VKITTI2 intrinsic.txt into per-frame camera intrinsics.

    Expected columns:
        frame cameraID K[0,0] K[1,1] K[0,2] K[1,2]

    Returns:
        frame -> np.ndarray([fx, fy, cx, cy], float32)
    """
    frame_to_k: Dict[int, np.ndarray] = {}
    with open(intrinsic_path) as f:
        _header = f.readline()
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            frame = int(parts[0])
            cam = int(parts[1])
            if cam != camera_id:
                continue
            fx = float(parts[2])
            fy = float(parts[3])
            cx = float(parts[4])
            cy = float(parts[5])
            frame_to_k[frame] = np.array([fx, fy, cx, cy], dtype=np.float32)
    return frame_to_k


def parse_extrinsic_txt(
    extrinsic_path: str, camera_id: int = 0,
) -> Dict[int, np.ndarray]:
    """Parse VKITTI2 extrinsic.txt into per-frame 3x4 extrinsics.

    Expected columns:
        frame cameraID r1,1 r1,2 r1,3 t1 r2,1 r2,2 r2,3 t2 r3,1 r3,2 r3,3 t3 ...

    Returns:
        frame -> np.ndarray([r11,r12,r13,t1,r21,...,t3], float32), shape [12]
    """
    frame_to_ext: Dict[int, np.ndarray] = {}
    with open(extrinsic_path) as f:
        _header = f.readline()
        for line in f:
            parts = line.strip().split()
            if len(parts) < 14:
                continue
            frame = int(parts[0])
            cam = int(parts[1])
            if cam != camera_id:
                continue
            vals = [float(x) for x in parts[2:14]]
            frame_to_ext[frame] = np.array(vals, dtype=np.float32)
    return frame_to_ext


def parse_pose_txt(
    pose_path: str, camera_id: int = 0,
) -> Dict[int, Dict[int, dict]]:
    """Parse a VKITTI2 pose.txt file into per-frame, per-track 3D targets.

    Args:
        pose_path: Path to pose.txt (one per scene/variant).
        camera_id: Which camera to use (default: 0 = Camera_0).

    Returns:
        Mapping:
            frame -> track_id -> dict with keys:
                center_xyz_cam: np.ndarray [3] (meters; bottom-face center)
                size_whl: np.ndarray [3] (meters, width/height/length)
                yaw_cam: float (rotation_camera_space_y, radians)
                alpha: float (KITTI observation angle, radians)
    """
    frame_to_pose: Dict[int, Dict[int, dict]] = defaultdict(dict)

    with open(pose_path) as f:
        _header = f.readline()  # skip header
        for line in f:
            parts = line.strip().split()
            if len(parts) < 19:
                continue

            frame = int(parts[0])
            cam = int(parts[1])
            if cam != camera_id:
                continue

            track_id = int(parts[2])
            width = float(parts[4])
            height = float(parts[5])
            length = float(parts[6])
            cam_x = float(parts[13])
            cam_y = float(parts[14])
            cam_z = float(parts[15])
            yaw_cam = float(parts[16])
            alpha = float(parts[3])

            frame_to_pose[frame][track_id] = {
                "center_xyz_cam": np.array([cam_x, cam_y, cam_z], dtype=np.float32),
                "size_whl": np.array([width, height, length], dtype=np.float32),
                "yaw_cam": np.float32(yaw_cam),
                "alpha": np.float32(alpha),
            }

    return dict(frame_to_pose)


def parse_rgb_path(rgb_path: str) -> Tuple[str, str, int]:
    """Extract scene, variant, and frame number from a VKITTI2 RGB path.

    Expected format: .../SceneXX/variant/frames/rgb/Camera_0/rgb_NNNNN.jpg

    Args:
        rgb_path: Full path to an RGB image.

    Returns:
        Tuple of (scene, variant, frame_number).
    """
    parts = rgb_path.replace("\\", "/").split("/")

    # Find "frames" in the path and work backwards
    for i, p in enumerate(parts):
        if p == "frames":
            scene = parts[i - 2]
            variant = parts[i - 1]
            break
    else:
        raise ValueError(f"Cannot parse VKITTI2 path: {rgb_path}")

    # Frame number from filename: rgb_00042.jpg -> 42
    fname = os.path.basename(rgb_path)
    frame_str = fname.replace("rgb_", "").replace(".jpg", "")
    frame_num = int(frame_str)

    return scene, variant, frame_num


def load_scene_gt(
    data_root: str, scene: str, variant: str,
) -> Tuple[Dict[int, List[dict]], Dict[int, dict]]:
    """Load both bbox and info GT for a single scene/variant.

    Args:
        data_root: VKITTI2 root directory.
        scene: Scene name (e.g. "Scene01").
        variant: Variant name (e.g. "clone").

    Returns:
        Tuple of (frame_to_dets, track_info) from parse_bbox_txt and
        parse_info_txt respectively.
    """
    scene_dir = os.path.join(data_root, scene, variant)
    bbox_path = os.path.join(scene_dir, "bbox.txt")
    info_path = os.path.join(scene_dir, "info.txt")

    if not os.path.exists(bbox_path):
        raise FileNotFoundError(f"bbox.txt not found: {bbox_path}")
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"info.txt not found: {info_path}")

    frame_dets = parse_bbox_txt(bbox_path)
    track_info = parse_info_txt(info_path)

    return frame_dets, track_info


def load_scene_3d_gt(
    data_root: str, scene: str, variant: str,
) -> Tuple[Dict[int, List[dict]], Dict[int, dict], Dict[int, Dict[int, dict]]]:
    """Load bbox/info/pose GT for a single scene/variant.

    Args:
        data_root: VKITTI2 root directory.
        scene: Scene name (e.g. "Scene01").
        variant: Variant name (e.g. "clone").

    Returns:
        (frame_dets, track_info, frame_pose_by_track)
    """
    scene_dir = os.path.join(data_root, scene, variant)
    bbox_path = os.path.join(scene_dir, "bbox.txt")
    info_path = os.path.join(scene_dir, "info.txt")
    pose_path = os.path.join(scene_dir, "pose.txt")

    if not os.path.exists(bbox_path):
        raise FileNotFoundError(f"bbox.txt not found: {bbox_path}")
    if not os.path.exists(info_path):
        raise FileNotFoundError(f"info.txt not found: {info_path}")
    if not os.path.exists(pose_path):
        raise FileNotFoundError(f"pose.txt not found: {pose_path}")

    frame_dets = parse_bbox_txt(bbox_path)
    track_info = parse_info_txt(info_path)
    frame_pose = parse_pose_txt(pose_path)
    return frame_dets, track_info, frame_pose


def load_scene_calib(
    data_root: str, scene: str, variant: str,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Load intrinsic/extrinsic calibration for a scene/variant."""
    scene_dir = os.path.join(data_root, scene, variant)
    intrinsic_path = os.path.join(scene_dir, "intrinsic.txt")
    extrinsic_path = os.path.join(scene_dir, "extrinsic.txt")

    if not os.path.exists(intrinsic_path):
        raise FileNotFoundError(f"intrinsic.txt not found: {intrinsic_path}")
    if not os.path.exists(extrinsic_path):
        raise FileNotFoundError(f"extrinsic.txt not found: {extrinsic_path}")

    frame_k = parse_intrinsic_txt(intrinsic_path)
    frame_ext = parse_extrinsic_txt(extrinsic_path)
    return frame_k, frame_ext
