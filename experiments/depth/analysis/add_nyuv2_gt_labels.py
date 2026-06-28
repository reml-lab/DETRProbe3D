"""
Add NYUv2 GT semantic labels to existing depth Stage-1/aligned npz files.

The NYUv2 labeled .mat provides pixel-level semantic labels and instance ids.
For each detection, this script adds:

  - gt_label_center_id/name: semantic label at the bbox center pixel
  - gt_label_mode_id/name: majority semantic label inside the predicted bbox
  - gt_label_mode_fraction: fraction of nonzero bbox pixels with that label

The input npz is otherwise preserved.
"""

import argparse
import os
from collections import Counter
from typing import Dict, Tuple

import h5py
import numpy as np


def decode_matlab_string(f: h5py.File, ref) -> str:
    arr = np.asarray(f[ref])
    chars = []
    for x in arr.reshape(-1):
        chars.append(chr(int(x)))
    return "".join(chars)


def load_label_names(f: h5py.File) -> Dict[int, str]:
    names = f["names"]
    out = {0: "unlabeled"}
    for i in range(names.shape[1]):
        out[i + 1] = decode_matlab_string(f, names[0, i])
    return out


def label_name(label_id: int, names: Dict[int, str]) -> str:
    return names.get(int(label_id), f"label_{int(label_id)}")


def load_label_map(labels_ds, img_idx: int) -> np.ndarray:
    # NYUv2 .mat stores labels as (N, W, H); transpose to image coordinates (H, W).
    return np.asarray(labels_ds[int(img_idx)]).T.astype(np.int32)


def center_and_mode_label(
    label_map: np.ndarray,
    center_xy: np.ndarray,
    box_xyxy: np.ndarray,
    include_zero_in_mode: bool,
) -> Tuple[int, int, float]:
    h, w = label_map.shape
    cx = int(np.clip(int(round(float(center_xy[0]))), 0, w - 1))
    cy = int(np.clip(int(round(float(center_xy[1]))), 0, h - 1))
    center_id = int(label_map[cy, cx])

    x1, y1, x2, y2 = [int(round(float(v))) for v in box_xyxy]
    x1 = int(np.clip(x1, 0, w - 1))
    x2 = int(np.clip(x2, 0, w))
    y1 = int(np.clip(y1, 0, h - 1))
    y2 = int(np.clip(y2, 0, h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)

    crop = label_map[y1:y2, x1:x2].reshape(-1)
    if not include_zero_in_mode:
        crop = crop[crop != 0]
    if len(crop) == 0:
        return center_id, 0, 0.0

    vals, counts = np.unique(crop, return_counts=True)
    best = int(np.argmax(counts))
    mode_id = int(vals[best])
    mode_fraction = float(counts[best] / max(1, counts.sum()))
    return center_id, mode_id, mode_fraction


def copy_npz_payload(data: np.lib.npyio.NpzFile) -> Dict:
    return {k: data[k] for k in data.files}


def process_file(args: argparse.Namespace, input_path: str, output_path: str) -> None:
    data = np.load(input_path, allow_pickle=True)
    for key in ["img_indices", "centers", "boxes_xyxy"]:
        if key not in data:
            raise ValueError(f"{input_path} missing required key: {key}")

    with h5py.File(args.mat_path, "r") as f:
        labels_ds = f["labels"]
        names = load_label_names(f)

        img_indices = data["img_indices"].astype(np.int64)
        centers = data["centers"]
        boxes = data["boxes_xyxy"]

        center_ids = np.zeros(len(img_indices), dtype=np.int32)
        mode_ids = np.zeros(len(img_indices), dtype=np.int32)
        mode_fracs = np.zeros(len(img_indices), dtype=np.float32)

        cache: Dict[int, np.ndarray] = {}
        for i, img_idx in enumerate(img_indices):
            idx = int(img_idx)
            if idx not in cache:
                cache[idx] = load_label_map(labels_ds, idx)
                if len(cache) > args.cache_size:
                    oldest = next(iter(cache.keys()))
                    if oldest != idx:
                        cache.pop(oldest, None)

            center_id, mode_id, frac = center_and_mode_label(
                cache[idx],
                centers[i],
                boxes[i],
                include_zero_in_mode=args.include_zero_in_mode,
            )
            center_ids[i] = center_id
            mode_ids[i] = mode_id
            mode_fracs[i] = frac

    center_names = np.asarray([label_name(x, names) for x in center_ids], dtype=object)
    mode_names = np.asarray([label_name(x, names) for x in mode_ids], dtype=object)

    payload = copy_npz_payload(data)
    payload.update(
        gt_label_center_id=center_ids,
        gt_label_center_name=center_names,
        gt_label_mode_id=mode_ids,
        gt_label_mode_name=mode_names,
        gt_label_mode_fraction=mode_fracs,
        gt_label_source=np.asarray("nyuv2_semantic_labels", dtype=object),
        gt_label_mode_include_zero=np.asarray(bool(args.include_zero_in_mode)),
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez(output_path, **payload)

    top = Counter(mode_names.tolist()).most_common(12)
    print(f"\nSaved: {output_path}")
    print(f"  Detections: {len(img_indices)}")
    print("  Top GT mode labels:")
    for name, count in top:
        print(f"    {name:<24} {count:>6}")


def derive_output_path(input_path: str, output_dir: str, suffix: str) -> str:
    base = os.path.basename(input_path)
    stem, ext = os.path.splitext(base)
    if ext != ".npz":
        base = base + ".npz"
        stem = base[:-4]
    return os.path.join(output_dir, f"{stem}{suffix}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add NYUv2 semantic GT labels to Stage-1/aligned npz files.",
    )
    parser.add_argument("--inputs", type=str, nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--mat_path",
        type=str,
        default="data/nyuv2/nyu_depth_v2_labeled.mat",
    )
    parser.add_argument("--suffix", type=str, default="_gtlabels")
    parser.add_argument("--cache_size", type=int, default=32)
    parser.add_argument(
        "--include_zero_in_mode",
        action="store_true",
        help="Include unlabeled/background pixels when computing bbox majority label.",
    )
    args = parser.parse_args()

    for input_path in args.inputs:
        output_path = derive_output_path(input_path, args.output_dir, args.suffix)
        print(f"\nInput: {input_path}")
        process_file(args, input_path, output_path)


if __name__ == "__main__":
    main()
