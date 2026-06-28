"""
Align multiple KITTI3D probe npz files to a common GT-object subset.

Each input npz is expected to come from experiments.three_d_probe.extract_kitti3d.
We build a per-row GT key and keep only keys present in every input file.

Key priority:
  1) gt_match_keys (preferred; exact "frame_id:gt_index")
  2) fallback key from (frame_id, targets_8d[:6]) rounded

Usage:
  python -m experiments.three_d_probe.analysis.align_kitti3d_common \
      --inputs outputs/three_d_probe/kitti3d_all/*.npz \
      --output_dir outputs/three_d_probe/kitti3d_all_aligned_common
"""

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np


def _build_fallback_keys(data: np.lib.npyio.NpzFile, decimals: int = 4) -> np.ndarray:
    if "frame_ids" not in data or "targets_8d" not in data:
        raise ValueError("Fallback key requires frame_ids and targets_8d")
    frame_ids = data["frame_ids"].astype(object)
    tgt = np.asarray(data["targets_8d"], dtype=np.float32)
    tgt6 = np.round(tgt[:, :6], decimals=decimals)
    keys = []
    for i in range(len(frame_ids)):
        vals = ",".join(f"{float(v):.{decimals}f}" for v in tgt6[i])
        keys.append(f"{str(frame_ids[i])}:{vals}")
    return np.array(keys, dtype=object)


def _get_row_keys(data: np.lib.npyio.NpzFile, key_mode: str, fallback_decimals: int) -> Tuple[np.ndarray, str]:
    if key_mode in {"auto", "gt"} and "gt_match_keys" in data:
        return data["gt_match_keys"].astype(object), "gt_match_keys"
    if key_mode == "gt":
        raise ValueError("Requested key_mode=gt, but gt_match_keys is missing.")
    return _build_fallback_keys(data, decimals=fallback_decimals), f"fallback(frame_id+target6@{fallback_decimals}dp)"


def _first_index_map(keys: np.ndarray) -> Tuple[Dict[str, int], int]:
    out: Dict[str, int] = {}
    n_dup = 0
    for i, k in enumerate(keys):
        ks = str(k)
        if ks in out:
            n_dup += 1
            continue
        out[ks] = i
    return out, n_dup


def _select_and_save(
    data: np.lib.npyio.NpzFile,
    sel_idx: np.ndarray,
    out_path: str,
    key_source: str,
) -> None:
    n_total = int(len(data["embeddings"]))
    payload = {}
    for k in data.files:
        v = data[k]
        if hasattr(v, "shape") and len(v.shape) >= 1 and v.shape[0] == n_total:
            payload[k] = v[sel_idx]
        else:
            payload[k] = v
    payload["aligned_common"] = np.bool_(True)
    payload["aligned_common_n"] = np.int32(len(sel_idx))
    payload["aligned_key_source"] = np.array(key_source)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(out_path, **payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align KITTI3D probe npz files to common GT subset.")
    parser.add_argument("--inputs", type=str, nargs="+", required=True)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/three_d_probe/kitti3d_all_aligned_common",
    )
    parser.add_argument(
        "--key_mode",
        type=str,
        default="auto",
        choices=["auto", "gt", "fallback"],
        help="Key source mode: auto prefers gt_match_keys, fallback uses frame+target signature.",
    )
    parser.add_argument(
        "--fallback_decimals",
        type=int,
        default=4,
        help="Rounding decimals for fallback target key.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="aligned_",
        help="Output filename prefix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.inputs) < 2:
        raise ValueError("Need at least 2 input npz files to align.")

    loaded = []
    print("\n" + "=" * 88)
    print("KITTI3D common alignment")
    print("=" * 88)
    for p in args.inputs:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing input: {p}")
        d = np.load(p, allow_pickle=True)
        if "embeddings" not in d:
            raise ValueError(f"Missing embeddings in {p}")
        keys, key_source = _get_row_keys(d, key_mode=args.key_mode, fallback_decimals=args.fallback_decimals)
        mp, dup = _first_index_map(keys)
        loaded.append((p, d, keys, mp, key_source))
        print(
            f"  {os.path.basename(p)}  n={len(keys)}  unique_keys={len(mp)}  "
            f"dup={dup}  key={key_source}"
        )

    common = set(loaded[0][3].keys())
    for _p, _d, _keys, mp, _src in loaded[1:]:
        common &= set(mp.keys())
    common_n = len(common)
    if common_n == 0:
        raise ValueError("Common key intersection is empty.")
    print(f"\n  Common keys across {len(loaded)} files: {common_n}")

    os.makedirs(args.output_dir, exist_ok=True)
    for p, d, keys, mp, key_source in loaded:
        # Preserve row order from original file.
        sel_idx = np.array([i for i, k in enumerate(keys) if str(k) in common], dtype=np.int64)
        out_name = args.prefix + os.path.basename(p)
        out_path = os.path.join(args.output_dir, out_name)
        _select_and_save(d, sel_idx=sel_idx, out_path=out_path, key_source=key_source)
        print(f"  Saved: {out_path}  ({len(sel_idx)} rows)")

    print("\nDone.")


if __name__ == "__main__":
    main()
