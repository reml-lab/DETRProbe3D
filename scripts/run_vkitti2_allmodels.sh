#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

echo "== DETRProbe3D VKITTI2 all-model experiment =="
echo "repo=${REPO_ROOT}"
echo "host=$(hostname)"
echo "start=$(date -Is)"

CONF_THRESHOLD="${CONF_THRESHOLD:-0.7}"
IOU_THRESHOLD="${IOU_THRESHOLD:-0.5}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/vkitti2}"
DEVICE="${DEVICE:-cuda:0}"

RUN_NAME="${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/vkitti2_allmodels/${RUN_NAME}}"
STAGE1_DIR="${STAGE1_DIR:-${OUTPUT_ROOT}/stage1}"
ALIGNED_DIR="${ALIGNED_DIR:-${OUTPUT_ROOT}/aligned_all}"
COMPARE_DIR="${COMPARE_DIR:-${OUTPUT_ROOT}/comparison_mlp}"
PROBE_DIR="${PROBE_DIR:-${OUTPUT_ROOT}/pretrained_probes}"

CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${REPO_ROOT}/.conda/detrprobe3d-readme}"
CREATE_CONDA_ENV="${CREATE_CONDA_ENV:-1}"
INSTALL_EDITABLE="${INSTALL_EDITABLE:-1}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${REPO_ROOT}/.conda/pkgs}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME="${TORCH_HOME:-${REPO_ROOT}/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${REPO_ROOT}/.cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"

if [[ ! -d "$DATA_ROOT" ]]; then
  echo "ERROR: DATA_ROOT does not exist: ${DATA_ROOT}" >&2
  echo "Set DATA_ROOT=/path/to/vkitti2 or place VKITTI2 at data/vkitti2." >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda is not on PATH. Install Miniconda/Anaconda or activate a shell with conda available." >&2
  exit 1
fi

mkdir -p \
  "$CONDA_PKGS_DIRS" \
  "$HF_HOME" \
  "$TORCH_HOME" \
  "$MPLCONFIGDIR" \
  "$STAGE1_DIR" \
  "$ALIGNED_DIR" \
  "$COMPARE_DIR" \
  "$PROBE_DIR"

echo "== configuration =="
echo "data_root=${DATA_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "conf_threshold=${CONF_THRESHOLD}"
echo "iou_threshold=${IOU_THRESHOLD}"
echo "device=${DEVICE}"
echo "conda_env_prefix=${CONDA_ENV_PREFIX}"

echo "== conda setup =="
conda --version
if [[ "$CREATE_CONDA_ENV" == "1" ]]; then
  if [[ ! -x "$CONDA_ENV_PREFIX/bin/python" ]]; then
    conda env create -p "$CONDA_ENV_PREFIX" -f env.yml
  else
    echo "Reusing existing env: ${CONDA_ENV_PREFIX}"
  fi
else
  if [[ ! -x "$CONDA_ENV_PREFIX/bin/python" ]]; then
    echo "ERROR: CREATE_CONDA_ENV=0 but no Python exists at ${CONDA_ENV_PREFIX}/bin/python" >&2
    exit 1
  fi
fi

if [[ "$INSTALL_EDITABLE" == "1" ]]; then
  conda run --no-capture-output -p "$CONDA_ENV_PREFIX" python -m pip install -e .
fi

run_py() {
  conda run --no-capture-output -p "$CONDA_ENV_PREFIX" python "$@"
}

echo "== python environment =="
run_py - <<'PYINFO'
import sys
import torch
import transformers

print("python", sys.version)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("cuda_device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("transformers", transformers.__version__)
PYINFO

echo "== VKITTI2 stage1 extraction: all five detector families =="
run_py -m experiments.depth.extract \
  --model SenseTime/deformable-detr \
  --data_root "$DATA_ROOT" \
  --target_label car \
  --conf_threshold "$CONF_THRESHOLD" \
  --output "$STAGE1_DIR/stage1_deformable-detr.npz"

run_py -m experiments.depth.extract \
  --model PekingU/rtdetr_v2_r50vd \
  --data_root "$DATA_ROOT" \
  --target_label car \
  --conf_threshold "$CONF_THRESHOLD" \
  --output "$STAGE1_DIR/stage1_rtdetr_v2_r50vd.npz"

run_py -m experiments.depth.extract \
  --model facebook/detr-resnet-50 \
  --data_root "$DATA_ROOT" \
  --target_label car \
  --conf_threshold "$CONF_THRESHOLD" \
  --output "$STAGE1_DIR/stage1_detr-resnet-50.npz"

run_py -m experiments.depth.extract \
  --model microsoft/conditional-detr-resnet-50 \
  --data_root "$DATA_ROOT" \
  --target_label car \
  --conf_threshold "$CONF_THRESHOLD" \
  --output "$STAGE1_DIR/stage1_conditional-detr-resnet-50.npz"

run_py -m experiments.depth.extract \
  --model AnnaZhang/lwdetr_large_60e_coco \
  --data_root "$DATA_ROOT" \
  --target_label car \
  --conf_threshold "$CONF_THRESHOLD" \
  --output "$STAGE1_DIR/stage1_lwdetr_large_60e_coco.npz"

echo "== VKITTI2 alignment across all five models =="
run_py -m experiments.depth.align \
  --stage1 \
    "$STAGE1_DIR/stage1_deformable-detr.npz" \
    "$STAGE1_DIR/stage1_rtdetr_v2_r50vd.npz" \
    "$STAGE1_DIR/stage1_detr-resnet-50.npz" \
    "$STAGE1_DIR/stage1_conditional-detr-resnet-50.npz" \
    "$STAGE1_DIR/stage1_lwdetr_large_60e_coco.npz" \
  --iou_threshold "$IOU_THRESHOLD" \
  --output_dir "$ALIGNED_DIR"

echo "== Depth Anything V2 baseline on aligned deformable-detr anchor =="
run_py -m experiments.depth.baseline_da \
  --stage1 "$ALIGNED_DIR/aligned_deformable-detr.npz" \
  --backend v2 \
  --da_model depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf \
  --device "$DEVICE" \
  --output "$ALIGNED_DIR/stage2_da_aligned_deformable-detr.npz"

echo "== MLP probe comparison and checkpoint export =="
run_py -m experiments.depth.compare \
  --stage1 \
    "$ALIGNED_DIR/aligned_deformable-detr.npz" \
    "$ALIGNED_DIR/aligned_rtdetr_v2_r50vd.npz" \
    "$ALIGNED_DIR/aligned_detr-resnet-50.npz" \
    "$ALIGNED_DIR/aligned_conditional-detr-resnet-50.npz" \
    "$ALIGNED_DIR/aligned_lwdetr_large_60e_coco.npz" \
  --stage2 "$ALIGNED_DIR/stage2_da_aligned_deformable-detr.npz" \
  --probe mlp \
  --hidden_dim 256 \
  --epochs 1000 \
  --batch_size 512 \
  --lr 0.001 \
  --lr_warmup_epochs 20 \
  --lr_decay cosine \
  --lr_min 0.00001 \
  --seed 42 \
  --output_dir "$COMPARE_DIR" \
  --save_probe_dir "$PROBE_DIR"

echo "== summary =="
export RUN_ROOT="$OUTPUT_ROOT"
run_py - <<'PYSUM'
import json
import os
from pathlib import Path

import numpy as np

root = Path(os.environ["RUN_ROOT"])
print("run_root", root)

for path in sorted((root / "aligned_all").glob("aligned_*.npz")):
    data = np.load(path, allow_pickle=True)
    depths = data["gt_depths"]
    print(
        "aligned",
        path.name,
        data["embeddings"].shape,
        "depth_range",
        (round(float(depths.min()), 3), round(float(depths.max()), 3)),
    )

metrics_path = root / "comparison_mlp" / "comparison_metrics.json"
metrics = json.loads(metrics_path.read_text())
print("metrics", metrics_path)
print("n_test", metrics.get("n_test"))
for method, vals in metrics["methods"].items():
    if method.endswith("Probe") or "Depth-Anything" in method:
        selected = {k: round(float(vals[k]), 4) for k in ("rmse", "mae", "mape", "r2")}
        print(method, selected)
PYSUM

echo "end=$(date -Is)"
