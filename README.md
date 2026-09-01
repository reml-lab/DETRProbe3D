# DETRProbe3D

Official codebase for [**Probing the 3D Object-Level Understanding of Pre-Trained Detection Transformers (ECCV 2026)**](https://arxiv.org/pdf/2608.01495).

This paper studies how much object-level 3D information is already present in the query embeddings of pre-trained 2D DETR-family detectors. The repository extracts object query embeddings, aligns detections across detector families, trains lightweight depth/3D probes, and compares the probes against baseline models designed for 3D related tasks.

## What This Repository Contains

- HuggingFace-based DETR-family object query extraction.
- Object-centered depth probing on Virtual KITTI 2 and NYU Depth V2.
- Multi-detector alignment utilities for matched object-level evaluation.
- Depth Anything / DPT / ZoeDepth baseline wrappers.
- Probe checkpoint and notebook for qualitative examples.

## Repository Layout

```text
core/                         Extractors, probes, baselines, metrics, dataset utilities
experiments/depth/            Depth extraction, alignment, baseline, and comparison scripts
experiments/three_d_probe/    KITTI 3D object-center probing scripts
notebooks/                    notebooks for demo/qualitative examples
pretrained/probes/            Released lightweight probe checkpoints
scripts/                      Reproduction and figure-generation scripts
env.yml                       Conda environment specification
pyproject.toml                Package metadata
```

## Setup

For manual use:

```bash
conda env create -f env.yml
conda activate detrprobe3d
pip install -e .
```

For the main VKITTI2 reproduction, you can skip the manual setup and let the Bash script create the environment.

## Data

Download datasets from their official sources. A convenient local layout is:

```text
data/
  vkitti2/
  nyuv2/nyu_depth_v2_labeled.mat
  kitti3d/
```


## Monocular Depth Estimation

The VKITTI2 reproduction script expects `data/vkitti2` by default. You can also pass an explicit path:

```bash
DATA_ROOT=/path/to/vkitti2 bash scripts/run_vkitti2_allmodels.sh
```

The script runs the same sequence as the previous Slurm job:

1. Extract Stage 1 object query embeddings for five detectors: `deformable-detr`, `rtdetr_v2_r50vd`, `detr-resnet-50`, `conditional-detr-resnet-50`, and `lwdetr_large_60e_coco`.
2. Align detections across all five models with IoU threshold `0.5`.
3. Run Depth Anything V2 Metric Outdoor on the aligned Deformable DETR anchor detections.
4. Train MLP depth probes.
5. Save metrics, plots, aligned `.npz` files and checkpoints

Outputs are written to:

```text
outputs/vkitti2_allmodels/<RUN_NAME>/
  stage1/
  aligned_all/
  comparison_mlp/
  pretrained_probes/
```

Useful overrides:

```bash
# Reuse a fixed output directory name.
RUN_NAME=my_run DATA_ROOT=/path/to/vkitti2 bash scripts/run_vkitti2_allmodels.sh

# Use a different CUDA device.
DEVICE=cuda:1 DATA_ROOT=/path/to/vkitti2 bash scripts/run_vkitti2_allmodels.sh

# Reuse an existing script-created conda environment.
CREATE_CONDA_ENV=0 DATA_ROOT=/path/to/vkitti2 bash scripts/run_vkitti2_allmodels.sh
```

Run the full NYUv2 all-model experiment:

```bash
MAT_PATH=/path/to/nyu_depth_v2_labeled.mat \
RUN_NAME=nyuv2_allmodels_release \
bash scripts/run_nyuv2_allmodels.sh
```

Useful overrides:

```bash
# The script also accepts DATA_ROOT as either the NYUv2 directory or the .mat path.
DATA_ROOT=/path/to/nyuv2 RUN_NAME=my_nyuv2 bash scripts/run_nyuv2_allmodels.sh

# Use a different CUDA device.
DEVICE=cuda:1 MAT_PATH=/path/to/nyu_depth_v2_labeled.mat bash scripts/run_nyuv2_allmodels.sh

# Reuse an existing script-created conda environment.
CREATE_CONDA_ENV=0 MAT_PATH=/path/to/nyu_depth_v2_labeled.mat bash scripts/run_nyuv2_allmodels.sh
```

## KITTI 3D Center Probing

Extract DETR embeddings matched to KITTI 3D ground-truth boxes:

```bash
python -m experiments.three_d_probe.extract_kitti3d \
  --model facebook/detr-resnet-50 \
  --data_root data/kitti3d \
  --classes Car \
  --conf_threshold 0.5 \
  --output outputs/three_d_probe/kitti3d_detr.npz
```

Evaluate 3D object-center prediction:

```bash
python -m experiments.three_d_probe.compare_kitti_center \
  --probe_input outputs/three_d_probe/kitti3d_detr.npz \
  --probe_mode mlp \
  --epochs 2000 \
  --output_dir outputs/three_d_probe/kitti3d_center_eval
```

## Supported Detector Checkpoints

The extractors support the following HuggingFace checkpoints used in the VKITTI2 reproduction:

- `SenseTime/deformable-detr`
- `PekingU/rtdetr_v2_r50vd`
- `facebook/detr-resnet-50`
- `microsoft/conditional-detr-resnet-50`
- `AnnaZhang/lwdetr_large_60e_coco`

Other DETR-family checkpoints may work if their Transformers outputs expose query embeddings, class logits, and normalized predicted boxes.

## Pretrained Probes and Interactive Demo

Probe checkpoints are stored under `pretrained/probes/`. Training scripts can export compatible checkpoints with:

```bash
python -m experiments.depth.compare \
  --stage1 outputs/vkitti2_allmodels/<RUN_NAME>/aligned_all/aligned_detr-resnet-50.npz \
  --stage2 outputs/vkitti2_allmodels/<RUN_NAME>/aligned_all/stage2_da_aligned_deformable-detr.npz \
  --probe mlp \
  --save_probe_dir pretrained/probes \
  --output_dir outputs/depth/release_probe_eval
```
