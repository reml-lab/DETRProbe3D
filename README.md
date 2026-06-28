# DETRProbe3D

Official codebase for **Probing the 3D Object-Level Understanding of Pre-Trained Detection Transformers(ECCV 2026)**

This work studies the extent to which properties related to 3D information can be recovered from object-level query embeddings of 2D DETR-family detectors using probes. The code extracts DETR query embeddings, aligns detections across models, trains lightweight probes, and evaluates object-level depth and 3D center prediction.

## What Is Included

- HuggingFace DETR-family query embedding extraction from datasets (Virtual KITTI2, NYUv2, KITTI3D).
- Object-level monocular depth probing on Virtual KITTI 2 and NYU Depth V2.
- KITTI 3D object-center probing and MonoDETR comparison utilities.
- Depth foundation model baselines, including Depth Anything, DPT, and ZoeDepth wrappers.
- Organized auxiliary scripts for ablations, analysis, and MonoDETR comparisons.

## Repository Layout

```text
core/                         Core package: extractors, probes, baselines, metrics, dataset utilities
experiments/depth/            Depth extraction, alignment, baselines, and evaluation entrypoints
experiments/three_d_probe/    KITTI 3D object-center probing entrypoints
env.yml                       Conda environment
pyproject.toml                Python package metadata and lint configuration
```

## Setup

```bash
conda env create -f env.yml
conda activate detrprobe3d
pip install -e .
```

## External Data

Download data from their official sources and pass paths explicitly to the scripts.

Suggested local layout:

```text
data/
  vkitti2/
  nyuv2/nyu_depth_v2_labeled.mat
  kitti3d/
```

## Main

### 1. Virtual KITTI 2 Depth Probing

Extract DETR query embeddings and ground-truth depth at detection centers:

```bash
python -m experiments.depth.extract \
  --model facebook/detr-resnet-50 \
  --data_root data/vkitti2 \
  --target_label car \
  --conf_threshold 0.5 \
  --output outputs/depth/vkitti2_detr_stage1.npz
```

Run a dense-depth baseline on the same detection centers:

```bash
python -m experiments.depth.baseline_da \
  --stage1 outputs/depth/vkitti2_detr_stage1.npz \
  --backend v2 \
  --device cuda:0
```

Train and evaluate linear or MLP probes:

```bash
python -m experiments.depth.compare \
  --stage1 outputs/depth/vkitti2_detr_stage1.npz \
  --probe mlp \
  --epochs 1000 \
  --output_dir outputs/depth/vkitti2_detr_eval
```

### 2. Multi-Model Aligned Depth Comparison

First extract one Stage 1 `.npz` file per model. Then align the detection sets:

```bash
python -m experiments.depth.align \
  --stage1 \
    outputs/depth/vkitti2_detr_stage1.npz \
    outputs/depth/vkitti2_conditional_detr_stage1.npz \
    outputs/depth/vkitti2_deformable_detr_stage1.npz \
  --iou_threshold 0.5 \
  --output_dir outputs/depth/aligned
```

Evaluate probes on the aligned files:

```bash
python -m experiments.depth.compare \
  --stage1 outputs/depth/aligned/*.npz \
  --probe mlp \
  --epochs 1000 \
  --output_dir outputs/depth/aligned_eval
```

### 3. NYU Depth V2 Depth Probing

```bash
python -m experiments.depth.extract_nyuv2 \
  --model facebook/detr-resnet-50 \
  --mat_path data/nyuv2/nyu_depth_v2_labeled.mat \
  --conf_threshold 0.5 \
  --output outputs/depth/nyuv2_detr_stage1.npz

python -m experiments.depth.compare \
  --stage1 outputs/depth/nyuv2_detr_stage1.npz \
  --probe mlp \
  --epochs 1000 \
  --output_dir outputs/depth/nyuv2_detr_eval
```

### 4. KITTI 3D Center Probing

Extract DETR embeddings matched to KITTI 3D ground-truth boxes:

```bash
python -m experiments.three_d_probe.extract_kitti3d \
  --model facebook/detr-resnet-50 \
  --data_root data/kitti3d \
  --classes Car \
  --conf_threshold 0.5 \
  --output outputs/three_d_probe/kitti3d_detr.npz
```

Evaluate 3D center prediction:

```bash
python -m experiments.three_d_probe.compare_kitti_center \
  --probe_input outputs/three_d_probe/kitti3d_detr.npz \
  --probe mlp \
  --epochs 2000 \
  --output_dir outputs/three_d_probe/kitti3d_center_eval
```

## Supported Detector Checkpoints

The extractor supports common HuggingFace object detection checkpoints, including:

- `facebook/detr-resnet-50`
- `microsoft/conditional-detr-resnet-50`
- `SenseTime/deformable-detr`
- `PekingU/rtdetr_v2_r50vd`

Other DETR-family checkpoints may work if their Transformers model outputs expose `last_hidden_state`, logits, and normalized predicted boxes.

## Outputs

Scripts write intermediate `.npz` files, plots, CSV summaries, and JSON metrics under `outputs/` by default. These files are ignored by git. Keep large generated artifacts outside version control and publish only the small result tables or figures needed for documentation.

## Citation
