"""
Bottleneck model for disentanglement analysis.

Compresses DETR query embeddings through a low-dimensional bottleneck
trained for a specific task (spatial or semantic). Cross-evaluation on
the opposite task measures information leakage through the bottleneck.

Architecture:
    encoder: Linear(embed_dim, bottleneck_dim)  + ReLU
    decoder: Linear(bottleneck_dim, target_dim)

The bottleneck vector `z` (bottleneck_dim) is the minimal representation
learned for the primary task. Cross-evaluation freezes the encoder and
trains a fresh linear head on `z` for the secondary task.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------

class BottleneckDataset(Dataset):
    """(embedding, primary_target, secondary_target) triplet dataset."""

    def __init__(
        self,
        X: np.ndarray,
        y_primary: np.ndarray,
        y_secondary: np.ndarray,
        primary_is_cls: bool = False,
        secondary_is_cls: bool = False,
    ):
        self.X = torch.FloatTensor(X)
        self.y_primary = (
            torch.LongTensor(y_primary) if primary_is_cls
            else torch.FloatTensor(y_primary)
        )
        self.y_secondary = (
            torch.LongTensor(y_secondary) if secondary_is_cls
            else torch.FloatTensor(y_secondary)
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_primary[idx], self.y_secondary[idx]


# -----------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------

class BottleneckModel(nn.Module):
    """Encoder-decoder with a compressed bottleneck."""

    def __init__(self, input_dim: int, bottleneck_dim: int, output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(bottleneck_dim, output_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(x))


class CrossProbe(nn.Module):
    """Fresh linear head for cross-evaluation on frozen bottleneck."""

    def __init__(self, bottleneck_dim: int, output_dim: int):
        super().__init__()
        self.head = nn.Linear(bottleneck_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


# -----------------------------------------------------------------------
# Result container
# -----------------------------------------------------------------------

@dataclass
class BottleneckResult:
    """Results from one bottleneck training + cross-evaluation run."""

    bottleneck_dim: int
    primary_task: str           # "spatial" or "semantic"
    primary_metrics: Dict       # task-specific metrics
    cross_metrics: Dict         # cross-evaluation metrics on the other task
    z_test: np.ndarray = field(repr=False)   # bottleneck vectors on test set
    classes_test: np.ndarray = field(repr=False)  # class labels for t-SNE coloring
    encoder_state_dict: Dict = field(default_factory=dict, repr=False)
    input_dim: int = 0
    output_dim: int = 0
    semantic_mode: str = "class"
    semantic_loss: str = "ce"


# -----------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------

def _make_loaders(
    X: np.ndarray,
    y_primary: np.ndarray,
    y_secondary: np.ndarray,
    primary_is_cls: bool,
    secondary_is_cls: bool,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = BottleneckDataset(
        X[train_idx], y_primary[train_idx], y_secondary[train_idx],
        primary_is_cls, secondary_is_cls,
    )
    test_ds = BottleneckDataset(
        X[test_idx], y_primary[test_idx], y_secondary[test_idx],
        primary_is_cls, secondary_is_cls,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """MSE, R² overall and per-component for [N, 4] arrays."""
    mse = float(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    r2 = float(1 - ss_res / (ss_tot + 1e-8))

    per_comp = {}
    comp_names = ["cx", "cy", "w", "h"]
    for i, name in enumerate(comp_names):
        if y_true.ndim == 2 and y_true.shape[1] > i:
            ss_r = np.sum((y_true[:, i] - y_pred[:, i]) ** 2)
            ss_t = np.sum((y_true[:, i] - y_true[:, i].mean()) ** 2)
            per_comp[f"r2_{name}"] = float(1 - ss_r / (ss_t + 1e-8))

    iou_metrics = {}
    if y_true.ndim == 2 and y_true.shape[1] == 4:
        # Normalized bbox format: (cx, cy, w, h) -> (x1, y1, x2, y2).
        t_cx, t_cy, t_w, t_h = [y_true[:, i] for i in range(4)]
        p_cx, p_cy, p_w, p_h = [y_pred[:, i] for i in range(4)]

        t_x1 = np.clip(t_cx - (t_w / 2.0), 0.0, 1.0)
        t_y1 = np.clip(t_cy - (t_h / 2.0), 0.0, 1.0)
        t_x2 = np.clip(t_cx + (t_w / 2.0), 0.0, 1.0)
        t_y2 = np.clip(t_cy + (t_h / 2.0), 0.0, 1.0)

        p_x1 = np.clip(p_cx - (p_w / 2.0), 0.0, 1.0)
        p_y1 = np.clip(p_cy - (p_h / 2.0), 0.0, 1.0)
        p_x2 = np.clip(p_cx + (p_w / 2.0), 0.0, 1.0)
        p_y2 = np.clip(p_cy + (p_h / 2.0), 0.0, 1.0)

        inter_w = np.maximum(0.0, np.minimum(t_x2, p_x2) - np.maximum(t_x1, p_x1))
        inter_h = np.maximum(0.0, np.minimum(t_y2, p_y2) - np.maximum(t_y1, p_y1))
        inter = inter_w * inter_h

        area_t = np.maximum(0.0, t_x2 - t_x1) * np.maximum(0.0, t_y2 - t_y1)
        area_p = np.maximum(0.0, p_x2 - p_x1) * np.maximum(0.0, p_y2 - p_y1)
        union = area_t + area_p - inter
        iou = inter / (union + 1e-8)

        iou_metrics = {
            "mean_iou": float(np.mean(iou)),
            "iou@0.5": float(np.mean(iou >= 0.5)),
            "iou@0.75": float(np.mean(iou >= 0.75)),
        }

    return {"mse": mse, "r2": r2, **per_comp, **iou_metrics}


def _compute_classification_metrics(
    y_true: np.ndarray, y_logits: np.ndarray,
) -> Dict:
    """Top-1 and Top-5 accuracy."""
    y_pred = y_logits.argmax(axis=-1)
    top1 = float(np.mean(y_true == y_pred))

    top5_preds = np.argsort(y_logits, axis=-1)[:, -5:]
    top5 = float(np.mean([t in p for t, p in zip(y_true, top5_preds)]))

    return {"top1_acc": top1, "top5_acc": top5}


def _compute_probability_metrics(
    y_true: np.ndarray, y_pred: np.ndarray,
) -> Dict:
    """Metrics for matching a teacher class-probability vector."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mse = float(np.mean((y_true - y_pred) ** 2))

    true_top1 = y_true.argmax(axis=-1)
    pred_top1 = y_pred.argmax(axis=-1)
    top1 = float(np.mean(true_top1 == pred_top1))

    k = min(5, y_true.shape[1])
    true_topk = np.argsort(y_true, axis=-1)[:, -k:]
    pred_topk = np.argsort(y_pred, axis=-1)[:, -k:]
    overlap = [
        len(set(t.tolist()) & set(p.tolist())) / float(k)
        for t, p in zip(true_topk, pred_topk)
    ]
    return {
        "prob_mse": mse,
        "top1_acc": top1,
        "top5_acc": float(np.mean(overlap)),
        "top5_overlap": float(np.mean(overlap)),
    }


def _normalize_prob_targets(y: torch.Tensor) -> torch.Tensor:
    y = torch.clamp(y, min=0.0)
    denom = y.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return y / denom


def _prob_matching_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    semantic_loss: str,
) -> torch.Tensor:
    """Loss for matching a teacher class-probability vector."""
    if semantic_loss == "mse":
        return F.mse_loss(pred, target)
    if semantic_loss == "bce":
        return F.binary_cross_entropy_with_logits(pred, target)
    if semantic_loss == "kl":
        target_dist = _normalize_prob_targets(target)
        return F.kl_div(F.log_softmax(pred, dim=-1), target_dist, reduction="batchmean")
    raise ValueError(f"Unknown semantic_loss: {semantic_loss}")


def train_bottleneck(
    embeddings: np.ndarray,
    spatial_targets: np.ndarray,
    semantic_targets: np.ndarray,
    bottleneck_dim: int,
    primary_task: str = "spatial",
    semantic_mode: str = "class",
    semantic_loss: str = "mse",
    num_classes: int = 80,
    epochs: int = 300,
    cross_epochs: int = 200,
    batch_size: int = 512,
    lr: float = 1e-3,
    test_size: float = 0.2,
    seed: int = 42,
    val_embeddings: Optional[np.ndarray] = None,
    val_spatial: Optional[np.ndarray] = None,
    val_semantic: Optional[np.ndarray] = None,
) -> BottleneckResult:
    """Train a bottleneck model and cross-evaluate.

    Args:
        embeddings: [N, D] float32 training embeddings.
        spatial_targets: [N, 4] normalized (cx, cy, w, h) training targets.
        semantic_targets: [N] int class IDs training targets.
        bottleneck_dim: Size of compressed representation.
        primary_task: "spatial" (regression) or "semantic" (classification).
        num_classes: Number of classes for semantic head.
        epochs: Training epochs for primary task.
        cross_epochs: Training epochs for cross-evaluation head.
        batch_size: Batch size.
        lr: Learning rate.
        test_size: Test fraction (ignored when val_* provided).
        seed: Random seed for reproducibility.
        val_embeddings: Optional separate eval embeddings. If provided,
            val_spatial and val_semantic must also be provided, and
            the full training set is used for training (no split).
        val_spatial: Optional eval spatial targets.
        val_semantic: Optional eval semantic targets.

    Returns:
        BottleneckResult with metrics and bottleneck vectors.
    """
    if primary_task not in {"spatial", "semantic"}:
        raise ValueError(f"primary_task must be 'spatial' or 'semantic', got {primary_task}")
    if semantic_mode not in {"class", "prob"}:
        raise ValueError(f"semantic_mode must be 'class' or 'prob', got {semantic_mode}")
    if semantic_loss not in {"mse", "kl", "bce"}:
        raise ValueError(f"semantic_loss must be 'mse', 'kl', or 'bce', got {semantic_loss}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    use_separate_val = val_embeddings is not None

    if use_separate_val:
        train_idx = np.arange(len(embeddings))
        test_idx = np.arange(len(val_embeddings))
    else:
        val_embeddings = embeddings
        val_spatial = spatial_targets
        val_semantic = semantic_targets
        indices = np.arange(len(embeddings))
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=seed,
        )

    is_spatial_primary = (primary_task == "spatial")
    semantic_is_cls = semantic_mode == "class"
    if semantic_mode == "prob":
        if semantic_targets.ndim != 2:
            raise ValueError(
                "semantic_mode='prob' requires semantic_targets with shape [N, C].",
            )
        num_classes = int(semantic_targets.shape[1])

    if is_spatial_primary:
        y_primary_train = spatial_targets.astype(np.float32)
        y_secondary_train = (
            semantic_targets.astype(np.int64)
            if semantic_is_cls
            else semantic_targets.astype(np.float32)
        )
        y_primary_val = val_spatial.astype(np.float32)
        y_secondary_val = (
            val_semantic.astype(np.int64)
            if semantic_is_cls
            else val_semantic.astype(np.float32)
        )
        primary_out_dim = 4
        cross_out_dim = num_classes
    else:
        y_primary_train = (
            semantic_targets.astype(np.int64)
            if semantic_is_cls
            else semantic_targets.astype(np.float32)
        )
        y_secondary_train = spatial_targets.astype(np.float32)
        y_primary_val = (
            val_semantic.astype(np.int64)
            if semantic_is_cls
            else val_semantic.astype(np.float32)
        )
        y_secondary_val = val_spatial.astype(np.float32)
        primary_out_dim = num_classes
        cross_out_dim = 4

    if use_separate_val:
        train_ds = BottleneckDataset(
            embeddings, y_primary_train, y_secondary_train,
            primary_is_cls=(not is_spatial_primary and semantic_is_cls),
            secondary_is_cls=(is_spatial_primary and semantic_is_cls),
        )
        test_ds = BottleneckDataset(
            val_embeddings, y_primary_val, y_secondary_val,
            primary_is_cls=(not is_spatial_primary and semantic_is_cls),
            secondary_is_cls=(is_spatial_primary and semantic_is_cls),
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    else:
        train_loader, test_loader = _make_loaders(
            embeddings, y_primary_train, y_secondary_train,
            primary_is_cls=(not is_spatial_primary and semantic_is_cls),
            secondary_is_cls=(is_spatial_primary and semantic_is_cls),
            train_idx=train_idx, test_idx=test_idx,
            batch_size=batch_size,
        )

    # -- Phase 1: Train bottleneck on primary task --
    model = BottleneckModel(
        embeddings.shape[1], bottleneck_dim, primary_out_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if is_spatial_primary:
        criterion = nn.MSELoss()
    elif semantic_is_cls:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = lambda pred, target: _prob_matching_loss(pred, target, semantic_loss)

    logger.info("[Bottleneck d=%d] Primary: %s", bottleneck_dim, primary_task)
    logger.info("  Train: %d, Test: %d", len(train_idx), len(test_idx))

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for bx, by_pri, _ in train_loader:
            bx, by_pri = bx.to(device), by_pri.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by_pri)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg = epoch_loss / len(train_loader)
            logger.info("  Epoch %d/%d  loss=%.6f", epoch + 1, epochs, avg)

    # Evaluate primary task
    model.eval()
    preds_pri, trues_pri, zs, trues_sec = [], [], [], []
    with torch.no_grad():
        for bx, by_pri, by_sec in test_loader:
            bx = bx.to(device)
            z = model.encode(bx)
            zs.append(z.cpu().numpy())
            preds_pri.append(model.decoder(z).cpu().numpy())
            trues_pri.append(by_pri.numpy())
            trues_sec.append(by_sec.numpy())

    preds_pri = np.concatenate(preds_pri)
    trues_pri = np.concatenate(trues_pri)
    z_test = np.concatenate(zs)
    trues_sec = np.concatenate(trues_sec)

    if is_spatial_primary:
        primary_metrics = _compute_regression_metrics(trues_pri, preds_pri)
    elif semantic_is_cls:
        primary_metrics = _compute_classification_metrics(trues_pri, preds_pri)
    else:
        primary_metrics = _compute_probability_metrics(trues_pri, preds_pri)

    logger.info("  Primary metrics: %s", primary_metrics)

    # -- Phase 2: Cross-evaluate on secondary task (freeze encoder) --
    for p in model.encoder.parameters():
        p.requires_grad = False

    cross_head = CrossProbe(bottleneck_dim, cross_out_dim).to(device)
    cross_optimizer = torch.optim.Adam(cross_head.parameters(), lr=lr)

    if not is_spatial_primary:
        cross_criterion = nn.MSELoss()
    elif semantic_is_cls:
        cross_criterion = nn.CrossEntropyLoss()
    else:
        cross_criterion = lambda pred, target: _prob_matching_loss(pred, target, semantic_loss)

    logger.info("  Cross-eval: %s", "semantic" if is_spatial_primary else "spatial")

    for epoch in range(cross_epochs):
        cross_head.train()
        epoch_loss = 0.0
        for bx, _, by_sec in train_loader:
            bx, by_sec = bx.to(device), by_sec.to(device)
            with torch.no_grad():
                z = model.encode(bx)
            cross_optimizer.zero_grad()
            loss = cross_criterion(cross_head(z), by_sec)
            loss.backward()
            cross_optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg = epoch_loss / len(train_loader)
            logger.info("  Cross epoch %d/%d  loss=%.6f", epoch + 1, cross_epochs, avg)

    # Evaluate cross task
    cross_head.eval()
    preds_cross = []
    with torch.no_grad():
        for bx, _, _ in test_loader:
            z = model.encode(bx.to(device))
            preds_cross.append(cross_head(z).cpu().numpy())

    preds_cross = np.concatenate(preds_cross)

    if not is_spatial_primary:
        cross_metrics = _compute_regression_metrics(trues_sec, preds_cross)
    elif semantic_is_cls:
        cross_metrics = _compute_classification_metrics(trues_sec, preds_cross)
    else:
        cross_metrics = _compute_probability_metrics(trues_sec, preds_cross)

    logger.info("  Cross metrics: %s", cross_metrics)

    if is_spatial_primary:
        semantic_for_color = val_semantic[test_idx] if not use_separate_val else val_semantic
        classes_test = (
            semantic_for_color.argmax(axis=-1).astype(np.int32)
            if semantic_mode == "prob"
            else semantic_for_color.astype(np.int32)
        )
    else:
        classes_test = (
            trues_pri.argmax(axis=-1).astype(np.int32)
            if semantic_mode == "prob"
            else trues_pri.astype(np.int32)
        )

    return BottleneckResult(
        bottleneck_dim=bottleneck_dim,
        primary_task=primary_task,
        primary_metrics=primary_metrics,
        cross_metrics=cross_metrics,
        z_test=z_test.astype(np.float32),
        classes_test=classes_test,
        encoder_state_dict={
            k: v.detach().cpu()
            for k, v in model.encoder.state_dict().items()
        },
        input_dim=int(embeddings.shape[1]),
        output_dim=int(primary_out_dim),
        semantic_mode=semantic_mode,
        semantic_loss=("ce" if semantic_mode == "class" else semantic_loss),
    )
