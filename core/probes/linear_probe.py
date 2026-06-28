"""
Linear probe for evaluating information encoded in DETR embeddings.

Trains a single linear layer to predict a target (depth, color, etc.)
from query embeddings. Shared across all probe experiments.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class ProbeDataset(Dataset):
    """Generic (embedding, target) dataset."""

    def __init__(self, X: np.ndarray, y: np.ndarray, classification: bool = False):
        self.X = torch.FloatTensor(X)
        # CE loss expects LongTensor class indices; regression uses float
        self.y = torch.LongTensor(y) if classification else torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LinearProbe(nn.Module):
    """Single linear layer: embedding -> target."""

    def __init__(self, input_dim: int, output_dim: int = 1):
        super().__init__()
        self.net = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.net(x)


class MLPProbe(nn.Module):
    """N-layer MLP probe: embedding -> hidden -> target."""

    def __init__(self, input_dim: int, output_dim: int = 1, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class TransformerProbe(nn.Module):
    """Transformer-based probe over tokenized embedding vectors."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 1,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        num_tokens: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if num_tokens < 1:
            raise ValueError(f"num_tokens must be >= 1, got {num_tokens}.")

        self.num_tokens = num_tokens
        self.hidden_dim = hidden_dim

        # Learn tokenized view of a single embedding vector.
        self.input_proj = nn.Linear(input_dim, num_tokens * hidden_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        bsz = x.shape[0]
        tokens = self.input_proj(x).view(bsz, self.num_tokens, self.hidden_dim)
        tokens = tokens + self.pos_embed
        enc = self.encoder(tokens)
        pooled = self.norm(enc.mean(dim=1))
        return self.head(pooled)


def train_probe(
    embeddings: np.ndarray,
    targets: np.ndarray,
    output_dim: int = 1,
    epochs: int = 500,
    batch_size: int = 512,
    lr: float = 1e-3,
    lr_warmup_epochs: int = 0,
    lr_decay: str = "none",
    lr_min: float = 1e-6,
    test_size: float = 0.2,
    seed: int = 42,
    loss_fn: str = "mse",
    split_indices: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    probe: str = "linear",
    hidden_dim: int = 256,
    transformer_layers: int = 2,
    transformer_heads: int = 8,
    transformer_tokens: int = 8,
    transformer_dropout: float = 0.1,
    linear_solver: str = "sgd",
    ridge_lambda: float = 0.0,
) -> Dict:
    """Train a probe and return test-set results.

    Args:
        embeddings: [N, D] float32 input features.
        targets: [N] or [N, output_dim] float32 targets.
        output_dim: Dimensionality of the target (1 for regression).
        epochs: Number of training epochs.
        batch_size: Training batch size.
        lr: Learning rate.
        lr_warmup_epochs: Number of linear warmup epochs from 0 -> lr.
        lr_decay: Learning rate decay after warmup ("none" or "cosine").
        lr_min: Minimum learning rate for cosine decay.
        test_size: Fraction of data held out for testing.
        seed: Random seed (must be consistent for fair comparisons).
        loss_fn: Loss function ("mse", "ce", "angular", "mse_angular_yaw").
        split_indices: Optional (train_idx, test_idx) arrays.
        probe: Probe architecture ("linear", "mlp", or "transformer").
        hidden_dim: Hidden layer size for MLP probe.
        transformer_layers: Number of transformer encoder layers.
        transformer_heads: Number of attention heads in transformer probe.
        transformer_tokens: Number of learned tokens per embedding.
        transformer_dropout: Dropout in transformer encoder layers.
        linear_solver: Solver for linear probe ("sgd" or "closed_form").
        ridge_lambda: L2 regularization for closed-form linear solver.

    Returns:
        Dictionary with:
            model: Trained probe
            y_true: Ground truth on test set
            y_pred: Predictions on test set
            test_indices: Indices of test samples (for alignment with other data)
    """
    is_classification = (loss_fn == "ce")

    if targets.ndim == 1:
        targets = targets.reshape(-1, 1) if output_dim == 1 else targets

    if split_indices is not None:
        train_idx, test_idx = split_indices
    else:
        indices = np.arange(len(embeddings))
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=seed,
        )

    X_train, X_test = embeddings[train_idx], embeddings[test_idx]
    y_train, y_test = targets[train_idx], targets[test_idx]

    train_loader = DataLoader(
        ProbeDataset(X_train, y_train, classification=is_classification),
        batch_size=batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        ProbeDataset(X_test, y_test, classification=is_classification),
        batch_size=batch_size,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if probe == "mlp":
        model = MLPProbe(embeddings.shape[1], output_dim, hidden_dim).to(device)
    elif probe == "transformer":
        model = TransformerProbe(
            embeddings.shape[1],
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            num_layers=transformer_layers,
            num_heads=transformer_heads,
            num_tokens=transformer_tokens,
            dropout=transformer_dropout,
        ).to(device)
    else:
        model = LinearProbe(embeddings.shape[1], output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if loss_fn == "mse":
        criterion = nn.MSELoss()
    elif loss_fn == "ce":
        criterion = nn.CrossEntropyLoss()
    elif loss_fn == "angular":
        def criterion(pred, target):
            return (1.0 - F.cosine_similarity(pred, target, dim=1)).mean()
    elif loss_fn == "mse_angular_yaw":
        def criterion(pred, target):
            mse_part = F.mse_loss(pred[:, :-2], target[:, :-2])
            ang_part = (1.0 - F.cosine_similarity(pred[:, -2:], target[:, -2:], dim=1)).mean()
            return mse_part + ang_part
    else:
        raise ValueError(f"Unknown loss_fn: {loss_fn}")

    if probe not in {"linear", "mlp", "transformer"}:
        raise ValueError(f"Unsupported probe: {probe}. Use 'linear', 'mlp', or 'transformer'.")

    probe_label = {"linear": "linear", "mlp": "MLP", "transformer": "Transformer"}[probe]
    print(f"\n  Training {probe_label} probe (dim={embeddings.shape[1]} -> {output_dim})")
    print(f"    Train: {len(X_train)}, Test: {len(X_test)}, Epochs: {epochs}")
    print(
        "    LR schedule: "
        f"base={lr:.2e}, warmup_epochs={lr_warmup_epochs}, decay={lr_decay}, lr_min={lr_min:.2e}"
    )

    if lr_warmup_epochs < 0:
        raise ValueError(f"lr_warmup_epochs must be >= 0, got {lr_warmup_epochs}")
    if linear_solver not in {"sgd", "closed_form"}:
        raise ValueError(f"Unsupported linear_solver: {linear_solver}. Use 'sgd' or 'closed_form'.")
    if ridge_lambda < 0:
        raise ValueError(f"ridge_lambda must be >= 0, got {ridge_lambda}")
    if lr_decay not in {"none", "cosine"}:
        raise ValueError(f"Unsupported lr_decay: {lr_decay}. Use 'none' or 'cosine'.")
    if lr_min < 0:
        raise ValueError(f"lr_min must be >= 0, got {lr_min}")
    if lr_decay == "cosine" and lr_min > lr:
        raise ValueError(
            f"lr_min ({lr_min}) must be <= lr ({lr}) when lr_decay='cosine'."
        )
    if transformer_dropout < 0 or transformer_dropout >= 1:
        raise ValueError(
            f"transformer_dropout must be in [0, 1), got {transformer_dropout}."
        )
    if linear_solver == "closed_form":
        if probe != "linear":
            raise ValueError("linear_solver='closed_form' is only supported when probe='linear'.")
        if is_classification or loss_fn != "mse":
            raise ValueError("Closed-form solver only supports regression with loss_fn='mse'.")

        # Solve [W, b] from normal equations on train split:
        #   y = XW^T + b
        # Supports optional ridge regularization on weights (not bias).
        X_train_cf = X_train.astype(np.float64)
        y_train_cf = y_train.astype(np.float64)
        X_aug = np.concatenate(
            [X_train_cf, np.ones((X_train_cf.shape[0], 1), dtype=np.float64)],
            axis=1,
        )

        d_aug = X_aug.shape[1]
        reg = np.zeros((d_aug, d_aug), dtype=np.float64)
        if ridge_lambda > 0:
            reg[:-1, :-1] = ridge_lambda * np.eye(d_aug - 1, dtype=np.float64)

        theta = np.linalg.pinv(X_aug.T @ X_aug + reg) @ X_aug.T @ y_train_cf
        w = theta[:-1, :]
        b = theta[-1, :]

        with torch.no_grad():
            model.net.weight.copy_(torch.from_numpy(w.T).to(model.net.weight.dtype))
            model.net.bias.copy_(torch.from_numpy(b).to(model.net.bias.dtype))

        print(
            "    Solver: closed_form "
            f"(ridge_lambda={ridge_lambda:.2e})"
        )
    else:
        print("    Solver: sgd")
    if probe == "transformer":
        print(
            "    Transformer config: "
            f"layers={transformer_layers}, heads={transformer_heads}, "
            f"tokens={transformer_tokens}, hidden_dim={hidden_dim}, "
            f"dropout={transformer_dropout:.2f}"
        )

    warmup_epochs_eff = min(lr_warmup_epochs, epochs)

    def compute_epoch_lr(epoch_idx: int) -> float:
        # Linear warmup from 0 to base lr.
        if warmup_epochs_eff > 0 and epoch_idx < warmup_epochs_eff:
            return lr * float(epoch_idx + 1) / float(warmup_epochs_eff)

        if lr_decay == "none" or warmup_epochs_eff >= epochs:
            return lr

        # Cosine decay after warmup, ending at lr_min.
        decay_epochs = max(1, epochs - warmup_epochs_eff)
        decay_step = max(0, epoch_idx - warmup_epochs_eff)
        decay_den = max(1, decay_epochs - 1)
        progress = min(1.0, float(decay_step) / float(decay_den))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(lr_min + (lr - lr_min) * cosine)

    if linear_solver == "sgd":
        for epoch in range(epochs):
            current_lr = compute_epoch_lr(epoch)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            model.train()
            epoch_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if (epoch + 1) % 100 == 0 or epoch == 0:
                avg = epoch_loss / len(train_loader)
                print(f"    Epoch {epoch+1}/{epochs}  loss={avg:.6f}  lr={current_lr:.2e}")

    # Evaluate
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            preds.append(model(bx.to(device)).cpu().numpy())
            trues.append(by.numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)

    if is_classification:
        # y_pred is logits [N, C] -> convert to predicted class indices
        y_pred_classes = y_pred.argmax(axis=-1)
        y_true = y_true.flatten()
        return {
            "model": model,
            "y_true": y_true,
            "y_pred": y_pred_classes,
            "y_logits": y_pred,
            "test_indices": test_idx,
        }

    # Flatten for scalar regression
    if output_dim == 1:
        y_pred = y_pred.flatten()
        y_true = y_true.flatten()

    return {
        "model": model,
        "y_true": y_true,
        "y_pred": y_pred,
        "test_indices": test_idx,
    }
