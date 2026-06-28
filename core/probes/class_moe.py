"""
Class-conditioned MoE probe for scalar depth regression.
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class ClassMoEDataset(Dataset):
    def __init__(self, x: np.ndarray, cls: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float()
        self.cls = torch.from_numpy(cls).long()
        self.y = torch.from_numpy(y).float().reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.cls[idx], self.y[idx]


class _ExpertMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ClassConditionedMoEProbe(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_experts: int = 4,
        hidden_dim: int = 256,
        class_emb_dim: int = 32,
        gate_hidden_dim: int = 128,
    ):
        super().__init__()
        if num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {num_experts}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")

        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.class_emb_dim = int(class_emb_dim)
        self.gate_hidden_dim = int(gate_hidden_dim)

        fused_dim = self.input_dim + self.class_emb_dim
        self.class_embedding = nn.Embedding(self.num_classes, self.class_emb_dim)
        self.gate = nn.Sequential(
            nn.Linear(fused_dim, self.gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.gate_hidden_dim, self.num_experts),
        )
        self.experts = nn.ModuleList(
            [_ExpertMLP(fused_dim, self.hidden_dim) for _ in range(self.num_experts)]
        )

    def forward(self, x: torch.Tensor, cls_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.class_embedding(cls_idx)
        fused = torch.cat([x, c], dim=-1)

        gate_logits = self.gate(fused)
        gate_probs = torch.softmax(gate_logits, dim=-1)  # [B, K]

        exp_outs = []
        for expert in self.experts:
            exp_outs.append(expert(fused).squeeze(-1))
        exp_out = torch.stack(exp_outs, dim=-1)  # [B, K]

        pred = (gate_probs * exp_out).sum(dim=-1, keepdim=True)  # [B, 1]
        return pred, gate_probs


def build_class_mapping(train_raw_classes: np.ndarray) -> Tuple[Dict[int, int], int]:
    uniq = sorted(int(c) for c in np.unique(train_raw_classes))
    class_to_idx = {c: i for i, c in enumerate(uniq)}
    unknown_index = len(class_to_idx)
    return class_to_idx, unknown_index


def encode_classes(raw_classes: np.ndarray, class_to_idx: Dict[int, int], unknown_index: int) -> np.ndarray:
    out = np.empty(len(raw_classes), dtype=np.int64)
    for i, c in enumerate(raw_classes.astype(np.int64)):
        out[i] = class_to_idx.get(int(c), int(unknown_index))
    return out


def predict_class_moe(
    model: ClassConditionedMoEProbe,
    features: np.ndarray,
    class_indices: np.ndarray,
    batch_size: int,
    device: str,
) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            xb = torch.from_numpy(features[start:start + batch_size]).float().to(device)
            cb = torch.from_numpy(class_indices[start:start + batch_size]).long().to(device)
            yb, _ = model(xb, cb)
            preds.append(yb.cpu().numpy())
    return np.concatenate(preds, axis=0).reshape(-1)


def train_class_moe_probe(
    x_train: np.ndarray,
    cls_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    cls_val: np.ndarray,
    y_val: np.ndarray,
    *,
    input_dim: int,
    num_classes: int,
    num_experts: int,
    hidden_dim: int,
    class_emb_dim: int,
    gate_hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_warmup_epochs: int,
    lr_decay: str,
    lr_min: float,
    balance_weight: float,
    seed: int,
) -> Dict:
    if lr_decay not in {"none", "cosine"}:
        raise ValueError(f"Unsupported lr_decay: {lr_decay}")
    if lr_warmup_epochs < 0:
        raise ValueError(f"lr_warmup_epochs must be >=0, got {lr_warmup_epochs}")
    if balance_weight < 0:
        raise ValueError(f"balance_weight must be >=0, got {balance_weight}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClassConditionedMoEProbe(
        input_dim=input_dim,
        num_classes=num_classes,
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        class_emb_dim=class_emb_dim,
        gate_hidden_dim=gate_hidden_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_loader = DataLoader(
        ClassMoEDataset(x_train, cls_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ClassMoEDataset(x_val, cls_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    warmup_epochs_eff = min(lr_warmup_epochs, epochs)

    def _epoch_lr(epoch_idx: int) -> float:
        if warmup_epochs_eff > 0 and epoch_idx < warmup_epochs_eff:
            return lr * float(epoch_idx + 1) / float(warmup_epochs_eff)
        if lr_decay == "none" or warmup_epochs_eff >= epochs:
            return lr
        decay_epochs = max(1, epochs - warmup_epochs_eff)
        decay_step = max(0, epoch_idx - warmup_epochs_eff)
        decay_den = max(1, decay_epochs - 1)
        progress = min(1.0, float(decay_step) / float(decay_den))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return float(lr_min + (lr - lr_min) * cosine)

    print(
        f"\n  Training Class-MoE probe (dim={input_dim} -> 1, experts={num_experts}, "
        f"class_emb={class_emb_dim}, gate_hidden={gate_hidden_dim})"
    )
    print(f"    Train: {len(x_train)}, Test: {len(x_val)}, Epochs: {epochs}")
    print(
        "    LR schedule: "
        f"base={lr:.2e}, warmup_epochs={lr_warmup_epochs}, decay={lr_decay}, lr_min={lr_min:.2e}"
    )
    print(f"    MoE balance weight: {balance_weight:.2e}")

    uni = torch.full((num_experts,), 1.0 / float(num_experts), dtype=torch.float32, device=device)

    for epoch in range(epochs):
        current_lr = _epoch_lr(epoch)
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        model.train()
        total_loss = 0.0
        for xb, cb, yb in train_loader:
            xb = xb.to(device)
            cb = cb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred, gate_probs = model(xb, cb)
            mse = criterion(pred, yb)
            if balance_weight > 0:
                importance = gate_probs.mean(dim=0)
                balance = ((importance - uni) ** 2).mean()
                loss = mse + balance_weight * balance
            else:
                loss = mse
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        if (epoch + 1) % 100 == 0 or epoch == 0:
            avg = total_loss / max(1, len(train_loader))
            print(f"    Epoch {epoch+1}/{epochs}  loss={avg:.6f}  lr={current_lr:.2e}")

    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, cb, yb in val_loader:
            xb = xb.to(device)
            cb = cb.to(device)
            pred, _ = model(xb, cb)
            preds.append(pred.cpu().numpy())
            trues.append(yb.numpy())

    y_pred = np.concatenate(preds, axis=0).reshape(-1)
    y_true = np.concatenate(trues, axis=0).reshape(-1)
    return {"model": model, "y_true": y_true, "y_pred": y_pred}

