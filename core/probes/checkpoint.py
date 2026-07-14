"""
Checkpoint helpers for lightweight probe models.

The public release ships small probe checkpoints that can be loaded without
re-running probe training. Store architecture metadata next to the state dict
so demos can reconstruct the correct module safely.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from core.probes.linear_probe import LinearProbe, MLPProbe, TransformerProbe


SUPPORTED_PROBES = {"linear", "mlp", "transformer"}
SCHEMA_VERSION = 1


def sanitize_stem(value: str) -> str:
    """Return a filesystem-friendly stem while preserving model-identifying text."""
    stem = str(value).strip().split("/")[-1]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem)
    return stem.strip("-") or "unknown"


def probe_checkpoint_name(
    *,
    dataset: str,
    detector: str,
    task: str,
    probe: str,
) -> str:
    """Build a stable checkpoint filename for released probe weights."""
    parts = [
        sanitize_stem(dataset),
        sanitize_stem(detector),
        sanitize_stem(task),
        sanitize_stem(probe),
    ]
    return "_".join(parts) + ".pt"


def build_probe_model(
    *,
    probe: str,
    input_dim: int,
    output_dim: int = 1,
    hidden_dim: int = 256,
    transformer_layers: int = 2,
    transformer_heads: int = 8,
    transformer_tokens: int = 8,
    transformer_dropout: float = 0.1,
    device: Optional[str] = None,
) -> torch.nn.Module:
    """Construct a probe module from checkpoint metadata."""
    if probe not in SUPPORTED_PROBES:
        raise ValueError(f"Unsupported probe: {probe}. Expected one of {sorted(SUPPORTED_PROBES)}.")

    if probe == "linear":
        model = LinearProbe(input_dim=input_dim, output_dim=output_dim)
    elif probe == "mlp":
        model = MLPProbe(input_dim=input_dim, output_dim=output_dim, hidden_dim=hidden_dim)
    else:
        model = TransformerProbe(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            num_layers=transformer_layers,
            num_heads=transformer_heads,
            num_tokens=transformer_tokens,
            dropout=transformer_dropout,
        )

    if device is not None:
        model = model.to(device)
    return model


def _as_plain_dict(value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert numpy scalars/arrays in metadata to torch-save-friendly Python values."""
    if value is None:
        return {}

    out: Dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, np.generic):
            out[key] = item.item()
        elif isinstance(item, np.ndarray):
            out[key] = item.tolist()
        elif isinstance(item, dict):
            out[key] = _as_plain_dict(item)
        else:
            out[key] = item
    return out


def save_probe_checkpoint(
    path: str,
    model: torch.nn.Module,
    *,
    task: str,
    dataset: str,
    detector: str,
    probe: str,
    input_dim: int,
    output_dim: int = 1,
    hidden_dim: int = 256,
    train_config: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    source: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a probe checkpoint with enough metadata for release demos."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "state_dict": model.state_dict(),
        "task": str(task),
        "dataset": str(dataset),
        "detector": str(detector),
        "probe": str(probe),
        "input_dim": int(input_dim),
        "output_dim": int(output_dim),
        "hidden_dim": int(hidden_dim),
        "train_config": _as_plain_dict(train_config),
        "metrics": _as_plain_dict(metrics),
        "source": _as_plain_dict(source),
    }
    if extra:
        payload.update(_as_plain_dict(extra))
    torch.save(payload, path)


def load_probe_checkpoint(
    path: str,
    *,
    device: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load a released probe checkpoint and return ``(model, payload)``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Probe checkpoint not found: {path}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(
            "Unsupported checkpoint format. Expected a dict with a 'state_dict' key.",
        )

    probe = str(payload.get("probe", ""))
    input_dim = int(payload["input_dim"])
    output_dim = int(payload.get("output_dim", 1))
    hidden_dim = int(payload.get("hidden_dim", 256))

    model = build_probe_model(
        probe=probe,
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        transformer_layers=int(payload.get("transformer_layers", 2)),
        transformer_heads=int(payload.get("transformer_heads", 8)),
        transformer_tokens=int(payload.get("transformer_tokens", 8)),
        transformer_dropout=float(payload.get("transformer_dropout", 0.1)),
        device=device,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload


def predict_probe(
    model: torch.nn.Module,
    features: np.ndarray,
    *,
    batch_size: int = 2048,
    device: Optional[str] = None,
) -> np.ndarray:
    """Run batched probe inference on a numpy feature matrix."""
    if device is None:
        device = next(model.parameters()).device.type

    model.eval()
    preds = []
    x = np.asarray(features, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.from_numpy(x[start:start + batch_size]).float().to(device)
            preds.append(model(xb).cpu().numpy())
    out = np.concatenate(preds, axis=0)
    return out.reshape(-1) if out.shape[-1] == 1 else out
