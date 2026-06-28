"""
Evaluation metrics for depth prediction and classification probes.
"""

from typing import Dict

import numpy as np
from sklearn.metrics import r2_score


def depth_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard monocular depth estimation metrics.

    Args:
        y_true: Ground truth depth [N] (meters).
        y_pred: Predicted depth [N] (meters).

    Returns:
        Dictionary with: mse, rmse, mae, mape, r2, delta1, delta2, delta3.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-8)) * 100)
    r2 = float(r2_score(y_true, y_pred))

    # Threshold accuracy
    ratio = np.maximum(
        y_pred / (y_true + 1e-8),
        y_true / (y_pred + 1e-8),
    )
    d1 = float(np.mean(ratio < 1.25) * 100)
    d2 = float(np.mean(ratio < 1.25 ** 2) * 100)
    d3 = float(np.mean(ratio < 1.25 ** 3) * 100)

    return {
        "mse": mse, "rmse": rmse, "mae": mae, "mape": mape, "r2": r2,
        "delta1": d1, "delta2": d2, "delta3": d3,
    }


def print_metrics_table(
    results: Dict[str, Dict[str, float]],
    metric_keys: list = None,
) -> None:
    """Print a comparison table of metrics across methods.

    Args:
        results: {method_name: {metric_name: value}}.
        metric_keys: Which metrics to show (default: all standard depth metrics).
    """
    if metric_keys is None:
        metric_keys = ["rmse", "mae", "mape", "r2", "delta1", "delta2", "delta3"]

    methods = list(results.keys())
    col_w = max(20, max(len(m) for m in methods) + 2)

    header = f"  {'Metric':<16}"
    for m in methods:
        header += f" {m:>{col_w}}"
    sep = "  " + "-" * 16 + (" " + "-" * col_w) * len(methods)
    total_w = 16 + (col_w + 1) * len(methods) + 2

    print("\n" + "=" * total_w)
    print("  Depth Prediction Comparison")
    print("=" * total_w)
    print(header)
    print(sep)

    for key in metric_keys:
        row = f"  {key:<16}"
        for m in methods:
            val = results[m].get(key, float("nan"))
            fmt = ".4f" if key in ("rmse", "mae", "r2", "mse") else ".2f"
            row += f" {val:>{col_w}{fmt}}"
        print(row)

    print("=" * total_w)
