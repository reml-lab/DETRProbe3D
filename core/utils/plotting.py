"""
Shared plotting utilities for depth and other probe experiments.
"""

import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np


def scatter_pred_vs_gt(
    ax,
    gt: np.ndarray,
    pred: np.ndarray,
    color: str,
    label: str,
    r2: float,
):
    """Draw a predicted-vs-GT scatter plot on the given axes."""
    ax.scatter(gt, pred, alpha=0.4, s=20, c=color, edgecolors="none")
    lo = min(gt.min(), pred.min())
    hi = max(gt.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=2)
    ax.set_xlabel("GT Depth (m)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted (m)", fontsize=11, fontweight="bold")
    ax.set_title(f"{label}  (R2={r2:.4f})", fontsize=12, fontweight="bold")
    ax.text(
        0.05, 0.95, f"R2 = {r2:.4f}\nN = {len(gt)}",
        transform=ax.transAxes, fontsize=10, va="top",
        bbox=dict(boxstyle="round", fc="white", alpha=0.8),
    )
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")


COLORS = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12"]


def plot_comparison_scatter(
    gt: np.ndarray,
    results: Dict[str, Tuple[np.ndarray, Dict]],
    save_path: str,
):
    """Side-by-side scatter plots for each method.

    Args:
        gt: Ground truth [N_test].
        results: {name: (predictions, metrics_dict)}.
        save_path: Output file path.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7))
    if n == 1:
        axes = [axes]

    for i, (name, (pred, met)) in enumerate(results.items()):
        scatter_pred_vs_gt(
            axes[i], gt, pred, COLORS[i % len(COLORS)], name, met["r2"],
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_error_by_range(
    gt: np.ndarray,
    results: Dict[str, Tuple[np.ndarray, Dict]],
    save_path: str,
    n_bins: int = 5,
):
    """Grouped boxplots of absolute error by depth range."""
    bin_edges = np.percentile(gt, np.linspace(0, 100, n_bins + 1))
    bin_labels = [
        f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}m" for i in range(n_bins)
    ]

    methods = list(results.keys())
    n_methods = len(methods)
    width = 0.8 / n_methods
    x = np.arange(n_bins)

    fig, ax = plt.subplots(figsize=(14, 7))

    for m_i, name in enumerate(methods):
        pred, _ = results[name]
        abs_err = np.abs(gt - pred)
        binned = []
        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            mask = (gt >= lo) & (gt <= hi) if b == n_bins - 1 else (gt >= lo) & (gt < hi)
            binned.append(abs_err[mask])

        pos = x + (m_i - (n_methods - 1) / 2) * width
        bp = ax.boxplot(
            binned, positions=pos, widths=width * 0.85,
            patch_artist=True, showmeans=True, meanline=True,
        )
        c = COLORS[m_i % len(COLORS)]
        for patch in bp["boxes"]:
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        means = [np.mean(e) if len(e) > 0 else 0 for e in binned]
        ax.plot(pos, means, "o-", color=c, markersize=6, lw=2, label=f"{name} mean")

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, rotation=15, ha="right")
    ax.set_xlabel("Depth Range", fontsize=12, fontweight="bold")
    ax.set_ylabel("Absolute Error (m)", fontsize=12, fontweight="bold")
    ax.set_title("Absolute Error by Depth Range", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_error_distribution(
    gt: np.ndarray,
    results: Dict[str, Tuple[np.ndarray, Dict]],
    save_path: str,
):
    """Overlaid error histograms for all methods."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (name, (pred, _)) in enumerate(results.items()):
        err = gt - pred
        c = COLORS[i % len(COLORS)]
        ax.hist(err, bins=50, alpha=0.45, density=True,
                color=c, label=name, edgecolor="black", lw=0.5)
        ax.axvline(np.mean(err), color=c, ls="--", lw=2,
                   label=f"{name} mean={np.mean(err):.3f}")

    ax.axvline(0, color="green", ls="-", lw=1.5, alpha=0.7, label="Zero Error")
    ax.set_xlabel("Error (GT - Pred) [m]", fontsize=12, fontweight="bold")
    ax.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax.set_title("Error Distribution Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def save_all_comparison_plots(
    gt: np.ndarray,
    results: Dict[str, Tuple[np.ndarray, Dict]],
    output_dir: str,
):
    """Generate and save all comparison plots.

    Args:
        gt: Ground truth [N_test].
        results: {name: (predictions, metrics_dict)}.
        output_dir: Directory to write plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nGenerating plots to: {output_dir}")

    plot_comparison_scatter(
        gt, results, os.path.join(output_dir, "comparison_scatter.png"),
    )
    plot_error_by_range(
        gt, results, os.path.join(output_dir, "comparison_error_by_range.png"),
    )
    plot_error_distribution(
        gt, results, os.path.join(output_dir, "comparison_error_dist.png"),
    )
