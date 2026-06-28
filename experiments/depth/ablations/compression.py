"""
Depth compression experiment (fixed projection + probe).

Measures how depth prediction degrades as embedding dimensionality is reduced.
Compression is fit on the train split only to avoid leakage.

Supported compression methods:
  - pca: PCA_k(x) on train split
  - rp:  random Gaussian projection to k dims (fixed, non-learned)

Usage:
    python -m experiments.depth.ablations.compression \
        --stage1 outputs/depth/stage1_deformable-detr.npz \
                 outputs/depth/stage1_rtdetr_v2_r50vd.npz \
        --method pca rp \
        --dims 1 2 4 8 16 32 64 128 256 \
        --output_dir outputs/depth/compression
"""

import argparse
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from core.probes.linear_probe import train_probe
from core.utils.metrics import depth_metrics

METRICS_TO_PLOT = ["mae", "mape", "delta1"]


def gaussian_random_projection(
    X: np.ndarray,
    out_dim: int,
    seed: int,
) -> np.ndarray:
    """Project X [N, D] -> [N, out_dim] with a fixed Gaussian matrix."""
    rng = np.random.RandomState(seed)
    d_in = X.shape[1]
    W = rng.normal(loc=0.0, scale=1.0 / np.sqrt(out_dim), size=(d_in, out_dim))
    return (X @ W).astype(np.float32)


def aggregate_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate metric dicts with mean/std."""
    keys = metrics_list[0].keys()
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metrics_list], dtype=np.float64)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
        }
    return out


def plot_curves(method_results: Dict, output_path: str) -> None:
    """Plot compression curves for selected metrics."""
    fig, axes = plt.subplots(1, len(METRICS_TO_PLOT), figsize=(5 * len(METRICS_TO_PLOT), 4))
    if len(METRICS_TO_PLOT) == 1:
        axes = [axes]

    model_names = list(method_results.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))

    for ax, metric_key in zip(axes, METRICS_TO_PLOT):
        for i, model_name in enumerate(model_names):
            dims = method_results[model_name]["dims"]
            means = [method_results[model_name]["metrics"][str(d)][metric_key]["mean"] for d in dims]
            stds = [method_results[model_name]["metrics"][str(d)][metric_key]["std"] for d in dims]

            ax.plot(dims, means, "o-", color=colors[i], linewidth=2, markersize=5, label=model_name)
            ax.fill_between(dims, np.array(means) - np.array(stds), np.array(means) + np.array(stds),
                            color=colors[i], alpha=0.15, linewidth=0)

        ax.set_xscale("log", base=2)
        ax.set_xlabel("Compressed Dim (k)")
        if metric_key == "mae":
            ax.set_ylabel("MAE")
            ax.set_title("MAE")
        elif metric_key == "mape":
            ax.set_ylabel("AbsRel (%)")
            ax.set_title("ABSREL")
        else:
            ax.set_ylabel("δ1 (%)")
            ax.set_title("DELTA1")
        ax.grid(True, alpha=0.3)

    axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Depth compression experiment")
    parser.add_argument("--stage1", type=str, nargs="+", required=True)
    parser.add_argument("--method", type=str, nargs="+", default=["pca"], choices=["pca", "rp"])
    parser.add_argument("--dims", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--rp_repeats", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default="./outputs/depth/compression")
    parser.add_argument("--probe", type=str, default="linear", choices=["linear", "mlp"])
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_warmup_epochs", type=int, default=0)
    parser.add_argument("--lr_decay", type=str, default="none", choices=["none", "cosine"])
    parser.add_argument("--lr_min", type=float, default=1e-6)
    parser.add_argument("--linear_solver", type=str, default="sgd", choices=["sgd", "closed_form"])
    parser.add_argument("--ridge_lambda", type=float, default=0.0)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    first = np.load(args.stage1[0], allow_pickle=True)
    n_total = len(first["embeddings"])
    all_idx = np.arange(n_total)
    train_idx, test_idx = train_test_split(
        all_idx, test_size=args.test_size, random_state=args.seed,
    )

    print(f"Total detections: {n_total}")
    print(f"Train/Test: {len(train_idx)}/{len(test_idx)}")
    print(f"Methods: {args.method}")
    print(
        "Probe config: "
        f"probe={args.probe}, hidden_dim={args.hidden_dim}, epochs={args.epochs}, "
        f"lr={args.lr}, warmup={args.lr_warmup_epochs}, decay={args.lr_decay}, "
        f"lr_min={args.lr_min}, linear_solver={args.linear_solver}, ridge={args.ridge_lambda}"
    )

    all_results: Dict[str, Dict] = {}

    for method in args.method:
        print(f"\n{'='*80}")
        print(f"Method: {method}")
        print(f"{'='*80}")
        all_results[method] = {}

        for s1_path in args.stage1:
            s1 = np.load(s1_path, allow_pickle=True)
            X = s1["embeddings"].astype(np.float32)
            y = s1["gt_depths"].astype(np.float32)
            name = str(s1["extractor_name"])

            if len(X) != n_total:
                raise ValueError(
                    f"Stage1 length mismatch for {s1_path}: {len(X)} vs {n_total}. "
                    "Use aligned files with identical detections for multi-model runs."
                )

            d_in = X.shape[1]
            dims = sorted(set([d for d in args.dims if 1 <= d <= d_in]))
            if d_in not in dims:
                dims.append(d_in)
                dims = sorted(dims)

            print(f"\nModel: {name} (D={d_in})")
            print(f"Dims: {dims}")

            model_res = {"dims": dims, "metrics": {}}

            X_train = X[train_idx]

            for k in dims:
                print(f"\n  k={k}")
                rep_metrics = []

                n_repeats = args.rp_repeats if method == "rp" else 1
                for rep in range(n_repeats):
                    if method == "pca":
                        compressor = PCA(n_components=k, svd_solver="auto", random_state=args.seed)
                        compressor.fit(X_train)
                        X_comp = compressor.transform(X).astype(np.float32)
                    else:
                        X_comp = gaussian_random_projection(X, out_dim=k, seed=args.seed + rep)

                    probe = train_probe(
                        X_comp, y,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        lr_warmup_epochs=args.lr_warmup_epochs,
                        lr_decay=args.lr_decay,
                        lr_min=args.lr_min,
                        seed=args.seed,
                        split_indices=(train_idx, test_idx),
                        probe=args.probe,
                        hidden_dim=args.hidden_dim,
                        linear_solver=args.linear_solver,
                        ridge_lambda=args.ridge_lambda,
                    )
                    met = depth_metrics(probe["y_true"], probe["y_pred"])
                    rep_metrics.append(met)
                    print(
                        f"    rep={rep+1}/{n_repeats} "
                        f"MAE={met['mae']:.4f}  R2={met['r2']:.4f}  δ1={met['delta1']:.2f}%"
                    )

                model_res["metrics"][str(k)] = aggregate_metrics(rep_metrics)

            all_results[method][name] = model_res

        plot_path = os.path.join(args.output_dir, f"compression_curve_{method}.png")
        plot_curves(all_results[method], plot_path)
        print(f"\nSaved: {plot_path}")

    out_json = {
        "config": {
            "stage1": args.stage1,
            "method": args.method,
            "dims": args.dims,
            "rp_repeats": args.rp_repeats,
            "probe": args.probe,
            "hidden_dim": args.hidden_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lr_warmup_epochs": args.lr_warmup_epochs,
            "lr_decay": args.lr_decay,
            "lr_min": args.lr_min,
            "linear_solver": args.linear_solver,
            "ridge_lambda": args.ridge_lambda,
            "test_size": args.test_size,
            "seed": args.seed,
        },
        "results": all_results,
    }
    json_path = os.path.join(args.output_dir, "compression_results.json")
    with open(json_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"Saved: {json_path}")

    print(f"\nAll outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
