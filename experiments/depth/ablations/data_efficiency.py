"""
Data efficiency experiment for depth probes.

Trains probes with varying fractions of training data (20/40/60/80/100%)
to measure how quickly each model's depth signal saturates.

Usage:
    python -m experiments.depth.ablations.data_efficiency \
        --stage1 outputs/depth/aligned_all/aligned_detr-resnet-50.npz \
                 outputs/depth/aligned_all/aligned_deformable-detr.npz \
                 outputs/depth/aligned_all/aligned_conditional-detr-resnet-50.npz \
                 outputs/depth/aligned_all/aligned_rtdetr_v2_r50vd.npz \
                 outputs/depth/aligned_all/aligned_deformable-detr.npz \
        --stage2 outputs/depth/aligned_all/stage2_da_aligned_deformable-detr.npz \
        --output_dir outputs/depth/data_efficiency
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from core.probes.linear_probe import train_probe
from core.utils.metrics import depth_metrics

FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
METRICS_TO_PLOT = ["mae", "mape", "delta1"]


def main():
    parser = argparse.ArgumentParser(description="Data efficiency for depth probes")
    parser.add_argument("--stage1", type=str, nargs="+", required=True)
    parser.add_argument("--stage2", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./outputs/depth/data_efficiency")
    parser.add_argument("--probe", type=str, default="linear", choices=["linear", "mlp"])
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1000)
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

    # Fixed train/test split (shared across all models & fractions)
    first_s1 = np.load(args.stage1[0], allow_pickle=True)
    n_total = len(first_s1["embeddings"])
    all_indices = np.arange(n_total)
    train_idx_full, test_idx = train_test_split(
        all_indices, test_size=args.test_size, random_state=args.seed,
    )

    print(f"Total detections: {n_total}")
    print(f"Full train set: {len(train_idx_full)}, Test set: {len(test_idx)}")
    print(f"Fractions: {FRACTIONS}")
    print(
        "Probe config: "
        f"probe={args.probe}, hidden_dim={args.hidden_dim}, epochs={args.epochs}, "
        f"lr={args.lr}, warmup={args.lr_warmup_epochs}, decay={args.lr_decay}, "
        f"lr_min={args.lr_min}, linear_solver={args.linear_solver}, ridge={args.ridge_lambda}"
    )

    results = {}

    # ---- Baseline depth model (flat line) ----
    da_metrics = None
    if args.stage2 is not None:
        s2 = np.load(args.stage2, allow_pickle=True)
        if "baseline_depths" in s2:
            da_depths = s2["baseline_depths"]
            da_name = str(s2.get("baseline_model_name", "Depth-Baseline"))
        else:
            da_depths = s2["da_depths"]
            da_name = str(s2.get("da_model_name", "Depth-Anything-V2"))
        gt_test = first_s1["gt_depths"][test_idx]
        da_test = da_depths[test_idx]
        da_metrics = depth_metrics(gt_test, da_test)
        da_name = da_name.split("/")[-1] if "/" in da_name else da_name
        results[da_name] = {
            "fractions": FRACTIONS,
            "metrics": {frac: da_metrics for frac in FRACTIONS},
        }
        print(f"\nDepth baseline: MAE={da_metrics['mae']:.4f}, δ₁={da_metrics['delta1']:.2f}%")

    # ---- Probe each model at each fraction ----
    for s1_path in args.stage1:
        s1 = np.load(s1_path, allow_pickle=True)
        embeddings = s1["embeddings"]
        gt_depths = s1["gt_depths"]
        name = str(s1["extractor_name"])

        print(f"\n{'='*60}")
        print(f"Model: {name}")
        print(f"{'='*60}")

        model_results = {"fractions": FRACTIONS, "metrics": {}}

        for frac in FRACTIONS:
            n_train_frac = int(len(train_idx_full) * frac)

            rng = np.random.RandomState(args.seed)
            if frac < 1.0:
                sub_idx = rng.choice(len(train_idx_full), size=n_train_frac, replace=False)
                train_idx_frac = train_idx_full[sub_idx]
            else:
                train_idx_frac = train_idx_full

            print(f"\n  Fraction={frac:.0%} ({len(train_idx_frac)} train samples)")

            probe_result = train_probe(
                embeddings, gt_depths,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                lr_warmup_epochs=args.lr_warmup_epochs,
                lr_decay=args.lr_decay,
                lr_min=args.lr_min,
                seed=args.seed,
                split_indices=(train_idx_frac, test_idx),
                probe=args.probe,
                hidden_dim=args.hidden_dim,
                linear_solver=args.linear_solver,
                ridge_lambda=args.ridge_lambda,
            )

            met = depth_metrics(probe_result["y_true"], probe_result["y_pred"])
            model_results["metrics"][frac] = met
            print(f"    MAE={met['mae']:.4f}  MAPE={met['mape']:.2f}%  δ₁={met['delta1']:.2f}%  R²={met['r2']:.4f}")

        results[name] = model_results

    # ---- Save JSON ----
    json_results = {}
    for name, data in results.items():
        json_results[name] = {
            str(frac): met for frac, met in data["metrics"].items()
        }
    json_results["_config"] = {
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
        "fractions": FRACTIONS,
    }
    json_path = os.path.join(args.output_dir, "efficiency_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\nSaved: {json_path}")

    # ---- Plot ----
    fig, axes = plt.subplots(1, len(METRICS_TO_PLOT), figsize=(5 * len(METRICS_TO_PLOT), 4))
    if len(METRICS_TO_PLOT) == 1:
        axes = [axes]

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for ax, metric_key in zip(axes, METRICS_TO_PLOT):
        for i, (name, data) in enumerate(results.items()):
            fracs = data["fractions"]
            vals = [data["metrics"][f][metric_key] for f in fracs]

            is_da = da_metrics is not None and all(
                data["metrics"][f] is da_metrics for f in fracs
            )
            if is_da:
                ax.axhline(y=vals[0], color=colors[i], linestyle="--", linewidth=2, label=name)
            else:
                ax.plot(
                    [f * 100 for f in fracs], vals,
                    "o-", color=colors[i], linewidth=2, markersize=6, label=name,
                )

        ax.set_xlabel("Training Data (%)")
        ax.set_ylabel(metric_key.upper() if metric_key != "delta1" else "δ₁ (%)")
        ax.set_title(metric_key.upper() if metric_key != "delta1" else "δ₁")
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.grid(True, alpha=0.3)

    axes[-1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    plot_path = os.path.join(args.output_dir, "efficiency_curve.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {plot_path}")

    # ---- Summary table ----
    print(f"\n{'='*80}")
    print("SUMMARY (MAE)")
    print(f"{'='*80}")
    header = f"{'Model':<35}" + "".join(f"  {f:>8.0%}" for f in FRACTIONS)
    print(header)
    print("-" * 80)
    for name, data in results.items():
        row = f"{name:<35}"
        for f in FRACTIONS:
            row += f"  {data['metrics'][f]['mae']:>8.4f}"
        print(row)

    print(f"\nAll outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
