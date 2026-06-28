"""
Evaluate object-center depth probes over decoder-layer query embeddings.

Inputs are .npz files produced by experiments.depth.ablations.extract_layers, optionally
after alignment. Each file must contain:

  - layer_embeddings: [L, N, D]
  - layer_names: [L]
  - gt_depths: [N]

The script trains linear/MLP probes on a fixed split for every layer and writes
a CSV/JSON summary plus simple layer-vs-error plots.
"""

import argparse
import csv
import json
import os
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from experiments.depth.compare import build_scene_split_indices
from core.probes.linear_probe import train_probe
from core.utils.metrics import depth_metrics


def sanitize(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def make_random_split(n: int, seed: int, test_size: float) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(n, dtype=np.int64)
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed)
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def fit_pca_project(
    features: np.ndarray,
    train_idx: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Fit PCA on train split and project all samples to dim components."""
    x = sanitize(features).astype(np.float64)
    dim = min(int(dim), x.shape[1])
    mean = x[train_idx].mean(axis=0, keepdims=True)
    x_train = x[train_idx] - mean
    _, _, vt = np.linalg.svd(x_train, full_matrices=False)
    components = vt[:dim].T
    return ((x - mean) @ components).astype(np.float32)


def layer_sort_value(name: str) -> float:
    if name == "final":
        return 10_000.0
    if name.startswith("layer_"):
        try:
            return float(int(name.split("_", 1)[1]))
        except ValueError:
            pass
    return 9_000.0


def compute_extra_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    abs_err = np.abs(y_pred - y_true)
    rel = abs_err / np.maximum(np.abs(y_true), 1e-8)
    return {
        "abs_rel_mean": float(rel.mean()),
        "abs_rel_median": float(np.median(rel)),
        "abs_rel_mean_percent": float(rel.mean() * 100.0),
        "abs_rel_median_percent": float(np.median(rel) * 100.0),
    }


def run_probe(
    features: np.ndarray,
    targets: np.ndarray,
    split_indices: Tuple[np.ndarray, np.ndarray],
    probe: str,
    args: argparse.Namespace,
) -> Tuple[Dict, Dict]:
    linear_solver = args.linear_solver if probe == "linear" else "sgd"
    ridge_lambda = args.ridge_lambda if probe == "linear" else 0.0
    result = train_probe(
        sanitize(features),
        targets,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_warmup_epochs=args.lr_warmup_epochs,
        lr_decay=args.lr_decay,
        lr_min=args.lr_min,
        seed=args.seed,
        split_indices=split_indices,
        probe=probe,
        hidden_dim=args.hidden_dim,
        linear_solver=linear_solver,
        ridge_lambda=ridge_lambda,
    )
    metrics = depth_metrics(result["y_true"], result["y_pred"])
    metrics.update(compute_extra_metrics(result["y_true"], result["y_pred"]))
    return result, metrics


def choose_layers(layer_names: np.ndarray, requested: Optional[Iterable[str]]) -> List[int]:
    names = [str(x) for x in layer_names.tolist()]
    if requested is None:
        return list(range(len(names)))

    selected = []
    for req in requested:
        if req in names:
            selected.append(names.index(req))
            continue
        if req.isdigit():
            i = int(req)
            if i < 0 or i >= len(names):
                raise ValueError(f"Layer index out of range: {req}; available={names}")
            selected.append(i)
            continue
        raise ValueError(f"Unknown layer '{req}'; available={names}")
    return selected


def plot_results(rows: List[Dict], output_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  [WARN] Could not import matplotlib; skipping plots: {exc}")
        return

    by_probe = sorted(set(r["probe"] for r in rows if r["feature_kind"] == "layer"))
    by_model = sorted(set(r["model"] for r in rows))

    def display_layer_name(name: str) -> str:
        if name == "layer_00":
            return "first query"
        return name

    for probe in by_probe:
        fig, ax = plt.subplots(figsize=(8, 5))
        for model in by_model:
            sub = [
                r for r in rows
                if r["model"] == model and r["probe"] == probe and r["feature_kind"] == "layer"
                and r["layer_name"] != "final"
            ]
            if not sub:
                continue
            sub = sorted(sub, key=lambda r: r["layer_order"])
            x = list(range(len(sub)))
            ax.plot(x, [r["mae"] for r in sub], marker="o", label=model)
            ax.set_xticks(x)
            ax.set_xticklabels([display_layer_name(r["layer_name"]) for r in sub], rotation=45, ha="right")
        ax.set_title(f"Depth MAE by Decoder Layer ({probe})")
        ax.set_xlabel("Layer")
        ax.set_ylabel("MAE (m)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        out = os.path.join(output_dir, f"layer_mae_{probe}.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate depth layer sweep probes.")
    parser.add_argument("--inputs", type=str, nargs="+", required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--probes", type=str, nargs="+", default=["linear", "mlp"], choices=["linear", "mlp"])
    parser.add_argument("--layers", type=str, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_warmup_epochs", type=int, default=20)
    parser.add_argument("--lr_decay", type=str, default="cosine", choices=["none", "cosine"])
    parser.add_argument("--lr_min", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--linear_solver", type=str, default="closed_form", choices=["sgd", "closed_form"])
    parser.add_argument("--ridge_lambda", type=float, default=0.0)
    parser.add_argument("--train_scenes", type=str, nargs="+", default=None)
    parser.add_argument("--test_scenes", type=str, nargs="+", default=None)
    parser.add_argument(
        "--pca_dims",
        type=int,
        nargs="+",
        default=None,
        help="Optional compactness sweep on each selected layer. Uses linear probe.",
    )
    args = parser.parse_args()

    if (args.train_scenes is None) != (args.test_scenes is None):
        raise ValueError("Provide both --train_scenes and --test_scenes, or neither.")

    os.makedirs(args.output_dir, exist_ok=True)
    rows: List[Dict] = []
    summary: Dict = {
        "config": vars(args),
        "inputs": {},
        "results": [],
    }

    for input_path in args.inputs:
        print(f"\n{'=' * 70}")
        print(f"Input: {input_path}")
        print(f"{'=' * 70}")
        data = np.load(input_path, allow_pickle=True)
        if "layer_embeddings" not in data or "layer_names" not in data:
            raise ValueError(f"{input_path} must contain layer_embeddings and layer_names.")

        layer_embeddings = data["layer_embeddings"]
        layer_names = data["layer_names"]
        targets = data["gt_depths"].astype(np.float32)
        model = str(data.get("extractor_name", os.path.basename(input_path)))
        dataset = str(data.get("dataset", "unknown"))

        if args.train_scenes is not None:
            if "rgb_paths" not in data:
                raise ValueError(
                    f"{input_path} lacks rgb_paths required for scene split.",
                )
            split_indices = build_scene_split_indices(
                data["rgb_paths"], args.train_scenes, args.test_scenes,
            )
            split_mode = "scene"
        else:
            split_indices = make_random_split(len(targets), args.seed, args.test_size)
            split_mode = "random"

        layer_idxs = choose_layers(layer_names, args.layers)
        summary["inputs"][input_path] = {
            "model": model,
            "dataset": dataset,
            "n": int(len(targets)),
            "layers": [str(layer_names[i]) for i in range(len(layer_names))],
            "selected_layers": [str(layer_names[i]) for i in layer_idxs],
            "split_mode": split_mode,
            "n_train": int(len(split_indices[0])),
            "n_test": int(len(split_indices[1])),
            "gt_range": [float(targets.min()), float(targets.max())],
        }

        print(f"  Model: {model}")
        print(f"  Dataset: {dataset}")
        print(f"  Detections: {len(targets)}")
        print(f"  Split: {split_mode}, train={len(split_indices[0])}, test={len(split_indices[1])}")
        print(f"  Layers: {', '.join(str(layer_names[i]) for i in layer_idxs)}")

        for layer_idx in layer_idxs:
            layer_name = str(layer_names[layer_idx])
            features = layer_embeddings[layer_idx]
            print(f"\n  Layer {layer_name}: features={features.shape}")
            for probe in args.probes:
                print(f"  Evaluating {model} / {layer_name} / {probe}")
                _, metrics = run_probe(features, targets, split_indices, probe, args)
                row = {
                    "input": input_path,
                    "dataset": dataset,
                    "model": model,
                    "feature_kind": "layer",
                    "layer_name": layer_name,
                    "layer_order": layer_sort_value(layer_name),
                    "probe": probe,
                    "pca_dim": "",
                    "n_train": int(len(split_indices[0])),
                    "n_test": int(len(split_indices[1])),
                    **{k: float(v) for k, v in metrics.items()},
                }
                rows.append(row)
                summary["results"].append(row)
                print(
                    f"    MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  "
                    f"AbsRel={metrics['abs_rel_mean_percent']:.2f}%  R2={metrics['r2']:.4f}"
                )

            if args.pca_dims:
                for dim in args.pca_dims:
                    pca_features = fit_pca_project(features, split_indices[0], dim)
                    print(f"  Evaluating PCA-{dim} linear for {model} / {layer_name}")
                    _, metrics = run_probe(pca_features, targets, split_indices, "linear", args)
                    row = {
                        "input": input_path,
                        "dataset": dataset,
                        "model": model,
                        "feature_kind": "pca",
                        "layer_name": layer_name,
                        "layer_order": layer_sort_value(layer_name),
                        "probe": "linear",
                        "pca_dim": int(min(dim, features.shape[1])),
                        "n_train": int(len(split_indices[0])),
                        "n_test": int(len(split_indices[1])),
                        **{k: float(v) for k, v in metrics.items()},
                    }
                    rows.append(row)
                    summary["results"].append(row)
                    print(
                        f"    PCA-{dim}: MAE={metrics['mae']:.4f}  "
                        f"AbsRel={metrics['abs_rel_mean_percent']:.2f}%"
                    )

    csv_path = os.path.join(args.output_dir, "layer_sweep_metrics.csv")
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = os.path.join(args.output_dir, "layer_sweep_metrics.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    plot_results(rows, args.output_dir)

    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print(f"Done: {args.output_dir}")


if __name__ == "__main__":
    main()
