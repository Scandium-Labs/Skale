"""Reproducible SKALE-versus-scikit-learn k-means comparison."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from skale import __version__
from skale.data import make_blobs
from skale.evaluation import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from skale.models import KMeans
from skale.reporting import to_serialisable


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "n": int(array.size),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/kmeans"))
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")

    try:
        from sklearn.cluster import KMeans as SklearnKMeans
    except ImportError:
        print("Install the reference extra: pip install -e '.[reference]'", file=sys.stderr)
        return 1

    dataset = make_blobs(
        n_samples=600,
        centers=4,
        n_features=2,
        cluster_std=0.8,
        seed=args.seed,
    )
    metric_names = ("ari", "nmi", "silhouette", "davies_bouldin", "calinski_harabasz")
    rows: dict[str, dict[str, list[float]]] = {
        "skale-kmeans": {name: [] for name in metric_names},
        "sklearn-kmeans": {name: [] for name in metric_names},
    }
    for seed in range(args.seed, args.seed + args.repetitions):
        candidates = {
            "skale-kmeans": KMeans(n_clusters=4, n_init=10, seed=seed).fit(dataset.X),
            "sklearn-kmeans": SklearnKMeans(
                n_clusters=4,
                n_init=10,
                random_state=seed,
            ).fit(dataset.X),
        }
        for model_name, model in candidates.items():
            labels = model.labels_
            rows[model_name]["ari"].append(adjusted_rand_score(dataset.y, labels))
            rows[model_name]["nmi"].append(normalized_mutual_info_score(dataset.y, labels))
            rows[model_name]["silhouette"].append(silhouette_score(dataset.X, labels))
            rows[model_name]["davies_bouldin"].append(davies_bouldin_score(dataset.X, labels))
            rows[model_name]["calinski_harabasz"].append(calinski_harabasz_score(dataset.X, labels))

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "kmeans",
        "version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "dataset": {
            "name": "synthetic-blobs",
            "n_samples": dataset.n_samples,
            "n_features": dataset.X.shape[1],
            "n_clusters": 4,
            "seed": args.seed,
        },
        "protocol": {
            "repetitions": args.repetitions,
            "seed_start": args.seed,
            "n_init": 10,
            "note": "Unsupervised evaluation on the full dataset; no train/test selection.",
        },
        "aggregate": {
            model: {name: summarize(values) for name, values in metrics.items()}
            for model, metrics in rows.items()
        },
    }
    (args.output / "results.json").write_text(
        json.dumps(to_serialisable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    lines = [
        "# K-means reference benchmark",
        "",
        f"- Repetitions: {args.repetitions}",
        f"- Seed start: {args.seed}",
        "- Protocol: full-dataset clustering; no supervised test-set selection.",
        "",
        "| Model | Metric | Mean | Std | Min | Max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for model, metrics in payload["aggregate"].items():
        for name, values in metrics.items():
            lines.append(
                f"| {model} | {name} | {values['mean']:.4f} | {values['std']:.4f} | "
                f"{values['min']:.4f} | {values['max']:.4f} |"
            )
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output / 'report.md'} and {args.output / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
