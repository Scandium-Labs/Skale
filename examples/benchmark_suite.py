"""Run a versioned SKALE benchmark suite end to end.

Run: ``python examples/benchmark_suite.py``

Demonstrates: protocol and metric declarations, per-case suite construction,
execution with per-case evidence, saving a checksummed run, reloading it and
printing the evidence report.
"""

from __future__ import annotations

from pathlib import Path

from research_workbench.benchmarking import (
    BenchmarkCase,
    BenchmarkProtocol,
    BenchmarkSuite,
    MetricSpec,
    load_run,
    run_suite,
)
from research_workbench.data import make_moons, stratified_split
from research_workbench.experiments import dataset_hash
from research_workbench.models import LogisticRegression

OUTPUT = Path("outputs/benchmark_suite")


def main() -> int:
    dataset = make_moons(n_samples=220, noise=0.2, seed=0)
    train, test = stratified_split(dataset, test_size=0.25, seed=0)
    model = LogisticRegression(learning_rate=0.3, epochs=300).fit(train.X, train.y)

    protocol = BenchmarkProtocol(
        id="moons-label-accuracy",
        version="1.0.0",
        task="binary_classification",
        description="Per-case label agreement on a synthetic two-moons test split.",
        metrics=(MetricSpec("exact_match", direction="higher", input_kind="label"),),
        repetitions=2,
        seed=0,
        split="test",
        limitations=(
            "Synthetic data; this does not measure general capability.",
            "One model family and one dataset.",
        ),
    )

    cases = tuple(
        BenchmarkCase(
            id=f"case-{index:03d}",
            inputs=test.X[index : index + 1],
            target=test.y[index : index + 1],
            tags=("moons", "test"),
            metadata={"index": index},
        )
        for index in range(min(30, len(test.y)))
    )
    suite = BenchmarkSuite(
        id="moons-reliability",
        version="1.0.0",
        description="Deterministic per-case classification reliability suite.",
        task="binary_classification",
        protocol=protocol,
        cases=cases,
        dataset_id="make_moons",
        dataset_version="1.0.0",
        dataset_hash=dataset_hash(test.X, test.y),
        license="synthetic",
        limitations=("Small sample; intervals would be wide.",),
    )

    run = run_suite(suite, model)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    directory = run.save(OUTPUT / "run")
    restored = load_run(directory)

    print(restored.to_markdown())
    print(f"saved run: {directory}")
    print(f"cases: {len(restored.case_results)}")
    aggregate = restored.aggregate["exact_match"]
    print(f"exact_match: mean={aggregate['mean']:.4f} n={aggregate['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
