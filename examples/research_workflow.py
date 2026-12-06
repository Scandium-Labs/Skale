"""Research workflow: cross-validation, interpretability and robustness."""

from __future__ import annotations

from research_workbench.data import StandardScaler, make_moons
from research_workbench.evaluation import accuracy_score, cross_validate, noise_robustness
from research_workbench.interpretability import partial_dependence, permutation_importance
from research_workbench.models import LogisticRegression


def main() -> None:
    dataset = make_moons(n_samples=400, noise=0.2, seed=1)
    scaler = StandardScaler().fit(dataset.X)
    X = scaler.transform(dataset.X)

    cv = cross_validate(
        lambda: LogisticRegression(learning_rate=0.5, epochs=300),
        X,
        dataset.y,
        n_splits=4,
        seed=1,
    )
    print(cv.summary())

    model = LogisticRegression(learning_rate=0.5, epochs=300).fit(X, dataset.y)
    importance = permutation_importance(
        model,
        X,
        dataset.y,
        accuracy_score,
        n_repeats=5,
        seed=1,
        feature_names=dataset.feature_names,
    )
    print()
    print(importance.summary())

    dependence = partial_dependence(model, X, feature=0, n_points=7, response="predict_proba")
    print("\npartial dependence for x0 at 7 points:")
    for value, probability in zip(dependence.grid, dependence.average, strict=True):
        print(f"  x0={value:+.3f}  P(class=1)={probability:.3f}")

    robustness = noise_robustness(
        model, X, dataset.y, accuracy_score, noise_std=0.4, n_repeats=5, seed=1
    )
    print()
    print(robustness.summary())


if __name__ == "__main__":
    main()
