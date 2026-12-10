# Add an estimator

Estimators follow a small contract: `fit(X, y)` and `predict(X)`. Subclass
`BaseModel` and a mixin to get a compatible `score`.

## Contract

| Method | Requirement |
| --- | --- |
| `fit(X, y)` | Validate shapes, fit, store learned attributes, return `self` |
| `predict(X)` | Return one prediction per row, same order as `X` |
| `score(X, y)` | Provided by `ClassifierMixin`/`RegressorMixin` |
| `get_params()` | Inherited; reads constructor names from `inspect` |

`X` is a float NumPy array of shape `(n_samples, n_features)`. Never mutate the
input. Use an explicit `seed` and a private `np.random.default_rng`.

## Example: nearest-centroid classifier

```python
import numpy as np

from research_workbench.exceptions import DataError
from research_workbench.models.base import BaseModel, ClassifierMixin


class NearestCentroid(ClassifierMixin, BaseModel):
    name = "nearest_centroid"

    def __init__(self, shrink: float = 0.0) -> None:
        self.shrink = float(shrink)

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2:
            raise DataError("X must be 2-D")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise DataError("X and y have different row counts")
        self.classes_ = np.unique(y_arr)
        self.centroids_ = np.vstack(
            [X_arr[y_arr == label].mean(axis=0) for label in self.classes_]
        )
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        distances = ((X_arr[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[np.argmin(distances, axis=1)]
```

## Use it

```python
from research_workbench.benchmarking import Benchmark
from research_workbench.data import make_blobs
from research_workbench.models import LogisticRegression

data = make_blobs(n_samples=300, n_features=4, centers=3, seed=0)
results = Benchmark(
    data,
    models=[("centroid", NearestCentroid()), ("logistic", LogisticRegression())],
    metrics={"accuracy": lambda y, p: float(np.mean(np.asarray(y).ravel() == np.asarray(p).ravel()))},
    repetitions=3,
    seed=0,
).run()
print(results.aggregate())
```

## Rules

- Validate input rather than assuming clean data.
- Do not read global RNG state.
- Do not silently drop rows.
- If the estimator produces probabilities, document their meaning.
- Add tests for shape errors, determinism and a trivial separable dataset.
