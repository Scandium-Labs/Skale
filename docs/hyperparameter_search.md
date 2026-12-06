# Hyperparameter search (1.5.0)

Search uses the same cross-validation helper as evaluation, so every candidate is
scored on the same fold construction.

```python
from research_workbench.experiments import grid_search, random_search

result = grid_search(
    lambda n_neighbors: KNeighborsClassifier(n_neighbors=n_neighbors),
    X, y,
    {"n_neighbors": [1, 3, 5, 9]},
    n_splits=4,
    seed=42,
)
print(result.summary())
```

- `grid_search`: Cartesian product of per-parameter value lists.
- `random_search`: samples distinct configurations from lists.
- `SearchResult` records the metric, direction, best parameters, per-candidate
  mean/std and schema version.
- All candidates use `cross_validate`; preprocessing must be fit per fold.

## Limits

- No Bayesian optimisation or evolutionary search.
- No nested cross-validation.
- Search budget is explicit but no automatic early stopping.
- Test data must never drive the search. Use train/validation or CV.
