"""Model breadth demo: classical estimators, convolution, pooling and attention."""

from __future__ import annotations

import numpy as np

from research_workbench.data import make_blobs, make_moons, make_xor
from research_workbench.evaluation import accuracy_score
from research_workbench.models import (
    DecisionTreeClassifier,
    GaussianNB,
    KNeighborsClassifier,
    RandomForestClassifier,
)
from research_workbench.neural_networks import (
    Conv2D,
    Embedding,
    MaxPool2D,
    MultiHeadAttention,
    Tensor,
)


def main() -> None:
    datasets = {
        "blobs": make_blobs(n_samples=300, centers=2, cluster_std=0.8, seed=1),
        "moons": make_moons(n_samples=300, noise=0.15, seed=1),
        "xor": make_xor(n_samples=300, noise=0.05, seed=1),
    }
    models = {
        "knn": KNeighborsClassifier(n_neighbors=5),
        "gaussian_nb": GaussianNB(),
        "decision_tree": DecisionTreeClassifier(max_depth=4, seed=1),
        "random_forest": RandomForestClassifier(n_estimators=20, max_depth=5, seed=1),
    }

    print(f"{'dataset':<10}{'model':<16}{'train accuracy':>16}")
    for dataset_name, dataset in datasets.items():
        for model_name, model in models.items():
            model.fit(dataset.X, dataset.y)
            accuracy = accuracy_score(dataset.y, model.predict(dataset.X))
            print(f"{dataset_name:<10}{model_name:<16}{accuracy:>16.3f}")

    rng = np.random.default_rng(0)
    images = Tensor(rng.normal(size=(2, 1, 8, 8)))
    convolution = Conv2D(1, 4, kernel_size=3, padding=1, seed=0)
    features = convolution(images)
    pooled = MaxPool2D(2)(features)
    print("\nconv:", images.shape, "->", features.shape, "-> pool:", pooled.shape)

    embedding = Embedding(num_embeddings=20, embedding_dim=8, seed=0)
    indices = Tensor(np.array([[1, 2, 3], [4, 5, 6]], dtype=float))
    vectors = embedding(indices)
    attention = MultiHeadAttention(d_model=8, num_heads=2, seed=0)
    mask = np.triu(np.ones((3, 3)), k=1) * -1e9
    attended = attention(vectors, mask=mask)
    print("embedding:", vectors.shape, "-> attention:", attended.shape)

    print("\nAll models and layers executed.")


if __name__ == "__main__":
    main()
