"""Determinism, random-state isolation and leakage contracts (1.7.0)."""

from __future__ import annotations

import numpy as np

from research_workbench.benchmarking import Benchmark
from research_workbench.config import set_seed
from research_workbench.data import (
    StandardScaler,
    make_blobs,
    stratified_split,
    train_test_split,
)
from research_workbench.experiments import dataset_hash, split_manifest
from research_workbench.models import KMeans, LogisticRegression
from research_workbench.neural_networks import Dense


def test_seed_repeats_global_random_state():
    set_seed(123)
    first = np.random.rand(5)
    set_seed(123)
    second = np.random.rand(5)
    assert np.array_equal(first, second)


def test_independent_generators_do_not_interfere():
    def draw():
        first = np.random.default_rng(1)
        second = np.random.default_rng(2)
        first.normal(size=10)
        return second.normal(size=3)

    assert np.array_equal(draw(), draw())


def test_model_initialisation_is_seed_deterministic():
    first = Dense(4, 8, seed=7)
    second = Dense(4, 8, seed=7)
    third = Dense(4, 8, seed=8)
    assert np.array_equal(first.weight.data, second.weight.data)
    assert not np.array_equal(first.weight.data, third.weight.data)


def test_splits_are_reproducible_and_stratified():
    dataset = make_blobs(n_samples=240, centers=3, seed=1)
    first_train, first_test = train_test_split(dataset, 0.25, seed=5)
    second_train, second_test = train_test_split(dataset, 0.25, seed=5)
    assert np.array_equal(first_train.X, second_train.X)
    assert np.array_equal(first_test.X, second_test.X)

    train, test = stratified_split(dataset, 0.25, seed=5)
    for label in np.unique(dataset.y):
        assert abs(np.mean(train.y == label) - np.mean(dataset.y == label)) < 0.06
        assert np.any(test.y == label)


def test_split_manifest_is_deterministic_and_distinguishes_splits():
    dataset = make_blobs(n_samples=100, centers=2, seed=2)
    train, test = train_test_split(dataset, 0.2, seed=2)
    first = split_manifest({"train": (train.X, train.y), "test": (test.X, test.y)}, seed=2)
    second = split_manifest({"train": (train.X, train.y), "test": (test.X, test.y)}, seed=2)
    assert first == second
    assert first["splits"]["train"]["dataset_hash"] != first["splits"]["test"]["dataset_hash"]
    assert dataset_hash(train.X, train.y) == first["splits"]["train"]["dataset_hash"]


def test_scaler_statistics_come_from_training_only():
    dataset = make_blobs(n_samples=100, centers=2, seed=3)
    train, test = train_test_split(dataset, 0.2, seed=3)
    scaler = StandardScaler().fit(train.X)
    transformed = scaler.transform(test.X)
    assert np.allclose(scaler.mean_, train.X.mean(axis=0))
    assert not np.allclose(transformed.mean(axis=0), 0.0, atol=0.2)


def test_benchmark_seed_reproduces_scores():
    dataset = make_blobs(n_samples=100, centers=2, seed=4)
    first = Benchmark(
        dataset,
        [("logistic", lambda: LogisticRegression(learning_rate=0.5, epochs=100))],
        repetitions=2,
        seed=9,
        measure_memory=False,
    ).run()
    second = Benchmark(
        dataset,
        [("logistic", lambda: LogisticRegression(learning_rate=0.5, epochs=100))],
        repetitions=2,
        seed=9,
        measure_memory=False,
    ).run()
    assert [run.metrics for run in first.runs] == [run.metrics for run in second.runs]


def test_kmeans_seed_reproduces_labels():
    dataset = make_blobs(n_samples=200, centers=3, seed=5)
    first = KMeans(3, n_init=3, seed=5).fit(dataset.X)
    second = KMeans(3, n_init=3, seed=5).fit(dataset.X)
    assert np.array_equal(first.labels_, second.labels_)
    assert np.allclose(first.cluster_centers_, second.cluster_centers_)
