"""Data engine: datasets, synthetic generators, splitting and validation."""

from .dataset import Dataset
from .loaders import from_arrays, load_csv
from .preprocessing import MinMaxScaler, OneHotEncoder, Pipeline, StandardScaler
from .splitting import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    Split,
    TimeSeriesSplit,
    stratified_split,
    train_test_split,
)
from .synthetic import (
    make_blobs,
    make_circles,
    make_imbalanced,
    make_moons,
    make_regression,
    make_xor,
)
from .validation import (
    ValidationReport,
    check_duplicates,
    class_balance,
    leakage_report,
    validate_dataset,
)

__all__ = [
    "Dataset",
    "from_arrays",
    "load_csv",
    "MinMaxScaler",
    "OneHotEncoder",
    "Pipeline",
    "StandardScaler",
    "KFold",
    "GroupKFold",
    "GroupShuffleSplit",
    "TimeSeriesSplit",
    "Split",
    "stratified_split",
    "train_test_split",
    "make_blobs",
    "make_circles",
    "make_imbalanced",
    "make_moons",
    "make_regression",
    "make_xor",
    "ValidationReport",
    "check_duplicates",
    "class_balance",
    "leakage_report",
    "validate_dataset",
]
