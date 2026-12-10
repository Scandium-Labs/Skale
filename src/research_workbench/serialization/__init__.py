"""Safe, versioned model archives and training checkpoints.

Two artifacts are deliberately separate:

* :func:`save_model` / :func:`load_model` handle ``.rwmodel`` inference archives
  (architecture and parameters, no optimizer state).
* :func:`save_checkpoint` / :func:`load_checkpoint` handle ``.rwcheckpoint``
  training checkpoints (parameters plus optimizer state and metadata).

Both formats are data-only: they store JSON and NumPy arrays and never load
pickled objects or executable code.
"""

from .archive import ARCHIVE_SCHEMA_VERSION, load_model, save_model
from .checkpoint import CHECKPOINT_SCHEMA_VERSION, load_checkpoint, save_checkpoint

__all__ = [
    "ARCHIVE_SCHEMA_VERSION",
    "CHECKPOINT_SCHEMA_VERSION",
    "load_model",
    "save_model",
    "load_checkpoint",
    "save_checkpoint",
]
