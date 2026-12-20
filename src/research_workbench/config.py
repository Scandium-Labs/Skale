"""Shared configuration, seeds and environment capture for the workbench."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SEED = 42
OUTPUT_DIR = Path(os.environ.get("RW_OUTPUT_DIR", "outputs"))


@dataclass(slots=True)
class WorkbenchConfig:
    """Global, overridable settings.

    Nothing in the library reads this implicitly except :func:`set_seed` when it
    is passed explicitly.  Keeping configuration inert makes experiments
    reproducible and free of hidden global state.
    """

    seed: int = DEFAULT_SEED
    output_dir: Path = field(default_factory=lambda: OUTPUT_DIR)
    float_precision: str = "float64"
    track_experiments: bool = True

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = DEFAULT_SEED) -> int:
    """Seed ``random`` and NumPy if it is installed.

    Returns the seed so callers can record it.  NumPy is optional at import time
    so that the diagnostics-only surface stays dependency-light.
    """

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a declared dependency
        pass
    return seed


def environment_snapshot() -> dict[str, Any]:
    """Capture versions and hardware that affect reproducibility."""

    snapshot: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for module_name in ("numpy", "scipy", "pandas", "matplotlib", "plotly", "sklearn", "torch"):
        try:
            module = __import__(module_name)
            snapshot[module_name] = getattr(module, "__version__", "unknown")
        except ImportError:  # intentional: optional dependency not installed
            snapshot[module_name] = None
        except Exception:  # pragma: no cover - intentional: optional dependency probe failure
            snapshot[module_name] = None
    try:
        import torch

        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snapshot["cuda_device"] = torch.cuda.get_device_name(0)
    except ImportError:  # intentional: torch is not installed
        snapshot["cuda_available"] = False
    except Exception:  # intentional: CUDA runtime probe failure
        snapshot["cuda_available"] = False
    snapshot["git_commit"] = _git_commit()
    return snapshot


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError, OSError):  # intentional: git executable missing or timeout
        pass
    except Exception:  # intentional: defensive fallback when git command fails
        pass
    return None

