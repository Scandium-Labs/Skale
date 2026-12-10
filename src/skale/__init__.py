"""SKALE — AI benchmarking, evaluation and research library.

This is the primary import namespace from 1.0 onward::

    import skale
    from skale.benchmarking import BenchmarkSuite

The historical ``research_workbench`` namespace remains available as a
compatibility shim for 1.x code. Both names refer to the same modules.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys as _sys

import research_workbench as _rw
from research_workbench import *  # noqa: F401,F403
from research_workbench import __all__ as _rw_all

__version__ = _rw.__version__
__all__ = list(_rw_all)

_ALIAS_PREFIX = "skale"
_TARGET_PREFIX = "research_workbench"


def _target_name(name: str) -> str:
    return _TARGET_PREFIX + name[len(_ALIAS_PREFIX) :]


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        _sys.modules[spec.name] = module
        return module

    def exec_module(self, module) -> None:  # pragma: no cover - module already executed
        return None


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Resolve ``skale.<submodule>`` to ``research_workbench.<submodule>``."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(f"{_ALIAS_PREFIX}."):
            return None
        target_name = _target_name(fullname)
        try:
            target_spec = importlib.util.find_spec(target_name)
        except (ImportError, AttributeError, ValueError):
            return None
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname,
            _AliasLoader(target_name),
            is_package=target_spec.submodule_search_locations is not None,
        )


_sys.meta_path.insert(0, _AliasFinder())

# Alias every already-imported compatibility module and expose direct children
# (``skale.models``, ``skale.benchmarking``, ...) as package attributes.
for _name, _module in list(_sys.modules.items()):
    if _name == _TARGET_PREFIX or _name.startswith(f"{_TARGET_PREFIX}."):
        _alias_name = _ALIAS_PREFIX + _name[len(_TARGET_PREFIX) :]
        _sys.modules.setdefault(_alias_name, _module)
        _suffix = _name[len(_TARGET_PREFIX) + 1 :]
        if _suffix and "." not in _suffix:
            globals().setdefault(_suffix, _module)
