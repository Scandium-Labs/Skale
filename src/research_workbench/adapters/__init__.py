"""Capability-specific model adapters.

Adapters normalise how a benchmark invokes a model and declare what the model
can do. They are optional to use: ``run_suite`` still accepts a plain model, a
callable or any object exposing ``run_case``/``predict``.
"""

from .base import BaseAdapter, Capability, ModelDescriptor, capability_names, jsonable
from .generative import GenerativeAdapter, LocalGenerativeAdapter
from .inspectable import SequentialInspectionAdapter
from .prediction import NativePredictionAdapter, PredictionAdapter, SklearnPredictionAdapter
from .remote import RemoteAdapter

__all__ = [
    "BaseAdapter",
    "Capability",
    "ModelDescriptor",
    "capability_names",
    "jsonable",
    "PredictionAdapter",
    "NativePredictionAdapter",
    "SklearnPredictionAdapter",
    "GenerativeAdapter",
    "LocalGenerativeAdapter",
    "SequentialInspectionAdapter",
    "RemoteAdapter",
]
