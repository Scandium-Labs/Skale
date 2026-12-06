"""UI service layer.

The Streamlit pages call these functions only.  They never import tensor
internals, the trainer, or metric implementations directly.
"""

from .view_models import MathView, OptimisationView, TrainingRunView

__all__ = ["MathView", "OptimisationView", "TrainingRunView"]
