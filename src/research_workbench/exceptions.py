"""Exception hierarchy for the workbench."""

from __future__ import annotations


class WorkbenchError(Exception):
    """Base class for all workbench errors."""


class ShapeError(WorkbenchError, ValueError):
    """Raised when array shapes are incompatible."""


class NumericalError(WorkbenchError, ArithmeticError):
    """Raised when a computation becomes numerically invalid (NaN/Inf)."""


class DataError(WorkbenchError, ValueError):
    """Raised for invalid datasets or splits."""


class DiagnosticError(WorkbenchError):
    """Raised when diagnostics cannot be computed from the supplied evidence."""


class ExperimentError(WorkbenchError):
    """Raised for experiment registry and reproducibility failures."""


class ProviderError(WorkbenchError):
    """Raised when an optional AI provider is unavailable or misconfigured."""


class AssistantResponseError(WorkbenchError, ValueError):
    """Raised when an assistant provider returns malformed or unsupported output."""


class ModelArchiveError(WorkbenchError):
    """Raised for invalid, unsafe or unsupported model archives."""


class AdapterError(WorkbenchError):
    """Raised when a model adapter cannot fulfil a request."""


class CapabilityError(AdapterError):
    """Raised when a benchmark requires capabilities an adapter lacks."""
