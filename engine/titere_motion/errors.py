"""Errors raised while loading, resolving or validating motion specs."""


class MotionError(Exception):
    """Base class: anything that makes a spec unusable."""


class SchemaError(MotionError):
    """A document does not match the JSON Schema."""


class ResolveError(MotionError):
    """Templates or specs cannot be found or chained."""


class OverlayError(MotionError):
    """A correction op is malformed or not allowed."""


class ConcurrencyError(OverlayError):
    """A correction was written against another revision of the spec."""


class NumericalError(MotionError):
    """A computation of the compile did not converge: no motion, and nothing to judge."""


class CalibrationMismatch(MotionError):
    """A compiled motion is judged on another skeleton than the one it was compiled on (the
    calibration switch differs between the compile and the check)."""
