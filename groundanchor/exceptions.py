"""Custom exceptions for groundanchor."""

from typing import Optional


class GroundAnchorError(Exception):
    """Base exception for all groundanchor errors."""
    pass


class GroundingViolationError(GroundAnchorError):
    """Raised when response verification falls below required grounding threshold."""

    def __init__(self, message: str, score: float, threshold: float, violations: Optional[list] = None) -> None:
        super().__init__(message)
        self.score = score
        self.threshold = threshold
        self.violations = violations or []


class ContradictionDetectedError(GroundAnchorError):
    """Raised when a direct factual or numerical contradiction is discovered against sources."""

    def __init__(self, message: str, contradiction_details: Optional[dict] = None) -> None:
        super().__init__(message)
        self.contradiction_details = contradiction_details or {}


class InputValidationError(GroundAnchorError):
    """Raised when input documents or response parameters are malformed or empty."""
    pass
