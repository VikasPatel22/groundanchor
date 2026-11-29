"""
groundanchor: Enterprise-grade deterministic factual grounding and hallucination detection.
"""

from typing import Sequence, Union

from groundanchor.exceptions import (
    ContradictionDetectedError,
    GroundAnchorError,
    GroundingViolationError,
    InputValidationError,
)
from groundanchor.guard import guard
from groundanchor.types import (
    Claim,
    EntityAnchor,
    RiskLevel,
    Span,
    VerificationReport,
    Violation,
    ViolationType,
)
from groundanchor.verifier import Verifier

__version__ = "0.1.0"
__author__ = "Vikas Patel"

__all__ = [
    "Verifier",
    "verify",
    "is_grounded",
    "guard",
    "VerificationReport",
    "Claim",
    "Violation",
    "ViolationType",
    "RiskLevel",
    "EntityAnchor",
    "Span",
    "GroundAnchorError",
    "GroundingViolationError",
    "ContradictionDetectedError",
    "InputValidationError",
]

_default_verifier = Verifier()


def verify(
    sources: Union[str, Sequence[str]],
    response: str,
    threshold: float = 0.75,
    **kwargs
) -> VerificationReport:
    """
    Convenience functional interface to verify an LLM response against sources.

    Args:
        sources: Single text string or list of source document passages.
        response: Generated text to audit for hallucinations.
        threshold: Minimum grounding score to qualify as grounded.

    Returns:
        VerificationReport with fine-grained scores, claims, and violations.
    """
    if threshold != 0.75 or kwargs:
        engine = Verifier(grounding_threshold=threshold, **kwargs)
        return engine.verify(sources, response)
    return _default_verifier.verify(sources, response)


def is_grounded(
    sources: Union[str, Sequence[str]],
    response: str,
    threshold: float = 0.75,
    **kwargs
) -> bool:
    """
    Returns True if the response is fully grounded against source documents without contradictions.
    """
    return verify(sources, response, threshold=threshold, **kwargs).is_grounded
