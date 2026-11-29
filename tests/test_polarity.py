"""Tests for negation detection and polarity inversion."""

from groundanchor.polarity import (
    detect_polarity_inversion,
    extract_polarity_state,
)
from groundanchor.types import ViolationType


def test_extract_polarity_state():
    assert extract_polarity_state("The engine is fully compatible with Python 3.") is True
    assert extract_polarity_state("The engine is not compatible with Python 2.") is False
    assert extract_polarity_state("The feature is disabled by default.") is False


def test_detect_polarity_inversion():
    source = "The service is not supported on Windows 7."
    claim = "The service is supported on Windows 7."

    violation = detect_polarity_inversion(claim, source, overlap_ratio=0.85)
    assert violation is not None
    assert violation.type == ViolationType.POLARITY_INVERSION
    assert violation.severity == "critical"


def test_consistent_polarity_no_violation():
    source = "EdgeMind runs on Apple Silicon."
    claim = "EdgeMind operates on Apple Silicon hardware."

    violation = detect_polarity_inversion(claim, source, overlap_ratio=0.75)
    assert violation is None
