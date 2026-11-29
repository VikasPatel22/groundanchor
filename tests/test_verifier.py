"""End-to-end integration tests for groundanchor.Verifier."""

from groundanchor.exceptions import InputValidationError
from groundanchor.types import RiskLevel, ViolationType
from groundanchor.verifier import Verifier


def get_verifier():
    return Verifier(grounding_threshold=0.75)


def test_fully_grounded_response(verifier=None):
    verifier = verifier or get_verifier()
    source = (
        "EdgeMind is an open-source Python SDK engineered for local AI image generation. "
        "It supports 1-step Hyper-SD acceleration and runs natively across Windows, Linux, and macOS."
    )
    response = (
        "EdgeMind is a Python SDK designed for local AI image generation. "
        "It supports 1-step Hyper-SD acceleration on Windows, Linux, and macOS."
    )

    report = verifier.verify(sources=source, response=response)
    assert report.is_grounded is True
    assert report.grounding_score >= 0.75
    assert report.risk_level in (RiskLevel.VERIFIED, RiskLevel.ACCEPTABLE)
    assert len(report.contradictions) == 0


def test_numerical_contradiction_fails_verification(verifier=None):
    verifier = verifier or get_verifier()
    source = "The server clusters achieved a throughput of 4,500 requests per second."
    response = "The server clusters achieved a throughput of 12,000 requests per second."

    report = verifier.verify(sources=source, response=response)
    assert report.is_grounded is False
    assert report.risk_level == RiskLevel.CONTRADICTION
    assert len(report.contradictions) > 0
    assert any(c.type == ViolationType.NUMERICAL_MISMATCH for c in report.contradictions)


def test_polarity_inversion_fails_verification(verifier=None):
    verifier = verifier or get_verifier()
    source = "Model training is strictly prohibited on non-GPU instances."
    response = "Model training is allowed and supported on non-GPU instances."

    report = verifier.verify(sources=source, response=response)
    assert report.is_grounded is False
    assert report.risk_level == RiskLevel.CONTRADICTION
    assert any(c.type == ViolationType.POLARITY_INVERSION for c in report.contradictions)


def test_sanitized_and_redlined_output(verifier=None):
    verifier = verifier or get_verifier()
    source = "The library requires Python 3.10 or newer."
    response = (
        "The library requires Python 3.10 or newer. "
        "It was created by a secret research group on Mars in 1999."
    )

    report = verifier.verify(sources=source, response=response)
    assert report.is_grounded is False
    
    # Sanitized response should only keep the verified sentence
    sanitized = report.sanitized_response()
    assert "Python 3.10" in sanitized
    assert "Mars" not in sanitized

    # Redlined response should flag the ungrounded sentence
    redlined = report.redlined_response()
    assert "«HALLUCINATED:" in redlined


def test_empty_sources_raises_error(verifier=None):
    verifier = verifier or get_verifier()
    try:
        verifier.verify(sources=[], response="Some response")
        assert False, "Should have raised InputValidationError"
    except InputValidationError:
        pass
