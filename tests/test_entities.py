"""Tests for factual entity extraction, normalization, and contradiction checks."""

from groundanchor.entities import (
    extract_entity_anchors,
    verify_entities_against_sources,
)
from groundanchor.types import ViolationType


def test_extract_currencies_and_percentages():
    text = "The company reported $2.4B in revenue, up 14.5% year over year."
    anchors = extract_entity_anchors(text)
    
    cats = {a.category for a in anchors}
    assert "currency" in cats
    assert "percentage" in cats

    curr_anchor = next(a for a in anchors if a.category == "currency")
    assert curr_anchor.normalized_value["amount"] == 2.4e9
    assert curr_anchor.normalized_value["currency"] == "USD"

    pct_anchor = next(a for a in anchors if a.category == "percentage")
    assert pct_anchor.normalized_value == 14.5


def test_numerical_mismatch_detected_as_contradiction():
    sources = "The latency was measured at 15ms with 16GB VRAM allocation."
    claim = "The latency was measured at 45ms with 16GB VRAM allocation."

    s_entities = extract_entity_anchors(sources)
    c_entities = extract_entity_anchors(claim)

    updated, violations = verify_entities_against_sources(c_entities, s_entities, sources)
    
    assert any(v.type == ViolationType.NUMERICAL_MISMATCH for v in violations)
    contra_violation = next(v for v in violations if v.type == ViolationType.NUMERICAL_MISMATCH)
    assert contra_violation.severity == "critical"
    assert "45" in contra_violation.offending_text


def test_equivalent_numerical_representations_pass():
    sources = "Total funding reached $2.4 billion."
    claim = "Total funding reached $2.4B."

    s_entities = extract_entity_anchors(sources)
    c_entities = extract_entity_anchors(claim)

    updated, violations = verify_entities_against_sources(c_entities, s_entities, sources)
    # Both represent 2.4e9 USD, so no numerical contradiction
    assert not any(v.type == ViolationType.NUMERICAL_MISMATCH for v in violations)


def test_entity_insertion_detected():
    sources = "Acme Corp acquired an edge computing startup."
    claim = "Acme Corp acquired Microsoft yesterday."

    s_entities = extract_entity_anchors(sources)
    c_entities = extract_entity_anchors(claim)

    updated, violations = verify_entities_against_sources(c_entities, s_entities, sources)
    assert any(v.type == ViolationType.ENTITY_INSERTION and "Microsoft" in v.offending_text for v in violations)
