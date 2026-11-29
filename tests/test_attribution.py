"""Tests for lexical attribution index and evidence ranking."""

from groundanchor.attribution import AttributionIndex
from groundanchor.segmentation import chunk_source_documents


def test_attribution_exact_match():
    doc = "EdgeMind provides 1-step Hyper-SD acceleration with zero VRAM leaks."
    chunks = chunk_source_documents([doc])
    index = AttributionIndex(chunks)

    score, best_idx, best_span = index.attribute_claim("EdgeMind provides 1-step Hyper-SD acceleration.")
    assert score > 0.70
    assert best_idx == 0
    assert best_span is not None


def test_attribution_unrelated_claim():
    doc = "EdgeMind provides 1-step Hyper-SD acceleration with zero VRAM leaks."
    chunks = chunk_source_documents([doc])
    index = AttributionIndex(chunks)

    score, best_idx, best_span = index.attribute_claim("A medieval castle surrounded by cherry blossoms in winter.")
    assert score < 0.20
