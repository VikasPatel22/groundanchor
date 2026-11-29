"""Tests for production @guard decorator across sync and async functions."""

import asyncio
from groundanchor.exceptions import ContradictionDetectedError, GroundingViolationError
from groundanchor.guard import guard


def test_sync_guard_raise_on_contradiction():
    @guard(threshold=0.80, action="raise")
    def answer_query(sources: str, query: str) -> str:
        return "The package costs $500 monthly."

    source_doc = "The package costs $50 monthly."
    try:
        answer_query(sources=source_doc, query="How much does it cost?")
        assert False, "Should have raised ContradictionDetectedError"
    except ContradictionDetectedError:
        pass


def test_sync_guard_sanitize_action():
    @guard(threshold=0.80, action="sanitize")
    def generate_summary(sources: str) -> str:
        return (
            "Python 3.12 was released with performance improvements. "
            "It was personally programmed by Thomas Edison."
        )

    source_doc = "Python 3.12 was released with performance improvements."
    cleaned = generate_summary(sources=source_doc)
    assert "Python 3.12" in cleaned
    assert "Thomas Edison" not in cleaned


def test_sync_guard_return_report_action():
    @guard(threshold=0.75, action="return_report")
    def generate_text(sources: str) -> str:
        return "EdgeMind supports CUDA."

    source_doc = "EdgeMind supports CUDA acceleration."
    result, report = generate_text(sources=source_doc)
    assert "EdgeMind" in result
    assert report.is_grounded is True


def test_async_guard_support():
    @guard(threshold=0.75, action="raise")
    async def fetch_llm_response(sources: str) -> str:
        return "Throughput increased by 15%."

    source_doc = "Throughput increased by 15% in benchmarks."
    output = asyncio.run(fetch_llm_response(sources=source_doc))
    assert "15%" in output
