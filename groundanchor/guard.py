"""Production runtime guardrail decorators for synchronous and asynchronous LLM pipelines."""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
from typing import Any, Callable, List, Optional, Tuple, Union

from groundanchor.exceptions import ContradictionDetectedError, GroundingViolationError
from groundanchor.types import VerificationReport
from groundanchor.verifier import Verifier


logger = logging.getLogger("groundanchor.guard")


def guard(
    threshold: float = 0.75,
    action: str = "raise",  # "raise", "sanitize", "warn", "return_report"
    source_arg: Optional[str] = "sources",
    fallback_response: Optional[str] = None,
    verifier: Optional[Verifier] = None,
) -> Callable:
    """
    Production-grade guardrail decorator. Intercepts LLM outputs and validates grounding
    against source documents passed into the decorated function.

    Args:
        threshold: Minimum grounding score required (0.0 to 1.0). Default 0.75.
        action: Strategy on violation:
            - "raise": Raises GroundingViolationError or ContradictionDetectedError.
            - "sanitize": Strips hallucinated sentences, returning verified claims only.
            - "warn": Logs a warning with violation details and passes original response.
            - "return_report": Returns a tuple of (result_text, VerificationReport).
        source_arg: Name of the function argument holding source documents (default: 'sources').
        fallback_response: Custom fallback string returned when 'sanitize' yields empty text.
        verifier: Custom preconfigured Verifier instance (optional).
    """
    engine = verifier or Verifier(grounding_threshold=threshold)

    def decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        def _extract_sources(args: tuple, kwargs: dict) -> Union[str, List[str]]:
            # Try keyword argument
            if source_arg and source_arg in kwargs:
                return kwargs[source_arg]
            # Try matching parameter by name in bound arguments
            bound = sig.bind_partial(*args, **kwargs)
            if source_arg and source_arg in bound.arguments:
                return bound.arguments[source_arg]
            # Fallback: look for common names ('context', 'documents', 'docs', 'sources')
            for fallback_key in ("sources", "context", "docs", "documents"):
                if fallback_key in kwargs:
                    return kwargs[fallback_key]
                if fallback_key in bound.arguments:
                    return bound.arguments[fallback_key]
            # Fallback: if first argument is a string or list, use it
            if args:
                return args[0]
            raise ValueError(
                f"Could not locate source documents in function arguments. "
                f"Expected argument '{source_arg}'."
            )

        def _process_result(report: VerificationReport) -> Any:
            if report.is_grounded:
                return report.raw_response if action != "return_report" else (report.raw_response, report)

            # Handle Contradictions
            if report.contradictions and action == "raise":
                top_contra = report.contradictions[0]
                raise ContradictionDetectedError(
                    f"Factual contradiction detected: {top_contra.message}",
                    contradiction_details=top_contra.to_dict()
                )

            # Handle Action Strategies
            if action == "raise":
                raise GroundingViolationError(
                    f"Response grounding score {report.grounding_score:.2f} failed threshold {threshold:.2f}.",
                    score=report.grounding_score,
                    threshold=threshold,
                    violations=[v.to_dict() for v in report.violations]
                )
            elif action == "sanitize":
                sanitized = report.sanitized_response()
                if not sanitized and fallback_response:
                    return fallback_response if action != "return_report" else (fallback_response, report)
                return sanitized if action != "return_report" else (sanitized, report)
            elif action == "warn":
                logger.warning(
                    "groundanchor: Response failed grounding check (score=%.2f, violations=%d)",
                    report.grounding_score,
                    len(report.violations)
                )
                return report.raw_response if action != "return_report" else (report.raw_response, report)
            elif action == "return_report":
                return report.raw_response, report

            return report.raw_response

        if asyncio.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                sources = _extract_sources(args, kwargs)
                response = await fn(*args, **kwargs)
                report = engine.verify(sources=sources, response=response)
                return _process_result(report)
            return async_wrapper
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                sources = _extract_sources(args, kwargs)
                response = fn(*args, **kwargs)
                report = engine.verify(sources=sources, response=response)
                return _process_result(report)
            return sync_wrapper

    return decorator
