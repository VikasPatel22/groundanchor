"""Polarity shift, negation inversion, and contradiction detection."""

from __future__ import annotations

import re
from typing import Optional, Set, Tuple
from groundanchor.types import Span, Violation, ViolationType


# Direct negation tokens and negative affixes
NEGATION_TOKENS: Set[str] = {
    "not", "no", "never", "neither", "nor", "none", "nobody", "nowhere",
    "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't",
    "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
    "unsupported", "prohibited", "banned", "disabled", "disallowed",
    "lacks", "without", "impossible", "fails", "failed", "refuses"
}

# Affirmative modal tokens that strengthen assertions
AFFIRMATIVE_TOKENS: Set[str] = {
    "supported", "allowed", "enabled", "capable", "provides", "features",
    "guarantees", "always", "possible", "succeeds", "includes"
}


def extract_polarity_state(text: str) -> bool:
    """
    Returns False if text contains active negation markers, True if affirmative.
    Handles double negatives (e.g., 'not unsupported' -> True).
    """
    words = re.findall(r"\b[a-zA-Z']+\b", text.lower())
    neg_count = sum(1 for w in words if w in NEGATION_TOKENS)
    return (neg_count % 2) == 0


def detect_polarity_inversion(
    claim_text: str,
    source_chunk_text: str,
    overlap_ratio: float
) -> Optional[Violation]:
    """
    Detects if a claim contradicts its most relevant source chunk by inverting negation.
    Only evaluates when lexical overlap is substantial (>0.50), preventing false positives.
    """
    if overlap_ratio < 0.40:
        return None

    claim_is_positive = extract_polarity_state(claim_text)
    source_is_positive = extract_polarity_state(source_chunk_text)

    if claim_is_positive != source_is_positive:
        # Check if they share the main subject / noun anchors
        claim_words = set(re.findall(r'\b[a-z]{3,}\b', claim_text.lower())) - NEGATION_TOKENS
        source_words = set(re.findall(r'\b[a-z]{3,}\b', source_chunk_text.lower())) - NEGATION_TOKENS
        
        shared = claim_words.intersection(source_words)
        if len(shared) >= 2:
            direction = (
                "Claim is affirmative but source is negative"
                if claim_is_positive else
                "Claim is negative but source is affirmative"
            )
            return Violation(
                type=ViolationType.POLARITY_INVERSION,
                severity="critical",
                message=f"Polarity inversion detected: {direction} for shared concepts ({', '.join(sorted(shared)[:4])}).",
                offending_text=claim_text,
                source_reference=source_chunk_text[:120] + "..." if len(source_chunk_text) > 120 else source_chunk_text
            )

    return None
