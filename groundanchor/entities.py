"""Factual entity extraction, numerical anchor normalization, and contradiction detection."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple
from groundanchor.types import EntityAnchor, Span, Violation, ViolationType


# Multiplier lookup for magnitude normalization
MAGNITUDES: Dict[str, float] = {
    "k": 1e3, "thousand": 1e3, "thousands": 1e3,
    "m": 1e6, "million": 1e6, "millions": 1e6,
    "b": 1e9, "billion": 1e9, "billions": 1e9,
    "t": 1e12, "trillion": 1e12, "trillions": 1e12,
}

CURRENCY_SYMBOLS: Dict[str, str] = {
    "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"
}

# Regex patterns for high-precision entity extraction
CURRENCY_PATTERN = re.compile(
    r'(?i)([\$€£¥₹])\s*(\d+(?:[.,]\d+)?)\s*(k|m|b|t|thousand|million|billion|trillion)?\b|'
    r'(\d+(?:[.,]\d+)?)\s*(k|m|b|t|thousand|million|billion|trillion)?\s*(dollars?|euros?|pounds?|yen|rupees?)\b'
)

PERCENTAGE_PATTERN = re.compile(
    r'(\d+(?:[.,]\d+)?)\s*(?:%|\bpercent\b|\bpercentage\b)', re.IGNORECASE
)

METRIC_PATTERN = re.compile(
    r'\b(\d+(?:[.,]\d+)?)\s*(ms|seconds?|secs?|minutes?|mins?|hours?|hrs?|fps|hz|ghz|mhz|kb|mb|gb|tb|km|miles|kg|lbs|steps?)\b',
    re.IGNORECASE
)

DATE_PATTERN = re.compile(
    r'\b(Q[1-4]\s*(?:20\d\d|19\d\d)?)\b|'
    r'\b((?:19|20)\d\d(?:-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))?)\b|'
    r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*((?:19|20)\d\d)?\b',
    re.IGNORECASE
)

PURE_NUMBER_PATTERN = re.compile(
    r'(?<!\w)([-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+(?:\.\d+)?)(?!\w)'
)

PROPER_NOUN_PATTERN = re.compile(
    r'\b([A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)*)\b'
)


def _parse_magnitude(value_str: str, magnitude_str: Optional[str]) -> float:
    """Parses a float value and applies magnitude multiplier (e.g. 2.4 and 'B' -> 2.4e9)."""
    clean_val = value_str.replace(',', '')
    base = float(clean_val)
    if magnitude_str:
        mult = MAGNITUDES.get(magnitude_str.lower(), 1.0)
        return base * mult
    return base


def extract_entity_anchors(text: str) -> List[EntityAnchor]:
    """
    Extracts structured factual anchors (currencies, percentages, metrics, dates, proper nouns).
    Returns list of normalized EntityAnchor instances with character spans.
    """
    if not text:
        return []

    anchors: List[EntityAnchor] = []
    claimed_spans: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(s < ce and e > cs for cs, ce in claimed_spans)

    # 1. Currencies
    for match in CURRENCY_PATTERN.finditer(text):
        s, e = match.span()
        if _overlaps(s, e):
            continue
        g1, g2, g3, g4, g5, g6 = match.groups()
        if g1:  # $2.4B
            curr = CURRENCY_SYMBOLS.get(g1, g1)
            val = _parse_magnitude(g2, g3)
        else:   # 2.4 billion dollars
            curr = g6.lower()
            val = _parse_magnitude(g4, g5)
        
        claimed_spans.append((s, e))
        anchors.append(EntityAnchor(
            text=match.group(0).strip(),
            category="currency",
            normalized_value={"currency": curr, "amount": val},
            span=Span(start=s, end=e, text=match.group(0).strip())
        ))

    # 2. Percentages
    for match in PERCENTAGE_PATTERN.finditer(text):
        s, e = match.span()
        if _overlaps(s, e):
            continue
        val = float(match.group(1).replace(',', ''))
        claimed_spans.append((s, e))
        anchors.append(EntityAnchor(
            text=match.group(0).strip(),
            category="percentage",
            normalized_value=val,
            span=Span(start=s, end=e, text=match.group(0).strip())
        ))

    # 3. Metrics and Units
    for match in METRIC_PATTERN.finditer(text):
        s, e = match.span()
        if _overlaps(s, e):
            continue
        val = float(match.group(1).replace(',', ''))
        unit = match.group(2).lower()
        claimed_spans.append((s, e))
        anchors.append(EntityAnchor(
            text=match.group(0).strip(),
            category="metric",
            normalized_value={"value": val, "unit": unit},
            span=Span(start=s, end=e, text=match.group(0).strip())
        ))

    # 4. Dates
    for match in DATE_PATTERN.finditer(text):
        s, e = match.span()
        if _overlaps(s, e):
            continue
        claimed_spans.append((s, e))
        anchors.append(EntityAnchor(
            text=match.group(0).strip(),
            category="date",
            normalized_value=match.group(0).strip().lower(),
            span=Span(start=s, end=e, text=match.group(0).strip())
        ))

    # 5. Pure Numbers (not caught above)
    for match in PURE_NUMBER_PATTERN.finditer(text):
        s, e = match.span()
        if _overlaps(s, e):
            continue
        try:
            val = float(match.group(1).replace(',', ''))
            claimed_spans.append((s, e))
            anchors.append(EntityAnchor(
                text=match.group(0).strip(),
                category="number",
                normalized_value=val,
                span=Span(start=s, end=e, text=match.group(0).strip())
            ))
        except ValueError:
            pass

    # 6. Proper Nouns & Capitalized Named Entities (length > 2, ignore start of sentence if common)
    common_stops = {"The", "A", "An", "This", "That", "These", "Those", "It", "They", "We", "In", "On", "At", "For", "However", "Therefore", "Moreover"}
    for match in PROPER_NOUN_PATTERN.finditer(text):
        s, e = match.span()
        word = match.group(0).strip()
        if _overlaps(s, e) or word in common_stops:
            continue
        claimed_spans.append((s, e))
        anchors.append(EntityAnchor(
            text=word,
            category="proper_noun",
            normalized_value=word.lower(),
            span=Span(start=s, end=e, text=word)
        ))

    return anchors


def verify_entities_against_sources(
    claim_entities: List[EntityAnchor],
    source_entities: List[EntityAnchor],
    raw_sources_text: str
) -> Tuple[List[EntityAnchor], List[Violation]]:
    """
    Validates claim entities against evidence extracted from source documents.
    Detects numerical shifts, metric contradictions, and unauthorized entity insertions.
    """
    updated_entities: List[EntityAnchor] = []
    violations: List[Violation] = []

    # Map sources by category for fast matching
    sources_by_cat: Dict[str, List[EntityAnchor]] = {}
    for se in source_entities:
        sources_by_cat.setdefault(se.category, []).append(se)

    raw_lower = raw_sources_text.lower()

    for ce in claim_entities:
        is_matched = False
        matching_source: Optional[EntityAnchor] = None

        # Check exact string match in raw sources
        if ce.text.lower() in raw_lower:
            is_matched = True
            ce.is_grounded = True
            ce.source_reference = ce.text
            updated_entities.append(ce)
            continue

        # Check normalized value match in same category
        candidates = sources_by_cat.get(ce.category, [])
        for se in candidates:
            if ce.normalized_value == se.normalized_value:
                is_matched = True
                matching_source = se
                break

        if is_matched and matching_source:
            ce.is_grounded = True
            ce.source_reference = matching_source.text
            ce.source_span = matching_source.span
            updated_entities.append(ce)
            continue

        # If not matched, evaluate violation severity
        if ce.category in ("percentage", "currency", "number", "metric"):
            # Numerical mismatch is a critical contradiction
            # Find the closest numerical anchor in sources to explain the discrepancy
            closest_val = None
            if candidates:
                closest_se = min(
                    candidates,
                    key=lambda x: abs((x.normalized_value if isinstance(x.normalized_value, (int, float)) else 0) -
                                      (ce.normalized_value if isinstance(ce.normalized_value, (int, float)) else 0))
                )
                closest_val = closest_se.text

            msg = f"Numerical mismatch: response claims '{ce.text}'"
            if closest_val:
                msg += f", but nearest source evidence indicates '{closest_val}'"
            else:
                msg += " with no numerical backing in sources."

            violations.append(Violation(
                type=ViolationType.NUMERICAL_MISMATCH,
                severity="critical",
                message=msg,
                offending_text=ce.text,
                claim_span=ce.span,
                source_reference=closest_val
            ))
            ce.is_grounded = False
            updated_entities.append(ce)

        elif ce.category == "proper_noun":
            violations.append(Violation(
                type=ViolationType.ENTITY_INSERTION,
                severity="high",
                message=f"Entity insertion: '{ce.text}' does not appear in source documents.",
                offending_text=ce.text,
                claim_span=ce.span
            ))
            ce.is_grounded = False
            updated_entities.append(ce)

        else:
            violations.append(Violation(
                type=ViolationType.UNSUPPORTED_CLAIM,
                severity="medium",
                message=f"Factual anchor '{ce.text}' is unverified in source documents.",
                offending_text=ce.text,
                claim_span=ce.span
            ))
            ce.is_grounded = False
            updated_entities.append(ce)

    return updated_entities, violations
