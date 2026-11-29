"""Core type definitions, enums, and data models for groundanchor."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RiskLevel(str, Enum):
    """Factual risk categorization based on grounding score and violation severity."""
    VERIFIED = "verified"          # Score >= 0.90, zero contradictions
    ACCEPTABLE = "acceptable"      # Score >= 0.75, minor ungrounded fluff
    SUSPICIOUS = "suspicious"      # Score >= 0.50, noticeable unsubstantiated claims
    UNGROUNDED = "ungrounded"      # Score < 0.50, majority fabricated
    CONTRADICTION = "contradiction"# Direct numerical, negation, or entity contradiction detected


class ViolationType(str, Enum):
    """Categorization of factual and semantic integrity violations."""
    NUMERICAL_MISMATCH = "numerical_mismatch"      # Numbers, percentages, amounts altered
    ENTITY_INSERTION = "entity_insertion"          # Named entities/nouns not in source
    POLARITY_INVERSION = "polarity_inversion"      # Negation flip (e.g. not supported -> supported)
    UNSUPPORTED_CLAIM = "unsupported_claim"        # Assertion with no matching source anchor
    HALLUCINATED_SPEC = "hallucinated_spec"        # Fabricated technical units or parameters


@dataclass(frozen=True)
class Span:
    """Character offsets within an original text document or claim."""
    start: int
    end: int
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass
class EntityAnchor:
    """A factual anchor (number, entity, date, currency, metric) extracted from text."""
    text: str
    category: str  # "number", "percentage", "currency", "date", "proper_noun", "metric"
    normalized_value: Any
    span: Span
    is_grounded: bool = False
    source_reference: Optional[str] = None
    source_span: Optional[Span] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "category": self.category,
            "normalized_value": self.normalized_value,
            "span": self.span.to_dict(),
            "is_grounded": self.is_grounded,
            "source_reference": self.source_reference,
            "source_span": self.source_span.to_dict() if self.source_span else None,
        }


@dataclass
class Violation:
    """A specific detected violation of factual grounding."""
    type: ViolationType
    severity: str  # "low", "medium", "high", "critical"
    message: str
    offending_text: str
    claim_span: Optional[Span] = None
    source_reference: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type.value,
            "severity": self.severity,
            "message": self.message,
            "offending_text": self.offending_text,
            "claim_span": self.claim_span.to_dict() if self.claim_span else None,
            "source_reference": self.source_reference,
        }


@dataclass
class Claim:
    """An individual atomic factual claim or proposition parsed from response."""
    id: str
    text: str
    span: Span
    entities: List[EntityAnchor] = field(default_factory=list)
    attribution_score: float = 0.0
    best_source_idx: Optional[int] = None
    best_source_span: Optional[Span] = None
    violations: List[Violation] = field(default_factory=list)
    is_supported: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "span": self.span.to_dict(),
            "entities": [e.to_dict() for e in self.entities],
            "attribution_score": round(self.attribution_score, 4),
            "best_source_idx": self.best_source_idx,
            "best_source_span": self.best_source_span.to_dict() if self.best_source_span else None,
            "violations": [v.to_dict() for v in self.violations],
            "is_supported": self.is_supported,
        }


@dataclass
class VerificationReport:
    """Comprehensive, enterprise-grade factual grounding and hallucination report."""
    is_grounded: bool
    grounding_score: float         # 0.0 to 1.0 composite confidence
    fidelity_score: float          # 0.0 to 1.0 numerical and entity accuracy
    coverage_score: float          # 0.0 to 1.0 percentage of claims backed by evidence
    risk_level: RiskLevel
    total_claims: int
    supported_claims_count: int
    claims: List[Claim] = field(default_factory=list)
    violations: List[Violation] = field(default_factory=list)
    contradictions: List[Violation] = field(default_factory=list)
    latency_ms: float = 0.0
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_grounded": self.is_grounded,
            "grounding_score": round(self.grounding_score, 4),
            "fidelity_score": round(self.fidelity_score, 4),
            "coverage_score": round(self.coverage_score, 4),
            "risk_level": self.risk_level.value,
            "total_claims": self.total_claims,
            "supported_claims_count": self.supported_claims_count,
            "latency_ms": round(self.latency_ms, 2),
            "contradictions": [c.to_dict() for c in self.contradictions],
            "violations": [v.to_dict() for v in self.violations],
            "claims": [c.to_dict() for c in self.claims],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize report to indented JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def sanitized_response(self) -> str:
        """Returns the response text stripped of unsupported and contradictory claims."""
        if not self.claims:
            return self.raw_response
        valid_sentences = [
            claim.text for claim in self.claims
            if claim.is_supported and not any(v.severity == "critical" for v in claim.violations)
        ]
        return " ".join(valid_sentences).strip()

    def redlined_response(self, tag_open: str = "«HALLUCINATED: ", tag_close: str = "»") -> str:
        """Returns response text with hallucinated claims highlighted with custom boundary tags."""
        if not self.claims:
            return self.raw_response
        
        pieces: List[str] = []
        for claim in self.claims:
            if claim.is_supported and not claim.violations:
                pieces.append(claim.text)
            else:
                reasons = ", ".join(set(v.message for v in claim.violations)) or "unsupported claim"
                pieces.append(f"{tag_open}{claim.text} [{reasons}]{tag_close}")
        return " ".join(pieces).strip()
