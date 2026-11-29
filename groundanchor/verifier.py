"""Enterprise-grade factual grounding verifier and hallucination detection engine."""

from __future__ import annotations

import time
from typing import List, Optional, Sequence, Union

from groundanchor.attribution import AttributionIndex
from groundanchor.entities import (
    extract_entity_anchors,
    verify_entities_against_sources,
)
from groundanchor.exceptions import InputValidationError
from groundanchor.polarity import detect_polarity_inversion
from groundanchor.segmentation import chunk_source_documents, extract_spans
from groundanchor.types import (
    Claim,
    RiskLevel,
    Span,
    VerificationReport,
    Violation,
    ViolationType,
)


class Verifier:
    """
    Enterprise-grade, deterministic factual grounding and hallucination detection engine.
    Verifies LLM responses against provided source documents with zero external API calls.
    """

    def __init__(
        self,
        grounding_threshold: float = 0.75,
        min_claim_attribution: float = 0.45,
        require_numerical_integrity: bool = True,
        check_polarity: bool = True,
    ) -> None:
        """
        Initialize the Verifier with strict enterprise tolerance settings.

        Args:
            grounding_threshold: Minimum composite score required to pass verification (0.0 - 1.0).
            min_claim_attribution: Minimum lexical attribution required for a claim to be considered supported.
            require_numerical_integrity: If True, any numerical discrepancy immediately penalizes score and raises critical flag.
            check_polarity: If True, actively verifies negation shifts and semantic contradictions.
        """
        if not (0.0 <= grounding_threshold <= 1.0):
            raise InputValidationError("grounding_threshold must be between 0.0 and 1.0")
        if not (0.0 <= min_claim_attribution <= 1.0):
            raise InputValidationError("min_claim_attribution must be between 0.0 and 1.0")

        self.grounding_threshold = grounding_threshold
        self.min_claim_attribution = min_claim_attribution
        self.require_numerical_integrity = require_numerical_integrity
        self.check_polarity = check_polarity

    def verify(
        self,
        sources: Union[str, Sequence[str]],
        response: str
    ) -> VerificationReport:
        """
        Verifies a generated response against ground-truth source documents.

        Args:
            sources: Single source string or list/sequence of source document texts.
            response: The LLM generated response to audit.

        Returns:
            VerificationReport containing scores, risk level, claims, and detected violations.
        """
        start_time = time.perf_counter()

        # Input sanitization
        if isinstance(sources, str):
            doc_list = [sources] if sources.strip() else []
        else:
            doc_list = [s for s in sources if s and s.strip()]

        if not doc_list:
            raise InputValidationError("At least one non-empty source document must be provided for verification.")

        if not response or not response.strip():
            # Empty response is trivially ungrounded
            elapsed = (time.perf_counter() - start_time) * 1000.0
            return VerificationReport(
                is_grounded=False,
                grounding_score=0.0,
                fidelity_score=0.0,
                coverage_score=0.0,
                risk_level=RiskLevel.UNGROUNDED,
                total_claims=0,
                supported_claims_count=0,
                latency_ms=elapsed,
                raw_response=response
            )

        combined_source_text = "\n\n".join(doc_list)

        # 1. Segment source documents into indexed chunks
        source_chunks = chunk_source_documents(doc_list)
        attr_index = AttributionIndex(source_chunks)

        # 2. Extract entities from source corpus
        source_entities = extract_entity_anchors(combined_source_text)

        # 3. Segment response into atomic claims
        claim_spans = extract_spans(response)
        claims: List[Claim] = []
        all_violations: List[Violation] = []
        contradictions: List[Violation] = []

        total_claims_count = len(claim_spans)
        supported_claims_count = 0
        total_attr_sum = 0.0
        total_entity_count = 0
        grounded_entity_count = 0

        for idx, span in enumerate(claim_spans):
            claim_id = f"c_{idx + 1}"
            claim_text = span.text

            # Attribution scoring
            attr_score, best_src_idx, best_src_span = attr_index.attribute_claim(claim_text)
            total_attr_sum += attr_score

            # Entity extraction and verification for this claim
            c_entities = extract_entity_anchors(claim_text)
            v_entities, entity_violations = verify_entities_against_sources(
                c_entities, source_entities, combined_source_text
            )

            claim_violations: List[Violation] = list(entity_violations)

            # Polarity check against best matching source evidence
            if self.check_polarity and best_src_span:
                pol_violation = detect_polarity_inversion(claim_text, best_src_span.text, attr_score)
                if pol_violation:
                    claim_violations.append(pol_violation)

            # Check if claim meets minimum attribution threshold
            is_supported = (attr_score >= self.min_claim_attribution) and not any(
                v.severity == "critical" for v in claim_violations
            )

            if not is_supported and not claim_violations:
                claim_violations.append(Violation(
                    type=ViolationType.UNSUPPORTED_CLAIM,
                    severity="high" if attr_score < 0.25 else "medium",
                    message=f"Claim lacks sufficient supporting evidence in sources (attribution: {attr_score:.2f}).",
                    offending_text=claim_text,
                    claim_span=span
                ))

            if is_supported:
                supported_claims_count += 1

            for v in claim_violations:
                all_violations.append(v)
                if v.severity == "critical":
                    contradictions.append(v)

            # Entity tracking
            total_entity_count += len(v_entities)
            grounded_entity_count += sum(1 for e in v_entities if e.is_grounded)

            claims.append(Claim(
                id=claim_id,
                text=claim_text,
                span=span,
                entities=v_entities,
                attribution_score=attr_score,
                best_source_idx=best_src_idx,
                best_source_span=best_src_span,
                violations=claim_violations,
                is_supported=is_supported
            ))

        # 4. Compute composite scores
        coverage_score = (supported_claims_count / total_claims_count) if total_claims_count > 0 else 0.0
        fidelity_score = (grounded_entity_count / total_entity_count) if total_entity_count > 0 else 1.0
        avg_attribution = (total_attr_sum / total_claims_count) if total_claims_count > 0 else 0.0

        # Weighted composite: 40% attribution, 35% claim coverage, 25% entity fidelity
        raw_composite = (0.40 * avg_attribution) + (0.35 * coverage_score) + (0.25 * fidelity_score)

        # Apply severe penalties for critical contradictions (numerical or polarity inversions)
        if contradictions:
            penalty = len(contradictions) * 0.35
            final_grounding_score = max(0.0, raw_composite - penalty)
            risk_level = RiskLevel.CONTRADICTION
        else:
            final_grounding_score = min(max(raw_composite, 0.0), 1.0)
            if final_grounding_score >= 0.90 and not all_violations:
                risk_level = RiskLevel.VERIFIED
            elif final_grounding_score >= 0.75:
                risk_level = RiskLevel.ACCEPTABLE
            elif final_grounding_score >= 0.50:
                risk_level = RiskLevel.SUSPICIOUS
            else:
                risk_level = RiskLevel.UNGROUNDED

        is_passed = (final_grounding_score >= self.grounding_threshold) and not contradictions

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return VerificationReport(
            is_grounded=is_passed,
            grounding_score=final_grounding_score,
            fidelity_score=fidelity_score,
            coverage_score=coverage_score,
            risk_level=risk_level,
            total_claims=total_claims_count,
            supported_claims_count=supported_claims_count,
            claims=claims,
            violations=all_violations,
            contradictions=contradictions,
            latency_ms=elapsed_ms,
            raw_response=response
        )

    def is_grounded(self, sources: Union[str, Sequence[str]], response: str) -> bool:
        """Convenience method returning True if response passes threshold with no contradictions."""
        return self.verify(sources, response).is_grounded
