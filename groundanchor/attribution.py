"""Lexical and semantic attribution alignment between claims and source evidence."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple
from groundanchor.types import Span


STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "let's", "me", "more", "most", "my", "myself", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "would", "you", "your", "yours", "yourself", "yourselves"
}


def tokenize(text: str, lower: bool = True) -> List[str]:
    """Tokenizes text into words/alphanumerics."""
    target = text.lower() if lower else text
    return re.findall(r"\b[a-zA-Z0-9_-]+\b", target)


def content_tokens(text: str) -> List[str]:
    """Tokenizes text filtering out non-informative English stopwords."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def compute_bm25_score(
    query_tokens: List[str],
    doc_tokens: List[str],
    avg_doc_len: float,
    idf_map: Dict[str, float],
    k1: float = 1.5,
    b: float = 0.75
) -> float:
    """Calculates Okapi BM25 relevance score between query and document tokens."""
    if not query_tokens or not doc_tokens:
        return 0.0

    doc_len = len(doc_tokens)
    doc_freqs = Counter(doc_tokens)
    score = 0.0

    for token in query_tokens:
        if token not in doc_freqs:
            continue
        tf = doc_freqs[token]
        idf = idf_map.get(token, 1.0)
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * (doc_len / (avg_doc_len or 1.0)))
        score += idf * (numerator / denominator)

    return score


def compute_longest_common_subsequence(tokens_a: List[str], tokens_b: List[str]) -> int:
    """Computes length of longest common subsequence between two token lists."""
    m, n = len(tokens_a), len(tokens_b)
    if m == 0 or n == 0:
        return 0

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if tokens_a[i] == tokens_b[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])
    return dp[m][n]


class AttributionIndex:
    """
    Lightweight, high-performance in-memory inverted index for source evidence chunks.
    Provides sub-millisecond lexical attribution and evidence retrieval.
    """

    def __init__(self, source_chunks: List[Tuple[int, Span]]) -> None:
        self.chunks = source_chunks
        self.doc_tokens: List[List[str]] = [content_tokens(span.text) for _, span in source_chunks]
        self.raw_tokens: List[List[str]] = [tokenize(span.text) for _, span in source_chunks]
        
        # Calculate corpus statistics for BM25
        total_docs = max(len(self.chunks), 1)
        self.avg_doc_len = sum(len(dt) for dt in self.doc_tokens) / total_docs
        
        # Inverted index & Document Frequency
        df: Counter[str] = Counter()
        for dt in self.doc_tokens:
            for token in set(dt):
                df[token] += 1
                
        # Inverse Document Frequency mapping
        self.idf_map: Dict[str, float] = {
            t: math.log(1.0 + (total_docs - count + 0.5) / (count + 0.5))
            for t, count in df.items()
        }

    def attribute_claim(self, claim_text: str) -> Tuple[float, Optional[int], Optional[Span]]:
        """
        Calculates attribution coverage for a claim and identifies the best supporting evidence chunk.
        Returns: (attribution_score [0.0 - 1.0], best_source_idx, best_source_span)
        """
        c_tokens = content_tokens(claim_text)
        if not c_tokens:
            # Fluff/conversational sentence with no content tokens
            return 1.0, None, None

        raw_c_tokens = tokenize(claim_text)
        best_score = 0.0
        best_idx: Optional[int] = None
        best_span: Optional[Span] = None

        claim_set = set(c_tokens)
        total_c = len(claim_set)

        for i, (doc_idx, span) in enumerate(self.chunks):
            doc_set = set(self.doc_tokens[i])
            if not doc_set:
                continue

            # 1. Lexical overlap ratio of content tokens
            intersection = claim_set.intersection(doc_set)
            overlap_ratio = len(intersection) / total_c

            # 2. Subsequence ratio (consecutive semantic flow)
            lcs_len = compute_longest_common_subsequence(raw_c_tokens, self.raw_tokens[i])
            lcs_ratio = lcs_len / max(len(raw_c_tokens), 1)

            # 3. BM25 score normalized
            bm25 = compute_bm25_score(c_tokens, self.doc_tokens[i], self.avg_doc_len, self.idf_map)
            norm_bm25 = min(bm25 / (len(c_tokens) * 2.5 or 1.0), 1.0)

            # Composite alignment score
            composite = (0.50 * overlap_ratio) + (0.30 * lcs_ratio) + (0.20 * norm_bm25)

            if composite > best_score:
                best_score = composite
                best_idx = doc_idx
                best_span = span

        # Clamp between 0.0 and 1.0
        final_score = min(max(best_score, 0.0), 1.0)
        return final_score, best_idx, best_span
