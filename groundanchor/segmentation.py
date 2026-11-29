"""High-precision text segmentation and character span tracking."""

from __future__ import annotations

import re
from typing import List, Tuple
from groundanchor.types import Span


# Common abbreviations that should not trigger sentence breaks
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "fig", "al",
    "inc", "corp", "co", "ltd", "dept", "univ", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "oct", "nov", "dec", "approx", "est", "min",
    "max", "avg", "no", "nos", "vol", "vols", "rev", "ed", "pp", "sec", "secs"
}

# Regex to detect sentence boundaries while preserving spans
PUNCT_SPLIT = re.compile(r'([.?!]+(?:\s+|$))')


def extract_spans(text: str) -> List[Span]:
    """
    Extracts individual sentences/propositions from text with exact character spans.
    Preserves true text offsets and prevents splitting on decimals, urls, or abbreviations.
    """
    if not text or not text.strip():
        return []

    spans: List[Span] = []
    length = len(text)
    idx = 0

    while idx < length:
        # Skip leading whitespace
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break

        start = idx
        sentence_end = length

        # Look for the next sentence boundary
        while idx < length:
            char = text[idx]
            if char in ".?!":
                # Check for decimal numbers (e.g., 3.14)
                if char == "." and idx > 0 and idx + 1 < length and text[idx - 1].isdigit() and text[idx + 1].isdigit():
                    idx += 1
                    continue

                # Check for abbreviations (e.g. Inc. or U.S. or e.g.)
                preceding_word_match = re.search(r'\b([a-zA-Z]{1,6})$', text[start:idx])
                if preceding_word_match:
                    word = preceding_word_match.group(1).lower()
                    if word in ABBREVIATIONS or len(word) == 1:
                        idx += 1
                        continue

                # Check for ellipsis or multiple punctuation marks
                while idx + 1 < length and text[idx + 1] in ".?!":
                    idx += 1

                # If followed by space, newline, or end of text, it's a candidate boundary
                if idx + 1 >= length or text[idx + 1].isspace():
                    sentence_end = idx + 1
                    idx += 1
                    break

            elif char == '\n':
                # Double newline indicates a paragraph break
                if idx + 1 < length and text[idx + 1] == '\n':
                    sentence_end = idx
                    idx += 2
                    break
                # Single newline with a bullet point starts a new span
                if idx + 1 < length and text[idx + 1] in "-*•>0123456789":
                    sentence_end = idx
                    idx += 1
                    break

            idx += 1

        span_text = text[start:sentence_end].strip()
        if span_text:
            # Adjust start and end to strictly match stripped bounds
            leading_ws = len(text[start:sentence_end]) - len(text[start:sentence_end].lstrip())
            trailing_ws = len(text[start:sentence_end]) - len(text[start:sentence_end].rstrip())
            exact_start = start + leading_ws
            exact_end = sentence_end - trailing_ws
            spans.append(Span(start=exact_start, end=exact_end, text=text[exact_start:exact_end]))

    return spans


def chunk_source_documents(sources: List[str]) -> List[Tuple[int, Span]]:
    """
    Deconstructs source documents into paragraph-level and sentence-level evidence chunks.
    Returns list of (source_index, Span) objects for granular citation tracking.
    """
    chunks: List[Tuple[int, Span]] = []
    
    for doc_idx, doc_text in enumerate(sources):
        if not doc_text or not doc_text.strip():
            continue
            
        # Extract paragraph spans
        raw_paragraphs = re.split(r'(\n\s*\n)', doc_text)
        current_offset = 0
        
        for part in raw_paragraphs:
            stripped = part.strip()
            if stripped and not part.isspace():
                p_start = doc_text.find(stripped, current_offset)
                p_end = p_start + len(stripped)
                chunks.append((doc_idx, Span(start=p_start, end=p_end, text=stripped)))
                
                # Also index individual sentences within paragraph for fine-grained matching
                sub_spans = extract_spans(stripped)
                for s in sub_spans:
                    chunks.append((
                        doc_idx,
                        Span(start=p_start + s.start, end=p_start + s.end, text=s.text)
                    ))
            current_offset += len(part)

    return chunks
