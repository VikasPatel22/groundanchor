"""Tests for sentence segmentation and character span tracking."""

from groundanchor.segmentation import chunk_source_documents, extract_spans


def test_extract_spans_basic():
    text = "EdgeMind is an AI engine. It generates high fidelity images! Does it support CUDA? Yes."
    spans = extract_spans(text)
    assert len(spans) == 4
    assert spans[0].text == "EdgeMind is an AI engine."
    assert spans[1].text == "It generates high fidelity images!"
    assert spans[2].text == "Does it support CUDA?"
    assert spans[3].text == "Yes."


def test_extract_spans_preserves_decimals_and_abbreviations():
    text = "Revenue grew by 3.14% in Q3. Dr. Smith at Acme Inc. announced the 2.5x growth."
    spans = extract_spans(text)
    assert len(spans) == 2
    assert "3.14%" in spans[0].text
    assert "Acme Inc." in spans[1].text


def test_extract_spans_exact_character_offsets():
    text = "First claim. Second proposition."
    spans = extract_spans(text)
    for s in spans:
        assert text[s.start:s.end] == s.text


def test_chunk_source_documents():
    doc1 = "Paragraph 1 about system specs.\n\nParagraph 2 about memory."
    doc2 = "Third document text."
    chunks = chunk_source_documents([doc1, doc2])
    assert len(chunks) > 0
    # doc_idx should be 0 for first doc, 1 for second
    doc_indices = {doc_idx for doc_idx, _ in chunks}
    assert 0 in doc_indices
    assert 1 in doc_indices
