"""
pdf_chunker.py

A standalone CLI tool that splits PDFs into sentence-aware, overlapping
chunks suitable for RAG pipelines — extracted and generalized from the
ingestion logic I built for VeriDoc (my trustworthy document-Q&A system).

Why sentence-aware chunking matters:
    Naive fixed-character chunking can split a fact mid-sentence, scattering
    a single idea across two chunks and weakening retrieval. This tool
    chunks on sentence boundaries, with a configurable token budget and
    overlap so facts near chunk edges aren't lost.

Usage:
    python pdf_chunker.py --input doc.pdf --out chunks.jsonl
    python pdf_chunker.py --input doc.pdf --max-tokens 500 --overlap 0.15
"""
import argparse
import json
import re
import sys

import fitz  # PyMuPDF


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def extract_pages(pdf_path: str) -> list[dict]:
    """Extract raw text per page from a PDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": i, "text": text})
    doc.close()
    return pages


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on abbreviations naively."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = SENTENCE_SPLIT.split(text)
    return [s.strip() for s in sentences if s.strip()]


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token for English) — no tokenizer dependency."""
    return max(1, len(text) // 4)


def chunk_page(page_text: str, page_num: int, max_tokens: int, overlap_ratio: float) -> list[dict]:
    """
    Greedily pack sentences into chunks up to max_tokens, carrying the last
    `overlap_ratio` fraction of sentences forward into the next chunk so
    facts near a boundary still have context on both sides.
    """
    sentences = split_sentences(page_text)
    if not sentences:
        return []

    chunks = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        s_tokens = estimate_tokens(sentence)
        if current and current_tokens + s_tokens > max_tokens:
            chunks.append(" ".join(current))
            overlap_count = max(1, int(len(current) * overlap_ratio))
            current = current[-overlap_count:]
            current_tokens = sum(estimate_tokens(s) for s in current)
        current.append(sentence)
        current_tokens += s_tokens

    if current:
        chunks.append(" ".join(current))

    return [
        {"page": page_num, "chunk_index": i, "text": c, "approx_tokens": estimate_tokens(c)}
        for i, c in enumerate(chunks)
    ]


def chunk_pdf(pdf_path: str, max_tokens: int = 400, overlap: float = 0.15) -> list[dict]:
    pages = extract_pages(pdf_path)
    all_chunks = []
    for page in pages:
        all_chunks.extend(chunk_page(page["text"], page["page"], max_tokens, overlap))
    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Sentence-aware PDF chunker for RAG pipelines.")
    parser.add_argument("--input", required=True, help="Path to input PDF")
    parser.add_argument("--out", default=None, help="Output JSONL path (default: <input>_chunks.jsonl)")
    parser.add_argument("--max-tokens", type=int, default=400, help="Max approx. tokens per chunk")
    parser.add_argument("--overlap", type=float, default=0.15, help="Fraction of sentences to overlap between chunks")
    args = parser.parse_args()

    chunks = chunk_pdf(args.input, max_tokens=args.max_tokens, overlap=args.overlap)
    out_path = args.out or args.input.rsplit(".", 1)[0] + "_chunks.jsonl"

    with open(out_path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")

    total_tokens = sum(c["approx_tokens"] for c in chunks)
    print(f"Pages processed, {len(chunks)} chunks written to {out_path}")
    print(f"Approx. total tokens: {total_tokens} | avg per chunk: {total_tokens // max(1,len(chunks))}")


if __name__ == "__main__":
    sys.exit(main())
