# PDF Chunker

A standalone CLI tool that splits PDFs into **sentence-aware, overlapping chunks** for RAG pipelines.

Extracted and generalized from the ingestion logic I built for **VeriDoc**, my trustworthy document Q&A system — pulled out as a reusable utility anyone can drop into their own RAG pipeline.

## Why sentence-aware chunking

Naive fixed-character chunking can split a fact mid-sentence, scattering a single idea across two chunks and weakening retrieval. This tool packs whole sentences into a token budget, and carries a configurable overlap of sentences into the next chunk — so facts near a chunk boundary still have context on both sides.

## Usage

```bash
pip install pymupdf

python pdf_chunker.py --input document.pdf --out chunks.jsonl
python pdf_chunker.py --input document.pdf --max-tokens 500 --overlap 0.15
```

Output is JSONL, one chunk per line:
```json
{"page": 3, "chunk_index": 1, "text": "...", "approx_tokens": 312}
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--input` | required | Path to input PDF |
| `--out` | auto | Output JSONL path |
| `--max-tokens` | 400 | Approx. max tokens per chunk |
| `--overlap` | 0.15 | Fraction of trailing sentences carried into the next chunk |

## How it works

1. Extracts raw text per page with PyMuPDF.
2. Splits each page into sentences using a lightweight regex (no heavy NLP dependency).
3. Greedily packs sentences into a chunk until the token budget is hit.
4. Carries the last `overlap` fraction of sentences forward as the start of the next chunk.
5. Writes each chunk with its page number and an approximate token count.

Token counts are estimated at ~4 characters/token (no tokenizer dependency needed) — close enough for chunk-sizing decisions without pulling in `tiktoken` or a model-specific tokenizer.

## Stack
Python · PyMuPDF

---
Built by Sai Rushitha Bhimavarapu — AI Engineer · Dallas, TX
