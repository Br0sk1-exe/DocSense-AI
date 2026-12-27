# DocSense

A document learning assistant. v1 covers retrieval: PDF text extraction,
token-aware chunking, `all-MiniLM-L6-v2` embeddings, ChromaDB storage and
evaluation against NumPy exact search.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Put a PDF at `Data/sample.pdf`, then:

```bash
python main.py              # indexes once, reuses the index afterwards
python main.py --reindex    # rebuild after changing chunking or embedding code
```

The queries and relevance labels in `main.py` belong to one particular sample
PDF. Replace them for your own document. Five queries are only a smoke test.

## Test

```bash
pytest -m "not integration"
pytest -m integration       # needs the real model
```

## Known limitations

- Text PDFs only (no OCR).
- Column detection is a heuristic for one or two columns; tables and complex
  layouts may be read in the wrong order.
- Only numbered headings are detected.
- Chunk-ID relevance labels break when chunking changes.
