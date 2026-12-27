
import warnings
import pymupdf
from pathlib import Path


def extract_text_by_page(pdf_path):

    pdf_path = Path(pdf_path)

    # Validate file path
    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError(f"Path is not a file: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    extracted_pages = []

    try:
        with pymupdf.open(pdf_path) as document:

            if document.is_repaired:
                warnings.warn(
                    "This PDF was damaged. PyMuPDF repaired it "
                    "before processing.",
                    UserWarning
                )

            if document.needs_pass:
                raise ValueError(
                    "This PDF is password-protected. "
                    "Password-protected PDFs are not supported."
                )

            if len(document) == 0:
                raise ValueError("The PDF contains no pages.")

            for page_number, page in enumerate(document, start=1):

                page_dict = page.get_text("dict")

                blocks = []
                page_text_blocks = []

                for block in page_dict["blocks"]:

                    if block.get("type") != 0:
                        continue

                    block_text = "\n".join(
                    "".join(span["text"] for span in line["spans"])
                        for line in block["lines"]
)

                    if not block_text.strip():
                        continue

                    lines = []

                    for line in block["lines"]:

                        spans = [
                            {
                                "text": span["text"],
                                "font": span["font"],
                                "size": span["size"],
                                "flags": span["flags"],
                                "bbox": tuple(span["bbox"])
                            }
                            for span in line["spans"]
                        ]

                        lines.append({
                            "text": "".join(
                                span["text"] for span in line["spans"]
                            ),
                            "bbox": tuple(line["bbox"]),
                            "spans": spans
                        })

                    blocks.append({
                        "text": block_text,
                        "bbox": tuple(block["bbox"]),
                        "lines": lines
                    })

                    page_text_blocks.append(block_text)

                text = page.get_text()

                page_data = {
                    "page_number": page_number,
                    "text": text,
                    "has_text": bool(text.strip()),
                    "height": page.rect.height,
                    "blocks": blocks
                }

                extracted_pages.append(page_data)

    except pymupdf.FileDataError as error:
        raise ValueError(
            "The PDF is invalid or corrupted."
        ) from error

    if not any(page["text"].strip() for page in extracted_pages):
        raise ValueError(
            "No extractable text found. "
            "The PDF may be scanned or empty."
        )

    return extracted_pages
