
from App.Chunker import (
    chunk_pages,
    extract_paragraphs_with_pages,
    split_long_paragraph,
    get_overlap_with_pages,
    create_chunks,
    get_page_blocks,
    detect_column_split,
    clean_paragraph,
    get_heading_level,
    group_by_sections,
    remove_repeated_blocks,
)


# Helper: create page data matching the updated PDF loader
def make_page(page_number, text=""):
    blocks = []

    if text.strip():
        blocks.append({
            "text": text,
            "bbox": (50, 50, 500, 100)
        })

    return {
        "page_number": page_number,
        "text": text,
        "has_text": bool(text.strip()),
        "blocks": blocks
    }


# 1. Merge incomplete paragraphs across consecutive pages
def test_merge_paragraph_across_pages():
    pages = [
        make_page(1, "Neural networks consist of interconnected"),
        make_page(2, "neurons that process information.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 1
    assert "interconnected neurons" in result[0]["text"]
    assert result[0]["source_pages"] == [1, 2]


# 2. Don't merge complete sentences
def test_dont_merge_complete_sentences():
    pages = [
        make_page(1, "Neural networks process information."),
        make_page(2, "They are used in AI.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 3. Don't merge across a blank page
def test_dont_merge_across_blank_page():
    pages = [
        make_page(1, "Neural networks consist of interconnected"),
        make_page(2),
        make_page(3, "neurons that process information.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 4. Don't merge a paragraph with a heading
def test_dont_merge_heading():
    pages = [
        make_page(1, "Neural networks are powerful models"),
        make_page(2, "2. Deep Learning")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 5. Don't merge content after a heading with that heading
def test_dont_merge_after_heading():
    pages = [
        make_page(1, "1. Introduction"),
        make_page(2, "This chapter introduces neural networks.")
    ]

    result = extract_paragraphs_with_pages(pages)

    assert len(result) == 2


# 6. Short paragraphs should remain intact
def test_short_paragraph_not_split():
    paragraph = {
        "text": "Neural networks learn patterns from data.",
        "source_pages": [1]
    }

    result = split_long_paragraph(paragraph, max_words=200)

    assert len(result) == 1
    assert result[0]["text"] == paragraph["text"]


# 7. Long paragraphs should be split
def test_long_paragraph_split():
    sentence = "Neural networks learn patterns from data. "

    paragraph = {
        "text": sentence * 50,
        "source_pages": [1, 2]
    }

    result = split_long_paragraph(paragraph, max_words=100)

    assert len(result) > 1

    for piece in result:
        assert len(piece["text"].split()) <= 100


# 8. Overlap should preserve text and page provenance
def test_get_overlap():
    parts = [
        {
            "text": " ".join(f"word{i}" for i in range(20)),
            "source_pages": [1]
        },
        {
            "text": " ".join(f"next{i}" for i in range(20)),
            "source_pages": [2]
        }
    ]

    overlap_text, overlap_pages = get_overlap_with_pages(parts, 30)

    expected = (
        " ".join(f"word{i}" for i in range(10, 20))
        + " "
        + " ".join(f"next{i}" for i in range(20))
    )

    assert overlap_text == expected
    assert overlap_pages == {1, 2}


# 9. Chunks should not cross section boundaries
def test_chunks_do_not_cross_sections():
    sections = [
        {
            "section": "Introduction",
            "paragraphs": [
                {
                    "text": "Introduction content.",
                    "source_pages": [1]
                }
            ]
        },
        {
            "section": "Conclusion",
            "paragraphs": [
                {
                    "text": "Conclusion content.",
                    "source_pages": [2]
                }
            ]
        }
    ]

    chunks = create_chunks(sections)

    assert len(chunks) == 2
    assert chunks[0]["section"] == "Introduction"
    assert chunks[1]["section"] == "Conclusion"


# 10. Consecutive chunks should share the configured overlap
def test_chunk_overlap():
    sections = [{
        "section": "Introduction",
        "paragraphs": [
            {
                "text": " ".join(f"word{i}" for i in range(150)),
                "source_pages": [1]
            },
            {
                "text": " ".join(f"next{i}" for i in range(150)),
                "source_pages": [2]
            }
        ]
    }]

    chunks = create_chunks(sections)

    assert len(chunks) == 2

    assert (
        chunks[1]["text"].split()[:30]
        == chunks[0]["text"].split()[-30:]
    )

    assert chunks[0]["source_pages"] == [1]
    assert chunks[1]["source_pages"] == [1, 2]

def test_numbered_list_items_are_preserved_as_content():
    pages = [
        {
            "page_number": 1,
            "has_text": True,
            "blocks": [
                {
                    "text": "1. What is Machine Learning?",
                    "bbox": (0, 0, 200, 20),
                    "lines": [{
                        "text": "1. What is Machine Learning?",
                        "bbox": (0, 0, 200, 20),
                        "spans": [{
                            "text": "1. What is Machine Learning?",
                            "font": "Helvetica",
                            "size": 10,
                            "flags": 0,
                            "bbox": (0, 0, 200, 20)
                        }]
                    }]
                },
                {
                    "text": "1 Supervised: labelled data; learns to predict.",
                    "bbox": (0, 30, 300, 50),
                    "lines": [{
                        "text": "1 Supervised: labelled data; learns to predict.",
                        "bbox": (0, 30, 300, 50),
                        "spans": [{
                            "text": "1 Supervised: labelled data; learns to predict.",
                            "font": "Helvetica",
                            "size": 10,
                            "flags": 0,
                            "bbox": (0, 30, 300, 50)
                        }]
                    }]
                }
            ]
        }
    ]

    chunks = chunk_pages(pages)
    all_text = " ".join(chunk["text"] for chunk in chunks)

    assert "1 Supervised: labelled data; learns to predict." in all_text

# Helper: create synthetic PDF layout blocks
def make_layout_block(text, x0, y0, x1, y1):
    return {
        "text": text,
        "bbox": (x0, y0, x1, y1)
    }


# 12. Single-column pages should remain top-to-bottom
def test_single_column_reading_order():
    blocks = [
        make_layout_block("Third paragraph", 50, 200, 450, 230),
        make_layout_block("First paragraph", 50, 50, 450, 80),
        make_layout_block("Second paragraph", 50, 120, 450, 150),
    ]

    page = {"blocks": blocks}

    result = get_page_blocks(page)

    assert [b["text"] for b in result] == [
        "First paragraph",
        "Second paragraph",
        "Third paragraph",
    ]


# 13. Two-column pages should read the complete left column first
def test_two_column_reading_order():
    blocks = [
        make_layout_block("Right paragraph 2", 550, 150, 950, 180),
        make_layout_block("Left paragraph 2", 50, 150, 450, 180),
        make_layout_block("Right paragraph 1", 550, 50, 950, 80),
        make_layout_block("Left paragraph 1", 50, 50, 450, 80),
    ]

    page = {"blocks": blocks}

    result = get_page_blocks(page)

    assert detect_column_split(blocks) is not None

    assert [b["text"] for b in result] == [
        "Left paragraph 1",
        "Left paragraph 2",
        "Right paragraph 1",
        "Right paragraph 2",
    ]


# 14. Full-width heading should separate reading bands
def test_full_width_heading_reading_order():
    blocks = [
        make_layout_block("Left upper 1", 50, 30, 450, 60),
        make_layout_block("Right upper 1", 550, 30, 950, 60),
        make_layout_block("Left upper 2", 50, 70, 450, 90),
        make_layout_block("Right upper 2", 550, 70, 950, 90),

        make_layout_block("Full-width heading", 50, 110, 950, 140),

        make_layout_block("Left lower 1", 50, 160, 450, 190),
        make_layout_block("Right lower 1", 550, 160, 950, 190),
        make_layout_block("Left lower 2", 50, 200, 450, 230),
        make_layout_block("Right lower 2", 550, 200, 950, 230),
    ]

    page = {"blocks": blocks}

    result = get_page_blocks(page)

    assert [b["text"] for b in result] == [
        "Left upper 1",
        "Left upper 2",
        "Right upper 1",
        "Right upper 2",
        "Full-width heading",
        "Left lower 1",
        "Left lower 2",
        "Right lower 1",
        "Right lower 2",
    ]


# 15. Overlapping columns should trigger safe fallback
def test_unreliable_gutter_uses_single_column_fallback():
    blocks = [
        make_layout_block("Lower left", 50, 150, 500, 180),
        make_layout_block("Upper right", 480, 50, 950, 80),
        make_layout_block("Upper left", 50, 50, 500, 80),
        make_layout_block("Lower right", 480, 150, 950, 180),
    ]

    page = {"blocks": blocks}

    assert detect_column_split(blocks) is None

    result = get_page_blocks(page)

    assert [b["text"] for b in result] == [
        "Upper left",
        "Upper right",
        "Lower left",
        "Lower right",
    ]


def _block(text, x0, y0, x1, y1):
    return {"text": text, "bbox": (x0, y0, x1, y1)}


def test_narrow_gutter_with_full_width_title():
    blocks = [
        _block("L1", 50, 100, 290, 140), _block("R1", 310, 100, 550, 140),
        _block("L2", 50, 200, 290, 240), _block("R2", 310, 200, 550, 240),
        _block("TITLE", 50, 40, 550, 60),
    ]

    result = get_page_blocks({"blocks": blocks})

    assert [b["text"] for b in result] == ["TITLE", "L1", "L2", "R1", "R2"]


def test_removes_numbered_margin_headers_but_keeps_body_headings():
    pages = [
        {
            "page_number": n,
            "has_text": True,
            "height": 800,
            "blocks": [
                _block(f"ML Notes | {n}", 50, 10, 500, 30),
                _block(f"Example {n}", 50, 200, 500, 220),
                _block(str(n), 280, 770, 300, 790),
            ],
        }
        for n in (1, 2, 3)
    ]

    cleaned = remove_repeated_blocks(pages)

    assert [[b["text"] for b in p["blocks"]] for p in cleaned] == [
        ["Example 1"], ["Example 2"], ["Example 3"]
    ]


def test_heading_without_body_is_kept():
    paragraphs = [
        {"text": "1 Intro", "heading_level": 1, "source_pages": [1]},
        {"text": "Body.", "heading_level": None, "source_pages": [1]},
        {"text": "2 Key Takeaway", "heading_level": 1, "source_pages": [1]},
    ]

    chunks = create_chunks(group_by_sections(paragraphs))

    assert chunks[-1]["text"] == "2 Key Takeaway"


def test_one_bold_word_is_not_a_heading():
    spans = [
        {"text": "2. Press ", "flags": 0, "size": 11},
        {"text": "OK", "flags": 16, "size": 11},
    ]

    assert get_heading_level("2. Press OK", spans, 11) is None


def test_compound_word_keeps_hyphen():
    assert clean_paragraph("state-of-\nthe-art") == "state-of-the-art"
    assert clean_paragraph("infor-\nmation") == "information"
