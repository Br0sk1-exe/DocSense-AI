
import re
from collections import Counter
from math import ceil
from statistics import median


MAX_HEADING_WORDS = 12

HEADING_PATTERN = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-Z].*)$"
)


# --------------------------------------------------
# BASIC HELPERS
# --------------------------------------------------

def normalize_text(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def count_words(text):
    return len(text.split())


def clean_paragraph(text):
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def get_heading_level(text, spans=None, body_font_size=None):

    text = text.strip()

    if not text or "\n" in text:
        return None

    if count_words(text) > MAX_HEADING_WORDS:
        return None

    if text[-1] in ".,;:":
        return None

    match = HEADING_PATTERN.match(text)

    if not match:
        return None

    if spans is None:
        return match.group(1).count(".") + 1

    is_bold = any(
        span["flags"] & 16
        for span in spans
    )

    is_larger = (
        body_font_size is not None
        and any(
            span["size"] >= body_font_size * 1.15
            for span in spans
        )
    )

    if not (is_bold or is_larger):
        return None

    return match.group(1).count(".") + 1


def get_body_font_size(blocks):

    sizes = [
        span["size"]
        for block in blocks
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span["text"].strip()
    ]

    return median(sizes) if sizes else None


# --------------------------------------------------
# BLOCK EXTRACTION AND READING ORDER
# --------------------------------------------------

def detect_column_split(blocks):
    """
    Detect a consistent vertical gutter between two columns.

    Conservative heuristic:
    - Requires at least two blocks per column.
    - Requires a meaningful horizontal gap.
    - Rejects splits that leave very uneven column populations.

    Returns the x-coordinate of the split, or None.
    """

    valid_blocks = [
        block for block in blocks
        if len(block.get("bbox", [])) >= 4
    ]

    if len(valid_blocks) < 4:
        return None

    min_x = min(block["bbox"][0] for block in valid_blocks)
    max_x = max(block["bbox"][2] for block in valid_blocks)

    content_width = max_x - min_x

    if content_width <= 0:
        return None

    sorted_blocks = sorted(
        valid_blocks,
        key=lambda block: block["bbox"][0]
    )

    candidates = []

    for i in range(len(sorted_blocks) - 1):

        left_edge = sorted_blocks[i]["bbox"][2]
        right_edge = sorted_blocks[i + 1]["bbox"][0]

        gap = right_edge - left_edge

        if gap < content_width * 0.10:
            continue

        split_x = (left_edge + right_edge) / 2

        left_blocks = [
            block for block in valid_blocks
            if block["bbox"][2] <= split_x
        ]

        right_blocks = [
            block for block in valid_blocks
            if block["bbox"][0] >= split_x
        ]

        if len(left_blocks) < 2 or len(right_blocks) < 2:
            continue

        smaller_count = min(len(left_blocks), len(right_blocks))
        larger_count = max(len(left_blocks), len(right_blocks))

        if smaller_count / larger_count < 0.4:
            continue

        # Ensure the columns are spatially separated.
        left_max = max(block["bbox"][2] for block in left_blocks)
        right_min = min(block["bbox"][0] for block in right_blocks)

        if right_min <= left_max:
            continue

        candidates.append({
            "split_x": split_x,
            "gap": gap
        })

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda candidate: candidate["gap"]
    )["split_x"]


def get_page_blocks(page):
    """
    Return text blocks in reading order.

    Single-column:
        Top-to-bottom, then left-to-right.

    Two-column:
        Left column top-to-bottom,
        followed by right column top-to-bottom.

    Full-width blocks:
        Kept in approximate vertical position.
    """

    blocks = [
        block for block in page.get("blocks", [])
        if len(block.get("bbox", [])) >= 4
    ]

    if not blocks:
        return []

    split_x = detect_column_split(blocks)

    if split_x is None:
        return sorted(
            blocks,
            key=lambda block: (
                block["bbox"][1],
                block["bbox"][0]
            )
        )

    left_blocks = []
    right_blocks = []
    full_width_blocks = []

    for block in blocks:

        x0, y0, x1, y1 = block["bbox"]

        if x1 <= split_x:
            left_blocks.append(block)

        elif x0 >= split_x:
            right_blocks.append(block)

        else:
            full_width_blocks.append(block)

    def vertical_sort(items):
        return sorted(
            items,
            key=lambda block: (
                block["bbox"][1],
                block["bbox"][0]
            )
        )

    left_blocks = vertical_sort(left_blocks)
    right_blocks = vertical_sort(right_blocks)
    full_width_blocks = vertical_sort(full_width_blocks)

    # A full-width block is treated as a boundary between
    # reading bands. This is a conservative approximation.
    result = []
    remaining_left = list(left_blocks)
    remaining_right = list(right_blocks)

    for full_block in full_width_blocks:

        boundary_y = full_block["bbox"][1]

        left_band = [
            block for block in remaining_left
            if block["bbox"][1] < boundary_y
        ]

        right_band = [
            block for block in remaining_right
            if block["bbox"][1] < boundary_y
        ]

        result.extend(left_band)
        result.extend(right_band)

        remaining_left = [
            block for block in remaining_left
            if block not in left_band
        ]

        remaining_right = [
            block for block in remaining_right
            if block not in right_band
        ]

        result.append(full_block)

    result.extend(remaining_left)
    result.extend(remaining_right)

    return result


def block_signature(text):
    text = " ".join(text.split())
    return text.lower()


def count_embedding_tokens(text, section_name, tokenizer):

    embedding_text = (
        f"Section: {section_name}\nContent: {text}"
        if section_name and section_name.strip()
        else text
    )

    encoded = tokenizer(
        embedding_text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    return len(encoded["input_ids"])


# --------------------------------------------------
# REPEATED BLOCK CLEANING
# --------------------------------------------------

def remove_repeated_blocks(pages, max_block_words=15):

    text_pages = [
        page for page in pages
        if page["has_text"]
    ]

    if len(text_pages) < 3:
        return pages

    min_pages = max(
        3,
        ceil(0.5 * len(text_pages))
    )

    counts = Counter()
    blocks_by_page = {}

    for page in text_pages:

        blocks = get_page_blocks(page)

        blocks_by_page[page["page_number"]] = blocks

        signatures = {
            block_signature(block["text"])
            for block in blocks
            if count_words(block["text"]) <= max_block_words
        }

        counts.update(signatures)

    repeated = {
        signature
        for signature, count in counts.items()
        if count >= min_pages
    }

    cleaned_pages = []

    for page in pages:

        if not page["has_text"]:
            cleaned_pages.append(page)
            continue

        kept_blocks = []

        for block in blocks_by_page[page["page_number"]]:

            text = block["text"].strip()

            if re.fullmatch(
                r"Page\s+\d+\s+of\s+\d+",
                text,
                flags=re.IGNORECASE
            ):
                continue

            if block_signature(text) in repeated:
                continue

            kept_blocks.append(block)

        cleaned_pages.append({
            **page,
            "blocks": kept_blocks
        })

    return cleaned_pages


# --------------------------------------------------
# PARAGRAPH EXTRACTION
# --------------------------------------------------

def split_block(block, body_font_size=None):

    if isinstance(block, dict):

        line_data = [
            (line["text"], line.get("spans", []))
            for line in block.get("lines", [])
        ]

        if not line_data:
            line_data = [
                (line, None)
                for line in normalize_text(
                    block["text"]
                ).splitlines()
            ]

    else:
        line_data = [
            (line, None)
            for line in normalize_text(block).splitlines()
        ]

    paragraphs = []
    current_lines = []

    for line, spans in line_data:

        line = line.strip()

        if not line:
            continue

        heading_level = get_heading_level(
            line,
            spans,
            body_font_size
        )

        if heading_level is not None:

            if current_lines:
                paragraphs.append({
                    "text": clean_paragraph(
                        "\n".join(current_lines)
                    ),
                    "heading_level": None
                })

                current_lines = []

            paragraphs.append({
                "text": line,
                "heading_level": heading_level
            })

        else:
            current_lines.append(line)

    if current_lines:
        paragraphs.append({
            "text": clean_paragraph(
                "\n".join(current_lines)
            ),
            "heading_level": None
        })

    return [
        paragraph
        for paragraph in paragraphs
        if paragraph["text"]
    ]


def should_merge_paragraphs(previous, current, current_page):

    if current_page != previous["source_pages"][-1] + 1:
        return False

    if previous["heading_level"] is not None:
        return False

    previous_text = previous["text"].rstrip()

    if not previous_text:
        return False

    if previous_text[-1] in ".?!:":
        return False

    if current["heading_level"] is not None:
        return False

    return current["text"][0].islower()


def extract_paragraphs_with_pages(pages):

    paragraphs = []

    for page in pages:

        if not page["has_text"]:
            continue

        page_number = page["page_number"]

        blocks = get_page_blocks(page)
        body_font_size = get_body_font_size(blocks)

        for block in blocks:

            units = split_block(
                block,
                body_font_size
            )

            for unit in units:

                paragraph = {
                    "text": unit["text"],
                    "source_pages": [page_number],
                    "heading_level": unit["heading_level"]
                }

                if (
                    paragraphs
                    and should_merge_paragraphs(
                        paragraphs[-1],
                        paragraph,
                        page_number
                    )
                ):

                    paragraphs[-1]["text"] += (
                        " " + paragraph["text"]
                    )

                    if page_number not in paragraphs[-1]["source_pages"]:
                        paragraphs[-1]["source_pages"].append(
                            page_number
                        )

                else:
                    paragraphs.append(paragraph)

    return paragraphs


# --------------------------------------------------
# SECTION GROUPING
# --------------------------------------------------

def group_by_sections(paragraphs):

    sections = []
    heading_stack = []

    current = {
        "section": "General",
        "paragraphs": []
    }

    for paragraph in paragraphs:

        level = paragraph["heading_level"]

        if level is None:
            current["paragraphs"].append(paragraph)
            continue

        if current["paragraphs"] or current["section"] != "General":
            sections.append(current)

        while (
            heading_stack
            and heading_stack[-1][0] >= level
        ):
            heading_stack.pop()

        heading_stack.append(
            (level, paragraph["text"])
        )

        current = {
            "section": " > ".join(
                title for _, title in heading_stack
            ),
            "paragraphs": []
        }

    if current["paragraphs"] or current["section"] != "General":
        sections.append(current)

    return sections


# --------------------------------------------------
# PARAGRAPH SPLITTING
# --------------------------------------------------

def split_long_paragraph(
    paragraph,
    max_words,
    tokenizer=None,
    max_tokens=None,
    section_name="General"
):

    text = paragraph["text"]

    if tokenizer is None:

        if count_words(text) <= max_words:
            return [paragraph]

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        pieces = []
        current = ""

        for sentence in sentences:

            words = sentence.split()

            sentence_parts = [
                " ".join(words[i:i + max_words])
                for i in range(0, len(words), max_words)
            ]

            for part in sentence_parts:

                candidate = f"{current} {part}".strip()

                if count_words(candidate) <= max_words:
                    current = candidate

                else:
                    if current:
                        pieces.append(current)

                    current = part

        if current:
            pieces.append(current)

    else:

        if max_tokens is None or max_tokens <= 0:
            raise ValueError(
                "max_tokens must be positive when tokenizer is provided."
            )

        def fits(candidate):
            return (
                count_words(candidate) <= max_words
                and count_embedding_tokens(
                    candidate,
                    section_name,
                    tokenizer
                ) <= max_tokens
            )

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        pieces = []
        current = ""

        for sentence in sentences:

            candidate = f"{current} {sentence}".strip()

            if fits(candidate):
                current = candidate
                continue

            if current:
                pieces.append(current)
                current = ""

            if fits(sentence):
                current = sentence
                continue

            for word in sentence.split():

                candidate = f"{current} {word}".strip()

                if fits(candidate):
                    current = candidate

                else:

                    if current:
                        pieces.append(current)
                        current = ""

                    if not fits(word):
                        raise ValueError(
                            f"Individual word cannot fit within "
                            f"the {max_tokens}-token embedding limit: {word}"
                        )

                    current = word

        if current:
            pieces.append(current)

    return [
        {
            "text": piece,
            "source_pages": list(paragraph["source_pages"])
        }
        for piece in pieces
    ]


# --------------------------------------------------
# OVERLAP WITH PAGE PROVENANCE
# --------------------------------------------------

def get_overlap_with_pages(parts, overlap_words):

    if overlap_words <= 0:
        return "", set()

    words_with_pages = []

    for part in parts:

        for word in part["text"].split():

            words_with_pages.append(
                (word, part["source_pages"])
            )

    tail = words_with_pages[-overlap_words:]

    overlap_text = " ".join(
        word for word, _ in tail
    )

    overlap_pages = set()

    for _, pages in tail:
        overlap_pages.update(pages)

    return overlap_text, overlap_pages


# --------------------------------------------------
# CHUNK CREATION
# --------------------------------------------------

def create_chunks(
    sections,
    max_words=200,
    overlap_words=30,
    tokenizer=None,
    max_tokens=None
):

    if (
        max_words <= 0
        or overlap_words < 0
        or overlap_words >= max_words
    ):
        raise ValueError(
            "Need max_words > 0 and "
            "0 <= overlap_words < max_words."
        )

    if tokenizer is not None and (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens <= 0
    ):
        raise ValueError(
            "A positive integer max_tokens is required with tokenizer."
        )

    piece_limit = max_words - overlap_words

    chunks = []

    def fits_limits(text, section_name):

        if count_words(text) > max_words:
            return False

        if tokenizer is not None:
            return count_embedding_tokens(
                text,
                section_name,
                tokenizer
            ) <= max_tokens

        return True

    def add_chunk(parts, section_name):

        text = "\n\n".join(
            part["text"] for part in parts
        )

        pages = set()

        for part in parts:
            pages.update(part["source_pages"])

        if not fits_limits(text, section_name):
            raise ValueError(
                "Attempted to create a chunk exceeding its size limit."
            )

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "text": text,
            "source_pages": sorted(pages),
            "section": section_name,
            "word_count": count_words(text)
        })

    for section in sections:

        current_parts = []
        section_name = section["section"]

        for paragraph in section["paragraphs"]:

            pieces = split_long_paragraph(
                paragraph,
                piece_limit,
                tokenizer=tokenizer,
                max_tokens=max_tokens,
                section_name=section_name
            )

            for piece in pieces:

                current_text = "\n\n".join(
                    part["text"]
                    for part in current_parts
                )

                candidate = (
                    f"{current_text}\n\n{piece['text']}"
                    if current_text
                    else piece["text"]
                )

                if fits_limits(candidate, section_name):
                    current_parts.append(piece)

                else:

                    if current_parts:
                        add_chunk(
                            current_parts,
                            section_name
                        )

                    overlap_text, overlap_pages = (
                        get_overlap_with_pages(
                            current_parts,
                            overlap_words
                        )
                    )

                    overlap_list = overlap_text.split()

                    while overlap_list:

                        candidate_overlap = " ".join(overlap_list)

                        candidate = (
                            f"{candidate_overlap}\n\n{piece['text']}"
                        )

                        if fits_limits(candidate, section_name):
                            break

                        overlap_list.pop(0)

                    current_parts = []

                    if overlap_list:
                        current_parts.append({
                            "text": " ".join(overlap_list),
                            "source_pages": sorted(overlap_pages)
                        })

                    if not fits_limits(
                        piece["text"],
                        section_name
                    ):
                        raise ValueError(
                            "A chunk piece exceeds the embedding limit."
                        )

                    current_parts.append(piece)

        if current_parts:
            add_chunk(
                current_parts,
                section_name
            )

    return chunks


# --------------------------------------------------
# COMPLETE PIPELINE
# --------------------------------------------------

def chunk_pages(
    pages,
    max_words=200,
    overlap_words=30,
    tokenizer=None,
    max_tokens=None
):

    pages = remove_repeated_blocks(pages)

    paragraphs = extract_paragraphs_with_pages(
        pages
    )

    sections = group_by_sections(
        paragraphs
    )

    return create_chunks(
        sections,
        max_words,
        overlap_words,
        tokenizer=tokenizer,
        max_tokens=max_tokens
    )
