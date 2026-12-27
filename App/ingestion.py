
import logging
from pathlib import Path

import numpy as np

from App.Chunker import chunk_pages
from App.database import (
    finalize_document,
    get_document_by_hash,
    initialize_database,
    register_document,
    switch_document_version,
    update_document_status,
)
from App.document_manager import (
    calculate_file_hash,
    generate_document_id,
)
from App.embedder import embed_chunks
from App.vector_store import (
    EMBEDDING_DIMENSION,
    add_chunks_to_vector_store,
    delete_document_chunks,
)


logger = logging.getLogger(__name__)


def load_stored_chunks(collection, document_id):
    """
    Read a document's chunks and embeddings from ChromaDB.

    Validates record consistency, metadata, chunk IDs,
    embedding dimensions, finite values and normalization.

    Returns:
        (chunks, embeddings)
    """

    records = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas", "embeddings"]
    )

    ids = records.get("ids") or []

    if not ids:
        return [], None

    documents = records.get("documents")
    metadatas = records.get("metadatas")
    stored_embeddings = records.get("embeddings")

    if documents is None or metadatas is None:
        raise ValueError("Stored chunk data is incomplete.")

    if stored_embeddings is None:
        raise ValueError("Stored embeddings are missing.")

    if not (
        len(ids) == len(documents)
        == len(metadatas) == len(stored_embeddings)
    ):
        raise ValueError(
            "Stored chunks and embeddings have inconsistent counts."
        )

    indexed_records = []

    for i, (record_id, text, metadata) in enumerate(
        zip(ids, documents, metadatas)
    ):
        if not isinstance(metadata, dict):
            raise ValueError("Invalid stored chunk metadata.")

        required_keys = {
            "document_id",
            "chunk_id",
            "section",
            "source_pages",
            "word_count"
        }

        if not required_keys.issubset(metadata):
            raise ValueError("Stored chunk metadata is incomplete.")

        if metadata["document_id"] != document_id:
            raise ValueError("Stored document ID does not match.")

        chunk_id = metadata["chunk_id"]

        if (
            not isinstance(chunk_id, int)
            or isinstance(chunk_id, bool)
            or chunk_id < 0
        ):
            raise ValueError("Invalid stored chunk ID.")

        if record_id != f"{document_id}_{chunk_id}":
            raise ValueError("Stored ChromaDB ID does not match metadata.")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Stored chunk text is invalid.")

        if not isinstance(metadata["section"], str):
            raise ValueError("Stored section metadata is invalid.")

        source_pages = metadata["source_pages"]

        if (
            not isinstance(source_pages, list)
            or not source_pages
            or any(
                not isinstance(page, int)
                or isinstance(page, bool)
                or page <= 0
                for page in source_pages
            )
        ):
            raise ValueError("Stored source page metadata is invalid.")

        word_count = metadata["word_count"]

        if (
            not isinstance(word_count, int)
            or isinstance(word_count, bool)
            or word_count <= 0
        ):
            raise ValueError("Stored word count is invalid.")

        indexed_records.append(
            (chunk_id, i, record_id, text, metadata)
        )

    indexed_records.sort(key=lambda item: item[0])

    chunk_ids = [item[0] for item in indexed_records]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate stored chunk IDs found.")

    # Chunk IDs must form one continuous sequence.
    if chunk_ids != list(
        range(chunk_ids[0], chunk_ids[0] + len(chunk_ids))
    ):
        raise ValueError("Stored chunk IDs are incomplete.")

    embeddings = np.asarray(
        stored_embeddings,
        dtype=np.float32
    )

    if embeddings.shape != (
        len(ids),
        EMBEDDING_DIMENSION
    ):
        raise ValueError("Stored embedding dimensions are invalid.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Stored embeddings contain non-finite values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Stored embeddings are not normalized.")

    chunks = [
        {
            **item[4],
            "text": item[3]
        }
        for item in indexed_records
    ]

    embeddings = embeddings[
        [item[1] for item in indexed_records]
    ]

    return chunks, embeddings


def _cleanup_staged_chunks(collection, document_id):
    """Attempt to remove a temporary index without hiding the main error."""

    try:
        delete_document_chunks(collection, document_id)

    except Exception:
        logger.exception(
            "Could not clean up staged ChromaDB records for %s.",
            document_id
        )


def _mark_document_failed(document_id):
    """Best-effort status update after a failed first-time ingestion."""

    try:
        updated = update_document_status(document_id, "failed")

        if not updated:
            logger.error(
                "Could not mark document %s as failed.",
                document_id
            )

    except Exception:
        logger.exception(
            "Failed to update status for document %s.",
            document_id
        )


def ingest_document(
    pdf_path,
    pages,
    model,
    collection,
    reindex=False
):
    """
    Index a PDF using SHA-256 duplicate detection.

    Valid indexes are reused automatically.
    Missing or incomplete indexes are rebuilt.

    Reindexing stages a new ChromaDB version before switching
    the SQLite document record.

    Returns:
        (document_id, chunks, embeddings, reused)
    """

    pdf_path = Path(pdf_path)

    initialize_database()

    file_hash = calculate_file_hash(pdf_path)

    existing = get_document_by_hash(file_hash)

    old_index_valid = False
    old_id = None

    # --------------------------------------------------
    # 1. Validate an existing index
    # --------------------------------------------------

    if existing is not None:
        old_id = existing["document_id"]

        try:
            old_chunks, old_embeddings = load_stored_chunks(
                collection,
                old_id
            )

            if (
                len(old_chunks) == existing["total_chunks"]
                and old_embeddings is not None
                and len(old_embeddings) == existing["total_chunks"]
                and existing["total_chunks"] > 0
                and existing["total_pages"] > 0
            ):
                old_index_valid = True

        except (ValueError, TypeError, KeyError, IndexError):
            logger.warning(
                "Existing index for %s is incomplete or invalid. "
                "Rebuilding it.",
                old_id
            )

        if (
            not reindex
            and existing["status"] == "ready"
            and old_index_valid
        ):
            return (
                old_id,
                old_chunks,
                old_embeddings,
                True
            )

    # --------------------------------------------------
    # 2. Register a new document if this is first upload
    # --------------------------------------------------

    is_new_document = existing is None
    new_id = generate_document_id()

    if is_new_document:
        register_document(
            new_id,
            pdf_path.name,
            file_hash,
            str(pdf_path),
            status="processing"
        )

    # --------------------------------------------------
    # 3. Build and stage the replacement index
    # --------------------------------------------------

    try:
        chunks = chunk_pages(
            pages,
            tokenizer=model.tokenizer,
            max_tokens=model.max_seq_length
        )

        if not chunks:
            raise ValueError(
                "No chunks were generated from the PDF."
            )

        chunks, embeddings = embed_chunks(chunks, model)

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk and embedding counts do not match."
            )

        add_chunks_to_vector_store(
            collection,
            chunks,
            embeddings,
            new_id
        )

        # Read back the staged index and verify it.
        stored_chunks, stored_embeddings = load_stored_chunks(
            collection,
            new_id
        )

        if len(stored_chunks) != len(chunks):
            raise ValueError(
                "Stored chunk count does not match generated chunks."
            )

        if stored_embeddings.shape != embeddings.shape:
            raise ValueError(
                "Stored embedding shape does not match generated embeddings."
            )

    except Exception:
        _cleanup_staged_chunks(collection, new_id)

        if is_new_document:
            _mark_document_failed(new_id)

        elif (
            existing["status"] == "ready"
            and not old_index_valid
        ):
            _mark_document_failed(old_id)

        raise

    # --------------------------------------------------
    # 4. Commit the new index in SQLite
    # --------------------------------------------------

    try:
        if is_new_document:
            updated = finalize_document(
                new_id,
                len(pages),
                len(chunks)
            )

        else:
            updated = switch_document_version(
                old_id,
                new_id,
                len(pages),
                len(chunks)
            )

        if not updated:
            raise RuntimeError(
                "Could not finalize the document in SQLite."
            )

    except Exception:
        _cleanup_staged_chunks(collection, new_id)

        if is_new_document:
            _mark_document_failed(new_id)

        elif (
            existing["status"] == "ready"
            and not old_index_valid
        ):
            _mark_document_failed(old_id)

        raise

    # --------------------------------------------------
    # 5. Remove the previous version after successful switch
    # --------------------------------------------------

    if not is_new_document:
        _cleanup_staged_chunks(collection, old_id)

    return new_id, chunks, embeddings, False
