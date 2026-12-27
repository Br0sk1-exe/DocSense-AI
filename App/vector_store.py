import chromadb
from pathlib import Path

CHROMA_PATH = Path("Data/chroma_db")
COLLECTION_NAME = "docsense_chunks"


def initialize_vector_store():
    """
    Initialize the persistent ChromaDB client
    and retrieve or create the DocSense collection.

    Returns:
        client: Persistent ChromaDB client.
        collection: DocSense chunk collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection



import numpy as np

EMBEDDING_DIMENSION = 384


def add_chunks_to_vector_store(
    collection,
    chunks,
    embeddings,
    document_id
):
    """
    Store document chunks and their embeddings in ChromaDB.

    Returns:
        Number of chunks successfully stored.
    """

    # -----------------------------------------
    # 1. Validate document ID
    # -----------------------------------------

    if not isinstance(document_id, str):
        raise TypeError("document_id must be a string.")

    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    # -----------------------------------------
    # 2. Validate chunks
    # -----------------------------------------

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    if not chunks:
        raise ValueError("chunks cannot be empty.")

    # -----------------------------------------
    # 3. Validate embeddings
    # -----------------------------------------

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("embeddings must be a NumPy array.")

    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2D array.")

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Number of chunks must match number of embeddings."
        )

    if embeddings.shape[0] == 0:
        raise ValueError("embeddings cannot be empty.")

    if embeddings.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Embeddings must have {EMBEDDING_DIMENSION} dimensions."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "embeddings contain non-finite values."
        )

    # -----------------------------------------
    # 4. Validate embedding normalization
    # -----------------------------------------

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(
            "All embeddings must be L2-normalized."
        )

    # -----------------------------------------
    # 5. Validate and prepare chunk data
    # -----------------------------------------

    ids = []
    documents = []
    metadatas = []

    required_keys = {
        "chunk_id",
        "text",
        "section",
        "source_pages",
        "word_count"
    }

    seen_chunk_ids = set()

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise TypeError(
                "Every chunk must be a dictionary."
            )

        missing_keys = required_keys - chunk.keys()

        if missing_keys:
            raise ValueError(
                f"Chunk is missing required keys: {missing_keys}"
            )

        # Validate chunk ID
        chunk_id = chunk["chunk_id"]

        if (
            not isinstance(chunk_id, int)
            or isinstance(chunk_id, bool)
            or chunk_id < 0
        ):
            raise ValueError(
                "chunk_id must be a non-negative integer."
            )

        if chunk_id in seen_chunk_ids:
            raise ValueError(
                f"Duplicate chunk_id found: {chunk_id}"
            )

        seen_chunk_ids.add(chunk_id)

        # Validate text
        text = chunk["text"]

        if not isinstance(text, str):
            raise TypeError(
                "Chunk text must be a string."
            )

        if not text.strip():
            raise ValueError(
                "Chunk text cannot be empty."
            )

        # Validate section
        section = chunk["section"]

        if not isinstance(section, str):
            raise TypeError(
                "Chunk section must be a string."
            )

        # Validate source pages
        source_pages = chunk["source_pages"]

        if not isinstance(source_pages, list):
            raise TypeError(
                "source_pages must be a list."
            )

        if not source_pages:
            raise ValueError(
                "source_pages cannot be empty."
            )

        if any(
            not isinstance(page, int)
            or isinstance(page, bool)
            or page <= 0
            for page in source_pages
        ):
            raise ValueError(
                "Every source page must be a positive integer."
            )

        if len(source_pages) != len(set(source_pages)):
            raise ValueError(
                "source_pages cannot contain duplicates."
            )

        # Validate word count
        word_count = chunk["word_count"]

        if (
            not isinstance(word_count, int)
            or isinstance(word_count, bool)
        ):
            raise TypeError(
                "word_count must be an integer."
            )

        if word_count <= 0:
            raise ValueError(
                "word_count must be greater than zero."
            )

        # Prepare ChromaDB fields
        ids.append(f"{document_id}_{chunk_id}")

        documents.append(text)

        metadatas.append({
            "document_id": document_id,
            "chunk_id": chunk_id,
            "section": section,
            "source_pages": source_pages,
            "word_count": word_count
        })

    # -----------------------------------------
    # 6. Check for existing IDs
    # -----------------------------------------

    existing_records = collection.get(
        ids=ids,
        include=[]
    )

    if existing_records["ids"]:
        raise ValueError(
            "One or more chunk IDs already exist in ChromaDB."
        )

    # -----------------------------------------
    # 7. Insert records
    # -----------------------------------------

    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas
    )

    return len(chunks)

