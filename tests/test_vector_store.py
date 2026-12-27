import chromadb
import pytest

from App.vector_store import (
    initialize_vector_store,
    COLLECTION_NAME
)
def test_initialize_vector_store_creates_client(
    tmp_path, monkeypatch
):
    chroma_path = tmp_path / "chroma_db"

    monkeypatch.setattr(
        "App.vector_store.CHROMA_PATH",
        chroma_path
    )

    client, collection = initialize_vector_store()

    assert isinstance(client, chromadb.ClientAPI)
    assert collection is not None
    assert chroma_path.exists()

def test_initialize_vector_store_creates_collection(
    tmp_path, monkeypatch
):
    chroma_path = tmp_path / "chroma_db"

    monkeypatch.setattr(
        "App.vector_store.CHROMA_PATH",
        chroma_path
    )

    client, collection = initialize_vector_store()

    assert collection.name == COLLECTION_NAME

    collections = client.list_collections()

    assert COLLECTION_NAME in [
        item.name for item in collections
    ]

def test_initialize_vector_store_reuses_existing_collection(
    tmp_path, monkeypatch
):
    chroma_path = tmp_path / "chroma_db"

    monkeypatch.setattr(
        "App.vector_store.CHROMA_PATH",
        chroma_path
    )

    client1, collection1 = initialize_vector_store()

    collection1.add(
        ids=["UUID_A_1"],
        embeddings=[[0.1, 0.2, 0.3]],
        documents=["Machine learning is fascinating."]
    )

    # Initialize again using the same database path
    client2, collection2 = initialize_vector_store()

    assert collection2.name == COLLECTION_NAME
    assert collection2.count() == 1

    result = collection2.get(ids=["UUID_A_1"])

    assert result["ids"] == ["UUID_A_1"]
    assert result["documents"] == [
        "Machine learning is fascinating."
    ]


import numpy as np
import pytest

import App.vector_store as vector_store


@pytest.fixture
def collection(tmp_path, monkeypatch):
    """Create an isolated ChromaDB collection for each test."""

    monkeypatch.setattr(
        vector_store,
        "CHROMA_PATH",
        tmp_path / "chroma_db"
    )

    _, collection = vector_store.initialize_vector_store()
    return collection


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": 0,
            "text": "Supervised learning uses labelled data.",
            "section": "Supervised Learning",
            "source_pages": [1, 2],
            "word_count": 6
        },
        {
            "chunk_id": 1,
            "text": "Reinforcement learning uses rewards.",
            "section": "Reinforcement Learning",
            "source_pages": [3],
            "word_count": 5
        }
    ]


@pytest.fixture
def sample_embeddings():
    embeddings = np.zeros((2, 384), dtype=np.float32)
    embeddings[0, 0] = 1.0
    embeddings[1, 1] = 1.0

    return embeddings


# --------------------------------------------------
# 1. Successful storage
# --------------------------------------------------

def test_add_chunks_success(
    collection, sample_chunks, sample_embeddings
):
    result = vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    assert result == 2
    assert collection.count() == 2


# --------------------------------------------------
# 2. Correct IDs
# --------------------------------------------------

def test_add_chunks_generates_correct_ids(
    collection, sample_chunks, sample_embeddings
):
    vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    result = collection.get(include=[])

    assert set(result["ids"]) == {
        "UUID_A_0",
        "UUID_A_1"
    }


# --------------------------------------------------
# 3. Correct document text
# --------------------------------------------------

def test_add_chunks_stores_correct_documents(
    collection, sample_chunks, sample_embeddings
):
    vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    result = collection.get(
        include=["documents"]
    )

    stored = dict(zip(result["ids"], result["documents"]))

    assert stored["UUID_A_0"] == sample_chunks[0]["text"]
    assert stored["UUID_A_1"] == sample_chunks[1]["text"]


# --------------------------------------------------
# 4. Correct metadata
# --------------------------------------------------

def test_add_chunks_stores_correct_metadata(
    collection, sample_chunks, sample_embeddings
):
    vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    result = collection.get(
        include=["metadatas"]
    )

    stored = dict(zip(result["ids"], result["metadatas"]))

    assert stored["UUID_A_0"] == {
        "document_id": "UUID_A",
        "chunk_id": 0,
        "section": "Supervised Learning",
        "source_pages": [1, 2],
        "word_count": 6
    }


# --------------------------------------------------
# 5. Correct embedding mapping
# --------------------------------------------------

def test_add_chunks_stores_correct_embeddings(
    collection, sample_chunks, sample_embeddings
):
    vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    result = collection.get(
        include=["embeddings"]
    )

    stored = dict(zip(result["ids"], result["embeddings"]))

    np.testing.assert_allclose(
        stored["UUID_A_0"],
        sample_embeddings[0]
    )

    np.testing.assert_allclose(
        stored["UUID_A_1"],
        sample_embeddings[1]
    )


# --------------------------------------------------
# 6. Input data should not be modified
# --------------------------------------------------

def test_add_chunks_does_not_modify_inputs(
    collection, sample_chunks, sample_embeddings
):
    original_chunks = [
        chunk.copy() for chunk in sample_chunks
    ]

    original_embeddings = sample_embeddings.copy()

    vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    assert sample_chunks == original_chunks

    np.testing.assert_array_equal(
        sample_embeddings,
        original_embeddings
    )


# --------------------------------------------------
# 7. Invalid chunks type
# --------------------------------------------------

def test_add_chunks_rejects_non_list_chunks(
    collection, sample_embeddings
):
    with pytest.raises(TypeError):
        vector_store.add_chunks_to_vector_store(
            collection,
            "invalid",
            sample_embeddings,
            "UUID_A"
        )


# --------------------------------------------------
# 8. Empty chunks
# --------------------------------------------------

def test_add_chunks_rejects_empty_chunks(collection):
    with pytest.raises(ValueError):
        vector_store.add_chunks_to_vector_store(
            collection,
            [],
            np.empty((0, 384)),
            "UUID_A"
        )


# --------------------------------------------------
# 9. Invalid embedding type
# --------------------------------------------------

def test_add_chunks_rejects_non_numpy_embeddings(
    collection, sample_chunks
):
    with pytest.raises(TypeError):
        vector_store.add_chunks_to_vector_store(
            collection,
            sample_chunks,
            [[1.0, 2.0]],
            "UUID_A"
        )


# --------------------------------------------------
# 10. Invalid embedding dimensions
# --------------------------------------------------

def test_add_chunks_rejects_non_2d_embeddings(
    collection, sample_chunks
):
    embeddings = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        vector_store.add_chunks_to_vector_store(
            collection,
            sample_chunks,
            embeddings,
            "UUID_A"
        )


# --------------------------------------------------
# 11. Mismatched chunk and embedding counts
# --------------------------------------------------

def test_add_chunks_rejects_mismatched_lengths(
    collection, sample_chunks
):
    embeddings = np.zeros((1, 384))

    with pytest.raises(ValueError):
        vector_store.add_chunks_to_vector_store(
            collection,
            sample_chunks,
            embeddings,
            "UUID_A"
        )


# --------------------------------------------------
# 12. Non-finite embedding values
# --------------------------------------------------

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_add_chunks_rejects_non_finite_embeddings(
    collection, sample_chunks, invalid_value
):
    embeddings = np.zeros((2, 384))
    embeddings[0, 0] = invalid_value

    with pytest.raises(ValueError):
        vector_store.add_chunks_to_vector_store(
            collection,
            sample_chunks,
            embeddings,
            "UUID_A"
        )


# --------------------------------------------------
# 13. Invalid chunk dictionary
# --------------------------------------------------

def test_add_chunks_rejects_non_dictionary_chunk(
    collection, sample_embeddings
):
    chunks = [
        "This is not a chunk dictionary",
        {
            "chunk_id": 1,
            "text": "Valid chunk",
            "section": "Test",
            "source_pages": [1],
            "word_count": 2
        }
    ]

    with pytest.raises(TypeError):
        vector_store.add_chunks_to_vector_store(
            collection,
            chunks,
            sample_embeddings,
            "UUID_A"
        )


# --------------------------------------------------
# 14. Existing IDs are not overwritten
# --------------------------------------------------


def test_add_chunks_rejects_existing_ids(
    collection, sample_chunks, sample_embeddings
):
    vector_store.add_chunks_to_vector_store(
        collection,
        sample_chunks,
        sample_embeddings,
        "UUID_A"
    )

    original = collection.get(
        ids=["UUID_A_0"],
        include=["documents"]
    )

    modified_chunks = [
        chunk.copy() for chunk in sample_chunks
    ]

    modified_chunks[0]["text"] = "Modified text"

    with pytest.raises(ValueError, match="already exist"):
        vector_store.add_chunks_to_vector_store(
            collection,
            modified_chunks,
            sample_embeddings,
            "UUID_A"
        )

    updated = collection.get(
        ids=["UUID_A_0"],
        include=["documents"]
    )

    assert collection.count() == 2
    assert updated["documents"] == original["documents"]
