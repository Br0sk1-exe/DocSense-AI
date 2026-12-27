import chromadb
import pytest
import uuid
from App.vector_store import (
    add_chunks_to_vector_store,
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

import chromadb
import numpy as np
import pytest

from App.vector_store import query_chunks

@pytest.fixture
def query_test_collection():
    client = chromadb.EphemeralClient()

    collection = client.create_collection(
        name=f"query_test_collection_{uuid.uuid4().hex}",
        metadata={"hnsw:space": "cosine"}
    )

    # Keep your existing embeddings and collection.add() code here.

    

    embeddings = np.zeros((4, 384), dtype=np.float32)

    embeddings[0, :2] = [1.0, 0.0]
    embeddings[1, :2] = [0.8, 0.6]
    embeddings[2, :2] = [0.0, 1.0]
    embeddings[3, :2] = [-1.0, 0.0]

    collection.add(
        ids=[
            "UUID_A_0",
            "UUID_A_1",
            "UUID_A_2",
            "UUID_B_0"
        ],
        embeddings=embeddings.tolist(),
        documents=[
            "Supervised learning uses labelled data.",
            "Supervised learning maps inputs to outputs.",
            "Reinforcement learning uses rewards.",
            "Unrelated document content."
        ],
        metadatas=[
            {
                "document_id": "UUID_A",
                "chunk_id": 0,
                "section": "Supervised Learning",
                "source_pages": [1],
                "word_count": 7
            },
            {
                "document_id": "UUID_A",
                "chunk_id": 1,
                "section": "Supervised Learning",
                "source_pages": [2],
                "word_count": 8
            },
            {
                "document_id": "UUID_A",
                "chunk_id": 2,
                "section": "Reinforcement Learning",
                "source_pages": [3],
                "word_count": 6
            },
            {
                "document_id": "UUID_B",
                "chunk_id": 0,
                "section": "Other Topic",
                "source_pages": [1],
                "word_count": 4
            }
        ]
    )

    return collection

def test_query_chunks_returns_top_k_results(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=2
    )

    assert len(results) == 2

def test_query_chunks_returns_correct_ranking(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=3
    )

    retrieved_ids = [
        result["chunk"]["chunk_id"]
        for result in results
    ]

    assert retrieved_ids == [0, 1, 2]

def test_query_chunks_returns_correct_scores(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=3
    )

    scores = [
        result["score"]
        for result in results
    ]

    assert np.allclose(scores, [1.0, 0.8, 0.0], atol=1e-5)

def test_query_chunks_returns_correct_metadata(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=1
    )

    chunk = results[0]["chunk"]

    assert chunk["chunk_id"] == 0
    assert chunk["document_id"] == "UUID_A"
    assert chunk["section"] == "Supervised Learning"
    assert chunk["source_pages"] == [1]
    assert chunk["word_count"] == 7

def test_query_chunks_returns_correct_text(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=1
    )

    assert results[0]["chunk"]["text"] == (
        "Supervised learning uses labelled data."
    )
def test_query_chunks_filters_by_document_id(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=4,
        document_id="UUID_A"
    )

    assert len(results) == 3

    assert all(
        result["chunk"]["document_id"] == "UUID_A"
        for result in results
    )
def test_query_chunks_returns_available_results(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=10,
        document_id="UUID_A"
    )

    assert len(results) == 3

def test_query_chunks_searches_all_documents(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    results = query_chunks(
        query_test_collection,
        query,
        top_k=4
    )

    assert len(results) == 4

    document_ids = {
        result["chunk"]["document_id"]
        for result in results
    }

    assert document_ids == {"UUID_A", "UUID_B"}

@pytest.mark.parametrize("top_k", [0, -1])
def test_query_chunks_rejects_invalid_top_k(
    query_test_collection,
    top_k
):
    query = np.ones((1, 384), dtype=np.float32)
    query /= np.linalg.norm(query)

    with pytest.raises(ValueError, match="top_k"):
        query_chunks(
            query_test_collection,
            query,
            top_k=top_k
        )

def test_query_chunks_rejects_non_string_document_id(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    with pytest.raises(TypeError, match="document_id"):
        query_chunks(
            query_test_collection,
            query,
            document_id=123
        )


def test_query_chunks_rejects_empty_document_id(query_test_collection):
    query = np.zeros((1, 384), dtype=np.float32)
    query[0, 0] = 1.0

    with pytest.raises(ValueError, match="document_id"):
        query_chunks(
            query_test_collection,
            query,
            document_id=" "
        )

def test_query_chunks_rejects_non_numpy_query(query_test_collection):
    with pytest.raises(TypeError, match="NumPy array"):
        query_chunks(
            query_test_collection,
            [[1.0] * 384]
        )

def test_query_chunks_rejects_wrong_query_shape(query_test_collection):
    query = np.ones(384, dtype=np.float32)
    query /= np.linalg.norm(query)

    with pytest.raises(ValueError, match="2D"):
        query_chunks(query_test_collection, query)


def test_query_chunks_rejects_multiple_queries(query_test_collection):
    query = np.ones((2, 384), dtype=np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)

    with pytest.raises(ValueError, match="exactly one"):
        query_chunks(query_test_collection, query)


def test_query_chunks_rejects_wrong_embedding_dimension(query_test_collection):
    query = np.ones((1, 128), dtype=np.float32)
    query /= np.linalg.norm(query)

    with pytest.raises(ValueError, match="dimensions"):
        query_chunks(query_test_collection, query)

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_query_chunks_rejects_non_finite_values(
    query_test_collection,
    invalid_value
):
    query = np.ones((1, 384), dtype=np.float32)
    query /= np.linalg.norm(query)

    query[0, 0] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        query_chunks(query_test_collection, query)

def test_query_chunks_rejects_unnormalized_query(query_test_collection):
    query = np.ones((1, 384), dtype=np.float32)

    with pytest.raises(ValueError, match="L2-normalized"):
        query_chunks(query_test_collection, query)
from App.vector_store import delete_document_chunks

def test_delete_document_chunks_removes_records(collection):
    chunks = [
        {
            "chunk_id": 0,
            "text": "First chunk",
            "section": "Introduction",
            "source_pages": [1],
            "word_count": 2
        },
        {
            "chunk_id": 1,
            "text": "Second chunk",
            "section": "Introduction",
            "source_pages": [1],
            "word_count": 2
        }
    ]

    embeddings = np.array([
        [1.0] + [0.0] * 383,
        [0.0, 1.0] + [0.0] * 382
    ])

    add_chunks_to_vector_store(
        collection, chunks, embeddings, "doc_A"
    )

    deleted_count = delete_document_chunks(
        collection, "doc_A"
    )

    assert deleted_count == 2
    assert collection.count() == 0


def test_delete_document_chunks_preserves_other_documents(collection):
    chunks = [
        {
            "chunk_id": 0,
            "text": "First chunk",
            "section": "Introduction",
            "source_pages": [1],
            "word_count": 2
        }
    ]

    embeddings = np.array([
        [1.0] + [0.0] * 383
    ])

    add_chunks_to_vector_store(
        collection, chunks, embeddings, "doc_A"
    )

    add_chunks_to_vector_store(
        collection, chunks, embeddings, "doc_B"
    )

    deleted_count = delete_document_chunks(
        collection, "doc_A"
    )

    remaining = collection.get(include=["metadatas"])

    assert deleted_count == 1
    assert len(remaining["ids"]) == 1
    assert remaining["metadatas"][0]["document_id"] == "doc_B"


def test_delete_document_chunks_returns_zero_if_not_found(collection):
    assert delete_document_chunks(collection, "missing_doc") == 0


def test_delete_document_chunks_rejects_invalid_document_id(collection):
    with pytest.raises(TypeError):
        delete_document_chunks(collection, 123)

    with pytest.raises(ValueError):
        delete_document_chunks(collection, "")


def test_delete_document_chunks_persists_deletion(collection):
    chunks = [
        {
            "chunk_id": 0,
            "text": "First chunk",
            "section": "Introduction",
            "source_pages": [1],
            "word_count": 2
        }
    ]

    embeddings = np.array([
        [1.0] + [0.0] * 383
    ])

    add_chunks_to_vector_store(
        collection, chunks, embeddings, "doc_A"
    )

    delete_document_chunks(collection, "doc_A")

    # Query the collection again to verify deletion
    assert collection.get(
        where={"document_id": "doc_A"},
        include=[]
    )["ids"] == []
