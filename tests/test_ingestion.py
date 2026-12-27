
import numpy as np
import pymupdf
import pytest

from App.database import get_document_by_hash
from App.document_loader import extract_text_by_page
from App.document_manager import calculate_file_hash
from App.ingestion import ingest_document
from App.vector_store import initialize_vector_store


class FakeModel:
    max_seq_length = 256

    def tokenizer(self, text, **kwargs):
        return {"input_ids": text.split()}

    def encode(self, texts, **kwargs):
        vectors = np.zeros(
            (len(texts), 384),
            dtype=np.float32
        )

        vectors[:, 0] = 1.0

        return vectors


class BrokenModel(FakeModel):
    def encode(self, texts, **kwargs):
        raise RuntimeError("Embedding failed.")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        tmp_path / "d.db"
    )

    monkeypatch.setattr(
        "App.vector_store.CHROMA_PATH",
        tmp_path / "chroma"
    )

    path = tmp_path / "a.pdf"

    document = pymupdf.open()

    document.new_page().insert_text(
        (72, 200),
        "Neural networks learn."
    )

    document.save(path)
    document.close()

    _, collection = initialize_vector_store()

    pages = extract_text_by_page(path)

    return path, pages, collection


def test_same_pdf_is_stored_once(setup):
    path, pages, collection = setup

    first = ingest_document(
        path, pages, FakeModel(), collection
    )

    second = ingest_document(
        path, pages, FakeModel(), collection
    )

    assert first[0] == second[0]
    assert second[3] is True

    assert collection.count() == len(first[1])

    record = get_document_by_hash(
        calculate_file_hash(path)
    )

    assert record["document_id"] == first[0]
    assert record["status"] == "ready"


def test_reindex_replaces_old_chunks(setup):
    path, pages, collection = setup

    first = ingest_document(
        path, pages, FakeModel(), collection
    )

    second = ingest_document(
        path,
        pages,
        FakeModel(),
        collection,
        reindex=True
    )

    assert first[0] != second[0]
    assert second[3] is False

    record = get_document_by_hash(
        calculate_file_hash(path)
    )

    assert record["document_id"] == second[0]
    assert record["status"] == "ready"

    old_records = collection.get(
        where={"document_id": first[0]},
        include=[]
    )

    assert old_records["ids"] == []

    assert collection.count() == len(second[1])


def test_missing_stored_chunk_is_rebuilt(setup):
    path, pages, collection = setup

    first = ingest_document(
        path, pages, FakeModel(), collection
    )

    old_records = collection.get(
        where={"document_id": first[0]},
        include=[]
    )

    collection.delete(ids=[old_records["ids"][0]])

    rebuilt = ingest_document(
        path, pages, FakeModel(), collection
    )

    assert rebuilt[0] != first[0]
    assert rebuilt[3] is False

    record = get_document_by_hash(
        calculate_file_hash(path)
    )

    assert record["document_id"] == rebuilt[0]
    assert record["status"] == "ready"

    assert collection.count() == len(rebuilt[1])


def test_failed_document_can_be_retried(setup):
    path, pages, collection = setup

    with pytest.raises(RuntimeError):
        ingest_document(
            path,
            pages,
            BrokenModel(),
            collection
        )

    file_hash = calculate_file_hash(path)

    failed_record = get_document_by_hash(file_hash)

    assert failed_record["status"] == "failed"
    assert collection.count() == 0

    result = ingest_document(
        path,
        pages,
        FakeModel(),
        collection
    )

    ready_record = get_document_by_hash(file_hash)

    assert ready_record["status"] == "ready"
    assert ready_record["document_id"] == result[0]

    assert collection.count() == len(result[1])


def test_failed_reindex_preserves_old_index(setup):
    path, pages, collection = setup

    first = ingest_document(
        path, pages, FakeModel(), collection
    )

    with pytest.raises(RuntimeError):
        ingest_document(
            path,
            pages,
            BrokenModel(),
            collection,
            reindex=True
        )

    record = get_document_by_hash(
        calculate_file_hash(path)
    )

    assert record["document_id"] == first[0]
    assert record["status"] == "ready"

    old_records = collection.get(
        where={"document_id": first[0]},
        include=[]
    )

    assert len(old_records["ids"]) == len(first[1])
    assert collection.count() == len(first[1])


def test_failed_database_switch_preserves_old_index(
    setup,
    monkeypatch
):
    path, pages, collection = setup

    first = ingest_document(
        path, pages, FakeModel(), collection
    )

    monkeypatch.setattr(
        "App.ingestion.switch_document_version",
        lambda *args, **kwargs: False
    )

    with pytest.raises(RuntimeError):
        ingest_document(
            path,
            pages,
            FakeModel(),
            collection,
            reindex=True
        )

    record = get_document_by_hash(
        calculate_file_hash(path)
    )

    assert record["document_id"] == first[0]
    assert record["status"] == "ready"

    old_records = collection.get(
        where={"document_id": first[0]},
        include=[]
    )

    assert len(old_records["ids"]) == len(first[1])

    assert collection.count() == len(first[1])
