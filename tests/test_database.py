import sqlite3
from unittest import result

import pytest
from tomlkit import document

from App.database import get_document_by_id, initialize_database,update_document_status,update_document_metadata,delete_document_record


def test_initialize_database_creates_table(tmp_path, monkeypatch):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    connection = sqlite3.connect(db_path)

    cursor = connection.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name = 'documents'
    """)

    result = cursor.fetchone()

    connection.close()

    assert result is not None
    assert result[0] == "documents"


def test_initialize_database_is_idempotent(tmp_path, monkeypatch):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()
    initialize_database()

    connection = sqlite3.connect(db_path)

    cursor = connection.execute("""
        SELECT COUNT(*)
        FROM sqlite_master
        WHERE type = 'table' AND name = 'documents'
    """)

    count = cursor.fetchone()[0]

    connection.close()

    assert count == 1

import sqlite3

from App.database import (
    initialize_database,
    register_document
)


def test_register_document(tmp_path, monkeypatch):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="Machine_Learning.pdf",
        file_hash="abc123",
        file_path="Data/documents/UUID_A.pdf",
        total_pages=10,
        total_chunks=25,
        status="processing"
    )

    connection = sqlite3.connect(db_path)
    cursor = connection.execute(
        "SELECT * FROM documents WHERE document_id = ?",
        ("UUID_A",)
    )

    result = cursor.fetchone()
    connection.close()

    assert result is not None
    assert result[0] == "UUID_A"
    assert result[1] == "Machine_Learning.pdf"
    assert result[3] == "Data/documents/UUID_A.pdf"
    assert result[2] == "abc123"
    assert result[4] == 10
    assert result[5] == 25
    assert result[6] == "processing"
    assert result[7] != ""


def test_register_document_rejects_duplicate_hash(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    register_document(
        "UUID_A",
        "ML.pdf",
        "same_hash",
        "Data/ML.pdf"
    )

    import pytest

    with pytest.raises(sqlite3.IntegrityError):
        register_document(
            "UUID_B",
            "DL.pdf",
            "same_hash",
            "Data/DL.pdf"
        )

from App.database import get_document_by_hash

def test_get_document_by_hash_returns_document(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf",
        total_pages=10,
        total_chunks=25,
        status="processing"
    )

    result = get_document_by_hash("abc123")

    assert result is not None
    assert result["document_id"] == "UUID_A"
    assert result["file_name"] == "ML.pdf"
    assert result["file_hash"] == "abc123"
    assert result["total_pages"] == 10
    assert result["total_chunks"] == 25
    assert result["file_path"] == "Data/ML.pdf"
    assert result["status"] == "processing"
    assert result["created_at"] != ""


def test_get_document_by_hash_returns_none(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    result = get_document_by_hash("nonexistent_hash")

    assert result is None

def test_get_document_by_id_returns_document(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf",
        total_pages=10,
        total_chunks=25,
        status="processing"
    )

    result = get_document_by_id("UUID_A")

    assert result is not None
    assert result["document_id"] == "UUID_A"
    assert result["file_name"] == "ML.pdf"
    assert result["file_hash"] == "abc123"
    assert result["total_pages"] == 10
    assert result["total_chunks"] == 25
    assert result["file_path"] == "Data/ML.pdf"
    assert result["status"] == "processing"
    assert result["created_at"] is not None

def test_get_document_by_id_returns_none(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    result = get_document_by_id("nonexistent_id")

    assert result is None

def test_update_document_status_success(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf",
        status="processing"
    )

    result = update_document_status("UUID_A", "ready")

    assert result is True

def test_update_document_status_nonexistent_id(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    result = update_document_status(
        "NONEXISTENT",
        "ready"
    )

    assert result is False

def test_update_document_status_invalid_status(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    with pytest.raises(ValueError, match="Invalid status"):
        update_document_status("UUID_A", "banana")

def test_update_document_status_invalid_status(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    with pytest.raises(ValueError, match="Invalid status"):
        update_document_status("UUID_A", "banana")

def test_update_document_status_persists_change(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"

    monkeypatch.setattr(
        "App.database.DATABASE_PATH",
        db_path
    )

    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf",
        status="processing"
    )

    update_document_status("UUID_A", "ready")

    result = get_document_by_id("UUID_A")

    assert result["status"] == "ready"

def test_update_document_metadata_success(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf"
    )

    result = update_document_metadata(
        "UUID_A", 10, 25
    )

    assert result is True
    document = get_document_by_id("UUID_A")

    assert document["total_pages"] == 10
    assert document["total_chunks"] == 25

def test_update_document_metadata_nonexistent_id(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    result = update_document_metadata(
        "NONEXISTENT", 10, 25
    )

    assert result is False

def test_update_document_metadata_rejects_zero_pages(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    with pytest.raises(ValueError):
        update_document_metadata("UUID_A", 0, 25)

def test_update_document_metadata_rejects_negative_chunks(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    with pytest.raises(ValueError):
        update_document_metadata("UUID_A", 10, -5)

def test_update_document_metadata_rejects_float_pages(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    with pytest.raises(TypeError):
        update_document_metadata("UUID_A", 10.5, 25)

def test_update_document_metadata_rejects_boolean_chunks(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    with pytest.raises(TypeError):
        update_document_metadata("UUID_A", 10, True)

def test_delete_document_record_success(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf"
    )

    result = delete_document_record("UUID_A")
    document = get_document_by_id("UUID_A")

    assert result is True
    assert document is None

def test_delete_document_record_nonexistent_id(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    result = delete_document_record("NONEXISTENT")

    assert result is False

def test_delete_document_record_removes_record(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf"
    )

    delete_document_record("UUID_A")

    result = get_document_by_id("UUID_A")

    assert result is None

def test_delete_document_record_preserves_other_documents(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "documents.db"
    monkeypatch.setattr("App.database.DATABASE_PATH", db_path)
    initialize_database()

    register_document(
        document_id="UUID_A",
        file_name="ML.pdf",
        file_hash="abc123",
        file_path="Data/ML.pdf"
    )

    register_document(
        document_id="UUID_B",
        file_name="DL.pdf",
        file_hash="def456",
        file_path="Data/DL.pdf"
    )

    delete_document_record("UUID_A")

    result = get_document_by_id("UUID_B")

    assert result is not None
    assert result["document_id"] == "UUID_B"

def test_register_document_invalid_status():
    with pytest.raises(ValueError, match="Invalid status"):
        register_document(
            document_id="test-id",
            file_name="sample.pdf",
            file_hash="abc123",
            file_path="Data/sample.pdf",
            status="read"
        )