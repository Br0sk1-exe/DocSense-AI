
import pytest

from App.document_manager import (
    generate_document_id,
    calculate_file_hash
)


def test_generate_document_id():
    id1 = generate_document_id()
    id2 = generate_document_id()

    assert isinstance(id1, str)
    assert id1 != id2


def test_generate_document_id_is_valid_uuid():
    import uuid

    document_id = generate_document_id()

    # Should not raise an exception
    parsed_id = uuid.UUID(document_id)

    assert str(parsed_id) == document_id


def test_same_file_produces_same_hash(tmp_path):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"Sample PDF content")

    hash1 = calculate_file_hash(pdf_file)
    hash2 = calculate_file_hash(pdf_file)

    assert hash1 == hash2


def test_different_files_produce_different_hashes(tmp_path):
    file1 = tmp_path / "file1.pdf"
    file2 = tmp_path / "file2.pdf"

    file1.write_bytes(b"PDF content A")
    file2.write_bytes(b"PDF content B")

    hash1 = calculate_file_hash(file1)
    hash2 = calculate_file_hash(file2)

    assert hash1 != hash2


def test_hash_is_64_characters(tmp_path):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"Sample PDF content")

    file_hash = calculate_file_hash(pdf_file)

    assert len(file_hash) == 64

def test_calculate_file_hash_missing_file(tmp_path):
    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(
        FileNotFoundError,
        match="The specified file does not exist."
    ):
        calculate_file_hash(missing_file)

def test_calculate_file_hash_directory_path(tmp_path):
    directory = tmp_path / "sample_directory"
    directory.mkdir()

    with pytest.raises(
        IsADirectoryError,
        match="The specified path is a directory."
    ):
        calculate_file_hash(directory)

def test_calculate_file_hash_unreadable_file(tmp_path, monkeypatch):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"Sample PDF content")

    def mock_open(*args, **kwargs):
        raise PermissionError("Permission denied.")

    monkeypatch.setattr("builtins.open", mock_open)

    with pytest.raises(
        PermissionError,
        match="Permission denied."
    ):
        calculate_file_hash(pdf_file)