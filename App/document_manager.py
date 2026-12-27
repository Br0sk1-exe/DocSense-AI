
import uuid
import hashlib
from pathlib import Path


def generate_document_id():
    """
    Generate a unique identifier for an indexed document version.
    """
    return str(uuid.uuid4())


def calculate_file_hash(file_path):
    """
    Calculate the SHA-256 hash of a file.

    Reads the file in chunks to avoid loading the entire PDF
    into memory.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            "The specified file does not exist."
        )

    if file_path.is_dir():
        raise IsADirectoryError(
            "The specified path is a directory."
        )

    if not file_path.is_file():
        raise ValueError(
            "The specified path is not a regular file."
        )

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while chunk := file.read(4096):
            sha256.update(chunk)

    return sha256.hexdigest()
