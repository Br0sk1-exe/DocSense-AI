
import uuid
import hashlib


def generate_document_id():
    """
    Generate a unique identifier for a document.
    """
    return str(uuid.uuid4())


def calculate_file_hash(file_path):
    """
    Calculate the SHA-256 hash of a file.
    Reads the file in chunks to avoid loading
    the entire PDF into memory.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            "The specified file does not exist."
        )

    if file_path.is_dir():
        raise IsADirectoryError(
            "The specified path is a directory."
        )

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while chunk := file.read(4096):
            sha256.update(chunk)

    return sha256.hexdigest()