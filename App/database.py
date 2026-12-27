import sqlite3
from pathlib import Path
from datetime import datetime, timezone
VALID_STATUSES = {
    "processing",
    "ready",
    "failed",
    "deleting"
}

DATABASE_PATH = Path("Data/documents.db")


def initialize_database():
    """
    Initialize the SQLite database and create the documents table
    if it does not already exist.
    """

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                file_hash TEXT UNIQUE NOT NULL,
                file_path TEXT NOT NULL,
                total_pages INTEGER,
                total_chunks INTEGER,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

    finally:
        connection.close()

def register_document(
    document_id,
    file_name,
    file_hash,
    file_path,
    total_pages=None,
    total_chunks=None,
    status="processing"
):
    """
    Register a new document in the SQLite database.
    """

    if status not in VALID_STATUSES:
        raise ValueError(
        f"Invalid status: {status}. "
        f"Allowed statuses: {VALID_STATUSES}"
    )

    created_at = datetime.now(timezone.utc).isoformat()

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute("""
            INSERT INTO documents (
                document_id,
                file_name,
                file_hash,
                file_path,
                total_pages,
                total_chunks,
                status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            document_id,
            file_name,
            file_hash,
            file_path,
            total_pages,
            total_chunks,
            status,
            created_at
        ))

        connection.commit()

    finally:
        connection.close()

def get_document_by_hash(file_hash):
    """
    Retrieve a document record using its SHA-256 hash.

    Returns the document record as a dictionary
    if found, otherwise returns None.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.row_factory = sqlite3.Row

        cursor = connection.execute(
            """
            SELECT *
            FROM documents
            WHERE file_hash = ?
            """,
            (file_hash,)
        )

        result = cursor.fetchone()

        if result is None:
            return None

        return dict(result)

    finally:
        connection.close()

def get_document_by_id(document_id):
    """
    Retrieve a document record using its ID.

    Returns the document record as a dictionary
    if found, otherwise returns None.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.row_factory = sqlite3.Row

        cursor = connection.execute(
            """
            SELECT *
            FROM documents
            WHERE document_id = ?
            """,
            (document_id,)
        )

        result = cursor.fetchone()

        if result is None:
            return None

        return dict(result)

    finally:
        connection.close()

def update_document_status(document_id, status):
    """
    Update the status of an existing document.

    Returns True if a document was updated,
    otherwise returns False.
    """

    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status: {status}. "
            f"Allowed statuses: {VALID_STATUSES}"
        )

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.execute(
            """
            UPDATE documents
            SET status = ?
            WHERE document_id = ?
            """,
            (status, document_id)
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()   

def update_document_metadata(
    document_id,
    total_pages,
    total_chunks
):
    """
    Update the page count and chunk count of a document.

    Returns True if a document was updated,
    otherwise returns False.
    """

    if (
        not isinstance(total_pages, int)
        or isinstance(total_pages, bool)
    ):
        raise TypeError("total_pages must be an integer.")

    if (
        not isinstance(total_chunks, int)
        or isinstance(total_chunks, bool)
    ):
        raise TypeError("total_chunks must be an integer.")

    if total_pages <= 0:
        raise ValueError("total_pages must be greater than zero.")

    if total_chunks <= 0:
        raise ValueError("total_chunks must be greater than zero.")

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.execute(
            """
            UPDATE documents
            SET total_pages = ?,
                total_chunks = ?
            WHERE document_id = ?
            """,
            (total_pages, total_chunks, document_id)
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()

def delete_document_record(document_id):
    """
    Delete a document record from the SQLite database.

    Returns True if a document was deleted,
    otherwise returns False.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        cursor = connection.execute(
            """
            DELETE FROM documents
            WHERE document_id = ?
            """,
            (document_id,)
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()