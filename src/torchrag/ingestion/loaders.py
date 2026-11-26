"""Turn raw uploaded bytes into plain text."""

from __future__ import annotations

import io
from pathlib import PurePath

from torchrag.errors import EmptyDocumentError, UnsupportedFileTypeError

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".pdf"})


def extension_of(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def is_supported(filename: str) -> bool:
    return extension_of(filename) in SUPPORTED_EXTENSIONS


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise EmptyDocumentError("Could not decode text document")  # pragma: no cover


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def load_text(data: bytes, filename: str) -> str:
    ext = extension_of(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or filename}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    text = _extract_pdf(data) if ext == ".pdf" else _decode_text(data)
    if not text.strip():
        raise EmptyDocumentError(f"Document '{filename}' contains no extractable text")
    return text
