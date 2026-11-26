"""Task entry points executed by RQ workers."""

from __future__ import annotations

from typing import Any


def ingest_document(document_id: str, object_key: str, filename: str) -> dict[str, Any]:
    from torchrag.container import get_container

    result = get_container().pipeline.run(document_id, object_key, filename)
    return result.to_dict()
