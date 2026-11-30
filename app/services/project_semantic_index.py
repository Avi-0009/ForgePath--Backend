"""Version-pinned, opt-in vector indexing of private project snapshots.

Never reads arbitrary client paths. A completion receipt is written only after
all provider embeddings and vector upserts have succeeded.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Awaitable, Callable
from uuid import UUID, uuid4

from app.services.workspace_ingestion import IngestedWorkspaceDocument
from app.services.workspace_chunking import chunk_document
from app.services.vector_store import create_chunk_id
from app.services.workspace_indexing import WorkspaceIndexingService
from app.services.project_snapshots import list_project_snapshot_ids

# Serializes local indexing with snapshot replacement and project deletion.
# Multi-worker deployments need a durable distributed lock/job queue.
index_lifecycle_lock = asyncio.Lock()


def snapshot_vector_namespace(
    service: WorkspaceIndexingService,
    user_id: UUID, project_id: UUID, snapshot_id: UUID,
) -> str:
    """An internal namespace that cannot be selected by an API caller."""
    return str(
        service.vector_store.persist_directory
        / "project-snapshots" / str(user_id) / str(project_id) / str(snapshot_id)
    )


def _receipt_path(
    service: WorkspaceIndexingService, user_id: UUID,
    project_id: UUID, snapshot_id: UUID,
) -> Path:
    return (
        service.vector_store.persist_directory / "project-index-receipts"
        / str(user_id) / str(project_id) / f"{snapshot_id}.json"
    )


def remove_project_semantic_indexes(
    service: WorkspaceIndexingService,
    user_id: UUID, project_id: UUID,
    *, keep_snapshot_id: UUID | None = None,
) -> dict[str, int]:
    """Remove only this owner's project vectors and receipts; never embed.

    Snapshot directories identify versions even if an embedding operation
    partially upserted vectors before it could write its completion receipt.
    """
    receipts = service.vector_store.persist_directory / "project-index-receipts" / str(user_id) / str(project_id)
    if receipts.is_symlink() or (getattr(receipts, "is_junction", None) and receipts.is_junction()):
        raise OSError("Unsafe project index receipt directory")
    versions = set(list_project_snapshot_ids(user_id, project_id))
    if receipts.exists():
        if not receipts.is_dir():
            raise OSError("Invalid project index receipt directory")
        for item in receipts.iterdir():
            if item.is_symlink() or (getattr(item, "is_junction", None) and item.is_junction()):
                raise OSError("Unsafe project index receipt entry")
            if item.suffix != ".json" or not item.is_file():
                continue
            try:
                version = UUID(item.stem)
            except ValueError:
                continue
            if str(version) == item.stem:
                versions.add(version)

    deleted_vectors = 0
    deleted_receipts = 0
    for version in sorted(versions, key=str):
        if version == keep_snapshot_id:
            continue
        namespace = snapshot_vector_namespace(service, user_id, project_id, version)
        delete_all = getattr(
            service.vector_store, "delete_workspace_across_forgepath_collections", None
        )
        deleted_vectors += (
            delete_all(namespace)
            if delete_all is not None
            else service.vector_store.delete_workspace(namespace)
        )
        receipt = _receipt_path(service, user_id, project_id, version)
        if receipt.is_symlink() or (getattr(receipt, "is_junction", None) and receipt.is_junction()):
            raise OSError("Unsafe project index receipt")
        if receipt.is_file():
            receipt.unlink()
            deleted_receipts += 1
    return {"deleted_vectors": deleted_vectors, "deleted_receipts": deleted_receipts}


def _expected_receipt(
    service: WorkspaceIndexingService, snapshot_id: UUID,
    manifest_sha256: str, file_count: int,
) -> dict:
    return {
        "snapshot_id": str(snapshot_id),
        "snapshot_sha256": manifest_sha256,
        "file_count": file_count,
        "embedding_model": service.vector_store.embedding_model,
        "embedding_dimensions": getattr(service.vector_store, "dimensions", 0),
        "collection_name": getattr(service.vector_store, "collection_name", "forgepath_code_v1"),
    }


def _inventory_digest(ids: list[str] | set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def is_snapshot_index_ready(
    service: WorkspaceIndexingService, user_id: UUID, project_id: UUID,
    snapshot_id: UUID, manifest_sha256: str, file_count: int,
) -> bool:
    """Reject stale, incomplete or mismatched model indexes."""
    path = _receipt_path(service, user_id, project_id, snapshot_id)
    if not path.is_file() or path.is_symlink():
        return False
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return False
    if not isinstance(recorded, dict):
        return False
    expected = _expected_receipt(service, snapshot_id, manifest_sha256, file_count)
    if any(recorded.get(key) != value for key, value in expected.items()):
        return False
    # Old receipts cannot prove completeness; explicit re-confirmation upgrades
    # them, reusing complete existing vectors without unnecessary embedding calls.
    if recorded.get("receipt_version") != 3:
        return False
    namespace = snapshot_vector_namespace(service, user_id, project_id, snapshot_id)
    try:
        ids = service.vector_store.get_workspace_chunk_ids(workspace_root=namespace)
        return (bool(ids) and len(ids) == recorded.get("chunk_count")
                and len(ids) == len(set(ids))
                and _inventory_digest(ids) == recorded.get("chunk_ids_sha256"))
    except Exception:
        return False


def estimate_snapshot_chunks(
    service: WorkspaceIndexingService,
    user_id: UUID, project_id: UUID, snapshot_id: UUID,
    sources: list[tuple[str, str]],
) -> int:
    namespace = snapshot_vector_namespace(service, user_id, project_id, snapshot_id)
    total = 0
    for path, content in sources:
        if not content.strip():
            continue
        encoded = content.encode("utf-8")
        document = IngestedWorkspaceDocument(
            namespace, path, path.rsplit(".", 1)[-1].lower() if "." in path else "",
            content, hashlib.sha256(encoded).hexdigest(), len(encoded), len(content.splitlines()),
        )
        total += len(chunk_document(document))
    return total


async def index_project_snapshot(
    service: WorkspaceIndexingService,
    user_id: UUID, project_id: UUID, snapshot_id: UUID,
    manifest_sha256: str, sources: list[tuple[str, str]],
    progress: Callable[[int, int, int], Awaitable[None]] | None = None,
) -> dict:
    """Explicitly embed verified snapshot sources, then atomically mark ready."""
    namespace = snapshot_vector_namespace(service, user_id, project_id, snapshot_id)
    documents = []
    for path, content in sources:
        if not content.strip():
            continue
        encoded = content.encode("utf-8")
        documents.append(IngestedWorkspaceDocument(
            workspace_root=namespace,
            relative_path=path,
            language=path.rsplit(".", 1)[-1].lower() if "." in path else "",
            content=content,
            sha256=hashlib.sha256(encoded).hexdigest(),
            size_bytes=len(encoded),
            line_count=len(content.splitlines()),
        ))
    if not documents:
        raise ValueError("No nonempty source files available for indexing")

    processed = embedded = upserted = unchanged = 0
    # Small batches provide observable progress and make retries reuse
    # embeddings already persisted before an interruption.
    for start in range(0, len(documents), 8):
        batch = documents[start:start + 8]
        result = await service.index_documents(batch)
        processed += len(batch)
        embedded += result.chunks_processed
        upserted += result.vectors_upserted
        unchanged += result.unchanged_files_skipped
        if progress is not None:
            await progress(processed, len(documents), embedded)
    expected_ids = {create_chunk_id(chunk) for document in documents for chunk in chunk_document(document)}
    actual_ids = service.vector_store.get_workspace_chunk_ids(workspace_root=namespace)
    if not expected_ids or not expected_ids.issubset(actual_ids) or len(actual_ids) != len(set(actual_ids)):
        raise ValueError("Semantic index vector inventory is incomplete or inconsistent")
    # Remove only unexpected records from this exact snapshot namespace.
    extra_ids = sorted(set(actual_ids) - expected_ids)
    if extra_ids:
        service.vector_store.delete_ids(extra_ids)
        actual_ids = service.vector_store.get_workspace_chunk_ids(workspace_root=namespace)
    if set(actual_ids) != expected_ids or len(actual_ids) != len(expected_ids):
        raise ValueError("Semantic index vector inventory could not be verified")
    receipt_data = _expected_receipt(service, snapshot_id, manifest_sha256, len(sources))
    receipt_data.update(receipt_version=3, chunk_count=len(expected_ids),
                        chunk_ids_sha256=_inventory_digest(expected_ids))
    receipt = _receipt_path(service, user_id, project_id, snapshot_id)
    receipt.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if receipt.is_symlink():
        raise OSError("Unsafe index receipt")
    # Keep the atomic-write filename short: pytest's nested temp directories
    # can otherwise exceed Windows' traditional MAX_PATH limit.
    temporary = receipt.parent / f".{uuid4().hex[:12]}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as output:
            os.chmod(temporary, 0o600)
            json.dump(receipt_data, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, receipt)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "files_indexed": len(documents),
        "chunks_embedded": embedded,
        "vectors_upserted": upserted,
        "unchanged_files_skipped": unchanged,
    }
