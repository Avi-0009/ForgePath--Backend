"""Provider-free access to an existing vector store for project deletion."""
from contextlib import contextmanager
from types import SimpleNamespace

import chromadb

from app.services.vector_store import (
    COLLECTION_NAME, COLLECTION_PREFIX, VectorStoreError, get_vector_store_path,
)


@contextmanager
def deletion_index_service(active_service):
    if active_service is not None:
        yield active_service
        return

    directory = get_vector_store_path()
    # Never follow a local storage link or silently create a replacement DB.
    for part in (directory, *directory.parents):
        if part.is_symlink() or (getattr(part, "is_junction", None) and part.is_junction()):
            raise VectorStoreError("Unsafe vector storage path")
    database = directory / "chroma.sqlite3"
    if database.is_symlink():
        raise VectorStoreError("Unsafe vector database path")
    client = None
    try:
        collections = []
        if database.is_file():
            client = chromadb.PersistentClient(
                path=str(directory), settings=chromadb.config.Settings(anonymized_telemetry=False),
            )
            for listed in client.list_collections():
                name = listed if isinstance(listed, str) else getattr(listed, "name", "")
                if name == COLLECTION_NAME or name.startswith(COLLECTION_PREFIX):
                    collections.append(client.get_collection(name, embedding_function=None))
        elif directory.exists() and any(
            entry.name != ".forgepath-api.lock"
            or entry.is_symlink()
            or (getattr(entry, "is_junction", None) and entry.is_junction())
            or not entry.is_file()
            or entry.stat().st_nlink != 1
            or entry.stat().st_size != 0
            for entry in directory.iterdir()
        ):
            # Artifacts without their DB may indicate missing/corrupt storage.
            raise VectorStoreError("Vector database is missing but storage artifacts remain")

        def delete_workspace(namespace):
            deleted = 0
            for collection in collections:
                ids = collection.get(where={"workspace_root": namespace}, include=[])["ids"]
                if ids:
                    collection.delete(ids=ids)
                    deleted += len(ids)
            return deleted

        yield SimpleNamespace(vector_store=SimpleNamespace(
            persist_directory=directory, delete_workspace=delete_workspace,
        ))
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError("Project index cleanup failed") from exc
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                raise VectorStoreError("Could not release vector cleanup resources") from exc
