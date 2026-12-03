from uuid import uuid4

import pytest

from app.services import postgres_snapshots as store
from app.services.project_snapshots import (
    SnapshotValidationError, SourceSnapshot, prepare_snapshot,
)


def test_snapshot_encoding_round_trip_and_integrity():
    prepared = prepare_snapshot(SourceSnapshot(
        files=[{"relative_path": "src/main.py", "content": "name = 'Décor'\r\n"}],
        asset_paths=["docs/diagram.svg"],
    ))
    _, manifest = prepared
    metadata = {
        "snapshot_id": str(manifest.snapshot_id), "sha256": manifest.sha256,
        "file_count": manifest.file_count, "total_bytes": manifest.total_bytes,
        "asset_paths": list(manifest.asset_paths),
    }
    encoded = store.encode_snapshot(prepared)
    assert store.decode_sources(manifest.snapshot_id, metadata, manifest.sha256, encoded) == [
        ("src/main.py", "name = 'Décor'\r\n"),
    ]
    with pytest.raises(SnapshotValidationError, match="checksum"):
        store.decode_sources(manifest.snapshot_id, metadata, manifest.sha256,
                             encoded.replace(b"main.py", b"evil.py"))


def test_missing_active_pointer_is_not_treated_as_empty():
    assert store._active_manifest((None, None, None)) is None
    with pytest.raises(SnapshotValidationError, match="missing"):
        store._active_manifest((uuid4(), None, None))


def test_source_cannot_materialize_as_both_file_and_directory():
    with pytest.raises(SnapshotValidationError, match="parent directory"):
        prepare_snapshot(SourceSnapshot(files=[
            {"relative_path": "a.py", "content": "x = 1"},
            {"relative_path": "A.py/b.py", "content": "x = 2"},
        ]))
