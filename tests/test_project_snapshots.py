"""Focused safety checks for browser-supplied codebase snapshots."""
import json
import os
from uuid import uuid4

import pytest

from app.core.config import settings
from app.services.project_snapshots import (
    SnapshotValidationError,
    SourceSnapshot,
    read_snapshot_manifest,
    read_snapshot_sources,
    store_snapshot,
)


def _snapshot(*files: tuple[str, str]) -> SourceSnapshot:
    return SourceSnapshot(files=[{"relative_path": path, "content": content} for path, content in files])


@pytest.mark.parametrize("path", [
    "../outside.py", "/etc/passwd", "C:/Windows/system.ini", "app\\main.py",
    ".env", "config/.env.local", "node_modules/index.js", ".ssh/key.py",
    "app/secrets.json", "nested/private_key.py", "code.exe",
])
def test_rejects_unsafe_paths(tmp_path, monkeypatch, path):
    monkeypatch.setattr(settings, "project_snapshot_directory", str(tmp_path / "snapshots"))
    with pytest.raises(SnapshotValidationError):
        store_snapshot(uuid4(), uuid4(), _snapshot((path, "print('ok')")))


def test_rejects_embedded_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "project_snapshot_directory", str(tmp_path / "snapshots"))
    with pytest.raises(SnapshotValidationError):
        store_snapshot(uuid4(), uuid4(), _snapshot(("main.py", "-----BEGIN PRIVATE KEY-----")))


def test_rejects_duplicate_case_insensitive_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "project_snapshot_directory", str(tmp_path / "snapshots"))
    with pytest.raises(SnapshotValidationError):
        store_snapshot(uuid4(), uuid4(), _snapshot(("main.py", "a"), ("MAIN.py", "b")))


def test_isolates_snapshots_by_user_and_project(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "project_snapshot_directory", str(tmp_path / "snapshots"))
    user_a, user_b, project_a, project_b = uuid4(), uuid4(), uuid4(), uuid4()
    created = store_snapshot(user_a, project_a, _snapshot(("src/main.py", "print('hello')")))
    assert read_snapshot_manifest(user_a, project_a) == created
    assert read_snapshot_manifest(user_b, project_a) is None
    assert read_snapshot_manifest(user_a, project_b) is None
    assert not (tmp_path / "snapshots" / str(user_b) / str(project_a)).exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission hardening")
def test_hardens_existing_snapshot_directory_permissions(tmp_path, monkeypatch):
    snapshot_directory = tmp_path / "snapshots"
    snapshot_directory.mkdir(mode=0o755)
    snapshot_directory.chmod(0o755)
    monkeypatch.setattr(
        settings,
        "project_snapshot_directory",
        str(snapshot_directory),
    )

    assert read_snapshot_manifest(uuid4(), uuid4()) is None
    assert snapshot_directory.stat().st_mode & 0o077 == 0


def test_snapshot_checksum_uses_identical_order_for_nested_and_mixed_case_paths(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        settings,
        "project_snapshot_directory",
        str(tmp_path / "snapshots"),
    )

    user_id, project_id = uuid4(), uuid4()

    files = (
        ("a.py", "print('root')"),
        ("a/main.py", "print('nested')"),
        ("src/Zebra.py", "print('upper')"),
        ("src/alpha.py", "print('lower')"),
    )

    saved = store_snapshot(
        user_id,
        project_id,
        _snapshot(*reversed(files)),
    )

    assert read_snapshot_sources(
        user_id,
        project_id,
        saved.snapshot_id,
    ) == sorted(files)


def test_manifest_identifier_must_match_current_pointer(tmp_path, monkeypatch):
    root = tmp_path / "snapshots"
    monkeypatch.setattr(settings, "project_snapshot_directory", str(root))
    owner, project = uuid4(), uuid4()
    saved = store_snapshot(owner, project, _snapshot(("main.py", "value = 1")))
    manifest_path = root / str(owner) / str(project) / str(saved.snapshot_id) / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["snapshot_id"] = str(uuid4())
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="identifier mismatch"):
        read_snapshot_manifest(owner, project)
    with pytest.raises(SnapshotValidationError, match="identifier mismatch"):
        read_snapshot_sources(owner, project, saved.snapshot_id)


def test_manifest_rejects_invalid_checksum_metadata(tmp_path, monkeypatch):
    root = tmp_path / "snapshots"
    monkeypatch.setattr(settings, "project_snapshot_directory", str(root))
    owner, project = uuid4(), uuid4()
    saved = store_snapshot(owner, project, _snapshot(("main.py", "value = 1")))
    manifest_path = root / str(owner) / str(project) / str(saved.snapshot_id) / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["sha256"] = "not-a-checksum"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="checksum is invalid"):
        read_snapshot_manifest(owner, project)
    with pytest.raises(SnapshotValidationError, match="checksum is invalid"):
        read_snapshot_sources(owner, project, saved.snapshot_id)


def test_manifest_rejects_wrong_metadata_types_safely(tmp_path, monkeypatch):
    root = tmp_path / "snapshots"
    monkeypatch.setattr(settings, "project_snapshot_directory", str(root))
    owner, project = uuid4(), uuid4()
    saved = store_snapshot(owner, project, _snapshot(("main.py", "value = 1")))
    manifest_path = root / str(owner) / str(project) / str(saved.snapshot_id) / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["file_count"] = "1"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="manifest is invalid"):
        read_snapshot_manifest(owner, project)
    with pytest.raises(SnapshotValidationError, match="manifest is invalid"):
        read_snapshot_sources(owner, project, saved.snapshot_id)

def test_current_pointer_directory_is_not_a_missing_snapshot(tmp_path, monkeypatch):
    from uuid import uuid4
    from app.core.config import settings
    from app.services.project_snapshots import SnapshotValidationError, read_snapshot_manifest
    owner, project = uuid4(), uuid4()
    root = tmp_path / "snapshots"
    monkeypatch.setattr(settings, "project_snapshot_directory", str(root))
    pointer = root / str(owner) / str(project) / "CURRENT"
    pointer.mkdir(parents=True)
    with pytest.raises(SnapshotValidationError):
        read_snapshot_manifest(owner, project)
