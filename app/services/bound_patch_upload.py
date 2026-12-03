"""Optional exact approved-patch precondition for snapshot publication."""
import asyncio
import hashlib
import re
from uuid import UUID

from fastapi import HTTPException

from app.services.project_snapshots import read_snapshot_sources, SnapshotConfigurationError, SnapshotValidationError
from app.services.test_execution.repair_workflow import require_repair_export


def parse_patch_precondition(value, expected_snapshot_id):
    if value is None:
        return None
    try:
        task_id, digest = value.split(":", 1)
        if expected_snapshot_id is None or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError
        return UUID(task_id), digest
    except (ValueError, AttributeError):
        raise HTTPException(400, "Invalid approved patch upload precondition") from None


def exact_approved_overlay(task, base, uploaded, digest):
    """Mirror the existing approved-application integrity contract."""
    patch = task.patch
    original = base.get(task.path)
    proposed = patch.get("proposed_code")
    if (not isinstance(original, str) or not isinstance(proposed, str)
            or patch.get("relative_path") != task.path or original == proposed
            or hashlib.sha256(original.encode("utf-8")).hexdigest() != patch.get("original_sha256")
            or hashlib.sha256(proposed.encode("utf-8")).hexdigest() != digest):
        return False
    return uploaded == {**base, task.path: proposed}


async def verify_bound_patch_upload(db, owner, project_id, current, tasks, sources, precondition):
    """Run under existing project/approved-task row locks, before staging.

    Require the approved task to still match, revalidate tested-repair evidence,
    and permit only the exact approved overlay of the immutable base snapshot.
    Normal repository snapshot uploads remain backward compatible.
    """
    task_id, digest = precondition
    task = next((row for row in tasks if row.id == task_id), None)
    if (current is None or task is None or task.patch_status != "approved"
            or task.snapshot_id != current.snapshot_id or not isinstance(task.patch, dict)
            or task.patch.get("proposed_sha256") != digest):
        raise HTTPException(409, "The approved patch or its base snapshot changed. No snapshot was synchronized.")
    try:
        await require_repair_export(db, owner, project_id, task)
        base_rows = await asyncio.to_thread(read_snapshot_sources, owner, project_id, current.snapshot_id, read_only=True)
        base = dict(base_rows)
        rows = list(sources)
        uploaded = dict(rows)
        if (len(base) != len(base_rows) or len(uploaded) != len(rows)
                or not exact_approved_overlay(task, base, uploaded, digest)):
            raise ValueError("Uploaded source is not the exact approved overlay.")
    except (SnapshotConfigurationError, SnapshotValidationError, OSError, ValueError, KeyError):
        raise HTTPException(409, "The exact approved source transition could not be verified. No snapshot was synchronized.") from None
