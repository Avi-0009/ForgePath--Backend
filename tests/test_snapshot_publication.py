"""Real temporary filesystem tests for the commit-decision protocol."""
from uuid import uuid4

import pytest

from app.services import snapshot_publication as pub


def stage(directory, *, previous=True):
    base = uuid4() if previous else None
    candidate = uuid4()
    if base:
        (directory / str(base)).mkdir()
        pub.atomic_text(directory / "CURRENT", str(base))
    (directory / str(candidate)).mkdir()
    pub.begin_publication(directory, base, candidate)
    return base, candidate


@pytest.mark.parametrize("previous", [False, True])
def test_confirmed_rollback_preserves_current(tmp_path, previous):
    base, candidate = stage(tmp_path, previous=previous)
    assert pub.read_pointer(tmp_path) == base
    with pytest.raises(pub.PublicationError):
        pub.require_no_pending(tmp_path)
    assert not pub.finish_publication(tmp_path, base, lambda _: pytest.fail("Uncommitted candidate was verified"))
    assert pub.read_pointer(tmp_path) == base
    assert pub.read_pending(tmp_path) is None
    assert (tmp_path / str(candidate)).is_dir()


@pytest.mark.parametrize("previous", [False, True])
def test_commit_then_crash_recovers_projection(tmp_path, previous):
    base, candidate = stage(tmp_path, previous=previous)
    assert pub.read_pointer(tmp_path) == base
    seen = []
    assert pub.finish_publication(tmp_path, candidate, seen.append)
    assert seen == [candidate]
    assert pub.read_pointer(tmp_path) == candidate
    assert pub.read_pending(tmp_path) is None
    if base:
        assert (tmp_path / str(base)).is_dir()


def test_crash_after_pointer_replacement_is_idempotent(tmp_path):
    base, candidate = stage(tmp_path)
    pub.atomic_text(tmp_path / "CURRENT", str(candidate))
    assert pub.finish_publication(tmp_path, candidate, lambda _: None)
    assert pub.read_pending(tmp_path) is None
    assert pub.read_pointer(tmp_path) == candidate
    assert (tmp_path / str(base)).is_dir()


def test_failed_candidate_verification_keeps_journal(tmp_path):
    base, candidate = stage(tmp_path)
    def fail(_):
        raise OSError("missing source")
    with pytest.raises(OSError):
        pub.finish_publication(tmp_path, candidate, fail)
    assert pub.read_pointer(tmp_path) == base
    assert pub.read_pending(tmp_path).candidate == candidate


def test_mismatched_commit_decision_fails_closed(tmp_path):
    base, candidate = stage(tmp_path)
    with pytest.raises(pub.PublicationError):
        pub.finish_publication(tmp_path, uuid4(), lambda _: None)
    assert pub.read_pointer(tmp_path) == base
    assert pub.read_pending(tmp_path).candidate == candidate


def test_pointer_write_failure_preserves_recoverable_journal(tmp_path, monkeypatch):
    base, candidate = stage(tmp_path)
    original = pub.atomic_text
    def fail_pointer(path, value):
        if path.name == "CURRENT":
            raise OSError("disk unavailable")
        return original(path, value)
    monkeypatch.setattr(pub, "atomic_text", fail_pointer)
    with pytest.raises(OSError):
        pub.finish_publication(tmp_path, candidate, lambda _: None)
    assert pub.read_pointer(tmp_path) == base
    assert pub.read_pending(tmp_path).candidate == candidate
    monkeypatch.setattr(pub, "atomic_text", original)
    assert pub.finish_publication(tmp_path, candidate, lambda _: None)
    assert pub.read_pointer(tmp_path) == candidate


def test_corrupt_journal_never_activates_snapshot(tmp_path):
    (tmp_path / pub.PENDING_NAME).write_text('{"candidate":"../escape"}')
    with pytest.raises(pub.PublicationError):
        pub.require_no_pending(tmp_path)
    with pytest.raises(pub.PublicationError):
        pub.finish_publication(tmp_path, uuid4(), lambda _: None)
