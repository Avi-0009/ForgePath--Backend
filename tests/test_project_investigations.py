"""Project investigation reads only authenticated snapshot sources."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.v1.routes import project_investigations as routes
from app.schemas.code_review import CodeReviewResponse, ReviewFinding


class FakeDB:
    def __init__(self, project_id):
        self.project_id = project_id

    async def execute(self, statement):
        class Result:
            def scalar_one_or_none(inner):
                return self.project_id
        return Result()


def test_foreign_project_is_hidden_before_snapshot_access(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Must not read a foreign snapshot")

    monkeypatch.setattr(routes, "read_snapshot_manifest", forbidden)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(routes.list_investigation_files(
            uuid4(), SimpleNamespace(id=uuid4()), FakeDB(None),
        ))
    assert exc.value.status_code == 404


def test_lists_only_snapshot_files(monkeypatch):
    user_id, project_id, snapshot_id = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda u, p: SimpleNamespace(
        snapshot_id=snapshot_id, sha256="snapshot-sha",
    ))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda u, p, s: [
        ("app/main.py", "print('ok')"), ("tests/test_app.py", "assert True"),
    ])
    result = asyncio.run(routes.list_investigation_files(
        project_id, SimpleNamespace(id=user_id), FakeDB(project_id),
    ))
    assert result["files"] == ["app/main.py", "tests/test_app.py"]


def test_review_requires_exact_snapshot_path_and_does_not_call_ai(monkeypatch):
    project_id, snapshot_id = uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda u, p: SimpleNamespace(
        snapshot_id=snapshot_id, sha256="snapshot-sha",
    ))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda u, p, s: [("app/main.py", "print('ok')")])

    async def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected AI call")

    monkeypatch.setattr(routes, "review_code", forbidden)
    for path, status in [("../app/main.py", 400), ("app/no.py", 404)]:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(routes.investigate_project_file(
                project_id, routes.ProjectInvestigationRequest(
                    relative_path=path, expected_snapshot_id=snapshot_id,
                ),
                SimpleNamespace(id=uuid4()), FakeDB(project_id),
            ))
        assert exc.value.status_code == status


def test_review_uses_selected_source_and_bounded_related_context(monkeypatch):
    project_id, snapshot_id = uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda u, p: SimpleNamespace(
        snapshot_id=snapshot_id, sha256="snapshot-sha",
    ))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda u, p, s: [
        ("app/main.py", "def run():\n    return True"),
        ("tests/test_main.py", "assert run()"),
    ])
    captured = []

    async def fake_review(request, **kwargs):
        captured.append((request, kwargs))
        return CodeReviewResponse(summary="Okay", findings=[])

    monkeypatch.setattr(routes, "review_code", fake_review)
    result = asyncio.run(routes.investigate_project_file(
        project_id, routes.ProjectInvestigationRequest(
            relative_path="app/main.py", expected_snapshot_id=snapshot_id,
        ),
        SimpleNamespace(id=uuid4()), FakeDB(project_id),
    ))
    assert result.relative_path == "app/main.py"
    assert captured[0][0].code == "def run():\n    return True"
    assert result.review.summary == "Okay"


@pytest.mark.parametrize(("evidence", "expected"), [
    ("for line in lines:\n    inventory.reserve(line)", (3, 4)),
    ("inventory.reserve(line)", (None, None)),
    ("inventory.restore(line)", (None, None)),
    ("reserve(line)", (None, None)),
])
def test_file_investigation_derives_lines_from_unique_selected_source(monkeypatch, evidence, expected):
    project_id, snapshot_id = uuid4(), uuid4()
    source = (
        "def checkout(lines):\r\n"
        "    check(lines)\r\n"
        "    for line in lines:\r\n"
        "        inventory.reserve(line)\r\n"
        "    inventory.reserve(line)\r\n"
    )
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: SimpleNamespace(
        snapshot_id=snapshot_id, sha256="snapshot-sha",
    ))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda *_: [
        ("checkout.py", source), ("related.py", "inventory.restore(line)"),
    ])

    async def fake_review(*args, **kwargs):
        return CodeReviewResponse(summary="Checkout review", findings=[ReviewFinding(
            severity="high", category="correctness", title="Partial inventory reservation",
            line_start=1, line_end=2, evidence=evidence, explanation="A later reservation can fail.",
        )])

    monkeypatch.setattr(routes, "review_code", fake_review)
    result = asyncio.run(routes.investigate_project_file(
        project_id, routes.ProjectInvestigationRequest(
            relative_path="checkout.py", expected_snapshot_id=snapshot_id,
        ),
        SimpleNamespace(id=uuid4()), FakeDB(project_id),
    ))
    finding = result.review.findings[0]
    assert (finding.line_start, finding.line_end) == expected
    if expected[0] is not None:
        assert finding.evidence == "    for line in lines:\n        inventory.reserve(line)"


def test_review_rejects_snapshot_mismatch_before_ai(monkeypatch):
    project_id, snapshot_id = uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: SimpleNamespace(
        snapshot_id=snapshot_id, sha256="snapshot-sha",
    ))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda *_: [
        ("app/main.py", "print('ok')"),
    ])

    async def forbidden(*_args, **_kwargs):
        raise AssertionError("A stale request must not call AI")

    monkeypatch.setattr(routes, "review_code", forbidden)
    with pytest.raises(HTTPException) as error:
        asyncio.run(routes.investigate_project_file(
            project_id,
            routes.ProjectInvestigationRequest(
                relative_path="app/main.py", expected_snapshot_id=uuid4(),
            ),
            SimpleNamespace(id=uuid4()), FakeDB(project_id),
        ))
    assert error.value.status_code == 409


def test_review_rechecks_snapshot_after_ai(monkeypatch):
    project_id, snapshot_id = uuid4(), uuid4()
    manifests = iter([
        SimpleNamespace(snapshot_id=snapshot_id, sha256="old-sha"),
        SimpleNamespace(snapshot_id=uuid4(), sha256="new-sha"),
    ])
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: next(manifests))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda *_: [
        ("app/main.py", "print('ok')"),
    ])

    async def reviewed(*_args, **_kwargs):
        return CodeReviewResponse(summary="Old snapshot", findings=[])

    monkeypatch.setattr(routes, "review_code", reviewed)
    with pytest.raises(HTTPException) as error:
        asyncio.run(routes.investigate_project_file(
            project_id,
            routes.ProjectInvestigationRequest(
                relative_path="app/main.py", expected_snapshot_id=snapshot_id,
            ),
            SimpleNamespace(id=uuid4()), FakeDB(project_id),
        ))
    assert error.value.status_code == 409


def test_long_task_description_is_bounded_only_for_related_search(monkeypatch):
    project_id, snapshot_id = uuid4(), uuid4()
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: SimpleNamespace(
        snapshot_id=snapshot_id, sha256="snapshot-sha",
    ))
    monkeypatch.setattr(routes, "read_snapshot_sources", lambda *_: [
        ("app/main.py", "def run():\n    return True"),
        ("app/helper.py", "def helper():\n    return True"),
    ])
    captured = []

    async def reviewed(request, **_kwargs):
        captured.append(request)
        return CodeReviewResponse(summary="Reviewed", findings=[])

    monkeypatch.setattr(routes, "review_code", reviewed)
    description = "architecture " * 150
    result = asyncio.run(routes.investigate_project_file(
        project_id,
        routes.ProjectInvestigationRequest(
            relative_path="app/main.py", expected_snapshot_id=snapshot_id,
            task_description=description,
        ),
        SimpleNamespace(id=uuid4()), FakeDB(project_id),
    ))
    assert result.review.summary == "Reviewed"
    assert captured[0].task_description == description
