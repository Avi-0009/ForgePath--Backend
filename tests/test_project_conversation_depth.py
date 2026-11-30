"""Regression tests for richer, bounded and provider-independent conversation turns."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException

from app.api.v1.routes import project_conversations as routes
from app.services.project_conversations import prior_retrieval_query
from app.services.project_investigation_answer import validate_investigation_answer
from app.services.project_investigation_context import is_project_question
from app.services.project_investigation_engine import (
    CONVERSATION_CONTEXT_CHARS, CONVERSATION_EXCERPT_CHARS,
    build_investigation_context, public_context_preview,
)


def test_small_snapshot_is_fully_supplied_and_preview_contains_no_source():
    sources = [("main.py", "print('hello')\n"), ("README.md", "Demo project.\n"),
               ("settings.json", '{"active":true}\n'), ("empty.py", " \n")]
    context = build_investigation_context(sources, "Explain this codebase", 10, conversation_depth=True)
    assert {x["path"]: x["excerpt"] for x in context["files"]} == dict(sources[:3])
    assert all(x["start_line"] == 1 for x in context["files"])
    assert all("excerpt" not in x for x in public_context_preview(context)["selected_files"])


def test_depth_expands_excerpts_but_respects_budget_and_selected_file_limit():
    sources = [(f"src/module_{i}.ts", "export const refresh = () => true;\n" * 1000) for i in range(15)]
    context = build_investigation_context(sources, "refresh implementation", 10, conversation_depth=True)
    assert len(context["files"]) == 10
    assert 26_000 < context["context_chars"] <= CONVERSATION_CONTEXT_CHARS
    assert all(0 < len(x["excerpt"]) <= CONVERSATION_EXCERPT_CHARS for x in context["files"])
    assert all(x["excerpt"] in dict(sources)[x["path"]] for x in context["files"])


def test_explicit_topic_switch_does_not_pollute_retrieval_with_old_topic():
    history = [{"question": "Explain authentication and login"}]
    assert prior_retrieval_query("Explain Docker worker isolation", history) == "Explain Docker worker isolation"
    assert "authentication" in prior_retrieval_query("What about that function?", history)
    assert "authentication" in prior_retrieval_query("What about failure retries?", history)


def test_scope_supports_natural_overview_and_short_followup():
    sources = [("main.py", "print(1)\n")]
    assert is_project_question("What is the purpose?", sources)
    assert is_project_question("Why?", sources, has_history=True)
    assert is_project_question("Show me an example", sources, has_history=True)
    assert not is_project_question("Write a poem about the weather", sources, has_history=True)


def test_long_answer_is_not_truncated_to_legacy_summary_limit_and_blank_is_rejected():
    context = build_investigation_context([("main.py", "print(1)\n")], "Explain this codebase", 1)
    long_summary = "A detailed source-supported explanation. " * 100
    data = {"summary": long_summary, "findings": [], "evidence_links": [], "gaps": [], "follow_up_questions": []}
    assert validate_investigation_answer(json.dumps(data), context, summary_limit=6000)["summary"] == long_summary.strip()
    data["summary"] = "   "
    assert validate_investigation_answer(json.dumps(data), context) is None


@pytest.fixture
def conversation(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGEPATH_CONVERSATION_DB", str(tmp_path / "history.sqlite3"))
    monkeypatch.setattr(routes.settings, "forgepath_investigation_require_byok", False)
    owner, project = SimpleNamespace(id=uuid4()), uuid4()
    manifest = SimpleNamespace(snapshot_id=uuid4(), sha256="test-sha", file_count=2)
    sources = [("main.py", "def main():\n    return 1\n"), ("README.md", "Example project.\n")]
    async def owned(project_id, user, db):
        assert project_id == project and user.id == owner.id
        return manifest, sources
    monkeypatch.setattr(routes, "_owned_sources", owned)
    monkeypatch.setattr(routes, "read_snapshot_manifest", lambda *_: manifest)
    created = asyncio.run(routes.conversations_create(project, routes.NewConversation(expected_snapshot_id=manifest.snapshot_id), owner, object()))
    return owner, project, manifest, UUID(created["id"])


def request():
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(workspace_indexing_service=None)))


def payload(manifest, **kwargs):
    return routes.ConversationRunRequest(question="Explain this codebase", expected_snapshot_id=manifest.snapshot_id, expected_revision=0, **kwargs)


def good_answer():
    return SimpleNamespace(text=json.dumps({"summary": "The main function returns one.", "findings": [],
        "evidence_links": [{"path": "main.py", "quote": "return 1", "explanation": "The return value."}],
        "gaps": [], "follow_up_questions": []}))


def test_invalid_output_retries_once_and_saves_one_turn(monkeypatch, conversation):
    owner, project, manifest, thread = conversation
    calls = []
    async def complete(**kwargs):
        calls.append(kwargs)
        assert kwargs["max_output_tokens"] == 8192
        return SimpleNamespace(text="not JSON") if len(calls) == 1 else good_answer()
    monkeypatch.setattr(routes, "generate_completion", complete)
    result = asyncio.run(routes.conversations_message(project, thread, payload(manifest), request(), owner, object()))
    assert result["ai_calls"] == 2 and result["revision"] == 1
    assert result["turn"]["report"]["completion_calls"] == 2
    assert result["turn"]["report"]["evidence_links"][0]["quote"] == "return 1"
    assert len(asyncio.run(routes.conversations_get(project, thread, owner, object()))["turns"]) == 1


@pytest.mark.parametrize("status,attempts", [(409, 0), (502, 1)])
def test_semantic_failure_continues_with_verified_local_sources(monkeypatch, conversation, status, attempts):
    owner, project, manifest, thread = conversation
    async def broken(*args):
        raise HTTPException(status, "unavailable")
    async def complete(**kwargs):
        assert "return 1" in kwargs["prompt"]
        return good_answer()
    monkeypatch.setattr(routes, "_verified_semantic_hits", broken)
    monkeypatch.setattr(routes, "generate_completion", complete)
    result = asyncio.run(routes.conversations_message(project, thread, payload(manifest, use_semantic_index=True), request(), owner, object()))
    report = result["turn"]["report"]
    assert report["semantic_warning"] and not report["semantic_index_used"]
    assert report["embedding_query_calls"] == attempts
    assert result["ai_calls"] == 1 + attempts


def test_byok_only_mode_rejects_missing_choice_before_completion(monkeypatch, conversation):
    owner, project, manifest, thread = conversation
    monkeypatch.setattr(routes.settings, "forgepath_investigation_require_byok", True)
    monkeypatch.setattr(routes, "get_user_ai_choice", lambda: None)
    async def forbidden(**kwargs):
        pytest.fail("Do not use a shared provider key")
    monkeypatch.setattr(routes, "generate_completion", forbidden)
    with pytest.raises(HTTPException) as err:
        asyncio.run(routes.conversations_message(project, thread, payload(manifest), request(), owner, object()))
    assert err.value.status_code == 409
    assert asyncio.run(routes.conversations_get(project, thread, owner, object()))["revision"] == 0
