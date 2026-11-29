"""Past paths can guide selection but must never synthesize new source evidence."""
from app.services.project_investigation_engine import build_investigation_context, public_context_preview


def test_follow_up_retains_verified_project_file_path_only():
    sources = [
        ("src/auth.py", "def validate_token(token):\n    return bool(token)\n"),
        ("src/other.py", "def process_image(path):\n    return path\n"),
        ("tests/test_auth.py", "from src.auth import validate_token\ndef test_token():\n    assert validate_token('valid')\n"),
    ]
    result = build_investigation_context(
        sources, "What tests cover that implementation?", 3,
        continuity_paths=["src/auth.py", "private/never-uploaded.py"],
    )
    names = [item["path"] for item in result["files"]]
    assert "src/auth.py" in names
    assert "private/never-uploaded.py" not in names
    assert all(item["excerpt"] in dict(sources)[item["path"]] for item in result["files"])
    assert all("excerpt" not in item for item in public_context_preview(result)["selected_files"])


def test_source_file_limit_still_applies_to_long_conversation():
    sources = [(f"src/file_{i}.py", f"def function_{i}():\n    return {i}\n") for i in range(25)]
    result = build_investigation_context(
        sources, "Which functions exist in source files?", 10,
        continuity_paths=[f"src/file_{i}.py" for i in range(20)],
    )
    assert len(result["files"]) <= 10
    assert result["context_chars"] <= 26_000


def test_general_question_selects_entry_configuration_and_relationships():
    sources = [
        ("README.md", "An example API for private projects."),
        ("pyproject.toml", "[project]\nname='example'\ndependencies=['fastapi']"),
        ("app/main.py", "from app.routes import router\napp = router"),
        ("app/routes.py", "from app.services.projects import list_projects\nrouter = list_projects"),
        ("app/services/projects.py", "def list_projects():\n    return []"),
    ]
    result = build_investigation_context(
        sources, "Explain what this codebase does and how its parts connect", 5,
    )
    paths = [item["path"] for item in result["files"]]
    assert "app/main.py" in paths
    assert "pyproject.toml" in paths
    assert result["fallback_used"] is True
    assert result["context_status"] == "ready"
    assert "structure" in result["selection_method"]
    assert result["graph_edges"] >= 2


def test_conversational_codebase_overview_question_has_usable_context():
    sources = [
        ("package.json", '{"scripts":{"dev":"vite"}}'),
        ("src/main.tsx", "import App from './App'\nrender(<App />)"),
        ("src/App.tsx", "export const App = () => <main>ForgePath</main>"),
    ]
    result = build_investigation_context(
        sources,
        "Can you please check this codebase and tell me what are these codes about? "
        "Like what are we doing?",
        5,
    )
    assert result["context_status"] == "ready"
    assert result["files"]
    assert "src/main.tsx" in {item["path"] for item in result["files"]}


def test_empty_sources_return_explicit_empty_context_without_invented_files():
    result = build_investigation_context(
        [("src/empty.py", "  \n")], "Explain this codebase", 5,
    )
    assert result["files"] == []
    assert result["context_status"] == "empty"
    assert result["context_chars"] == 0
