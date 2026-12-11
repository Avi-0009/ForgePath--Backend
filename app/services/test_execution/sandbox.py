
"""Development-only Docker isolation adapter.

Do not run Docker directly from a public API host.
"""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import uuid4

from app.core.config import settings
from app.services.workspace import (
    EXCLUDED_DIRECTORIES,
    WorkspaceAccessDenied,
    WorkspaceBinaryFile,
    WorkspaceFileTooLarge,
    read_configured_workspace_file,
)

MAX_SNAPSHOT_FILES = 1000
MAX_SNAPSHOT_BYTES = 20 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024

DOCKER_IMAGE = "forgepath-pytest-sandbox:dev"

SANDBOX_RUNNERS = {
    "pytest": (
        DOCKER_IMAGE,
        "python -m pytest -q -p no:cacheprovider",
    ),
    "npm": (
        "forgepath-npm-sandbox:dev",
        "npm test",
    ),
    "go": (
        "forgepath-go-sandbox:dev",
        "mkdir -p /work/.go-tmp && go test ./...",
    ),
}


class SandboxError(Exception):
    """Sandbox creation or execution failed; no host execution is permitted."""


class SandboxCleanupError(SandboxError):
    """Container termination or removal has not been verified."""


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int | None
    timed_out: bool
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    cancelled: bool = False


class _Capture:
    def __init__(self):
        self.data = bytearray()
        self.truncated = False

    def consume(self, stream):
        try:
            while True:
                chunk = stream.read(8192)

                if not chunk:
                    break

                remaining = MAX_OUTPUT_BYTES - len(self.data)

                if remaining > 0:
                    self.data.extend(chunk[:remaining])

                if len(chunk) > remaining:
                    self.truncated = True

        except (OSError, ValueError):
            pass

    def text(self):
        return self.data.decode("utf-8", errors="replace")


def _snapshot(source: Path, target: Path) -> None:
    """Copy only securely read, eligible text files. Reject links/junctions."""
    count = total = 0

    for current, dirs, files in os.walk(source, followlinks=False):
        current_path = Path(current)
        safe_dirs = []

        for name in dirs:
            candidate = current_path / name
            is_junction = getattr(candidate, "is_junction", None)

            if (
                name.lower() not in EXCLUDED_DIRECTORIES
                and not candidate.is_symlink()
                and not (is_junction and is_junction())
            ):
                safe_dirs.append(name)

        dirs[:] = safe_dirs

        for name in files:
            path = current_path / name
            is_junction = getattr(path, "is_junction", None)

            if path.is_symlink() or (is_junction and is_junction()):
                continue

            relative = path.relative_to(source).as_posix()

            try:
                item = read_configured_workspace_file(
                    workspace_root=source,
                    relative_path=relative,
                )

            except (WorkspaceAccessDenied, WorkspaceBinaryFile):
                continue

            except WorkspaceFileTooLarge as exc:
                raise SandboxError(
                    "A source file exceeds the sandbox snapshot limit."
                ) from exc

            except Exception as exc:
                raise SandboxError(
                    "Unable to safely snapshot the project."
                ) from exc

            count += 1
            total += item.size_bytes

            if (
                count > MAX_SNAPSHOT_FILES
                or total > MAX_SNAPSHOT_BYTES
            ):
                raise SandboxError(
                    "Project exceeds sandbox snapshot limits."
                )

            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(item.content, encoding="utf-8")

    if count == 0:
        raise SandboxError("No eligible project files were found.")


def _docker_environment() -> dict[str, str]:
    """Pass only a restricted environment to Docker CLI."""
    allowed = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "PATHEXT",
        "TEMP",
        "TMP",
    }

    return {
        key: value
        for key, value in os.environ.items()
        if key.upper() in allowed
    }


def _verify_container_cleanup(name: str) -> None:
    """Remove the sandbox container and verify that it no longer exists."""
    environment = _docker_environment()

    try:
        subprocess.run(
            ["docker", "rm", "-f", name],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )

        result = subprocess.run(
            ["docker", "container", "inspect", name],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )

    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxCleanupError(
            "Sandbox cleanup could not be verified."
        ) from exc

    if result.returncode == 0:
        raise SandboxCleanupError(
            "Sandbox container still exists after cleanup."
        )

    error = result.stderr.decode(
        "utf-8",
        errors="replace",
    ).lower()

    if (
        "no such object" not in error
        and "no such container" not in error
    ):
        raise SandboxCleanupError(
            "Docker could not confirm sandbox removal."
        )


def run_in_sandbox(
    *,
    workspace_root: Path,
    runner: str,
    timeout_seconds: int,
) -> SandboxResult:
    """Copy a legacy allowlisted workspace and execute inside the sandbox."""
    if runner not in SANDBOX_RUNNERS:
        raise SandboxError(
            f"Sandboxed {runner} execution is not yet configured."
        )

    with tempfile.TemporaryDirectory(prefix="forgepath-snapshot-") as tmp:
        snapshot = Path(tmp) / "src"
        snapshot.mkdir()
        _snapshot(workspace_root, snapshot)
        return _run_prepared_snapshot(
            snapshot=snapshot, runner=runner, timeout_seconds=timeout_seconds,
        )


def _run_prepared_snapshot(
    *,
    snapshot: Path,
    runner: str,
    timeout_seconds: int,
    streamed: bool = False,
    container_name: str | None = None,
    should_cancel: Callable[[], bool] | None = None,
    heartbeat: Callable[[], None] | None = None,
) -> SandboxResult:
    """Execute a private, server-prepared source copy, never a client path."""
    if not 1 <= timeout_seconds <= 600:
        raise ValueError("timeout_seconds must be between 1 and 600.")
    configuration = SANDBOX_RUNNERS.get(runner)

    if configuration is None:
        raise SandboxError(
            f"Sandboxed {runner} execution is not yet configured."
        )

    image, test_command = configuration
    if runner == "pytest" and settings.project_test_pytest_image_id is not None:
        image = settings.project_test_pytest_image_id

    memory_limit = "768m" if runner == "go" else "512m"
    workspace_limit = "384m" if runner == "go" else "128m"

    name = container_name or f"forgepath-test-{uuid4().hex}"
    if should_cancel and should_cancel():
        return SandboxResult(None, False, "", "", False, False, cancelled=True)

    archive = None
    if streamed:
        # Transfer the verified source copy over stdin. The private volume also
        # contains other accounts' snapshots and must never be mounted here.
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            for source in sorted(snapshot.rglob("*")):
                if not source.is_file() or source.is_symlink():
                    continue
                info = tarfile.TarInfo(source.relative_to(snapshot).as_posix())
                info.size = source.stat().st_size
                info.mode = 0o644
                with source.open("rb") as data:
                    tar.addfile(info, data)
        if archive.tell() > MAX_SNAPSHOT_BYTES + 2 * 1024 * 1024:
            raise SandboxError("Snapshot archive exceeds the sandbox limit.")
        archive.seek(0)

    command = [
        "docker",
        "run",
        "--rm",
        "--pull",
        "never",
        "--name",
        name,
        *(["--interactive"] if streamed else []),
        "--network",
        "none",
        "--cgroupns",
        "private",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "64",
        "--memory",
        memory_limit,
        "--cpus",
        "1",
        "--memory-swap",
        memory_limit,
        "--ulimit",
        "nofile=256:256",
        "--init",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m,mode=1777",
        "--tmpfs",
        f"/work:rw,exec,nosuid,nodev,size={workspace_limit},mode=1777"
        if runner == "go"
        else f"/work:rw,nosuid,size={workspace_limit},mode=1777",
        *([] if streamed else ["--mount", f"type=bind,source={snapshot.resolve()},target=/source,readonly"]),
        "--workdir",
        "/work",
        "--env",
        "CI=true",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        image,
        "/bin/sh",
        "-c",
        (
            ("tar -xf - -C /work && " if streamed else "cp -R /source/. /work/ && ")
            + test_command
        ),
    ]

    # Staging and archiving can outlive a lease. Recheck it and cancellation
    # immediately before launching Docker, even for a very short command.
    if heartbeat:
        heartbeat()
        if should_cancel and should_cancel():
            return SandboxResult(None, False, "", "", False, False, cancelled=True)

    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE if streamed else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            env=_docker_environment(),
        )

    except (OSError, FileNotFoundError) as exc:
        raise SandboxError(
            "Docker is unavailable; tests were not executed."
        ) from exc

    out = _Capture()
    err = _Capture()

    threads = [
        threading.Thread(
            target=out.consume,
            args=(proc.stdout,),
            daemon=True,
        ),
        threading.Thread(
            target=err.consume,
            args=(proc.stderr,),
            daemon=True,
        ),
    ]

    for thread in threads:
        thread.start()

    writer = None
    if archive is not None:
        def send_archive():
            try:
                while chunk := archive.read(8192):
                    proc.stdin.write(chunk)
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
        writer = threading.Thread(target=send_archive, daemon=True)
        writer.start()

    timed_out = False
    cancelled = False

    try:
        deadline = time.monotonic() + timeout_seconds
        while proc.poll() is None:
            if heartbeat:
                heartbeat()
            if should_cancel and should_cancel():
                cancelled = True
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                proc.wait(timeout=min(1, max(0.01, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
        if timed_out or cancelled:
            _verify_container_cleanup(name)
            proc.kill()
            proc.wait(timeout=5)

    finally:
        cleanup_error = None
        # A failed heartbeat or an interrupted run must not leave a live CLI
        # capable of starting a container after the final removal check.
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                cleanup_error = SandboxCleanupError("Docker client termination could not be verified.")

        try:
            _verify_container_cleanup(name)

        except SandboxError as exc:
            cleanup_error = SandboxCleanupError("Sandbox cleanup could not be verified.")
            cleanup_error.__cause__ = exc

        for thread in threads:
            thread.join(timeout=4)

        if writer is not None:
            writer.join(timeout=4)

        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()

        if cleanup_error is not None:
            raise cleanup_error

    if not timed_out and proc.returncode in (125, 126, 127):
        raise SandboxError(
            "Docker failed to start or run the sandbox image."
        )

    return SandboxResult(
        exit_code=None if timed_out or cancelled else proc.returncode,
        timed_out=timed_out,
        stdout=out.text(),
        stderr=err.text(),
        stdout_truncated=out.truncated,
        stderr_truncated=err.truncated,
        cancelled=cancelled,
    )
