"""TL05: conservative, bounded interpretation of persisted runner output.

These are reported counts, not independently authenticated test events. Never
run commands, read project source, modify jobs, or infer missing results.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

MAX_LOG_CHARS = 65_536
MAX_FAILURES = 200
MAX_NAME = 1024
MAX_DETAIL = 1000
MAX_COUNT = 10_000_000
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PYTEST_TERM = re.compile(r"^(?P<counts>\d+ [a-z]+(?:, \d+ [a-z]+)*) in \d+(?:\.\d+)?s(?: \([^\r\n]*\))?$")
PYTEST_KEYS = {"passed", "failed", "skipped", "error", "errors", "xfailed", "xpassed", "deselected", "warning", "warnings"}
NODE_LINE = re.compile(r"^(?:#|ℹ) (tests|suites|pass|fail|cancelled|skipped|todo) (\d+)$")
GO_OK = re.compile(r"^ok\s+(\S+)\s+(?:\d+(?:\.\d+)?s|\(cached\))(?:\s+coverage: .*)?$")
GO_FAIL = re.compile(r"^FAIL\s+(\S+)\s+(?:\d+(?:\.\d+)?s|\[build failed\]|\[setup failed\])$")
GO_EMPTY = re.compile(r"^\?\s+(\S+)\s+\[no test files\]$")


class ReportedCounts(BaseModel):
    passed: int
    failed: int
    skipped: int
    errors: int = 0
    xfailed: int = 0
    xpassed: int = 0
    deselected: int = 0
    cancelled: int = 0
    todo: int = 0


class Failure(BaseModel):
    name: str
    detail: str | None = None


class TestSummary(BaseModel):
    state: Literal["parsed", "unavailable"]
    format: Literal["pytest", "node_test", "go_packages"] | None = None
    unit: Literal["test", "package"] | None = None
    reason: str | None = None
    counts: ReportedCounts | None = None
    failures: list[Failure] = Field(default_factory=list)
    failure_list_complete: bool = False


class RunReport(BaseModel):
    job_id: UUID
    status: str
    runner: str
    timeout_seconds: int
    finished_at: datetime | None
    summary: TestSummary


class FailureChange(BaseModel):
    name: str
    before: str | None
    after: str | None
    detail_status: Literal["changed", "same", "unavailable"]


class Comparison(BaseModel):
    state: Literal["compared", "no_baseline", "unavailable"]
    reason: str | None = None
    baseline: RunReport | None = None
    delta: ReportedCounts | None = None
    failure_comparison_available: bool = False
    resolved: list[str] = Field(default_factory=list)
    introduced: list[str] = Field(default_factory=list)
    persistent: list[FailureChange] = Field(default_factory=list)


class JobAnalysis(BaseModel):
    project_id: UUID
    snapshot_id: UUID
    snapshot_sha256: str
    execution_target: Literal["saved_snapshot", "proposed_patch"]
    report: RunReport
    comparison: Comparison | None = None


def unavailable(reason: str) -> TestSummary:
    return TestSummary(state="unavailable", reason=reason)


def _reason_text(value: str) -> str | None:
    # Never compare an incomplete reason, nor treat a missing reason as equal.
    value = " ".join(value.split())
    if not value or len(value) > MAX_DETAIL:
        return None
    # Python memory addresses are volatile; leave actual assertion values intact.
    return re.sub(r"(?<= at )0x[0-9a-fA-F]+", "<address>", value)


def _valid_counts(counts: ReportedCounts) -> bool:
    return all(0 <= n <= MAX_COUNT for n in counts.model_dump().values())


def parse_pytest(lines: list[str]) -> TestSummary:
    # Only the final nonempty line is considered; progress lines are not counts.
    match = PYTEST_TERM.fullmatch(lines[-1].strip("= ")) if lines else None
    if not match:
        return unavailable("No recognized final pytest summary in recorded stdout.")
    values = {}
    for entry in match["counts"].split(", "):
        number, key = entry.split(" ")
        if key not in PYTEST_KEYS or len(number) > 8:
            return unavailable("Unsupported pytest summary fields.")
        key = {"error": "errors", "warning": "warnings"}.get(key, key)
        if key in values:
            return unavailable("Ambiguous pytest summary.")
        values[key] = int(number)
    # Warnings and deselection alone do not establish that tests ran.
    if not any(key in values for key in ("passed", "failed", "skipped", "errors", "xfailed", "xpassed")):
        return unavailable("No test outcomes reported by pytest.")
    counts = ReportedCounts(passed=values.get("passed", 0), failed=values.get("failed", 0),
        skipped=values.get("skipped", 0), errors=values.get("errors", 0),
        xfailed=values.get("xfailed", 0), xpassed=values.get("xpassed", 0),
        deselected=values.get("deselected", 0))
    if not _valid_counts(counts):
        return unavailable("Reported count exceeds the supported limit.")
    # Read only pytest's final short test summary, not traceback or progress text.
    headers = [i for i, line in enumerate(lines[:-1]) if re.fullmatch(r"=+ short test summary info =+", line.strip())]
    failures: list[Failure] = []
    seen = set()
    ambiguous = False
    if headers:
        for line in lines[headers[-1] + 1:-1]:
            if not line.startswith("FAILED "):
                continue
            name, _, detail = line[7:].partition(" - ")
            if not name or "::" not in name or len(name) > MAX_NAME or name in seen or len(failures) >= MAX_FAILURES:
                ambiguous = True
                continue
            seen.add(name)
            failures.append(Failure(name=name, detail=_reason_text(detail)))
    complete = (not ambiguous and len(failures) == counts.failed and counts.errors == 0
                and counts.xpassed == 0 and counts.deselected == 0)
    return TestSummary(state="parsed", format="pytest", unit="test", counts=counts,
                       failures=failures, failure_list_complete=complete)


def parse_node(lines: list[str]) -> TestSummary:
    # Node's test reporter (TAP or spec). Do not treat arbitrary npm/Jest output
    # as Node's summary. Only a contiguous footer is accepted.
    values = {}
    for line in reversed(lines):
        if not values and re.fullmatch(r"(?:#|ℹ) duration_ms \d+(?:\.\d+)?", line):
            continue
        match = NODE_LINE.fullmatch(line)
        if not match:
            break
        key, number = match.groups()
        if key in values or len(number) > 8:
            return unavailable("Ambiguous Node test summary.")
        values[key] = int(number)
    required = {"tests", "pass", "fail", "cancelled", "skipped", "todo"}
    if not required.issubset(values) or values["tests"] != sum(values[key] for key in required - {"tests"}):
        return unavailable("No consistent Node test reporter footer. Other npm reporters are not parsed.")
    counts = ReportedCounts(passed=values["pass"], failed=values["fail"], skipped=values["skipped"],
                           cancelled=values["cancelled"], todo=values["todo"])
    if not _valid_counts(counts):
        return unavailable("Reported count exceeds the supported limit.")
    return TestSummary(state="parsed", format="node_test", unit="test", counts=counts,
        reason="Node reporter counts only; individual test identities are not reliably available.")


def parse_go(lines: list[str]) -> TestSummary:
    # Existing go test ./... reports package outcomes, not total test cases.
    outcomes = {}
    errors = 0
    for line in lines:
        match = GO_OK.fullmatch(line) or GO_EMPTY.fullmatch(line) or GO_FAIL.fullmatch(line)
        if not match:
            continue
        name = match[1]
        if name in outcomes or len(name) > MAX_NAME or len(outcomes) >= MAX_COUNT:
            return unavailable("Ambiguous Go package output.")
        outcome = "passed" if line.startswith("ok") else "skipped" if line.startswith("?") else "failed"
        if outcome == "failed" and line.endswith(("[build failed]", "[setup failed]")):
            outcome = "errors"
            errors += 1
        outcomes[name] = outcome
    if not outcomes:
        return unavailable("No recognized Go package outcomes.")
    counts = ReportedCounts(passed=sum(v == "passed" for v in outcomes.values()),
        failed=sum(v == "failed" for v in outcomes.values()), skipped=sum(v == "skipped" for v in outcomes.values()), errors=errors)
    return TestSummary(state="parsed", format="go_packages", unit="package", counts=counts,
        failures=[Failure(name=k) for k, v in outcomes.items() if v == "failed"][:MAX_FAILURES],
        failure_list_complete=errors == 0 and counts.failed <= MAX_FAILURES,
        reason="Package counts only. Skipped packages have no test files; individual test totals are unknown.")


def summarize_job(job) -> TestSummary:
    if (job.status not in ("passed", "failed") or job.started_at is None or job.finished_at is None
            or job.cancel_requested_at is not None or job.cleanup_blocked_at is not None
            or job.lease_expires_at is not None or not job.worker_id or job.duration_ms is None
            or job.duration_ms < 0 or job.exit_code is None or (job.status == "passed") != (job.exit_code == 0)
            or (job.execution_target == "proposed_patch" and not job.candidate_claimed)):
        return unavailable("A completed, consistent worker result is required.")
    if job.stdout_truncated or job.stderr_truncated:
        return unavailable("Recorded output was truncated; counts and comparison cannot be verified.")
    if not job.stdout or len(job.stdout) > MAX_LOG_CHARS:
        return unavailable("Recorded stdout is missing or exceeds the analysis limit.")
    lines = [line.strip() if job.runner == "pytest" else line.rstrip() for line in ANSI.sub("", job.stdout).splitlines() if line.strip()]
    parser = {"pytest": parse_pytest, "npm": parse_node, "go": parse_go}.get(job.runner)
    if parser is None:
        return unavailable("Unsupported test runner.")
    result = parser(lines)
    if result.counts:
        counts = result.counts
        # Runner exit state must agree with reported outcomes. Pytest collection
        # errors and Node cancellations may fail independently of failed tests.
        reported_failure = bool(counts.failed or counts.errors or counts.cancelled)
        if (job.exit_code == 0 and reported_failure) or (job.exit_code != 0 and not reported_failure):
            return unavailable("Reported outcomes conflict with the recorded runner exit status.")
        if job.runner == "pytest" and job.exit_code not in (0, 1):
            result.failure_list_complete = False
    return result


def make_report(job) -> RunReport:
    return RunReport(job_id=job.id, status=job.status, runner=job.runner,
        timeout_seconds=job.timeout_seconds, finished_at=job.finished_at, summary=summarize_job(job))


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def compare_reports(candidate: RunReport, baseline: RunReport | None) -> Comparison:
    if baseline is None:
        return Comparison(state="no_baseline", reason="No prior saved-snapshot attempt with the same snapshot hash, runner and timeout.")
    before, after = baseline.summary, candidate.summary
    if (before.state != "parsed" or after.state != "parsed" or before.counts is None or after.counts is None
            or before.format != after.format or before.unit != after.unit):
        return Comparison(state="unavailable", baseline=baseline, reason="Both runs need compatible, complete reported counts. An older passing run is not substituted.")
    delta = ReportedCounts(**{key: value - before.counts.model_dump()[key] for key, value in after.counts.model_dump().items()})
    result = Comparison(state="compared", baseline=baseline, delta=delta)
    if not before.failure_list_complete or not after.failure_list_complete:
        result.reason = "Counts are comparable, but complete named failure sets are not available."
        return result
    old = {failure.name: failure.detail for failure in before.failures}
    new = {failure.name: failure.detail for failure in after.failures}
    result.failure_comparison_available = True
    result.resolved = sorted(old.keys() - new.keys())
    result.introduced = sorted(new.keys() - old.keys())
    result.persistent = [FailureChange(name=name, before=old[name], after=new[name],
        detail_status="unavailable" if old[name] is None or new[name] is None else "same" if old[name] == new[name] else "changed")
        for name in sorted(old.keys() & new.keys())]
    return result


def build_analysis(job, baseline=None) -> JobAnalysis:
    report = make_report(job)
    comparison = None
    if job.execution_target == "proposed_patch":
        if baseline is not None:
            if (baseline.execution_target != "saved_snapshot" or baseline.user_id != job.user_id
                    or baseline.project_id != job.project_id or baseline.snapshot_id != job.snapshot_id
                    or baseline.snapshot_sha256 != job.snapshot_sha256 or baseline.runner != job.runner
                    or baseline.timeout_seconds != job.timeout_seconds
                    or _aware(baseline.created_at) >= _aware(job.created_at)):
                raise ValueError("Invalid comparison baseline identity")
            baseline_report = make_report(baseline)
            if baseline.finished_at is None or _aware(baseline.finished_at) > _aware(job.created_at):
                comparison = Comparison(state="unavailable", baseline=baseline_report,
                    reason="The prior attempt had not finished before candidate submission.")
        else:
            baseline_report = None
        if comparison is None:
            comparison = compare_reports(report, baseline_report)
    return JobAnalysis(project_id=job.project_id, snapshot_id=job.snapshot_id, snapshot_sha256=job.snapshot_sha256,
                       execution_target=job.execution_target, report=report, comparison=comparison)
