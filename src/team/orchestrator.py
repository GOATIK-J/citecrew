"""Orchestrator: plan -> parallel researchers -> write -> verify -> repair.

run(question, config) -> Result. It never raises for expected failures: budget
exhaustion, a bad plan, or a failed worker all come back as a Result with
status "partial" or "failed" and a reason.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from .budget import BudgetExceeded
from .handoff import TransientError, handoff
from .memory import Memory
from .plan import PlanError, parse_plan
from .prompts import (
    WRITER_SYSTEM,
    planner_messages,
    planner_system,
    revision_user,
    writer_user,
)
from .researcher import make_worker
from .team_llm import TeamLLM
from .toolbox import ToolBox
from .verify import check_report


@dataclass
class Config:
    team_llm: TeamLLM
    toolbox: ToolBox
    max_tasks: int = 5
    min_tasks: int = 2
    handoff_retries: int = 1
    max_revisions: int = 2
    min_overlap: float = 0.3
    max_workers: int = 4
    retry_sleep: float = 1.0  # seconds between planner/writer retries on TransientError
    on_event: Optional[Callable[[dict], None]] = None
    mode: str = "live"  # "live" or "fake": recorded in the result so demos are never mistaken for real runs


@dataclass
class Result:
    question: str
    mode: str = "live"
    status: str = "complete"  # complete | partial | failed
    partial: bool = False
    degraded: bool = False  # failing sentences had to be dropped
    reason: Optional[str] = None
    plan: list = field(default_factory=list)
    tasks: list = field(default_factory=list)  # handoff results
    report: str = ""
    sources: list = field(default_factory=list)
    verification: dict = field(default_factory=lambda: {"ok": False, "sentences": [], "counts": {}})
    budget: dict = field(default_factory=dict)
    tool_stats: dict = field(default_factory=dict)
    revisions: int = 0
    trace: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class _Trace:
    def __init__(self, on_event):
        self.events, self._lock, self._t0, self._on_event = [], threading.Lock(), time.time(), on_event

    def add(self, **event):
        event = {"t": round(time.time() - self._t0, 2), **event}
        with self._lock:
            self.events.append(event)
        if self._on_event:
            try:
                self._on_event(event)
            except Exception:  # noqa: BLE001 - a broken UI callback must not kill the run
                pass


# ------------------------------------------------------------------ helpers
def _ask_retry(cfg, agent, system, messages, attempts=3):
    """team_llm.ask with a small retry loop for transient API errors."""
    for attempt in range(1, attempts + 1):
        try:
            return cfg.team_llm.ask(agent, system, messages)
        except TransientError:
            if attempt == attempts:
                raise
            time.sleep(cfg.retry_sleep * attempt)


def _make_plan(cfg, question, trace):
    system = planner_system(cfg.max_tasks)
    error, previous = None, None
    for attempt in (1, 2):
        reply = _ask_retry(cfg, "planner", system, planner_messages(question, previous, error))
        try:
            plan = parse_plan(reply["text"], cfg.max_tasks, cfg.min_tasks)
            trace.add(event="plan", attempt=attempt, tasks=[t["question"] for t in plan])
            return plan
        except PlanError as exc:
            error, previous = str(exc), reply["text"]
            trace.add(event="plan_error", attempt=attempt, error=error)
    raise PlanError(error)


def _bullet_only(line):
    return bool(re.fullmatch(r"\s*(?:[-*+]|\d+[.)])\s*", line))


def drop_failing(report, check):
    """Remove every sentence that did not verify, then tidy empty bullets and headings."""
    out = report
    for s in check["sentences"]:
        if s["status"] != "ok":
            out = out.replace(s["text"], "", 1)
    lines = [ln.rstrip() for ln in out.splitlines() if not _bullet_only(ln)]
    kept = []
    for i, ln in enumerate(lines):
        m = re.match(r"^(#+)\s", ln)
        if m and len(m.group(1)) >= 2:
            nxt = next((x for x in lines[i + 1 :] if x.strip()), None)
            if nxt is None or nxt.startswith("#"):
                continue  # section with no sentences left
        kept.append(ln)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    if text and all(ln.startswith("#") or not ln.strip() for ln in text.splitlines()):
        return ""  # only headings left
    return text


def _fallback_report(question, memory):
    """Deterministic report straight from the notes, used when the writer cannot run."""
    lines = [f"# Partial brief: {question}", "", "## Findings (written without the writer agent)"]
    for n in memory.notes:
        claim = n["claim"].rstrip()
        if claim[-1] not in ".!?":
            claim += "."
        lines.append(f"- {claim} [{n['source_id']}]")
    return "\n".join(lines)


def _sources_with_quotes(memory):
    quotes = {sid: [] for sid in memory.sources}
    for n in memory.notes:
        quotes[n["source_id"]].append(n["quote"])
    return {sid: {"quotes": q} for sid, q in quotes.items()}


# ------------------------------------------------------------------ run
def run(question, config):
    cfg = config
    trace = _Trace(cfg.on_event)
    memory = Memory()
    result = Result(question=question, mode=cfg.mode)

    def finish():
        result.sources = [
            {**s, "quotes": [n["quote"] for n in memory.notes if n["source_id"] == s["id"]]}
            for s in memory.source_list()
        ]
        result.budget = cfg.team_llm.budget.summary()
        result.tool_stats = {"calls": cfg.toolbox.calls, "cache_hits": cfg.toolbox.hits}
        result.trace = trace.events
        if result.partial and result.status == "complete":
            result.status = "partial"
        trace.add(event="finished", status=result.status)
        result.trace = trace.events
        return result

    trace.add(event="start", question=question)

    # ---- 1. plan
    try:
        result.plan = _make_plan(cfg, question, trace)
    except BudgetExceeded as exc:
        result.status, result.partial, result.reason = "failed", True, f"budget exhausted while planning ({exc.scope})"
        return finish()
    except (PlanError, TransientError) as exc:
        result.status, result.reason = "failed", f"planning failed: {exc}"
        return finish()
    except Exception as exc:  # noqa: BLE001
        result.status, result.reason = "failed", f"planning failed: {type(exc).__name__}: {exc}"
        return finish()

    # ---- 2. research in parallel
    def worker_event(e):
        e = dict(e)
        trace.add(event=e.pop("kind", "worker"), **e)

    worker = make_worker(cfg.team_llm, cfg.toolbox, memory, on_event=worker_event)

    def run_task(task):
        trace.add(event="task_start", task_id=task["id"], question=task["question"])
        envelope = {"task_id": task["id"], "question": task["question"], "why": task["why"]}
        res = handoff(envelope, worker, retries=cfg.handoff_retries)
        added = 0
        for note in res["notes"]:
            nid = memory.add({**note, "task_id": task["id"], "agent": f"researcher:{task['id']}"})
            added += 1 if nid else 0
        res["notes_added"] = added
        trace.add(
            event="task_done",
            task_id=task["id"],
            status=res["status"],
            attempts=res["attempts"],
            notes=added,
            error=res["error"],
        )
        return res

    with ThreadPoolExecutor(max_workers=max(1, min(cfg.max_workers, len(result.plan)))) as pool:
        result.tasks = list(pool.map(run_task, result.plan))

    if any((t["error"] or "").startswith("BudgetExceeded") for t in result.tasks):
        result.partial, result.reason = True, "budget exhausted during research; finished with the notes collected"
    if any(t["status"] in ("failed", "invalid") for t in result.tasks) and not result.reason:
        result.partial, result.reason = True, "one or more research tasks failed"

    if not memory.notes:
        result.status, result.partial = "failed", True
        result.reason = result.reason or "no usable evidence was collected"
        return finish()

    # ---- 3. write, verify, repair
    sources = _sources_with_quotes(memory)
    base_messages = [{"role": "user", "content": writer_user(question, memory.source_list(), memory.notes)}]
    report, check = None, None
    try:
        report = _ask_retry(cfg, "writer", WRITER_SYSTEM, base_messages)["text"]
        check = check_report(report, sources, cfg.min_overlap)
        trace.add(event="verify", round=0, counts=check["counts"])
        while not check["ok"] and result.revisions < cfg.max_revisions:
            failing = [s for s in check["sentences"] if s["status"] != "ok"]
            messages = base_messages + [
                {"role": "assistant", "content": report},
                {"role": "user", "content": revision_user(None, failing)},
            ]
            report = _ask_retry(cfg, "writer", WRITER_SYSTEM, messages)["text"]
            result.revisions += 1
            check = check_report(report, sources, cfg.min_overlap)
            trace.add(event="verify", round=result.revisions, counts=check["counts"])
    except BudgetExceeded as exc:
        result.partial = True
        result.reason = f"budget exhausted while writing ({exc.scope}); finished with what exists"
        trace.add(event="budget_exceeded", scope=exc.scope, agent=exc.agent)
    except Exception as exc:  # noqa: BLE001
        result.partial = True
        result.reason = f"writer failed: {type(exc).__name__}: {exc}"
        trace.add(event="writer_error", error=result.reason)

    if report is None:  # the writer never produced anything
        report = _fallback_report(question, memory)
        check = check_report(report, sources, cfg.min_overlap)

    if not check["ok"]:
        report = drop_failing(report, check)
        check = check_report(report, sources, cfg.min_overlap)
        result.degraded = True
        trace.add(event="degraded", remaining=check["counts"])

    result.report = report
    result.verification = check
    return finish()
