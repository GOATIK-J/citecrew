import json

import pytest

from team.budget import Budget
from team.demo import PLAN, demo_responder, demo_toolbox
from team.llm import FakeLLM
from team.orchestrator import Config, drop_failing, run
from team.team_llm import TeamLLM
from team.verify import check_report

Q = "How does retrieval-augmented generation reduce hallucinations?"


def role_of(system):
    return system.split("\n", 1)[0].replace("ROLE:", "").strip()


def make_cfg(responder=None, flawed=False, budget=None, **kw):
    responder = responder or demo_responder(flawed)
    budget = budget or Budget(200_000, max_calls=200)
    kw.setdefault("retry_sleep", 0)
    return Config(team_llm=TeamLLM(FakeLLM(responder), budget), toolbox=demo_toolbox(), **kw)


def test_happy_path():
    result = run(Q, make_cfg())
    assert result.status == "complete" and not result.partial and not result.degraded
    assert result.verification["ok"] is True and result.revisions == 0
    assert [t["status"] for t in result.tasks] == ["done"] * 4
    assert [t["id"] for t in result.plan] == ["T1", "T2", "T3", "T4"]
    assert result.sources and all(s["quotes"] for s in result.sources)
    assert "[S1]" in result.report
    assert result.budget["used"] > 0 and set(result.budget["by_role"]) == {"planner", "researcher", "writer"}
    assert result.tool_stats["cache_hits"] >= 1  # T1 and T2 read the same page
    # agents are named as the spec requires
    assert {"planner", "researcher:T1", "researcher:T2", "writer"} <= set(result.budget["by_agent"])


def test_result_is_json_serialisable():
    json.dumps(run(Q, make_cfg()).to_dict())


def test_events_reach_the_callback():
    events = []
    run(Q, make_cfg(on_event=events.append))
    kinds = {e["event"] for e in events}
    assert {"start", "plan", "task_start", "task_done", "tool", "verify", "finished"} <= kinds


def test_planner_planerror_retries_once_with_the_error_text():
    inner = demo_responder()
    state = {"planner": 0}

    def responder(system, messages, tools):
        if role_of(system) == "planner":
            state["planner"] += 1
            if state["planner"] == 1:
                return "Sorry, here is my plan in words only."
        return inner(system, messages, tools)

    cfg = make_cfg(responder)
    result = run(Q, cfg)
    assert result.status == "complete" and state["planner"] == 2
    second_call = [c for c in cfg.team_llm.client.calls if role_of(c["system"]) == "planner"][1]
    assert "JSON" in second_call["messages"][-1]["content"]  # the PlanError text was fed back
    assert any(e["event"] == "plan_error" for e in result.trace)


def test_planner_failing_twice_gives_failed_result():
    result = run(Q, make_cfg(lambda s, m, t: "no json at all"))
    assert result.status == "failed" and "planning failed" in result.reason
    assert result.report == "" and result.tasks == []


def test_one_researcher_failing_while_others_succeed():
    inner = demo_responder()

    def responder(system, messages, tools):
        if role_of(system) == "researcher" and "task_id: T2" in messages[0]["content"]:
            return RuntimeError("worker bug")
        return inner(system, messages, tools)

    result = run(Q, make_cfg(responder))
    by_id = {t["task_id"]: t for t in result.tasks}
    assert by_id["T2"]["status"] == "failed" and by_id["T2"]["error"] == "RuntimeError: worker bug"
    assert all(by_id[i]["status"] == "done" for i in ("T1", "T3", "T4"))
    assert result.partial is True and result.status == "partial"
    assert result.report and result.verification["ok"] is True  # the brief is still written


def test_transient_researcher_error_is_retried():
    from team.handoff import TransientError  # noqa: F401  (documented behaviour)
    from team.llm import LLMTransient

    inner = demo_responder()
    state = {"n": 0}

    def responder(system, messages, tools):
        if role_of(system) == "researcher" and "task_id: T1" in messages[0]["content"]:
            state["n"] += 1
            if state["n"] == 1:
                return LLMTransient("HTTP 429")
        return inner(system, messages, tools)

    result = run(Q, make_cfg(responder))
    t1 = result.tasks[0]
    assert t1["status"] == "done" and t1["attempts"] == 2 and result.status == "complete"


def test_budget_exhausted_by_researchers_gives_failed_partial():
    cfg = make_cfg(budget=Budget(200_000, per_role={"researcher": 1}), max_workers=1)
    result = run(Q, cfg)
    assert result.partial is True and result.status == "failed"
    assert any("BudgetExceeded" in (t["error"] or "") for t in result.tasks)
    assert "budget" in result.reason


def test_budget_exhausted_midway_finishes_with_notes_so_far():
    cfg = make_cfg(budget=Budget(2400), max_workers=1)
    result = run(Q, cfg)
    assert result.partial is True and result.status == "partial"
    assert "budget" in result.reason
    assert result.sources and result.report  # whatever notes existed made it into a report
    assert result.verification["ok"] is True
    assert result.budget["used"] >= 2400  # last call overshoots; nothing more is spent afterwards
    assert any(t["status"] == "done" for t in result.tasks)


def test_budget_exhausted_during_writing_uses_what_exists():
    cfg = make_cfg(flawed=True, budget=Budget(200_000, per_role={"writer": 10}))
    result = run(Q, cfg)
    assert result.partial is True and "writing" in result.reason
    assert result.revisions == 0 and result.degraded is True  # draft kept, bad sentences dropped
    assert result.verification["ok"] is True and "Quantum" not in result.report


def test_budget_exhausted_before_writer_falls_back_to_notes():
    cfg = make_cfg(budget=Budget(200_000, per_role={"writer": 0}))
    result = run(Q, cfg)
    assert result.partial is True and result.report.startswith("# Partial brief")
    assert result.verification["ok"] is True and "[S1]" in result.report


def test_budget_exhausted_while_planning():
    result = run(Q, make_cfg(budget=Budget(0)))
    assert result.status == "failed" and result.partial and "planning" in result.reason


def test_flawed_first_draft_is_repaired_by_revision():
    result = run(Q, make_cfg(flawed=True))
    assert result.revisions == 1 and result.degraded is False
    assert result.verification["ok"] is True and "Quantum" not in result.report
    rounds = [e for e in result.trace if e["event"] == "verify"]
    assert rounds[0]["counts"]["uncited"] == 1 and rounds[0]["counts"]["unsupported"] == 1
    assert rounds[-1]["counts"]["ok"] == len(result.verification["sentences"])


def test_stubborn_writer_hits_revision_limit_then_sentences_are_dropped():
    inner = demo_responder()

    def responder(system, messages, tools):
        if role_of(system) != "writer":
            return inner(system, messages, tools)
        draft = inner(system, [messages[0]], tools)  # always the clean draft...
        return draft + "\n- This sentence has no citation at all."  # ...plus one bad sentence

    result = run(Q, make_cfg(responder, max_revisions=2))
    assert result.revisions == 2 and result.degraded is True
    assert "no citation at all" not in result.report
    assert result.verification["ok"] is True and result.status == "complete"
    assert any(e["event"] == "degraded" for e in result.trace)


def test_revision_message_lists_failing_sentences_and_statuses():
    cfg = make_cfg(flawed=True)
    run(Q, cfg)
    writer_calls = [c for c in cfg.team_llm.client.calls if role_of(c["system"]) == "writer"]
    assert len(writer_calls) == 2
    last = writer_calls[1]["messages"][-1]["content"]
    assert "[uncited]" in last and "[unsupported]" in last and "Quantum" in last


def test_only_one_task_planned_is_rejected_then_failed():
    one = json.dumps({"tasks": [{"question": PLAN[0][0], "why": ""}]})
    result = run(Q, make_cfg(lambda s, m, t: one))
    assert result.status == "failed"


# ---- drop_failing
def test_drop_failing_removes_sentences_empty_bullets_and_empty_headings():
    sources = {"S1": {"quotes": ["alpha beta gamma delta"]}}
    report = "# T\n\n## Good\n- alpha beta gamma delta. [S1]\n\n## Bad\n- Nothing cited here.\n\n## Mixed\n- alpha beta gamma. [S1]\n- Unrelated stuff entirely. [S1]\n"
    check = check_report(report, sources)
    cleaned = drop_failing(report, check)
    assert "## Bad" not in cleaned and "Nothing cited" not in cleaned and "Unrelated" not in cleaned
    assert "## Good" in cleaned and "## Mixed" in cleaned and "- alpha beta gamma. [S1]" in cleaned
    assert not any(ln.strip() == "-" for ln in cleaned.splitlines())
    assert check_report(cleaned, sources)["ok"] is True


def test_drop_failing_returns_empty_when_nothing_survives():
    sources = {"S1": {"quotes": ["alpha"]}}
    report = "# T\n\n## A\n- No cite.\n"
    assert drop_failing(report, check_report(report, sources)) == ""
