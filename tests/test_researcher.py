import json

from team.budget import Budget
from team.handoff import handoff
from team.llm import FakeLLM
from team.memory import Memory
from team.researcher import MAX_TURNS, make_worker
from team.team_llm import TeamLLM
from team.toolbox import ToolBox
from team.tools import TOOL_PARAMS

PAGE = {"url": "https://a.org/p", "title": "Page", "text": "Water boils at 100 degrees Celsius at sea level. Ice melts at zero."}


def toolbox():
    return ToolBox(
        {
            "web_search": {"fn": lambda query, limit=5: [{"title": "Page", "url": PAGE["url"], "snippet": "s"}], "params": TOOL_PARAMS["web_search"]},
            "fetch_page": {"fn": lambda url: PAGE, "params": TOOL_PARAMS["fetch_page"]},
        },
        max_calls_per_agent=3,
    )


def search_call(i=0):
    return {"tool_calls": [{"id": f"s{i}", "name": "web_search", "args": {"query": "boil"}}]}


def fetch_call(url=PAGE["url"], i=0):
    return {"tool_calls": [{"id": f"f{i}", "name": "fetch_page", "args": {"url": url}}]}


def final(notes, status="done", task_id="T1"):
    return json.dumps({"task_id": task_id, "status": status, "notes": notes})


GOOD = {"claim": "Water boils at 100 C.", "quote": "Water boils at 100 degrees Celsius at sea level.", "url": PAGE["url"], "title": "Page"}
ENV = {"task_id": "T1", "question": "At what temperature does water boil?", "why": "basics"}


def worker_for(script, tb=None):
    llm = TeamLLM(FakeLLM(script), Budget(1_000_000))
    return make_worker(llm, tb or toolbox(), Memory()), llm


def test_full_tool_loop_returns_validated_notes():
    worker, llm = worker_for([search_call(), fetch_call(), final([GOOD])])
    out = handoff(ENV, worker)
    assert out["status"] == "done" and out["notes"][0]["quote"] == GOOD["quote"] and out["attempts"] == 1
    assert llm.budget.by_agent.keys() == {"researcher:T1"}


def test_tool_results_are_fed_back_to_the_model():
    worker, llm = worker_for([search_call(), fetch_call(), final([GOOD])])
    worker(ENV)
    third = llm.client.calls[2]["messages"]
    assert third[-1]["role"] == "tool" and "Water boils" in third[-1]["content"]
    assert third[-2]["role"] == "assistant" and third[-2]["tool_calls"]


def test_invented_quote_is_dropped():
    fake = dict(GOOD, quote="Water boils at 50 degrees on mountains.")
    worker, _ = worker_for([search_call(), fetch_call(), final([GOOD, fake])])
    assert [n["quote"] for n in worker(ENV)["notes"]] == [GOOD["quote"]]


def test_quote_from_unfetched_page_is_dropped():
    other = dict(GOOD, url="https://elsewhere.org/x")
    worker, _ = worker_for([search_call(), fetch_call(), final([other])])
    assert worker(ENV)["notes"] == []


def test_quote_matching_ignores_case_whitespace_and_curly_quotes():
    note = dict(GOOD, quote="WATER   boils at 100 degrees\nCelsius at sea level.")
    worker, _ = worker_for([fetch_call(), final([note])])
    assert len(worker(ENV)["notes"]) == 1


def test_snippets_are_not_evidence():
    note = dict(GOOD, quote="s")  # only the search snippet says this
    worker, _ = worker_for([search_call(), final([note])])
    assert worker(ENV)["notes"] == []


def test_all_notes_invented_triggers_handoff_retry_with_feedback():
    fake = dict(GOOD, quote="Invented sentence.")
    script = [fetch_call(), final([fake]), fetch_call(i=2), final([GOOD])]
    worker, llm = worker_for(script)
    out = handoff(ENV, worker)
    assert out["status"] == "done" and out["attempts"] == 2
    assert "feedback on your previous attempt" in llm.client.calls[2]["messages"][0]["content"]


def test_feedback_is_shown_to_the_model():
    worker, llm = worker_for([final([GOOD])])
    worker(dict(ENV, feedback="note 0 needs a non-empty string quote"))
    assert "note 0 needs a non-empty string quote" in llm.client.calls[0]["messages"][0]["content"]


def test_known_sources_are_listed_for_the_model():
    mem = Memory()
    mem.add({"task_id": "T9", "claim": "c", "quote": "q", "url": "https://known.org/x"})
    llm = TeamLLM(FakeLLM([final([GOOD])]), Budget(10**6))
    make_worker(llm, toolbox(), mem)(ENV)
    assert "https://known.org/x" in llm.client.calls[0]["messages"][0]["content"]


def test_non_json_reply_gets_one_nudge_then_works():
    worker, llm = worker_for(["I think the answer is 100.", final([GOOD])])
    out = worker(ENV)  # no page was fetched, so the note is dropped; the nudge is what we test
    assert llm.client.calls[1]["messages"][-1]["content"].startswith("Reply with the final JSON")
    assert out["task_id"] == "T1" and out["notes"] == []


def test_unparseable_forever_becomes_invalid_not_a_crash():
    worker, _ = worker_for(["nope"] * (MAX_TURNS * 2 + 2))
    out = handoff(ENV, worker)
    assert out["status"] == "invalid" and "status" in out["error"]


def test_last_turn_removes_tools_and_asks_for_final_json():
    script = [search_call(i) for i in range(MAX_TURNS - 1)] + [final([GOOD])]
    tb = ToolBox(toolbox().tools, max_calls_per_agent=50)
    worker, llm = worker_for(script, tb)
    worker(ENV)
    assert llm.client.calls[-1]["tools"] is None and "Tool budget used up" in llm.client.calls[-1]["messages"][-1]["content"]
    assert all(c["tools"] for c in llm.client.calls[:-1])


def test_tool_errors_go_back_to_the_model():
    bad = {"tool_calls": [{"id": "x", "name": "fetch_page", "args": {"url": 5}}]}
    worker, llm = worker_for([bad, final([], status="partial")])
    out = worker(ENV)
    assert "must be str" in llm.client.calls[1]["messages"][-1]["content"] and out["status"] == "partial"


def test_events_emitted_for_tools_and_dropped_notes():
    events = []
    llm = TeamLLM(FakeLLM([fetch_call(), final([dict(GOOD, quote="made up")])]), Budget(10**6))
    make_worker(llm, toolbox(), Memory(), on_event=events.append)(ENV)
    assert [e["kind"] for e in events] == ["tool", "dropped_notes"] and events[1]["count"] == 1
