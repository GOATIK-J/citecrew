"""CiteCrew - Streamlit UI.

Live runs call a hosted LLM API and the web, so the public demo is fenced in:
small per-run budget, question length cap, per-session cooldown and run limit,
a process-wide daily limit, and a free "load example run" fallback.
"""
import datetime
import json
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from team.demo import EXAMPLE_QUESTION  # noqa: E402
from team.factory import build_config, load_env_file  # noqa: E402
from team.llm import LLMError, has_live_credentials  # noqa: E402
from team.orchestrator import run  # noqa: E402
from team.progress import ProgressState  # noqa: E402
from team.render import to_markdown  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_PATH = os.path.join(ROOT, "examples", "sample_run.json")

st.set_page_config(page_title="CiteCrew", page_icon="🔎", layout="wide")


# ------------------------------------------------------------------ config / secrets
def _bridge_secrets():
    """Copy Streamlit secrets into the environment so the library only reads os.environ."""
    try:
        for key in st.secrets:
            value = st.secrets[key]
            if isinstance(value, (str, int, float)):
                os.environ.setdefault(str(key), str(value))
    except Exception:  # noqa: BLE001 - no secrets file locally is normal
        pass


load_env_file()
_bridge_secrets()


def cfg_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


LIMITS = {
    "total_tokens": cfg_int("DEMO_TOTAL_TOKENS", 60_000),
    "max_calls": cfg_int("DEMO_MAX_CALLS", 40),
    "max_tasks": cfg_int("DEMO_MAX_TASKS", 3),
    "max_question": cfg_int("DEMO_MAX_QUESTION_CHARS", 300),
    "session_runs": cfg_int("DEMO_SESSION_RUNS", 3),
    "cooldown": cfg_int("DEMO_COOLDOWN_SECONDS", 20),
    "daily_runs": cfg_int("DEMO_DAILY_RUNS", 40),
}


@st.cache_resource
def daily_counter():
    """Process-wide counter, shared by all sessions, so opening new tabs cannot bypass the cap."""
    return {"lock": threading.Lock(), "day": None, "n": 0}


def claim_daily_run():
    counter = daily_counter()
    today = datetime.date.today().isoformat()
    with counter["lock"]:
        if counter["day"] != today:
            counter["day"], counter["n"] = today, 0
        if counter["n"] >= LIMITS["daily_runs"]:
            return False
        counter["n"] += 1
        return True


def load_example():
    with open(EXAMPLE_PATH, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ display
STATUS_COLORS = {"ok": "#d4edda", "uncited": "#fff3cd", "unknown_id": "#f8d7da", "unsupported": "#ffe5d0"}


def colour_status(value):
    return f"background-color: {STATUS_COLORS.get(value, '')}"


def show_result(r):
    if r["mode"] == "fake":
        st.info(
            "**Saved offline example.** Produced with a scripted model and canned pages (example.org), "
            "not a live model or the real web. It exists so this page works for free. Run the team above for a live result.",
            icon="💾",
        )
    if r["partial"]:
        st.warning(f"Partial run: {r.get('reason') or 'finished early'}", icon="⚠️")
    if r["degraded"]:
        st.warning("Degraded run: some sentences could not be verified even after repair, so they were dropped.", icon="🧹")
    if r["status"] == "failed":
        st.error(f"The run failed: {r.get('reason')}")

    v = r["verification"]
    c = v.get("counts", {})
    total = sum(c.values()) if c else 0
    cols = st.columns(4)
    cols[0].metric("Sentences verified ok", f"{c.get('ok', 0)} / {total}")
    cols[1].metric("Repair rounds", r["revisions"])
    cols[2].metric("Sources", len(r["sources"]))
    cols[3].metric("Tool calls (cache hits)", f"{r['tool_stats'].get('calls', 0)} ({r['tool_stats'].get('cache_hits', 0)})")

    tab_report, tab_sources, tab_verify, tab_budget, tab_trace = st.tabs(
        ["Report", "Sources", "Verification", "Budget", "Trace"]
    )
    with tab_report:
        st.markdown(r["report"] or "_No report could be produced._")
        st.download_button("Download as markdown", to_markdown(r), file_name="citecrew_report.md", mime="text/markdown")
    with tab_sources:
        if r["sources"]:
            df = pd.DataFrame(
                [{"id": s["id"], "title": s["title"] or "-", "url": s["url"], "quotes": len(s["quotes"])} for s in r["sources"]]
            )
            st.dataframe(df, hide_index=True, width="stretch", column_config={"url": st.column_config.LinkColumn("url")})
            with st.expander("Saved quotes"):
                for s in r["sources"]:
                    st.markdown(f"**{s['id']}** - {s['title'] or s['url']}")
                    for q in s["quotes"]:
                        st.markdown(f"> {q}")
        else:
            st.write("No sources.")
    with tab_verify:
        st.caption(
            "Every sentence is checked for a citation, a known source id, and word overlap with the cited quotes. "
            "This measures overlap, not truth."
        )
        if v.get("sentences"):
            df = pd.DataFrame(
                [{"status": s["status"], "support": s["support"], "cites": " ".join(s["ids"]) or "-", "sentence": s["text"]} for s in v["sentences"]]
            )
            styler = df.style
            styler = (styler.map if hasattr(styler, "map") else styler.applymap)(colour_status, subset=["status"])
            st.dataframe(
                styler,
                hide_index=True,
                width="stretch",
                column_config={"support": st.column_config.NumberColumn("support", format="%.2f")},
            )
        else:
            st.write("Nothing to verify.")
    with tab_budget:
        b = r["budget"]
        if b:
            st.progress(min(1.0, b["used"] / max(1, b["total_tokens"])), text=f"{b['used']:,} of {b['total_tokens']:,} tokens used")
            st.write(f"LLM calls: {b['calls']}" + (f" of {b['max_calls']}" if b.get("max_calls") else ""))
            st.bar_chart(pd.Series(b["by_agent"], name="tokens"))
    with tab_trace:
        st.dataframe(
            pd.DataFrame(r["tasks"])[["task_id", "status", "attempts", "notes_added", "error"]] if r["tasks"] else pd.DataFrame(),
            hide_index=True,
            width="stretch",
        )
        st.json(r["trace"], expanded=False)


def draw_progress(state, placeholder):
    with placeholder.container():
        st.markdown(f"**Stage:** {state.stage}")
        if state.plan:
            st.dataframe(
                pd.DataFrame(
                    [{"task": tid, "question": t["question"], "status": t["status"], "attempts": t.get("attempts", 0), "notes": t.get("notes", 0)} for tid, t in state.plan.items()]
                ),
                hide_index=True,
                width="stretch",
            )
        st.caption(f"Tool calls: {state.tool_calls}  |  cache hits: {state.cache_hits}  |  notes dropped (quote not found on page): {state.dropped_notes}")
        if state.verify_rounds:
            st.caption(f"Verification rounds so far: {state.verify_rounds}")
        for line in state.notes:
            st.caption(line)


def run_live(question):
    events, holder = queue.Queue(), {}
    cfg = build_config(
        mode="live",
        total_tokens=LIMITS["total_tokens"],
        max_calls=LIMITS["max_calls"],
        max_tasks=LIMITS["max_tasks"],
        max_calls_per_agent=5,
        on_event=events.put,
    )

    def target():
        try:
            holder["result"] = run(question, cfg).to_dict()
        except Exception as exc:  # noqa: BLE001
            holder["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            events.put(None)

    threading.Thread(target=target, daemon=True).start()
    state, placeholder = ProgressState(), st.empty()
    draw_progress(state, placeholder)
    while True:
        try:
            event = events.get(timeout=0.4)
        except queue.Empty:
            continue
        if event is None:
            break
        state.apply(event)
        draw_progress(state, placeholder)
    placeholder.empty()
    return holder.get("result"), holder.get("error")


# ------------------------------------------------------------------ page
st.title("🔎 CiteCrew")
st.write(
    "A small team of AI agents researches your question on the web, writes a brief, and then **checks every sentence** "
    "against the quotes it saved. Sentences without a citation, with an unknown source, or with little overlap with the cited quote are flagged, repaired, or dropped."
)

live_ready = has_live_credentials(os.environ)
ss = st.session_state
ss.setdefault("runs", 0)
ss.setdefault("last_run", 0.0)
ss.setdefault("result", None)
ss.setdefault("notice", None)

question = st.text_area(
    "Research question",
    value=EXAMPLE_QUESTION,
    max_chars=LIMITS["max_question"],
    height=90,
    help=f"Up to {LIMITS['max_question']} characters.",
)
left, right = st.columns([1, 1])
run_clicked = left.button("Run the research team", type="primary", disabled=not live_ready, width="stretch")
example_clicked = right.button("Load example run (free)", width="stretch")
if not live_ready:
    st.caption("Live runs are switched off on this deployment (no API key configured). The saved example still works.")
else:
    st.caption(
        f"Public demo limits: {LIMITS['max_tasks']} research tasks, {LIMITS['total_tokens']:,} tokens per run, "
        f"{LIMITS['session_runs']} runs per session, {LIMITS['cooldown']} s between runs."
    )

if example_clicked:
    ss.result, ss.notice = load_example(), None

if run_clicked:
    q = " ".join(question.split())
    wait = LIMITS["cooldown"] - (time.time() - ss.last_run)
    if len(q) < 10:
        st.error("Please type a real question (at least 10 characters).")
    elif len(q) > LIMITS["max_question"]:
        st.error(f"Question too long (max {LIMITS['max_question']} characters).")
    elif ss.runs >= LIMITS["session_runs"]:
        st.error("You have used this session's live runs. Load the example run, or come back later.")
    elif wait > 0:
        st.error(f"Please wait {int(wait) + 1} more seconds before the next run.")
    elif not claim_daily_run():
        st.error("The demo's daily live-run limit has been reached. Load the example run instead.")
    else:
        ss.runs += 1
        ss.last_run = time.time()
        try:
            result, error = run_live(q)
        except LLMError as exc:
            result, error = None, str(exc)
        if result is None or result["status"] == "failed":
            reason = error or (result or {}).get("reason") or "unknown error"
            ss.notice = f"The live run did not finish ({reason}). Showing the saved example instead."
            ss.result = load_example()
        else:
            ss.result, ss.notice = result, None

if ss.notice:
    st.warning(ss.notice)
if ss.result:
    show_result(ss.result)
else:
    st.caption("Run the team, or load the example run to see what the output looks like.")

with st.expander("How it works"):
    st.markdown(
        "1. **Planner** splits the question into independent sub-questions.\n"
        "2. **Researchers** (one per sub-question, in parallel) search and read pages; a note is kept only if its quote appears word for word on a page they fetched.\n"
        "3. **Writer** drafts a brief using only those notes, citing `[S#]` after every sentence.\n"
        "4. **Verifier** checks each sentence. Failures go back to the writer (max 2 rounds), then are dropped.\n"
        "5. A shared **budget** caps tokens and calls for every agent."
    )
