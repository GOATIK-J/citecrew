"""Researcher worker: an LLM tool loop that returns a handoff result.

make_worker(team_llm, toolbox, memory) -> worker(envelope).

Beyond what the model says, the worker ENFORCES the "verbatim quote" rule in
code: a note survives only if its quote really appears in a page this worker
fetched, and its url is that page. Invented quotes are dropped.
"""
import json
import re
import unicodedata

from .memory import canonical_url
from .plan import PlanError, extract_json
from .prompts import RESEARCHER_SYSTEM, researcher_user
from .tools import TOOL_SPECS

MAX_TURNS = 6
TOOL_RESULT_CHARS = 8000


def _squash(text):
    """Normalise text for verbatim comparison: unicode, quotes, dashes, case, spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-").replace("…", "...")
    return re.sub(r"\s+", " ", text).strip().lower()


def make_worker(team_llm, toolbox, memory, on_event=None):
    def emit(**event):
        if on_event:
            on_event(event)

    def worker(envelope):
        task_id = envelope["task_id"]
        agent = f"researcher:{task_id}"
        pages = {}  # canonical url -> squashed page text
        messages = [{"role": "user", "content": researcher_user(envelope, memory.source_list())}]

        for turn in range(MAX_TURNS):
            last = turn == MAX_TURNS - 1
            if last:
                messages.append(
                    {"role": "user", "content": "Tool budget used up. Reply now with the final JSON object only."}
                )
            reply = team_llm.ask(agent, RESEARCHER_SYSTEM, messages, None if last else TOOL_SPECS)

            if reply["tool_calls"] and not last:
                messages.append(
                    {"role": "assistant", "content": reply["text"], "tool_calls": reply["tool_calls"]}
                )
                for call in reply["tool_calls"]:
                    outcome = toolbox.call(agent, call["name"], call["args"])
                    emit(
                        kind="tool",
                        agent=agent,
                        tool=call["name"],
                        ok=outcome["ok"],
                        cached=outcome.get("cached", False),
                    )
                    if outcome["ok"] and call["name"] == "fetch_page" and isinstance(outcome["result"], dict):
                        page = outcome["result"]
                        squashed = _squash(page.get("text", ""))
                        pages[canonical_url(call["args"]["url"])] = squashed
                        if page.get("url"):
                            pages[canonical_url(page["url"])] = squashed
                    payload = outcome["result"] if outcome["ok"] else {"error": outcome["error"]}
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": call["name"],
                            "content": json.dumps(payload, default=str)[:TOOL_RESULT_CHARS],
                        }
                    )
                continue

            try:
                data = extract_json(reply["text"])
                if not isinstance(data, dict):
                    raise PlanError("final reply must be a JSON object")
            except PlanError:
                if last:
                    # Not a valid status on purpose: handoff will retry with feedback.
                    return {"task_id": task_id, "status": "unparsed", "notes": []}
                messages.append({"role": "assistant", "content": reply["text"]})
                messages.append({"role": "user", "content": "Reply with the final JSON object only."})
                continue

            data.setdefault("task_id", task_id)
            notes = data.get("notes")
            if isinstance(notes, list):
                kept, dropped = [], 0
                for note in notes:
                    if self_check(note, pages):
                        kept.append(note)
                    else:
                        dropped += 1
                if dropped:
                    emit(kind="dropped_notes", agent=agent, count=dropped)
                data["notes"] = kept
            return data

        return {"task_id": task_id, "status": "unparsed", "notes": []}  # pragma: no cover

    return worker


def self_check(note, pages):
    """True if note's quote appears verbatim in the page fetched for note's url."""
    if not isinstance(note, dict):
        return False
    quote, url = note.get("quote"), note.get("url")
    if not isinstance(quote, str) or not isinstance(url, str) or not quote.strip():
        return False
    page = pages.get(canonical_url(url))
    return page is not None and _squash(quote) in page
