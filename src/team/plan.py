"""Module 0 - plan.py: turn the planner's raw text into a clean task list.

The planner LLM is asked for JSON only, but models wrap JSON in prose or code
fences, repeat themselves, and number things badly. parse_plan() absorbs all
of that and raises exactly one exception type (PlanError) when it cannot.
"""
import json
import re

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class PlanError(ValueError):
    """The planner output could not be turned into a usable task list."""


def extract_json(text):
    """Return the first JSON value found in text.

    Looks inside ``` fences first, then scans for the first { or [ that
    decodes. Raises PlanError (message contains "JSON") if nothing decodes.
    """
    if not isinstance(text, str) or not text.strip():
        raise PlanError("no JSON found: planner output was empty")
    candidates = [m.group(1) for m in FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for chunk in candidates:
        for i, ch in enumerate(chunk):
            if ch in "{[":
                try:
                    value, _ = decoder.raw_decode(chunk[i:])
                    return value
                except json.JSONDecodeError:
                    continue
    raise PlanError("no JSON found in planner output")


def _norm_question(q):
    """Normalise a question for duplicate detection (case, spacing, trailing ?)."""
    q = re.sub(r"\s+", " ", q).strip().lower()
    return q.rstrip("?").rstrip()


def parse_plan(raw, max_tasks=5, min_tasks=2):
    """Parse planner output into [{"id": "T1", "question": ..., "why": ...}].

    Accepts {"tasks": [...]} or a bare list. Drops duplicate questions,
    re-numbers ids T1..Tn without gaps and caps the list at max_tasks.
    Raises only PlanError.
    """
    data = extract_json(raw)
    if isinstance(data, dict):
        items = data.get("tasks")
    else:
        items = data
    if not isinstance(items, list):
        raise PlanError('wrong shape: expected {"tasks": [...]} or a list of tasks')

    tasks, seen = [], set()
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise PlanError(f"wrong shape: task {idx} is not an object")
        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise PlanError(f"wrong shape: task {idx} has no non-empty 'question' string")
        why = item.get("why", "")
        if not isinstance(why, str):
            raise PlanError(f"wrong shape: task {idx} 'why' must be a string")
        key = _norm_question(question)
        if key in seen:
            continue
        seen.add(key)
        tasks.append({"question": question.strip(), "why": why.strip()})

    if len(tasks) < min_tasks:
        raise PlanError(
            f"too few distinct tasks: got {len(tasks)}, need at least {min_tasks}"
        )
    tasks = tasks[:max_tasks]
    return [{"id": f"T{n}", **t} for n, t in enumerate(tasks, start=1)]
