"""Module 1 - handoff.py: the contract between orchestrator and a worker.

A worker receives an *envelope* and returns a result dict. handoff() wraps the
call with validation and a retry policy, and NEVER raises: every outcome is a
result dict with a status the orchestrator can act on.
"""
import copy


class TransientError(Exception):
    """A temporary failure (rate limit, timeout). Safe to retry unchanged."""


def validate_result(result, envelope):
    """Return None if result honours the contract, else a message saying why."""
    if not isinstance(result, dict):
        return "result must be a dict"
    if result.get("task_id") != envelope.get("task_id"):
        return (
            f"task_id mismatch: expected {envelope.get('task_id')!r}, "
            f"got {result.get('task_id')!r}"
        )
    status = result.get("status")
    if status not in ("done", "partial"):
        return f"status must be 'done' or 'partial', got {status!r}"
    notes = result.get("notes")
    if not isinstance(notes, list):
        return "notes must be a list"
    for i, note in enumerate(notes):
        if not isinstance(note, dict):
            return f"note {i} must be a dict"
        for field in ("claim", "quote", "url"):
            value = note.get(field)
            if not isinstance(value, str) or not value.strip():
                return f"note {i} needs a non-empty string {field}"
        if not note["url"].startswith(("http://", "https://")):
            return f"note {i} url must start with http:// or https://"
    if status == "done" and not notes:
        return "status 'done' needs at least one note"
    return None


def handoff(envelope, worker, retries=1):
    """Run worker(envelope) under the retry policy. Never raises.

    - valid result: returned with its status and notes
    - TransientError: retry the same envelope; when exhausted -> failed,
      error "TransientError: <msg>"
    - invalid result: retry with a copy of the envelope whose "feedback" is the
      problem; when exhausted -> invalid
    - any other exception: failed at once, error "<Type>: <msg>"
    The caller's envelope is never modified.
    """
    current = copy.deepcopy(envelope)
    task_id = envelope.get("task_id")
    attempts = 0
    last_status, last_error = "failed", "no attempt made"

    while attempts < retries + 1:
        attempts += 1
        try:
            result = worker(current)
        except TransientError as exc:
            last_status, last_error = "failed", f"TransientError: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001 - a bug in a worker must not crash the run
            return {
                "task_id": task_id,
                "status": "failed",
                "notes": [],
                "attempts": attempts,
                "error": f"{type(exc).__name__}: {exc}",
            }
        problem = validate_result(result, envelope)
        if problem is None:
            return {
                "task_id": task_id,
                "status": result["status"],
                "notes": result["notes"],
                "attempts": attempts,
                "error": None,
            }
        last_status, last_error = "invalid", problem
        current = copy.deepcopy(envelope)
        current["feedback"] = problem

    return {
        "task_id": task_id,
        "status": last_status,
        "notes": [],
        "attempts": attempts,
        "error": last_error,
    }
