"""Fold orchestrator events into a small state object the UI can draw."""


class ProgressState:
    def __init__(self):
        self.stage = "planning"
        self.plan = {}  # task_id -> {"question","status","attempts","notes","error"}
        self.tool_calls = 0
        self.cache_hits = 0
        self.tools_by_agent = {}
        self.verify_rounds = []  # counts dict per verification round
        self.dropped_notes = 0
        self.notes = []  # human-readable log lines

    def apply(self, event):
        kind = event.get("event")
        if kind == "plan":
            self.plan = {
                f"T{i}": {"question": q, "status": "queued", "attempts": 0, "notes": 0, "error": None}
                for i, q in enumerate(event["tasks"], start=1)
            }
            self.stage = "researching"
        elif kind == "plan_error":
            self.notes.append(f"planner reply rejected, retrying: {event['error']}")
        elif kind == "task_start":
            if event["task_id"] in self.plan:
                self.plan[event["task_id"]]["status"] = "running"
        elif kind == "task_done":
            t = self.plan.setdefault(event["task_id"], {"question": "", "notes": 0})
            t.update(status=event["status"], attempts=event["attempts"], notes=event["notes"], error=event["error"])
            if all(x["status"] not in ("queued", "running") for x in self.plan.values()):
                self.stage = "writing"
        elif kind == "tool":
            self.tool_calls += 1
            self.cache_hits += 1 if event.get("cached") else 0
            self.tools_by_agent[event["agent"]] = self.tools_by_agent.get(event["agent"], 0) + 1
        elif kind == "dropped_notes":
            self.dropped_notes += event["count"]
        elif kind == "verify":
            self.verify_rounds.append(event["counts"])
            self.stage = "verifying"
        elif kind == "degraded":
            self.notes.append("some sentences still failed after the repair rounds and were dropped")
        elif kind == "budget_exceeded":
            self.notes.append(f"budget exhausted ({event['scope']}); finishing with what exists")
        elif kind == "finished":
            self.stage = "done"
