"""TeamLLM: the single gate every LLM call in the team passes through.

ask() = budget.check(agent) -> real call -> budget.charge(agent, tokens).
The budget is only read and written under a lock; the slow network call is
made outside it so agents still run in parallel.
"""
import threading

from .handoff import TransientError
from .llm import LLMTransient


class TeamLLM:
    def __init__(self, client, budget):
        self.client = client
        self.budget = budget
        self._lock = threading.Lock()
        self.log = []  # [{"agent", "tokens"}] in completion order

    def ask(self, agent, system, messages, tools=None):
        with self._lock:
            self.budget.check(agent)  # may raise BudgetExceeded
        try:
            reply = self.client.complete(system, messages, tools)
        except (LLMTransient, TimeoutError, ConnectionError) as exc:
            raise TransientError(f"{type(exc).__name__}: {exc}") from exc
        tokens = int(reply.get("tokens") or 0)
        with self._lock:
            self.budget.charge(agent, tokens)
            self.log.append({"agent": agent, "tokens": tokens})
        return reply
