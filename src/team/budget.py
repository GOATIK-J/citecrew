"""Module 5 - budget.py: token and call limits shared by all agents.

An agent's role is its name before ":" (researcher:T1 -> researcher). Role caps
are shared by every agent with that role. Budget itself is not thread-safe;
TeamLLM serialises access with a lock.
"""


class BudgetExceeded(Exception):
    """Raised by Budget.check. scope is 'total', 'calls' or 'agent'."""

    def __init__(self, scope, agent):
        self.scope = scope
        self.agent = agent
        super().__init__(f"{scope} budget exhausted (agent: {agent})")


def _role(agent):
    return agent.split(":", 1)[0]


class Budget:
    def __init__(self, total_tokens, per_role=None, max_calls=None):
        self.total_tokens = total_tokens
        self.per_role = dict(per_role or {})
        self.max_calls = max_calls
        self.used = 0
        self.calls = 0
        self.by_agent = {}
        self.by_role = {}

    def check(self, agent):
        """Raise BudgetExceeded, testing in this order: total, calls, agent."""
        if self.used >= self.total_tokens:
            raise BudgetExceeded("total", agent)
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded("calls", agent)
        role = _role(agent)
        cap = self.per_role.get(role)
        if cap is not None and self.by_role.get(role, 0) >= cap:
            raise BudgetExceeded("agent", agent)

    def charge(self, agent, tokens):
        """Record spend. ValueError for a bad count; never raises BudgetExceeded."""
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            raise ValueError(f"tokens must be a non-negative int, got {tokens!r}")
        role = _role(agent)
        self.used += tokens
        self.calls += 1
        self.by_agent[agent] = self.by_agent.get(agent, 0) + tokens
        self.by_role[role] = self.by_role.get(role, 0) + tokens

    def remaining(self, agent):
        """Tokens this agent may still spend (total and role cap); never below 0."""
        left = self.total_tokens - self.used
        cap = self.per_role.get(_role(agent))
        if cap is not None:
            left = min(left, cap - self.by_role.get(_role(agent), 0))
        return max(0, left)

    def summary(self):
        return {
            "total_tokens": self.total_tokens,
            "used": self.used,
            "remaining": max(0, self.total_tokens - self.used),
            "calls": self.calls,
            "max_calls": self.max_calls,
            "per_role": dict(self.per_role),
            "by_role": dict(self.by_role),
            "by_agent": dict(self.by_agent),
        }
