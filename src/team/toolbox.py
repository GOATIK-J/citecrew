"""Module 2 - toolbox.py: validated, cached, rate-capped tool calls.

tools = {name: {"fn": callable, "params": {"query": "str", "limit": "int?"}}}
A trailing "?" marks an optional argument. A bool is not an int.
"""
import json
import threading

TYPES = {"str": str, "int": int}


class ToolBox:
    def __init__(self, tools, max_calls_per_agent=8):
        self.tools = tools
        self.max_calls_per_agent = max_calls_per_agent
        self.calls = 0  # real (non-cached) calls made
        self.hits = 0  # cache hits
        self.agent_calls = {}  # agent -> real calls made (the cap counts these)
        self._cache = {}
        self._lock = threading.Lock()

    # -- validation ---------------------------------------------------------
    def _spec(self, params):
        out = {}
        for name, type_name in params.items():
            optional = type_name.endswith("?")
            out[name] = (TYPES[type_name.rstrip("?")], optional, type_name.rstrip("?"))
        return out

    def _validate(self, name, args):
        if not isinstance(args, dict):
            return "arguments must be an object"
        spec = self._spec(self.tools[name]["params"])
        for arg in args:
            if arg not in spec:
                return f"unexpected argument '{arg}'; allowed: {', '.join(spec)}"
        for arg, (typ, optional, type_name) in spec.items():
            if arg not in args or args[arg] is None:
                if optional:
                    continue
                return f"missing required argument '{arg}' ({type_name})"
            value = args[arg]
            if isinstance(value, bool) or not isinstance(value, typ):
                return f"argument '{arg}' must be {type_name}, got {type(value).__name__}"
        return None

    # -- the call -----------------------------------------------------------
    def call(self, agent, name, args):
        """Order of checks: unknown tool, arguments, cache, per-agent cap, real call."""
        if name not in self.tools:
            return {
                "ok": False,
                "error": f"unknown tool '{name}'; available: {', '.join(self.tools)}",
            }
        problem = self._validate(name, args)
        if problem:
            return {"ok": False, "error": problem}

        key = (name, json.dumps(args, sort_keys=True, default=str))
        with self._lock:
            if key in self._cache:
                self.hits += 1
                return {"ok": True, "result": self._cache[key], "cached": True}
            used = self.agent_calls.get(agent, 0)
            if used >= self.max_calls_per_agent:
                return {
                    "ok": False,
                    "error": f"call cap reached for {agent} ({self.max_calls_per_agent} calls)",
                }
            # Failed calls count against the cap too, so count before running.
            self.agent_calls[agent] = used + 1
            self.calls += 1

        try:
            result = self.tools[name]["fn"](**{k: v for k, v in args.items() if v is not None})
        except Exception as exc:  # noqa: BLE001 - tool failures go back to the model
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            self._cache[key] = result
        return {"ok": True, "result": result, "cached": False}
