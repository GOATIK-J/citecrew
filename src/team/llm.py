"""Provider-agnostic LLM client.

Every client implements complete(system, messages, tools=None) and returns
{"text": str, "tool_calls": [{"id","name","args"}], "tokens": int}.

Normalised message format used everywhere in the project:
  {"role": "user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id","name","args"}]}   (tool_calls optional)
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}
Tool specs: [{"name", "description", "parameters": <JSON schema>}]

Adapters talk to the provider's REST API with `requests`, so no vendor SDK is needed.
"""
import json
import os
import threading

import requests


class LLMError(Exception):
    """A non-retryable provider error (bad key, bad request...)."""


class LLMTransient(Exception):
    """A retryable provider error (429, 5xx, timeout, connection problem)."""


class LLMClient:
    def complete(self, system, messages, tools=None):  # pragma: no cover - interface
        raise NotImplementedError


# --------------------------------------------------------------------- HTTP helper
def _post_json(post, url, headers, payload, timeout=60):
    try:
        resp = post(url, headers=headers, json=payload, timeout=timeout)
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise LLMTransient(f"{type(exc).__name__}: {exc}") from exc
    status = resp.status_code
    if status == 429 or status >= 500:
        raise LLMTransient(f"HTTP {status}: {resp.text[:200]}")
    if status >= 400:
        raise LLMError(f"HTTP {status}: {resp.text[:300]}")
    try:
        return resp.json()
    except ValueError as exc:
        raise LLMError(f"provider returned non-JSON: {resp.text[:200]}") from exc


# --------------------------------------------------------------------- Anthropic
class AnthropicClient(LLMClient):
    def __init__(self, api_key, model, base_url=None, max_tokens=1500, post=None):
        self.api_key, self.model, self.max_tokens = api_key, model, max_tokens
        self.url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        self._post = post or requests.post

    @staticmethod
    def convert_messages(messages):
        out = []
        for m in messages:
            if m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)  # merge consecutive tool results
                else:
                    out.append({"role": "user", "content": [block]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [
                    {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]}
                    for c in m["tool_calls"]
                ]
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def complete(self, system, messages, tools=None):
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": self.convert_messages(messages),
        }
        if tools:
            payload["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                for t in tools
            ]
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        data = _post_json(self._post, self.url, headers, payload)
        text, calls = "", []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text += block.get("text", "")
            elif block.get("type") == "tool_use":
                calls.append({"id": block["id"], "name": block["name"], "args": block.get("input") or {}})
        usage = data.get("usage", {})
        return {
            "text": text,
            "tool_calls": calls,
            "tokens": int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0)),
        }


# --------------------------------------------------------------------- OpenAI-compatible
class OpenAIClient(LLMClient):
    """OpenAI chat-completions format. Also works for any compatible endpoint
    (Gemini's OpenAI-compatible URL, Groq, OpenRouter, ...) via base_url."""

    def __init__(self, api_key, model, base_url=None, max_tokens=1500, post=None):
        self.api_key, self.model, self.max_tokens = api_key, model, max_tokens
        self.url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        self._post = post or requests.post

    @staticmethod
    def convert_messages(system, messages):
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                out.append(
                    {
                        "role": "assistant",
                        "content": m.get("content") or None,
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                            }
                            for c in m["tool_calls"]
                        ],
                    }
                )
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def complete(self, system, messages, tools=None):
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self.convert_messages(system, messages),
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]},
                }
                for t in tools
            ]
        headers = {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        data = _post_json(self._post, self.url, headers, payload)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected response shape: {str(data)[:200]}") from exc
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append({"id": c["id"], "name": c["function"]["name"], "args": args})
        return {
            "text": msg.get("content") or "",
            "tool_calls": calls,
            "tokens": int((data.get("usage") or {}).get("total_tokens", 0)),
        }


# --------------------------------------------------------------------- Fake (tests + offline)
def _estimate_tokens(*parts):
    return max(1, sum(len(p) for p in parts) // 4)


class FakeLLM(LLMClient):
    """Scripted client for tests and offline mode.

    script is either a list of replies consumed in order, or a callable
    (system, messages, tools) -> reply. A reply is a str (the text), a dict with
    any of text / tool_calls / tokens, or an Exception instance (raised).
    Tokens default to a rough length-based estimate so budgets behave realistically.
    """

    def __init__(self, script):
        self.script = script
        self.calls = []  # [{"system","messages","tools"}]
        self._lock = threading.Lock()

    def complete(self, system, messages, tools=None):
        with self._lock:
            self.calls.append({"system": system, "messages": list(messages), "tools": tools})
            if callable(self.script):
                reply = None
            else:
                if not self.script:
                    raise LLMError("FakeLLM script exhausted")
                reply = self.script.pop(0)
        if callable(self.script):
            reply = self.script(system, messages, tools)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            reply = {"text": reply}
        text = reply.get("text", "")
        prompt = system + "".join(str(m.get("content", "")) for m in messages)
        return {
            "text": text,
            "tool_calls": reply.get("tool_calls", []),
            "tokens": reply.get("tokens", _estimate_tokens(prompt, text)),
        }


# --------------------------------------------------------------------- factory
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4o-mini"}


def make_client(env=None):
    """Build the adapter chosen by LLM_PROVIDER (anthropic | openai)."""
    env = os.environ if env is None else env
    provider = (env.get("LLM_PROVIDER") or "anthropic").lower()
    model = env.get("LLM_MODEL") or DEFAULT_MODELS.get(provider)
    base_url = env.get("LLM_BASE_URL") or None
    if provider == "anthropic":
        key = env.get("ANTHROPIC_API_KEY") or env.get("LLM_API_KEY")
        cls = AnthropicClient
    elif provider == "openai":
        key = env.get("OPENAI_API_KEY") or env.get("LLM_API_KEY")
        cls = OpenAIClient
    else:
        raise LLMError(f"unknown LLM_PROVIDER '{provider}' (use anthropic or openai)")
    if not key:
        raise LLMError(f"no API key set for provider '{provider}'")
    return cls(key, model, base_url=base_url)


def has_live_credentials(env=None):
    try:
        make_client(env)
        return True
    except LLMError:
        return False
