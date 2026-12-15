import json

import pytest
import requests

from team.budget import Budget, BudgetExceeded
from team.handoff import TransientError
from team.llm import AnthropicClient, FakeLLM, LLMError, LLMTransient, OpenAIClient, make_client
from team.team_llm import TeamLLM


class R:
    def __init__(self, data=None, status=200, text=""):
        self._d, self.status_code, self.text = data, status, text or json.dumps(data)

    def json(self):
        if self._d is None:
            raise ValueError("no json")
        return self._d


TOOLS = [{"name": "web_search", "description": "d", "parameters": {"type": "object", "properties": {}}}]
HISTORY = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "thinking", "tool_calls": [{"id": "c1", "name": "web_search", "args": {"query": "x"}}, {"id": "c2", "name": "web_search", "args": {"query": "y"}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "web_search", "content": "r1"},
    {"role": "tool", "tool_call_id": "c2", "name": "web_search", "content": "r2"},
]


def test_anthropic_request_and_response():
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return R({"content": [{"type": "text", "text": "hello"}, {"type": "tool_use", "id": "t1", "name": "web_search", "input": {"query": "q"}}], "usage": {"input_tokens": 10, "output_tokens": 5}})

    out = AnthropicClient("key", "m", post=post).complete("sys", HISTORY, TOOLS)
    assert out == {"text": "hello", "tool_calls": [{"id": "t1", "name": "web_search", "args": {"query": "q"}}], "tokens": 15}
    assert sent["url"].endswith("/v1/messages") and sent["headers"]["x-api-key"] == "key"
    assert sent["body"]["system"] == "sys" and sent["body"]["tools"][0]["input_schema"] == TOOLS[0]["parameters"]
    msgs = sent["body"]["messages"]
    assert msgs[1]["content"][1]["type"] == "tool_use"
    assert msgs[2]["role"] == "user" and [b["tool_use_id"] for b in msgs[2]["content"]] == ["c1", "c2"]  # merged results


def test_openai_request_and_response():
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        msg = {"content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "q"}'}}]}
        return R({"choices": [{"message": msg}], "usage": {"total_tokens": 42}})

    out = OpenAIClient("key", "m", base_url="https://x.test/v1/", post=post).complete("sys", HISTORY, TOOLS)
    assert out == {"text": "", "tool_calls": [{"id": "t1", "name": "web_search", "args": {"query": "q"}}], "tokens": 42}
    assert sent["url"] == "https://x.test/v1/chat/completions" and sent["headers"]["Authorization"] == "Bearer key"
    msgs = sent["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"query": "x"}
    assert msgs[3]["role"] == "tool" and msgs[3]["tool_call_id"] == "c1"


@pytest.mark.parametrize("cls", [AnthropicClient, OpenAIClient])
def test_http_errors_are_classified(cls):
    def client(resp):
        return cls("k", "m", post=lambda *a, **kw: resp)

    for status in (429, 500, 503):
        with pytest.raises(LLMTransient):
            client(R({}, status)).complete("s", [{"role": "user", "content": "x"}])
    for status in (400, 401, 404):
        with pytest.raises(LLMError):
            client(R({}, status)).complete("s", [{"role": "user", "content": "x"}])
    with pytest.raises(LLMError):
        client(R(None)).complete("s", [{"role": "user", "content": "x"}])


@pytest.mark.parametrize("exc", [requests.Timeout("t"), requests.ConnectionError("c")])
def test_network_errors_are_transient(exc):
    def post(*a, **kw):
        raise exc

    with pytest.raises(LLMTransient):
        AnthropicClient("k", "m", post=post).complete("s", [{"role": "user", "content": "x"}])


def test_make_client_from_env():
    assert isinstance(make_client({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k"}), AnthropicClient)
    c = make_client({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k", "LLM_MODEL": "mm", "LLM_BASE_URL": "https://g.test/openai"})
    assert isinstance(c, OpenAIClient) and c.model == "mm" and c.url == "https://g.test/openai/chat/completions"
    with pytest.raises(LLMError):
        make_client({"LLM_PROVIDER": "anthropic"})  # no key
    with pytest.raises(LLMError):
        make_client({"LLM_PROVIDER": "nope", "LLM_API_KEY": "k"})


def test_fake_llm_scripts():
    fake = FakeLLM(["one", {"text": "two", "tokens": 7}, ValueError("boom")])
    assert fake.complete("s", [])["text"] == "one"
    assert fake.complete("s", []) == {"text": "two", "tool_calls": [], "tokens": 7}
    with pytest.raises(ValueError):
        fake.complete("s", [])
    with pytest.raises(LLMError, match="exhausted"):
        fake.complete("s", [])
    assert len(fake.calls) == 4


# ---- TeamLLM
def test_team_llm_check_then_call_then_charge():
    order = []

    class Spy(Budget):
        def check(self, agent):
            order.append("check")
            super().check(agent)

        def charge(self, agent, tokens):
            order.append("charge")
            super().charge(agent, tokens)

    class Client:
        def complete(self, system, messages, tools=None):
            order.append("call")
            return {"text": "x", "tool_calls": [], "tokens": 9}

    llm = TeamLLM(Client(), Spy(100))
    llm.ask("writer", "s", [])
    assert order == ["check", "call", "charge"] and llm.budget.by_agent == {"writer": 9}


def test_team_llm_budget_exceeded_blocks_the_call():
    fake = FakeLLM(["never"])
    llm = TeamLLM(fake, Budget(10))
    llm.budget.charge("planner", 10)
    with pytest.raises(BudgetExceeded):
        llm.ask("planner", "s", [])
    assert fake.calls == []


@pytest.mark.parametrize("exc", [LLMTransient("429"), TimeoutError("slow"), ConnectionError("down")])
def test_team_llm_converts_transient_errors_and_charges_nothing(exc):
    llm = TeamLLM(FakeLLM([exc]), Budget(100))
    with pytest.raises(TransientError):
        llm.ask("writer", "s", [])
    assert llm.budget.used == 0


def test_team_llm_does_not_swallow_real_errors():
    llm = TeamLLM(FakeLLM([LLMError("bad key")]), Budget(100))
    with pytest.raises(LLMError):
        llm.ask("writer", "s", [])
