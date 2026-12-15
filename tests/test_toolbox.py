import threading

from team.toolbox import ToolBox


def make(cap=8):
    log = []

    def search(query, limit=5):
        log.append((query, limit))
        return [f"r:{query}:{limit}"]

    def boom(query):
        log.append(("boom", query))
        raise RuntimeError("nope")

    tools = {
        "search": {"fn": search, "params": {"query": "str", "limit": "int?"}},
        "boom": {"fn": boom, "params": {"query": "str"}},
    }
    return ToolBox(tools, max_calls_per_agent=cap), log


def test_ok_result_and_defaults():
    tb, log = make()
    out = tb.call("a", "search", {"query": "x"})
    assert out == {"ok": True, "result": ["r:x:5"], "cached": False}
    assert tb.calls == 1 and tb.hits == 0


def test_optional_argument_passed_through():
    tb, log = make()
    assert tb.call("a", "search", {"query": "x", "limit": 2})["result"] == ["r:x:2"]


def test_unknown_tool_lists_available():
    tb, _ = make()
    out = tb.call("a", "nope", {})
    assert out["ok"] is False
    assert out["error"] == "unknown tool 'nope'; available: search, boom"


def test_missing_required_argument_named():
    tb, _ = make()
    out = tb.call("a", "search", {})
    assert not out["ok"] and "'query'" in out["error"]


def test_wrong_type_names_argument():
    tb, _ = make()
    out = tb.call("a", "search", {"query": 5})
    assert not out["ok"] and "'query'" in out["error"] and "str" in out["error"]


def test_bool_rejected_for_int():
    tb, _ = make()
    out = tb.call("a", "search", {"query": "x", "limit": True})
    assert not out["ok"] and "'limit'" in out["error"]


def test_unexpected_argument_rejected():
    tb, _ = make()
    out = tb.call("a", "search", {"query": "x", "bogus": 1})
    assert not out["ok"] and "'bogus'" in out["error"]


def test_non_dict_args_rejected():
    tb, _ = make()
    assert not tb.call("a", "search", "x")["ok"]


def test_cache_hit_flag_and_counters():
    tb, log = make()
    tb.call("a", "search", {"query": "x"})
    out = tb.call("a", "search", {"query": "x"})
    assert out["cached"] is True and out["ok"] and len(log) == 1
    assert tb.hits == 1 and tb.calls == 1


def test_cache_key_ignores_dict_order_and_is_shared_between_agents():
    tb, log = make()
    tb.call("a", "search", {"query": "x", "limit": 3})
    out = tb.call("b", "search", {"limit": 3, "query": "x"})
    assert out["cached"] is True and len(log) == 1


def test_cache_hit_does_not_count_toward_cap():
    tb, _ = make(cap=1)
    assert tb.call("a", "search", {"query": "x"})["ok"]
    for _ in range(5):
        assert tb.call("a", "search", {"query": "x"})["cached"] is True
    assert tb.agent_calls["a"] == 1


def test_cap_blocks_real_calls_per_agent():
    tb, log = make(cap=2)
    assert tb.call("a", "search", {"query": "1"})["ok"]
    assert tb.call("a", "search", {"query": "2"})["ok"]
    out = tb.call("a", "search", {"query": "3"})
    assert not out["ok"] and "cap" in out["error"] and len(log) == 2
    assert tb.call("b", "search", {"query": "3"})["ok"]  # another agent still has budget


def test_failed_call_counts_against_cap_but_is_not_cached():
    tb, log = make(cap=2)
    first = tb.call("a", "boom", {"query": "x"})
    assert not first["ok"] and "RuntimeError: nope" in first["error"]
    second = tb.call("a", "boom", {"query": "x"})  # runs again: not cached
    assert not second["ok"] and len(log) == 2
    third = tb.call("a", "boom", {"query": "x"})
    assert not third["ok"] and "cap" in third["error"] and len(log) == 2


def test_check_order_unknown_before_validation_before_cache_before_cap():
    tb, _ = make(cap=1)
    tb.call("a", "search", {"query": "x"})  # fills cap and cache
    # invalid args are reported even though the cap is reached
    assert "'query'" in tb.call("a", "search", {})["error"]
    # a cached call is served even though the cap is reached
    assert tb.call("a", "search", {"query": "x"})["cached"] is True
    # a new real call is refused by the cap
    assert "cap" in tb.call("a", "search", {"query": "y"})["error"]
    # unknown tool beats everything
    assert tb.call("a", "zzz", {})["error"].startswith("unknown tool")


def test_validation_errors_do_not_use_cap():
    tb, _ = make(cap=1)
    for _ in range(3):
        tb.call("a", "search", {"query": 1})
    assert tb.call("a", "search", {"query": "x"})["ok"]


def test_thread_safe_cap():
    tb, log = make(cap=5)
    results = []

    def go(i):
        results.append(tb.call("a", "search", {"query": str(i)})["ok"])

    threads = [threading.Thread(target=go, args=(i,)) for i in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(results) == 5 and len(log) == 5
