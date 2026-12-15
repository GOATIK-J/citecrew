import pytest

from team.budget import Budget, BudgetExceeded


def scope_of(budget, agent):
    with pytest.raises(BudgetExceeded) as exc:
        budget.check(agent)
    return exc.value.scope


def test_check_passes_when_within_limits():
    Budget(100, per_role={"writer": 50}, max_calls=3).check("writer")


def test_check_order_total_then_calls_then_agent():
    b = Budget(100, per_role={"writer": 10}, max_calls=1)
    b.charge("writer", 100)  # exhausts total AND calls AND role
    assert scope_of(b, "writer") == "total"
    b2 = Budget(100, per_role={"writer": 10}, max_calls=1)
    b2.charge("writer", 20)  # calls and role exhausted, total fine
    assert scope_of(b2, "writer") == "calls"
    b3 = Budget(100, per_role={"writer": 10}, max_calls=5)
    b3.charge("writer", 20)  # only role exhausted
    assert scope_of(b3, "writer") == "agent"


def test_exception_carries_scope_and_agent():
    b = Budget(5)
    b.charge("planner", 5)
    with pytest.raises(BudgetExceeded) as exc:
        b.check("planner")
    assert exc.value.scope == "total" and exc.value.agent == "planner"


def test_role_is_name_before_colon_and_cap_is_shared():
    b = Budget(1000, per_role={"researcher": 100})
    b.charge("researcher:T1", 60)
    b.check("researcher:T2")
    b.charge("researcher:T2", 40)
    assert scope_of(b, "researcher:T3") == "agent"
    b.check("writer")  # other roles are unaffected
    assert b.by_role["researcher"] == 100 and b.by_agent["researcher:T1"] == 60


def test_charge_validation():
    b = Budget(100)
    for bad in (-1, 1.5, "5", None, True):
        with pytest.raises(ValueError):
            b.charge("writer", bad)
    assert b.used == 0 and b.calls == 0
    b.charge("writer", 0)  # zero is a legal charge
    assert b.calls == 1


def test_charge_never_raises_budgetexceeded():
    b = Budget(10, per_role={"writer": 5}, max_calls=1)
    b.charge("writer", 500)
    b.charge("writer", 500)
    assert b.used == 1000


def test_remaining_never_below_zero_and_respects_role_cap():
    b = Budget(100, per_role={"writer": 30})
    assert b.remaining("writer") == 30
    assert b.remaining("planner") == 100
    b.charge("writer", 50)
    assert b.remaining("writer") == 0
    b.charge("planner", 200)
    assert b.remaining("planner") == 0 and b.remaining("writer") == 0


def test_remaining_uses_total_when_lower_than_role_cap():
    b = Budget(100, per_role={"writer": 90})
    b.charge("planner", 80)
    assert b.remaining("writer") == 20


def test_summary():
    b = Budget(100, per_role={"writer": 40}, max_calls=9)
    b.charge("writer", 30)
    b.charge("researcher:T1", 10)
    s = b.summary()
    assert s["used"] == 40 and s["remaining"] == 60 and s["calls"] == 2 and s["max_calls"] == 9
    assert s["by_role"] == {"writer": 30, "researcher": 10}
    assert s["by_agent"] == {"writer": 30, "researcher:T1": 10}
    assert s["total_tokens"] == 100 and s["per_role"] == {"writer": 40}


def test_summary_remaining_clamped():
    b = Budget(10)
    b.charge("a", 50)
    assert b.summary()["remaining"] == 0
