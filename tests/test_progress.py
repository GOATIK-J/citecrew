from team.orchestrator import run
from team.progress import ProgressState

from test_orchestrator import make_cfg, Q


def test_progress_state_follows_a_full_run():
    events = []
    run(Q, make_cfg(flawed=True, on_event=events.append))
    st = ProgressState()
    for e in events:
        st.apply(e)
    assert st.stage == "done" and set(st.plan) == {"T1", "T2", "T3", "T4"}
    assert all(t["status"] == "done" and t["notes"] > 0 for t in st.plan.values())
    assert st.tool_calls >= 8 and st.cache_hits >= 1
    assert len(st.verify_rounds) == 2  # flawed draft + repaired draft
