import copy

from team.handoff import TransientError, handoff, validate_result

ENV = {"task_id": "T1", "question": "q", "why": "w"}
NOTE = {"claim": "c", "quote": "q", "url": "https://a.org/x"}


def ok_result(**over):
    r = {"task_id": "T1", "status": "done", "notes": [dict(NOTE)]}
    r.update(over)
    return r


# ---- validate_result
def test_validate_accepts_good_result():
    assert validate_result(ok_result(), ENV) is None


def test_validate_partial_with_no_notes_is_allowed():
    assert validate_result(ok_result(status="partial", notes=[]), ENV) is None


def test_validate_task_id_mismatch_names_task_id():
    assert "task_id" in validate_result(ok_result(task_id="T9"), ENV)


def test_validate_bad_status():
    assert "status" in validate_result(ok_result(status="finished"), ENV)


def test_validate_done_needs_a_note():
    assert "note" in validate_result(ok_result(notes=[]), ENV)


def test_validate_notes_must_be_list_of_dicts():
    assert validate_result(ok_result(notes="x"), ENV)
    assert validate_result(ok_result(notes=["x"]), ENV)


def test_validate_note_fields_nonempty_strings():
    for field in ("claim", "quote", "url"):
        for bad in ("", "   ", None, 5):
            note = dict(NOTE, **{field: bad})
            assert field in validate_result(ok_result(notes=[note]), ENV)
        note = dict(NOTE)
        del note[field]
        assert field in validate_result(ok_result(notes=[note]), ENV)


def test_validate_url_scheme():
    assert "url" in validate_result(ok_result(notes=[dict(NOTE, url="ftp://x.org")]), ENV)
    assert validate_result(ok_result(notes=[dict(NOTE, url="http://x.org")]), ENV) is None


def test_validate_non_dict_result():
    assert validate_result("nope", ENV)


# ---- handoff
def test_valid_result_returned():
    out = handoff(ENV, lambda e: ok_result())
    assert out == {"task_id": "T1", "status": "done", "notes": [NOTE], "attempts": 1, "error": None}


def test_partial_status_passes_through():
    out = handoff(ENV, lambda e: ok_result(status="partial"))
    assert out["status"] == "partial" and out["error"] is None


def test_transient_then_ok_retries_same_envelope():
    seen = []

    def worker(env):
        seen.append(copy.deepcopy(env))
        if len(seen) == 1:
            raise TransientError("429")
        return ok_result()

    out = handoff(ENV, worker)
    assert out["status"] == "done" and out["attempts"] == 2
    assert seen[0] == seen[1] == ENV  # no feedback added


def test_transient_exhausted_gives_failed():
    def worker(env):
        raise TransientError("boom")

    out = handoff(ENV, worker, retries=2)
    assert out["status"] == "failed" and out["attempts"] == 3
    assert out["error"] == "TransientError: boom" and out["notes"] == []


def test_invalid_then_fixed_with_feedback():
    seen = []

    def worker(env):
        seen.append(copy.deepcopy(env))
        return ok_result(notes=[]) if len(seen) == 1 else ok_result()

    out = handoff(ENV, worker)
    assert out["status"] == "done" and out["attempts"] == 2
    assert "feedback" not in seen[0]
    assert "note" in seen[1]["feedback"]


def test_invalid_exhausted_gives_invalid():
    out = handoff(ENV, lambda e: ok_result(status="weird"), retries=1)
    assert out["status"] == "invalid" and out["attempts"] == 2
    assert "status" in out["error"] and out["notes"] == []


def test_bug_fails_immediately_without_retry():
    calls = []

    def worker(env):
        calls.append(1)
        raise KeyError("oops")

    out = handoff(ENV, worker, retries=5)
    assert len(calls) == 1 and out["attempts"] == 1
    assert out["status"] == "failed" and out["error"].startswith("KeyError:")


def test_zero_retries_means_one_attempt():
    calls = []
    out = handoff(ENV, lambda e: calls.append(1) or ok_result(notes=[]), retries=0)
    assert len(calls) == 1 and out["status"] == "invalid"


def test_never_modifies_callers_envelope():
    env = copy.deepcopy(ENV)

    def worker(e):
        e["mutated"] = True
        return ok_result(notes=[])

    handoff(env, worker)
    assert env == ENV


def test_invalid_then_transient_then_ok_keeps_feedback():
    seen = []

    def worker(env):
        seen.append(copy.deepcopy(env))
        if len(seen) == 1:
            return ok_result(notes=[])
        if len(seen) == 2:
            raise TransientError("t")
        return ok_result()

    out = handoff(ENV, worker, retries=2)
    assert out["status"] == "done" and out["attempts"] == 3
    assert seen[2].get("feedback") and seen[2] == seen[1]
