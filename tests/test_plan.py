import pytest

from team.plan import PlanError, extract_json, parse_plan

TASKS = '{"tasks": [{"question": "What is A?", "why": "w1"}, {"question": "What is B?", "why": "w2"}, {"question": "What is C?", "why": "w3"}]}'


def test_fenced_json_with_prose():
    raw = f"Sure! Here is the plan:\n```json\n{TASKS}\n```\nHope that helps."
    plan = parse_plan(raw)
    assert [t["id"] for t in plan] == ["T1", "T2", "T3"]
    assert plan[0] == {"id": "T1", "question": "What is A?", "why": "w1"}


def test_json_inside_prose_without_fence():
    assert len(parse_plan(f"Plan follows {TASKS} done")) == 3


def test_bare_list():
    raw = '[{"question": "Q one?", "why": "a"}, {"question": "Q two?", "why": "b"}]'
    assert [t["question"] for t in parse_plan(raw)] == ["Q one?", "Q two?"]


def test_duplicates_dropped_ignoring_case_spacing_and_question_mark():
    raw = '{"tasks": [{"question": "What is  A?"}, {"question": "what is a"}, {"question": "WHAT IS A ?"}, {"question": "Other"}]}'
    plan = parse_plan(raw)
    assert [t["question"] for t in plan] == ["What is  A?", "Other"]


def test_ids_have_no_gaps_after_dropping():
    raw = '[{"question":"a1"},{"question":"A1"},{"question":"b2"},{"question":"b2?"},{"question":"c3"}]'
    assert [t["id"] for t in parse_plan(raw)] == ["T1", "T2", "T3"]


def test_only_max_tasks_kept():
    raw = "[" + ",".join(f'{{"question": "q{i}"}}' for i in range(9)) + "]"
    plan = parse_plan(raw, max_tasks=4)
    assert len(plan) == 4 and plan[-1]["id"] == "T4"


def test_missing_why_defaults_to_empty():
    assert parse_plan('[{"question":"a"},{"question":"b"}]')[0]["why"] == ""


def test_no_json_raises_planerror_mentioning_json():
    with pytest.raises(PlanError, match="JSON"):
        parse_plan("I could not make a plan, sorry.")


def test_empty_text_raises_planerror():
    with pytest.raises(PlanError, match="JSON"):
        parse_plan("")


@pytest.mark.parametrize(
    "raw",
    ['{"plan": []}', '{"tasks": "nope"}', '"just a string"', "[1, 2, 3]", '[{"why": "no question"}, {"question": "ok"}]', '[{"question": ""}, {"question": "x"}]', '[{"question": 5}, {"question": "x"}]'],
)
def test_wrong_shape_raises_planerror(raw):
    with pytest.raises(PlanError):
        parse_plan(raw)


def test_too_few_distinct_tasks():
    with pytest.raises(PlanError, match="too few"):
        parse_plan('[{"question": "Same?"}, {"question": "same"}]')


def test_min_tasks_is_configurable():
    assert len(parse_plan('[{"question": "only one"}]', min_tasks=1)) == 1


def test_planerror_is_valueerror_and_only_exception():
    assert issubclass(PlanError, ValueError)
    for bad in ["", "x", "[", '{"tasks": 3}', "[null, null]"]:
        with pytest.raises(PlanError):
            parse_plan(bad)


def test_extract_json_skips_broken_braces():
    assert extract_json('noise { not json } then {"a": 1}') == {"a": 1}
