from team.memory import Memory, canonical_url

import pytest


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("HTTP://WWW.Example.COM/Path", "https://example.com/Path"),
        ("http://example.com", "https://example.com/"),
        ("https://example.com/", "https://example.com/"),
        ("https://example.com/a/b/", "https://example.com/a/b"),
        ("https://www.example.com/a#section", "https://example.com/a"),
        ("https://example.com/a?utm_source=x&b=2&a=1", "https://example.com/a?a=1&b=2"),
        ("https://example.com/a?fbclid=zzz&gclid=1", "https://example.com/a"),
        ("https://example.com/a?id=5&utm_medium=m", "https://example.com/a?id=5"),
        ("https://example.com:8443/a", "https://example.com:8443/a"),
        ("https://example.com:443/a", "https://example.com/a"),
        ("  https://example.com/a  ", "https://example.com/a"),
    ],
)
def test_canonical_url(raw, expected):
    assert canonical_url(raw) == expected


def test_same_page_different_urls_share_one_source():
    m = Memory()
    m.add({"task_id": "T1", "agent": "a", "claim": "c1", "quote": "q1", "url": "http://www.x.org/p/?utm_source=a"})
    m.add({"task_id": "T2", "agent": "b", "claim": "c2", "quote": "q2", "url": "https://x.org/p#frag"})
    assert list(m.sources) == ["S1"]
    assert [n["source_id"] for n in m.notes] == ["S1", "S1"]


def test_ids_sequence_for_notes_and_sources():
    m = Memory()
    ids = [
        m.add({"task_id": "T1", "claim": "c", "quote": f"q{i}", "url": f"https://x.org/{i % 2}"})
        for i in range(4)
    ]
    assert ids == ["N1", "N2", "N3", "N4"]
    assert list(m.sources) == ["S1", "S2"]


def test_duplicate_quote_dropped_without_using_an_id():
    m = Memory()
    assert m.add({"claim": "c", "quote": "Same quote", "url": "https://x.org/a"}) == "N1"
    assert m.add({"claim": "other claim", "quote": "  same   QUOTE ", "url": "https://www.x.org/a/"}) is None
    assert m.add({"claim": "c", "quote": "new quote", "url": "https://x.org/a"}) == "N2"  # no gap
    assert len(m.notes) == 2


def test_same_quote_on_different_source_is_kept():
    m = Memory()
    assert m.add({"claim": "c", "quote": "q", "url": "https://x.org/a"}) == "N1"
    assert m.add({"claim": "c", "quote": "q", "url": "https://x.org/b"}) == "N2"


@pytest.mark.parametrize("field", ["claim", "quote", "url"])
def test_blank_fields_dropped(field):
    m = Memory()
    note = {"claim": "c", "quote": "q", "url": "https://x.org/a"}
    for bad in ("", "   ", None):
        assert m.add(dict(note, **{field: bad})) is None
    assert m.notes == [] and m.sources == {}  # a dropped note must not even create a source


def test_dropped_duplicate_does_not_burn_source_id():
    m = Memory()
    m.add({"claim": "c", "quote": "q", "url": "https://x.org/a"})
    m.add({"claim": "c", "quote": "q", "url": "https://x.org/a"})
    m.add({"claim": "c", "quote": "q", "url": "https://x.org/b"})
    assert list(m.sources) == ["S1", "S2"]


def test_first_seen_url_and_title_kept():
    m = Memory()
    m.add({"claim": "c", "quote": "q1", "url": "http://www.x.org/a/", "title": "First"})
    m.add({"claim": "c", "quote": "q2", "url": "https://x.org/a", "title": "Second"})
    assert m.sources["S1"]["url"] == "http://www.x.org/a/"
    assert m.sources["S1"]["title"] == "First"


def test_notes_for_and_source_list():
    m = Memory()
    m.add({"task_id": "T1", "agent": "researcher:T1", "claim": "c", "quote": "q1", "url": "https://x.org/a", "title": "A"})
    m.add({"task_id": "T2", "agent": "researcher:T2", "claim": "c", "quote": "q2", "url": "https://x.org/b"})
    assert [n["id"] for n in m.notes_for("T1")] == ["N1"]
    assert m.notes_for("T9") == []
    assert m.source_list() == [
        {"id": "S1", "url": "https://x.org/a", "title": "A"},
        {"id": "S2", "url": "https://x.org/b", "title": ""},
    ]
    assert m.notes[0]["agent"] == "researcher:T1"


def test_non_dict_note_dropped():
    assert Memory().add("nope") is None
