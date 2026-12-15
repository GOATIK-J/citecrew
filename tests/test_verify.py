from team.verify import check_report, content_words, overlap, split_sentences

SOURCES = {
    "S1": {"quotes": ["Retrieval grounds language model answers in retrieved documents."]},
    "S2": {"quotes": ["Citations can be misleading because models attach sources to unsupported claims."]},
}


def status_of(report, **kw):
    return [s["status"] for s in check_report(report, SOURCES, **kw)["sentences"]]


def test_ok():
    out = check_report("Retrieval grounds language model answers in retrieved documents. [S1]", SOURCES)
    s = out["sentences"][0]
    assert s["status"] == "ok" and s["ids"] == ["S1"] and s["support"] >= 0.9
    assert out["ok"] is True and out["counts"]["ok"] == 1


def test_uncited():
    assert status_of("Retrieval grounds language model answers.") == ["uncited"]


def test_unknown_id():
    assert status_of("Retrieval grounds answers. [S9]") == ["unknown_id"]


def test_unsupported():
    out = check_report("Bananas ripen quickly in warm kitchens. [S1]", SOURCES)
    assert out["sentences"][0]["status"] == "unsupported"
    assert out["sentences"][0]["support"] < 0.3 and out["ok"] is False


def test_all_four_statuses_and_counts():
    report = (
        "Retrieval grounds language model answers in retrieved documents. [S1]\n"
        "No citation here at all.\n"
        "Retrieval grounds answers. [S5]\n"
        "Bananas ripen quickly in warm kitchens. [S2]\n"
    )
    out = check_report(report, SOURCES)
    assert [s["status"] for s in out["sentences"]] == ["ok", "uncited", "unknown_id", "unsupported"]
    assert out["counts"] == {"ok": 1, "uncited": 1, "unknown_id": 1, "unsupported": 1}
    assert out["ok"] is False


def test_empty_report_is_not_ok():
    for empty in ("", "   \n  ", "# Only a heading\n\n## Another"):
        out = check_report(empty, SOURCES)
        assert out["ok"] is False and out["sentences"] == []
        assert out["counts"] == {"ok": 0, "uncited": 0, "unknown_id": 0, "unsupported": 0}


def test_unknown_id_mixed_with_known_is_unknown_id():
    assert status_of("Retrieval grounds language model answers in retrieved documents. [S1][S7]") == ["unknown_id"]


def test_status_priority_uncited_beats_everything():
    assert status_of("Bananas ripen quickly.") == ["uncited"]
    assert status_of("Bananas ripen quickly. [S9]") == ["unknown_id"]  # unknown beats unsupported


def test_multiple_citations_combine_sources():
    s = "Retrieval grounds answers in documents while citations can be misleading. [S1][S2]"
    out = check_report(s, SOURCES)
    assert out["sentences"][0]["ids"] == ["S1", "S2"] and out["sentences"][0]["status"] == "ok"


def test_citation_after_full_stop_and_before_both_work():
    assert status_of("Retrieval grounds language model answers in retrieved documents [S1].") == ["ok"]
    assert status_of("Retrieval grounds language model answers in retrieved documents. [S1]") == ["ok"]


def test_headings_skipped_bullets_stripped():
    report = "# Title\n## Section\n- Retrieval grounds language model answers in retrieved documents. [S1]\n1. Citations can be misleading. [S2]\n"
    out = check_report(report, SOURCES)
    assert len(out["sentences"]) == 2
    assert not out["sentences"][0]["text"].startswith("-")


def test_two_sentences_on_one_line_split():
    sents = split_sentences("First claim here. [S1] Second claim here. [S2][S1]")
    assert sents == ["First claim here. [S1]", "Second claim here. [S2][S1]"]


def test_decimals_do_not_split():
    assert len(split_sentences("Accuracy rose to 3.5 percent overall. [S1]")) == 1


def test_min_overlap_threshold():
    text = "Retrieval grounds bananas quickly. [S1]"
    assert status_of(text, min_overlap=0.2) == ["ok"]
    assert status_of(text, min_overlap=0.9) == ["unsupported"]


def test_source_without_quotes_is_unsupported():
    out = check_report("Something specific happened. [S3]", {"S3": {"quotes": []}})
    assert out["sentences"][0]["status"] == "unsupported" and out["sentences"][0]["support"] == 0.0


def test_helpers():
    assert content_words("The [S1] retrieval of the Documents!") == {"retrieval", "document"}
    assert overlap({"a", "b"}, {"a"}) == 0.5
    assert overlap(set(), {"a"}) == 0.0
