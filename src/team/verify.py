"""Module 4 - verify.py: per-sentence citation check.

check_report() answers a narrow question: does every sentence carry a citation
to a known source, and do its content words overlap that source's saved quotes?
It measures word overlap, NOT truth (see README "Limits").
"""
import re

CITE = re.compile(r"\[S(\d+)\]")
WORD = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    how if in into is it its may more most not of on or our s such than that the their
    them then there these they this those to was we were what when where which while
    who why will with would you your also about each other some any only very""".split()
)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SENTENCE = re.compile(r".+?[.!?](?:\s*\[S\d+\])*(?=\s|$)", re.DOTALL)


def split_sentences(text):
    """Split markdown into sentences. Headings and blank lines are skipped.

    Citations written after the full stop ("Claim. [S1]") stay attached to the
    sentence they follow. Returns the sentences as they appear in the text.
    """
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or set(stripped) <= set("-=_*| "):
            continue
        stripped = _BULLET.sub("", stripped)
        pos = 0
        for m in _SENTENCE.finditer(stripped):
            out.append(m.group(0).strip())
            pos = m.end()
        rest = stripped[pos:].strip()
        if rest:
            out.append(rest)
    return out


def _stem(word):
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_words(text):
    """Set of lower-case content words (citations and stop words removed)."""
    words = WORD.findall(CITE.sub(" ", text).lower())
    return {_stem(w) for w in words if w not in STOP and len(w) > 1}


def overlap(sentence_words, source_words):
    """Fraction of the sentence's content words found in the source words."""
    if not sentence_words:
        return 0.0
    return len(sentence_words & source_words) / len(sentence_words)


def check_report(report, sources, min_overlap=0.3):
    """Check every sentence. sources = {"S1": {"quotes": [...]}}.

    Status, in this order: uncited, unknown_id, unsupported, ok.
    Returns {"ok", "sentences": [{"text","ids","status","support"}], "counts"}.
    ok is False for an empty report.
    """
    sentences = []
    counts = {"ok": 0, "uncited": 0, "unknown_id": 0, "unsupported": 0}
    for text in split_sentences(report or ""):
        ids = []
        for n in CITE.findall(text):
            sid = f"S{n}"
            if sid not in ids:
                ids.append(sid)
        support = 0.0
        if not ids:
            status = "uncited"
        elif any(i not in sources for i in ids):
            status = "unknown_id"
        else:
            quote_words = set()
            for i in ids:
                for quote in sources[i].get("quotes", []):
                    quote_words |= content_words(quote)
            support = round(overlap(content_words(text), quote_words), 2)
            status = "ok" if support >= min_overlap else "unsupported"
        counts[status] += 1
        sentences.append({"text": text, "ids": ids, "status": status, "support": support})
    return {
        "ok": bool(sentences) and counts["ok"] == len(sentences),
        "sentences": sentences,
        "counts": counts,
    }
