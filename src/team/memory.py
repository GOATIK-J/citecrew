"""Module 3 - memory.py: shared research notes with canonical sources.

Every researcher thread writes notes here. Sources are keyed by canonical URL
so the same page reached through different links becomes one id (S1, S2...),
and the same quote from the same source is stored only once.
"""
import re
import threading
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING = ("utm_", "mc_", "pk_", "hsa_")
TRACKING_EXACT = {"fbclid", "gclid", "dclid", "msclkid", "igshid", "ref", "ref_src", "yclid", "_ga"}


def _norm_quote(quote):
    """Normalise a quote for duplicate detection (case and whitespace)."""
    return re.sub(r"\s+", " ", quote).strip().lower()


def canonical_url(url):
    """Canonical form: https, lower-case host without www., no fragment or
    tracking params, remaining params sorted, no trailing slash (root stays /),
    empty path becomes /."""
    parts = urlsplit(url.strip())
    scheme = "https" if parts.scheme.lower() in ("http", "https") else parts.scheme.lower()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    if port and not ((parts.scheme.lower() == "http" and port == 80) or port == 443):
        host = f"{host}:{port}"
    path = parts.path or "/"
    if len(path) > 1:
        path = path.rstrip("/") or "/"
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k.lower() not in TRACKING_EXACT and not k.lower().startswith(TRACKING)
    ]
    query.sort()
    return urlunsplit((scheme, host, path, urlencode(query), ""))


def _blank(value):
    return not isinstance(value, str) or not value.strip()


class Memory:
    def __init__(self):
        self.notes = []  # [{"id": "N1", "source_id": "S1", ...}]
        self.sources = {}  # "S1" -> {"id", "url", "title", "canonical"}
        self._by_canonical = {}
        self._seen = set()  # (source_id, normalised quote)
        self._lock = threading.Lock()

    def add(self, note):
        """Store a note; return its id ("N1"...) or None if it was dropped.

        Dropped when claim, quote or url is blank, or when the same source
        already holds the same quote. A dropped note consumes no id.
        """
        if not isinstance(note, dict):
            return None
        if any(_blank(note.get(f)) for f in ("claim", "quote", "url")):
            return None
        canon = canonical_url(note["url"])
        with self._lock:
            sid = self._by_canonical.get(canon)
            if sid is None:
                sid = f"S{len(self.sources) + 1}"
                title = note.get("title")
                self.sources[sid] = {
                    "id": sid,
                    "url": note["url"].strip(),
                    "title": title.strip() if isinstance(title, str) and title.strip() else "",
                    "canonical": canon,
                }
                self._by_canonical[canon] = sid
            key = (sid, _norm_quote(note["quote"]))
            if key in self._seen:
                return None
            self._seen.add(key)
            nid = f"N{len(self.notes) + 1}"
            self.notes.append(
                {
                    "id": nid,
                    "source_id": sid,
                    "task_id": note.get("task_id"),
                    "agent": note.get("agent"),
                    "claim": note["claim"].strip(),
                    "quote": note["quote"].strip(),
                    "url": self.sources[sid]["url"],
                    "title": self.sources[sid]["title"],
                }
            )
            return nid

    def notes_for(self, task_id):
        with self._lock:
            return [n for n in self.notes if n["task_id"] == task_id]

    def source_list(self):
        with self._lock:
            return [
                {"id": s["id"], "url": s["url"], "title": s["title"]}
                for s in self.sources.values()
            ]
