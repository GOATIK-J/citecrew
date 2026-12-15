"""Real tools: web_search and fetch_page (with an SSRF guard).

Both are plain functions so they can be unit-tested with the HTTP layer and the
DNS resolver replaced. build_toolbox() registers them in a ToolBox.
"""
import ipaddress
import os
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import requests

from .toolbox import ToolBox

MAX_PAGE_CHARS = 6000
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 3
TIMEOUT = (4, 8)  # connect, read seconds
USER_AGENT = "CiteCrew/0.1 (student research project; +https://github.com)"
ALLOWED_PORTS = {None, 80, 443}
TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


class BlockedURL(ValueError):
    """The URL points somewhere the fetcher refuses to go."""


# ------------------------------------------------------------------ SSRF guard
def _ip_blocked(ip):
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (not ip.is_global) or ip.is_multicast


def validate_public_url(url, resolver=None):
    """Return url if it is an http(s) URL whose host resolves only to public IPs.

    Raises BlockedURL otherwise. Blocks private, loopback, link-local, reserved,
    carrier-grade NAT and multicast ranges, embedded credentials and odd ports.
    """
    resolver = resolver or socket.getaddrinfo
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise BlockedURL(f"scheme '{parts.scheme}' not allowed; use http or https")
    if not parts.hostname:
        raise BlockedURL("URL has no host")
    if parts.username or parts.password:
        raise BlockedURL("URLs with embedded credentials are not allowed")
    try:
        port = parts.port
    except ValueError as exc:
        raise BlockedURL("invalid port") from exc
    if port not in ALLOWED_PORTS:
        raise BlockedURL(f"port {port} not allowed")
    try:
        infos = resolver(parts.hostname, port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise BlockedURL(f"cannot resolve host '{parts.hostname}'") from exc
    if not infos:
        raise BlockedURL(f"cannot resolve host '{parts.hostname}'")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if _ip_blocked(ip):
            raise BlockedURL(f"host '{parts.hostname}' resolves to a non-public address ({ip})")
    return url


# ------------------------------------------------------------------ HTML -> text
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "template"}
    BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "section", "article", "blockquote", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html):
    """Return (title, cleaned text) for an HTML document."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = "".join(parser.parts)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in text.split("\n")]
    return re.sub(r"\s+", " ", parser.title).strip(), "\n".join(ln for ln in lines if ln)


# ------------------------------------------------------------------ fetch_page
def fetch_page(url, _get=None, _resolver=None):
    """Fetch a public web page and return {"url","title","text","truncated"}.

    Redirects are followed by hand (max 3) and every hop is re-validated, so a
    public URL cannot bounce the server onto an internal address. Size and time
    limits apply. Text is truncated to about 6k characters.
    """
    get = _get or requests.get
    current = url.strip()
    for _ in range(MAX_REDIRECTS + 1):
        validate_public_url(current, _resolver)
        resp = get(
            current,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9"},
            timeout=TIMEOUT,
            allow_redirects=False,
            stream=True,
        )
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
            current = urljoin(current, resp.headers["Location"])
            resp.close()
            continue
        break
    else:
        raise RuntimeError(f"too many redirects (more than {MAX_REDIRECTS})")

    try:
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} from {current}")
        ctype = (resp.headers.get("Content-Type") or "text/html").split(";")[0].strip().lower()
        if ctype not in TEXT_TYPES:
            raise RuntimeError(f"unsupported content type '{ctype}' (only HTML and plain text)")
        chunks, size = [], 0
        for chunk in resp.iter_content(chunk_size=16384):
            chunks.append(chunk)
            size += len(chunk)
            if size >= MAX_BYTES:
                break
        raw = b"".join(chunks)[:MAX_BYTES]
        body = raw.decode(resp.encoding or "utf-8", errors="replace")
    finally:
        resp.close()

    title, text = html_to_text(body) if ctype != "text/plain" else ("", re.sub(r"[ \t]+", " ", body).strip())
    truncated = len(text) > MAX_PAGE_CHARS
    return {"url": current, "title": title, "text": text[:MAX_PAGE_CHARS], "truncated": truncated}


# ------------------------------------------------------------------ web_search
def _tavily(query, limit, post):
    resp = post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
        json={"query": query, "max_results": limit},
        timeout=15,
    )
    resp.raise_for_status()
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": (r.get("content") or "")[:300]}
        for r in resp.json().get("results", [])
    ]


def _ddgs(query, limit):
    from ddgs import DDGS  # imported lazily: optional dependency

    return [
        {"title": r.get("title", ""), "url": r.get("href", ""), "snippet": (r.get("body") or "")[:300]}
        for r in DDGS().text(query, max_results=limit)
    ]


def web_search(query, limit=5, _post=None):
    """Search the web; return [{"title","url","snippet"}]. Tavily if TAVILY_API_KEY
    is set, otherwise the free ddgs library."""
    limit = max(1, min(int(limit or 5), 8))
    if os.environ.get("TAVILY_API_KEY"):
        results = _tavily(query, limit, _post or requests.post)
    else:
        results = _ddgs(query, limit)
    return [r for r in results if r["url"].startswith(("http://", "https://"))]


# ------------------------------------------------------------------ registration
TOOL_PARAMS = {
    "web_search": {"query": "str", "limit": "int?"},
    "fetch_page": {"url": "str"},
}

TOOL_SPECS = [
    {
        "name": "web_search",
        "description": "Search the web. Returns a list of {title, url, snippet}. Snippets are not evidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search query"},
                "limit": {"type": "integer", "description": "max results (1-8, default 5)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": "Fetch a public web page and return its cleaned text (about 6000 characters).",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "full http(s) URL"}},
            "required": ["url"],
        },
    },
]


def build_tools(search=web_search, fetch=fetch_page):
    return {
        "web_search": {"fn": search, "params": TOOL_PARAMS["web_search"]},
        "fetch_page": {"fn": fetch, "params": TOOL_PARAMS["fetch_page"]},
    }


def build_toolbox(max_calls_per_agent=8, search=web_search, fetch=fetch_page):
    return ToolBox(build_tools(search, fetch), max_calls_per_agent=max_calls_per_agent)
