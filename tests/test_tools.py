import socket

import pytest

from team import tools
from team.tools import BlockedURL, fetch_page, html_to_text, validate_public_url, web_search


def resolver_for(*ips):
    def resolve(host, port, type=None):
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    return resolve


PUBLIC = resolver_for("93.184.216.34")


@pytest.mark.parametrize(
    "ip",
    ["127.0.0.1", "10.1.2.3", "172.16.0.9", "192.168.1.1", "169.254.169.254", "0.0.0.0", "100.64.0.1", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1", "224.0.0.1"],
)
def test_private_and_local_addresses_blocked(ip):
    with pytest.raises(BlockedURL):
        validate_public_url("https://example.com/", resolver_for(ip))


def test_one_private_address_among_public_ones_blocks():
    with pytest.raises(BlockedURL):
        validate_public_url("https://example.com/", resolver_for("93.184.216.34", "10.0.0.1"))


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://example.com/x", "gopher://example.com", "javascript:alert(1)", "https://", "https://user:pw@example.com/", "https://example.com:22/", "http://example.com:8080/"],
)
def test_bad_urls_blocked(url):
    with pytest.raises(BlockedURL):
        validate_public_url(url, PUBLIC)


def test_unresolvable_host_blocked():
    def resolve(host, port, type=None):
        raise socket.gaierror("nope")

    with pytest.raises(BlockedURL):
        validate_public_url("https://nonexistent.invalid/", resolve)


def test_public_url_allowed():
    assert validate_public_url("https://example.com/a", PUBLIC) == "https://example.com/a"
    assert validate_public_url("http://example.com:80/a", PUBLIC)


def test_localhost_literal_blocked_with_real_resolver():
    for url in ("http://localhost/", "http://127.0.0.1/", "http://[::1]/", "http://169.254.169.254/latest/meta-data/"):
        with pytest.raises(BlockedURL):
            validate_public_url(url)


# ---- fetch_page with a mocked HTTP layer
class Resp:
    def __init__(self, body=b"", status=200, headers=None, encoding="utf-8"):
        self.body, self.status_code, self.encoding = body, status, encoding
        self.headers = {"Content-Type": "text/html; charset=utf-8", **(headers or {})}
        self.closed = False

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self.body), chunk_size):
            yield self.body[i : i + chunk_size]

    def close(self):
        self.closed = True


def getter(*responses):
    queue, seen = list(responses), []

    def get(url, **kw):
        seen.append((url, kw))
        return queue.pop(0)

    get.seen = seen
    return get


HTML = b"<html><head><title> My  Page </title><style>x{}</style></head><body><nav>menu</nav><script>evil()</script><h1>Head</h1><p>Hello <b>world</b>.</p><footer>foot</footer></body></html>"


def test_fetch_cleans_html():
    page = fetch_page("https://example.com/a", _get=getter(Resp(HTML)), _resolver=PUBLIC)
    assert page["title"] == "My Page"
    assert "Hello world." in page["text"] and "Head" in page["text"]
    assert "evil" not in page["text"] and "menu" not in page["text"] and "foot" not in page["text"]
    assert page["url"] == "https://example.com/a" and page["truncated"] is False


def test_fetch_sets_timeout_and_disables_auto_redirects():
    get = getter(Resp(HTML))
    fetch_page("https://example.com/a", _get=get, _resolver=PUBLIC)
    kw = get.seen[0][1]
    assert kw["timeout"] and kw["allow_redirects"] is False and kw["stream"] is True


def test_fetch_truncates_to_about_6k_chars():
    body = b"<p>" + b"word " * 5000 + b"</p>"
    page = fetch_page("https://example.com/a", _get=getter(Resp(body)), _resolver=PUBLIC)
    assert len(page["text"]) == tools.MAX_PAGE_CHARS and page["truncated"] is True


def test_fetch_enforces_size_limit(monkeypatch):
    monkeypatch.setattr(tools, "MAX_BYTES", 100)
    resp = Resp(b"<p>" + b"a" * 10_000 + b"</p>")
    page = fetch_page("https://example.com/a", _get=getter(resp), _resolver=PUBLIC)
    assert len(page["text"]) <= 100 and resp.closed


def test_fetch_follows_public_redirect_and_reports_final_url():
    get = getter(Resp(status=301, headers={"Location": "/b"}), Resp(HTML))
    page = fetch_page("https://example.com/a", _get=get, _resolver=PUBLIC)
    assert page["url"] == "https://example.com/b" and len(get.seen) == 2


def test_redirect_to_private_address_is_blocked():
    def resolve(host, port, type=None):
        ip = "10.0.0.5" if host == "internal.example" else "93.184.216.34"
        return resolver_for(ip)(host, port)

    get = getter(Resp(status=302, headers={"Location": "http://internal.example/admin"}))
    with pytest.raises(BlockedURL):
        fetch_page("https://example.com/a", _get=get, _resolver=resolve)
    assert len(get.seen) == 1  # the internal URL was never requested


def test_too_many_redirects():
    loop = [Resp(status=302, headers={"Location": "https://example.com/a"}) for _ in range(10)]
    with pytest.raises(RuntimeError, match="redirect"):
        fetch_page("https://example.com/a", _get=getter(*loop), _resolver=PUBLIC)


def test_http_error_and_unsupported_type():
    with pytest.raises(RuntimeError, match="404"):
        fetch_page("https://example.com/a", _get=getter(Resp(status=404)), _resolver=PUBLIC)
    with pytest.raises(RuntimeError, match="content type"):
        fetch_page("https://example.com/a", _get=getter(Resp(b"%PDF", headers={"Content-Type": "application/pdf"})), _resolver=PUBLIC)


def test_plain_text_page():
    page = fetch_page("https://example.com/a.txt", _get=getter(Resp(b"just  text", headers={"Content-Type": "text/plain"})), _resolver=PUBLIC)
    assert page["text"] == "just text"


def test_blocked_url_is_refused_before_any_request():
    get = getter()
    with pytest.raises(BlockedURL):
        fetch_page("http://127.0.0.1/", _get=get)
    assert get.seen == []


def test_html_to_text_handles_entities():
    assert html_to_text("<p>a &amp; b</p>")[1] == "a & b"


# ---- web_search
def test_web_search_uses_tavily_when_key_set(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    sent = {}

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": [{"title": "T", "url": "https://a.org", "content": "c" * 500}, {"title": "bad", "url": "javascript:x", "content": ""}]}

    def post(url, **kw):
        sent.update(kw, url=url)
        return R()

    out = web_search("hello", 3, _post=post)
    assert out == [{"title": "T", "url": "https://a.org", "snippet": "c" * 300}]
    assert sent["json"] == {"query": "hello", "max_results": 3} and sent["headers"]["Authorization"] == "Bearer k"


def test_web_search_falls_back_to_ddgs(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(tools, "_ddgs", lambda q, n: [{"title": q, "url": "https://b.org", "snippet": str(n)}])
    assert web_search("x", 99) == [{"title": "x", "url": "https://b.org", "snippet": "8"}]  # limit clamped to 8


def test_toolbox_registration_and_schema():
    tb = tools.build_toolbox()
    assert set(tb.tools) == {"web_search", "fetch_page"}
    assert tb.tools["web_search"]["params"] == {"query": "str", "limit": "int?"}
    assert not tb.call("a", "fetch_page", {"url": 5})["ok"]
    out = tb.call("a", "fetch_page", {"url": "http://127.0.0.1/"})
    assert not out["ok"] and "BlockedURL" in out["error"]
