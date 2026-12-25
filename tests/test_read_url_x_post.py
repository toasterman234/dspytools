"""Offline tests for read_url and read_x_post (board task_bd3accb2129c).

All HTTP is mocked through tools._reader_http_get and DNS through
socket.getaddrinfo, so the suite never touches the network.
"""

from __future__ import annotations

import json
import socket

import pytest

from dspytools.mcp import tools as mcp_tools

PAGE = """<!doctype html><html><head><title>Example  Page</title>
<style>body{color:red}</style><script>var x = "hidden";</script></head>
<body><h1>Hello</h1><p>First paragraph of the article.</p>
<p>Second paragraph with <a href="https://example.com">a link</a>.</p>
<script>more hidden script</script></body></html>"""

OEMBED = {
    "author_name": "Example Author",
    "author_url": "https://twitter.com/example",
    "html": '<blockquote class="twitter-tweet"><p lang="en" dir="ltr">Hello from the post &amp; more text</p>&mdash; Example Author (@example) <a href="https://twitter.com/example/status/1234567890">January 1, 2026</a></blockquote>',
    "type": "rich",
}


def _resp(
    status=200,
    text="",
    content_type="text/html; charset=utf-8",
    url="https://example.com/",
    error=None,
):
    return {
        "status_code": status,
        "final_url": url,
        "content_type": content_type,
        "text": text,
        "truncated": False,
        "error": error
        if error is not None
        else (None if status < 400 else f"HTTP {status}"),
    }


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def fake_gai(host, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    def no_http(*a, **k):
        raise AssertionError("unexpected real HTTP call")

    monkeypatch.setattr(mcp_tools.socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(mcp_tools, "_reader_http_get", no_http)


def _route(monkeypatch, routes, calls):
    def fake_get(url, timeout, max_bytes):
        calls.append(url)
        for prefix, resp in routes:
            if url.startswith(prefix):
                return resp(url) if callable(resp) else resp
        raise AssertionError(f"unmocked URL {url}")

    monkeypatch.setattr(mcp_tools, "_reader_http_get", fake_get)


def test_read_url_direct_200_html_extracts_text_and_title(monkeypatch):
    calls = []
    _route(monkeypatch, [("https://example.com/article", _resp(200, PAGE))], calls)
    out = json.loads(mcp_tools.tool_read_url("https://example.com/article"))
    assert out["ok"] is True
    assert out["method"] == "direct"
    assert out["status_code"] == 200
    assert out["title"] == "Example Page"
    assert "First paragraph of the article." in out["content"]
    assert "Second paragraph with a link." in out["content"]
    assert "hidden" not in out["content"]
    assert "<p>" not in out["content"]
    assert out["error"] is None
    assert calls == ["https://example.com/article"]


def test_read_url_direct_403_falls_back_to_jina(monkeypatch):
    calls = []
    reader_text = "Title: Reader Title\n\nURL Source: https://example.com/blocked\n\nMarkdown Content:\nThe article body from the reader."
    _route(
        monkeypatch,
        [
            (
                "https://r.jina.ai/",
                _resp(200, reader_text, "text/plain; charset=utf-8"),
            ),
            ("https://example.com/blocked", _resp(403, "Forbidden")),
        ],
        calls,
    )
    out = json.loads(mcp_tools.tool_read_url("https://example.com/blocked"))
    assert out["ok"] is True
    assert out["method"] == "r.jina.ai"
    assert out["title"] == "Reader Title"
    assert "The article body from the reader." in out["content"]
    assert calls == [
        "https://example.com/blocked",
        "https://r.jina.ai/https://example.com/blocked",
    ]
    assert any("HTTP 403" in t for t in out["tried"])


def test_read_url_js_shell_falls_back_to_jina(monkeypatch):
    calls = []
    shell = '<html><head><title>App</title></head><body><div id="root"></div><script src="/app.js"></script></body></html>'
    _route(
        monkeypatch,
        [
            (
                "https://r.jina.ai/",
                _resp(200, "Rendered content from the reader proxy.", "text/plain"),
            ),
            ("https://example.com/app", _resp(200, shell)),
        ],
        calls,
    )
    out = json.loads(mcp_tools.tool_read_url("https://example.com/app"))
    assert out["ok"] is True
    assert out["method"] == "r.jina.ai"
    assert "Rendered content from the reader proxy." in out["content"]


def test_read_url_both_blocked_is_honest_gap(monkeypatch):
    calls = []
    _route(
        monkeypatch,
        [
            ("https://r.jina.ai/", _resp(403, "blocked")),
            ("https://example.com/blocked", _resp(403, "Forbidden")),
        ],
        calls,
    )
    out = json.loads(mcp_tools.tool_read_url("https://example.com/blocked"))
    assert out["ok"] is False
    assert out["content"] == ""
    assert out["method"] is None
    assert len(calls) == 2
    joined = " | ".join(out["tried"])
    assert "direct GET https://example.com/blocked -> HTTP 403" in joined
    assert (
        "r.jina.ai GET https://r.jina.ai/https://example.com/blocked -> HTTP 403"
        in joined
    )
    assert "could not read URL" in out["error"]


@pytest.mark.parametrize(
    "bad",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "javascript:alert(1)",
        "example.com/no-scheme",
    ],
)
def test_read_url_rejects_invalid_scheme(bad):
    out = json.loads(mcp_tools.tool_read_url(bad))
    assert out["ok"] is False
    assert out["content"] == ""
    assert "rejected URL" in out["error"]


@pytest.mark.parametrize(
    "bad",
    [
        "http://localhost:8080/",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://[::1]/",
    ],
)
def test_read_url_rejects_local_and_private_targets(bad):
    out = json.loads(mcp_tools.tool_read_url(bad))
    assert out["ok"] is False
    assert out["content"] == ""
    assert "rejected URL" in out["error"]


def test_read_x_post_oembed_200_parses_author_and_text(monkeypatch):
    calls = []
    _route(
        monkeypatch,
        [
            (
                "https://publish.twitter.com/oembed",
                _resp(200, json.dumps(OEMBED), "application/json"),
            )
        ],
        calls,
    )
    out = json.loads(
        mcp_tools.tool_read_x_post("https://twitter.com/example/status/1234567890?s=20")
    )
    assert out["ok"] is True
    assert out["method"] == "oembed"
    assert out["post_id"] == "1234567890"
    assert out["url"] == "https://x.com/i/status/1234567890"
    assert out["author"] == "Example Author"
    assert "Hello from the post & more text" in out["content"]
    assert len(calls) == 1
    assert "omit_script=true" in calls[0]


def test_read_x_post_numeric_id(monkeypatch):
    calls = []
    _route(
        monkeypatch,
        [
            (
                "https://publish.twitter.com/oembed",
                _resp(200, json.dumps(OEMBED), "application/json"),
            )
        ],
        calls,
    )
    out = json.loads(mcp_tools.tool_read_x_post("1234567890"))
    assert out["ok"] is True
    assert out["post_id"] == "1234567890"


def test_read_x_post_oembed_404_falls_back_to_read_url(monkeypatch):
    calls = []
    _route(
        monkeypatch,
        [
            ("https://publish.twitter.com/oembed", _resp(404, "Not Found")),
            (
                "https://x.com/i/status/1234567890",
                _resp(200, PAGE, url="https://x.com/i/status/1234567890"),
            ),
        ],
        calls,
    )
    out = json.loads(
        mcp_tools.tool_read_x_post("https://x.com/example/status/1234567890")
    )
    assert out["ok"] is True
    assert out["method"] == "read_url/direct"
    assert "First paragraph of the article." in out["content"]
    assert any("oembed" in t and "HTTP 404" in t for t in out["tried"])
    assert any(t.startswith("read_url: direct GET") for t in out["tried"])


def test_read_x_post_both_blocked_honest_gap_with_connector_hint(monkeypatch):
    calls = []
    _route(
        monkeypatch,
        [
            ("https://publish.twitter.com/oembed", _resp(403, "blocked")),
            ("https://r.jina.ai/", _resp(429, "rate limited")),
            ("https://x.com/i/status/1234567890", _resp(403, "blocked")),
        ],
        calls,
    )
    out = json.loads(
        mcp_tools.tool_read_x_post("https://x.com/example/status/1234567890")
    )
    assert out["ok"] is False
    assert out["content"] == ""
    assert out["method"] is None
    assert len(calls) == 3
    joined = " | ".join(out["tried"])
    assert "oembed" in joined and "HTTP 403" in joined
    assert "read_url: direct GET" in joined
    assert "read_url: r.jina.ai GET" in joined and "HTTP 429" in joined
    assert "could not read X post" in out["error"]
    assert "getPostsById" in out["connector_hint"]
    assert "Executor" in out["connector_hint"]


def test_read_x_post_rejects_non_status_input():
    out = json.loads(mcp_tools.tool_read_x_post("https://example.com/not-x"))
    assert out["ok"] is False
    assert "rejected input" in out["error"]


def test_tools_registered_in_builtin_tools():
    for name, handler in (
        ("read_url", mcp_tools.tool_read_url),
        ("read_x_post", mcp_tools.tool_read_x_post),
    ):
        spec = mcp_tools.BUILTIN_TOOLS[name]
        assert spec["handler"] is handler
        assert spec["annotations"]["readOnlyHint"] is True
        assert spec["inputSchema"]["required"]
    from dspytools.mcp import server

    assert server._resolve_tool("read_url") is mcp_tools.BUILTIN_TOOLS["read_url"]
    dispatched = json.loads(
        server._dispatch("read_x_post", {"url_or_id": "https://example.com/x"})
    )
    assert dispatched["ok"] is False
