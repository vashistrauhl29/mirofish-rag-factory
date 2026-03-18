"""Unit tests for Phase 2: Fetcher Layer.

All external network calls are intercepted by ``respx_mock`` (pytest fixture
from the ``respx`` package).  Zero live network requests are made during
any test in this module.

Coverage
--------
- _RateLimiter         : sleep behaviour, per-domain independence
- HTTPFetcher          : happy path, robots.txt allow/deny/missing,
                         HTTP 4xx/5xx, skipped robots check, headers
- PDFFetcher           : happy path, Accept header, wrong content-type
- GitHubFetcher        : token env/ctor, README+docs, README-only,
                         no-content error, invalid URLs, API errors
- _parse_github_repo   : valid and invalid URL patterns
"""

from __future__ import annotations

import asyncio
import base64
import time
from typing import Any
from unittest.mock import patch

import httpx
import pytest
import respx

from harvester.config import SourceConfig
from harvester.exceptions import FetchError, HarvesterConfigError
from harvester.fetchers import (
    GitHubFetcher,
    HTTPFetcher,
    PDFFetcher,
    _parse_github_repo,
    _RateLimiter,
)
from harvester.models import RawDocument

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_BASE = "https://example.com"
_PAGE = f"{_BASE}/paper"
_ROBOTS = f"{_BASE}/robots.txt"
_GITHUB_REPO = "https://api.github.com/repos/acme/myrepo"


def _make_source(
    url: str = _PAGE,
    *,
    source_id: str = "test_src",
    respect_robots_txt: bool = False,
    rate_limit_rps: float = 1000.0,
    timeout_seconds: int = 10,
    parser: str = "html",
    fetcher: str = "http",
) -> SourceConfig:
    """Build a minimal :class:`SourceConfig` for testing."""
    return SourceConfig(
        id=source_id,
        name="Test Source",
        url=url,
        source_type="whitepaper",
        fetcher=fetcher,  # type: ignore[arg-type]
        parser=parser,  # type: ignore[arg-type]
        topic_tags=("rag",),
        rate_limit_rps=rate_limit_rps,
        respect_robots_txt=respect_robots_txt,
        timeout_seconds=timeout_seconds,
        max_retries=3,
    )


@pytest.fixture
def http_source() -> SourceConfig:
    return _make_source(respect_robots_txt=False)


@pytest.fixture
def robots_source() -> SourceConfig:
    return _make_source(respect_robots_txt=True)


@pytest.fixture
def pdf_source() -> SourceConfig:
    return _make_source(url=f"{_BASE}/paper.pdf", parser="pdf")


@pytest.fixture
def github_source() -> SourceConfig:
    return _make_source(url=_GITHUB_REPO, fetcher="github", parser="markdown")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HTML_RESPONSE = httpx.Response(
    200,
    content=b"<html><body>content</body></html>",
    headers={"content-type": "text/html; charset=utf-8"},
)

_PDF_RESPONSE = httpx.Response(
    200,
    content=b"%PDF-1.4 binary content",
    headers={"content-type": "application/pdf"},
)


def _github_readme_response(text: str = "# README") -> httpx.Response:
    encoded = base64.b64encode(text.encode()).decode()
    return httpx.Response(200, json={"content": encoded, "encoding": "base64"})


# ===========================================================================
# _RateLimiter
# ===========================================================================


@pytest.mark.unit
async def test_rate_limiter_no_sleep_on_first_request() -> None:
    sleep_calls: list[float] = []

    async def mock_sleep(duration: float) -> None:
        sleep_calls.append(duration)

    with patch.object(asyncio, "sleep", new=mock_sleep):
        limiter = _RateLimiter()
        await limiter.acquire("example.com", rps=1.0)

    assert sleep_calls == [], "First request should not sleep"


@pytest.mark.unit
async def test_rate_limiter_sleeps_on_immediate_second_request() -> None:
    sleep_calls: list[float] = []

    async def mock_sleep(duration: float) -> None:
        sleep_calls.append(duration)

    with patch.object(asyncio, "sleep", new=mock_sleep):
        limiter = _RateLimiter()
        await limiter.acquire("example.com", rps=1.0)
        # Second call immediately — elapsed ≈ 0, min_interval = 1.0 → sleep ~1.0
        await limiter.acquire("example.com", rps=1.0)

    assert len(sleep_calls) == 1
    assert sleep_calls[0] > 0


@pytest.mark.unit
async def test_rate_limiter_independent_domains() -> None:
    sleep_calls: list[float] = []

    async def mock_sleep(duration: float) -> None:
        sleep_calls.append(duration)

    with patch.object(asyncio, "sleep", new=mock_sleep):
        limiter = _RateLimiter()
        await limiter.acquire("example.com", rps=1.0)
        # Different domain — first request, should NOT sleep
        await limiter.acquire("other.com", rps=1.0)

    assert sleep_calls == [], "First request to a new domain must not sleep"


@pytest.mark.unit
async def test_rate_limiter_high_rps_no_sleep() -> None:
    sleep_calls: list[float] = []

    async def mock_sleep(duration: float) -> None:
        sleep_calls.append(duration)

    with patch.object(asyncio, "sleep", new=mock_sleep):
        limiter = _RateLimiter()
        await limiter.acquire("example.com", rps=10_000.0)
        # min_interval = 0.0001 s; real elapsed is larger → no sleep
        time.sleep(0.001)  # tiny real sleep to ensure elapsed > min_interval
        await limiter.acquire("example.com", rps=10_000.0)

    assert sleep_calls == []


# ===========================================================================
# HTTPFetcher — happy path
# ===========================================================================


@pytest.mark.unit
async def test_http_fetch_returns_raw_document(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)

    fetcher = HTTPFetcher()
    doc = await fetcher.fetch(http_source)

    assert isinstance(doc, RawDocument)
    assert doc.source_id == http_source.id
    assert doc.status_code == 200
    assert b"content" in doc.content
    assert "text/html" in doc.content_type


@pytest.mark.unit
async def test_http_fetch_content_type_captured(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(http_source)
    assert "text/html" in doc.content_type


@pytest.mark.unit
async def test_http_fetch_source_id_matches(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(http_source)
    assert doc.source_id == "test_src"


@pytest.mark.unit
async def test_http_fetch_user_agent_header_sent(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    route = respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    await HTTPFetcher(user_agent="custom-agent/1.0").fetch(http_source)
    assert route.calls[0].request.headers["user-agent"] == "custom-agent/1.0"


@pytest.mark.unit
async def test_http_fetch_fetched_at_is_iso8601(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(http_source)
    # Basic ISO-8601 UTC format check
    assert "T" in doc.fetched_at
    assert doc.fetched_at.endswith("+00:00")


# ===========================================================================
# HTTPFetcher — error handling
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize("status_code", [400, 403, 404, 429, 500, 503])
async def test_http_fetch_raises_on_http_error(
    respx_mock: respx.MockRouter,
    http_source: SourceConfig,
    status_code: int,
) -> None:
    respx_mock.get(_PAGE).mock(return_value=httpx.Response(status_code))
    with pytest.raises(FetchError, match=str(status_code)):
        await HTTPFetcher().fetch(http_source)


@pytest.mark.unit
async def test_http_fetch_raises_on_timeout(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(side_effect=httpx.TimeoutException("timed out"))
    with pytest.raises(FetchError, match="Timeout"):
        await HTTPFetcher().fetch(http_source)


@pytest.mark.unit
async def test_http_fetch_raises_on_network_error(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(FetchError, match="Network error"):
        await HTTPFetcher().fetch(http_source)


@pytest.mark.unit
async def test_http_fetch_raises_on_too_many_redirects(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    respx_mock.get(_PAGE).mock(side_effect=httpx.TooManyRedirects("redirect loop"))
    with pytest.raises(FetchError, match="redirect"):
        await HTTPFetcher().fetch(http_source)


# ===========================================================================
# HTTPFetcher — robots.txt
# ===========================================================================


@pytest.mark.unit
async def test_http_fetch_robots_disallow_raises(
    respx_mock: respx.MockRouter, robots_source: SourceConfig
) -> None:
    robots_body = "User-agent: *\nDisallow: /\n"
    respx_mock.get(_ROBOTS).mock(return_value=httpx.Response(200, text=robots_body))
    with pytest.raises(FetchError, match=r"robots\.txt"):
        await HTTPFetcher().fetch(robots_source)


@pytest.mark.unit
async def test_http_fetch_robots_allow_proceeds(
    respx_mock: respx.MockRouter, robots_source: SourceConfig
) -> None:
    robots_body = "User-agent: *\nAllow: /\n"
    respx_mock.get(_ROBOTS).mock(return_value=httpx.Response(200, text=robots_body))
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(robots_source)
    assert doc.status_code == 200


@pytest.mark.unit
async def test_http_fetch_robots_missing_allows_fetch(
    respx_mock: respx.MockRouter, robots_source: SourceConfig
) -> None:
    """robots.txt 404 → permissive fallback → fetch proceeds."""
    respx_mock.get(_ROBOTS).mock(return_value=httpx.Response(404))
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(robots_source)
    assert doc.status_code == 200


@pytest.mark.unit
async def test_http_fetch_robots_network_error_allows_fetch(
    respx_mock: respx.MockRouter, robots_source: SourceConfig
) -> None:
    """Network error on robots.txt → permissive fallback → fetch proceeds."""
    respx_mock.get(_ROBOTS).mock(side_effect=httpx.ConnectError("refused"))
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(robots_source)
    assert doc.status_code == 200


@pytest.mark.unit
async def test_http_fetch_skips_robots_when_disabled(
    respx_mock: respx.MockRouter, http_source: SourceConfig
) -> None:
    """respect_robots_txt=False must not make a robots.txt request."""
    # Only mock the page — if robots.txt is requested, respx will error
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)
    doc = await HTTPFetcher().fetch(http_source)
    assert doc.status_code == 200


@pytest.mark.unit
async def test_http_fetch_robots_cached_across_calls(
    respx_mock: respx.MockRouter,
) -> None:
    """robots.txt must be fetched only once per origin per fetcher instance."""
    robots_body = "User-agent: *\nAllow: /\n"
    robots_route = respx_mock.get(_ROBOTS).mock(
        return_value=httpx.Response(200, text=robots_body)
    )
    respx_mock.get(_PAGE).mock(return_value=_HTML_RESPONSE)

    source = _make_source(respect_robots_txt=True)
    fetcher = HTTPFetcher()
    await fetcher.fetch(source)
    await fetcher.fetch(source)  # second call — should NOT re-fetch robots.txt

    assert robots_route.call_count == 1


# ===========================================================================
# PDFFetcher
# ===========================================================================


@pytest.mark.unit
async def test_pdf_fetch_returns_raw_document(
    respx_mock: respx.MockRouter, pdf_source: SourceConfig
) -> None:
    respx_mock.get(f"{_BASE}/paper.pdf").mock(return_value=_PDF_RESPONSE)
    doc = await PDFFetcher().fetch(pdf_source)
    assert isinstance(doc, RawDocument)
    assert doc.content == b"%PDF-1.4 binary content"
    assert "application/pdf" in doc.content_type


@pytest.mark.unit
async def test_pdf_fetch_accept_header_sent(
    respx_mock: respx.MockRouter, pdf_source: SourceConfig
) -> None:
    route = respx_mock.get(f"{_BASE}/paper.pdf").mock(return_value=_PDF_RESPONSE)
    await PDFFetcher().fetch(pdf_source)
    assert route.calls[0].request.headers["accept"] == "application/pdf"


@pytest.mark.unit
async def test_pdf_fetch_octet_stream_accepted(
    respx_mock: respx.MockRouter, pdf_source: SourceConfig
) -> None:
    """application/octet-stream is also accepted as a binary PDF response."""
    respx_mock.get(f"{_BASE}/paper.pdf").mock(
        return_value=httpx.Response(
            200,
            content=b"%PDF data",
            headers={"content-type": "application/octet-stream"},
        )
    )
    doc = await PDFFetcher().fetch(pdf_source)
    assert doc.status_code == 200


@pytest.mark.unit
async def test_pdf_fetch_wrong_content_type_raises(
    respx_mock: respx.MockRouter, pdf_source: SourceConfig
) -> None:
    respx_mock.get(f"{_BASE}/paper.pdf").mock(
        return_value=httpx.Response(
            200,
            content=b"<html>not a pdf</html>",
            headers={"content-type": "text/html"},
        )
    )
    with pytest.raises(FetchError, match="content-type"):
        await PDFFetcher().fetch(pdf_source)


@pytest.mark.unit
async def test_pdf_fetch_http_error_raises(
    respx_mock: respx.MockRouter, pdf_source: SourceConfig
) -> None:
    respx_mock.get(f"{_BASE}/paper.pdf").mock(return_value=httpx.Response(404))
    with pytest.raises(FetchError, match="404"):
        await PDFFetcher().fetch(pdf_source)


# ===========================================================================
# _parse_github_repo
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://api.github.com/repos/acme/myrepo",
            ("acme", "myrepo"),
        ),
        (
            "https://api.github.com/repos/org-name/repo-name",
            ("org-name", "repo-name"),
        ),
        (
            "https://api.github.com/repos/user/repo/extra/path",
            ("user", "repo"),
        ),
    ],
)
def test_parse_github_repo_valid(url: str, expected: tuple[str, str]) -> None:
    assert _parse_github_repo(url) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_url",
    [
        "https://github.com/acme/myrepo",
        "https://api.github.com/users/acme",
        "https://api.github.com/repos",
        "https://api.github.com/repos/acme",
        "https://example.com/repos/acme/myrepo",
    ],
)
def test_parse_github_repo_invalid_raises(bad_url: str) -> None:
    with pytest.raises(FetchError):
        _parse_github_repo(bad_url)


# ===========================================================================
# GitHubFetcher — token handling
# ===========================================================================


@pytest.mark.unit
def test_github_missing_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(HarvesterConfigError, match="GITHUB_TOKEN"):
        GitHubFetcher()


@pytest.mark.unit
def test_github_token_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_testtoken123")
    fetcher = GitHubFetcher()
    assert fetcher is not None


@pytest.mark.unit
def test_github_token_from_constructor_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    fetcher = GitHubFetcher(token="ghp_direct_token")  # noqa: S106
    assert fetcher is not None


# ===========================================================================
# GitHubFetcher — fetch behaviour
# ===========================================================================


@pytest.fixture
def github_fetcher(monkeypatch: pytest.MonkeyPatch) -> GitHubFetcher:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_fake")
    return GitHubFetcher()


def _mock_github(
    respx_mock: respx.MockRouter,
    *,
    readme_text: str | None = "# README",
    docs_entries: list[dict[str, Any]] | None = None,
    readme_status: int = 200,
    docs_status: int = 200,
) -> None:
    """Set up standard GitHub API mocks for acme/myrepo."""
    owner, repo = "acme", "myrepo"
    readme_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
    docs_url = f"https://api.github.com/repos/{owner}/{repo}/contents/docs"
    doc_url = f"https://api.github.com/repos/{owner}/{repo}/contents/doc"
    documentation_url = (
        f"https://api.github.com/repos/{owner}/{repo}/contents/documentation"
    )

    if readme_status == 200 and readme_text is not None:
        respx_mock.get(readme_url).mock(
            return_value=_github_readme_response(readme_text)
        )
    else:
        respx_mock.get(readme_url).mock(return_value=httpx.Response(readme_status))

    if docs_entries is not None and docs_status == 200:
        respx_mock.get(docs_url).mock(
            return_value=httpx.Response(200, json=docs_entries)
        )
    else:
        respx_mock.get(docs_url).mock(
            return_value=httpx.Response(docs_status if docs_status != 200 else 404)
        )
    # Always 404 for doc/ and documentation/ in basic tests
    respx_mock.get(doc_url).mock(return_value=httpx.Response(404))
    respx_mock.get(documentation_url).mock(return_value=httpx.Response(404))


@pytest.mark.unit
async def test_github_fetch_readme_and_docs(
    respx_mock: respx.MockRouter,
    github_fetcher: GitHubFetcher,
    github_source: SourceConfig,
) -> None:
    guide_url = "https://raw.githubusercontent.com/acme/myrepo/main/docs/guide.md"
    docs_entries = [
        {
            "name": "guide.md",
            "type": "file",
            "download_url": guide_url,
        }
    ]
    _mock_github(respx_mock, readme_text="# README content", docs_entries=docs_entries)
    respx_mock.get(guide_url).mock(
        return_value=httpx.Response(200, text="## Guide section")
    )

    doc = await github_fetcher.fetch(github_source)

    assert isinstance(doc, RawDocument)
    content = doc.content.decode()
    assert "README content" in content
    assert "Guide section" in content
    assert doc.content_type == "text/markdown"
    assert doc.source_id == github_source.id


@pytest.mark.unit
async def test_github_fetch_readme_only_when_no_docs(
    respx_mock: respx.MockRouter,
    github_fetcher: GitHubFetcher,
    github_source: SourceConfig,
) -> None:
    """docs/, doc/, documentation/ all return 404 → README alone is returned."""
    _mock_github(respx_mock, readme_text="# Only README")

    doc = await github_fetcher.fetch(github_source)
    assert b"Only README" in doc.content


@pytest.mark.unit
async def test_github_fetch_no_content_raises(
    respx_mock: respx.MockRouter,
    github_fetcher: GitHubFetcher,
    github_source: SourceConfig,
) -> None:
    """README 404 AND no docs → FetchError."""
    _mock_github(respx_mock, readme_status=404)

    with pytest.raises(FetchError, match="No content"):
        await github_fetcher.fetch(github_source)


@pytest.mark.unit
async def test_github_fetch_invalid_url_raises(
    github_fetcher: GitHubFetcher,
) -> None:
    bad_source = _make_source(
        url="https://github.com/acme/myrepo", fetcher="github", parser="markdown"
    )
    with pytest.raises(FetchError, match=r"api\.github\.com"):
        await github_fetcher.fetch(bad_source)


@pytest.mark.unit
async def test_github_fetch_readme_network_error_raises(
    respx_mock: respx.MockRouter,
    github_fetcher: GitHubFetcher,
    github_source: SourceConfig,
) -> None:
    """A network-level error on the README endpoint propagates as FetchError."""
    owner, repo = "acme", "myrepo"
    readme_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
    docs_url = f"https://api.github.com/repos/{owner}/{repo}/contents/docs"
    doc_url = f"https://api.github.com/repos/{owner}/{repo}/contents/doc"
    documentation_url = (
        f"https://api.github.com/repos/{owner}/{repo}/contents/documentation"
    )
    respx_mock.get(readme_url).mock(side_effect=httpx.ConnectError("refused"))
    respx_mock.get(docs_url).mock(return_value=httpx.Response(404))
    respx_mock.get(doc_url).mock(return_value=httpx.Response(404))
    respx_mock.get(documentation_url).mock(return_value=httpx.Response(404))

    with pytest.raises(FetchError, match="Network error"):
        await github_fetcher.fetch(github_source)


@pytest.mark.unit
async def test_github_fetch_auth_headers_sent(
    respx_mock: respx.MockRouter,
    github_source: SourceConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secrettoken")
    fetcher = GitHubFetcher()

    owner, repo = "acme", "myrepo"
    readme_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
    docs_url = f"https://api.github.com/repos/{owner}/{repo}/contents/docs"
    doc_url = f"https://api.github.com/repos/{owner}/{repo}/contents/doc"
    documentation_url = (
        f"https://api.github.com/repos/{owner}/{repo}/contents/documentation"
    )
    readme_route = respx_mock.get(readme_url).mock(
        return_value=_github_readme_response("# Hello")
    )
    respx_mock.get(docs_url).mock(return_value=httpx.Response(404))
    respx_mock.get(doc_url).mock(return_value=httpx.Response(404))
    respx_mock.get(documentation_url).mock(return_value=httpx.Response(404))

    await fetcher.fetch(github_source)

    auth = readme_route.calls[0].request.headers.get("authorization", "")
    assert "ghp_secrettoken" in auth


@pytest.mark.unit
async def test_github_fetch_skips_non_markdown_files(
    respx_mock: respx.MockRouter,
    github_fetcher: GitHubFetcher,
    github_source: SourceConfig,
) -> None:
    """Non-.md files in docs folder are silently ignored."""
    guide_url = "https://raw.githubusercontent.com/acme/myrepo/main/docs/guide.md"
    docs_entries: list[dict[str, Any]] = [
        {
            "name": "image.png",
            "type": "file",
            "download_url": "https://raw.github.com/img.png",
        },
        {"name": "guide.md", "type": "file", "download_url": guide_url},
    ]
    _mock_github(respx_mock, docs_entries=docs_entries)
    respx_mock.get(guide_url).mock(return_value=httpx.Response(200, text="## Guide"))

    doc = await github_fetcher.fetch(github_source)
    assert b"Guide" in doc.content


@pytest.mark.unit
async def test_github_fetch_combined_content_separator(
    respx_mock: respx.MockRouter,
    github_fetcher: GitHubFetcher,
    github_source: SourceConfig,
) -> None:
    """README and docs content are joined with a Markdown HR separator."""
    guide_url = "https://raw.githubusercontent.com/acme/myrepo/main/docs/guide.md"
    docs_entries = [{"name": "guide.md", "type": "file", "download_url": guide_url}]
    _mock_github(respx_mock, readme_text="# README", docs_entries=docs_entries)
    respx_mock.get(guide_url).mock(return_value=httpx.Response(200, text="## Docs"))

    doc = await github_fetcher.fetch(github_source)
    content = doc.content.decode()
    assert "---" in content


# ===========================================================================
# FetcherProtocol structural conformance
# ===========================================================================


@pytest.mark.unit
def test_http_fetcher_satisfies_protocol() -> None:
    """HTTPFetcher must structurally conform to FetcherProtocol."""

    assert hasattr(HTTPFetcher, "fetch")
    # runtime_checkable would be needed for isinstance; check structurally
    fetcher = HTTPFetcher()
    assert callable(fetcher.fetch)


@pytest.mark.unit
def test_pdf_fetcher_satisfies_protocol() -> None:
    fetcher = PDFFetcher()
    assert callable(fetcher.fetch)


@pytest.mark.unit
def test_github_fetcher_satisfies_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    fetcher = GitHubFetcher()
    assert callable(fetcher.fetch)
