"""Fetcher layer for the Vector-Enabled Web Harvester.

All fetchers implement :class:`FetcherProtocol` (duck-typed via
:class:`typing.Protocol`).  They are async-first and raise
:class:`~harvester.exceptions.FetchError` on any retrieval failure.

Exports
-------
FetcherProtocol : structural typing interface
HTTPFetcher     : async HTTP/S fetcher with rate limiting + robots.txt
PDFFetcher      : binary PDF fetcher (adds ``Accept: application/pdf``)
GitHubFetcher   : GitHub REST API fetcher (README + doc-folder traversal)
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from datetime import UTC, datetime
from typing import Protocol
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from harvester.config import SourceConfig
from harvester.exceptions import FetchError, HarvesterConfigError
from harvester.models import RawDocument

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_USER_AGENT = "harvester/0.1"
_GITHUB_API_BASE = "https://api.github.com"

#: Common documentation folder names checked in order during GitHub traversal.
_DOC_FOLDER_CANDIDATES: tuple[str, ...] = ("docs", "doc", "documentation")


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class FetcherProtocol(Protocol):
    """Structural interface for all fetcher implementations.

    Any class that provides ``async def fetch(self, source) -> RawDocument``
    satisfies this protocol without explicit inheritance.
    """

    async def fetch(self, source: SourceConfig) -> RawDocument:
        """Fetch *source* and return a :class:`~harvester.models.RawDocument`.

        Raises :class:`~harvester.exceptions.FetchError` on any failure.
        """
        ...


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class _RateLimiter:
    """Per-domain asyncio rate limiter.

    Enforces a minimum gap of ``1 / rps`` seconds between successive
    requests to the same domain.  Each domain gets its own
    :class:`asyncio.Lock` so concurrent fetches to different domains
    never block each other.
    """

    def __init__(self) -> None:
        self._last_request: dict[str, float] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, domain: str) -> asyncio.Lock:
        if domain not in self._locks:
            self._locks[domain] = asyncio.Lock()
        return self._locks[domain]

    async def acquire(self, domain: str, rps: float) -> None:
        """Wait if necessary to honour *rps* for *domain*, then record the timestamp."""
        lock = self._get_lock(domain)
        async with lock:
            min_interval = 1.0 / rps
            now = time.monotonic()
            last = self._last_request.get(domain, 0.0)
            wait = min_interval - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request[domain] = time.monotonic()


# ---------------------------------------------------------------------------
# Robots.txt helpers
# ---------------------------------------------------------------------------


def _origin(page_url: str) -> str:
    """Return ``scheme://netloc`` for *page_url*."""
    parsed = urlparse(page_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _domain(page_url: str) -> str:
    return urlparse(page_url).netloc


async def _load_robots(client: httpx.AsyncClient, page_url: str) -> RobotFileParser:
    """Fetch and parse ``robots.txt`` for the origin of *page_url*.

    Returns a permissive (allow-all) :class:`RobotFileParser` when:

    - the server returns a non-200 status (e.g. 404 Not Found), or
    - a network error prevents the fetch.

    .. note::
        An unpopulated ``RobotFileParser`` with ``last_checked == 0``
        returns ``False`` from ``can_fetch``.  We must explicitly set
        ``allow_all = True`` to express "no restrictions apply".
    """
    parser = RobotFileParser()
    robots_url = f"{_origin(page_url)}/robots.txt"
    try:
        response = await client.get(robots_url)
        if response.status_code == 200:
            parser.parse(response.text.splitlines())
        else:
            parser.allow_all = True  # absent robots.txt → permissive
    except httpx.HTTPError:
        parser.allow_all = True  # network error → permissive
    return parser


# ---------------------------------------------------------------------------
# Shared fetch core (used by HTTPFetcher and PDFFetcher)
# ---------------------------------------------------------------------------


async def _fetch_with_policy(
    source: SourceConfig,
    *,
    user_agent: str,
    rate_limiter: _RateLimiter,
    robots_cache: dict[str, RobotFileParser],
    extra_headers: dict[str, str] | None = None,
) -> RawDocument:
    """Core HTTP fetch with robots.txt gating and per-domain rate limiting.

    Shared by :class:`HTTPFetcher` and :class:`PDFFetcher` to avoid
    duplicating policy logic.

    Parameters
    ----------
    source:
        Validated source configuration driving policy values.
    user_agent:
        ``User-Agent`` header sent with every request.
    rate_limiter:
        Per-domain rate limiter instance owned by the calling fetcher.
    robots_cache:
        Mutable mapping of ``origin → RobotFileParser`` owned by the
        calling fetcher (mutations persist across calls on the same instance).
    extra_headers:
        Optional headers merged on top of the default set (e.g.
        ``{"Accept": "application/pdf"}`` for :class:`PDFFetcher`).

    Raises
    ------
    FetchError
        On robots.txt denial, HTTP status error, timeout, or redirect loop.
    """
    url = str(source.url)
    domain = _domain(url)

    headers: dict[str, str] = {"User-Agent": user_agent}
    if extra_headers:
        headers.update(extra_headers)

    async with httpx.AsyncClient(
        headers=headers,
        follow_redirects=True,
        timeout=float(source.timeout_seconds),
    ) as client:
        # --- robots.txt gate ---
        if source.respect_robots_txt:
            origin = _origin(url)
            if origin not in robots_cache:
                robots_cache[origin] = await _load_robots(client, url)
            if not robots_cache[origin].can_fetch(user_agent, url):
                raise FetchError(
                    f"robots.txt disallows '{url}' for agent '{user_agent}'"
                )

        # --- rate limiting ---
        await rate_limiter.acquire(domain, source.rate_limit_rps)

        # --- fetch ---
        try:
            response = await client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise FetchError(f"HTTP {exc.response.status_code} from '{url}'") from exc
        except httpx.TimeoutException as exc:
            raise FetchError(f"Timeout fetching '{url}'") from exc
        except httpx.TooManyRedirects as exc:
            raise FetchError(f"Too many redirects for '{url}'") from exc
        except httpx.HTTPError as exc:
            raise FetchError(f"Network error fetching '{url}': {exc}") from exc

        content_type = response.headers.get("content-type", "application/octet-stream")
        return RawDocument(
            source_id=source.id,
            url=str(response.url),
            content=response.content,
            content_type=content_type,
            status_code=response.status_code,
            fetched_at=datetime.now(tz=UTC).isoformat(),
            encoding=response.encoding,
        )


# ---------------------------------------------------------------------------
# HTTPFetcher
# ---------------------------------------------------------------------------


class HTTPFetcher:
    """Async HTTP/S fetcher with per-domain rate limiting and robots.txt support.

    Implements :class:`FetcherProtocol`.

    Parameters
    ----------
    user_agent:
        ``User-Agent`` header value.  Defaults to ``"harvester/0.1"``.
    """

    def __init__(self, *, user_agent: str = _DEFAULT_USER_AGENT) -> None:
        self._user_agent = user_agent
        self._rate_limiter = _RateLimiter()
        self._robots_cache: dict[str, RobotFileParser] = {}

    async def fetch(self, source: SourceConfig) -> RawDocument:
        """Fetch *source* respecting its rate-limit and robots.txt policy."""
        return await _fetch_with_policy(
            source,
            user_agent=self._user_agent,
            rate_limiter=self._rate_limiter,
            robots_cache=self._robots_cache,
        )


# ---------------------------------------------------------------------------
# PDFFetcher
# ---------------------------------------------------------------------------


class PDFFetcher:
    """Fetches binary PDF streams from direct PDF URLs.

    Sends ``Accept: application/pdf`` to bias server content negotiation
    and validates that the response carries a PDF or binary content type.

    Implements :class:`FetcherProtocol`.

    Parameters
    ----------
    user_agent:
        ``User-Agent`` header value.  Defaults to ``"harvester/0.1"``.
    """

    _ACCEPTED_MIME_TYPES: frozenset[str] = frozenset(
        {"application/pdf", "application/octet-stream"}
    )

    def __init__(self, *, user_agent: str = _DEFAULT_USER_AGENT) -> None:
        self._user_agent = user_agent
        self._rate_limiter = _RateLimiter()
        self._robots_cache: dict[str, RobotFileParser] = {}

    async def fetch(self, source: SourceConfig) -> RawDocument:
        """Fetch a PDF binary stream from *source.url*.

        Raises
        ------
        FetchError
            If the response ``Content-Type`` is not a PDF or binary MIME type.
        """
        doc = await _fetch_with_policy(
            source,
            user_agent=self._user_agent,
            rate_limiter=self._rate_limiter,
            robots_cache=self._robots_cache,
            extra_headers={"Accept": "application/pdf"},
        )
        mime = doc.content_type.split(";")[0].strip().lower()
        if mime not in self._ACCEPTED_MIME_TYPES:
            raise FetchError(
                f"Expected PDF content from '{source.url}', "
                f"got content-type: '{doc.content_type}'"
            )
        return doc


# ---------------------------------------------------------------------------
# GitHubFetcher helpers
# ---------------------------------------------------------------------------


def _parse_github_repo(url: str) -> tuple[str, str]:
    """Extract ``(owner, repo)`` from a GitHub REST API repos URL.

    Expected format: ``https://api.github.com/repos/{owner}/{repo}``

    Raises
    ------
    FetchError
        If *url* is not a ``api.github.com`` URL or the path does not match
        the expected ``/repos/{owner}/{repo}`` pattern.
    """
    parsed = urlparse(url)
    if parsed.netloc != "api.github.com":
        raise FetchError(f"GitHubFetcher requires an api.github.com URL, got: '{url}'")
    parts = [p for p in parsed.path.split("/") if p]
    # Expected parts: ["repos", "{owner}", "{repo}", ...]
    if len(parts) < 3 or parts[0] != "repos":
        raise FetchError(
            f"Cannot parse owner/repo from GitHub URL path '{parsed.path}'. "
            "Expected: /repos/{owner}/{repo}"
        )
    return parts[1], parts[2]


# ---------------------------------------------------------------------------
# GitHubFetcher
# ---------------------------------------------------------------------------


class GitHubFetcher:
    """Fetches README and documentation content via the GitHub REST API.

    Traverses the repo README and common documentation folders
    (``docs/``, ``doc/``, ``documentation/``) and returns a combined
    Markdown :class:`~harvester.models.RawDocument`.

    ``GITHUB_TOKEN`` **must** be present in the environment at construction
    time; the fetcher raises :class:`~harvester.exceptions.HarvesterConfigError`
    immediately if it is missing.

    Implements :class:`FetcherProtocol`.

    Parameters
    ----------
    token:
        GitHub personal access token.  When ``None`` (default) the value
        is read from ``os.environ["GITHUB_TOKEN"]``.
    """

    def __init__(self, token: str | None = None) -> None:
        if token is None:
            try:
                token = os.environ["GITHUB_TOKEN"]
            except KeyError as exc:
                raise HarvesterConfigError(
                    "GITHUB_TOKEN environment variable is required for GitHubFetcher. "
                    "Add it to your .env file (see .env.example)."
                ) from exc
        self._token = token
        self._rate_limiter = _RateLimiter()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": _DEFAULT_USER_AGENT,
        }

    async def _fetch_readme(
        self,
        client: httpx.AsyncClient,
        owner: str,
        repo: str,
    ) -> str:
        """Return decoded README text, or empty string on HTTP error."""
        url = f"{_GITHUB_API_BASE}/repos/{owner}/{repo}/readme"
        try:
            response = await client.get(url)
            response.raise_for_status()
        except httpx.HTTPStatusError:
            return ""
        except httpx.HTTPError as exc:
            raise FetchError(
                f"Network error fetching README for {owner}/{repo}: {exc}"
            ) from exc

        data: dict[str, str] = response.json()
        raw_bytes = base64.b64decode(data.get("content", ""))
        return raw_bytes.decode("utf-8", errors="replace")

    async def _fetch_docs_folder(
        self,
        client: httpx.AsyncClient,
        owner: str,
        repo: str,
    ) -> str:
        """Return combined Markdown from the first recognised doc folder found.

        Tries :data:`_DOC_FOLDER_CANDIDATES` in order.  Returns an empty
        string when none exist or no Markdown files are found.
        """
        for folder in _DOC_FOLDER_CANDIDATES:
            url = f"{_GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{folder}"
            try:
                response = await client.get(url)
            except httpx.HTTPError:
                continue

            if response.status_code != 200:
                continue

            entries = response.json()
            if not isinstance(entries, list):
                continue

            sections: list[str] = []
            for entry in entries:
                if (
                    isinstance(entry, dict)
                    and entry.get("type") == "file"
                    and entry.get("name", "").endswith(".md")
                    and entry.get("download_url")
                ):
                    try:
                        file_resp = await client.get(entry["download_url"])
                        file_resp.raise_for_status()
                        sections.append(file_resp.text)
                    except httpx.HTTPError:
                        continue

            if sections:
                return "\n\n".join(sections)

        return ""

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    async def fetch(self, source: SourceConfig) -> RawDocument:
        """Fetch README and documentation from the GitHub repo at *source.url*.

        Raises
        ------
        FetchError
            If the URL is not a valid GitHub API repos URL, a network error
            occurs, or no content is found in the repository.
        """
        url = str(source.url)
        owner, repo = _parse_github_repo(url)
        domain = _domain(_GITHUB_API_BASE)

        async with httpx.AsyncClient(
            headers=self._auth_headers(),
            follow_redirects=True,
            timeout=float(source.timeout_seconds),
        ) as client:
            await self._rate_limiter.acquire(domain, source.rate_limit_rps)

            try:
                readme = await self._fetch_readme(client, owner, repo)
                docs = await self._fetch_docs_folder(client, owner, repo)
            except FetchError:
                raise
            except httpx.HTTPStatusError as exc:
                raise FetchError(
                    f"HTTP {exc.response.status_code} from GitHub API "
                    f"for {owner}/{repo}"
                ) from exc
            except httpx.HTTPError as exc:
                raise FetchError(
                    f"Network error fetching {owner}/{repo} from GitHub: {exc}"
                ) from exc

        parts = [p for p in (readme, docs) if p]
        if not parts:
            raise FetchError(f"No content found for GitHub repo '{owner}/{repo}'")

        combined = "\n\n---\n\n".join(parts)
        return RawDocument(
            source_id=source.id,
            url=url,
            content=combined.encode("utf-8"),
            content_type="text/markdown",
            status_code=200,
            fetched_at=datetime.now(tz=UTC).isoformat(),
            encoding="utf-8",
        )
