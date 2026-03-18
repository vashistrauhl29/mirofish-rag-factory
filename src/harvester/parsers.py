"""Parser layer for the Vector-Enabled Web Harvester.

All parsers implement :class:`ParserProtocol` (duck-typed via
:class:`typing.Protocol`).  They are synchronous — parsing is CPU-bound and
requires no I/O.  Each parser raises
:class:`~harvester.exceptions.ParseError` when it cannot extract usable text.

Exports
-------
ParserProtocol : structural typing interface
HTMLParser     : trafilatura-based main-content extractor
PDFParser      : pdfminer.six text extraction
MarkdownParser : frontmatter stripping + clean text passthrough
"""

from __future__ import annotations

import io
import re
from datetime import UTC, datetime
from typing import Protocol
from urllib.parse import urlparse

import trafilatura
from pdfminer.high_level import extract_text as _pdf_extract_text

from harvester.exceptions import ParseError
from harvester.models import ParsedDocument, RawDocument

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Matches a YAML frontmatter block at the very start of a string.
#: The opening ``---`` must be the first characters; ``re.DOTALL`` lets
#: ``.*?`` span multiple lines lazily until the closing ``---`` line.
_FRONTMATTER_RE: re.Pattern[str] = re.compile(r"\A---[ \t]*\n.*?---[ \t]*\n", re.DOTALL)

#: Matches the first ATX-style H1 heading in Markdown content.
_H1_RE: re.Pattern[str] = re.compile(r"^#[ \t]+(.+?)[ \t]*$", re.MULTILINE)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _title_from_url(url: str) -> str:
    """Derive a human-readable title from *url* when no metadata is available.

    Examples
    --------
    ``https://arxiv.org/abs/2312.10997``  → ``"2312.10997"``
    ``https://example.com/paper.html``    → ``"paper"``
    ``https://example.com/``              → ``"example.com"``
    """
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    if path:
        segment = path.rsplit("/", 1)[-1]
        for ext in (".html", ".htm", ".pdf", ".md", ".txt"):
            if segment.lower().endswith(ext):
                segment = segment[: -len(ext)]
        return segment or parsed.netloc
    return parsed.netloc


def _split_authors(author_str: str) -> tuple[str, ...]:
    """Split a semicolon-delimited author string into a tuple.

    Returns an empty tuple for empty or ``None``-equivalent input.

    Examples
    --------
    ``"Alice Brown; Bob Chen"`` → ``("Alice Brown", "Bob Chen")``
    ``"Single Author"``         → ``("Single Author",)``
    ``""``                      → ``()``
    """
    if not author_str:
        return ()
    return tuple(a.strip() for a in author_str.split(";") if a.strip())


def _clean_pdf_text(text: str) -> str:
    """Normalise raw pdfminer output.

    Removes form-feed characters (PDF page separators), collapses runs of
    more than two consecutive blank lines, and strips leading/trailing
    whitespace.
    """
    text = text.replace("\x0c", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class ParserProtocol(Protocol):
    """Structural interface for all parser implementations.

    Any class that provides ``def parse(self, doc: RawDocument) -> ParsedDocument``
    satisfies this protocol without explicit inheritance.
    """

    def parse(self, doc: RawDocument) -> ParsedDocument:
        """Parse *doc* and return a :class:`~harvester.models.ParsedDocument`.

        Raises :class:`~harvester.exceptions.ParseError` when usable text
        cannot be extracted.
        """
        ...


# ---------------------------------------------------------------------------
# HTMLParser
# ---------------------------------------------------------------------------


class HTMLParser:
    """Extracts main article content from HTML using ``trafilatura``.

    Boilerplate (navigation, headers, footers, ads) is stripped automatically
    by trafilatura's content-extraction heuristics.  Metadata (title, author,
    publication date, language) is extracted via :func:`trafilatura.extract_metadata`.

    Implements :class:`ParserProtocol`.
    """

    def parse(self, doc: RawDocument) -> ParsedDocument:
        """Extract main content and metadata from *doc*.

        Parameters
        ----------
        doc:
            A :class:`~harvester.models.RawDocument` with HTML bytes.

        Raises
        ------
        ParseError
            If trafilatura cannot extract any text from the HTML.
        """
        encoding = doc.encoding or "utf-8"
        html = doc.content.decode(encoding, errors="replace")

        text = trafilatura.extract(
            html,
            include_tables=True,
            include_comments=False,
            output_format="txt",
        )
        if not text:
            raise ParseError(
                f"HTMLParser: no content extracted from '{doc.url}'. "
                "The page may be empty or contain only boilerplate."
            )

        meta = trafilatura.extract_metadata(html)
        title: str = (meta.title if meta and meta.title else None) or _title_from_url(
            doc.url
        )
        authors: tuple[str, ...] = _split_authors(
            meta.author if meta and meta.author else ""
        )
        published_date: str | None = meta.date if meta and meta.date else None
        language: str | None = meta.language if meta and meta.language else None

        return ParsedDocument(
            source_id=doc.source_id,
            url=doc.url,
            text=text.strip(),
            title=title,
            authors=authors,
            published_date=published_date,
            language=language,
            word_count=len(text.split()),
            parser_name="HTMLParser",
            parsed_at=_now_iso(),
        )


# ---------------------------------------------------------------------------
# PDFParser
# ---------------------------------------------------------------------------


class PDFParser:
    """Extracts text from binary PDF content using ``pdfminer.six``.

    Handles multi-page PDFs and cleans the raw pdfminer output (removes
    form-feed characters, collapses excessive blank lines).

    Implements :class:`ParserProtocol`.
    """

    def parse(self, doc: RawDocument) -> ParsedDocument:
        """Extract text from PDF bytes in *doc*.

        Parameters
        ----------
        doc:
            A :class:`~harvester.models.RawDocument` with PDF bytes.

        Raises
        ------
        ParseError
            If pdfminer raises any exception during extraction, or if the
            extracted text is empty after cleaning (e.g. a scanned PDF with
            no text layer).
        """
        try:
            raw_text: str = _pdf_extract_text(io.BytesIO(doc.content))
        except Exception as exc:
            raise ParseError(
                f"PDFParser: extraction failed for '{doc.url}': {exc}"
            ) from exc

        text = _clean_pdf_text(raw_text)
        if not text:
            raise ParseError(
                f"PDFParser: no text layer found in '{doc.url}'. "
                "The PDF may be scanned or contain only images."
            )

        return ParsedDocument(
            source_id=doc.source_id,
            url=doc.url,
            text=text,
            title=_title_from_url(doc.url),
            authors=(),
            published_date=None,
            language=None,
            word_count=len(text.split()),
            parser_name="PDFParser",
            parsed_at=_now_iso(),
        )


# ---------------------------------------------------------------------------
# MarkdownParser
# ---------------------------------------------------------------------------


class MarkdownParser:
    """Strips YAML frontmatter and returns clean Markdown text.

    The first ATX-style H1 heading (``# Title``) is used as the document
    title.  TOML-style frontmatter (``+++``) is intentionally left untouched —
    only ``---`` delimiters are recognised.

    Implements :class:`ParserProtocol`.
    """

    def parse(self, doc: RawDocument) -> ParsedDocument:
        """Strip frontmatter and extract title from *doc*.

        Parameters
        ----------
        doc:
            A :class:`~harvester.models.RawDocument` with Markdown bytes.

        Raises
        ------
        ParseError
            If the document is empty or contains only frontmatter.
        """
        encoding = doc.encoding or "utf-8"
        raw = doc.content.decode(encoding, errors="replace")

        # Strip YAML frontmatter if present
        text = _FRONTMATTER_RE.sub("", raw).strip()

        if not text:
            raise ParseError(
                f"MarkdownParser: no content in '{doc.url}' "
                "(document is empty or contains only frontmatter)."
            )

        # Extract title from first H1, fall back to URL
        h1_match = _H1_RE.search(text)
        title: str = h1_match.group(1).strip() if h1_match else _title_from_url(doc.url)

        return ParsedDocument(
            source_id=doc.source_id,
            url=doc.url,
            text=text,
            title=title,
            authors=(),
            published_date=None,
            language=None,
            word_count=len(text.split()),
            parser_name="MarkdownParser",
            parsed_at=_now_iso(),
        )
