"""Unit tests for Phase 3: Parser Layer.

No external network calls are made.  All inputs are constructed in-memory.

Coverage
--------
_title_from_url    : URL-to-title derivation for common patterns
_split_authors     : semicolon-split and edge cases
_clean_pdf_text    : form-feed removal and blank-line normalisation
HTMLParser         : happy path, metadata extraction, empty/boilerplate HTML
PDFParser          : happy path, cleaned output, corrupt/empty PDF
MarkdownParser     : happy path, frontmatter stripping, H1 title, edge cases
ParserProtocol     : structural conformance of all three parsers
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from harvester.exceptions import ParseError
from harvester.models import ParsedDocument, RawDocument
from harvester.parsers import (
    HTMLParser,
    MarkdownParser,
    PDFParser,
    _clean_pdf_text,
    _split_authors,
    _title_from_url,
)

# ---------------------------------------------------------------------------
# Helpers / constants
# ---------------------------------------------------------------------------


def _raw(
    content: bytes,
    *,
    source_id: str = "test_src",
    url: str = "https://example.com/paper",
    content_type: str = "text/html; charset=utf-8",
    encoding: str | None = "utf-8",
) -> RawDocument:
    """Build a minimal :class:`RawDocument` for testing."""
    return RawDocument(
        source_id=source_id,
        url=url,
        content=content,
        content_type=content_type,
        status_code=200,
        fetched_at="2026-01-01T00:00:00+00:00",
        encoding=encoding,
    )


def _build_minimal_pdf(text: str = "Hello Harvester") -> bytes:
    """Build a minimal valid PDF containing *text* as visible content.

    The xref offsets are computed dynamically so this function is reliable
    regardless of the *text* length.
    """
    body_stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    stream_len = len(body_stream)

    objects: list[bytes] = [b"%PDF-1.4\n"]
    offsets: list[int] = []

    offsets.append(len(b"".join(objects)))
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    offsets.append(len(b"".join(objects)))
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")

    offsets.append(len(b"".join(objects)))
    objects.append(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]"
        b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    )

    offsets.append(len(b"".join(objects)))
    header4 = f"4 0 obj\n<< /Length {stream_len} >>\nstream\n".encode()
    objects.append(header4)
    objects.append(body_stream)
    objects.append(b"\nendstream\nendobj\n")

    offsets.append(len(b"".join(objects)))
    objects.append(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    xref_offset = len(b"".join(objects))
    xref = b"xref\n0 6\n0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n".encode()

    trailer = (
        f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF"
    ).encode()

    return b"".join(objects) + xref + trailer


# ---------------------------------------------------------------------------
# HTML constants
# ---------------------------------------------------------------------------

_HTML_FULL = """\
<html>
<head>
  <title>RAG Overview 2025</title>
  <meta name="author" content="Alice Brown">
  <meta property="article:published_time" content="2025-03-01">
</head>
<body>
<article>
  <p>Retrieval-Augmented Generation (RAG) is a technique that combines
  dense retrieval from a knowledge base with a language model to produce
  accurate and grounded responses. It has become the dominant architecture
  for enterprise question-answering systems.</p>
  <p>Agentic extensions to RAG introduce autonomous tool use, enabling
  multi-hop reasoning and iterative document retrieval.</p>
</article>
</body>
</html>"""

_HTML_NO_TITLE = """\
<html>
<body>
<article>
  <p>This document discusses autonomous agentic connectors in the context
  of enterprise retrieval pipelines. The system retrieves documents and
  generates summaries using a large language model backend.</p>
</article>
</body>
</html>"""

_HTML_MULTI_AUTHOR = """\
<html>
<head>
  <title>Multi-Author Paper</title>
  <meta name="author" content="Alice Brown; Bob Chen; Carol Davis">
</head>
<body>
<article>
  <p>This paper presents a comprehensive study of agentic RAG architectures
  for enterprise knowledge management and autonomous connector design.
  The system is evaluated on several benchmark datasets.</p>
</article>
</body>
</html>"""

_HTML_EMPTY_BODY = "<html><body></body></html>"

_HTML_WHITESPACE_ONLY = "<html><body>   \n\t  </body></html>"

# ---------------------------------------------------------------------------
# Markdown constants
# ---------------------------------------------------------------------------

_MD_PLAIN = "# Hello World\n\nThis is plain markdown with no frontmatter.\n"

_MD_WITH_FRONTMATTER = """\
---
title: My Document
author: Alice Brown
date: 2025-01-15
---
# My Document

Main content starts here. This section discusses RAG architectures
for enterprise agentic connectors and their applications.
"""

_MD_EMPTY_FRONTMATTER = "---\n---\n# Empty FM\n\nContent after empty frontmatter.\n"

_MD_NO_H1 = """\
---
title: No H1 Doc
---
## Section One

Some content that lacks a top-level H1 heading.
"""

_MD_ONLY_FRONTMATTER = "---\ntitle: Only FM\n---\n"

_MD_EMPTY = ""

_MD_WHITESPACE = "   \n\n   \n"

_MD_TOML_FRONTMATTER = """\
+++
title = "TOML"
+++
# TOML Content

Body of document with TOML-style frontmatter that should NOT be stripped.
"""

_MD_MULTILINE_FRONTMATTER = """\
---
title: Deep Research
authors:
  - Alice Brown
  - Bob Chen
tags: [rag, agents]
date: 2025-06-01
---
# Deep Research

Content follows the multiline YAML frontmatter block.
"""


# ===========================================================================
# _title_from_url
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://arxiv.org/abs/2312.10997", "2312.10997"),
        ("https://example.com/paper.html", "paper"),
        ("https://example.com/docs/guide.pdf", "guide"),
        ("https://example.com/readme.md", "readme"),
        ("https://example.com/", "example.com"),
        ("https://example.com", "example.com"),
        ("https://docs.site.io/en/stable/agents/", "agents"),
        ("https://example.com/FILE.HTML", "FILE"),  # case-insensitive ext strip
    ],
)
def test_title_from_url(url: str, expected: str) -> None:
    assert _title_from_url(url) == expected


# ===========================================================================
# _split_authors
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("author_str", "expected"),
    [
        ("", ()),
        ("Alice Brown", ("Alice Brown",)),
        ("Alice Brown; Bob Chen", ("Alice Brown", "Bob Chen")),
        (
            "Alice Brown; Bob Chen; Carol Davis",
            ("Alice Brown", "Bob Chen", "Carol Davis"),
        ),
        ("  Alice Brown ;  Bob Chen  ", ("Alice Brown", "Bob Chen")),
        ("; Alice Brown;", ("Alice Brown",)),
    ],
)
def test_split_authors(author_str: str, expected: tuple[str, ...]) -> None:
    assert _split_authors(author_str) == expected


# ===========================================================================
# _clean_pdf_text
# ===========================================================================


@pytest.mark.unit
def test_clean_pdf_text_removes_form_feeds() -> None:
    assert "\x0c" not in _clean_pdf_text("Page 1\x0cPage 2")


@pytest.mark.unit
def test_clean_pdf_text_replaces_form_feed_with_newline() -> None:
    result = _clean_pdf_text("Page 1\x0cPage 2")
    assert "Page 1" in result
    assert "Page 2" in result


@pytest.mark.unit
def test_clean_pdf_text_collapses_excess_blank_lines() -> None:
    result = _clean_pdf_text("Para 1\n\n\n\n\n\nPara 2")
    assert result == "Para 1\n\nPara 2"


@pytest.mark.unit
def test_clean_pdf_text_strips_whitespace() -> None:
    assert _clean_pdf_text("  \n  Hello World  \n  ") == "Hello World"


@pytest.mark.unit
def test_clean_pdf_text_empty_returns_empty() -> None:
    assert _clean_pdf_text("") == ""


@pytest.mark.unit
def test_clean_pdf_text_whitespace_only_returns_empty() -> None:
    assert _clean_pdf_text("   \n\x0c\n  \t  ") == ""


# ===========================================================================
# HTMLParser — happy path
# ===========================================================================


@pytest.mark.unit
def test_html_parser_returns_parsed_document() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert isinstance(result, ParsedDocument)


@pytest.mark.unit
def test_html_parser_extracts_text() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert "RAG" in result.text
    assert len(result.text) > 50


@pytest.mark.unit
def test_html_parser_extracts_title() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert result.title == "RAG Overview 2025"


@pytest.mark.unit
def test_html_parser_extracts_author() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert "Alice Brown" in result.authors


@pytest.mark.unit
def test_html_parser_extracts_published_date() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert result.published_date == "2025-03-01"


@pytest.mark.unit
def test_html_parser_splits_multiple_authors() -> None:
    doc = _raw(_HTML_MULTI_AUTHOR.encode())
    result = HTMLParser().parse(doc)
    assert len(result.authors) == 3
    assert "Alice Brown" in result.authors
    assert "Bob Chen" in result.authors
    assert "Carol Davis" in result.authors


@pytest.mark.unit
def test_html_parser_source_id_matches() -> None:
    doc = _raw(_HTML_FULL.encode(), source_id="rag_paper")
    result = HTMLParser().parse(doc)
    assert result.source_id == "rag_paper"


@pytest.mark.unit
def test_html_parser_url_preserved() -> None:
    doc = _raw(_HTML_FULL.encode(), url="https://arxiv.org/abs/2312.10997")
    result = HTMLParser().parse(doc)
    assert result.url == "https://arxiv.org/abs/2312.10997"


@pytest.mark.unit
def test_html_parser_parser_name() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert result.parser_name == "HTMLParser"


@pytest.mark.unit
def test_html_parser_word_count_positive() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert result.word_count > 0


@pytest.mark.unit
def test_html_parser_word_count_matches_text() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert result.word_count == len(result.text.split())


@pytest.mark.unit
def test_html_parser_parsed_at_is_utc_iso8601() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    assert "T" in result.parsed_at
    assert result.parsed_at.endswith("+00:00")


@pytest.mark.unit
def test_html_parser_result_is_frozen() -> None:
    doc = _raw(_HTML_FULL.encode())
    result = HTMLParser().parse(doc)
    import dataclasses

    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        result.text = "mutated"  # type: ignore[misc]


# ===========================================================================
# HTMLParser — title fallback
# ===========================================================================


@pytest.mark.unit
def test_html_parser_title_falls_back_to_url_when_no_title_tag() -> None:
    doc = _raw(
        _HTML_NO_TITLE.encode(),
        url="https://arxiv.org/abs/2312.10997",
    )
    result = HTMLParser().parse(doc)
    assert result.title == "2312.10997"


# ===========================================================================
# HTMLParser — error cases
# ===========================================================================


@pytest.mark.unit
def test_html_parser_empty_body_raises() -> None:
    doc = _raw(_HTML_EMPTY_BODY.encode())
    with pytest.raises(ParseError, match="no content"):
        HTMLParser().parse(doc)


@pytest.mark.unit
def test_html_parser_whitespace_only_raises() -> None:
    doc = _raw(_HTML_WHITESPACE_ONLY.encode())
    with pytest.raises(ParseError):
        HTMLParser().parse(doc)


@pytest.mark.unit
def test_html_parser_non_utf8_bytes_handled_gracefully() -> None:
    """Latin-1 bytes with decode errors should not crash the parser."""
    latin1_html = (
        b"<html><body><article><p>Caf\xe9 au lait is discussed in this "
        b"document about retrieval-augmented generation systems for "
        b"enterprise agentic connector architectures.</p></article></body></html>"
    )
    doc = _raw(latin1_html, encoding="latin-1")
    result = HTMLParser().parse(doc)
    assert result.parser_name == "HTMLParser"


@pytest.mark.unit
def test_html_parser_no_encoding_defaults_to_utf8() -> None:
    doc = _raw(_HTML_FULL.encode("utf-8"), encoding=None)
    result = HTMLParser().parse(doc)
    assert result.title == "RAG Overview 2025"


# ===========================================================================
# PDFParser — happy path
# ===========================================================================


@pytest.mark.unit
def test_pdf_parser_returns_parsed_document() -> None:
    pdf_bytes = _build_minimal_pdf("Hello Harvester")
    doc = _raw(
        pdf_bytes, content_type="application/pdf", url="https://example.com/paper.pdf"
    )
    result = PDFParser().parse(doc)
    assert isinstance(result, ParsedDocument)


@pytest.mark.unit
def test_pdf_parser_extracts_text() -> None:
    pdf_bytes = _build_minimal_pdf("Hello Harvester")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    assert "Hello Harvester" in result.text


@pytest.mark.unit
def test_pdf_parser_cleans_form_feeds() -> None:
    """Parsed text must not contain raw form-feed characters."""
    pdf_bytes = _build_minimal_pdf("Hello Harvester")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    assert "\x0c" not in result.text


@pytest.mark.unit
def test_pdf_parser_parser_name() -> None:
    pdf_bytes = _build_minimal_pdf("Test content")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    assert result.parser_name == "PDFParser"


@pytest.mark.unit
def test_pdf_parser_title_derived_from_url() -> None:
    pdf_bytes = _build_minimal_pdf("Text")
    doc = _raw(
        pdf_bytes,
        content_type="application/pdf",
        url="https://arxiv.org/pdf/2312.10997",
    )
    result = PDFParser().parse(doc)
    assert result.title == "2312.10997"


@pytest.mark.unit
def test_pdf_parser_word_count_matches_text() -> None:
    pdf_bytes = _build_minimal_pdf("Word count test content")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    assert result.word_count == len(result.text.split())


@pytest.mark.unit
def test_pdf_parser_authors_empty_tuple() -> None:
    pdf_bytes = _build_minimal_pdf("Text")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    assert result.authors == ()


@pytest.mark.unit
def test_pdf_parser_published_date_is_none() -> None:
    pdf_bytes = _build_minimal_pdf("Text")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    assert result.published_date is None


@pytest.mark.unit
def test_pdf_parser_result_is_frozen() -> None:
    import dataclasses

    pdf_bytes = _build_minimal_pdf("Text")
    doc = _raw(pdf_bytes, content_type="application/pdf")
    result = PDFParser().parse(doc)
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        result.text = "mutated"  # type: ignore[misc]


# ===========================================================================
# PDFParser — error cases
# ===========================================================================


@pytest.mark.unit
def test_pdf_parser_corrupt_bytes_raises() -> None:
    doc = _raw(b"not a pdf at all", content_type="application/pdf")
    with pytest.raises(ParseError, match="extraction failed"):
        PDFParser().parse(doc)


@pytest.mark.unit
def test_pdf_parser_empty_bytes_raises() -> None:
    doc = _raw(b"", content_type="application/pdf")
    with pytest.raises(ParseError, match="extraction failed"):
        PDFParser().parse(doc)


@pytest.mark.unit
def test_pdf_parser_no_text_layer_raises() -> None:
    """When pdfminer returns only whitespace/form-feeds, raise ParseError."""
    with patch("harvester.parsers._pdf_extract_text", return_value="\x0c\n  \n\x0c"):
        doc = _raw(b"fake-pdf", content_type="application/pdf")
        with pytest.raises(ParseError, match="no text layer"):
            PDFParser().parse(doc)


@pytest.mark.unit
def test_pdf_parser_wraps_library_exception() -> None:
    """Library-raised exceptions must appear as ParseError.__cause__."""
    original = RuntimeError("pdfminer internal error")
    with patch("harvester.parsers._pdf_extract_text", side_effect=original):
        doc = _raw(b"fake-pdf", content_type="application/pdf")
        with pytest.raises(ParseError) as exc_info:
            PDFParser().parse(doc)
    assert exc_info.value.__cause__ is original


# ===========================================================================
# MarkdownParser — happy path
# ===========================================================================


@pytest.mark.unit
def test_markdown_parser_returns_parsed_document() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert isinstance(result, ParsedDocument)


@pytest.mark.unit
def test_markdown_parser_extracts_text() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert "plain markdown" in result.text


@pytest.mark.unit
def test_markdown_parser_extracts_h1_title() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert result.title == "Hello World"


@pytest.mark.unit
def test_markdown_parser_strips_yaml_frontmatter() -> None:
    doc = _raw(_MD_WITH_FRONTMATTER.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert "title:" not in result.text
    assert "author:" not in result.text
    assert "---" not in result.text.split("\n")[0]


@pytest.mark.unit
def test_markdown_parser_content_preserved_after_frontmatter_strip() -> None:
    doc = _raw(_MD_WITH_FRONTMATTER.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert "Main content starts here" in result.text


@pytest.mark.unit
def test_markdown_parser_strips_empty_frontmatter() -> None:
    doc = _raw(_MD_EMPTY_FRONTMATTER.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert "---" not in result.text.split("\n")[0]
    assert "Empty FM" in result.text


@pytest.mark.unit
def test_markdown_parser_strips_multiline_frontmatter() -> None:
    doc = _raw(_MD_MULTILINE_FRONTMATTER.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert "Deep Research" in result.text
    assert "Content follows" in result.text
    # YAML keys must be stripped
    assert "authors:" not in result.text
    assert "tags:" not in result.text


@pytest.mark.unit
def test_markdown_parser_title_falls_back_when_no_h1() -> None:
    doc = _raw(
        _MD_NO_H1.encode(),
        content_type="text/markdown",
        url="https://example.com/docs/guide.md",
    )
    result = MarkdownParser().parse(doc)
    assert result.title == "guide"


@pytest.mark.unit
def test_markdown_parser_toml_frontmatter_not_stripped() -> None:
    doc = _raw(_MD_TOML_FRONTMATTER.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert "+++" in result.text  # TOML delimiters remain in text


@pytest.mark.unit
def test_markdown_parser_parser_name() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert result.parser_name == "MarkdownParser"


@pytest.mark.unit
def test_markdown_parser_word_count_matches_text() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert result.word_count == len(result.text.split())


@pytest.mark.unit
def test_markdown_parser_authors_empty_tuple() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert result.authors == ()


@pytest.mark.unit
def test_markdown_parser_published_date_is_none() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert result.published_date is None


@pytest.mark.unit
def test_markdown_parser_non_utf8_encoding_handled() -> None:
    latin1_md = "# Café\n\nContent about café culture in RAG systems.\n".encode(
        "latin-1"
    )
    doc = _raw(latin1_md, content_type="text/markdown", encoding="latin-1")
    result = MarkdownParser().parse(doc)
    assert result.parser_name == "MarkdownParser"


@pytest.mark.unit
def test_markdown_parser_no_encoding_defaults_utf8() -> None:
    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown", encoding=None)
    result = MarkdownParser().parse(doc)
    assert result.title == "Hello World"


@pytest.mark.unit
def test_markdown_parser_result_is_frozen() -> None:
    import dataclasses

    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        result.text = "mutated"  # type: ignore[misc]


# ===========================================================================
# MarkdownParser — error cases
# ===========================================================================


@pytest.mark.unit
def test_markdown_parser_empty_content_raises() -> None:
    doc = _raw(b"", content_type="text/markdown")
    with pytest.raises(ParseError, match="empty"):
        MarkdownParser().parse(doc)


@pytest.mark.unit
def test_markdown_parser_whitespace_only_raises() -> None:
    doc = _raw(_MD_WHITESPACE.encode(), content_type="text/markdown")
    with pytest.raises(ParseError):
        MarkdownParser().parse(doc)


@pytest.mark.unit
def test_markdown_parser_only_frontmatter_raises() -> None:
    doc = _raw(_MD_ONLY_FRONTMATTER.encode(), content_type="text/markdown")
    with pytest.raises(ParseError, match="frontmatter"):
        MarkdownParser().parse(doc)


# ===========================================================================
# ParserProtocol structural conformance
# ===========================================================================


@pytest.mark.unit
def test_html_parser_satisfies_protocol() -> None:
    assert callable(HTMLParser().parse)


@pytest.mark.unit
def test_pdf_parser_satisfies_protocol() -> None:
    assert callable(PDFParser().parse)


@pytest.mark.unit
def test_markdown_parser_satisfies_protocol() -> None:
    assert callable(MarkdownParser().parse)


# ===========================================================================
# ParsedDocument model
# ===========================================================================


@pytest.mark.unit
def test_parsed_document_is_frozen() -> None:
    import dataclasses

    doc = _raw(_MD_PLAIN.encode(), content_type="text/markdown")
    result = MarkdownParser().parse(doc)
    assert dataclasses.is_dataclass(result)
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        result.word_count = 999  # type: ignore[misc]


@pytest.mark.unit
def test_parsed_document_authors_is_tuple() -> None:
    doc = _raw(_HTML_MULTI_AUTHOR.encode())
    result = HTMLParser().parse(doc)
    assert isinstance(result.authors, tuple)
