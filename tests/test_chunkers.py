"""Unit tests for harvester.chunkers.

All tests are synchronous (chunking is CPU-bound, no I/O).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

import pytest

from harvester.chunkers import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    ChunkerProtocol,
    SemanticChunker,
    _chunk_id,
)
from harvester.models import ChunkedDocument, ParsedDocument

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_doc(
    text: str,
    *,
    source_id: str = "src-001",
    url: str = "https://example.com/paper",
    title: str = "Test Paper",
    authors: tuple[str, ...] = ("Alice", "Bob"),
    published_date: str | None = "2025-01-01",
    language: str | None = "en",
) -> ParsedDocument:
    return ParsedDocument(
        source_id=source_id,
        url=url,
        text=text,
        title=title,
        authors=authors,
        published_date=published_date,
        language=language,
        word_count=len(text.split()),
        parser_name="HTMLParser",
        parsed_at="2025-01-01T00:00:00+00:00",
    )


def _short_text() -> str:
    """Return text well under 512 tokens (~50 words)."""
    return " ".join([f"word{i}" for i in range(50)])


def _long_text(words: int = 1200) -> str:
    """Return text well over 512 tokens."""
    return " ".join([f"token{i}" for i in range(words)])


# ---------------------------------------------------------------------------
# _chunk_id helper
# ---------------------------------------------------------------------------


class TestChunkId:
    def test_deterministic(self) -> None:
        assert _chunk_id("https://example.com", 0) == _chunk_id(
            "https://example.com", 0
        )

    def test_different_url_different_id(self) -> None:
        assert _chunk_id("https://example.com", 0) != _chunk_id("https://other.com", 0)

    def test_different_index_different_id(self) -> None:
        assert _chunk_id("https://example.com", 0) != _chunk_id(
            "https://example.com", 1
        )

    def test_sha256_hex_length(self) -> None:
        cid = _chunk_id("https://example.com", 0)
        assert len(cid) == 64

    def test_hex_chars_only(self) -> None:
        cid = _chunk_id("https://example.com", 42)
        assert all(c in "0123456789abcdef" for c in cid)

    def test_matches_manual_sha256(self) -> None:
        url = "https://example.com/doc"
        idx = 3
        expected = hashlib.sha256(f"{url}:{idx}".encode()).hexdigest()
        assert _chunk_id(url, idx) == expected


# ---------------------------------------------------------------------------
# SemanticChunker construction
# ---------------------------------------------------------------------------


class TestSemanticChunkerInit:
    def test_default_params(self) -> None:
        c = SemanticChunker()
        assert c._chunk_size == CHUNK_SIZE
        assert c._chunk_overlap == CHUNK_OVERLAP

    def test_custom_params(self) -> None:
        c = SemanticChunker(chunk_size=256, chunk_overlap=32)
        assert c._chunk_size == 256
        assert c._chunk_overlap == 32

    def test_overlap_equal_to_size_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            SemanticChunker(chunk_size=128, chunk_overlap=128)

    def test_overlap_greater_than_size_raises(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            SemanticChunker(chunk_size=128, chunk_overlap=200)

    def test_implements_protocol(self) -> None:
        # duck-typed check: ChunkerProtocol is structural
        chunker: ChunkerProtocol = SemanticChunker()
        assert callable(chunker.chunk)


# ---------------------------------------------------------------------------
# SemanticChunker.chunk — short text (single chunk)
# ---------------------------------------------------------------------------


class TestSemanticChunkerShortText:
    def test_single_chunk_produced(self) -> None:
        doc = _make_doc(_short_text())
        chunks = list(SemanticChunker().chunk(doc))
        assert len(chunks) == 1

    def test_chunk_is_chunked_document(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert isinstance(chunk, ChunkedDocument)

    def test_chunk_index_zero(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.chunk_index == 0

    def test_chunk_text_non_empty(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.text.strip()

    def test_token_count_positive(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.token_count > 0

    def test_token_count_le_chunk_size(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.token_count <= CHUNK_SIZE

    def test_metadata_propagated(self) -> None:
        doc = _make_doc(
            _short_text(),
            title="My Doc",
            authors=("A", "B"),
            published_date="2025-06-01",
            language="fr",
        )
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.title == "My Doc"
        assert chunk.authors == ("A", "B")
        assert chunk.published_date == "2025-06-01"
        assert chunk.language == "fr"

    def test_source_fields_propagated(self) -> None:
        doc = _make_doc(_short_text(), source_id="xyz", url="https://arxiv.org/1")
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.source_id == "xyz"
        assert chunk.url == "https://arxiv.org/1"

    def test_chunker_name(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.chunker_name == "SemanticChunker"

    def test_chunked_at_is_iso(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        # Should parse without error
        from datetime import datetime

        dt = datetime.fromisoformat(chunk.chunked_at)
        assert dt.tzinfo is not None

    def test_chunk_id_matches_helper(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.chunk_id == _chunk_id(doc.url, 0)


# ---------------------------------------------------------------------------
# SemanticChunker.chunk — long text (multiple chunks)
# ---------------------------------------------------------------------------


class TestSemanticChunkerLongText:
    def test_multiple_chunks_produced(self) -> None:
        doc = _make_doc(_long_text(1200))
        chunks = list(SemanticChunker().chunk(doc))
        assert len(chunks) > 1

    def test_chunk_indices_sequential(self) -> None:
        doc = _make_doc(_long_text(1200))
        chunks = list(SemanticChunker().chunk(doc))
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_all_token_counts_le_chunk_size(self) -> None:
        doc = _make_doc(_long_text(1200))
        for chunk in SemanticChunker().chunk(doc):
            assert chunk.token_count <= CHUNK_SIZE

    def test_all_chunk_ids_unique(self) -> None:
        doc = _make_doc(_long_text(1200))
        ids = [c.chunk_id for c in SemanticChunker().chunk(doc)]
        assert len(ids) == len(set(ids))

    def test_chunk_ids_deterministic_on_second_run(self) -> None:
        doc = _make_doc(_long_text(1200))
        first = [c.chunk_id for c in SemanticChunker().chunk(doc)]
        second = [c.chunk_id for c in SemanticChunker().chunk(doc)]
        assert first == second

    def test_overlap_shared_tokens(self) -> None:
        """Consecutive chunks share CHUNK_OVERLAP tokens at their boundary."""
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        doc = _make_doc(_long_text(600))
        chunks = list(SemanticChunker().chunk(doc))
        assert len(chunks) >= 2
        t0 = enc.encode(chunks[0].text)
        t1 = enc.encode(chunks[1].text)
        # Last CHUNK_OVERLAP tokens of chunk 0 == first CHUNK_OVERLAP of chunk 1
        assert t0[-CHUNK_OVERLAP:] == t1[:CHUNK_OVERLAP]

    def test_chunked_at_same_within_doc(self) -> None:
        """All chunks from a single doc share the same chunked_at timestamp."""
        doc = _make_doc(_long_text(1200))
        timestamps = {c.chunked_at for c in SemanticChunker().chunk(doc)}
        assert len(timestamps) == 1

    def test_last_chunk_may_be_short(self) -> None:
        doc = _make_doc(_long_text(600))
        chunks = list(SemanticChunker().chunk(doc))
        assert chunks[-1].token_count <= CHUNK_SIZE

    def test_all_metadata_identical(self) -> None:
        doc = _make_doc(_long_text(1200), title="Big Doc", authors=("X",))
        for c in SemanticChunker().chunk(doc):
            assert c.title == "Big Doc"
            assert c.authors == ("X",)


# ---------------------------------------------------------------------------
# SemanticChunker.chunk — edge cases
# ---------------------------------------------------------------------------


class TestSemanticChunkerEdgeCases:
    def test_returns_iterator(self) -> None:
        doc = _make_doc(_short_text())
        result = SemanticChunker().chunk(doc)
        assert isinstance(result, Iterator)

    def test_exact_chunk_size_produces_one_chunk(self) -> None:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        # Build text from real words so encode(decode(tokens)) round-trips cleanly
        base = " ".join(f"word{i}" for i in range(600))
        tokens = enc.encode(base)[:CHUNK_SIZE]
        text = enc.decode(tokens)
        doc = _make_doc(text)
        chunks = list(SemanticChunker().chunk(doc))
        assert chunks[0].token_count == CHUNK_SIZE

    def test_none_language_propagated(self) -> None:
        doc = _make_doc(_short_text(), language=None)
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.language is None

    def test_none_published_date_propagated(self) -> None:
        doc = _make_doc(_short_text(), published_date=None)
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.published_date is None

    def test_empty_authors_propagated(self) -> None:
        doc = _make_doc(_short_text(), authors=())
        chunk = next(SemanticChunker().chunk(doc))
        assert chunk.authors == ()

    def test_custom_chunk_size(self) -> None:
        doc = _make_doc(_long_text(600))
        chunks = list(SemanticChunker(chunk_size=128, chunk_overlap=16).chunk(doc))
        for c in chunks:
            assert c.token_count <= 128

    def test_frozen_chunk_document(self) -> None:
        doc = _make_doc(_short_text())
        chunk = next(SemanticChunker().chunk(doc))
        with pytest.raises((TypeError, AttributeError)):
            chunk.chunk_index = 999  # type: ignore[misc]
