"""Token-aware chunker layer for the Vector-Enabled Web Harvester.

All chunkers implement :class:`ChunkerProtocol` (duck-typed via
:class:`typing.Protocol`).  They are synchronous — chunking is CPU-bound
and requires no I/O.

Exports
-------
ChunkerProtocol : structural typing interface
SemanticChunker : tiktoken-based sliding-window chunker
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Protocol

import tiktoken

from harvester.models import ChunkedDocument, ParsedDocument

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: tiktoken encoding shared across all :class:`SemanticChunker` instances.
#: ``cl100k_base`` is used by GPT-4 / text-embedding-3 and is the de-facto
#: standard for token counting in 2025-era RAG pipelines.
_ENCODING_NAME: str = "cl100k_base"

#: Maximum tokens per chunk (hard limit).
CHUNK_SIZE: int = 512

#: Overlap between consecutive chunks in tokens.
CHUNK_OVERLAP: int = 64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chunk_id(source_url: str, chunk_index: int) -> str:
    """Return a deterministic SHA-256 hex digest for a chunk.

    The digest is computed from ``"{source_url}:{chunk_index}"`` encoded
    as UTF-8.  Identical inputs always produce the same 64-character hex
    string, making chunk IDs stable across pipeline re-runs.
    """
    raw = f"{source_url}:{chunk_index}".encode()
    return hashlib.sha256(raw).hexdigest()


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class ChunkerProtocol(Protocol):
    """Structural interface for all chunker implementations.

    Any class that provides
    ``def chunk(self, doc: ParsedDocument) -> Iterator[ChunkedDocument]``
    satisfies this protocol without explicit inheritance.
    """

    def chunk(self, doc: ParsedDocument) -> Iterator[ChunkedDocument]:
        """Yield :class:`~harvester.models.ChunkedDocument` instances for *doc*.

        Implementations must be lazy generators so large corpora can be
        processed without loading all chunks into memory simultaneously.
        """
        ...


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class SemanticChunker:
    """Splits a :class:`~harvester.models.ParsedDocument` into token-bounded chunks.

    Uses ``tiktoken`` (``cl100k_base`` encoding) for accurate token
    counting.  A sliding window of :data:`CHUNK_SIZE` tokens with
    :data:`CHUNK_OVERLAP` token overlap is applied to the full token
    sequence.  Each chunk receives a deterministic SHA-256
    :func:`_chunk_id`.

    Implements :class:`ChunkerProtocol`.

    Parameters
    ----------
    chunk_size:
        Maximum tokens per chunk.  Defaults to :data:`CHUNK_SIZE` (512).
    chunk_overlap:
        Token overlap between consecutive chunks.  Must be strictly less
        than *chunk_size*.  Defaults to :data:`CHUNK_OVERLAP` (64).

    Raises
    ------
    ValueError
        If *chunk_overlap* ≥ *chunk_size*.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})"
            )
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._enc: tiktoken.Encoding = tiktoken.get_encoding(_ENCODING_NAME)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk(self, doc: ParsedDocument) -> Iterator[ChunkedDocument]:
        """Yield token-bounded chunks for *doc*.

        The full text is encoded once to a token list.  The sliding window
        advances by ``chunk_size - chunk_overlap`` tokens per step.  The
        final window is emitted even if it is shorter than *chunk_size*.

        Documents shorter than *chunk_size* tokens yield a single chunk.

        Parameters
        ----------
        doc:
            A :class:`~harvester.models.ParsedDocument` to split.

        Yields
        ------
        ChunkedDocument
            One per window position, in document order.
        """
        tokens = self._enc.encode(doc.text)
        stride = self._chunk_size - self._chunk_overlap
        chunked_at = _now_iso()

        chunk_index = 0
        pos = 0
        while pos < len(tokens):
            window = tokens[pos : pos + self._chunk_size]
            text = self._enc.decode(window)
            yield ChunkedDocument(
                chunk_id=_chunk_id(doc.url, chunk_index),
                source_id=doc.source_id,
                url=doc.url,
                chunk_index=chunk_index,
                text=text,
                token_count=len(window),
                title=doc.title,
                authors=doc.authors,
                published_date=doc.published_date,
                language=doc.language,
                chunker_name="SemanticChunker",
                chunked_at=chunked_at,
            )
            chunk_index += 1
            pos += stride
