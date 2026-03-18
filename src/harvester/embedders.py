"""Embedder layer for the Vector-Enabled Web Harvester.

All embedders implement :class:`EmbedderProtocol` (duck-typed via
:class:`typing.Protocol`).  They expose a lazy generator API to maintain
memory efficiency when processing large corpora.

Exports
-------
EmbedderProtocol : structural typing interface
MiniLMEmbedder   : sentence-transformers all-MiniLM-L6-v2 embedder
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Protocol

from sentence_transformers import SentenceTransformer

from harvester.models import ChunkedDocument, EmbeddedChunk

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Default sentence-transformers model identifier.
_DEFAULT_MODEL: str = "all-MiniLM-L6-v2"

#: Batch size for :meth:`SentenceTransformer.encode` calls.
_BATCH_SIZE: int = 64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class EmbedderProtocol(Protocol):
    """Structural interface for all embedder implementations.

    Any class that provides
    ``def embed(self, chunks: Iterator[ChunkedDocument]) -> Iterator[EmbeddedChunk]``
    satisfies this protocol without explicit inheritance.
    """

    def embed(self, chunks: Iterator[ChunkedDocument]) -> Iterator[EmbeddedChunk]:
        """Embed each :class:`~harvester.models.ChunkedDocument` in *chunks*.

        Implementations must be lazy generators — they may buffer
        internally for batching but must yield :class:`~harvester.models.EmbeddedChunk`
        instances as soon as a batch is complete, avoiding loading the
        entire corpus into memory.
        """
        ...


# ---------------------------------------------------------------------------
# MiniLMEmbedder
# ---------------------------------------------------------------------------


class MiniLMEmbedder:
    """Embeds text chunks using ``sentence-transformers`` all-MiniLM-L6-v2.

    The model is loaded once at construction and reused across :meth:`embed`
    calls.  Inference is performed in batches of :data:`_BATCH_SIZE` chunks
    to balance GPU/CPU utilisation against memory consumption.  Each batch
    is yielded as individual :class:`~harvester.models.EmbeddedChunk` items,
    making the full pipeline a lazy generator chain.

    Implements :class:`EmbedderProtocol`.

    Parameters
    ----------
    model_name:
        A ``sentence-transformers`` model identifier.  Defaults to
        ``"all-MiniLM-L6-v2"``.
    batch_size:
        Number of chunks to encode per :meth:`SentenceTransformer.encode`
        call.  Defaults to :data:`_BATCH_SIZE` (64).
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        batch_size: int = _BATCH_SIZE,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: SentenceTransformer = SentenceTransformer(model_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, chunks: Iterator[ChunkedDocument]) -> Iterator[EmbeddedChunk]:
        """Yield :class:`~harvester.models.EmbeddedChunk` for each chunk in *chunks*.

        Chunks are accumulated into batches of :attr:`_batch_size`.  When
        a full batch is ready (or the iterator is exhausted), all texts in
        the batch are encoded in a single :meth:`SentenceTransformer.encode`
        call and the resulting :class:`EmbeddedChunk` items are yielded
        one by one.

        Parameters
        ----------
        chunks:
            A lazy iterator of :class:`~harvester.models.ChunkedDocument`
            objects produced by a :class:`~harvester.chunkers.SemanticChunker`.

        Yields
        ------
        EmbeddedChunk
            One per input chunk, in the same order.
        """
        batch: list[ChunkedDocument] = []
        for chunk in chunks:
            batch.append(chunk)
            if len(batch) >= self._batch_size:
                yield from self._encode_batch(batch)
                batch = []
        if batch:
            yield from self._encode_batch(batch)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _encode_batch(self, batch: list[ChunkedDocument]) -> Iterator[EmbeddedChunk]:
        """Encode *batch* and yield :class:`EmbeddedChunk` items."""
        texts = [c.text for c in batch]
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        embedded_at = _now_iso()
        for chunk, vec in zip(batch, vectors, strict=True):
            embedding = tuple(float(v) for v in vec)
            yield EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                url=chunk.url,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                token_count=chunk.token_count,
                title=chunk.title,
                authors=chunk.authors,
                published_date=chunk.published_date,
                language=chunk.language,
                embedding=embedding,
                embedding_dim=len(embedding),
                model_name=self._model_name,
                embedded_at=embedded_at,
            )
