"""In-memory vector store simulator for the MiroFish forecasting lab.

Provides deterministic cosine-similarity search over :class:`EmbeddedChunk`
objects produced by the Phase 4 harvester pipeline.  No external vector
database is required — all state is held in a plain :class:`dict` keyed
on SHA-256 ``chunk_id``.

Intended for **Phase 5 assessment**: downstream MiroFish simulation code
can call this simulator to exercise retrieval logic without standing up
Weaviate, Qdrant, or any other real vector store.

Exports
-------
VectorRecord          : ingestion schema DTO
IngestResult          : batch-ingest summary DTO
SearchResult          : per-hit retrieval DTO
VectorStoreSimulator  : the simulator class
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np

from harvester.models import ChunkedDocument, EmbeddedChunk

if TYPE_CHECKING:
    from harvester.embedders import EmbedderProtocol

# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


def _stub_chunk(query: str, source_url: str = "simulator://query") -> ChunkedDocument:
    """Build a minimal :class:`ChunkedDocument` for use as an embedder input.

    ``chunk_id`` is a constant placeholder — the stub is never stored in
    the simulator, it is only used to obtain a query embedding.
    """
    import hashlib

    chunk_id = hashlib.sha256(f"{source_url}:0".encode()).hexdigest()
    return ChunkedDocument(
        chunk_id=chunk_id,
        source_id="__query__",
        url=source_url,
        chunk_index=0,
        text=query,
        token_count=len(query.split()),
        title="query",
        authors=(),
        published_date=None,
        language=None,
        chunker_name="StubChunker",
        chunked_at=_now_iso(),
    )


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return the cosine similarity between vectors *a* and *b*.

    Parameters
    ----------
    a, b:
        1-D float arrays of the same length.

    Returns
    -------
    float
        A value in ``[-1.0, 1.0]``.

    Raises
    ------
    ValueError
        If either *a* or *b* has zero magnitude (L2 norm == 0).  A
        zero-magnitude vector has no direction, making cosine similarity
        undefined.
    """
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0:
        raise ValueError(
            "cosine similarity is undefined for a zero-magnitude query vector"
        )
    if norm_b == 0.0:
        raise ValueError(
            "cosine similarity is undefined: stored vector has zero magnitude"
        )
    return float(np.dot(a, b) / (norm_a * norm_b))


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class VectorRecord:
    """Immutable representation of a single entry in the vector store.

    Mirrors the schema that would be written to a real vector database.
    ``chunk_id`` (SHA-256 hex digest of ``"{url}:{chunk_index}"``) acts
    as the primary key — upserts are keyed on this field.

    Fields
    ------
    chunk_id      : SHA-256 primary key propagated from :class:`EmbeddedChunk`
    embedding     : dense float vector
    embedding_dim : length of *embedding*
    text          : chunk text content
    title         : source document title
    source_id     : harvester source identifier
    url           : canonical URL of the source document
    chunk_index   : zero-based position within the document
    authors       : zero or more author names
    published_date: ISO-8601 date string, or ``None``
    language      : BCP-47 language tag, or ``None``
    model_name    : embedding model identifier
    ingested_at   : ISO-8601 UTC timestamp of ingestion
    """

    chunk_id: str
    embedding: tuple[float, ...]
    embedding_dim: int
    text: str
    title: str
    source_id: str
    url: str
    chunk_index: int
    authors: tuple[str, ...]
    published_date: str | None
    language: str | None
    model_name: str
    ingested_at: str

    @classmethod
    def from_embedded_chunk(cls, chunk: EmbeddedChunk) -> VectorRecord:
        """Construct a :class:`VectorRecord` from an :class:`EmbeddedChunk`.

        Parameters
        ----------
        chunk:
            A :class:`~harvester.models.EmbeddedChunk` produced by the
            Phase 4 embedder pipeline.

        Returns
        -------
        VectorRecord
            A new immutable record ready for ingestion.
        """
        return cls(
            chunk_id=chunk.chunk_id,
            embedding=chunk.embedding,
            embedding_dim=chunk.embedding_dim,
            text=chunk.text,
            title=chunk.title,
            source_id=chunk.source_id,
            url=chunk.url,
            chunk_index=chunk.chunk_index,
            authors=chunk.authors,
            published_date=chunk.published_date,
            language=chunk.language,
            model_name=chunk.model_name,
            ingested_at=_now_iso(),
        )


@dataclasses.dataclass(frozen=True)
class IngestResult:
    """Immutable summary of a batch ingest operation.

    Fields
    ------
    records_ingested : number of new or updated records written
    records_skipped  : number of exact duplicates (chunk_id + embedding identical)
    errors           : zero or more error messages for records that could not
                       be ingested (e.g. embedding dimension mismatch)
    ingested_at      : ISO-8601 UTC timestamp of the ingest call
    """

    records_ingested: int
    records_skipped: int
    errors: tuple[str, ...]
    ingested_at: str


@dataclasses.dataclass(frozen=True)
class SearchResult:
    """Immutable representation of a single similarity-search hit.

    Fields
    ------
    chunk_id  : SHA-256 primary key of the matching record
    score     : cosine similarity in ``[-1.0, 1.0]``, higher is more similar
    rank      : 1-based position in the result list (1 = most similar)
    text      : chunk text content
    title     : source document title
    source_id : harvester source identifier
    url       : canonical URL of the source document
    """

    chunk_id: str
    score: float
    rank: int
    text: str
    title: str
    source_id: str
    url: str


# ---------------------------------------------------------------------------
# VectorStoreSimulator
# ---------------------------------------------------------------------------


class VectorStoreSimulator:
    """In-memory vector store for deterministic similarity search.

    All state is held in :attr:`_store`, a plain :class:`dict` keyed on
    ``chunk_id``.  No persistence layer is involved — the simulator is
    designed for testing and MiroFish Phase 5 assessment only.

    Ordering contract
    -----------------
    :meth:`search` sorts results by ``(score DESC, chunk_id ASC)``.
    The secondary sort on ``chunk_id`` guarantees fully deterministic
    output when two records have equal cosine scores.
    """

    def __init__(self) -> None:
        self._store: dict[str, VectorRecord] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, chunks: Iterable[EmbeddedChunk]) -> IngestResult:
        """Ingest *chunks* into the store, upserting by ``chunk_id``.

        A chunk is **skipped** (not counted as ingested) only when its
        ``chunk_id`` already exists in the store **and** the embedding is
        bitwise-identical to the stored embedding.  Any other change
        (e.g. updated text or a re-embedded vector) triggers an upsert
        and increments ``records_ingested``.

        Parameters
        ----------
        chunks:
            Any iterable of :class:`~harvester.models.EmbeddedChunk`
            objects.  May be a one-shot generator — iterated exactly once.

        Returns
        -------
        IngestResult
            Summary with counts and any per-record error messages.
        """
        ingested = 0
        skipped = 0
        errors: list[str] = []

        for chunk in chunks:
            try:
                was_skipped = self._ingest_one_tracked(chunk)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if was_skipped:
                skipped += 1
            else:
                ingested += 1

        return IngestResult(
            records_ingested=ingested,
            records_skipped=skipped,
            errors=tuple(errors),
            ingested_at=_now_iso(),
        )

    def search(
        self,
        query_embedding: tuple[float, ...],
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Return the *top_k* most similar records to *query_embedding*.

        Similarity is measured by cosine similarity.  Results are sorted
        by ``(score DESC, chunk_id ASC)`` for fully deterministic output.

        Parameters
        ----------
        query_embedding:
            Dense float vector.  Must match the dimensionality of stored
            embeddings, and must not be zero-magnitude.
        top_k:
            Maximum number of results to return.

        Returns
        -------
        list[SearchResult]
            Empty list if the store is empty.

        Raises
        ------
        ValueError
            If *query_embedding* has zero magnitude, or if its dimension
            does not match that of stored records.
        """
        if not self._store:
            return []

        query_vec = np.array(query_embedding, dtype=np.float64)

        scored: list[tuple[float, str]] = []
        for record in self._store.values():
            stored_vec = np.array(record.embedding, dtype=np.float64)
            if query_vec.shape != stored_vec.shape:
                raise ValueError(
                    f"Embedding dimension mismatch: query has {query_vec.shape[0]} "
                    f"dimensions but record '{record.chunk_id}' has "
                    f"{stored_vec.shape[0]}."
                )
            score = _cosine_similarity(query_vec, stored_vec)
            scored.append((score, record.chunk_id))

        # Sort descending by score, then ascending by chunk_id for determinism
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[:top_k]

        return [
            SearchResult(
                chunk_id=cid,
                score=score,
                rank=rank,
                text=self._store[cid].text,
                title=self._store[cid].title,
                source_id=self._store[cid].source_id,
                url=self._store[cid].url,
            )
            for rank, (score, cid) in enumerate(top, start=1)
        ]

    def search_by_text(
        self,
        query: str,
        embedder: EmbedderProtocol,
        top_k: int = 10,
    ) -> list[SearchResult]:
        """Embed *query* and delegate to :meth:`search`.

        Constructs a minimal stub :class:`~harvester.models.ChunkedDocument`
        from *query*, passes it through *embedder*, and uses the resulting
        vector as the query embedding.

        Parameters
        ----------
        query:
            Plain-text query string.
        embedder:
            Any object satisfying :class:`~harvester.embedders.EmbedderProtocol`.
        top_k:
            Maximum number of results to return.

        Returns
        -------
        list[SearchResult]
            Ranked similarity results.
        """
        stub = _stub_chunk(query)
        embedded_chunks: Iterator[EmbeddedChunk] = embedder.embed(iter([stub]))  # type: ignore[arg-type]
        embedded = next(embedded_chunks)
        return self.search(embedded.embedding, top_k=top_k)

    def get_record(self, chunk_id: str) -> VectorRecord | None:
        """Return the :class:`VectorRecord` for *chunk_id*, or ``None``.

        Used by the retrieval orchestrator to inspect metadata fields
        (``authors``, ``published_date``, ``language``) that are not
        carried in :class:`SearchResult`.
        """
        return self._store.get(chunk_id)

    def clear(self) -> None:
        """Remove all records from the store."""
        self._store.clear()

    def __len__(self) -> int:
        """Return the number of records currently in the store."""
        return len(self._store)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ingest_one_tracked(self, chunk: EmbeddedChunk) -> bool:
        """Ingest a single chunk and return ``True`` if it was skipped.

        A chunk is skipped when an identical record (same ``chunk_id``
        **and** same embedding tuple) already exists in the store.

        Raises
        ------
        ValueError
            If the chunk's embedding dimension is inconsistent with
            already-stored records of a different dimension.
        """
        existing = self._store.get(chunk.chunk_id)
        if existing is not None and existing.embedding == chunk.embedding:
            return True  # exact duplicate — skip

        # Dimension consistency check against the first stored record
        if self._store:
            first = next(iter(self._store.values()))
            if chunk.embedding_dim != first.embedding_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: incoming chunk "
                    f"'{chunk.chunk_id}' has dim {chunk.embedding_dim} "
                    f"but store contains dim {first.embedding_dim} vectors."
                )

        self._store[chunk.chunk_id] = VectorRecord.from_embedded_chunk(chunk)
        return False
