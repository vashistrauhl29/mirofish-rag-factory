"""Unit tests for harvester.vector_store_simulator.

All tests are synchronous with no live network calls.
Embedders are mocked with a lightweight DummyEmbedder.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from unittest.mock import MagicMock

import numpy as np
import pytest

from harvester.models import EmbeddedChunk
from harvester.vector_store_simulator import (
    IngestResult,
    SearchResult,
    VectorRecord,
    VectorStoreSimulator,
    _cosine_similarity,
    _stub_chunk,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_embedding(dim: int = 8, seed: int = 0) -> tuple[float, ...]:
    rng = np.random.default_rng(seed)
    return tuple(float(v) for v in rng.random(dim, dtype=np.float32))


def _make_chunk(
    chunk_index: int = 0,
    *,
    source_id: str = "src-001",
    url: str = "https://example.com/doc",
    text: str = "hello world",
    title: str = "Test Doc",
    embedding: tuple[float, ...] | None = None,
    dim: int = 8,
    seed: int = 0,
) -> EmbeddedChunk:
    if embedding is None:
        embedding = _make_embedding(dim=dim, seed=seed + chunk_index)
    chunk_id = hashlib.sha256(f"{url}:{chunk_index}".encode()).hexdigest()
    return EmbeddedChunk(
        chunk_id=chunk_id,
        source_id=source_id,
        url=url,
        chunk_index=chunk_index,
        text=text,
        token_count=len(text.split()),
        title=title,
        authors=("Alice",),
        published_date="2025-01-01",
        language="en",
        embedding=embedding,
        embedding_dim=len(embedding),
        model_name="all-MiniLM-L6-v2",
        embedded_at="2025-01-01T00:00:00+00:00",
    )


class DummyEmbedder:
    """Minimal embedder stub that returns a fixed embedding for any input."""

    def __init__(self, embedding: tuple[float, ...]) -> None:
        self._embedding = embedding

    def embed(self, chunks: Iterator) -> Iterator[EmbeddedChunk]:
        for chunk in chunks:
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
                embedding=self._embedding,
                embedding_dim=len(self._embedding),
                model_name="dummy",
                embedded_at="2025-01-01T00:00:00+00:00",
            )


@pytest.fixture()
def store() -> VectorStoreSimulator:
    return VectorStoreSimulator()


# ---------------------------------------------------------------------------
# _stub_chunk helper
# ---------------------------------------------------------------------------


class TestStubChunk:
    def test_text_equals_query(self) -> None:
        stub = _stub_chunk("rag pipelines")
        assert stub.text == "rag pipelines"

    def test_source_id_is_placeholder(self) -> None:
        stub = _stub_chunk("anything")
        assert stub.source_id == "__query__"

    def test_chunk_index_zero(self) -> None:
        stub = _stub_chunk("x")
        assert stub.chunk_index == 0

    def test_chunk_id_is_sha256_hex(self) -> None:
        stub = _stub_chunk("x")
        assert len(stub.chunk_id) == 64
        assert all(c in "0123456789abcdef" for c in stub.chunk_id)

    def test_custom_source_url(self) -> None:
        stub = _stub_chunk("q", source_url="sim://test")
        assert stub.url == "sim://test"


# ---------------------------------------------------------------------------
# _cosine_similarity
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self) -> None:
        v = np.array([1.0, 0.0, 0.0])
        assert math.isclose(_cosine_similarity(v, v), 1.0)

    def test_orthogonal_vectors_score_zero(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert math.isclose(_cosine_similarity(a, b), 0.0, abs_tol=1e-9)

    def test_opposite_vectors_score_minus_one(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert math.isclose(_cosine_similarity(a, b), -1.0)

    def test_zero_query_vector_raises(self) -> None:
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        with pytest.raises(ValueError, match="zero-magnitude query"):
            _cosine_similarity(a, b)

    def test_zero_stored_vector_raises(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        with pytest.raises(ValueError, match="zero magnitude"):
            _cosine_similarity(a, b)

    def test_returns_float(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0])
        result = _cosine_similarity(a, b)
        assert isinstance(result, float)

    def test_symmetric(self) -> None:
        a = np.array([1.0, 2.0])
        b = np.array([3.0, 4.0])
        assert math.isclose(_cosine_similarity(a, b), _cosine_similarity(b, a))

    def test_unit_vectors(self) -> None:
        a = np.array([1.0, 0.0])
        b = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4)])
        expected = math.cos(math.pi / 4)
        assert math.isclose(_cosine_similarity(a, b), expected, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# VectorRecord
# ---------------------------------------------------------------------------


class TestVectorRecord:
    def test_from_embedded_chunk_maps_fields(self) -> None:
        chunk = _make_chunk()
        rec = VectorRecord.from_embedded_chunk(chunk)
        assert rec.chunk_id == chunk.chunk_id
        assert rec.embedding == chunk.embedding
        assert rec.embedding_dim == chunk.embedding_dim
        assert rec.text == chunk.text
        assert rec.title == chunk.title
        assert rec.source_id == chunk.source_id
        assert rec.url == chunk.url
        assert rec.chunk_index == chunk.chunk_index
        assert rec.authors == chunk.authors
        assert rec.published_date == chunk.published_date
        assert rec.language == chunk.language
        assert rec.model_name == chunk.model_name

    def test_ingested_at_is_iso(self) -> None:
        from datetime import datetime

        rec = VectorRecord.from_embedded_chunk(_make_chunk())
        dt = datetime.fromisoformat(rec.ingested_at)
        assert dt.tzinfo is not None

    def test_is_frozen(self) -> None:
        rec = VectorRecord.from_embedded_chunk(_make_chunk())
        with pytest.raises((TypeError, AttributeError)):
            rec.chunk_id = "other"  # type: ignore[misc]

    def test_embedding_is_tuple(self) -> None:
        rec = VectorRecord.from_embedded_chunk(_make_chunk())
        assert isinstance(rec.embedding, tuple)


# ---------------------------------------------------------------------------
# IngestResult
# ---------------------------------------------------------------------------


class TestIngestResult:
    def test_fields(self) -> None:
        r = IngestResult(
            records_ingested=3,
            records_skipped=1,
            errors=("oops",),
            ingested_at="2025-01-01T00:00:00+00:00",
        )
        assert r.records_ingested == 3
        assert r.records_skipped == 1
        assert r.errors == ("oops",)

    def test_is_frozen(self) -> None:
        r = IngestResult(1, 0, (), "2025-01-01T00:00:00+00:00")
        with pytest.raises((TypeError, AttributeError)):
            r.records_ingested = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# SearchResult
# ---------------------------------------------------------------------------


class TestSearchResult:
    def test_fields(self) -> None:
        r = SearchResult(
            chunk_id="abc",
            score=0.95,
            rank=1,
            text="text",
            title="title",
            source_id="s",
            url="https://example.com",
        )
        assert r.score == 0.95
        assert r.rank == 1

    def test_is_frozen(self) -> None:
        r = SearchResult("a", 0.5, 1, "t", "T", "s", "u")
        with pytest.raises((TypeError, AttributeError)):
            r.rank = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# VectorStoreSimulator — ingest
# ---------------------------------------------------------------------------


class TestVectorStoreSimulatorIngest:
    def test_empty_iterable_returns_zero_counts(
        self, store: VectorStoreSimulator
    ) -> None:
        result = store.ingest([])
        assert result.records_ingested == 0
        assert result.records_skipped == 0
        assert result.errors == ()

    def test_single_chunk_ingested(self, store: VectorStoreSimulator) -> None:
        result = store.ingest([_make_chunk()])
        assert result.records_ingested == 1
        assert result.records_skipped == 0

    def test_len_increases_after_ingest(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk(0), _make_chunk(1), _make_chunk(2)])
        assert len(store) == 3

    def test_exact_duplicate_is_skipped(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        result = store.ingest([chunk])
        assert result.records_skipped == 1
        assert result.records_ingested == 0
        assert len(store) == 1

    def test_updated_embedding_is_upserted(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk(embedding=_make_embedding(seed=10))
        store.ingest([chunk])
        # Same chunk_id but different embedding
        updated = EmbeddedChunk(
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
            embedding=_make_embedding(seed=99),
            embedding_dim=chunk.embedding_dim,
            model_name=chunk.model_name,
            embedded_at=chunk.embedded_at,
        )
        result = store.ingest([updated])
        assert result.records_ingested == 1
        assert result.records_skipped == 0
        assert len(store) == 1

    def test_dimension_mismatch_recorded_as_error(
        self, store: VectorStoreSimulator
    ) -> None:
        store.ingest([_make_chunk(0, dim=8)])
        result = store.ingest([_make_chunk(1, dim=16)])
        assert len(result.errors) == 1
        assert "dimension" in result.errors[0].lower()

    def test_ingest_result_is_frozen(self, store: VectorStoreSimulator) -> None:
        result = store.ingest([_make_chunk()])
        with pytest.raises((TypeError, AttributeError)):
            result.records_ingested = 99  # type: ignore[misc]

    def test_ingest_accepts_generator(self, store: VectorStoreSimulator) -> None:
        def gen():
            yield _make_chunk(0)
            yield _make_chunk(1)

        result = store.ingest(gen())
        assert result.records_ingested == 2

    def test_multiple_errors_accumulated(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk(0, dim=4)])
        bad1 = _make_chunk(1, dim=8)
        bad2 = _make_chunk(2, dim=8)
        result = store.ingest([bad1, bad2])
        assert len(result.errors) == 2


# ---------------------------------------------------------------------------
# VectorStoreSimulator — search
# ---------------------------------------------------------------------------


class TestVectorStoreSimulatorSearch:
    def test_empty_store_returns_empty_list(self, store: VectorStoreSimulator) -> None:
        query = _make_embedding(dim=8, seed=99)
        assert store.search(query) == []

    def test_single_result(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk(seed=1)
        store.ingest([chunk])
        results = store.search(chunk.embedding)
        assert len(results) == 1

    def test_result_is_search_result_type(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        result = store.search(chunk.embedding)[0]
        assert isinstance(result, SearchResult)

    def test_exact_match_scores_one(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        result = store.search(chunk.embedding)[0]
        assert math.isclose(result.score, 1.0, rel_tol=1e-5)

    def test_rank_starts_at_one(self, store: VectorStoreSimulator) -> None:
        chunks = [_make_chunk(i) for i in range(3)]
        store.ingest(chunks)
        results = store.search(_make_embedding(seed=42))
        assert results[0].rank == 1

    def test_ranks_are_sequential(self, store: VectorStoreSimulator) -> None:
        chunks = [_make_chunk(i) for i in range(5)]
        store.ingest(chunks)
        results = store.search(_make_embedding(seed=42))
        for i, r in enumerate(results, start=1):
            assert r.rank == i

    def test_scores_descending(self, store: VectorStoreSimulator) -> None:
        chunks = [_make_chunk(i) for i in range(5)]
        store.ingest(chunks)
        results = store.search(_make_embedding(seed=1))
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_limits_results(self, store: VectorStoreSimulator) -> None:
        chunks = [_make_chunk(i) for i in range(10)]
        store.ingest(chunks)
        results = store.search(_make_embedding(seed=7), top_k=3)
        assert len(results) == 3

    def test_top_k_larger_than_store(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk(0), _make_chunk(1)])
        results = store.search(_make_embedding(seed=0), top_k=100)
        assert len(results) == 2

    def test_deterministic_across_calls(self, store: VectorStoreSimulator) -> None:
        chunks = [_make_chunk(i) for i in range(5)]
        store.ingest(chunks)
        query = _make_embedding(seed=3)
        first = [r.chunk_id for r in store.search(query)]
        second = [r.chunk_id for r in store.search(query)]
        assert first == second

    def test_chunk_id_propagated(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        result = store.search(chunk.embedding)[0]
        assert result.chunk_id == chunk.chunk_id

    def test_text_propagated(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk(text="unique content here")
        store.ingest([chunk])
        result = store.search(chunk.embedding)[0]
        assert result.text == "unique content here"

    def test_title_propagated(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk(title="Great Paper")
        store.ingest([chunk])
        result = store.search(chunk.embedding)[0]
        assert result.title == "Great Paper"

    def test_source_id_propagated(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk(source_id="proj-x")
        store.ingest([chunk])
        result = store.search(chunk.embedding)[0]
        assert result.source_id == "proj-x"

    def test_zero_magnitude_query_raises(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk()])
        zero = tuple([0.0] * 8)
        with pytest.raises(ValueError, match="zero-magnitude"):
            store.search(zero)

    def test_dimension_mismatch_raises(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk(dim=8)])
        query = _make_embedding(dim=16)
        with pytest.raises(ValueError, match="dimension"):
            store.search(query)

    def test_tie_breaking_by_chunk_id(self, store: VectorStoreSimulator) -> None:
        """When two records have equal scores, the one with the
        lexicographically smaller chunk_id comes first."""
        # Create two chunks with identical embeddings so scores are equal
        emb = _make_embedding(dim=4, seed=5)
        chunk_a = EmbeddedChunk(
            chunk_id="aaa",
            source_id="s",
            url="https://a.com",
            chunk_index=0,
            text="a",
            token_count=1,
            title="A",
            authors=(),
            published_date=None,
            language=None,
            embedding=emb,
            embedding_dim=len(emb),
            model_name="m",
            embedded_at="2025-01-01T00:00:00+00:00",
        )
        chunk_b = EmbeddedChunk(
            chunk_id="zzz",
            source_id="s",
            url="https://b.com",
            chunk_index=0,
            text="b",
            token_count=1,
            title="B",
            authors=(),
            published_date=None,
            language=None,
            embedding=emb,
            embedding_dim=len(emb),
            model_name="m",
            embedded_at="2025-01-01T00:00:00+00:00",
        )
        store.ingest([chunk_b, chunk_a])  # insert in reverse order
        results = store.search(emb)
        assert results[0].chunk_id == "aaa"
        assert results[1].chunk_id == "zzz"


# ---------------------------------------------------------------------------
# VectorStoreSimulator — search_by_text
# ---------------------------------------------------------------------------


class TestVectorStoreSimulatorSearchByText:
    def test_delegates_to_search(self, store: VectorStoreSimulator) -> None:
        emb = _make_embedding(dim=8, seed=1)
        chunk = _make_chunk(embedding=emb)
        store.ingest([chunk])
        embedder = DummyEmbedder(emb)
        results = store.search_by_text("my query", embedder)
        assert len(results) == 1
        assert math.isclose(results[0].score, 1.0, rel_tol=1e-5)

    def test_empty_store_returns_empty(self, store: VectorStoreSimulator) -> None:
        embedder = DummyEmbedder(_make_embedding(dim=8))
        assert store.search_by_text("anything", embedder) == []

    def test_top_k_forwarded(self, store: VectorStoreSimulator) -> None:
        emb = _make_embedding(dim=8, seed=2)
        chunks = [_make_chunk(i, seed=i) for i in range(5)]
        store.ingest(chunks)
        embedder = DummyEmbedder(emb)
        results = store.search_by_text("q", embedder, top_k=2)
        assert len(results) == 2

    def test_uses_embedder_embed_method(self, store: VectorStoreSimulator) -> None:
        emb = _make_embedding(dim=8, seed=3)
        store.ingest([_make_chunk(embedding=emb)])
        mock_embedder = MagicMock()
        mock_embedded = _make_chunk(embedding=emb)
        mock_embedder.embed.return_value = iter([mock_embedded])
        store.search_by_text("test query", mock_embedder)
        mock_embedder.embed.assert_called_once()


# ---------------------------------------------------------------------------
# VectorStoreSimulator — clear and __len__
# ---------------------------------------------------------------------------


class TestVectorStoreSimulatorClear:
    def test_clear_empties_store(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk(0), _make_chunk(1)])
        store.clear()
        assert len(store) == 0

    def test_clear_then_search_returns_empty(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk()])
        store.clear()
        assert store.search(_make_embedding()) == []

    def test_len_zero_on_new_store(self, store: VectorStoreSimulator) -> None:
        assert len(store) == 0

    def test_len_after_ingest(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk(i) for i in range(4)])
        assert len(store) == 4

    def test_len_unchanged_after_duplicate(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        store.ingest([chunk])
        assert len(store) == 1

    def test_reingest_after_clear(self, store: VectorStoreSimulator) -> None:
        store.ingest([_make_chunk()])
        store.clear()
        store.ingest([_make_chunk()])
        assert len(store) == 1
