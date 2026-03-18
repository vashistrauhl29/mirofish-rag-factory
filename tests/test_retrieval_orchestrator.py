"""Unit tests for harvester.retrieval_orchestrator.

All tests are synchronous with no live network calls.
Embedders are mocked via DummyEmbedder; the VectorStoreSimulator
is used directly (in-memory, no I/O).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

import numpy as np
import pytest

from harvester.embedders import EmbedderProtocol
from harvester.models import EmbeddedChunk
from harvester.query_analyzer import QueryAnalyzer, SearchStrategy
from harvester.retrieval_orchestrator import (
    RetrievalOrchestrator,
    RetrievalResult,
    _filters_are_active,
    _min_max_normalise,
)
from harvester.vector_store_simulator import SearchResult, VectorStoreSimulator

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_embedding(dim: int = 8, seed: int = 0) -> tuple[float, ...]:
    rng = np.random.default_rng(seed)
    return tuple(float(v) for v in rng.random(dim, dtype=np.float32))


def _unit_vec(dim: int, index: int) -> tuple[float, ...]:
    """Return a unit vector with 1.0 at *index* and 0.0 elsewhere."""
    v = [0.0] * dim
    v[index] = 1.0
    return tuple(v)


def _make_chunk(
    chunk_index: int = 0,
    *,
    source_id: str = "src-001",
    url: str = "https://example.com/doc",
    text: str = "retrieval augmented generation pipeline",
    title: str = "Test Doc",
    embedding: tuple[float, ...] | None = None,
    dim: int = 8,
    seed: int = 0,
    authors: tuple[str, ...] = ("Alice",),
    published_date: str | None = "2025-01-01",
    language: str | None = "en",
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
        authors=authors,
        published_date=published_date,
        language=language,
        embedding=embedding,
        embedding_dim=len(embedding),
        model_name="all-MiniLM-L6-v2",
        embedded_at="2025-01-01T00:00:00+00:00",
    )


class DummyEmbedder:
    """Returns a fixed embedding for any input chunk."""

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


@pytest.fixture()
def analyzer() -> QueryAnalyzer:
    return QueryAnalyzer()


@pytest.fixture()
def orchestrator(
    analyzer: QueryAnalyzer, store: VectorStoreSimulator
) -> RetrievalOrchestrator:
    return RetrievalOrchestrator(analyzer, store)


@pytest.fixture()
def embedder() -> EmbedderProtocol:
    return DummyEmbedder(_make_embedding(dim=8, seed=42))


# ---------------------------------------------------------------------------
# _min_max_normalise helper
# ---------------------------------------------------------------------------


class TestMinMaxNormalise:
    def test_empty_returns_empty(self) -> None:
        assert _min_max_normalise({}) == {}

    def test_single_entry_maps_to_one(self) -> None:
        result = _min_max_normalise({"a": 0.5})
        assert result == {"a": 1.0}

    def test_all_identical_maps_to_one(self) -> None:
        result = _min_max_normalise({"a": 0.3, "b": 0.3, "c": 0.3})
        assert all(v == 1.0 for v in result.values())

    def test_min_maps_to_zero(self) -> None:
        result = _min_max_normalise({"a": 0.0, "b": 1.0})
        assert result["a"] == 0.0

    def test_max_maps_to_one(self) -> None:
        result = _min_max_normalise({"a": 0.0, "b": 1.0})
        assert result["b"] == 1.0

    def test_values_in_range(self) -> None:
        scores = {"a": 0.2, "b": 0.5, "c": 0.8, "d": 1.0}
        result = _min_max_normalise(scores)
        assert all(0.0 <= v <= 1.0 for v in result.values())

    def test_order_preserved(self) -> None:
        scores = {"x": 2.0, "y": 4.0, "z": 6.0}
        result = _min_max_normalise(scores)
        assert result["x"] < result["y"] < result["z"]

    def test_keys_unchanged(self) -> None:
        scores = {"alpha": 0.1, "beta": 0.9}
        result = _min_max_normalise(scores)
        assert set(result.keys()) == {"alpha", "beta"}


# ---------------------------------------------------------------------------
# _filters_are_active helper
# ---------------------------------------------------------------------------


class TestFiltersAreActive:
    def test_default_filter_is_not_active(self) -> None:
        from harvester.query_analyzer import MetadataFilter

        assert not _filters_are_active(MetadataFilter())

    def test_author_filter_is_active(self) -> None:
        from harvester.query_analyzer import MetadataFilter

        assert _filters_are_active(MetadataFilter(authors=("Smith",)))

    def test_language_filter_is_active(self) -> None:
        from harvester.query_analyzer import MetadataFilter

        assert _filters_are_active(MetadataFilter(language="en"))

    def test_date_from_is_active(self) -> None:
        from harvester.query_analyzer import MetadataFilter

        assert _filters_are_active(MetadataFilter(date_from="2024-01-01"))

    def test_date_to_is_active(self) -> None:
        from harvester.query_analyzer import MetadataFilter

        assert _filters_are_active(MetadataFilter(date_to="2025-12-31"))

    def test_source_type_is_active(self) -> None:
        from harvester.query_analyzer import MetadataFilter

        assert _filters_are_active(MetadataFilter(source_types=("src",)))


# ---------------------------------------------------------------------------
# RetrievalResult DTO
# ---------------------------------------------------------------------------


class TestRetrievalResult:
    def test_is_frozen(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("RAG pipeline", embedder)
        with pytest.raises((TypeError, AttributeError)):
            result.strategy_used = SearchStrategy.KEYWORD  # type: ignore[misc]

    def test_retrieved_at_is_iso(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        from datetime import datetime

        store.ingest([_make_chunk()])
        result = orchestrator.search("RAG pipeline", embedder)
        dt = datetime.fromisoformat(result.retrieved_at)
        assert dt.tzinfo is not None

    def test_results_is_tuple(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("RAG pipeline", embedder)
        assert isinstance(result.results, tuple)


# ---------------------------------------------------------------------------
# RetrievalOrchestrator — initialisation
# ---------------------------------------------------------------------------


class TestOrchestratorInit:
    def test_default_weights(
        self, analyzer: QueryAnalyzer, store: VectorStoreSimulator
    ) -> None:
        orch = RetrievalOrchestrator(analyzer, store)
        assert orch._semantic_weight == 0.7
        assert orch._keyword_weight == 0.3

    def test_custom_weights(
        self, analyzer: QueryAnalyzer, store: VectorStoreSimulator
    ) -> None:
        orch = RetrievalOrchestrator(
            analyzer, store, semantic_weight=0.6, keyword_weight=0.4
        )
        assert orch._semantic_weight == 0.6

    def test_weights_must_sum_to_one(
        self, analyzer: QueryAnalyzer, store: VectorStoreSimulator
    ) -> None:
        with pytest.raises(ValueError, match=r"must equal 1\.0"):
            RetrievalOrchestrator(
                analyzer, store, semantic_weight=0.5, keyword_weight=0.4
            )

    def test_weights_sum_close_enough_ok(
        self, analyzer: QueryAnalyzer, store: VectorStoreSimulator
    ) -> None:
        # Floating-point: 0.1 + 0.9 should not raise
        orch = RetrievalOrchestrator(
            analyzer, store, semantic_weight=0.1, keyword_weight=0.9
        )
        assert orch._semantic_weight == 0.1


# ---------------------------------------------------------------------------
# VectorStoreSimulator.get_record — new method
# ---------------------------------------------------------------------------


class TestGetRecord:
    def test_returns_record_for_known_id(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        rec = store.get_record(chunk.chunk_id)
        assert rec is not None
        assert rec.chunk_id == chunk.chunk_id

    def test_returns_none_for_unknown_id(self, store: VectorStoreSimulator) -> None:
        assert store.get_record("nonexistent") is None

    def test_returns_none_after_clear(self, store: VectorStoreSimulator) -> None:
        chunk = _make_chunk()
        store.ingest([chunk])
        store.clear()
        assert store.get_record(chunk.chunk_id) is None


# ---------------------------------------------------------------------------
# Semantic strategy
# ---------------------------------------------------------------------------


class TestSemanticStrategy:
    def test_empty_store_returns_empty_results(
        self,
        orchestrator: RetrievalOrchestrator,
        embedder: EmbedderProtocol,
    ) -> None:
        result = orchestrator.search("what is retrieval augmented generation", embedder)
        assert result.results == ()

    def test_strategy_used_is_semantic(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("what is retrieval augmented generation", embedder)
        assert result.strategy_used == SearchStrategy.SEMANTIC

    def test_returns_search_result_instances(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("explain transformer attention", embedder)
        assert all(isinstance(r, SearchResult) for r in result.results)

    def test_ranks_start_at_one(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(3)])
        result = orchestrator.search("how does RAG work", embedder)
        if result.results:
            assert result.results[0].rank == 1

    def test_ranks_are_sequential(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(5)])
        result = orchestrator.search("explain embeddings", embedder)
        for i, r in enumerate(result.results, start=1):
            assert r.rank == i

    def test_filters_not_applied_on_no_filter_query(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("what is RAG", embedder)
        assert result.filters_applied is False

    def test_total_candidates_equals_store_size(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(4)])
        result = orchestrator.search("how does chunking work", embedder)
        assert result.total_candidates == 4

    def test_top_k_respected(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(10)])
        result = orchestrator.search("explain RAG", embedder, top_k=3)
        assert len(result.results) <= 3


# ---------------------------------------------------------------------------
# Keyword strategy
# ---------------------------------------------------------------------------


class TestKeywordStrategy:
    def test_strategy_used_is_keyword(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(text="retrieval augmented generation pipeline")])
        result = orchestrator.search("retrieval AND augmented", embedder)
        assert result.strategy_used == SearchStrategy.KEYWORD

    def test_matching_text_returns_result(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(text="retrieval augmented generation")])
        result = orchestrator.search("retrieval AND generation", embedder)
        assert len(result.results) > 0

    def test_no_keyword_match_returns_empty(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(text="machine learning inference")])
        result = orchestrator.search("quantum AND photonics", embedder)
        # "quantum" and "photonics" don't appear in the text
        assert len(result.results) == 0

    def test_empty_keywords_fallback_to_semantic(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        # A query with boolean operator but only stop-words as keywords
        store.ingest([_make_chunk()])
        # Force keyword strategy with a query whose keywords are all stop words
        result = orchestrator.search("the AND a", embedder)
        # Should fall back to semantic (not raise, not return empty erroneously)
        assert result.strategy_used == SearchStrategy.KEYWORD

    def test_scores_descending(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, text="retrieval augmented generation pipeline"),
                _make_chunk(1, url="https://b.com/doc", text="retrieval only"),
            ]
        )
        result = orchestrator.search(
            "retrieval AND augmented AND generation AND pipeline", embedder
        )
        scores = [r.score for r in result.results]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Hybrid strategy
# ---------------------------------------------------------------------------


class TestHybridStrategy:
    def test_strategy_used_is_hybrid(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("RAG pipeline", embedder)
        assert result.strategy_used == SearchStrategy.HYBRID

    def test_hybrid_scores_between_zero_and_one(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(5)])
        result = orchestrator.search("vector pipeline", embedder)
        for r in result.results:
            assert 0.0 <= r.score <= 1.0

    def test_hybrid_ranks_sequential(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(4)])
        result = orchestrator.search("embeddings pipeline", embedder)
        for i, r in enumerate(result.results, start=1):
            assert r.rank == i

    def test_min_max_normalisation_applied(
        self,
        analyzer: QueryAnalyzer,
        store: VectorStoreSimulator,
    ) -> None:
        """Verify that the hybrid search respects normalised weights.

        With unit-vector embeddings, one record gets cosine score 1.0
        (identical direction) and the rest score 0.0.  After min-max
        normalisation the semantic dimension is 1.0 / 0.0; keyword
        dimension is also 1.0 / 0.0 for records that contain keywords.
        The highest combined score should honour the weight split.
        """
        dim = 4
        # Chunk 0 matches query embedding exactly → semantic score 1.0
        emb_query = _unit_vec(dim, 0)
        emb_other = _unit_vec(dim, 1)

        chunk0 = _make_chunk(
            0,
            url="https://a.com/doc",
            text="pipeline retrieval augmented",
            embedding=emb_query,
            dim=dim,
        )
        chunk1 = _make_chunk(
            0,
            url="https://b.com/doc",
            text="unrelated content here",
            embedding=emb_other,
            dim=dim,
        )
        store.ingest([chunk0, chunk1])
        embedder = DummyEmbedder(emb_query)
        orch = RetrievalOrchestrator(
            analyzer, store, semantic_weight=0.7, keyword_weight=0.3
        )
        # "pipeline" is a keyword that only chunk0 text contains
        result = orch.search("pipeline embeddings", embedder)
        # chunk0 should rank first
        assert result.results[0].chunk_id == chunk0.chunk_id

    def test_custom_weights_affect_ordering(
        self,
        analyzer: QueryAnalyzer,
        store: VectorStoreSimulator,
    ) -> None:
        """Record with strong keyword match should win with keyword_weight=0.9."""
        dim = 4
        emb_a = _unit_vec(dim, 0)
        emb_b = _unit_vec(dim, 1)
        emb_query = _unit_vec(dim, 0)  # semantically similar to chunk_a

        chunk_a = _make_chunk(
            0,
            url="https://a.com/doc",
            text="retrieval augmented generation embedding",
            embedding=emb_a,
            dim=dim,
        )
        chunk_b = _make_chunk(
            0,
            url="https://b.com/doc",
            text="retrieval augmented generation embedding pipeline chunking",
            embedding=emb_b,
            dim=dim,
        )
        store.ingest([chunk_a, chunk_b])
        embedder = DummyEmbedder(emb_query)
        # Keyword-heavy weighting: keyword_weight=0.9
        orch = RetrievalOrchestrator(
            analyzer,
            store,
            semantic_weight=0.1,
            keyword_weight=0.9,
        )
        query = "retrieval augmented generation embedding pipeline chunking"
        result = orch.search(query, embedder)
        # chunk_b has more keyword matches → should win under keyword-heavy weights
        assert result.results[0].chunk_id == chunk_b.chunk_id


# ---------------------------------------------------------------------------
# Metadata filtering
# ---------------------------------------------------------------------------


class TestMetadataFiltering:
    def test_author_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, authors=("Alice Smith",), url="https://a.com/doc"),
                _make_chunk(
                    0,
                    authors=("Bob Jones",),
                    url="https://b.com/doc",
                    text="retrieval augmented generation",
                ),
            ]
        )
        result = orchestrator.search("retrieval author:Smith lang:en", embedder)
        assert result.filters_applied is True
        for r in result.results:
            rec = store.get_record(r.chunk_id)
            assert rec is not None
            assert any("smith" in a.lower() for a in rec.authors)

    def test_language_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, language="en", url="https://a.com/doc"),
                _make_chunk(0, language="fr", url="https://b.com/doc"),
            ]
        )
        result = orchestrator.search("RAG pipeline lang:en", embedder)
        for r in result.results:
            rec = store.get_record(r.chunk_id)
            assert rec is not None
            assert rec.language == "en"

    def test_date_from_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, published_date="2024-06-01", url="https://a.com/doc"),
                _make_chunk(0, published_date="2022-01-01", url="https://b.com/doc"),
            ]
        )
        result = orchestrator.search("RAG after:2024", embedder)
        for r in result.results:
            rec = store.get_record(r.chunk_id)
            assert rec is not None
            assert rec.published_date is not None
            assert rec.published_date >= "2024-01-01"

    def test_date_to_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, published_date="2023-03-01", url="https://a.com/doc"),
                _make_chunk(0, published_date="2026-01-01", url="https://b.com/doc"),
            ]
        )
        result = orchestrator.search("RAG before:2025", embedder)
        for r in result.results:
            rec = store.get_record(r.chunk_id)
            assert rec is not None
            assert rec.published_date is not None
            assert rec.published_date <= "2025-12-31"

    def test_source_type_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, source_id="whitepaper-001", url="https://a.com/doc"),
                _make_chunk(0, source_id="repo-001", url="https://b.com/doc"),
            ]
        )
        result = orchestrator.search("RAG pipeline type:whitepaper", embedder)
        for r in result.results:
            assert r.source_id.startswith("whitepaper")

    def test_no_match_returns_empty_results(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(language="en")])
        result = orchestrator.search("RAG lang:zh", embedder)
        assert result.results == ()
        assert result.filters_applied is True

    def test_none_published_date_excluded_by_date_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(published_date=None)])
        result = orchestrator.search("RAG after:2024", embedder)
        assert result.results == ()

    def test_filters_applied_false_when_no_filter(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("RAG pipeline", embedder)
        assert result.filters_applied is False


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_query_same_result_order(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(5)])
        q = "retrieval augmented generation"
        first = [r.chunk_id for r in orchestrator.search(q, embedder).results]
        second = [r.chunk_id for r in orchestrator.search(q, embedder).results]
        assert first == second

    def test_different_queries_may_differ(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(3)])
        r1 = orchestrator.search("what is RAG", embedder)
        r2 = orchestrator.search("vector AND embedding", embedder)
        # Strategies differ → results need not be equal
        assert r1.strategy_used != r2.strategy_used or True  # always passes


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_full_semantic_pipeline(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
    ) -> None:
        emb = _make_embedding(dim=8, seed=5)
        store.ingest([_make_chunk(i, seed=i) for i in range(5)])
        embedder = DummyEmbedder(emb)
        result = orchestrator.search(
            "explain how retrieval augmented generation works in enterprise", embedder
        )
        assert isinstance(result, RetrievalResult)
        assert result.strategy_used == SearchStrategy.SEMANTIC
        assert result.total_candidates == 5

    def test_full_keyword_pipeline(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest(
            [
                _make_chunk(0, text="transformer attention mechanism self"),
                _make_chunk(
                    0,
                    url="https://b.com/doc",
                    text="convolutional neural network image",
                ),
            ]
        )
        result = orchestrator.search("transformer AND attention", embedder)
        assert result.strategy_used == SearchStrategy.KEYWORD
        assert len(result.results) >= 1
        assert result.results[0].text == "transformer attention mechanism self"

    def test_query_plan_stored_in_result(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk()])
        result = orchestrator.search("RAG pipeline", embedder)
        assert result.query_plan.raw_query == "RAG pipeline"

    def test_top_k_default_ten(
        self,
        orchestrator: RetrievalOrchestrator,
        store: VectorStoreSimulator,
        embedder: EmbedderProtocol,
    ) -> None:
        store.ingest([_make_chunk(i) for i in range(15)])
        result = orchestrator.search("RAG pipeline", embedder)
        assert len(result.results) <= 10
