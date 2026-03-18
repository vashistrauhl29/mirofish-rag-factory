"""Unit tests for harvester.generation_simulator.

All tests are synchronous with no live network calls.
RetrievalResult and SearchResult objects are constructed manually.
"""

from __future__ import annotations

import hashlib

import pytest

from harvester.generation_simulator import (
    Citation,
    GenerationResult,
    GenerationSimulator,
    TokenUsage,
)
from harvester.query_analyzer import MetadataFilter, QueryPlan, SearchStrategy
from harvester.retrieval_orchestrator import RetrievalResult
from harvester.vector_store_simulator import SearchResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FIXED_AT = "2025-01-01T00:00:00+00:00"


def _make_search_result(
    rank: int = 1,
    *,
    chunk_id: str | None = None,
    source_id: str = "src-001",
    url: str = "https://example.com/doc",
    title: str = "Test Document",
    text: str = "Some retrieved text for testing.",
    score: float = 0.9,
) -> SearchResult:
    if chunk_id is None:
        chunk_id = hashlib.sha256(f"{url}:{rank}".encode()).hexdigest()
    return SearchResult(
        chunk_id=chunk_id,
        score=score,
        rank=rank,
        text=text,
        title=title,
        source_id=source_id,
        url=url,
    )


def _make_query_plan(
    raw_query: str = "What is RAG?",
    strategy: SearchStrategy = SearchStrategy.SEMANTIC,
    keywords: tuple[str, ...] = (),
) -> QueryPlan:
    return QueryPlan(
        raw_query=raw_query,
        normalized_query=raw_query.lower(),
        strategy=strategy,
        filters=MetadataFilter(),
        keywords=keywords,
        analyzed_at=_FIXED_AT,
    )


def _make_retrieval_result(
    results: tuple[SearchResult, ...] = (),
    strategy: SearchStrategy = SearchStrategy.SEMANTIC,
    raw_query: str = "What is RAG?",
) -> RetrievalResult:
    return RetrievalResult(
        query_plan=_make_query_plan(raw_query=raw_query, strategy=strategy),
        results=results,
        total_candidates=len(results),
        strategy_used=strategy,
        filters_applied=False,
        retrieved_at=_FIXED_AT,
    )


# ---------------------------------------------------------------------------
# Citation tests
# ---------------------------------------------------------------------------


class TestCitation:
    def test_fields_accessible(self) -> None:
        c = Citation(
            chunk_id="abc",
            source_id="src",
            url="https://x.com",
            title="T",
            rank=1,
            segment_start=0,
            segment_end=10,
        )
        assert c.chunk_id == "abc"
        assert c.source_id == "src"
        assert c.url == "https://x.com"
        assert c.title == "T"
        assert c.rank == 1
        assert c.segment_start == 0
        assert c.segment_end == 10

    def test_immutable(self) -> None:
        c = Citation(
            chunk_id="abc",
            source_id="src",
            url="https://x.com",
            title="T",
            rank=1,
            segment_start=0,
            segment_end=10,
        )
        with pytest.raises(Exception):  # noqa: B017
            c.rank = 99  # type: ignore[misc]

    def test_equality(self) -> None:
        c1 = Citation("a", "s", "u", "t", 1, 0, 5)
        c2 = Citation("a", "s", "u", "t", 1, 0, 5)
        assert c1 == c2

    def test_inequality(self) -> None:
        c1 = Citation("a", "s", "u", "t", 1, 0, 5)
        c2 = Citation("b", "s", "u", "t", 1, 0, 5)
        assert c1 != c2


# ---------------------------------------------------------------------------
# TokenUsage tests
# ---------------------------------------------------------------------------


class TestTokenUsage:
    def test_valid_construction(self) -> None:
        tu = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        assert tu.total_tokens == 15

    def test_post_init_raises_when_totals_mismatch(self) -> None:
        with pytest.raises(ValueError, match="total_tokens"):
            TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=20)

    def test_zero_completion(self) -> None:
        tu = TokenUsage(prompt_tokens=8, completion_tokens=0, total_tokens=8)
        assert tu.completion_tokens == 0

    def test_immutable(self) -> None:
        tu = TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)
        with pytest.raises(Exception):  # noqa: B017
            tu.total_tokens = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# GenerationResult tests
# ---------------------------------------------------------------------------


class TestGenerationResult:
    def _make(self) -> GenerationResult:
        return GenerationResult(
            query="q",
            synthesized_text="text",
            citations=(),
            token_usage=TokenUsage(1, 1, 2),
            model_name="m",
            retrieval_strategy="semantic",
            generated_at=_FIXED_AT,
        )

    def test_fields_accessible(self) -> None:
        gr = self._make()
        assert gr.query == "q"
        assert gr.synthesized_text == "text"
        assert gr.citations == ()
        assert gr.model_name == "m"

    def test_immutable(self) -> None:
        gr = self._make()
        with pytest.raises(Exception):  # noqa: B017
            gr.query = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# GenerationSimulator construction tests
# ---------------------------------------------------------------------------


class TestGenerationSimulatorInit:
    def test_default_construction(self) -> None:
        sim = GenerationSimulator()
        assert sim._model_name == "gpt-3.5-turbo"
        assert sim._max_tokens == 512

    def test_custom_params(self) -> None:
        sim = GenerationSimulator(max_tokens=256, model_name="custom-model")
        assert sim._max_tokens == 256
        assert sim._model_name == "custom-model"

    def test_raises_for_zero_max_tokens(self) -> None:
        with pytest.raises(ValueError, match="max_tokens"):
            GenerationSimulator(max_tokens=0)

    def test_raises_for_negative_max_tokens(self) -> None:
        with pytest.raises(ValueError, match="max_tokens"):
            GenerationSimulator(max_tokens=-1)

    def test_raises_for_empty_template(self) -> None:
        with pytest.raises(ValueError, match="template"):
            GenerationSimulator(template="")

    def test_raises_for_whitespace_template(self) -> None:
        with pytest.raises(ValueError, match="template"):
            GenerationSimulator(template="   \n  ")

    def test_raises_for_template_missing_query_placeholder(self) -> None:
        with pytest.raises(ValueError, match="\\{query\\}"):
            GenerationSimulator(template="No query placeholder here.")

    def test_custom_template_accepted(self) -> None:
        tmpl = "Q: {query}\n{context}"
        sim = GenerationSimulator(template=tmpl)
        assert sim._template == tmpl


# ---------------------------------------------------------------------------
# GenerationSimulator.generate tests — empty results
# ---------------------------------------------------------------------------


class TestGenerateEmpty:
    def test_empty_results_returns_generation_result(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(results=())
        result = sim.generate(rr)
        assert isinstance(result, GenerationResult)

    def test_empty_results_has_no_citations(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(results=())
        result = sim.generate(rr)
        assert result.citations == ()

    def test_empty_results_query_preserved(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(results=(), raw_query="my query")
        result = sim.generate(rr)
        assert result.query == "my query"

    def test_empty_results_synthesized_text_contains_query(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(results=(), raw_query="my query")
        result = sim.generate(rr)
        assert "my query" in result.synthesized_text

    def test_empty_results_token_usage_valid(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(results=())
        result = sim.generate(rr)
        tu = result.token_usage
        assert tu.total_tokens == tu.prompt_tokens + tu.completion_tokens


# ---------------------------------------------------------------------------
# GenerationSimulator.generate tests — single result
# ---------------------------------------------------------------------------


class TestGenerateSingleResult:
    def test_single_result_one_citation(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1, text="Dense vector search.")
        rr = _make_retrieval_result(results=(hit,))
        result = sim.generate(rr)
        assert len(result.citations) == 1

    def test_single_result_citation_chunk_id_matches(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1)
        rr = _make_retrieval_result(results=(hit,))
        result = sim.generate(rr)
        assert result.citations[0].chunk_id == hit.chunk_id

    def test_single_result_citation_offsets_in_text(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1, title="MyTitle", text="MyText")
        rr = _make_retrieval_result(results=(hit,))
        result = sim.generate(rr)
        cit = result.citations[0]
        segment = result.synthesized_text[cit.segment_start : cit.segment_end]
        assert "MyTitle" in segment
        assert "MyText" in segment

    def test_single_result_citation_rank(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1)
        rr = _make_retrieval_result(results=(hit,))
        result = sim.generate(rr)
        assert result.citations[0].rank == 1

    def test_single_result_segment_end_greater_than_start(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1)
        rr = _make_retrieval_result(results=(hit,))
        result = sim.generate(rr)
        cit = result.citations[0]
        assert cit.segment_end > cit.segment_start


# ---------------------------------------------------------------------------
# GenerationSimulator.generate tests — multiple results
# ---------------------------------------------------------------------------


class TestGenerateMultipleResults:
    def _two_hits(self) -> tuple[SearchResult, SearchResult]:
        h1 = _make_search_result(rank=1, title="Doc A", text="Alpha text.", score=0.9)
        h2 = _make_search_result(
            rank=2,
            chunk_id=hashlib.sha256(b"chunk2").hexdigest(),
            title="Doc B",
            text="Beta text.",
            score=0.8,
        )
        return h1, h2

    def test_multiple_results_citation_count(self) -> None:
        sim = GenerationSimulator()
        h1, h2 = self._two_hits()
        rr = _make_retrieval_result(results=(h1, h2))
        result = sim.generate(rr)
        assert len(result.citations) == 2

    def test_multiple_results_offsets_in_order(self) -> None:
        sim = GenerationSimulator()
        h1, h2 = self._two_hits()
        rr = _make_retrieval_result(results=(h1, h2))
        result = sim.generate(rr)
        c1, c2 = result.citations
        assert c1.segment_start < c2.segment_start

    def test_multiple_results_non_overlapping(self) -> None:
        sim = GenerationSimulator()
        h1, h2 = self._two_hits()
        rr = _make_retrieval_result(results=(h1, h2))
        result = sim.generate(rr)
        c1, c2 = result.citations
        assert c1.segment_end <= c2.segment_start

    def test_multiple_results_text_contains_titles(self) -> None:
        sim = GenerationSimulator()
        h1, h2 = self._two_hits()
        rr = _make_retrieval_result(results=(h1, h2))
        result = sim.generate(rr)
        assert "Doc A" in result.synthesized_text
        assert "Doc B" in result.synthesized_text


# ---------------------------------------------------------------------------
# Determinism tests
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_input_same_synthesized_text(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1)
        rr = _make_retrieval_result(results=(hit,))
        r1 = sim.generate(rr)
        r2 = sim.generate(rr)
        assert r1.synthesized_text == r2.synthesized_text

    def test_same_input_same_citations(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1)
        rr = _make_retrieval_result(results=(hit,))
        r1 = sim.generate(rr)
        r2 = sim.generate(rr)
        assert r1.citations == r2.citations

    def test_same_input_same_token_usage(self) -> None:
        sim = GenerationSimulator()
        hit = _make_search_result(rank=1)
        rr = _make_retrieval_result(results=(hit,))
        r1 = sim.generate(rr)
        r2 = sim.generate(rr)
        assert r1.token_usage == r2.token_usage

    def test_generated_at_may_differ(self) -> None:
        """generated_at is a live timestamp; the rest must be identical."""
        sim = GenerationSimulator()
        rr = _make_retrieval_result()
        r1 = sim.generate(rr)
        r2 = sim.generate(rr)
        assert r1.synthesized_text == r2.synthesized_text


# ---------------------------------------------------------------------------
# Token counting tests
# ---------------------------------------------------------------------------


class TestTokenCounting:
    def test_count_tokens_positive(self) -> None:
        sim = GenerationSimulator()
        assert sim._count_tokens("hello world") > 0

    def test_count_tokens_empty_string(self) -> None:
        sim = GenerationSimulator()
        assert sim._count_tokens("") == 0

    def test_count_tokens_longer_text_higher_count(self) -> None:
        sim = GenerationSimulator()
        short = sim._count_tokens("hi")
        long = sim._count_tokens("hi " * 100)
        assert long > short

    def test_token_usage_total_equals_sum(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(results=(_make_search_result(),))
        result = sim.generate(rr)
        tu = result.token_usage
        assert tu.total_tokens == tu.prompt_tokens + tu.completion_tokens


# ---------------------------------------------------------------------------
# Truncation tests
# ---------------------------------------------------------------------------


class TestTruncation:
    def _long_hit(self) -> SearchResult:
        long_text = "word " * 600
        return _make_search_result(rank=1, text=long_text)

    def test_truncated_text_ends_with_ellipsis(self) -> None:
        sim = GenerationSimulator(max_tokens=50)
        rr = _make_retrieval_result(results=(self._long_hit(),))
        result = sim.generate(rr)
        assert result.synthesized_text.endswith("...")

    def test_truncated_token_count_at_most_max(self) -> None:
        max_tok = 50
        sim = GenerationSimulator(max_tokens=max_tok)
        rr = _make_retrieval_result(results=(self._long_hit(),))
        result = sim.generate(rr)
        actual = sim._count_tokens(result.synthesized_text)
        assert actual <= max_tok

    def test_no_truncation_when_under_limit(self) -> None:
        sim = GenerationSimulator(max_tokens=512)
        hit = _make_search_result(rank=1, text="Short text.")
        rr = _make_retrieval_result(results=(hit,))
        result = sim.generate(rr)
        assert not result.synthesized_text.endswith("...")

    def test_truncated_citations_may_be_fewer(self) -> None:
        """When text is truncated, some citations may be dropped."""
        sim = GenerationSimulator(max_tokens=10)
        hits = tuple(
            _make_search_result(
                rank=i + 1,
                chunk_id=hashlib.sha256(f"chunk{i}".encode()).hexdigest(),
                text="word " * 200,
            )
            for i in range(5)
        )
        rr = _make_retrieval_result(results=hits)
        result = sim.generate(rr)
        assert len(result.citations) <= len(hits)


# ---------------------------------------------------------------------------
# Retrieval strategy field test
# ---------------------------------------------------------------------------


class TestRetrievalStrategyField:
    def test_semantic_strategy_string(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(strategy=SearchStrategy.SEMANTIC)
        result = sim.generate(rr)
        assert result.retrieval_strategy == str(SearchStrategy.SEMANTIC)

    def test_keyword_strategy_string(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(strategy=SearchStrategy.KEYWORD)
        result = sim.generate(rr)
        assert result.retrieval_strategy == str(SearchStrategy.KEYWORD)

    def test_hybrid_strategy_string(self) -> None:
        sim = GenerationSimulator()
        rr = _make_retrieval_result(strategy=SearchStrategy.HYBRID)
        result = sim.generate(rr)
        assert result.retrieval_strategy == str(SearchStrategy.HYBRID)


# ---------------------------------------------------------------------------
# Custom template tests
# ---------------------------------------------------------------------------


class TestCustomTemplate:
    def test_custom_template_used(self) -> None:
        tmpl = "Query: {query}\nContext: {context}"
        sim = GenerationSimulator(template=tmpl)
        rr = _make_retrieval_result(
            results=(_make_search_result(rank=1),), raw_query="hello"
        )
        result = sim.generate(rr)
        assert result.synthesized_text.startswith("Query: hello")

    def test_custom_template_without_context_placeholder(self) -> None:
        tmpl = "Q: {query}"
        sim = GenerationSimulator(template=tmpl)
        rr = _make_retrieval_result(raw_query="test")
        result = sim.generate(rr)
        assert "test" in result.synthesized_text

    def test_model_name_stored(self) -> None:
        sim = GenerationSimulator(model_name="my-model")
        rr = _make_retrieval_result()
        result = sim.generate(rr)
        assert result.model_name == "my-model"
