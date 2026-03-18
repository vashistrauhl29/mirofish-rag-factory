"""Unit tests for harvester.query_analyzer.

All tests are synchronous, pure-stdlib, and require no network access.
"""

from __future__ import annotations

import pytest

from harvester.query_analyzer import (
    MetadataFilter,
    QueryAnalyzer,
    SearchStrategy,
    _stop_words_for,
)

# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def analyzer() -> QueryAnalyzer:
    return QueryAnalyzer()


# ---------------------------------------------------------------------------
# SearchStrategy enum
# ---------------------------------------------------------------------------


class TestSearchStrategy:
    def test_values(self) -> None:
        assert SearchStrategy.SEMANTIC.value == "semantic"
        assert SearchStrategy.KEYWORD.value == "keyword"
        assert SearchStrategy.HYBRID.value == "hybrid"

    def test_str_repr(self) -> None:
        assert str(SearchStrategy.SEMANTIC) == "semantic"
        assert str(SearchStrategy.KEYWORD) == "keyword"
        assert str(SearchStrategy.HYBRID) == "hybrid"

    def test_membership(self) -> None:
        strategies = {s.value for s in SearchStrategy}
        assert strategies == {"semantic", "keyword", "hybrid"}


# ---------------------------------------------------------------------------
# MetadataFilter DTO
# ---------------------------------------------------------------------------


class TestMetadataFilter:
    def test_defaults(self) -> None:
        f = MetadataFilter()
        assert f.authors == ()
        assert f.date_from is None
        assert f.date_to is None
        assert f.language is None
        assert f.source_types == ()

    def test_all_fields(self) -> None:
        f = MetadataFilter(
            authors=("Vaswani",),
            date_from="2024-01-01",
            date_to="2025-12-31",
            language="en",
            source_types=("whitepaper",),
        )
        assert f.authors == ("Vaswani",)
        assert f.date_from == "2024-01-01"
        assert f.date_to == "2025-12-31"
        assert f.language == "en"
        assert f.source_types == ("whitepaper",)

    def test_is_frozen(self) -> None:
        f = MetadataFilter()
        with pytest.raises((TypeError, AttributeError)):
            f.language = "fr"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# QueryPlan DTO
# ---------------------------------------------------------------------------


class TestQueryPlan:
    def test_is_frozen(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("what is RAG?")
        with pytest.raises((TypeError, AttributeError)):
            plan.strategy = SearchStrategy.KEYWORD  # type: ignore[misc]

    def test_analyzed_at_is_iso(self, analyzer: QueryAnalyzer) -> None:
        from datetime import datetime

        plan = analyzer.analyze("RAG pipelines")
        dt = datetime.fromisoformat(plan.analyzed_at)
        assert dt.tzinfo is not None

    def test_raw_query_preserved(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("  RAG AND embeddings  ")
        assert plan.raw_query == "  RAG AND embeddings  "

    def test_keywords_is_tuple(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG pipelines")
        assert isinstance(plan.keywords, tuple)

    def test_filters_is_metadata_filter(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG pipelines")
        assert isinstance(plan.filters, MetadataFilter)

    def test_strategy_is_search_strategy(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG pipelines")
        assert isinstance(plan.strategy, SearchStrategy)


# ---------------------------------------------------------------------------
# Routing — KEYWORD signals
# ---------------------------------------------------------------------------


class TestRoutingKeyword:
    def test_and_operator(self, analyzer: QueryAnalyzer) -> None:
        assert analyzer.analyze("RAG AND embeddings").strategy == SearchStrategy.KEYWORD

    def test_or_operator(self, analyzer: QueryAnalyzer) -> None:
        assert analyzer.analyze("vector OR sparse").strategy == SearchStrategy.KEYWORD

    def test_not_operator(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG NOT hallucination")
        assert plan.strategy == SearchStrategy.KEYWORD

    def test_quoted_phrase(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze('"retrieval augmented generation"')
        assert plan.strategy == SearchStrategy.KEYWORD

    def test_field_specifier(self, analyzer: QueryAnalyzer) -> None:
        assert analyzer.analyze("title:attention").strategy == SearchStrategy.KEYWORD

    def test_wildcard_suffix(self, analyzer: QueryAnalyzer) -> None:
        assert analyzer.analyze("embed*").strategy == SearchStrategy.KEYWORD

    def test_lowercase_and_is_not_keyword_operator(
        self, analyzer: QueryAnalyzer
    ) -> None:
        # Lowercase "and" is a natural-language connector, not a Boolean operator.
        # Boolean operators must be uppercase (AND/OR/NOT) per IR convention.
        assert analyzer.analyze("rag and embeddings").strategy == SearchStrategy.HYBRID

    def test_lowercase_or_is_not_keyword_operator(
        self, analyzer: QueryAnalyzer
    ) -> None:
        # Same rationale: lowercase "or" → HYBRID, not KEYWORD.
        assert analyzer.analyze("vector or sparse").strategy == SearchStrategy.HYBRID


# ---------------------------------------------------------------------------
# Routing — SEMANTIC signals
# ---------------------------------------------------------------------------


class TestRoutingSemantic:
    def test_what_question(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("what is retrieval augmented generation")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_how_question(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("how does vector search work")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_why_question(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("why do RAG systems hallucinate")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_explain(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("explain the attention mechanism")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_describe(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("describe agentic enterprise connectors")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_compare(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("compare sparse and dense retrieval")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_summarize(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("summarize the paper on MoE architectures")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_summarise_british(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("summarise the findings")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_list(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("list all autonomous agent frameworks")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_define(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("define chunking strategy in RAG")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_long_natural_language(self, analyzer: QueryAnalyzer) -> None:
        # > 10 tokens, no operators
        query = (
            "the role of context window size in large"
            " language model inference performance"
        )
        assert analyzer.analyze(query).strategy == SearchStrategy.SEMANTIC

    def test_when_question(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("when was the transformer architecture introduced")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_where_question(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("where are embeddings stored in a typical RAG pipeline")
        assert plan.strategy == SearchStrategy.SEMANTIC

    def test_who_question(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("who invented the attention mechanism")
        assert plan.strategy == SearchStrategy.SEMANTIC


# ---------------------------------------------------------------------------
# Routing — HYBRID (default / mixed)
# ---------------------------------------------------------------------------


class TestRoutingHybrid:
    def test_no_signals_short_query(self, analyzer: QueryAnalyzer) -> None:
        # Short, no operators, no question word
        assert analyzer.analyze("RAG pipeline").strategy == SearchStrategy.HYBRID

    def test_empty_string(self, analyzer: QueryAnalyzer) -> None:
        assert analyzer.analyze("").strategy == SearchStrategy.HYBRID

    def test_whitespace_only(self, analyzer: QueryAnalyzer) -> None:
        assert analyzer.analyze("   ").strategy == SearchStrategy.HYBRID

    def test_keyword_and_semantic_signals(self, analyzer: QueryAnalyzer) -> None:
        # "what" (semantic) + AND operator (keyword) → HYBRID
        assert (
            analyzer.analyze("what is RAG AND how does it work").strategy
            == SearchStrategy.HYBRID
        )

    def test_quoted_phrase_with_question(self, analyzer: QueryAnalyzer) -> None:
        assert (
            analyzer.analyze('explain "retrieval augmented generation"').strategy
            == SearchStrategy.HYBRID
        )

    def test_medium_length_no_signals(self, analyzer: QueryAnalyzer) -> None:
        # 5 words, no operators, no question word → HYBRID
        plan = analyzer.analyze("vector search RAG pipeline")
        assert plan.strategy == SearchStrategy.HYBRID


# ---------------------------------------------------------------------------
# Routing — determinism
# ---------------------------------------------------------------------------


class TestRoutingDeterminism:
    def test_same_input_same_strategy(self, analyzer: QueryAnalyzer) -> None:
        query = "how does RAG work with dense retrieval"
        first = analyzer.analyze(query).strategy
        second = analyzer.analyze(query).strategy
        assert first == second

    def test_same_input_same_keywords(self, analyzer: QueryAnalyzer) -> None:
        query = "RAG pipeline embeddings author:Smith"
        first = analyzer.analyze(query).keywords
        second = analyzer.analyze(query).keywords
        assert first == second

    def test_same_input_same_filters(self, analyzer: QueryAnalyzer) -> None:
        query = "RAG after:2024 lang:en"
        first = analyzer.analyze(query).filters
        second = analyzer.analyze(query).filters
        assert first == second


# ---------------------------------------------------------------------------
# Filter extraction — authors
# ---------------------------------------------------------------------------


class TestFilterAuthor:
    def test_author_colon(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("author:Vaswani attention mechanism")
        assert "Vaswani" in plan.filters.authors

    def test_by_prefix(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers by Smith on RAG")
        assert "Smith" in plan.filters.authors

    def test_multiple_authors(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("author:Vaswani author:Shazeer transformers")
        assert "Vaswani" in plan.filters.authors
        assert "Shazeer" in plan.filters.authors

    def test_no_author(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG embeddings")
        assert plan.filters.authors == ()


# ---------------------------------------------------------------------------
# Filter extraction — dates
# ---------------------------------------------------------------------------


class TestFilterDate:
    def test_after_year(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG papers after:2024")
        assert plan.filters.date_from == "2024-01-01"

    def test_after_year_month(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers after:2024-06")
        assert plan.filters.date_from == "2024-06-01"

    def test_after_full_date(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers after:2024-06-15")
        assert plan.filters.date_from == "2024-06-15"

    def test_from_prefix(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("embeddings from:2023")
        assert plan.filters.date_from == "2023-01-01"

    def test_before_year(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers before:2026")
        assert plan.filters.date_to == "2026-12-31"

    def test_before_year_month(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers before:2025-06")
        assert plan.filters.date_to == "2025-06-30"

    def test_before_full_date(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers before:2025-03-15")
        assert plan.filters.date_to == "2025-03-15"

    def test_until_prefix(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG until:2025")
        assert plan.filters.date_to == "2025-12-31"

    def test_date_range_combined(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers after:2023 before:2025")
        assert plan.filters.date_from == "2023-01-01"
        assert plan.filters.date_to == "2025-12-31"

    def test_no_date(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG embeddings")
        assert plan.filters.date_from is None
        assert plan.filters.date_to is None


# ---------------------------------------------------------------------------
# Filter extraction — language
# ---------------------------------------------------------------------------


class TestFilterLanguage:
    def test_lang_code(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG lang:en")
        assert plan.filters.language == "en"

    def test_lang_full_name_english(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers language:english")
        assert plan.filters.language == "en"

    def test_lang_full_name_french(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("articles language:french")
        assert plan.filters.language == "fr"

    def test_lang_full_name_german(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers language:german")
        assert plan.filters.language == "de"

    def test_lang_full_name_spanish(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers language:spanish")
        assert plan.filters.language == "es"

    def test_lang_unknown_passthrough(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("papers lang:xx")
        assert plan.filters.language == "xx"

    def test_no_language(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG embeddings")
        assert plan.filters.language is None


# ---------------------------------------------------------------------------
# Filter extraction — source types
# ---------------------------------------------------------------------------


class TestFilterSourceType:
    def test_type_colon(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG type:whitepaper")
        assert "whitepaper" in plan.filters.source_types

    def test_source_colon(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("embeddings source:docs")
        assert "docs" in plan.filters.source_types

    def test_multiple_source_types(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG type:whitepaper type:repo")
        assert "whitepaper" in plan.filters.source_types
        assert "repo" in plan.filters.source_types

    def test_no_source_type(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG embeddings")
        assert plan.filters.source_types == ()

    def test_source_type_lowercased(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG type:Whitepaper")
        assert "whitepaper" in plan.filters.source_types


# ---------------------------------------------------------------------------
# Stop-word dictionaries
# ---------------------------------------------------------------------------


class TestStopWordsFor:
    def test_none_returns_english(self) -> None:
        assert _stop_words_for(None) is _stop_words_for("en")

    def test_en_returns_english(self) -> None:
        sw = _stop_words_for("en")
        assert "the" in sw
        assert "and" in sw

    def test_fr_returns_french(self) -> None:
        sw = _stop_words_for("fr")
        assert "le" in sw
        assert "est" in sw

    def test_de_returns_german(self) -> None:
        sw = _stop_words_for("de")
        assert "der" in sw
        assert "und" in sw

    def test_es_returns_spanish(self) -> None:
        sw = _stop_words_for("es")
        assert "el" in sw
        assert "las" in sw

    def test_unknown_code_falls_back_to_english(self) -> None:
        sw = _stop_words_for("xx")
        assert "the" in sw

    def test_uppercase_code_normalised(self) -> None:
        sw = _stop_words_for("EN")
        assert "the" in sw


# ---------------------------------------------------------------------------
# Keyword extraction — English (default)
# ---------------------------------------------------------------------------


class TestKeywordExtractionEnglish:
    def test_stop_words_removed(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("the role of RAG in enterprise")
        assert "the" not in plan.keywords
        assert "of" not in plan.keywords
        assert "in" not in plan.keywords

    def test_short_tokens_removed(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("ai ml rag pipelines")
        # "ai" and "ml" are < 3 chars; "rag" == 3 chars → included
        assert "ai" not in plan.keywords
        assert "ml" not in plan.keywords

    def test_keywords_deduplicated(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG rag RAG pipeline pipeline")
        kw_list = list(plan.keywords)
        assert kw_list.count("rag") == 1

    def test_order_of_first_occurrence(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("embeddings chunking retrieval")
        kws = list(plan.keywords)
        assert kws.index("embeddings") < kws.index("chunking")

    def test_filter_tokens_stripped_before_extraction(
        self, analyzer: QueryAnalyzer
    ) -> None:
        plan = analyzer.analyze("RAG author:Smith after:2024")
        assert "author" not in plan.keywords
        assert "smith" not in plan.keywords
        assert "after" not in plan.keywords

    def test_punctuation_stripped(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG, embeddings; retrieval.")
        assert "rag," not in plan.keywords
        assert "rag" in plan.keywords

    def test_empty_query_no_keywords(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("")
        assert plan.keywords == ()

    def test_only_stop_words(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("the and or but in on")
        assert plan.keywords == ()


# ---------------------------------------------------------------------------
# Keyword extraction — language-specific stop words
# ---------------------------------------------------------------------------


class TestKeywordExtractionLanguageSpecific:
    def test_french_stop_words_removed(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("le modèle de langue lang:fr")
        # "le" and "de" are French stop words
        assert "le" not in plan.keywords
        assert "de" not in plan.keywords
        # "modèle" and "langue" should be keywords
        assert "modèle" in plan.keywords
        assert "langue" in plan.keywords

    def test_german_stop_words_removed(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("der Transformer und die Aufmerksamkeit lang:de")
        assert "der" not in plan.keywords
        assert "und" not in plan.keywords
        assert "die" not in plan.keywords

    def test_spanish_stop_words_removed(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("el modelo de lenguaje lang:es")
        assert "el" not in plan.keywords
        assert "de" not in plan.keywords

    def test_unknown_language_falls_back_to_english(
        self, analyzer: QueryAnalyzer
    ) -> None:
        plan = analyzer.analyze("the role of RAG lang:xx")
        assert "the" not in plan.keywords
        assert "of" not in plan.keywords

    def test_language_name_resolves_to_code_for_stop_words(
        self, analyzer: QueryAnalyzer
    ) -> None:
        # "language:french" normalises to "fr"; French stop words should apply
        plan = analyzer.analyze("le réseau de neurones language:french")
        assert "le" not in plan.keywords
        assert "réseau" in plan.keywords

    def test_no_language_defaults_to_english_stop_words(
        self, analyzer: QueryAnalyzer
    ) -> None:
        plan = analyzer.analyze("the attention mechanism")
        assert "the" not in plan.keywords
        assert "attention" in plan.keywords


# ---------------------------------------------------------------------------
# QueryAnalyzer.analyze — integration
# ---------------------------------------------------------------------------


class TestQueryAnalyzerIntegration:
    def test_full_keyword_query(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze('author:Vaswani "attention is all you need" after:2017')
        assert plan.strategy == SearchStrategy.KEYWORD
        assert "Vaswani" in plan.filters.authors
        assert plan.filters.date_from == "2017-01-01"

    def test_full_semantic_query(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze(
            "explain how transformer models use positional encoding lang:en"
        )
        assert plan.strategy == SearchStrategy.SEMANTIC
        assert plan.filters.language == "en"
        assert "transformer" in plan.keywords

    def test_full_hybrid_query(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze('what is "mixture of experts" AND sparse routing')
        assert plan.strategy == SearchStrategy.HYBRID

    def test_normalized_query_lowercased(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze("RAG Pipelines AND Embeddings")
        assert plan.normalized_query == plan.normalized_query.lower()

    def test_normalized_query_strips_filter_tokens(
        self, analyzer: QueryAnalyzer
    ) -> None:
        plan = analyzer.analyze("RAG author:Smith lang:en")
        assert "author" not in plan.normalized_query
        assert "lang" not in plan.normalized_query

    def test_normalized_query_collapses_whitespace(
        self, analyzer: QueryAnalyzer
    ) -> None:
        plan = analyzer.analyze("RAG   embeddings   retrieval")
        assert "  " not in plan.normalized_query

    def test_all_filters_in_one_query(self, analyzer: QueryAnalyzer) -> None:
        plan = analyzer.analyze(
            "RAG author:Smith after:2023 before:2025 lang:en type:whitepaper"
        )
        assert "Smith" in plan.filters.authors
        assert plan.filters.date_from == "2023-01-01"
        assert plan.filters.date_to == "2025-12-31"
        assert plan.filters.language == "en"
        assert "whitepaper" in plan.filters.source_types

    def test_plan_raw_query_unmodified(self, analyzer: QueryAnalyzer) -> None:
        raw = "  RAG AND Embeddings  "
        plan = analyzer.analyze(raw)
        assert plan.raw_query == raw
