"""Unit tests for harvester.run_assessment.

All tests are synchronous with no live network calls.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from harvester.run_assessment import (
    _EMBEDDING_DIM,
    _QUERY_MATRIX,
    _query_embedding,
    _seed_chunks,
    _unit_normalise,
    run_assessment,
)

# ---------------------------------------------------------------------------
# Seed dataset tests
# ---------------------------------------------------------------------------


class TestSeedChunks:
    def test_count_is_fifty(self) -> None:
        assert len(_seed_chunks()) == 50

    def test_all_chunk_ids_unique(self) -> None:
        chunks = _seed_chunks()
        ids = [c.chunk_id for c in chunks]
        assert len(set(ids)) == 50

    def test_embedding_dim_correct(self) -> None:
        for chunk in _seed_chunks():
            assert chunk.embedding_dim == _EMBEDDING_DIM
            assert len(chunk.embedding) == _EMBEDDING_DIM

    def test_embeddings_unit_normalised(self) -> None:
        for chunk in _seed_chunks():
            vec = np.array(chunk.embedding)
            norm = float(np.linalg.norm(vec))
            assert abs(norm - 1.0) < 1e-6, f"chunk {chunk.chunk_id} not unit-normalised"

    def test_all_have_published_date(self) -> None:
        for chunk in _seed_chunks():
            assert chunk.published_date is not None

    def test_source_groups_five(self) -> None:
        prefixes = {c.source_id.split("-")[0] for c in _seed_chunks()}
        assert prefixes == {"arxiv", "blog", "docs", "news", "research"}

    def test_ten_chunks_per_group(self) -> None:
        from collections import Counter

        counts = Counter(c.source_id.split("-")[0] for c in _seed_chunks())
        for group, cnt in counts.items():
            assert cnt == 10, f"{group} has {cnt} chunks, expected 10"

    def test_languages_include_multilingual(self) -> None:
        langs = {c.language for c in _seed_chunks()}
        assert "en" in langs
        assert "fr" in langs
        assert "de" in langs
        assert "es" in langs
        assert "zh" in langs

    def test_model_name_consistent(self) -> None:
        for chunk in _seed_chunks():
            assert chunk.model_name == "stub-minilm-16d"

    def test_deterministic_across_calls(self) -> None:
        a = _seed_chunks()
        b = _seed_chunks()
        assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
        assert [c.embedding for c in a] == [c.embedding for c in b]


# ---------------------------------------------------------------------------
# Query matrix tests
# ---------------------------------------------------------------------------


class TestQueryMatrix:
    def test_count_is_twenty(self) -> None:
        assert len(_QUERY_MATRIX) == 20

    def test_labels_unique(self) -> None:
        labels = [str(q["label"]) for q in _QUERY_MATRIX]
        assert len(set(labels)) == 20

    def test_all_have_required_keys(self) -> None:
        required = {"label", "raw_query", "top_k", "expected_strategy"}
        for q in _QUERY_MATRIX:
            assert required.issubset(q.keys()), f"Missing keys in {q}"

    def test_top_k_positive(self) -> None:
        for q in _QUERY_MATRIX:
            assert int(q["top_k"]) > 0  # type: ignore[arg-type]

    def test_strategies_all_three_present(self) -> None:
        from harvester.query_analyzer import SearchStrategy

        strategies = {q["expected_strategy"] for q in _QUERY_MATRIX}
        assert SearchStrategy.SEMANTIC in strategies
        assert SearchStrategy.KEYWORD in strategies
        assert SearchStrategy.HYBRID in strategies


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


class TestQueryEmbedding:
    def test_returns_correct_dim(self) -> None:
        emb = _query_embedding("test query")
        assert len(emb) == _EMBEDDING_DIM

    def test_unit_normalised(self) -> None:
        emb = _query_embedding("some query string")
        norm = float(np.linalg.norm(np.array(emb)))
        assert abs(norm - 1.0) < 1e-6

    def test_deterministic(self) -> None:
        assert _query_embedding("hello") == _query_embedding("hello")

    def test_different_queries_differ(self) -> None:
        assert _query_embedding("query one") != _query_embedding("query two")


class TestUnitNormalise:
    def test_normalises_vector(self) -> None:
        v = np.array([3.0, 4.0])
        result = _unit_normalise(v)
        norm = float(np.linalg.norm(np.array(result)))
        assert abs(norm - 1.0) < 1e-6

    def test_zero_vector_safe(self) -> None:
        v = np.zeros(4)
        result = _unit_normalise(v)
        assert result[0] == 1.0
        assert all(result[i] == 0.0 for i in range(1, 4))


# ---------------------------------------------------------------------------
# run_assessment integration tests
# ---------------------------------------------------------------------------


class TestRunAssessment:
    def test_returns_dict(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert isinstance(result, dict)

    def test_blueprint_file_written(self, tmp_path: Path) -> None:
        out = tmp_path / "bp.json"
        run_assessment(out)
        assert out.exists()

    def test_blueprint_valid_json(self, tmp_path: Path) -> None:
        out = tmp_path / "bp.json"
        run_assessment(out)
        data = json.loads(out.read_text())
        assert isinstance(data, dict)

    def test_schema_version(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert result["schema_version"] == "1.0"

    def test_pipeline_section_present(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        pipeline = result["pipeline"]
        assert "vector_store" in pipeline  # type: ignore[operator]
        assert "orchestrator" in pipeline  # type: ignore[operator]
        assert "generator" in pipeline  # type: ignore[operator]

    def test_pipeline_records_ingested(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert result["pipeline"]["vector_store"]["records_ingested"] >= 50  # type: ignore[index]

    def test_dataset_total_chunks(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert result["dataset"]["total_chunks"] == 50  # type: ignore[index]

    def test_dataset_source_groups_keys(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        groups = result["dataset"]["source_groups"]  # type: ignore[index]
        assert set(groups.keys()) == {"arxiv", "blog", "docs", "news", "research"}

    def test_dataset_source_groups_sum(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        groups = result["dataset"]["source_groups"]  # type: ignore[index]
        assert sum(groups.values()) == 50

    def test_query_results_count(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert len(result["query_results"]) == 20  # type: ignore[arg-type]

    def test_aggregate_total_queries(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert result["aggregate_metrics"]["total_queries"] == 20  # type: ignore[index]

    def test_aggregate_strategy_distribution_sums_to_20(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        dist = result["aggregate_metrics"]["strategy_distribution"]  # type: ignore[index]
        assert sum(dist.values()) == 20

    def test_aggregate_strategy_accuracy_in_range(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        acc = result["aggregate_metrics"]["strategy_accuracy"]  # type: ignore[index]
        assert 0.0 <= float(acc) <= 1.0

    def test_aggregate_total_tokens_positive(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        assert int(result["aggregate_metrics"]["total_tokens"]) > 0  # type: ignore[index]

    def test_architecture_spec_keys(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        spec = result["architecture_spec"]  # type: ignore[index]
        expected_keys = {
            "retrieval_pattern",
            "chunking_strategy",
            "embedding_model",
            "search_strategies",
            "normalisation",
            "metadata_filtering",
            "generation",
            "citation_tracking",
        }
        assert expected_keys.issubset(set(spec.keys()))  # type: ignore[union-attr]

    def test_idempotent_overwrite(self, tmp_path: Path) -> None:
        out = tmp_path / "bp.json"
        run_assessment(out)
        r1 = json.loads(out.read_text())
        run_assessment(out)
        r2 = json.loads(out.read_text())
        assert r1["dataset"] == r2["dataset"]
        t1 = r1["aggregate_metrics"]["total_tokens"]
        t2 = r2["aggregate_metrics"]["total_tokens"]
        assert t1 == t2

    def test_per_query_result_has_required_keys(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        required = {
            "label",
            "raw_query",
            "top_k",
            "expected_strategy",
            "actual_strategy",
            "strategy_match",
            "filters_applied",
            "results_returned",
            "top1_score",
            "token_usage",
            "citation_count",
        }
        for qr in result["query_results"]:  # type: ignore[union-attr]
            assert required.issubset(set(qr.keys()))

    def test_token_usage_totals_consistent(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        for qr in result["query_results"]:  # type: ignore[union-attr]
            tu = qr["token_usage"]
            assert tu["total_tokens"] == tu["prompt_tokens"] + tu["completion_tokens"]

    def test_semantic_queries_return_results(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        stopwords_label = "sem_06_stopwords_fallback"
        for qr in result["query_results"]:  # type: ignore[union-attr]
            is_semantic = qr["expected_strategy"] == "semantic"
            if is_semantic and qr["label"] != stopwords_label:
                msg = f"{qr['label']} returned 0 results"
                assert int(qr["results_returned"]) >= 1, msg

    def test_date_range_in_dataset(self, tmp_path: Path) -> None:
        result = run_assessment(tmp_path / "bp.json")
        dr = result["dataset"]["date_range"]  # type: ignore[index]
        assert dr["earliest"] is not None
        assert dr["latest"] is not None
        assert dr["earliest"] <= dr["latest"]
