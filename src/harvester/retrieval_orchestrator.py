"""Retrieval orchestration layer for the MiroFish forecasting lab.

Wires together :class:`~harvester.query_analyzer.QueryAnalyzer` and
:class:`~harvester.vector_store_simulator.VectorStoreSimulator` into a single
``search`` call.  The orchestrator:

1. Analyses the raw query string into a :class:`~harvester.query_analyzer.QueryPlan`.
2. Executes the strategy specified in the plan
   (``SEMANTIC``, ``KEYWORD``, or ``HYBRID``).
3. Applies :class:`~harvester.query_analyzer.MetadataFilter` constraints as a
   post-search over-fetch filter.
4. Returns a :class:`RetrievalResult` DTO.

Strategy details
----------------
``SEMANTIC``
    Delegates to :meth:`VectorStoreSimulator.search_by_text
    <harvester.vector_store_simulator.VectorStoreSimulator.search_by_text>`.
    Scores are raw cosine similarities.

``KEYWORD``
    Scores each record by normalised keyword-overlap:
    ``|query_keywords ∩ record_tokens| / |query_keywords|``.
    Falls back to ``SEMANTIC`` when the query plan has no keywords.

``HYBRID``
    Runs both sub-searches independently (over-fetching before filtering).
    Applies **min-max normalisation** to each score list so both dimensions
    lie in ``[0, 1]``.  Combined score:
    ``semantic_weight * norm_semantic + keyword_weight * norm_keyword``.
    Records present in only one result set receive ``0.0`` for the absent
    dimension.

Exports
-------
RetrievalResult       : retrieval summary DTO
RetrievalOrchestrator : the orchestrator class
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from harvester.query_analyzer import MetadataFilter, QueryAnalyzer, SearchStrategy
from harvester.vector_store_simulator import SearchResult, VectorStoreSimulator

if TYPE_CHECKING:
    from harvester.embedders import EmbedderProtocol
    from harvester.query_analyzer import QueryPlan

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: Default over-fetch multiplier applied before metadata filtering.
_OVERFETCH_FACTOR: int = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


def _min_max_normalise(scores: dict[str, float]) -> dict[str, float]:
    """Apply min-max normalisation to *scores*, mapping values to ``[0, 1]``.

    If all values are identical (range == 0), every score is mapped to
    ``1.0`` so no information is lost when combining with another
    dimension.

    Parameters
    ----------
    scores:
        Mapping of ``chunk_id → raw_score``.

    Returns
    -------
    dict[str, float]
        Normalised scores with the same keys.
    """
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    rng = hi - lo
    if rng == 0.0:
        return dict.fromkeys(scores, 1.0)
    return {k: (v - lo) / rng for k, v in scores.items()}


def _filters_are_active(filters: MetadataFilter) -> bool:
    """Return ``True`` if *filters* contains at least one active constraint."""
    return bool(
        filters.authors
        or filters.date_from
        or filters.date_to
        or filters.language
        or filters.source_types
    )


# ---------------------------------------------------------------------------
# DTO
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RetrievalResult:
    """Immutable summary of a single retrieval operation.

    Fields
    ------
    query_plan       : the :class:`~harvester.query_analyzer.QueryPlan`
                       produced by the analyser
    results          : ranked :class:`~harvester.vector_store_simulator.SearchResult`
                       objects (rank 1 = most relevant)
    total_candidates : number of records in the store before filtering
    strategy_used    : the :class:`~harvester.query_analyzer.SearchStrategy`
                       that was executed
    filters_applied  : ``True`` when at least one
                       :class:`~harvester.query_analyzer.MetadataFilter`
                       field was non-empty
    retrieved_at     : ISO-8601 UTC timestamp of the retrieval call
    """

    query_plan: QueryPlan
    results: tuple[SearchResult, ...]
    total_candidates: int
    strategy_used: SearchStrategy
    filters_applied: bool
    retrieved_at: str


# ---------------------------------------------------------------------------
# RetrievalOrchestrator
# ---------------------------------------------------------------------------


class RetrievalOrchestrator:
    """Orchestrates query analysis, strategy dispatch, and metadata filtering.

    Parameters
    ----------
    analyzer:
        A :class:`~harvester.query_analyzer.QueryAnalyzer` instance.
    store:
        A :class:`~harvester.vector_store_simulator.VectorStoreSimulator`
        instance.
    semantic_weight:
        Weight applied to the semantic score component in hybrid search.
        Must satisfy ``semantic_weight + keyword_weight == 1.0``.
        Defaults to ``0.7``.
    keyword_weight:
        Weight applied to the keyword score component in hybrid search.
        Defaults to ``0.3``.
    overfetch_factor:
        Multiplier for ``top_k`` used before metadata filtering.  A
        larger value increases recall at the cost of extra computation.
        Defaults to :data:`_OVERFETCH_FACTOR` (20).

    Raises
    ------
    ValueError
        If ``abs(semantic_weight + keyword_weight - 1.0) > 1e-9``.
    """

    def __init__(
        self,
        analyzer: QueryAnalyzer,
        store: VectorStoreSimulator,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
        overfetch_factor: int = _OVERFETCH_FACTOR,
    ) -> None:
        if abs(semantic_weight + keyword_weight - 1.0) > 1e-9:
            raise ValueError(
                f"semantic_weight ({semantic_weight}) + keyword_weight "
                f"({keyword_weight}) must equal 1.0"
            )
        self._analyzer = analyzer
        self._store = store
        self._semantic_weight = semantic_weight
        self._keyword_weight = keyword_weight
        self._overfetch_factor = overfetch_factor

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        raw_query: str,
        embedder: EmbedderProtocol,
        top_k: int = 10,
    ) -> RetrievalResult:
        """Analyse *raw_query*, dispatch the appropriate strategy, and return results.

        Parameters
        ----------
        raw_query:
            The unprocessed query string from the MiroFish simulation layer.
        embedder:
            An :class:`~harvester.embedders.EmbedderProtocol` used when
            semantic embedding of the query is required.
        top_k:
            Maximum number of ranked results to return.

        Returns
        -------
        RetrievalResult
            Fully populated, immutable retrieval summary.
        """
        plan = self._analyzer.analyze(raw_query)
        total_candidates = len(self._store)
        overfetch_k = top_k * self._overfetch_factor

        if plan.strategy == SearchStrategy.SEMANTIC:
            raw_hits = self._semantic_search(plan, embedder, overfetch_k)
        elif plan.strategy == SearchStrategy.KEYWORD:
            if not plan.keywords:
                # Query has no extractable keywords (e.g. all stop words) →
                # fall back to semantic so the caller still gets results.
                raw_hits = self._semantic_search(plan, embedder, overfetch_k)
            else:
                raw_hits = self._keyword_search(plan.keywords, overfetch_k)
        else:
            raw_hits = self._hybrid_search(plan, embedder, overfetch_k)

        filtered = self._apply_filters(raw_hits, plan.filters)
        ranked = self._rerank(filtered[:top_k])

        return RetrievalResult(
            query_plan=plan,
            results=ranked,
            total_candidates=total_candidates,
            strategy_used=plan.strategy,
            filters_applied=_filters_are_active(plan.filters),
            retrieved_at=_now_iso(),
        )

    # ------------------------------------------------------------------
    # Private — strategy implementations
    # ------------------------------------------------------------------

    def _semantic_search(
        self,
        plan: QueryPlan,
        embedder: EmbedderProtocol,
        top_k: int,
    ) -> list[SearchResult]:
        """Run vector-similarity search and return up to *top_k* hits."""
        return self._store.search_by_text(plan.normalized_query, embedder, top_k=top_k)

    def _keyword_search(
        self,
        keywords: tuple[str, ...],
        top_k: int,
    ) -> list[SearchResult]:
        """Score every record in the store by keyword-overlap and return top_k.

        Score formula::

            score = |query_keywords ∩ record_tokens| / |query_keywords|

        Only records with ``score > 0`` are included.  Ties are broken by
        ``chunk_id`` ascending for determinism.

        Returns an empty list when *keywords* is empty.
        """
        if not keywords:
            return []

        kw_set = set(keywords)
        scored: list[tuple[float, str]] = []

        for chunk_id, record in self._store._store.items():
            record_tokens = set(record.text.lower().split())
            overlap = len(kw_set & record_tokens)
            if overlap > 0:
                score = overlap / len(kw_set)
                scored.append((score, chunk_id))

        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[:top_k]

        return [
            SearchResult(
                chunk_id=cid,
                score=score,
                rank=rank,
                text=self._store._store[cid].text,
                title=self._store._store[cid].title,
                source_id=self._store._store[cid].source_id,
                url=self._store._store[cid].url,
            )
            for rank, (score, cid) in enumerate(top, start=1)
        ]

    def _hybrid_search(
        self,
        plan: QueryPlan,
        embedder: EmbedderProtocol,
        top_k: int,
    ) -> list[SearchResult]:
        """Combine semantic and keyword scores with min-max normalisation.

        Both result sets are independently min-max normalised to ``[0, 1]``
        before the weighted combination is applied.  Records appearing in
        only one result set receive ``0.0`` for the absent dimension.
        """
        semantic_hits = self._semantic_search(plan, embedder, top_k)
        keyword_hits = self._keyword_search(plan.keywords, top_k)

        sem_scores: dict[str, float] = {h.chunk_id: h.score for h in semantic_hits}
        kw_scores: dict[str, float] = {h.chunk_id: h.score for h in keyword_hits}

        # Min-max normalise each dimension independently
        norm_sem = _min_max_normalise(sem_scores)
        norm_kw = _min_max_normalise(kw_scores)

        # Union of all chunk IDs seen in either result set
        all_ids = set(norm_sem) | set(norm_kw)

        combined: list[tuple[float, str]] = []
        for cid in all_ids:
            s = norm_sem.get(cid, 0.0)
            k = norm_kw.get(cid, 0.0)
            combined_score = self._semantic_weight * s + self._keyword_weight * k
            combined.append((combined_score, cid))

        combined.sort(key=lambda x: (-x[0], x[1]))
        top = combined[:top_k]

        return [
            SearchResult(
                chunk_id=cid,
                score=score,
                rank=rank,
                text=self._store._store[cid].text,
                title=self._store._store[cid].title,
                source_id=self._store._store[cid].source_id,
                url=self._store._store[cid].url,
            )
            for rank, (score, cid) in enumerate(top, start=1)
        ]

    # ------------------------------------------------------------------
    # Private — metadata filtering and re-ranking
    # ------------------------------------------------------------------

    def _apply_filters(
        self,
        results: list[SearchResult],
        filters: MetadataFilter,
    ) -> list[SearchResult]:
        """Return *results* that satisfy all active constraints in *filters*.

        Constraints are AND-combined; a field with no constraint is skipped.
        The ordering of *results* is preserved.

        Author matching is case-insensitive substring: a filter author of
        ``"Smith"`` matches a record author of ``"Alice Smith"``.

        Date comparison is lexicographic ISO-8601 (``YYYY-MM-DD``).
        Records with ``published_date=None`` are excluded when a date
        constraint is active.
        """
        if not _filters_are_active(filters):
            return results

        filtered: list[SearchResult] = []
        for hit in results:
            record = self._store.get_record(hit.chunk_id)
            if record is None:
                continue
            if not self._record_matches(record, filters):
                continue
            filtered.append(hit)
        return filtered

    @staticmethod
    def _record_matches(
        record: object,
        filters: MetadataFilter,
    ) -> bool:
        """Return ``True`` if *record* satisfies all active *filters*."""
        from harvester.vector_store_simulator import VectorRecord

        if not isinstance(record, VectorRecord):
            raise TypeError(f"Expected VectorRecord, got {type(record).__name__}")

        if filters.authors:
            lower_authors = [a.lower() for a in record.authors]
            if not any(fa.lower() in " ".join(lower_authors) for fa in filters.authors):
                return False

        if filters.language is not None:
            if record.language != filters.language:
                return False

        if filters.date_from is not None:
            pd = record.published_date
            if pd is None or pd < filters.date_from:
                return False

        if filters.date_to is not None:
            if record.published_date is None or record.published_date > filters.date_to:
                return False

        if filters.source_types:
            if not any(record.source_id.startswith(st) for st in filters.source_types):
                return False

        return True

    @staticmethod
    def _rerank(hits: list[SearchResult]) -> tuple[SearchResult, ...]:
        """Re-assign ``rank`` 1..n to *hits* (already in score-descending order)."""
        return tuple(
            dataclasses.replace(h, rank=i) for i, h in enumerate(hits, start=1)
        )
