"""Generation simulator for the MiroFish forecasting lab.

Wires together a :class:`~harvester.retrieval_orchestrator.RetrievalResult`
and a prompt template into a deterministic
:class:`GenerationResult` DTO.  No external LLM is required — synthesis is
produced by filling the template with the retrieved context chunks, making
every output fully reproducible given the same input.

DTOs
----
Citation        : maps a text segment in ``synthesized_text`` to its source chunk
TokenUsage      : prompt / completion / total token counts
GenerationResult: immutable summary of a single generation call

Class
-----
GenerationSimulator : orchestrates context assembly, template filling,
                      citation offset tracking, and token accounting
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import tiktoken

if TYPE_CHECKING:
    from harvester.retrieval_orchestrator import RetrievalResult
    from harvester.vector_store_simulator import SearchResult

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

#: tiktoken encoding used for token counting throughout this module.
_ENCODING_NAME: str = "cl100k_base"

#: Suffix appended when ``synthesized_text`` is truncated to ``max_tokens``.
_TRUNCATION_SUFFIX: str = "..."


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(tz=UTC).isoformat()


# ---------------------------------------------------------------------------
# DTOs
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Citation:
    """Immutable mapping of a synthesized-text segment to its source chunk.

    Fields
    ------
    chunk_id      : SHA-256 primary key of the source
                    :class:`~harvester.vector_store_simulator.VectorRecord`
    source_id     : harvester source identifier
    url           : canonical URL of the source document
    title         : source document title
    rank          : 1-based rank from the originating
                    :class:`~harvester.vector_store_simulator.SearchResult`
    segment_start : character offset in ``synthesized_text`` where this
                    chunk's contribution begins (inclusive)
    segment_end   : character offset where the contribution ends (exclusive)
    """

    chunk_id: str
    source_id: str
    url: str
    title: str
    rank: int
    segment_start: int
    segment_end: int


@dataclasses.dataclass(frozen=True)
class TokenUsage:
    """Immutable token-usage summary for a single generation call.

    Fields
    ------
    prompt_tokens     : tokens consumed by the prompt / context portion
    completion_tokens : tokens produced by the synthesis suffix
    total_tokens      : must equal ``prompt_tokens + completion_tokens``

    Raises
    ------
    ValueError
        If ``total_tokens != prompt_tokens + completion_tokens``.
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        expected = self.prompt_tokens + self.completion_tokens
        if self.total_tokens != expected:
            raise ValueError(
                f"total_tokens ({self.total_tokens}) must equal "
                f"prompt_tokens ({self.prompt_tokens}) + "
                f"completion_tokens ({self.completion_tokens}) = {expected}"
            )


@dataclasses.dataclass(frozen=True)
class GenerationResult:
    """Immutable summary of a single generation operation.

    Fields
    ------
    query              : raw query string from the retrieval phase
    synthesized_text   : the filled-and-possibly-truncated prompt text
    citations          : ordered tuple of :class:`Citation` objects
    token_usage        : :class:`TokenUsage` breakdown
    model_name         : model identifier string from :class:`GenerationSimulator`
    retrieval_strategy : ``str(retrieval_result.strategy_used)``
    generated_at       : ISO-8601 UTC timestamp of the generation call
    """

    query: str
    synthesized_text: str
    citations: tuple[Citation, ...]
    token_usage: TokenUsage
    model_name: str
    retrieval_strategy: str
    generated_at: str


# ---------------------------------------------------------------------------
# GenerationSimulator
# ---------------------------------------------------------------------------


class GenerationSimulator:
    """Produce deterministic :class:`GenerationResult` objects from a
    :class:`~harvester.retrieval_orchestrator.RetrievalResult`.

    Parameters
    ----------
    template:
        Prompt template string.  Must contain the ``{query}`` placeholder.
        Other supported placeholders: ``{strategy}``, ``{source_count}``,
        ``{context}``.  Defaults to :attr:`DEFAULT_TEMPLATE`.
    max_tokens:
        Hard upper bound on the token length of ``synthesized_text``.
        When the filled template exceeds this limit the text is truncated
        at a token boundary and ``"..."`` is appended.  Must be >= 1.
    model_name:
        Arbitrary model identifier embedded in :class:`GenerationResult`.
        Defaults to ``"gpt-3.5-turbo"``.

    Raises
    ------
    ValueError
        If ``max_tokens < 1``, or if ``template`` is empty/whitespace-only,
        or if ``template`` does not contain the ``{query}`` placeholder.
    """

    DEFAULT_TEMPLATE: str = (
        "Query: {query}\n\n"
        "Strategy: {strategy}\n\n"
        "Sources ({source_count}):\n{context}\n\n"
        "Synthesized answer based on the above sources."
    )

    #: The literal synthesis suffix used to split prompt vs completion tokens.
    _SYNTHESIS_SUFFIX: str = "Synthesized answer based on the above sources."

    def __init__(
        self,
        template: str = DEFAULT_TEMPLATE,
        max_tokens: int = 512,
        model_name: str = "gpt-3.5-turbo",
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if not template or not template.strip():
            raise ValueError("template must not be empty or whitespace-only")
        if "{query}" not in template:
            raise ValueError("template must contain the '{query}' placeholder")
        self._template = template
        self._max_tokens = max_tokens
        self._model_name = model_name
        self._enc = tiktoken.get_encoding(_ENCODING_NAME)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, retrieval_result: RetrievalResult) -> GenerationResult:
        """Produce a :class:`GenerationResult` from *retrieval_result*.

        Parameters
        ----------
        retrieval_result:
            A fully populated
            :class:`~harvester.retrieval_orchestrator.RetrievalResult`.

        Returns
        -------
        GenerationResult
            Deterministic summary of the generation call.
        """
        results = retrieval_result.results
        context = self._build_context(results)

        filled = self._template.format_map(
            {
                "query": retrieval_result.query_plan.raw_query,
                "strategy": str(retrieval_result.strategy_used),
                "source_count": len(results),
                "context": context,
            }
        )

        # Locate the context block start within the filled text so we can
        # compute character offsets for citations.
        context_start = filled.find(context) if context else -1

        # Apply max_tokens truncation before building citations so offsets
        # are computed against the final text.
        token_count = self._count_tokens(filled)
        if token_count > self._max_tokens:
            filled = self._truncate(filled, self._max_tokens)

        citations = self._build_citations(results, context_start, filled)
        token_usage = self._compute_token_usage(filled)

        return GenerationResult(
            query=retrieval_result.query_plan.raw_query,
            synthesized_text=filled,
            citations=citations,
            token_usage=token_usage,
            model_name=self._model_name,
            retrieval_strategy=str(retrieval_result.strategy_used),
            generated_at=_now_iso(),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_context(self, results: tuple[SearchResult, ...]) -> str:
        """Return numbered context blocks for all *results*.

        Each block has the form::

            [N] {title}
            {text}

        Blocks are separated by a blank line.  An empty tuple produces an
        empty string.
        """
        if not results:
            return ""
        parts: list[str] = []
        for hit in results:
            parts.append(f"[{hit.rank}] {hit.title}\n{hit.text}")
        return "\n\n".join(parts)

    def _build_citations(
        self,
        results: tuple[SearchResult, ...],
        context_start: int,
        synthesized_text: str,
    ) -> tuple[Citation, ...]:
        """Map each result to its character offsets within *synthesized_text*.

        Results whose contribution does not appear in *synthesized_text*
        (e.g. truncated away) are silently dropped.

        Parameters
        ----------
        results:
            Ordered search hits.
        context_start:
            Character offset of the context block within ``synthesized_text``,
            or ``-1`` when there is no context.
        synthesized_text:
            The final (possibly truncated) synthesized text.
        """
        if not results or context_start == -1:
            return ()

        citations: list[Citation] = []
        cursor = context_start

        for i, hit in enumerate(results):
            block = f"[{hit.rank}] {hit.title}\n{hit.text}"
            # Add separator between blocks (same as _build_context)
            if i > 0:
                sep = "\n\n"
                if cursor + len(sep) > len(synthesized_text):
                    break
                cursor += len(sep)

            block_start = cursor
            block_end = cursor + len(block)

            # Drop this citation if the block has been truncated away
            if block_start >= len(synthesized_text):
                break

            # Clamp to actual text length (partial truncation)
            actual_end = min(block_end, len(synthesized_text))

            citations.append(
                Citation(
                    chunk_id=hit.chunk_id,
                    source_id=hit.source_id,
                    url=hit.url,
                    title=hit.title,
                    rank=hit.rank,
                    segment_start=block_start,
                    segment_end=actual_end,
                )
            )
            cursor = block_end

        return tuple(citations)

    def _count_tokens(self, text: str) -> int:
        """Return the number of ``cl100k_base`` tokens in *text*."""
        return len(self._enc.encode(text))

    def _truncate(self, text: str, max_tokens: int) -> str:
        """Truncate *text* to *max_tokens* tokens and append ``"..."``."""
        suffix = _TRUNCATION_SUFFIX
        suffix_tokens = len(self._enc.encode(suffix))
        keep = max(0, max_tokens - suffix_tokens)
        tokens = self._enc.encode(text)[:keep]
        truncated = self._enc.decode(tokens)
        return truncated + suffix

    def _compute_token_usage(self, synthesized_text: str) -> TokenUsage:
        """Split *synthesized_text* into prompt and completion portions.

        The completion portion is the :attr:`_SYNTHESIS_SUFFIX` line when
        present; everything else is the prompt.
        """
        suffix = self._SYNTHESIS_SUFFIX
        if synthesized_text.endswith(suffix):
            prompt_text = synthesized_text[: -len(suffix)]
            completion_text = suffix
        else:
            # Text was truncated — everything is the prompt portion
            prompt_text = synthesized_text
            completion_text = ""

        prompt_tokens = self._count_tokens(prompt_text)
        completion_tokens = (
            self._count_tokens(completion_text) if completion_text else 0
        )
        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
