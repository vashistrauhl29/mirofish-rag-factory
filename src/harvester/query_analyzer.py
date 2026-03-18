"""Query analysis module for the MiroFish forecasting lab.

Parses a raw query string into a :class:`QueryPlan` that captures:

- A deterministic routing strategy (:class:`SearchStrategy`)
- Structured metadata filters (:class:`MetadataFilter`) extracted via regex
- High-signal keywords with language-aware stop-word removal

No external dependencies are required — the module uses only the Python
standard library.

Routing precedence
------------------
1. Both keyword signals **and** semantic signals present → ``HYBRID``
2. Keyword signals only → ``KEYWORD``
3. Semantic signals only → ``SEMANTIC``
4. Neither → ``HYBRID`` (default for medium-length ambiguous queries)

Keyword signals
    Boolean operators (``AND``, ``OR``, ``NOT``), quoted phrases,
    field specifiers (``author:``, ``title:``, ``date:``), wildcard
    suffixes (``rag*``).

Semantic signals
    Question words at the start (``what``, ``how``, ``why``, ``explain``,
    ``describe``, ``compare``, ``summarize``), or a long natural-language
    sentence (> 10 tokens with no operator signals).

Exports
-------
SearchStrategy : routing strategy enum
MetadataFilter : structured filter DTO
QueryPlan      : full analysis result DTO
QueryAnalyzer  : the analyser class
"""

from __future__ import annotations

import dataclasses
import re
from datetime import UTC, datetime
from enum import StrEnum

# ---------------------------------------------------------------------------
# Module-level constants — all patterns compiled once
# ---------------------------------------------------------------------------

#: Boolean operators and field specifiers that signal a keyword query.
_KEYWORD_OPERATOR_RE: re.Pattern[str] = re.compile(
    r"\b(AND|OR|NOT)\b|\"[^\"]+\"|[\w]+:|[\w]+\*",
    re.UNICODE,
)

#: Question/instruction words that signal a semantic query.
_SEMANTIC_LEAD_RE: re.Pattern[str] = re.compile(
    r"^\s*(what|how|why|when|where|who|explain|describe|compare|summarize|"
    r"summarise|list|define|elaborate|discuss)\b",
    re.IGNORECASE,
)

#: Author filter: ``author:Name`` or ``by Name`` (captures one token).
_AUTHOR_RE: re.Pattern[str] = re.compile(
    r"(?:author:|by\s+)([A-Za-z][\w\-']+)",
    re.IGNORECASE,
)

#: Date lower-bound filter: ``after:YYYY``, ``after:YYYY-MM``,
#: ``after:YYYY-MM-DD``, or ``from:…`` variants.
_DATE_FROM_RE: re.Pattern[str] = re.compile(
    r"(?:after|from):(\d{4}(?:-\d{2}(?:-\d{2})?)?)",
    re.IGNORECASE,
)

#: Date upper-bound filter: ``before:YYYY``, ``until:YYYY``,
#: ``to:YYYY`` variants.
_DATE_TO_RE: re.Pattern[str] = re.compile(
    r"(?:before|until|to):(\d{4}(?:-\d{2}(?:-\d{2})?)?)",
    re.IGNORECASE,
)

#: Language filter: ``lang:en`` or ``language:french``.
_LANGUAGE_RE: re.Pattern[str] = re.compile(
    r"(?:lang(?:uage)?):([A-Za-z]{2,})",
    re.IGNORECASE,
)

#: Source-type filter: ``type:whitepaper`` or ``source:docs``.
_SOURCE_TYPE_RE: re.Pattern[str] = re.compile(
    r"(?:type|source):([A-Za-z][\w\-]*)",
    re.IGNORECASE,
)

#: Strip filter specifier tokens from the query before keyword extraction.
#: ``author:Name`` and ``by Name`` allow a space; all other filter keywords
#: require a colon (``lang:en``, ``after:2024``, ``type:whitepaper``) so that
#: natural-language words like ``"language"`` or ``"from"`` are not stripped
#: when used as ordinary prose.
_FILTER_TOKEN_RE: re.Pattern[str] = re.compile(
    r"\b(?:author|by)(?::|\s+)[\w\-'.]+"  # author: or by (colon or space)
    r"|\b(?:after|from|before|until|to|lang(?:uage)?|type|source):[\w\-'.]+",
    re.IGNORECASE,
)

#: Collapse multiple whitespace runs into a single space.
_WHITESPACE_RE: re.Pattern[str] = re.compile(r"\s+")

# ---------------------------------------------------------------------------
# Language normalisation map (name → BCP-47 code)
# ---------------------------------------------------------------------------

_LANG_MAP: dict[str, str] = {
    "english": "en",
    "french": "fr",
    "german": "de",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
    "dutch": "nl",
    "chinese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "arabic": "ar",
    "russian": "ru",
    "hindi": "hi",
    "swedish": "sv",
    "norwegian": "no",
    "danish": "da",
    "finnish": "fi",
    "polish": "pl",
    "turkish": "tr",
}

# ---------------------------------------------------------------------------
# Stop-word dictionaries (language-aware, stdlib only)
# ---------------------------------------------------------------------------

_STOP_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "a",
            "an",
            "the",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "shall",
            "not",
            "no",
            "nor",
            "so",
            "yet",
            "both",
            "either",
            "neither",
            "each",
            "few",
            "more",
            "most",
            "other",
            "some",
            "such",
            "than",
            "too",
            "very",
            "just",
            "as",
            "if",
            "then",
            "that",
            "this",
            "these",
            "those",
            "it",
            "its",
            "about",
            "into",
            "through",
            "during",
            "before",
            "after",
            "above",
            "below",
            "between",
            "out",
            "off",
            "over",
            "under",
            "again",
            "up",
            "down",
        }
    ),
    "fr": frozenset(
        {
            "le",
            "la",
            "les",
            "un",
            "une",
            "des",
            "du",
            "de",
            "et",
            "en",
            "au",
            "aux",
            "ce",
            "se",
            "sa",
            "son",
            "ses",
            "mon",
            "ma",
            "mes",
            "ton",
            "ta",
            "tes",
            "nous",
            "vous",
            "ils",
            "elles",
            "est",
            "sont",
            "était",
            "être",
            "avoir",
            "fait",
            "que",
            "qui",
            "quoi",
            "dans",
            "sur",
            "par",
            "pour",
            "avec",
            "sans",
            "sous",
            "entre",
            "mais",
            "ou",
            "donc",
            "or",
            "ni",
            "car",
            "ne",
            "pas",
            "plus",
            "très",
        }
    ),
    "de": frozenset(
        {
            "der",
            "die",
            "das",
            "ein",
            "eine",
            "und",
            "oder",
            "aber",
            "in",
            "an",
            "auf",
            "zu",
            "mit",
            "von",
            "bei",
            "nach",
            "aus",
            "über",
            "unter",
            "zwischen",
            "für",
            "ist",
            "sind",
            "war",
            "waren",
            "sein",
            "haben",
            "hat",
            "hatte",
            "werden",
            "wird",
            "wurde",
            "nicht",
            "kein",
            "keine",
            "auch",
            "noch",
            "schon",
            "wie",
            "was",
            "wer",
            "wo",
            "wann",
            "warum",
            "wenn",
            "dann",
            "dass",
            "diese",
            "dieser",
        }
    ),
    "es": frozenset(
        {
            "el",
            "la",
            "los",
            "las",
            "un",
            "una",
            "unos",
            "unas",
            "y",
            "o",
            "pero",
            "sino",
            "en",
            "de",
            "a",
            "con",
            "por",
            "para",
            "sin",
            "sobre",
            "entre",
            "desde",
            "hasta",
            "es",
            "son",
            "era",
            "ser",
            "estar",
            "ha",
            "han",
            "no",
            "ni",
            "que",
            "quien",
            "cual",
            "como",
            "cuando",
            "donde",
            "su",
            "sus",
            "mi",
            "tu",
            "se",
            "le",
        }
    ),
    "pt": frozenset(
        {
            "o",
            "a",
            "os",
            "as",
            "um",
            "uma",
            "e",
            "ou",
            "mas",
            "em",
            "de",
            "do",
            "da",
            "dos",
            "das",
            "para",
            "com",
            "por",
            "sem",
            "sobre",
            "entre",
            "é",
            "são",
            "foi",
            "ser",
            "ter",
            "tem",
            "não",
            "nem",
            "que",
            "quem",
            "qual",
            "como",
            "quando",
            "onde",
            "se",
            "lhe",
        }
    ),
    "zh": frozenset(
        {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "这"}
    ),
    "ja": frozenset(
        {
            "の",
            "に",
            "は",
            "を",
            "が",
            "と",
            "で",
            "て",
            "た",
            "も",
            "な",
            "から",
            "まで",
        }
    ),
}

#: Fallback — used when a language code has no dedicated stop-word list.
_STOP_WORDS_FALLBACK: frozenset[str] = _STOP_WORDS["en"]


def _stop_words_for(language: str | None) -> frozenset[str]:
    """Return the stop-word set for *language*, defaulting to English.

    Parameters
    ----------
    language:
        A BCP-47 language code (e.g. ``"en"``, ``"fr"``), or ``None``.

    Returns
    -------
    frozenset[str]
        The stop-word set for the given language code.  Falls back to
        English when the code is ``None`` or not in :data:`_STOP_WORDS`.
    """
    if language is None:
        return _STOP_WORDS["en"]
    return _STOP_WORDS.get(language.lower(), _STOP_WORDS_FALLBACK)


# ---------------------------------------------------------------------------
# Enums and DTOs
# ---------------------------------------------------------------------------


class SearchStrategy(StrEnum):
    """Routing strategy for a parsed query.

    Inherits from :class:`str` so instances serialise directly to their
    string value in JSON / JSONL seed data.
    """

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"

    def __str__(self) -> str:  # Python 3.11+ compat: return value, not "Class.member"
        return self.value


@dataclasses.dataclass(frozen=True)
class MetadataFilter:
    """Structured constraints extracted from a raw query string.

    All fields are optional.  Fields that could not be extracted are
    ``None`` or empty tuples.

    Fields
    ------
    authors      : author names found via ``author:`` or ``by `` patterns
    date_from    : lower-bound date as ``YYYY-MM-DD`` (normalised from
                   ``after:YYYY`` or ``after:YYYY-MM``)
    date_to      : upper-bound date as ``YYYY-MM-DD`` (normalised from
                   ``before:YYYY`` or ``before:YYYY-MM``)
    language     : BCP-47 code normalised from ``lang:`` / ``language:``
    source_types : source-type tags from ``type:`` / ``source:`` patterns
    """

    authors: tuple[str, ...] = ()
    date_from: str | None = None
    date_to: str | None = None
    language: str | None = None
    source_types: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class QueryPlan:
    """Full analysis result for a single query string.

    Produced by :meth:`QueryAnalyzer.analyze`.

    Fields
    ------
    raw_query        : original unmodified input string
    normalized_query : lowercased, whitespace-collapsed query with filter
                       tokens stripped
    strategy         : routing decision (``SEMANTIC``, ``KEYWORD``, or
                       ``HYBRID``)
    filters          : structured metadata filters extracted from the query
    keywords         : high-signal terms after stop-word removal, in order
                       of first occurrence
    analyzed_at      : ISO-8601 UTC timestamp of the analysis
    """

    raw_query: str
    normalized_query: str
    strategy: SearchStrategy
    filters: MetadataFilter
    keywords: tuple[str, ...]
    analyzed_at: str


# ---------------------------------------------------------------------------
# QueryAnalyzer
# ---------------------------------------------------------------------------


class QueryAnalyzer:
    """Deterministic query analyser for the MiroFish forecasting lab.

    Stateless — :meth:`analyze` may be called concurrently without
    synchronisation.  The same input always produces the same
    :class:`QueryPlan` (modulo the ``analyzed_at`` timestamp).
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, query: str) -> QueryPlan:
        """Parse *query* and return a :class:`QueryPlan`.

        Parameters
        ----------
        query:
            Raw query string from the MiroFish simulation layer.  May be
            empty — an empty or whitespace-only query is routed to
            ``HYBRID`` with no filters and no keywords.

        Returns
        -------
        QueryPlan
            Fully populated, immutable analysis result.
        """
        filters = self._extract_filters(query)
        cleaned = self._strip_filter_tokens(query)
        normalized = self._normalize(cleaned)
        strategy = self._route(cleaned, normalized)
        keywords = self._extract_keywords(normalized, language=filters.language)
        return QueryPlan(
            raw_query=query,
            normalized_query=normalized,
            strategy=strategy,
            filters=filters,
            keywords=keywords,
            analyzed_at=datetime.now(tz=UTC).isoformat(),
        )

    # ------------------------------------------------------------------
    # Private — routing
    # ------------------------------------------------------------------

    def _route(self, cleaned: str, normalized: str) -> SearchStrategy:
        """Determine the :class:`SearchStrategy` for *cleaned* / *normalized*.

        *cleaned* is the query after filter tokens (``author:``, ``lang:``,
        ``type:`` etc.) have been stripped, so those tokens do not
        accidentally trigger keyword-operator detection.

        Precedence (evaluated in order):

        1. Both keyword and semantic signals → ``HYBRID``
        2. Keyword signals only → ``KEYWORD``
        3. Semantic signals only → ``SEMANTIC``
        4. Neither → ``HYBRID``

        Keyword operator tokens (``AND``, ``OR``, ``NOT``) are matched
        **case-sensitively** — this follows the standard information
        retrieval convention where Boolean operators are written in
        uppercase.  Lowercase connectives (``"and"``, ``"or"``) are
        treated as natural-language prose.
        """
        has_keyword = self._has_keyword_signals(cleaned)
        has_semantic = self._has_semantic_signals(normalized)

        if has_keyword and has_semantic:
            return SearchStrategy.HYBRID
        if has_keyword:
            return SearchStrategy.KEYWORD
        if has_semantic:
            return SearchStrategy.SEMANTIC
        return SearchStrategy.HYBRID

    @staticmethod
    def _has_keyword_signals(query: str) -> bool:
        """Return ``True`` if *query* contains keyword-search operators."""
        return bool(_KEYWORD_OPERATOR_RE.search(query))

    @staticmethod
    def _has_semantic_signals(normalized: str) -> bool:
        """Return ``True`` if *normalized* shows semantic/natural-language intent.

        Triggers:
        - Starts with a question / instruction word, **or**
        - Contains more than 10 tokens (long natural-language sentence)
          without any operator signals.
        """
        if _SEMANTIC_LEAD_RE.match(normalized):
            return True
        tokens = normalized.split()
        return len(tokens) > 10 and not _KEYWORD_OPERATOR_RE.search(normalized)

    # ------------------------------------------------------------------
    # Private — filter extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_filters(query: str) -> MetadataFilter:
        """Extract :class:`MetadataFilter` from *query* using regex patterns."""
        authors = tuple(m.group(1) for m in _AUTHOR_RE.finditer(query))
        date_from = QueryAnalyzer._parse_date_lower(
            next(iter(_DATE_FROM_RE.findall(query)), None)
        )
        date_to = QueryAnalyzer._parse_date_upper(
            next(iter(_DATE_TO_RE.findall(query)), None)
        )
        raw_lang = next(iter(_LANGUAGE_RE.findall(query)), None)
        language = QueryAnalyzer._normalize_language(raw_lang)
        source_types = tuple(
            m.group(1).lower() for m in _SOURCE_TYPE_RE.finditer(query)
        )
        return MetadataFilter(
            authors=authors,
            date_from=date_from,
            date_to=date_to,
            language=language,
            source_types=source_types,
        )

    @staticmethod
    def _parse_date_lower(raw: str | None) -> str | None:
        """Normalise a lower-bound date token to ``YYYY-MM-DD``.

        ``"2024"``       → ``"2024-01-01"``
        ``"2024-06"``    → ``"2024-06-01"``
        ``"2024-06-15"`` → ``"2024-06-15"``
        """
        if raw is None:
            return None
        parts = raw.split("-")
        if len(parts) == 1:
            return f"{parts[0]}-01-01"
        if len(parts) == 2:
            return f"{parts[0]}-{parts[1]}-01"
        return raw

    @staticmethod
    def _parse_date_upper(raw: str | None) -> str | None:
        """Normalise an upper-bound date token to ``YYYY-MM-DD``.

        ``"2025"``       → ``"2025-12-31"``
        ``"2025-06"``    → ``"2025-06-30"``
        ``"2025-06-15"`` → ``"2025-06-15"``
        """
        if raw is None:
            return None
        parts = raw.split("-")
        if len(parts) == 1:
            return f"{parts[0]}-12-31"
        if len(parts) == 2:
            return f"{parts[0]}-{parts[1]}-30"
        return raw

    @staticmethod
    def _normalize_language(raw: str | None) -> str | None:
        """Normalise a raw language token to a BCP-47 two-letter code.

        Full language names (``"french"``) are mapped via
        :data:`_LANG_MAP`.  Two-letter codes pass through unchanged.
        Unrecognised tokens longer than two characters are returned
        as-is (lower-cased) so future additions to :data:`_LANG_MAP`
        are backward-compatible.
        """
        if raw is None:
            return None
        lower = raw.lower()
        return _LANG_MAP.get(lower, lower)

    # ------------------------------------------------------------------
    # Private — text normalisation and keyword extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_filter_tokens(query: str) -> str:
        """Remove filter specifier tokens from *query*.

        Strips patterns like ``author:Foo``, ``after:2024``,
        ``lang:en``, ``type:whitepaper`` so they do not pollute
        keyword extraction.
        """
        return _FILTER_TOKEN_RE.sub(" ", query)

    @staticmethod
    def _normalize(text: str) -> str:
        """Lowercase and collapse whitespace in *text*."""
        return _WHITESPACE_RE.sub(" ", text.lower()).strip()

    @staticmethod
    def _extract_keywords(
        normalized: str,
        language: str | None = None,
    ) -> tuple[str, ...]:
        """Extract high-signal keywords from *normalized* query text.

        Applies language-aware stop-word removal using
        :func:`_stop_words_for`.  The stop-word dictionary is selected
        from the *language* parameter (BCP-47 code), defaulting to
        English when *language* is ``None`` or not in
        :data:`_STOP_WORDS`.

        Processing steps
        ----------------
        1. Tokenise on non-word boundaries (keeps hyphens inside words).
        2. Strip leading/trailing punctuation from each token.
        3. Discard tokens shorter than 3 characters.
        4. Discard stop words for the resolved language.
        5. Deduplicate, preserving order of first occurrence.

        Parameters
        ----------
        normalized:
            Lowercased, whitespace-collapsed query (filter tokens already
            removed).
        language:
            BCP-47 language code or ``None``.  Determines which
            stop-word dictionary is applied.

        Returns
        -------
        tuple[str, ...]
            Ordered unique high-signal tokens.
        """
        stop_words = _stop_words_for(language)
        raw_tokens = re.split(r"[\s\"'(),;!?]+", normalized)
        seen: dict[str, None] = {}
        for tok in raw_tokens:
            # Strip leading/trailing punctuation but keep internal hyphens
            cleaned = tok.strip(".,!?;:\"'()[]{}")
            if len(cleaned) < 3:
                continue
            if cleaned in stop_words:
                continue
            seen[cleaned] = None
        return tuple(seen)
