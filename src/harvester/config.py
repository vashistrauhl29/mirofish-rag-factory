"""Source configuration models for the Vector-Enabled Web Harvester.

All models are immutable (frozen) Pydantic v2 dataclasses.  Validation is
applied at instantiation time; invalid data raises :class:`pydantic.ValidationError`.

Types
-----
SourceType   : Literal union for the kind of document being harvested.
FetcherType  : Literal union for the fetcher implementation to use.
ParserType   : Literal union for the parser implementation to use.
SourceDefaults : YAML ``defaults:`` block — applied to every source entry.
SourceConfig   : Validated, immutable config for a single harvest source.
SourceRegistry : Top-level container returned by the YAML loader.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from pydantic import AnyHttpUrl, ConfigDict, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

# ---------------------------------------------------------------------------
# Literal type aliases
# ---------------------------------------------------------------------------

SourceType = Literal["whitepaper", "docs", "repo"]
FetcherType = Literal["http", "github"]
ParserType = Literal["html", "pdf", "markdown"]

# ---------------------------------------------------------------------------
# SourceDefaults
# ---------------------------------------------------------------------------

_DEFAULTS_CONFIG = ConfigDict(frozen=True)


@pydantic_dataclass(config=_DEFAULTS_CONFIG)
class SourceDefaults:
    """Default values applied to every source entry unless explicitly overridden.

    All fields have sensible defaults matching the ``defaults:`` block in
    ``config/sources.yaml``.
    """

    rate_limit_rps: float = Field(default=1.0, gt=0, description="Max requests/second.")
    respect_robots_txt: bool = Field(default=True, description="Obey robots.txt rules.")
    timeout_seconds: int = Field(
        default=30, ge=1, description="HTTP timeout in seconds."
    )
    max_retries: int = Field(default=3, ge=0, description="Retry attempts on failure.")


# ---------------------------------------------------------------------------
# SourceConfig
# ---------------------------------------------------------------------------

_SOURCE_CONFIG = ConfigDict(frozen=True)

#: Regex pattern for source IDs: lowercase alphanumeric, hyphens, underscores.
_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"


@pydantic_dataclass(config=_SOURCE_CONFIG)
class SourceConfig:
    """Validated, immutable configuration for a single harvest source.

    Instances are frozen at creation time — any mutation attempt raises
    :class:`dataclasses.FrozenInstanceError`.

    The ``url`` field stores a :class:`pydantic_core.Url` object; use
    ``str(source.url)`` to obtain the plain URL string.
    """

    id: str = Field(
        pattern=_ID_PATTERN,
        description="Unique slug identifier (lowercase, hyphens/underscores only).",
    )
    name: str = Field(min_length=1, description="Human-readable display name.")
    url: AnyHttpUrl = Field(description="Source URL (http/https only).")
    source_type: SourceType = Field(description="Document category.")
    fetcher: FetcherType = Field(description="Fetcher implementation to use.")
    parser: ParserType = Field(description="Parser implementation to use.")

    # Optional — overrides SourceDefaults when present
    topic_tags: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Semantic topic labels for downstream filtering.",
    )
    rate_limit_rps: float = Field(default=1.0, gt=0)
    respect_robots_txt: bool = Field(default=True)
    timeout_seconds: int = Field(default=30, ge=1)
    max_retries: int = Field(default=3, ge=0)


# ---------------------------------------------------------------------------
# SourceRegistry
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SourceRegistry:
    """Top-level container returned by the YAML loader.

    Wraps the parsed ``schema_version`` and the full list of
    validated :class:`SourceConfig` objects.
    """

    schema_version: str
    sources: tuple[SourceConfig, ...]
