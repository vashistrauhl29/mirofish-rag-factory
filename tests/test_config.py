"""Comprehensive unit tests for Phase 1: Source Registry and Config.

Covers:
- Happy-path loading of the real config/sources.yaml
- SourceConfig immutability (frozen)
- Pydantic field validation (Literal types, URL, slug pattern, constraints)
- Default merging and source-level override
- topic_tags coercion from list → tuple
- Strict error handling: missing fields, invalid values, bad YAML, missing file
- SourceRegistry schema_version propagation
- Empty sources list
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from harvester.config import (
    SourceConfig,
    SourceDefaults,
    SourceRegistry,
)
from harvester.exceptions import HarvesterConfigError
from harvester.loader import load_registry, load_sources

# ---------------------------------------------------------------------------
# Path to the real config shipped with the project
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent.parent
_REAL_CONFIG = _PROJECT_ROOT / "config" / "sources.yaml"

# ---------------------------------------------------------------------------
# Fixtures — minimal valid YAML fragments written to tmp_path
# ---------------------------------------------------------------------------

_MINIMAL_SOURCE = """\
schema_version: "1.0.0"
sources:
  - id: test_source
    name: "Test Source"
    url: "https://example.com/paper"
    source_type: whitepaper
    fetcher: http
    parser: html
    topic_tags: [rag, test]
"""

_SOURCE_WITH_CUSTOM_DEFAULTS = """\
schema_version: "1.0.0"
defaults:
  rate_limit_rps: 0.5
  respect_robots_txt: false
  timeout_seconds: 60
  max_retries: 5
sources:
  - id: override_source
    name: "Override Source"
    url: "https://example.com/override"
    source_type: docs
    fetcher: github
    parser: markdown
"""

_MINIMAL_NO_TAGS = """\
schema_version: "1.0.0"
sources:
  - id: notags
    name: "No Tags Source"
    url: "https://example.com/notags"
    source_type: repo
    fetcher: http
    parser: pdf
"""

_SOURCE_WITH_INLINE_DEFAULTS = """\
schema_version: "1.0.0"
defaults:
  rate_limit_rps: 2.0
  timeout_seconds: 10
sources:
  - id: inline_override
    name: "Inline Override"
    url: "https://example.com/inline"
    source_type: whitepaper
    fetcher: http
    parser: html
    rate_limit_rps: 5.0
"""

_EMPTY_SOURCES = """\
schema_version: "1.0.0"
sources: []
"""


def _write(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "sources.yaml"
    p.write_text(content, encoding="utf-8")
    return p


# ===========================================================================
# Happy path — real config
# ===========================================================================


@pytest.mark.unit
def test_load_real_config_succeeds() -> None:
    sources = load_sources(_REAL_CONFIG)
    assert len(sources) == 8


@pytest.mark.unit
def test_load_real_config_all_source_config_instances() -> None:
    sources = load_sources(_REAL_CONFIG)
    assert all(isinstance(s, SourceConfig) for s in sources)


@pytest.mark.unit
def test_load_real_config_known_id_present() -> None:
    sources = load_sources(_REAL_CONFIG)
    ids = {s.id for s in sources}
    assert "arxiv_rag_survey_2024" in ids
    assert "github_ragflow" in ids


@pytest.mark.unit
def test_load_real_config_topic_tags_are_tuples() -> None:
    sources = load_sources(_REAL_CONFIG)
    for source in sources:
        assert isinstance(source.topic_tags, tuple), (
            f"source '{source.id}': topic_tags should be tuple, "
            f"got {type(source.topic_tags).__name__}"
        )


@pytest.mark.unit
def test_load_real_config_urls_are_https() -> None:
    sources = load_sources(_REAL_CONFIG)
    for source in sources:
        assert str(source.url).startswith(
            "https://"
        ), f"source '{source.id}' URL is not HTTPS: {source.url}"


@pytest.mark.unit
def test_load_registry_returns_schema_version() -> None:
    registry = load_registry(_REAL_CONFIG)
    assert isinstance(registry, SourceRegistry)
    assert registry.schema_version == "1.0.0"


@pytest.mark.unit
def test_load_registry_sources_match_load_sources() -> None:
    registry = load_registry(_REAL_CONFIG)
    sources = load_sources(_REAL_CONFIG)
    assert list(registry.sources) == sources


# ===========================================================================
# SourceConfig immutability
# ===========================================================================


@pytest.mark.unit
def test_source_config_is_frozen(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _MINIMAL_SOURCE))
    config = sources[0]
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        config.name = "mutated"  # type: ignore[misc]


@pytest.mark.unit
def test_source_defaults_is_frozen() -> None:
    defaults = SourceDefaults()
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        defaults.rate_limit_rps = 99.0  # type: ignore[misc]


@pytest.mark.unit
def test_source_registry_is_frozen(tmp_path: Path) -> None:
    registry = load_registry(_write(tmp_path, _MINIMAL_SOURCE))
    with pytest.raises((dataclasses.FrozenInstanceError, TypeError)):
        registry.schema_version = "9.9.9"  # type: ignore[misc]


# ===========================================================================
# Default merging
# ===========================================================================


@pytest.mark.unit
def test_defaults_applied_when_not_specified(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _MINIMAL_SOURCE))
    config = sources[0]
    # Sources in _MINIMAL_SOURCE don't specify these — should get library defaults
    assert config.rate_limit_rps == 1.0
    assert config.respect_robots_txt is True
    assert config.timeout_seconds == 30
    assert config.max_retries == 3


@pytest.mark.unit
def test_custom_defaults_applied_to_source(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _SOURCE_WITH_CUSTOM_DEFAULTS))
    config = sources[0]
    assert config.rate_limit_rps == 0.5
    assert config.respect_robots_txt is False
    assert config.timeout_seconds == 60
    assert config.max_retries == 5


@pytest.mark.unit
def test_source_level_value_overrides_defaults(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _SOURCE_WITH_INLINE_DEFAULTS))
    config = sources[0]
    # rate_limit_rps is overridden at source level to 5.0 despite default of 2.0
    assert config.rate_limit_rps == 5.0
    # timeout_seconds from defaults (not overridden at source level)
    assert config.timeout_seconds == 10


# ===========================================================================
# topic_tags coercion
# ===========================================================================


@pytest.mark.unit
def test_topic_tags_coerced_to_tuple(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _MINIMAL_SOURCE))
    assert sources[0].topic_tags == ("rag", "test")
    assert isinstance(sources[0].topic_tags, tuple)


@pytest.mark.unit
def test_topic_tags_default_empty_tuple_when_absent(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _MINIMAL_NO_TAGS))
    assert sources[0].topic_tags == ()
    assert isinstance(sources[0].topic_tags, tuple)


# ===========================================================================
# Empty sources list
# ===========================================================================


@pytest.mark.unit
def test_empty_sources_returns_empty_list(tmp_path: Path) -> None:
    sources = load_sources(_write(tmp_path, _EMPTY_SOURCES))
    assert sources == []


# ===========================================================================
# Validation errors — missing required fields
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    "missing_field",
    ["id", "name", "url", "source_type", "fetcher", "parser"],
)
def test_missing_required_field_raises(tmp_path: Path, missing_field: str) -> None:
    source_data = {
        "id": "test_source",
        "name": "Test Source",
        "url": "https://example.com/paper",
        "source_type": "whitepaper",
        "fetcher": "http",
        "parser": "html",
    }
    del source_data[missing_field]

    lines = ["schema_version: '1.0.0'", "sources:"]
    lines.append("  - " + "\n    ".join(f"{k}: {v}" for k, v in source_data.items()))
    config_path = _write(tmp_path, "\n".join(lines))

    with pytest.raises(HarvesterConfigError, match=missing_field):
        load_sources(config_path)


# ===========================================================================
# Validation errors — invalid Literal values
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("source_type", "blog"),
        ("source_type", "article"),
        ("fetcher", "ftp"),
        ("fetcher", "selenium"),
        ("parser", "xml"),
        ("parser", "csv"),
    ],
)
def test_invalid_literal_field_raises(
    tmp_path: Path, field: str, bad_value: str
) -> None:
    content = f"""\
schema_version: "1.0.0"
sources:
  - id: bad_source
    name: "Bad Source"
    url: "https://example.com/paper"
    source_type: whitepaper
    fetcher: http
    parser: html
    {field}: {bad_value}
"""
    with pytest.raises(HarvesterConfigError):
        load_sources(_write(tmp_path, content))


# ===========================================================================
# Validation errors — invalid URL
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_url",
    [
        "not-a-url",
        "ftp://example.com/paper",
        "example.com/paper",
        "",
        "javascript:alert(1)",
    ],
)
def test_invalid_url_raises(tmp_path: Path, bad_url: str) -> None:
    content = f"""\
schema_version: "1.0.0"
sources:
  - id: bad_url_source
    name: "Bad URL"
    url: "{bad_url}"
    source_type: whitepaper
    fetcher: http
    parser: html
"""
    with pytest.raises(HarvesterConfigError):
        load_sources(_write(tmp_path, content))


# ===========================================================================
# Validation errors — invalid id slug
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_id",
    [
        "UPPER_CASE",
        "has spaces",
        "-starts-with-hyphen",
        "has.dot",
        "",
    ],
)
def test_invalid_id_slug_raises(tmp_path: Path, bad_id: str) -> None:
    content = f"""\
schema_version: "1.0.0"
sources:
  - id: "{bad_id}"
    name: "Test"
    url: "https://example.com/paper"
    source_type: whitepaper
    fetcher: http
    parser: html
"""
    with pytest.raises(HarvesterConfigError):
        load_sources(_write(tmp_path, content))


# ===========================================================================
# Validation errors — invalid numeric constraints
# ===========================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("rate_limit_rps", 0),
        ("rate_limit_rps", -1),
        ("timeout_seconds", 0),
        ("max_retries", -1),
    ],
)
def test_invalid_numeric_constraint_raises(
    tmp_path: Path, field: str, bad_value: int
) -> None:
    content = f"""\
schema_version: "1.0.0"
sources:
  - id: bad_nums
    name: "Bad Numbers"
    url: "https://example.com/paper"
    source_type: whitepaper
    fetcher: http
    parser: html
    {field}: {bad_value}
"""
    with pytest.raises(HarvesterConfigError):
        load_sources(_write(tmp_path, content))


# ===========================================================================
# I/O and structural errors
# ===========================================================================


@pytest.mark.unit
def test_file_not_found_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent.yaml"
    with pytest.raises(HarvesterConfigError, match="not found"):
        load_sources(missing)


@pytest.mark.unit
def test_malformed_yaml_raises(tmp_path: Path) -> None:
    p = tmp_path / "sources.yaml"
    p.write_text("key: [unclosed bracket\n  bad: indent:", encoding="utf-8")
    with pytest.raises(HarvesterConfigError, match="Malformed YAML"):
        load_sources(p)


@pytest.mark.unit
def test_yaml_root_not_dict_raises(tmp_path: Path) -> None:
    p = tmp_path / "sources.yaml"
    p.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(HarvesterConfigError, match="mapping"):
        load_sources(p)


@pytest.mark.unit
def test_missing_sources_key_raises(tmp_path: Path) -> None:
    p = tmp_path / "sources.yaml"
    p.write_text('schema_version: "1.0.0"\n', encoding="utf-8")
    with pytest.raises(HarvesterConfigError, match="sources"):
        load_sources(p)


@pytest.mark.unit
def test_sources_not_a_list_raises(tmp_path: Path) -> None:
    p = tmp_path / "sources.yaml"
    p.write_text('schema_version: "1.0.0"\nsources: "not-a-list"\n', encoding="utf-8")
    with pytest.raises(HarvesterConfigError):
        load_sources(p)


@pytest.mark.unit
def test_source_entry_not_a_dict_raises(tmp_path: Path) -> None:
    p = tmp_path / "sources.yaml"
    p.write_text(
        'schema_version: "1.0.0"\nsources:\n  - "just a string"\n',
        encoding="utf-8",
    )
    with pytest.raises(HarvesterConfigError):
        load_sources(p)


@pytest.mark.unit
def test_invalid_defaults_block_raises(tmp_path: Path) -> None:
    content = """\
schema_version: "1.0.0"
defaults:
  rate_limit_rps: -5
sources: []
"""
    with pytest.raises(HarvesterConfigError, match="defaults"):
        load_sources(_write(tmp_path, content))


# ===========================================================================
# SourceDefaults standalone
# ===========================================================================


@pytest.mark.unit
def test_source_defaults_library_defaults() -> None:
    d = SourceDefaults()
    assert d.rate_limit_rps == 1.0
    assert d.respect_robots_txt is True
    assert d.timeout_seconds == 30
    assert d.max_retries == 3


@pytest.mark.unit
def test_source_defaults_custom_values() -> None:
    d = SourceDefaults(rate_limit_rps=0.25, timeout_seconds=120)
    assert d.rate_limit_rps == 0.25
    assert d.timeout_seconds == 120


# ===========================================================================
# String path acceptance
# ===========================================================================


@pytest.mark.unit
def test_load_sources_accepts_string_path(tmp_path: Path) -> None:
    path = _write(tmp_path, _MINIMAL_SOURCE)
    # Pass as str instead of Path
    sources = load_sources(str(path))
    assert len(sources) == 1


@pytest.mark.unit
def test_load_registry_accepts_string_path(tmp_path: Path) -> None:
    path = _write(tmp_path, _MINIMAL_SOURCE)
    registry = load_registry(str(path))
    assert registry.schema_version == "1.0.0"
