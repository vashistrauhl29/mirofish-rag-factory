"""YAML loader for the Vector-Enabled Web Harvester source registry.

Public API
----------
load_sources(path)   -> list[SourceConfig]
load_registry(path)  -> SourceRegistry

Both functions raise :class:`~harvester.exceptions.HarvesterConfigError` for
any I/O, YAML, or Pydantic validation failure so callers handle a single
exception type at the config boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from harvester.config import SourceConfig, SourceDefaults, SourceRegistry
from harvester.exceptions import HarvesterConfigError

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_REQUIRED_TOP_KEYS = frozenset({"sources"})


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read *path* and return the parsed YAML document as a dict.

    Raises
    ------
    HarvesterConfigError
        If the file does not exist, cannot be read, contains invalid YAML,
        or does not parse to a mapping.
    """
    if not path.exists():
        raise HarvesterConfigError(f"Config file not found: {path}")

    try:
        with path.open(encoding="utf-8") as fh:
            document = yaml.safe_load(fh)
    except OSError as exc:
        raise HarvesterConfigError(f"Cannot read config file '{path}': {exc}") from exc
    except yaml.YAMLError as exc:
        raise HarvesterConfigError(f"Malformed YAML in '{path}': {exc}") from exc

    if not isinstance(document, dict):
        raise HarvesterConfigError(
            f"Expected a YAML mapping at the top level of '{path}', "
            f"got {type(document).__name__}."
        )

    missing = _REQUIRED_TOP_KEYS - document.keys()
    if missing:
        raise HarvesterConfigError(
            f"Config '{path}' is missing required top-level key(s): "
            + ", ".join(sorted(missing))
        )

    return document  # type: ignore[return-value]


def _build_defaults(raw: dict[str, Any]) -> SourceDefaults:
    """Parse the optional ``defaults:`` block into a :class:`SourceDefaults`.

    Falls back to library defaults when the block is absent.
    """
    defaults_raw: dict[str, Any] = raw.get("defaults") or {}
    try:
        return SourceDefaults(**defaults_raw)
    except (ValidationError, TypeError) as exc:
        raise HarvesterConfigError(f"Invalid value in 'defaults' block: {exc}") from exc


def _merge_source(
    source_raw: dict[str, Any],
    defaults: SourceDefaults,
    index: int,
) -> SourceConfig:
    """Merge *defaults* into *source_raw* and return a validated :class:`SourceConfig`.

    Source-level values always take precedence over defaults.  The merge
    only applies to the four optional fields carried by :class:`SourceDefaults`.

    Parameters
    ----------
    source_raw:
        Raw dict for a single source entry from the YAML ``sources:`` list.
    defaults:
        Parsed defaults to fill missing optional fields.
    index:
        Zero-based position in the sources list, used in error messages.

    Raises
    ------
    HarvesterConfigError
        If *source_raw* fails Pydantic validation.
    """
    if not isinstance(source_raw, dict):
        raise HarvesterConfigError(
            f"sources[{index}] must be a YAML mapping, "
            f"got {type(source_raw).__name__}."
        )

    merged: dict[str, Any] = {
        "rate_limit_rps": defaults.rate_limit_rps,
        "respect_robots_txt": defaults.respect_robots_txt,
        "timeout_seconds": defaults.timeout_seconds,
        "max_retries": defaults.max_retries,
        **source_raw,
    }

    source_id: str = merged.get("id", f"<unknown index={index}>")

    try:
        return SourceConfig(**merged)
    except (ValidationError, TypeError) as exc:
        raise HarvesterConfigError(
            f"Validation failed for source '{source_id}' (index {index}): {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_registry(path: Path | str) -> SourceRegistry:
    """Parse *path* and return a fully validated :class:`SourceRegistry`.

    Parameters
    ----------
    path:
        Filesystem path to a ``sources.yaml`` config file.

    Returns
    -------
    SourceRegistry
        Immutable container with ``schema_version`` and ``sources``.

    Raises
    ------
    HarvesterConfigError
        On any I/O, YAML, or validation failure.
    """
    resolved = Path(path)
    raw = _read_yaml(resolved)

    schema_version: str = str(raw.get("schema_version", "unknown"))
    defaults = _build_defaults(raw)

    sources_raw: list[Any] = raw.get("sources") or []
    if not isinstance(sources_raw, list):
        raise HarvesterConfigError(
            f"'sources' in '{resolved}' must be a YAML sequence, "
            f"got {type(sources_raw).__name__}."
        )

    configs = tuple(
        _merge_source(entry, defaults, idx) for idx, entry in enumerate(sources_raw)
    )

    return SourceRegistry(schema_version=schema_version, sources=configs)


def load_sources(path: Path | str) -> list[SourceConfig]:
    """Parse *path* and return a list of validated :class:`SourceConfig` objects.

    Convenience wrapper around :func:`load_registry` for callers that only
    need the source list.

    Parameters
    ----------
    path:
        Filesystem path to a ``sources.yaml`` config file.

    Returns
    -------
    list[SourceConfig]
        Ordered list of validated, immutable source configs.

    Raises
    ------
    HarvesterConfigError
        On any I/O, YAML, or validation failure.
    """
    return list(load_registry(path).sources)
