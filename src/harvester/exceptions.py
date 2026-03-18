"""Custom exceptions for the Vector-Enabled Web Harvester."""

from __future__ import annotations


class HarvesterError(Exception):
    """Base exception for all harvester errors."""


class HarvesterConfigError(HarvesterError):
    """Raised when source configuration is missing, malformed, or invalid.

    Wraps both :class:`yaml.YAMLError` and :class:`pydantic.ValidationError`
    so callers only need to handle one exception type at the config boundary.
    """


class FetchError(HarvesterError):
    """Raised when a fetch operation fails.

    Wraps :mod:`httpx` transport errors, HTTP status errors, robots.txt
    denials, and content-type mismatches so callers handle one type at
    the fetch boundary.
    """


class ParseError(HarvesterError):
    """Raised when a parser cannot extract usable text from a document.

    Covers empty extraction results, corrupt PDF data, and any parser-
    library failure.  Wraps the underlying library exception as ``__cause__``
    when available.
    """
