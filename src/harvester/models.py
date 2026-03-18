"""Shared data-transfer objects for the Vector-Enabled Web Harvester.

These types flow between pipeline stages:

  Fetcher  → RawDocument     (Phase 2)
           → ParsedDocument  (Phase 3)
           → ChunkedDocument (Phase 4)
           → EmbeddedChunk   (Phase 4)
           → HarvestRecord   (Phase 5)
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class RawDocument:
    """Immutable container for raw fetched content, produced by any fetcher.

    ``content`` is always raw :class:`bytes`.  The ``content_type`` field
    (MIME type from the response ``Content-Type`` header) tells the parser
    layer how to decode and interpret the payload.

    Fields
    ------
    source_id    : matches :attr:`~harvester.config.SourceConfig.id`
    url          : actual URL fetched (may differ from source after redirects)
    content      : raw response bytes
    content_type : MIME type string (e.g. ``"text/html; charset=utf-8"``)
    status_code  : HTTP status code of the final response
    fetched_at   : ISO-8601 UTC timestamp
    encoding     : charset detected by httpx, or ``None`` if unknown
    """

    source_id: str
    url: str
    content: bytes
    content_type: str
    status_code: int
    fetched_at: str
    encoding: str | None = None


@dataclasses.dataclass(frozen=True)
class ParsedDocument:
    """Immutable container for cleaned text and metadata, produced by any parser.

    Flows from the parser layer into the chunker (Phase 4) and ultimately
    into the :class:`HarvestRecord` seed data format (Phase 5).

    Fields
    ------
    source_id      : matches :attr:`~harvester.config.SourceConfig.id`
    url            : canonical URL of the document
    text           : cleaned, normalised main-body text
    title          : document title (extracted from metadata or derived from URL)
    authors        : zero or more author names
    published_date : ISO-8601 date string, or ``None`` if unknown
    language       : BCP-47 language tag detected by the parser (e.g. ``"en"``)
                     or ``None`` if not detected
    word_count     : ``len(text.split())`` — used for quality filtering
    parser_name    : class name of the parser that produced this document
    parsed_at      : ISO-8601 UTC timestamp of the parse operation
    """

    source_id: str
    url: str
    text: str
    title: str
    authors: tuple[str, ...]
    published_date: str | None
    language: str | None
    word_count: int
    parser_name: str
    parsed_at: str


@dataclasses.dataclass(frozen=True)
class ChunkedDocument:
    """Immutable container for a single text chunk, produced by any chunker.

    Flows from the chunker into the embedder and ultimately into
    :class:`EmbeddedChunk`.

    Fields
    ------
    chunk_id       : deterministic SHA-256 hex digest of ``"{url}:{chunk_index}"``
    source_id      : propagated from :class:`ParsedDocument`
    url            : canonical URL of the source document
    chunk_index    : zero-based position of this chunk within the document
    text           : the chunk's text content (decoded from tokens)
    token_count    : number of tokens in this chunk (≤ chunk size limit)
    title          : propagated document title
    authors        : propagated author tuple
    published_date : propagated publication date or ``None``
    language       : propagated language tag or ``None``
    chunker_name   : class name of the chunker that produced this chunk
    chunked_at     : ISO-8601 UTC timestamp of the chunking operation
    """

    chunk_id: str
    source_id: str
    url: str
    chunk_index: int
    text: str
    token_count: int
    title: str
    authors: tuple[str, ...]
    published_date: str | None
    language: str | None
    chunker_name: str
    chunked_at: str


@dataclasses.dataclass(frozen=True)
class EmbeddedChunk:
    """Immutable container for a chunk paired with its embedding vector.

    Final output of the Phase 4 pipeline, consumed by the Phase 5
    serialiser to produce :class:`HarvestRecord` JSONL seed data.

    Fields
    ------
    chunk_id      : propagated from :class:`ChunkedDocument`
    source_id     : propagated from :class:`ChunkedDocument`
    url           : propagated from :class:`ChunkedDocument`
    chunk_index   : propagated from :class:`ChunkedDocument`
    text          : propagated chunk text
    token_count   : propagated token count
    title         : propagated document title
    authors       : propagated author tuple
    published_date: propagated publication date or ``None``
    language      : propagated language tag or ``None``
    embedding     : dense float vector produced by the embedder model
    embedding_dim : length of the embedding vector
    model_name    : identifier of the embedding model used
    embedded_at   : ISO-8601 UTC timestamp of the embedding operation
    """

    chunk_id: str
    source_id: str
    url: str
    chunk_index: int
    text: str
    token_count: int
    title: str
    authors: tuple[str, ...]
    published_date: str | None
    language: str | None
    embedding: tuple[float, ...]
    embedding_dim: int
    model_name: str
    embedded_at: str
