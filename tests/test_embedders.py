"""Unit tests for harvester.embedders.

The SentenceTransformer model is replaced with a lightweight ``DummyModel``
fixture to ensure zero network calls and fast test execution.
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from harvester.embedders import (
    EmbedderProtocol,
    MiniLMEmbedder,
    _now_iso,
)
from harvester.models import ChunkedDocument, EmbeddedChunk

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_chunk(
    chunk_index: int = 0,
    text: str = "hello world",
    *,
    source_id: str = "src-001",
    url: str = "https://example.com/doc",
    token_count: int = 5,
    title: str = "Test Doc",
    authors: tuple[str, ...] = ("Alice",),
    published_date: str | None = "2025-01-01",
    language: str | None = "en",
) -> ChunkedDocument:
    import hashlib

    chunk_id = hashlib.sha256(f"{url}:{chunk_index}".encode()).hexdigest()
    return ChunkedDocument(
        chunk_id=chunk_id,
        source_id=source_id,
        url=url,
        chunk_index=chunk_index,
        text=text,
        token_count=token_count,
        title=title,
        authors=authors,
        published_date=published_date,
        language=language,
        chunker_name="SemanticChunker",
        chunked_at="2025-01-01T00:00:00+00:00",
    )


def _make_dummy_model(dim: int = 16) -> MagicMock:
    """Return a mock SentenceTransformer that returns fixed-size float32 vectors."""
    mock = MagicMock()

    def encode(texts: list[str], **kwargs: object) -> np.ndarray:
        return np.random.default_rng(seed=42).random(
            (len(texts), dim), dtype=np.float32
        )

    mock.encode.side_effect = encode
    return mock


@pytest.fixture()
def embedder() -> MiniLMEmbedder:
    """MiniLMEmbedder with mocked SentenceTransformer (no network)."""
    with patch(
        "harvester.embedders.SentenceTransformer", return_value=_make_dummy_model()
    ):
        return MiniLMEmbedder(model_name="all-MiniLM-L6-v2", batch_size=4)


# ---------------------------------------------------------------------------
# _now_iso helper
# ---------------------------------------------------------------------------


class TestNowIso:
    def test_returns_string(self) -> None:
        assert isinstance(_now_iso(), str)

    def test_parseable_iso(self) -> None:
        from datetime import datetime

        dt = datetime.fromisoformat(_now_iso())
        assert dt.tzinfo is not None


# ---------------------------------------------------------------------------
# MiniLMEmbedder construction
# ---------------------------------------------------------------------------


class TestMiniLMEmbedderInit:
    def test_model_loaded_on_init(self) -> None:
        mock_model = _make_dummy_model()
        with patch(
            "harvester.embedders.SentenceTransformer", return_value=mock_model
        ) as mock_cls:
            emb = MiniLMEmbedder(model_name="all-MiniLM-L6-v2")
            mock_cls.assert_called_once_with("all-MiniLM-L6-v2")
            assert emb._model is mock_model

    def test_default_model_name(self) -> None:
        with patch("harvester.embedders.SentenceTransformer") as mock_cls:
            mock_cls.return_value = _make_dummy_model()
            emb = MiniLMEmbedder()
            assert emb._model_name == "all-MiniLM-L6-v2"

    def test_custom_batch_size(self) -> None:
        with patch("harvester.embedders.SentenceTransformer") as mock_cls:
            mock_cls.return_value = _make_dummy_model()
            emb = MiniLMEmbedder(batch_size=8)
            assert emb._batch_size == 8

    def test_implements_protocol(self, embedder: MiniLMEmbedder) -> None:
        proto: EmbedderProtocol = embedder
        assert callable(proto.embed)


# ---------------------------------------------------------------------------
# MiniLMEmbedder.embed — basic correctness
# ---------------------------------------------------------------------------


class TestMiniLMEmbedderEmbed:
    def test_returns_iterator(self, embedder: MiniLMEmbedder) -> None:
        chunks = iter([_make_chunk()])
        result = embedder.embed(chunks)
        assert isinstance(result, Iterator)

    def test_single_chunk_produces_single_embedded(
        self, embedder: MiniLMEmbedder
    ) -> None:
        results = list(embedder.embed(iter([_make_chunk()])))
        assert len(results) == 1

    def test_returns_embedded_chunk_type(self, embedder: MiniLMEmbedder) -> None:
        result = next(embedder.embed(iter([_make_chunk()])))
        assert isinstance(result, EmbeddedChunk)

    def test_embedding_is_tuple(self, embedder: MiniLMEmbedder) -> None:
        result = next(embedder.embed(iter([_make_chunk()])))
        assert isinstance(result.embedding, tuple)

    def test_embedding_dim_matches_vector_length(
        self, embedder: MiniLMEmbedder
    ) -> None:
        result = next(embedder.embed(iter([_make_chunk()])))
        assert result.embedding_dim == len(result.embedding)

    def test_embedding_values_are_floats(self, embedder: MiniLMEmbedder) -> None:
        result = next(embedder.embed(iter([_make_chunk()])))
        assert all(isinstance(v, float) for v in result.embedding)

    def test_chunk_id_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk()
        result = next(embedder.embed(iter([chunk])))
        assert result.chunk_id == chunk.chunk_id

    def test_source_id_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(source_id="proj-42")
        result = next(embedder.embed(iter([chunk])))
        assert result.source_id == "proj-42"

    def test_url_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(url="https://arxiv.org/abs/2312.10997")
        result = next(embedder.embed(iter([chunk])))
        assert result.url == "https://arxiv.org/abs/2312.10997"

    def test_chunk_index_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(chunk_index=5)
        result = next(embedder.embed(iter([chunk])))
        assert result.chunk_index == 5

    def test_text_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(text="Some important text.")
        result = next(embedder.embed(iter([chunk])))
        assert result.text == "Some important text."

    def test_token_count_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(token_count=42)
        result = next(embedder.embed(iter([chunk])))
        assert result.token_count == 42

    def test_title_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(title="Big Paper")
        result = next(embedder.embed(iter([chunk])))
        assert result.title == "Big Paper"

    def test_authors_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(authors=("Alice", "Bob"))
        result = next(embedder.embed(iter([chunk])))
        assert result.authors == ("Alice", "Bob")

    def test_published_date_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(published_date="2025-03-01")
        result = next(embedder.embed(iter([chunk])))
        assert result.published_date == "2025-03-01"

    def test_language_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(language="de")
        result = next(embedder.embed(iter([chunk])))
        assert result.language == "de"

    def test_model_name_stored(self, embedder: MiniLMEmbedder) -> None:
        result = next(embedder.embed(iter([_make_chunk()])))
        assert result.model_name == "all-MiniLM-L6-v2"

    def test_embedded_at_is_iso(self, embedder: MiniLMEmbedder) -> None:
        from datetime import datetime

        result = next(embedder.embed(iter([_make_chunk()])))
        dt = datetime.fromisoformat(result.embedded_at)
        assert dt.tzinfo is not None

    def test_none_language_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(language=None)
        result = next(embedder.embed(iter([chunk])))
        assert result.language is None

    def test_none_published_date_propagated(self, embedder: MiniLMEmbedder) -> None:
        chunk = _make_chunk(published_date=None)
        result = next(embedder.embed(iter([chunk])))
        assert result.published_date is None

    def test_embedded_chunk_is_frozen(self, embedder: MiniLMEmbedder) -> None:
        result = next(embedder.embed(iter([_make_chunk()])))
        with pytest.raises((TypeError, AttributeError)):
            result.chunk_index = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Batching behaviour
# ---------------------------------------------------------------------------


class TestMiniLMEmbedderBatching:
    def test_multiple_chunks_all_embedded(self) -> None:
        mock_model = _make_dummy_model(dim=8)
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder(batch_size=4)
        chunks = [_make_chunk(chunk_index=i) for i in range(10)]
        results = list(emb.embed(iter(chunks)))
        assert len(results) == 10

    def test_encode_called_correct_number_of_times(self) -> None:
        """With batch_size=4 and 10 chunks, encode is called ceil(10/4) = 3 times."""
        mock_model = _make_dummy_model(dim=8)
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder(batch_size=4)
        chunks = [_make_chunk(chunk_index=i) for i in range(10)]
        list(emb.embed(iter(chunks)))
        assert mock_model.encode.call_count == 3

    def test_order_preserved(self) -> None:
        mock_model = _make_dummy_model(dim=8)
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder(batch_size=4)
        chunks = [_make_chunk(chunk_index=i) for i in range(7)]
        results = list(emb.embed(iter(chunks)))
        for i, r in enumerate(results):
            assert r.chunk_index == i

    def test_empty_iterator_yields_nothing(self) -> None:
        mock_model = _make_dummy_model()
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder()
        assert list(emb.embed(iter([]))) == []
        mock_model.encode.assert_not_called()

    def test_single_batch_exact_size(self) -> None:
        """batch_size == number of chunks → exactly one encode call."""
        mock_model = _make_dummy_model(dim=8)
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder(batch_size=5)
        chunks = [_make_chunk(chunk_index=i) for i in range(5)]
        list(emb.embed(iter(chunks)))
        assert mock_model.encode.call_count == 1

    def test_embedding_dim_consistent_across_batch(self) -> None:
        mock_model = _make_dummy_model(dim=16)
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder(batch_size=4)
        chunks = [_make_chunk(chunk_index=i) for i in range(6)]
        results = list(emb.embed(iter(chunks)))
        dims = {r.embedding_dim for r in results}
        assert len(dims) == 1  # all same dimension

    def test_texts_passed_to_encode(self) -> None:
        """Verifies the correct texts are sent to model.encode."""
        mock_model = _make_dummy_model(dim=4)
        with patch("harvester.embedders.SentenceTransformer", return_value=mock_model):
            emb = MiniLMEmbedder(batch_size=10)
        texts = [f"chunk text {i}" for i in range(3)]
        chunks = [_make_chunk(chunk_index=i, text=t) for i, t in enumerate(texts)]
        list(emb.embed(iter(chunks)))
        mock_model.encode.assert_called_once()
        call_texts = mock_model.encode.call_args[0][0]
        assert call_texts == texts
