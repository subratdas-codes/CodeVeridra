"""Offline vector arithmetic, provider checks, and the D1-to-D2 handoff."""

import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.embeddings.encoder import (
    EncoderSpec,
    FakeEncoder,
    TextEncoder,
    cosine_similarity,
    dot_product,
    magnitude,
    normalize,
)
from src.retrieval.chunking import chunk_file
from src.schemas.repository import CommitRef, SourceFile


class StubEncoder(TextEncoder):
    spec = EncoderSpec("stub", "r1", 2)

    def __init__(self, rows: Sequence[Sequence[float]]) -> None:
        self.provider = Mock(return_value=rows)

    def _encode_batch(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self.provider(texts)


@pytest.fixture
def chunks():
    revision = CommitRef(repo_id="synthetic/billing", commit="1" * 40)
    file = SourceFile(
        file_id=revision.file_id_for("billing.py"),
        revision=revision,
        path="billing.py",
        line_count=4,
    )
    source = "def charge(ready):\r\n\tif ready:\r\n\t\tsend()\r\n# EOF"
    return chunk_file(file, source, chunk_size=2, overlap=0)


def test_manual_vector_arithmetic():
    assert dot_product([2, 3], [4, -1]) == 5
    assert magnitude([3, 4]) == 5
    assert normalize([3, 4]) == pytest.approx((0.6, 0.8))
    assert cosine_similarity([3, 4], [4, 3]) == pytest.approx(24 / 25)
    assert cosine_similarity([1, 0], [-1, 0]) == -1
    assert cosine_similarity([1, 0], [0, 1]) == 0
    assert dot_product([0, 0], [1, -2]) == magnitude([0, 0]) == 0


@pytest.mark.parametrize("value", [math.ulp(0.0), 1e-300, 1e300, sys.float_info.max])
def test_unit_direction_is_stable_at_extreme_scales(value):
    assert normalize([value, -value]) == pytest.approx((2**-0.5, -(2**-0.5)))
    assert cosine_similarity([value, -value], [1, -1]) == pytest.approx(1)


@pytest.mark.parametrize("value", [True, "1", None, 1j])
def test_reject_nonnumeric_components(value):
    with pytest.raises(TypeError, match="components"):
        dot_product([1, value], [1, 2])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10**400])
def test_reject_nonfinite_components(value):
    with pytest.raises(ValueError, match="finite"):
        normalize([value])


@pytest.mark.parametrize("values", [[], "", "12", b"12", bytearray(b"12")])
def test_reject_empty_vectors_and_text_as_vectors(values):
    with pytest.raises(ValueError, match="numeric sequence"):
        magnitude(values)


@pytest.mark.parametrize("operation", [dot_product, cosine_similarity])
def test_dimension_mismatch(operation):
    with pytest.raises(ValueError, match="dimensions"):
        operation([1, 2], [1])


def test_zero_vector_has_no_direction():
    with pytest.raises(ValueError, match="zero vector"):
        normalize([0, 0])
    with pytest.raises(ValueError, match="zero vector"):
        cosine_similarity([1, 0], [0, 0])


def test_arithmetic_overflow():
    with pytest.raises(ValueError, match="finite float"):
        magnitude([sys.float_info.max] * 2)
    for factors in ([2, 2], [1, 1], [2, -2]):
        with pytest.raises(ValueError, match="finite float"):
            dot_product([sys.float_info.max] * 2, factors)


@pytest.mark.parametrize("dimension", [0, -1, True, 2.5])
def test_invalid_dimension(dimension):
    with pytest.raises(ValueError, match="dimension"):
        EncoderSpec("stub", "r1", dimension)


@pytest.mark.parametrize(("model", "revision"), [(" ", "v1"), ("model", "")])
def test_require_model_identity(model, revision):
    with pytest.raises(ValueError, match="model and revision"):
        EncoderSpec(model, revision, 2)


def test_chunk_batch_calls_provider_once_in_order(chunks):
    encoder = StubEncoder([[3, 4], [-5, 0]])
    ordered = chunks[::-1]
    records = encoder.encode_chunks(ordered)
    encoder.provider.assert_called_once_with([chunk.text for chunk in ordered])
    assert [r.chunk_id for r in records] == [chunk.chunk_id for chunk in ordered]
    assert [r.vector for r in records] == [(0.6, 0.8), (-1.0, 0.0)]
    assert all(r.spec == EncoderSpec("stub", "r1", 2) for r in records)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "one vector"),
        ([[1, 0]] * 3, "one vector"),
        ([[1, 0], [1]], "dimension"),
        ([[1, 0], [0, 0]], "zero vector"),
        ([[1, 0], [math.nan, 1]], "finite"),
    ],
)
def test_malformed_provider_batch(chunks, rows, message):
    with pytest.raises(ValueError, match=message):
        StubEncoder(rows).encode_chunks(chunks)


def test_empty_batch_skips_provider():
    encoder = StubEncoder([])
    assert encoder.encode_chunks([]) == []
    encoder.provider.assert_not_called()


@pytest.mark.parametrize("text", ["", "  \r\n", b"text", None])
def test_blank_or_invalid_queries_skip_provider(text):
    encoder = StubEncoder([])
    with pytest.raises(ValueError, match="nonblank text"):
        encoder.encode_text(text)
    encoder.provider.assert_not_called()


def test_d1_to_d2_matches_single_encoding(chunks):
    encoder = FakeEncoder()
    rows = encoder.encode_chunks(chunks)
    assert [(c.location.start_line, c.location.end_line) for c in chunks] == [
        (1, 2),
        (3, 4),
    ]
    assert [row.chunk_id for row in rows] == [c.chunk_id for c in chunks]
    assert rows[0].chunk_id != rows[1].chunk_id
    assert rows[0].vector != rows[1].vector
    for chunk, row in zip(chunks, rows, strict=True):
        assert row.vector == encoder.encode_text(chunk.text)
        assert len(row.vector) == row.spec.dimension == 16
        assert row.spec.normalization == "l2"
        assert magnitude(row.vector) == pytest.approx(1, abs=1e-12)
    assert encoder.encode_chunks([chunks[1], chunks[0], chunks[1]]) == [
        rows[1],
        rows[0],
        rows[1],
    ]


def test_fake_encoder_preserves_suffix_whitespace_and_unicode():
    prefix = "  send('π')\r\n" * 2000
    inputs = [prefix, prefix + "x", prefix + " ", prefix.replace("\r\n", "\n")]
    assert len({FakeEncoder().encode_text(text) for text in inputs}) == len(inputs)


def test_fake_revision_has_stable_reference_vector():
    # BLAKE2b-128 of the six literal UTF-8 bytes in send().
    digest = bytes.fromhex("efa4cf234274caa38d475315a57d6a75")
    expected = normalize([2 * byte - 255 for byte in digest])
    encoder = FakeEncoder()
    assert encoder.spec == EncoderSpec("fake-blake2b", "v1", 16)
    assert encoder.encode_text("send()") == expected


def test_fake_encoder_stable_across_hash_seeds():
    script = (
        "import json; from src.embeddings.encoder import FakeEncoder; "
        "print(json.dumps(FakeEncoder().encode_text('send()')))"
    )
    expected = list(FakeEncoder().encode_text("send()"))
    for seed in ("11", "73"):
        output = subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        )
        assert json.loads(output) == expected
