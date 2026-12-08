from uuid import UUID

import pytest
from pydantic import ValidationError

from src.schemas.repository import SourceLocation
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    chunk_id_for,
    validate_chunk,
    validate_retrieval_runs,
)


def build_chunk(span, text="send()", version="lines-v1"):
    return CodeChunk(
        chunk_id=chunk_id_for(span, version),
        location=span,
        text=text,
        chunker_version=version,
    )


def result(chunk, **fields):
    data = {
        "chunk_id": chunk.chunk_id,
        "query_id": UUID(int=1),
        "run_id": UUID(int=2),
        "method": "bm25",
        "scorer": "v1",
        "rank": 1,
        "raw_score": 8.2,
    }
    return RetrievalResult(**{**data, **fields})


def test_chunk_identity_and_round_trip(full_span, source_data, source_file):
    chunk = build_chunk(full_span, text=source_data["source_texts"][full_span.file_id])
    assert chunk.chunk_id == "dc5387d680c18bdabf73efb6601897c9"
    assert chunk.chunk_id != build_chunk(full_span, version="lines-v2").chunk_id
    restored = CodeChunk.model_validate_json(chunk.model_dump_json())
    assert restored == chunk
    validate_chunk(restored, source_file.revision, **source_data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("chunk_id", "invalid"),
        ("chunk_id", "a" * 32),
        ("chunker_version", " "),
        ("text", " \r\n\t"),
        ("unknown", 1),
    ],
)
def test_invalid_chunk_fields(full_span, field, value):
    data = build_chunk(full_span).model_dump()
    with pytest.raises(ValidationError):
        CodeChunk.model_validate({**data, field: value})


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (1, 1, "def charge(ready):\r\n"),
        (2, 3, "\tif ready:\n\t\tsend()  \r"),
        (4, 4, "# EOF"),
    ],
)
def test_exact_inclusive_lines(source_file, source_data, start, end, expected):
    span = SourceLocation(file_id=source_file.file_id, start_line=start, end_line=end)
    chunk = build_chunk(span, expected)
    assert chunk.text == expected
    validate_chunk(chunk, source_file.revision, **source_data)


def test_no_phantom_line_or_unicode_line_split(source_file, source_data, full_span):
    text = "x\u2028y\n\n  \nlast\n"
    source_data["source_texts"][full_span.file_id] = text
    validate_chunk(build_chunk(full_span, text), source_file.revision, **source_data)


@pytest.mark.parametrize(
    "text", ["send()", "def charge(ready):\n\tif ready:\n\t\tsend()  \n# EOF"]
)
def test_source_content_mismatch(full_span, source_data, source_file, text):
    with pytest.raises(ValueError, match="chunk text differs"):
        validate_chunk(
            build_chunk(full_span, text), source_file.revision, **source_data
        )


@pytest.mark.parametrize(
    ("method", "score"),
    [
        ("bm25", 52),
        ("cosine", -1),
        ("cosine", -0.4),
        ("cosine", 1),
        ("graph", None),
        ("graph", -22),
        ("reranker", -120),
        ("rrf", 0.024),
    ],
)
def test_score_semantics_and_json(full_span, method, score):
    fields = {} if score is None else {"raw_score": score}
    record = RetrievalResult(
        query_id=str(UUID(int=1)),
        run_id=UUID(int=2),
        chunk_id=build_chunk(full_span).chunk_id,
        method=method,
        scorer="model-v1",
        rank=1,
        **fields,
    )
    assert record.method is RetrievalMethod(method)
    assert record.raw_score == score
    assert RetrievalResult.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize("method", ["bm25", "cosine", "reranker", "rrf"])
def test_missing_scores(full_span, method):
    data = result(build_chunk(full_span), method=method, raw_score=0.5).model_dump(
        exclude={"raw_score"}
    )
    with pytest.raises(ValidationError, match="raw_score"):
        RetrievalResult.model_validate(data)


@pytest.mark.parametrize(
    "fields",
    [
        {"rank": True},
        {"rank": False},
        {"rank": 0},
        {"rank": -2},
        {"rank": 1.0},
        {"rank": "1"},
        {"raw_score": True},
        {"raw_score": False},
        {"raw_score": float("nan")},
        {"raw_score": float("inf")},
        {"raw_score": -float("inf")},
        {"method": "cosine", "raw_score": 1.01},
        {"method": "cosine", "raw_score": -1.01},
        {"scorer": " \n"},
        {"method": "other"},
        {"query_id": "bad"},
        {"run_id": "bad"},
        {"chunk_id": "bad"},
        {"unexpected": 1},
    ],
)
def test_invalid_result(full_span, fields):
    with pytest.raises(ValidationError):
        result(build_chunk(full_span), **fields)


def test_interleaved_runs(full_span):
    first, second = build_chunk(full_span), build_chunk(full_span, version="v2")
    records = [
        result(first),
        result(first, run_id=UUID(int=3), method="rrf", raw_score=0.04),
        result(second, rank=2),
    ]
    validate_retrieval_runs(
        iter(records), chunks={c.chunk_id: c for c in [first, second]}
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rank": 1}, "duplicate rank"),
        ({"query_id": UUID(int=99)}, "inconsistent query"),
        ({"method": "graph"}, "inconsistent query"),
        ({"scorer": "v2"}, "inconsistent query"),
    ],
)
def test_run_conflicts(full_span, changes, message):
    first, second = build_chunk(full_span), build_chunk(full_span, version="v2")
    records = [result(first), result(second, **{"rank": 2, **changes})]
    with pytest.raises(ValueError, match=message):
        validate_retrieval_runs(
            records, chunks={c.chunk_id: c for c in (first, second)}
        )


def test_duplicate_chunk_in_run(full_span):
    chunk = build_chunk(full_span)
    with pytest.raises(ValueError, match="duplicate chunk"):
        validate_retrieval_runs(
            [result(chunk), result(chunk, rank=2)], chunks={chunk.chunk_id: chunk}
        )


@pytest.mark.parametrize("misindexed", [True, False])
def test_unknown_chunk(full_span, misindexed):
    chunk = build_chunk(full_span)
    chunks = (
        {chunk.chunk_id: build_chunk(full_span, version="v2")} if misindexed else {}
    )
    with pytest.raises(ValueError, match="unknown or misindexed chunk"):
        validate_retrieval_runs([result(chunk)], chunks=chunks)
