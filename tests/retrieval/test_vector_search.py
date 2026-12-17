"""Controlled cosine rankings and pinned D1-to-D3 handoffs."""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar
from unittest.mock import Mock
from uuid import UUID

import pytest

from src.embeddings.encoder import EncoderSpec, FakeEncoder, TextEncoder
from src.retrieval.chunking import chunk_file
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.generation import UserQuery
from src.schemas.repository import CommitRef, SourceFile
from src.schemas.retrieval import RetrievalMethod, validate_retrieval_runs

REVISION = CommitRef(repo_id="synthetic/vectors", commit="a" * 40)
QUESTION = UserQuery(query_id=UUID(int=7), revision=REVISION, text="direction?")


class ControlledEncoder(TextEncoder):
    spec = EncoderSpec("fixture", "v1", 2)
    directions: ClassVar[dict[str, tuple[int, int]]] = {
        "up\n": (0, 1),
        "right\n": (1, 0),
        "also_right\n": (1, 0),
        "slant\n": (3, 4),
        "left\n": (-1, 0),
        QUESTION.text: (1, 0),
    }

    def _encode_batch(self, texts: Sequence[str]) -> list[tuple[int, int]]:
        return [self.directions[text] for text in texts]


def corpus_for(revision=REVISION):
    files, texts, chunks = {}, {}, []
    for path, lines in [
        ("First.py", ["up\n", "right\n"]),
        ("first.py", ["also_right\n", "slant\n", "left\n"]),
    ]:
        file = SourceFile(
            revision=revision,
            file_id=revision.file_id_for(path),
            path=path,
            line_count=len(lines),
        )
        files[file.file_id] = file
        texts[file.file_id] = "".join(lines)
        chunks.extend(chunk_file(file, texts[file.file_id], chunk_size=1, overlap=0))
    return {"chunks": chunks, "files": files, "source_texts": texts}


@pytest.fixture
def corpus():
    return corpus_for()


@pytest.fixture
def rows(corpus):
    return ControlledEncoder().encode_chunks(corpus["chunks"])


def build(rows, corpus):
    return ExactVectorIndex(REVISION, ControlledEncoder.spec, rows, **corpus)


def ranking(hits):
    return [(hit.chunk_id, hit.rank, hit.raw_score) for hit in hits]


def test_ranked_cosines_resolve_to_pinned_chunks_and_independent_runs(corpus, rows):
    encoder = ControlledEncoder()
    first_index = build(reversed(rows), corpus)
    ids = {chunk.text: chunk.chunk_id for chunk in corpus["chunks"]}
    expected = sorted([ids["right\n"], ids["also_right\n"]]) + [
        ids["slant\n"],
        ids["up\n"],
        ids["left\n"],
    ]
    first = first_index.search(QUESTION, encoder, top_k=100)
    assert [r.chunk_id for r in first] == expected
    assert [r.rank for r in first] == list(range(1, 6))
    assert [r.raw_score for r in first] == pytest.approx([1, 1, 0.6, 0, -1])
    assert all(
        r.method == RetrievalMethod.COSINE and r.query_id == QUESTION.query_id
        for r in first
    )
    assert len({r.run_id for r in first}) == len({r.scorer for r in first}) == 1
    validate_retrieval_runs(first, chunks={c.chunk_id: c for c in corpus["chunks"]})
    second = first_index.search(QUESTION, encoder, top_k=3)
    assert ranking(second) == ranking(first[:3])
    assert second[0].run_id != first[0].run_id
    assert second[0].scorer == first[0].scorer
    assert (
        build(rows, corpus).search(QUESTION, encoder, top_k=1)[0].chunk_id
        == expected[0]
    )


@pytest.mark.parametrize("k", [True, False, 0, -1, 1.0, "2", None])
def test_invalid_k_even_on_empty_index(k):
    empty = build([], {"chunks": [], "files": {}, "source_texts": {}})
    with pytest.raises(ValueError, match="top_k"):
        empty.search(QUESTION, ControlledEncoder(), top_k=k)


def test_empty_index_skips_encoding_and_round_trips():
    corpus = {"chunks": [], "files": {}, "source_texts": {}}
    encoder = Mock(spec=TextEncoder)
    encoder.spec = ControlledEncoder.spec
    empty = ExactVectorIndex.from_json(
        build([], corpus).to_json(), REVISION, encoder.spec, **corpus
    )
    assert empty.search(QUESTION, encoder, top_k=1) == []
    encoder.encode_text.assert_not_called()


@pytest.mark.parametrize(
    "revision",
    [
        CommitRef(repo_id="other/repo", commit=REVISION.commit),
        CommitRef(repo_id=REVISION.repo_id, commit="b" * 40),
    ],
)
def test_snapshot_checked_on_build_load_and_query(corpus, rows, revision):
    index = build(rows, corpus)
    foreign = corpus_for(revision)
    foreign_rows = ControlledEncoder().encode_chunks(foreign["chunks"])
    with pytest.raises(ValueError, match="snapshot"):
        build(foreign_rows, foreign)
    with pytest.raises(ValueError, match="snapshot"):
        ExactVectorIndex.from_json(
            index.to_json(), revision, ControlledEncoder.spec, **foreign
        )
    query = UserQuery(
        query_id=QUESTION.query_id, revision=revision, text="must not reach encoder"
    )
    with pytest.raises(ValueError, match="snapshot"):
        index.search(query, ControlledEncoder(), top_k=1)


def test_validated_index_owns_mapping(corpus, rows):
    index = build(rows, corpus)
    expected = ranking(index.search(QUESTION, ControlledEncoder(), top_k=5))
    rows.clear()
    for value in corpus.values():
        value.clear()
    assert ranking(index.search(QUESTION, ControlledEncoder(), top_k=5)) == expected


def test_reject_duplicate_and_incomplete_mapping(corpus, rows):
    with pytest.raises(ValueError, match="duplicate chunk ID in corpus"):
        build(rows, {**corpus, "chunks": corpus["chunks"] * 2})
    with pytest.raises(ValueError, match="duplicate chunk ID in embeddings"):
        build([*rows, rows[0]], corpus)
    with pytest.raises(ValueError, match="missing its embedding"):
        build(rows[1:], corpus)
    with pytest.raises(ValueError, match="no matching chunk"):
        build(rows, {**corpus, "chunks": corpus["chunks"][1:]})


def test_source_validation(corpus, rows):
    with pytest.raises(ValueError, match="unknown source file"):
        build(rows, {**corpus, "files": {}})
    with pytest.raises(ValueError, match="source text is unavailable"):
        build(rows, {**corpus, "source_texts": {}})
    texts = corpus["source_texts"].copy()
    texts[REVISION.file_id_for("First.py")] = "up\nstale\n"
    with pytest.raises(ValueError, match="chunk text differs"):
        build(rows, {**corpus, "source_texts": texts})


@dataclass(frozen=True)
class RawSpec(EncoderSpec):
    normalization: str = "none"


@pytest.mark.parametrize(
    "spec",
    [
        EncoderSpec("different", "v1", 2),
        EncoderSpec("fixture", "v2", 2),
        EncoderSpec("fixture", "v1", 3),
        RawSpec("fixture", "v1", 2),
    ],
)
def test_incompatible_encoder_spaces(corpus, rows, spec):
    with pytest.raises(ValueError, match="embedding encoder"):
        build([replace(rows[0], spec=spec), *rows[1:]], corpus)
    encoder = ControlledEncoder()
    encoder.spec = spec
    with pytest.raises(ValueError, match="query encoder"):
        build(rows, corpus).search(QUESTION, encoder, top_k=1)


def test_reject_unsupported_normalization_even_on_empty_index():
    with pytest.raises(ValueError, match="L2"):
        ExactVectorIndex(
            REVISION,
            RawSpec("fixture", "v1", 2),
            [],
            chunks=[],
            files={},
            source_texts={},
        )


@pytest.mark.parametrize(
    ("vector", "error", "message"),
    [
        ((), ValueError, "dimension"),
        ((1,), ValueError, "dimension"),
        ((0, 0), ValueError, "unit vector"),
        ((2, 0), ValueError, "unit vector"),
        ((math.nan, 0), ValueError, "finite"),
        ((math.inf, 1), ValueError, "finite"),
        ((True, 0), TypeError, "components"),
    ],
)
def test_bad_vectors_rejected_at_document_and_query_boundaries(
    corpus, rows, vector, error, message
):
    with pytest.raises(error, match=message):
        build([replace(rows[0], vector=vector), *rows[1:]], corpus)
    encoder = Mock(spec=TextEncoder)
    encoder.spec = ControlledEncoder.spec
    encoder.encode_text.return_value = vector
    with pytest.raises(error, match=message):
        build(rows, corpus).search(QUESTION, encoder, top_k=1)


def test_save_and_load_preserve_scores_and_allow_new_runs(tmp_path, corpus, rows):
    original = build(rows, corpus)
    data = original.to_json()
    assert data == build(reversed(rows), corpus).to_json()
    path = tmp_path / "fixture.json"
    path.write_text(data, encoding="utf-8")
    restored = ExactVectorIndex.from_json(
        path.read_bytes(), REVISION, ControlledEncoder.spec, **corpus
    )
    before = original.search(QUESTION, ControlledEncoder(), top_k=5)
    after = restored.search(QUESTION, ControlledEncoder(), top_k=5)
    assert ranking(before) == ranking(after)
    assert before[0].run_id != after[0].run_id
    assert before[0].scorer == after[0].scorer


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dimension", True),
        ("dimension", 3),
        ("model", "wrong"),
        ("revision", "old"),
        ("normalization", "none"),
        ("unknown", "unexpected"),
    ],
)
def test_reject_stale_or_malformed_saved_metadata(corpus, rows, field, value):
    saved = json.loads(build(rows, corpus).to_json())
    saved["encoder"][field] = value
    with pytest.raises(ValueError):
        ExactVectorIndex.from_json(
            json.dumps(saved), REVISION, ControlledEncoder.spec, **corpus
        )


@pytest.mark.parametrize(
    "problem",
    [
        "format",
        "missing format",
        "missing row",
        "duplicate row",
        "wrong id",
        "invalid vector",
    ],
)
def test_reject_broken_saved_index(corpus, rows, problem):
    saved = json.loads(build(rows, corpus).to_json())
    match problem:
        case "format":
            saved["format"] = "other-v1"
        case "missing format":
            del saved["format"]
        case "missing row":
            saved["rows"].pop()
        case "duplicate row":
            saved["rows"].append(saved["rows"][0])
        case "wrong id":
            saved["rows"][0]["chunk_id"] = "0" * 32
        case "invalid vector":
            saved["rows"][0]["vector"] = [0, 0]
    with pytest.raises(ValueError):
        ExactVectorIndex.from_json(
            json.dumps(saved), REVISION, ControlledEncoder.spec, **corpus
        )


def test_d1_d2_d3_handoff(corpus):
    encoder = FakeEncoder()
    chunks = corpus["chunks"]
    index = ExactVectorIndex(
        REVISION, encoder.spec, encoder.encode_chunks(chunks), **corpus
    )
    query = UserQuery(
        query_id=QUESTION.query_id, revision=REVISION, text=chunks[0].text
    )
    hits = index.search(query, encoder, top_k=len(chunks))
    validate_retrieval_runs(hits, chunks={c.chunk_id: c for c in chunks})
    assert {hit.chunk_id for hit in hits} == {c.chunk_id for c in chunks}
    assert next(
        hit.raw_score for hit in hits if hit.chunk_id == chunks[0].chunk_id
    ) == pytest.approx(1)
    assert [hit.raw_score for hit in hits] == sorted(
        (h.raw_score for h in hits), reverse=True
    )
