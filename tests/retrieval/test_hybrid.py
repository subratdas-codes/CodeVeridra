"""Hand-calculated BM25 and RRF fixtures and the offline hybrid handoff."""

import math
from sys import float_info
from uuid import UUID

import pytest
from pydantic import ValidationError

from src.embeddings.encoder import FakeEncoder
from src.retrieval.chunking import chunk_file
from src.retrieval.hybrid import BM25Index, tokenize
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.generation import UserQuery
from src.schemas.repository import CommitRef, SourceFile
from src.schemas.retrieval import RetrievalResult, validate_retrieval_runs

PIN = CommitRef(repo_id="synthetic/hybrid", commit="1" * 40)


def query(text="alpha", revision=PIN):
    return UserQuery(query_id=UUID(int=1), text=text, revision=revision)


def corpus(
    lines=("alpha alpha rare\n", "alpha filler\n", "filler filler filler filler\n"),
    revision=PIN,
):
    file = SourceFile(
        file_id=revision.file_id_for("Terms.py"),
        path="Terms.py",
        revision=revision,
        line_count=len(lines),
    )
    text = "".join(lines)
    return {
        "chunks": chunk_file(file, text, chunk_size=1, overlap=0),
        "files": {file.file_id: file},
        "source_texts": {file.file_id: text},
    }


@pytest.fixture
def data():
    return corpus()


def hit(chunk, method, rank, score, **overrides):
    fields = {
        "chunk_id": chunk.chunk_id,
        "method": method,
        "rank": rank,
        "raw_score": score,
        "query_id": UUID(int=1),
        "run_id": UUID(int=2 if method == "bm25" else 3),
        "scorer": f"{method}-fixture-v1",
    }
    return RetrievalResult(**(fields | overrides))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("send_invoice", ["send_invoice", "send", "invoice"]),
        ("sendInvoice", ["sendInvoice", "sendinvoice", "send", "invoice"]),
        (
            "XMLHttpRequest2",
            ["XMLHttpRequest2", "xmlhttprequest2", "xml", "http", "request", "2"],
        ),
        ("__init__()", ["__init__", "init"]),
        ("parse_Δ42", ["parse_Δ42", "parse_δ42", "parse", "δ", "42"]),
        ("pkg.fn(x != y) -> int", ["pkg", "fn", "x", "!=", "y", "->", "int"]),
        ("a a a_a", ["a", "a", "a_a", "a"]),
        ("?!", []),
        ("", []),
    ],
)
def test_tokenizer(text, expected):
    assert tokenize(text) == expected


def test_exact_identifier_and_part_matching():
    data = corpus(("sendInvoice\n", "send_invoice\n", "invoice\n"))
    index = BM25Index(PIN, **data)
    for chunk in data["chunks"]:
        result = index.search(query(chunk.text))
        assert result[0].chunk_id == chunk.chunk_id
    assert len(index.search(query("invoice"))) == 3


def test_bm25_hand_calculation_with_term_frequency_and_length(data):
    a, b, _ = data["chunks"]
    index = BM25Index(PIN, **data)
    # N=3, average length=3, df(alpha)=2, df(rare)=1.
    common_idf, rare_idf = math.log(1.6), math.log(8 / 3)
    for text in ("alpha rare", "alpha rare alpha"):
        hits = index.search(query(text))
        assert [h.chunk_id for h in hits] == [a.chunk_id, b.chunk_id]
        assert [h.raw_score for h in hits] == pytest.approx(
            [
                common_idf * (2 * 2.2 / 3.2) + rare_idf,
                common_idf * (2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / 3))),
            ]
        )
        assert [h.rank for h in hits] == [1, 2]
        assert len({h.run_id for h in hits}) == 1
        assert all(h.method == "bm25" and h.query_id == query().query_id for h in hits)
    assert index.search(query("rare"))[0].chunk_id == a.chunk_id


@pytest.mark.parametrize(
    ("k1", "b", "expected_tf"), [(0, 1, 1), (1, 0, 4 / 3), (float_info.max, 1, 2)]
)
def test_bm25_parameter_endpoints(data, k1, b, expected_tf):
    hits = BM25Index(PIN, **data, k1=k1, b=b).search(query())
    score = next(h.raw_score for h in hits if h.chunk_id == data["chunks"][0].chunk_id)
    assert score == pytest.approx(math.log(1.6) * expected_tf)


def test_lexical_ties_stable_at_cutoff():
    data = corpus(("same\n", "same\n", "other\n"))
    ordered = sorted(c.chunk_id for c in data["chunks"][:2])
    for chunks in (data["chunks"], reversed(data["chunks"])):
        index = BM25Index(PIN, **(data | {"chunks": chunks}))
        assert [r.chunk_id for r in index.search(query("same"), top_k=1)] == ordered[:1]
        assert [r.chunk_id for r in index.search(query("same"), top_k=99)] == ordered


@pytest.mark.parametrize("lines", [(), ("#\n", "()\n"), ("some_code\n",)])
def test_empty_corpus_and_empty_matches(lines):
    index = BM25Index(PIN, **corpus(lines))
    assert index.search(query("absent")) == []
    assert index.search(query("?!")) == []
    assert index.fuse(query(), [], []) == []
    with pytest.raises(ValidationError):
        query(" \t")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("k1", -1),
        ("k1", True),
        ("k1", math.inf),
        ("k1", math.nan),
        ("k1", 10**400),
        ("b", 1.01),
        ("b", -0.1),
        ("b", "0.75"),
    ],
)
def test_invalid_bm25_parameters(data, name, value):
    with pytest.raises(ValueError, match=name):
        BM25Index(PIN, **data, **{name: value})


@pytest.mark.parametrize("value", [0, False, -1, 1.5])
def test_invalid_top_k(data, value):
    index = BM25Index(PIN, **data)
    with pytest.raises(ValueError, match="top_k"):
        index.search(query(), top_k=value)
    with pytest.raises(ValueError, match="top_k"):
        index.fuse(query(), [], [], top_k=value)


@pytest.mark.parametrize("value", [-1, True, 1.5, 10**400])
def test_invalid_rrf_constant(data, value):
    with pytest.raises(ValueError, match="rrf_k"):
        BM25Index(PIN, **data).fuse(query(), [], [], rrf_k=value)


def test_rrf_hand_calculation_uses_ranks_only(data):
    a, b, c = data["chunks"]
    index = BM25Index(PIN, **data)
    cosine = [hit(b, "cosine", 1, -0.1), hit(c, "cosine", 2, -0.9)]
    for high_score in (10, 1e200):
        lexical = [hit(a, "bm25", 1, high_score), hit(b, "bm25", 2, 0.01)]
        fused = index.fuse(query(), lexical, cosine)
        assert [h.chunk_id for h in fused] == [b.chunk_id, a.chunk_id, c.chunk_id]
        assert [h.raw_score for h in fused] == pytest.approx(
            [1 / 62 + 1 / 61, 1 / 61, 1 / 62]
        )
        assert [h.rank for h in fused] == [1, 2, 3]
        assert all(h.method == "rrf" and h.query_id == query().query_id for h in fused)
        validate_retrieval_runs(
            [*lexical, *cosine, *fused], chunks={c.chunk_id: c for c in data["chunks"]}
        )


def test_rrf_disjoint_tie_empty_and_paginated_runs(data):
    a, b, _ = data["chunks"]
    index = BM25Index(PIN, **data)
    left, right = [hit(a, "bm25", 1, 4)], [hit(b, "cosine", 1, -1)]
    fused = index.fuse(query(), left, right, rrf_k=0)
    assert [r.chunk_id for r in fused] == sorted([a.chunk_id, b.chunk_id])
    assert [r.raw_score for r in fused] == [1, 1]
    assert (
        index.fuse(query(), left, right, rrf_k=0, top_k=1)[0].chunk_id
        == fused[0].chunk_id
    )
    assert index.fuse(query(), [], right)[0].chunk_id == b.chunk_id
    page = [hit(a, "bm25", 5, 0.1), hit(b, "bm25", 3, 0.3)]
    assert [
        r.raw_score for r in index.fuse(query(), page, [], rrf_k=0)
    ] == pytest.approx([1 / 3, 1 / 5])


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate chunk",
        "duplicate rank",
        "wrong query",
        "wrong method",
        "two runs",
        "reused run",
        "inconsistent scorer",
        "unknown chunk",
        "invalid rank",
        "nonfinite score",
    ],
)
def test_reject_invalid_fusion_inputs(data, problem):
    a, b, _ = data["chunks"]
    lexical = [hit(a, "bm25", 1, 5)]
    cosine = [hit(b, "cosine", 1, 0.1)]
    match problem:
        case "duplicate chunk":
            lexical.append(hit(a, "bm25", 2, 1))
        case "duplicate rank":
            lexical.append(hit(b, "bm25", 1, 1))
        case "wrong query":
            lexical = [hit(a, "bm25", 1, 1, query_id=UUID(int=9))]
        case "wrong method":
            lexical = [hit(a, "graph", 1, 1, run_id=UUID(int=8))]
        case "two runs":
            lexical.append(hit(b, "bm25", 2, 1, run_id=UUID(int=8)))
        case "reused run":
            cosine = [hit(b, "cosine", 1, 1, run_id=lexical[0].run_id)]
        case "inconsistent scorer":
            lexical.append(hit(b, "bm25", 2, 1, scorer="other"))
        case "unknown chunk":
            lexical = [hit(a, "bm25", 1, 1, chunk_id="0" * 32)]
        case "invalid rank":
            lexical = [lexical[0].model_copy(update={"rank": 0})]
        case "nonfinite score":
            lexical = [lexical[0].model_copy(update={"raw_score": math.nan})]
    with pytest.raises(ValueError):
        BM25Index(PIN, **data).fuse(query(), lexical, cosine)


@pytest.mark.parametrize(
    "other",
    [
        CommitRef(repo_id="foreign", commit=PIN.commit),
        CommitRef(repo_id=PIN.repo_id, commit="b" * 40),
    ],
)
def test_snapshot_isolation(data, other):
    foreign = corpus(revision=other)
    index = BM25Index(PIN, **data)
    with pytest.raises(ValueError, match="snapshot"):
        BM25Index(PIN, **foreign)
    with pytest.raises(ValueError, match="snapshot"):
        index.search(query(revision=other))
    with pytest.raises(ValueError, match="snapshot"):
        index.fuse(query(revision=other), [], [])
    with pytest.raises(ValueError, match="chunk"):
        index.fuse(query(), [], [hit(foreign["chunks"][0], "cosine", 1, 1)])
    encoder = FakeEncoder()
    wrong_index = ExactVectorIndex(
        other, encoder.spec, encoder.encode_chunks(foreign["chunks"]), **foreign
    )
    with pytest.raises(ValueError, match="snapshot"):
        index.hybrid_search(query(), wrong_index, encoder)


def test_require_unique_verified_chunks(data):
    with pytest.raises(ValueError, match="duplicate chunk"):
        BM25Index(PIN, **(data | {"chunks": data["chunks"] * 2}))
    with pytest.raises(ValueError, match="differs"):
        BM25Index(
            PIN,
            **(
                data
                | {
                    "source_texts": {
                        PIN.file_id_for("Terms.py"): "wrong\nwrong\nwrong\n"
                    }
                }
            ),
        )


def test_d1_to_d4_reuses_vector_ranking_and_preserves_runs():
    data = corpus(("def sendInvoice():\n", "send_invoice()\n", "unrelated()\n"))
    encoder = FakeEncoder()
    vector = ExactVectorIndex(
        PIN, encoder.spec, encoder.encode_chunks(data["chunks"]), **data
    )
    index = BM25Index(PIN, **data)
    q = query("send_invoice")
    result = index.hybrid_search(q, vector, encoder)
    assert [h.chunk_id for h in result.bm25] == [
        data["chunks"][i].chunk_id for i in (1, 0)
    ]
    direct = vector.search(q, encoder, top_k=5)
    assert [(h.chunk_id, h.raw_score) for h in result.cosine] == [
        (h.chunk_id, h.raw_score) for h in direct
    ]
    batches = (result.bm25, result.cosine, result.fused)
    assert [batch[0].method for batch in batches] == ["bm25", "cosine", "rrf"]
    assert len({batch[0].run_id for batch in batches}) == 3
    assert len(result.fused) == 3
    validate_retrieval_runs(
        [h for batch in batches for h in batch],
        chunks={c.chunk_id: c for c in data["chunks"]},
    )
    again = index.hybrid_search(q, vector, encoder)
    assert {r.run_id for r in (*again.bm25, *again.cosine, *again.fused)}.isdisjoint(
        {batch[0].run_id for batch in batches}
    )
    no_match = index.hybrid_search(query("?!"), vector, encoder, top_k=2)
    assert no_match.bm25 == []
    assert [h.chunk_id for h in no_match.fused] == [h.chunk_id for h in no_match.cosine]
