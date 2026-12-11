"""D6 ordering, trust boundaries and the synthetic guarded-call handoff."""

import math
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock
from uuid import UUID

import pytest

from src.embeddings.encoder import FakeEncoder
from src.retrieval.chunking import chunk_file
from src.retrieval.graph_search import GraphExpansion, GraphRetriever
from src.retrieval.hybrid import BM25Index, HybridResults
from src.retrieval.rerank import FakeScorer, Reranker
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.code import CodeSymbol, ExecutionCondition, SymbolKind, symbol_id_for
from src.schemas.generation import UserQuery
from src.schemas.graph import GraphNode, GraphRelationship
from src.schemas.repository import CommitRef, SourceFile, SourceLocation
from src.schemas.retrieval import (
    RetrievalMethod,
    RetrievalResult,
    validate_retrieval_runs,
)

PIN = CommitRef(repo_id="synthetic/billing", commit="1" * 40)
QUERY = UserQuery(
    query_id=UUID(int=1), revision=PIN, text="ready approved send_invoice"
)
LINES = (
    "def charge():\n",
    "    if ready:\n",
    "        if approved:\n",
    "            send_invoice()\n",
    "def send_invoice():\n",
    "    pass\n",
)


def corpus(revision=PIN):
    text = "".join(LINES)
    file = SourceFile(
        file_id=revision.file_id_for("billing.py"),
        revision=revision,
        path="billing.py",
        line_count=len(LINES),
    )
    lines = chunk_file(file, text, chunk_size=1, overlap=0)
    windows = chunk_file(file, text, chunk_size=3, overlap=2)
    guards = next(c for c in windows if c.location.start_line == 2)
    return {
        "chunks": [*lines, guards],
        "files": {file.file_id: file},
        "source_texts": {file.file_id: text},
    }


def hit(chunk, method, rank, run=1, **overrides):
    fields = {
        "chunk_id": chunk.chunk_id,
        "query_id": QUERY.query_id,
        "method": method,
        "scorer": f"{method}-fixture-v1",
        "rank": rank,
        "run_id": UUID(int=run),
        "raw_score": None if method == "graph" else 1 / rank,
    }
    return RetrievalResult(**(fields | overrides))


def stub(values):
    scorer = Mock()
    scorer.name, scorer.version = "controlled", "v2"
    scorer.score.return_value = values
    return scorer


def test_controlled_signed_scores_shortlist_and_provenance():
    data = corpus()
    a, b, c, d = data["chunks"][:4]
    hybrid = HybridResults(
        [hit(c, "bm25", 1, 3)],
        [hit(a, "cosine", 1, 4)],
        [hit(c, "rrf", 3), hit(b, "rrf", 2), hit(a, "rrf", 1)],
    )
    graph = GraphExpansion([hit(a, "graph", 2, 2), hit(d, "graph", 1, 2)], [])
    before = deepcopy((hybrid, graph))
    scorer = stub([-2.5, -1.0, 8.0])
    engine = Reranker(PIN, **data)

    def run():
        return engine.rerank(
            QUERY, scorer, hybrid=hybrid, graph=graph, shortlist_size=3, top_k=20
        )

    outcome = run()
    scorer.score.assert_called_once_with(QUERY, (a, d, b))
    assert outcome.shortlist == (a.chunk_id, d.chunk_id, b.chunk_id)
    results = outcome.results
    assert [r.chunk_id for r in results] == [b.chunk_id, d.chunk_id, a.chunk_id]
    assert [r.raw_score for r in results] == [8, -1, -2.5]
    assert [r.rank for r in results] == [1, 2, 3]
    assert all(
        r.query_id == QUERY.query_id
        and r.method == "reranker"
        and r.scorer == "controlled@v2"
        for r in results
    )
    assert len({r.run_id for r in results}) == 1
    originals = [*hybrid.bm25, *hybrid.cosine, *hybrid.fused, *graph.results]
    validate_retrieval_runs(
        originals + results, chunks={c.chunk_id: c for c in data["chunks"]}
    )
    assert (outcome.hybrid, outcome.graph) == before == (hybrid, graph)
    assert outcome.fallback_reason is None
    again = run()
    assert [r.chunk_id for r in again.results] == [r.chunk_id for r in results]
    assert again.results[0].run_id != results[0].run_id


def test_ties_and_output_cutoff_preserve_baseline_order():
    data = corpus()
    a, b, c = data["chunks"][:3]
    hybrid = HybridResults([], [], [hit(b, "rrf", 2), hit(a, "rrf", 1)])
    graph = GraphExpansion([hit(c, "graph", 1, 2)], [])
    outcome = Reranker(PIN, **data).rerank(
        QUERY, stub([-7] * 3), hybrid=hybrid, graph=graph, top_k=2
    )
    assert [r.chunk_id for r in outcome.results] == [a.chunk_id, c.chunk_id]


@pytest.mark.parametrize(
    "upstream",
    [{}, {"hybrid": HybridResults([], [], [])}, {"graph": GraphExpansion([], [])}],
)
def test_empty_candidates_skip_scorer(upstream):
    scorer = stub([])
    output = Reranker(PIN, **corpus()).rerank(QUERY, scorer, **upstream)
    assert (
        output.results == []
        and output.shortlist == ()
        and output.fallback_reason is None
    )
    scorer.score.assert_not_called()


@pytest.mark.parametrize("name", ["shortlist_size", "top_k"])
@pytest.mark.parametrize("bad", [True, 0, -1, 1.5])
def test_invalid_limits(name, bad):
    with pytest.raises(ValueError, match=name):
        Reranker(PIN, **corpus()).rerank(QUERY, FakeScorer(), **{name: bad})


@pytest.mark.parametrize("name", ["name", "version"])
def test_require_scorer_identity(name):
    scorer = stub([])
    setattr(scorer, name, "  ")
    with pytest.raises(ValueError, match="scorer name and version"):
        Reranker(PIN, **corpus()).rerank(QUERY, scorer)


@pytest.mark.parametrize(
    "raw",
    [
        [],
        [1, 2],
        "1",
        b"x",
        None,
        [True],
        [math.nan],
        [math.inf],
        [-math.inf],
        [10**400],
        ["1"],
        [1j],
    ],
)
def test_malformed_scores_are_rejected(raw):
    data = corpus()
    graph = GraphExpansion([hit(data["chunks"][0], "graph", 1)], [])
    with pytest.raises(ValueError, match="score"):
        Reranker(PIN, **data).rerank(QUERY, stub(raw), graph=graph)


@pytest.mark.parametrize(
    "error", [TimeoutError("private diagnostic"), RuntimeError("private diagnostic")]
)
def test_scorer_failure_has_explicit_stable_fallback(error):
    data = corpus()
    a, b = data["chunks"][:2]
    hybrid = HybridResults([], [], [hit(b, "rrf", 1), hit(a, "rrf", 2)])
    scorer = stub(None)
    scorer.score.side_effect = error
    outcome = Reranker(PIN, **data).rerank(QUERY, scorer, hybrid=hybrid)
    assert outcome.fallback_reason == f"controlled@v2: {type(error).__name__}"
    assert [r.chunk_id for r in outcome.results] == [b.chunk_id, a.chunk_id]
    assert [r.raw_score for r in outcome.results] == [1, 0.5]
    assert all(r.scorer == "baseline-reciprocal-position@v1" for r in outcome.results)
    assert outcome.results[0].run_id != hybrid.fused[0].run_id


@pytest.mark.parametrize(
    "foreign",
    [
        CommitRef(repo_id="other", commit=PIN.commit),
        CommitRef(repo_id=PIN.repo_id, commit="2" * 40),
    ],
)
def test_repository_commit_isolation(foreign):
    with pytest.raises(ValueError, match="snapshot"):
        Reranker(PIN, **corpus(foreign))
    with pytest.raises(ValueError, match="snapshot"):
        Reranker(PIN, **corpus()).rerank(
            QUERY.model_copy(update={"revision": foreign}), FakeScorer()
        )


def test_corpus_identity_and_source():
    data = corpus()
    with pytest.raises(ValueError, match="duplicate chunk"):
        Reranker(PIN, **(data | {"chunks": data["chunks"] * 2}))
    with pytest.raises(ValueError, match="unavailable"):
        Reranker(PIN, **(data | {"source_texts": {}}))
    forged = data["chunks"][0].model_copy(update={"chunk_id": "0" * 32})
    with pytest.raises(ValueError, match="chunk_id"):
        Reranker(PIN, **(data | {"chunks": [forged]}))


@pytest.mark.parametrize(
    "problem", ["query", "method", "mixed_runs", "missing", "repeated", "rank"]
)
def test_bad_candidates_rejected_before_scoring_even_beyond_cutoff(problem):
    data = corpus()
    a, b = data["chunks"][:2]
    first, other = hit(a, "rrf", 1), hit(b, "rrf", 2)
    changes = {
        "query": {"query_id": UUID(int=9)},
        "method": {"method": RetrievalMethod.GRAPH},
        "mixed_runs": {"run_id": UUID(int=9)},
        "missing": {"chunk_id": "0" * 32},
        "repeated": {"chunk_id": a.chunk_id},
        "rank": {"rank": 0},
    }
    hybrid = HybridResults([], [], [first, other.model_copy(update=changes[problem])])
    scorer = stub([1])
    with pytest.raises(ValueError):
        Reranker(PIN, **data).rerank(QUERY, scorer, hybrid=hybrid, shortlist_size=1)
    scorer.score.assert_not_called()


def guarded_call(data, seeds, resolution="resolved"):
    lines = data["chunks"]
    file = next(iter(data["files"].values()))
    symbols = []
    for name, start, end in [("charge", 1, 4), ("send_invoice", 5, 6)]:
        loc = SourceLocation(file_id=file.file_id, start_line=start, end_line=end)
        symbols.append(
            CodeSymbol(
                symbol_id=symbol_id_for(loc, SymbolKind.FUNCTION, name),
                kind="function",
                qualified_name=name,
                location=loc,
            )
        )
    caller, callee = symbols
    edge = GraphRelationship(
        source_id=caller.symbol_id,
        kind="calls",
        target_text="send_invoice",
        resolution=resolution,
        target_id=callee.symbol_id if resolution == "resolved" else None,
        candidate_ids=[callee.symbol_id] if resolution == "uncertain" else [],
        site=lines[3].location,
        conditions=[
            ExecutionCondition(
                expression=name, branch="if_true", location=lines[i].location
            )
            for i, name in [(1, "ready"), (2, "approved")]
        ],
    )
    graph = GraphRetriever(
        PIN,
        **data,
        symbols={s.symbol_id: s for s in symbols},
        nodes={
            s.symbol_id: GraphNode(node_id=s.symbol_id, kind="symbol") for s in symbols
        },
        relationships=[edge],
    )
    return graph.search(QUERY, seeds)


@pytest.mark.parametrize("resolution", ["resolved", "uncertain", "unresolved"])
def test_preserve_graph_resolution_and_ordered_conditions(resolution):
    data = corpus()
    graph = guarded_call(data, [hit(data["chunks"][3], "rrf", 1)], resolution)
    before = deepcopy(graph)
    result = Reranker(PIN, **data).rerank(QUERY, FakeScorer(), graph=graph, top_k=1)
    assert result.graph == graph == before
    (step,) = result.graph.steps
    assert step.relationship.resolution == resolution
    assert bool(step.relationship.target_id) == (resolution == "resolved")
    assert bool(step.relationship.candidate_ids) == (resolution == "uncertain")
    assert [c.expression for c in step.relationship.conditions] == ["ready", "approved"]


def test_unmapped_guard_stays_unmapped():
    data = corpus()
    # D5 knows the guard locations even if only the call has a retrievable chunk.
    full = guarded_call(data, [hit(data["chunks"][3], "rrf", 1)])
    step = full.steps[0]
    site = step.relationship.site
    spans = {s: key if s == site else None for s, key in step.spans.items()}
    call_chunk = data["chunks"][3]
    graph = GraphExpansion(
        [hit(call_chunk, "graph", 1, 2)], [replace(step, spans=spans)]
    )
    outcome = Reranker(PIN, **(data | {"chunks": [call_chunk]})).rerank(
        QUERY, FakeScorer(), graph=graph
    )
    assert outcome.shortlist == (call_chunk.chunk_id,)
    assert all(
        outcome.graph.steps[0].spans[c.location] is None
        for c in step.relationship.conditions
    )


@pytest.mark.parametrize(
    "problem",
    ["seed_query", "seed_conflict", "foreign_span", "missing_chunk", "wrong_cover"],
)
def test_reject_stale_graph_provenance(problem):
    data = corpus()
    original = hit(data["chunks"][3], "rrf", 1)
    hybrid = HybridResults([], [], [original])
    graph = guarded_call(data, [original])
    (step,) = graph.steps
    match problem:
        case "seed_query":
            step = replace(
                step, seed=original.model_copy(update={"query_id": UUID(int=9)})
            )
        case "seed_conflict":
            step = replace(step, seed=original.model_copy(update={"raw_score": 25}))
        case "foreign_span":
            step = replace(
                step,
                spans={
                    step.relationship.site.model_copy(
                        update={"file_id": "0" * 32}
                    ): None
                },
            )
        case "missing_chunk":
            step = replace(step, spans={step.relationship.site: "0" * 32})
        case "wrong_cover":
            step = replace(
                step, spans={step.relationship.site: data["chunks"][0].chunk_id}
            )
    with pytest.raises(ValueError):
        Reranker(PIN, **data).rerank(
            QUERY, FakeScorer(), hybrid=hybrid, graph=replace(graph, steps=[step])
        )


def guarded_handoff():
    data = corpus()
    # D4 has single-line candidates. D5 additionally maps the joint D1 window.
    single_lines = data | {"chunks": data["chunks"][:-1]}
    encoder = FakeEncoder()
    vector = ExactVectorIndex(
        PIN, encoder.spec, encoder.encode_chunks(single_lines["chunks"]), **single_lines
    )
    hybrid = BM25Index(PIN, **single_lines).hybrid_search(
        QUERY, vector, encoder, top_k=6
    )
    call_seed = next(
        r for r in hybrid.fused if r.chunk_id == data["chunks"][3].chunk_id
    )
    graph = guarded_call(data, [call_seed])
    return data, hybrid, graph


def test_d1_to_d6_prioritizes_both_guards():
    data, hybrid, graph = guarded_handoff()
    scorer = FakeScorer()
    outcome = Reranker(PIN, **data).rerank(QUERY, scorer, hybrid=hybrid, graph=graph)
    guarded = data["chunks"][-1]
    assert guarded.text == "".join(LINES[1:4])
    assert outcome.shortlist.index(guarded.chunk_id) == 1
    assert outcome.results[0].chunk_id == guarded.chunk_id
    assert outcome.results[0].raw_score == 5
    assert outcome.graph.steps[0].spans[guarded.location] == guarded.chunk_id
    assert outcome.graph.steps[0].seed in outcome.hybrid.fused
