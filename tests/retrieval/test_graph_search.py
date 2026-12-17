"""Graph expansion over synthetic source and Member 1's shared records."""

from uuid import UUID

import pytest

from src.embeddings.encoder import FakeEncoder
from src.retrieval.chunking import chunk_file
from src.retrieval.graph_search import GraphRetriever
from src.retrieval.hybrid import BM25Index
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.code import (
    BranchKind,
    CodeSymbol,
    ExecutionCondition,
    SymbolKind,
    symbol_id_for,
)
from src.schemas.generation import UserQuery
from src.schemas.graph import GraphNode, GraphRelationship
from src.schemas.repository import CommitRef, SourceFile, SourceLocation
from src.schemas.retrieval import RetrievalResult, validate_retrieval_runs

PIN = CommitRef(repo_id="synthetic/graph", commit="1" * 40)
QUERY = UserQuery(query_id=UUID(int=1), revision=PIN, text="send_invoice()")
TEXT = (
    "def charge():\n    if ready:\n        if approved:\n            send_invoice()\n"
    "def send_invoice():\n    audit()\n"
    "def audit():\n    charge()\n"
    "def idle():\n    pass\n"
)


def graph_data(revision=PIN, text=TEXT):
    file = SourceFile(
        file_id=revision.file_id_for("billing.py"),
        revision=revision,
        path="billing.py",
        line_count=10,
    )
    symbols = {}
    for name, start, end in [
        ("charge", 1, 4),
        ("send_invoice", 5, 6),
        ("audit", 7, 8),
        ("idle", 9, 10),
    ]:
        location = SourceLocation(file_id=file.file_id, start_line=start, end_line=end)
        key = symbol_id_for(location, SymbolKind.FUNCTION, name)
        symbols[key] = CodeSymbol(
            symbol_id=key, qualified_name=name, kind="function", location=location
        )
    nodes = {key: GraphNode(node_id=key, kind="symbol") for key in symbols}
    nodes[file.file_id] = GraphNode(node_id=file.file_id, kind="file")
    return {
        "symbols": symbols,
        "nodes": nodes,
        "files": {file.file_id: file},
        "source_texts": {file.file_id: text},
        "chunks": chunk_file(file, text, chunk_size=1, overlap=0),
    }


@pytest.fixture
def data():
    return graph_data()


def call(data, caller=0, target=1, line=4, *, resolution="resolved", guards=False):
    symbols = list(data["symbols"].values())
    location = data["chunks"][line - 1].location
    conditions = (
        [
            ExecutionCondition(
                expression=expression,
                branch="if_true",
                location=data["chunks"][i].location,
            )
            for i, expression in [(1, "ready"), (2, "approved")]
        ]
        if guards
        else []
    )
    return GraphRelationship(
        source_id=symbols[caller].symbol_id,
        kind="calls",
        site=location,
        target_text=symbols[target].qualified_name,
        resolution=resolution,
        target_id=symbols[target].symbol_id if resolution == "resolved" else None,
        candidate_ids=[symbols[1].symbol_id, symbols[2].symbol_id]
        if resolution == "uncertain"
        else [],
        conditions=conditions,
    )


def seed(data, line, rank=1, **overrides):
    fields = {
        "chunk_id": data["chunks"][line - 1].chunk_id,
        "query_id": QUERY.query_id,
        "run_id": UUID(int=9),
        "method": "rrf",
        "scorer": "rrf-test",
        "rank": rank,
        "raw_score": 0.02,
    }
    return RetrievalResult(**(fields | overrides))


def retriever(data, edges):
    return GraphRetriever(PIN, relationships=edges, **data)


def test_combined_guard_context_and_separate_exact_lines(data):
    edge = call(data, guards=True)
    initial = seed(data, 4)
    file = next(iter(data["files"].values()))
    # Add windows covering lines 2–4 and 1–4. The shortest full cover wins.
    for size in (3, 4):
        data["chunks"].extend(chunk_file(file, TEXT, chunk_size=size, overlap=size - 1))
    expansion = retriever(data, [edge]).search(QUERY, [initial], top_k=10)
    chunks = {c.chunk_id: c for c in data["chunks"]}
    first = chunks[expansion.results[0].chunk_id]
    assert (first.location.start_line, first.location.end_line) == (2, 4)
    assert (
        first.text
        == "    if ready:\n        if approved:\n            send_invoice()\n"
    )
    (step,) = expansion.steps
    assert step.relationship == edge
    assert step.seed == initial and step.via_node_id == edge.source_id
    assert [c.expression for c in step.relationship.conditions] == ["ready", "approved"]
    assert [c.location.start_line for c in step.relationship.conditions] == [2, 3]
    assert step.spans[first.location] == first.chunk_id
    assert step.spans[edge.site] == initial.chunk_id
    assert [r.rank for r in expansion.results] == list(
        range(1, len(expansion.results) + 1)
    )
    assert all(
        r.raw_score is None and r.method == "graph" and r.query_id == QUERY.query_id
        for r in expansion.results
    )
    assert len({r.run_id for r in expansion.results}) == 1
    assert expansion.results[0].run_id != initial.run_id
    validate_retrieval_runs(expansion.results, chunks=chunks)


def test_paths_and_cycles_are_bounded_and_deterministic(data):
    edges = [call(data), call(data, 1, 2, 6), call(data, 2, 0, 8)]
    index = retriever(data, edges)
    for limit, expected in [(1, [0]), (2, [0, 1]), (10, [0, 1, 2])]:
        expansion = index.search(QUERY, [seed(data, 4)], max_depth=limit)
        assert [s.occurrence for s in expansion.steps] == expected
        assert [s.parent_occurrence for s in expansion.steps] == [None, 0, 1][
            : len(expected)
        ]
        assert [s.depth for s in expansion.steps] == [1, 2, 3][: len(expected)]
        assert len({r.chunk_id for r in expansion.results}) == len(expansion.results)
    reverse = index.search(QUERY, [seed(data, 5)], max_depth=1)
    incoming = next(s for s in reverse.steps if s.occurrence == 0)
    assert incoming.via_node_id == edges[0].target_id
    assert incoming.relationship.source_id == edges[0].source_id


def test_seed_order_limits_and_duplicate_paths(data):
    edges = [call(data), call(data, 1, 2, 6), call(data, 2, 0, 8)]
    index = retriever(data, edges)
    early, late = seed(data, 6), seed(data, 4, 2)
    first = index.search(QUERY, [late, early], max_depth=3, max_expansions=2)
    second = index.search(QUERY, [early, late], max_depth=3, max_expansions=2)
    assert [s.seed for s in first.steps] == [early, late]
    assert first.steps == second.steps
    assert [r.chunk_id for r in first.results] == [r.chunk_id for r in second.results]
    assert first.results[0].run_id != second.results[0].run_id
    assert [
        s.occurrence for s in index.search(QUERY, [late, early], max_seeds=1).steps
    ] == [1]
    duplicate_path = index.search(QUERY, [seed(data, 4), seed(data, 5, 2)])
    assert [s.occurrence for s in duplicate_path.steps].count(0) == 1


def test_whole_definition_seed_has_incoming_and_outgoing_calls(data):
    file = next(iter(data["files"].values()))
    symbol = list(data["symbols"].values())[1]
    chunks = chunk_file(file, TEXT, symbols=[symbol], chunk_size=2, overlap=0)
    whole = next(chunk for chunk in chunks if chunk.location == symbol.location)
    data["chunks"].append(whole)
    incoming, outgoing = call(data), call(data, 1, 2, 6)
    expansion = retriever(data, [incoming, outgoing]).search(
        QUERY, [seed(data, 5, chunk_id=whole.chunk_id)]
    )
    assert [s.relationship for s in expansion.steps] == [outgoing, incoming]
    assert all(s.via_node_id == symbol.symbol_id for s in expansion.steps)


def test_self_call_is_one_occurrence_at_any_depth():
    data = graph_data(text=TEXT.replace("    audit()\n", "    send_invoice()\n"))
    edge = call(data, 1, 1, 6)
    expansion = retriever(data, [edge]).search(QUERY, [seed(data, 6)], max_depth=20)
    assert [s.occurrence for s in expansion.steps] == [0]


def test_guard_fragments_are_not_reported_as_complete_spans():
    data = graph_data(
        text=TEXT.replace(
            "if ready:\n        if approved:", "if (ready\n        and approved):"
        )
    )
    edge = call(data)
    wider = data["chunks"][1].location.model_copy(update={"end_line": 3})
    edge.conditions.append(
        ExecutionCondition(
            expression="ready\n        and approved", branch="if_true", location=wider
        )
    )
    expansion = retriever(data, [edge]).search(QUERY, [seed(data, 4)])
    assert expansion.steps[0].spans[wider] is None
    assert expansion.steps[0].spans[edge.site] == data["chunks"][3].chunk_id


def test_direct_site_beats_unrelated_edges_under_fanout_limit():
    data = graph_data(
        text=TEXT.replace("if ready:", "if ready and audit():").replace(
            "            send_invoice()", "            send_invoice(); send_invoice()"
        )
    )
    unrelated = call(data, 0, 2, 2)
    edge = call(data, guards=True)
    edge.conditions[0] = edge.conditions[0].model_copy(
        update={"expression": "ready and audit()"}
    )
    index = retriever(data, [unrelated, edge, edge])
    limited = index.search(QUERY, [seed(data, 4)], max_fanout=1, top_k=1)
    assert [s.occurrence for s in limited.steps] == [1]
    assert len(limited.results) == 1
    all_sites = index.search(QUERY, [seed(data, 4)])
    assert [s.occurrence for s in all_sites.steps] == [1, 2]
    assert len({r.chunk_id for r in all_sites.results}) == len(all_sites.results)


@pytest.mark.parametrize("resolution", ["uncertain", "unresolved"])
def test_unconfirmed_targets_are_terminal(data, resolution):
    edge = call(data, resolution=resolution, guards=True)
    index = retriever(data, [edge, call(data, 1, 2, 6)])
    expansion = index.search(QUERY, [seed(data, 4)], max_depth=10)
    (step,) = expansion.steps
    assert step.relationship.resolution == resolution
    assert step.relationship.target_id is None
    assert step.relationship.candidate_ids == edge.candidate_ids
    assert [r.chunk_id for r in expansion.results] == [
        data["chunks"][i].chunk_id for i in (1, 2, 3, 0)
    ]
    # An uncertain candidate is also absent from reverse adjacency.
    assert all(s.occurrence != 0 for s in index.search(QUERY, [seed(data, 5)]).steps)


def test_mutable_producer_and_returned_condition_lists_are_isolated():
    data = graph_data(
        text=TEXT.replace(
            "if approved:\n            send_invoice()",
            "if approved: pass\n        else: send_invoice()",
        )
    )
    edge = call(data, guards=True)
    edge.conditions[1] = edge.conditions[1].model_copy(
        update={"branch": BranchKind.IF_FALSE}
    )
    index = retriever(data, [edge])
    edge.conditions.clear()
    steps = index.search(QUERY, [seed(data, 4)]).steps
    assert [g.branch for g in steps[0].relationship.conditions] == [
        "if_true",
        "if_false",
    ]
    steps[0].relationship.conditions.reverse()
    assert [
        g.expression
        for g in index.search(QUERY, [seed(data, 4)]).steps[0].relationship.conditions
    ] == ["ready", "approved"]


def test_missing_mappings_remain_explicit(data):
    edge = call(data, guards=True)
    initial = seed(data, 4)
    data["chunks"] = [data["chunks"][3]]
    expansion = retriever(data, [edge]).search(QUERY, [initial])
    assert [r.chunk_id for r in expansion.results] == [initial.chunk_id]
    for guard in edge.conditions:
        assert expansion.steps[0].spans[guard.location] is None


def test_empty_and_disconnected_graph(data):
    assert retriever(data, []).search(QUERY, [seed(data, 4)]).results == []
    index = retriever(data, [call(data)])
    assert index.search(QUERY, []).steps == []
    assert index.search(QUERY, [seed(data, 9)]).steps == []


@pytest.mark.parametrize(
    "name", ["max_depth", "max_fanout", "max_expansions", "max_seeds"]
)
def test_zero_budget_and_invalid_limits(data, name):
    index = retriever(data, [call(data)])
    assert not index.search(QUERY, [seed(data, 4)], **{name: 0}).steps
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match=name):
            index.search(QUERY, [seed(data, 4)], **{name: bad})


def test_invalid_requests_and_graph_records(data):
    index = retriever(data, [call(data)])
    with pytest.raises(ValueError, match="top_k"):
        index.search(QUERY, [], top_k=0)
    for seeds in (
        [seed(data, 1, query_id=UUID(int=8))],
        [seed(data, 1), seed(data, 2, 2, run_id=UUID(int=8))],
    ):
        with pytest.raises(ValueError, match="one run"):
            index.search(QUERY, seeds)
    with pytest.raises(ValueError, match="unknown or misindexed chunk"):
        index.search(QUERY, [seed(data, 1, chunk_id="0" * 32)])
    with pytest.raises(ValueError, match="duplicate chunk"):
        retriever(data | {"chunks": data["chunks"] * 2}, [])
    with pytest.raises(ValueError, match="misindexed graph node"):
        retriever(data | {"nodes": {"0" * 32: next(iter(data["nodes"].values()))}}, [])
    with pytest.raises(ValueError, match="missing or misindexed graph node"):
        retriever(data, [call(data).model_copy(update={"target_id": "0" * 32})])


@pytest.mark.parametrize(
    "foreign",
    [
        CommitRef(repo_id="other", commit=PIN.commit),
        CommitRef(repo_id=PIN.repo_id, commit="2" * 40),
    ],
)
def test_snapshot_isolation_even_for_disconnected_nodes(data, foreign):
    other = graph_data(foreign)
    with pytest.raises(ValueError, match="snapshot"):
        retriever(other, [])
    mixed = data | {
        key: data[key] | other[key] for key in ("nodes", "symbols", "files")
    }
    with pytest.raises(ValueError, match="snapshot"):
        retriever(mixed, [])
    with pytest.raises(ValueError, match="snapshot"):
        retriever(data, []).search(QUERY.model_copy(update={"revision": foreign}), [])


def test_typed_imports_defines_and_cross_file_calls():
    data = graph_data(
        text=TEXT.replace(
            "            send_invoice()", "            import lib; lib.helper()"
        )
    )
    dependency = SourceFile(
        revision=PIN, path="lib.py", file_id=PIN.file_id_for("lib.py"), line_count=1
    )
    lib_text = "def helper(): pass\n"
    header = SourceLocation(file_id=dependency.file_id, start_line=1, end_line=1)
    key = symbol_id_for(header, SymbolKind.FUNCTION, "helper")
    data["symbols"][key] = CodeSymbol(
        symbol_id=key, qualified_name="helper", kind="function", location=header
    )
    data["nodes"][key] = GraphNode(node_id=key, kind="symbol")
    data["nodes"][dependency.file_id] = GraphNode(
        node_id=dependency.file_id, kind="file"
    )
    data["files"][dependency.file_id] = dependency
    data["source_texts"][dependency.file_id] = lib_text
    data["chunks"].extend(chunk_file(dependency, lib_text, chunk_size=1, overlap=0))
    caller = call(data, guards=True).model_copy(
        update={"target_id": key, "target_text": "lib.helper"}
    )
    definition = GraphRelationship(
        source_id=dependency.file_id,
        target_id=key,
        site=header,
        resolution="resolved",
        kind="defines",
        target_text="helper",
    )
    imported = GraphRelationship(
        source_id=caller.source_id,
        target_id=dependency.file_id,
        site=caller.site,
        resolution="resolved",
        kind="imports",
        target_text="lib",
        conditions=caller.conditions,
    )
    result = retriever(data, [caller, definition, imported]).search(
        QUERY, [seed(data, 4)], max_depth=2
    )
    assert [s.relationship.kind for s in result.steps] == [
        "calls",
        "imports",
        "defines",
    ]
    assert result.steps[0].spans[header] == data["chunks"][-1].chunk_id


def test_d1_to_d5_hybrid_call_seed_recovers_both_guards(data):
    corpus = {key: data[key] for key in ("chunks", "files", "source_texts")}
    encoder = FakeEncoder()
    vector = ExactVectorIndex(
        PIN, encoder.spec, encoder.encode_chunks(data["chunks"]), **corpus
    )
    query = UserQuery(
        query_id=QUERY.query_id, revision=PIN, text=data["chunks"][3].text
    )
    hybrid = BM25Index(PIN, **corpus).hybrid_search(query, vector, encoder, top_k=1)
    assert hybrid.fused[0].chunk_id == data["chunks"][3].chunk_id
    graph = retriever(data, [call(data, guards=True)]).search(query, hybrid.fused)
    assert graph.steps[0].seed == hybrid.fused[0]
    assert [r.chunk_id for r in graph.results] == [
        data["chunks"][i].chunk_id for i in (1, 2, 3, 0, 4)
    ]
    assert graph.results[0].run_id not in {r.run_id for r in hybrid.fused}
