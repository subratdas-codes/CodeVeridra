"""Source-backed isolation and lifecycle checks over the native D5 fixtures."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.embeddings.encoder import FakeEncoder
from src.evaluation.benchmark import RagArm
from src.evaluation.production_adapters import (
    chunker_binding_fingerprint,
    encoder_fingerprint,
    vector_index_fingerprint,
)
from src.evaluation.production_graph_adapters import (
    retrieve_graph_offline,
    validate_matched_graph_runs,
)
from src.evaluation.production_protocol import (
    Operation,
    ProductionProtocol,
    PublicExecutionInput,
)
from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_b4, native_traversal
from src.retrieval.hybrid import BM25Index
from src.retrieval.native_handoff import retrieve_native_pair
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.generation import UserQuery
from tests.evaluation.test_production_adapters import (
    CHUNKER_DESCRIPTOR,
    SyntheticDeadlineRunner,
    _make_fixture,
)
from tests.retrieval.test_native_adapter import chunk, issued
from tests.retrieval.test_native_handoff import cases


@pytest.fixture
def graph_setup(request):
    name = getattr(request, "param", "guarded")
    graph, options = cases(name)
    with issued(graph) as native:
        binding = native["expected_binding"]
        revision = binding.revision.to_shared()
        files = {row.file_id: row.to_shared() for row in graph.content.files}
        texts = graph.content.source_texts
        rows = tuple(
            chunk(
                row.location.file_id,
                row.text,
                row.location.start_line,
                row.location.end_line,
                CHUNKER_DESCRIPTOR,
            )
            for row in options["chunks"]
        )
        chunks = {row.chunk_id: row for row in rows}
        encoder = FakeEncoder()
        index = ExactVectorIndex(
            revision,
            encoder.spec,
            encoder.encode_chunks(rows),
            chunks=rows,
            files=files,
            source_texts=texts,
        )
        plan = _make_fixture(
            revision,
            encoder_pin=encoder_fingerprint(encoder.spec),
            index_pin=vector_index_fingerprint(
                index,
                encoder.spec,
                revision,
                chunker_descriptor=CHUNKER_DESCRIPTOR,
                chunks=chunks,
                files=files,
                source_texts=texts,
            ),
            chunker_pin=chunker_binding_fingerprint(CHUNKER_DESCRIPTOR),
            top_k=5,
            max_calls=8,
            case_deadline=100,
        )
        payload = json.loads(plan.protocol.to_json())
        payload["benchmark"]["cases"][1]["query"]["text"] = (
            "import pkg" if name == "alternatives" else "café send"
        )
        for pin in payload["pins"] + [
            pin for arm in payload["arm_configs"] for pin in arm["components"]
        ]:
            if pin["component"] == "graph":
                pin["version"] = binding.fingerprint
        plan = replace(
            plan,
            protocol=ProductionProtocol.from_json(json.dumps(payload)),
            graph=plan.graph.model_copy(update={"max_fanout": 8}),
        )
        query = UserQuery.model_validate(
            json.loads(PublicExecutionInput(plan, "case-1", RagArm.GRAPH).to_json())[
                "initial"
            ]["query"]
        )
        lexical = BM25Index(revision, chunks=rows, files=files, source_texts=texts)
        bm25 = lexical.search(query, top_k=5)
        cosine = index.search(query, encoder, top_k=5)
        fused = tuple(lexical.fuse(query, bm25, cosine, top_k=5))
        yield (
            plan,
            query,
            {
                "authority": native["authority"],
                "produced": native["produced"],
                "binding": binding,
                "candidate": None,
                "fused": fused,
                "chunks": chunks,
                "files": files,
                "source_texts": texts,
                "index": index,
                "encoder": encoder,
                "chunker_descriptor": CHUNKER_DESCRIPTOR,
                "scope_limits": native["scope_limits"],
                "index_limits": IndexLimitsV1(),
                "policy": options.get("policy", TraversalPolicyV1()),
                "budget": TraversalBudgetV1(
                    2, 20, 8, 2 if name == "limited" else 8, plan.graph.max_seeds
                ),
                "runner": SyntheticDeadlineRunner(),
                "case_started_ns": 0,
            },
        )


def test_graph_arms_match_canonical_native_selection(graph_setup, monkeypatch):
    plan, query, args = graph_setup
    traverse = Mock(wraps=native_traversal.expand_neighborhood_v1)
    guards = Mock(wraps=native_b4.project_b4_guards)
    monkeypatch.setattr(native_traversal, "expand_neighborhood_v1", traverse)
    monkeypatch.setattr(native_b4, "project_b4_guards", guards)
    b3 = retrieve_graph_offline(plan, "case-1", RagArm.GRAPH, **args)
    assert b3.failure is None and not b3.guard_evidence
    guards.assert_not_called()
    traverse.assert_called_once()
    b4 = retrieve_graph_offline(plan, "case-1", RagArm.GUARDED, **args)
    assert b4.failure is None and b4.guard_evidence
    guards.assert_called_once()
    assert traverse.call_count == 2
    assert b3.trace == b4.trace and b3.events == b4.events
    validate_matched_graph_runs(b3, b4)
    with pytest.raises(ValueError, match="issued"):
        validate_matched_graph_runs(replace(b3), b4)
    assert b3.run.run_id != b4.run.run_id
    assert [row.invocation.operation for row in b3.attempts] == [Operation.GRAPH]
    assert [row.invocation.operation for row in b4.attempts] == [
        Operation.GRAPH,
        Operation.GUARD_EXPANSION,
    ]
    assert (
        b3.attempts[0].receipt.graph_usage.expansions
        == b3.trace.counters.edge_examinations
    )
    canonical = retrieve_native_pair(
        authority=args["authority"],
        produced=args["produced"],
        expected_binding=args["binding"],
        candidate=None,
        query=query,
        seeds=b3.trace.seeds,
        chunks=tuple(args["chunks"].values()),
        scope_limits=args["scope_limits"],
        index_limits=args["index_limits"],
        policy=args["policy"],
        budget=args["budget"],
        selection_budget=5,
    )
    assert (b3.selection, b4.selection, b4.guard_evidence) == (
        canonical.b3,
        canonical.b4,
        canonical.evidence,
    )
    assert any(
        "café" in text and "\r\n" in text for text in args["source_texts"].values()
    )


def test_graph_rejects_wrong_binding_and_excessive_native_budget(graph_setup):
    plan, _, args = graph_setup
    with pytest.raises(ValueError, match="artifact"):
        retrieve_graph_offline(
            plan,
            "case-1",
            RagArm.GRAPH,
            **(args | {"binding": replace(args["binding"], fingerprint="0" * 64)}),
        )
    with pytest.raises(ValueError, match="bounds"):
        retrieve_graph_offline(
            plan,
            "case-1",
            RagArm.GRAPH,
            **(
                args
                | {
                    "budget": replace(
                        args["budget"], max_edge_examinations=9, max_retained_steps=9
                    )
                }
            ),
        )


def test_guard_selection_failure_releases_only_owned_resources(
    graph_setup, monkeypatch
):
    plan, _, args = graph_setup
    with monkeypatch.context() as patch:
        patch.setattr(
            native_b4,
            "select_b4_chunks",
            Mock(side_effect=ValueError("selection failed")),
        )
        failed = retrieve_graph_offline(plan, "case-1", RagArm.GUARDED, **args)
    assert failed.failure and len(failed.attempts) == 2
    assert not failed.attempts[-1].receipt.receipt.accepted
    # The fixture authority permits only one open scope and its producer is borrowed.
    assert retrieve_graph_offline(plan, "case-1", RagArm.GRAPH, **args).failure is None


@pytest.mark.parametrize("graph_setup", ["limited", "alternatives"], indirect=True)
def test_native_limit_or_candidate_ordinals_are_retained(graph_setup):
    plan, query, args = graph_setup
    b3 = retrieve_graph_offline(plan, "case-1", RagArm.GRAPH, **args)
    b4 = retrieve_graph_offline(plan, "case-1", RagArm.GUARDED, **args)
    validate_matched_graph_runs(b3, b4)
    if query.text == "import pkg":
        assert any(event.candidate_ordinal is not None for event in b3.events)
    else:
        assert "max_retained_steps" in b3.trace.stopped_by
        assert b3.trace.counters.retained_steps == 2


def test_graph_deadline_refusal_is_not_counted(graph_setup):
    plan, _, args = graph_setup
    args["runner"].reject_dispatch = True
    report = retrieve_graph_offline(plan, "case-1", RagArm.GUARDED, **args)
    assert report.failure == "timeout"
    assert not report.attempts and report.run is None
