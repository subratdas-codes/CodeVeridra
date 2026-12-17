"""M7 retrieval-side checks using real S6 issuance and synthetic pinned sources."""

import json
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import pytest

from src.knowledge_graph import admission as s6
from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.consumer_contract import (
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_adapter as adapter
from src.retrieval import native_b4 as b4
from src.retrieval import native_handoff as m7
from src.retrieval import native_traversal as nt
from src.retrieval.graph_search import GraphRetriever
from src.retrieval.hybrid import BM25Index
from src.retrieval.native_contracts import ChunkRecord, NativeD5Handoff
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.graph import RelationKind
from src.schemas.retrieval import CodeChunk, RetrievalMethod
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)
from tests.retrieval.test_native_adapter import chunk, issued, replay
from tests.retrieval.test_native_traversal import fid, options

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/native_d5"


GUARDED = (
    (
        "app.py",
        "from lib import send\r\nif (\r\n    café\r\n):\r\n    send()\r\n    send()\r\nelif other:\r\n    send()\r\nelse:\r\n    send()\r\n",
    ),
    ("lib.py", "def send(): pass\n"),
    ("unvisited.py", "unused()\n"),
)
CANDIDATES = (
    ("app.py", "import pkg\nimport missing\n"),
    ("one/pkg.py", ""),
    ("two/pkg/leaf.py", ""),
)


def guarded_chunks(graph):
    app = fid(graph, "app.py")
    return (
        chunk(app, "    send()\r\n    send()\r\n", 5, 6),
        chunk(app, "if (\r\n    café\r\n):\r\n", 2, 4),
        chunk(fid(graph, "lib.py"), "def send(): pass\n"),
        chunk(app, "elif other:\r\n", 7, 7),
        chunk(app, "    send()\r\n", 8, 8),
    )


def cases(name):
    if name == "alternatives":
        graph = build(producers(CANDIDATES, config=configuration(roots=("one", "two"))))
        return graph, {
            "policy": TraversalPolicyV1(
                kinds=(RelationKind.IMPORTS,), uncertainty="explore_candidates"
            ),
            "chunks": (chunk(fid(graph, "app.py"), "import pkg\n"),),
        }
    graph = build(producers(GUARDED))
    changes = {"chunks": guarded_chunks(graph)}
    if name == "limited":
        changes.update(
            budget=TraversalBudgetV1(1, 8, 32, 4, 2), chunks=changes["chunks"][:3]
        )
    return graph, changes


@pytest.fixture(scope="module")
def guarded():
    return cases("guarded")[0]


def pair(args, g, cap=2, **changes):
    opts = options(args, fid(g, "app.py"), **changes)
    return m7.retrieve_native_pair(**opts, selection_budget=cap)


def spy(patch, module, name):
    observer = Mock(wraps=getattr(module, name))
    patch.setattr(module, name, observer)
    return observer


@pytest.mark.parametrize("independent", [False, True])
def test_one_live_pipeline_and_two_matched_shared_runs(
    guarded, monkeypatch, independent
):
    local = spy(monkeypatch, adapter, "admit_local_graph_evidence_v1")
    replayed = spy(monkeypatch, adapter, "admit_replayed_graph_evidence_v1")
    validate = spy(monkeypatch, adapter, "validate_chunk")
    index = spy(monkeypatch, nt, "build_adjacency_index_v1")
    expand = spy(monkeypatch, nt, "expand_neighborhood_v1")
    project = spy(monkeypatch, m7, "project_b4_guards")
    left = spy(monkeypatch, b4, "select_b3_chunks")
    right = spy(monkeypatch, b4, "select_b4_chunks")
    shared = spy(monkeypatch, m7, "validate_retrieval_runs")
    cleanup = spy(monkeypatch, nt, "cleanup_m3_resources")
    chunks = guarded_chunks(guarded)
    seeds = (fid(guarded, "app.py"), fid(guarded, "unvisited.py"))
    with issued(guarded) as args:
        candidate = replay(guarded) if independent else None
        h = pair(args, guarded, chunks=chunks, seeds=seeds, candidate=candidate)
        assert (local.call_count, replayed.call_count) == (
            int(not independent),
            int(independent),
        )
        for operation in (index, expand, project, left, right, shared, cleanup):
            operation.assert_called_once()
        projection, resources = project.call_args.args
        assert project.call_args.kwargs["produced"] is args["produced"]
        assert resources.result is projection.live_trace.result
        assert cleanup.call_args.args == (resources,)
        assert h.trace.seeds == seeds and h.trace.algorithm == "bfs"
        assert h.trace.counters == resources.result.counters
        assert (
            h.trace.policy == resources.result.policy
            and h.trace.budget == resources.result.budget
        )
        visits = [(s, s, 0, None) for s in h.trace.seeds]
        for event in h.events:
            assert visits[event.from_visit][:3] == (
                event.walked_from_id,
                event.seed_id,
                event.from_depth,
            )
            if event.to_visit is not None:
                assert event.to_visit == len(visits)
                visits.append(
                    (
                        event.walked_destination_id,
                        event.seed_id,
                        event.from_depth + 1,
                        event.event,
                    )
                )
        assert visits == [
            (v.node_id, v.seed_id, v.depth, v.parent_step)
            for v in resources.result.visits
        ]
        assert s6.get_producer_output_v1(args["authority"], args["produced"]) is guarded
        with pytest.raises(s6.AdmissionError):
            s6.lookup_issued_admission_v1(
                resources.admission.scope, resources.admission.handle
            )
    common = projection.common_input
    left.assert_called_once_with(common, selection_budget=2)
    assert right.call_args.args[0] is left.call_args.args[0] is common
    assert right.call_args.kwargs == {"selection_budget": 2}
    assert [f.name for f in fields(common)] == ["buckets", "events"]
    assert right.call_args.args[1].events == h.b4.diagnostics.guard_events
    assert [r.window.chunk_id for r in h.b3.ranked] == [
        chunks[0].chunk_id,
        chunks[2].chunk_id,
    ]
    assert [r.window.chunk_id for r in h.b4.ranked] == [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    ]
    assert h.b3.diagnostics.links[1].status == "selected"
    assert h.b4.diagnostics.links[2].status == "selection_budget_excluded"
    assert h.b3.diagnostics.links[1].request is h.b4.diagnostics.links[2].request
    inventory = shared.call_args.kwargs["chunks"]
    assert list(inventory) == [c.chunk_id for c in chunks]
    assert validate.call_count == len(chunks)
    for caller, call in zip(chunks, validate.call_args_list, strict=True):
        fresh = inventory[caller.chunk_id]
        assert (
            type(fresh) is CodeChunk and fresh is call.args[0] and fresh is not caller
        )
        assert fresh.location is not caller.location
        assert (
            type(resources._corpus.validated_chunks_by_id[caller.chunk_id])
            is ChunkRecord
        )
    assert h.chunks is resources._corpus.chunks
    assert h.files is resources._corpus.files
    assert (
        h.binding == args["expected_binding"] and h.query_id == args["query"].query_id
    )
    rows = m7.shared_results(h)
    assert shared.call_args.args == (rows,)
    assert h.b3_run.run_id != h.b4_run.run_id
    assert [r.rank for r in rows] == [1, 2, 1, 2]
    assert [r.run_id for r in rows] == [h.b3_run.run_id] * 2 + [h.b4_run.run_id] * 2
    assert [r.scorer for r in rows] == ["d5.native-b3/2"] * 2 + ["d5.native-b4/2"] * 2
    assert [r.chunk_id for r in rows] == [chunks[i].chunk_id for i in (0, 2, 0, 1)]
    for row in rows:
        assert row.query_id == h.query_id
        assert row.method is RetrievalMethod.GRAPH and row.raw_score is None


def test_detached_json_parallel_sites_transitions_and_unexamined(guarded):
    with issued(guarded) as args:
        h = pair(args, guarded, chunks=guarded_chunks(guarded))
    assert type(h) is NativeD5Handoff
    raw = m7.serialize_native_handoff(h)
    doc = json.loads(raw)
    assert raw == m7.serialize_native_handoff(h)
    assert (
        raw
        == json.dumps(
            doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    )
    assert set(doc) == {field.name for field in fields(h)}
    assert doc["binding"]["fingerprint"] == guarded.fingerprint
    assert (
        doc["binding"]["revision"] == guarded.content.revision.to_shared().model_dump()
    )
    assert doc["version"] == "d5.native-pair/2"
    assert UUID(doc["b3_run"]["run_id"]) == h.b3_run.run_id
    assert [row["identity"] for row in doc["inventory"]] == [
        list(r.identity) for r in guarded.content.records
    ]
    assert [row["seen_events"] for row in doc["inventory"]] == [
        [],
        [0],
        [1],
        [2],
        [3],
        [4],
        [],
    ]
    assert [e["physical_site"]["start_line"] for e in doc["events"]] == [1, 5, 6, 8, 10]
    first, second = h.events[1:3]
    assert (
        first.identity != second.identity
        and first.native_target_id == second.native_target_id
    )
    assert [e["state"] for e in doc["b4"]["diagnostics"]["guard_events"]] == [
        "excluded"
    ] + ["known"] * 4
    assert [d["event"] for d in doc["evidence"]] == [1, 2, 3, 4]
    outer, inner = doc["evidence"][-1]["guards"]
    assert outer["header"]["text"] == "if (\r\n    café\r\n):"
    assert outer["transition"]["next_condition"] == inner["condition"]
    assert outer["transition"]["header"] == inner["header"]
    assert inner["transition"]["header"]["text"] == "else:"
    assert [outer["branch"], inner["branch"]] == ["if_false", "if_false"]
    assert [g["branch"] for g in doc["evidence"][0]["guards"]] == ["if_true"]
    assert doc["evidence"][0]["call_source"]["text"] == "send()"
    assert [
        q["span"]["start_line"]
        for q in doc["b4"]["diagnostics"]["guard_events"][-1]["requests"]
    ] == [2, 7, 7, 9]
    assert [
        q["span"]["end_line"]
        for q in doc["b4"]["diagnostics"]["guard_events"][-1]["requests"]
    ] == [4, 7, 7, 9]
    for forbidden in (args["authority"], args["produced"], h.trace):
        with pytest.raises(TypeError):
            m7.serialize_native_handoff(forbidden)
    with pytest.raises(TypeError, match="nonportable"):
        m7._value(args["produced"])


def test_empty_and_zero_cap_keep_distinct_runs_and_diagnostics(guarded, monkeypatch):
    validate = spy(monkeypatch, m7, "validate_retrieval_runs")
    with issued(guarded) as args:
        empty = pair(args, guarded, seeds=())
        zero = pair(args, guarded, cap=0, chunks=guarded_chunks(guarded))
    assert len({run.run_id for h in (empty, zero) for run in (h.b3_run, h.b4_run)}) == 4
    assert [call.args for call in validate.call_args_list] == [((),), ((),)]
    assert empty.events == empty.evidence == empty.b4.diagnostics.links == ()
    assert len(empty.inventory) == len(guarded.content.records) > 0
    assert not any(row.seen_events for row in empty.inventory)
    assert m7.shared_results(zero) == ()
    assert len(zero.b3.diagnostics.links) == 8
    assert {l.status for l in zero.b4.diagnostics.links} == {
        "missing_cover",
        "selection_budget_excluded",
    }


def test_reverse_retains_original_candidate_one():
    g = build(
        producers(
            [("one/app.py", "import app\n"), ("two/app.py", "")],
            config=configuration(roots=("one", "two")),
        )
    )
    seed = fid(g, "two/app.py")
    with issued(g) as args:
        h = pair(
            args,
            g,
            seeds=(seed,),
            policy=TraversalPolicyV1(
                "reverse", (RelationKind.IMPORTS,), "explore_candidates"
            ),
        )
    opening, candidate = h.events
    assert (
        opening.outcome == "candidates_opened" and opening.walked_destination_id is None
    )
    assert candidate.walk_direction == "reverse" and candidate.candidate_ordinal == 1
    assert candidate.native_target_id == candidate.walked_from_id == seed
    assert (
        candidate.native_source_id
        == candidate.walked_destination_id
        == fid(g, "one/app.py")
    )
    assert candidate.identity == opening.identity
    assert h.inventory[0].seen_events == (0, 1)


def test_execution_unknown_and_known_empty_remain_distinct():
    g = build(
        producers(
            [("app.py", "outside()\nif ready:\n    f=lambda: hidden()\n    send()\n")]
        )
    )
    with issued(g) as args:
        h = pair(args, g)
    assert [e.execution_state for e in h.evidence] == [
        "known_empty",
        "unknown",
        "known",
    ]
    assert h.evidence[1].guards == () and h.evidence[1].verification_limitations == (
        "anonymous_scope",
    )
    assert [len(e.requests) for e in h.b4.diagnostics.guard_events] == [0, 0, 1]


@pytest.mark.parametrize("name", ["guarded", "alternatives", "limited"])
def test_published_fixtures_reconstruct_both_runs(name):
    folder = FIXTURES / name
    candidate = (folder / "evidence.json").read_bytes()
    saved = json.loads((folder / "handoff.json").read_bytes())
    inputs = json.loads((folder / "input.json").read_bytes())
    graph, changes = cases(name)
    assert canonical_graph_evidence_v1(graph) == candidate
    assert [c.model_dump(mode="json") for c in changes["chunks"]] == inputs["chunks"]
    with issued(graph) as args:
        args["query"] = args["query"].model_validate(inputs["query"])
        policy = inputs["policy"]
        policy["kinds"] = tuple(RelationKind(kind) for kind in policy["kinds"])
        h = pair(
            args,
            graph,
            cap=inputs["selection_budget"],
            candidate=decode_graph_evidence_v1(candidate),
            seeds=tuple(inputs["seeds"]),
            chunks=tuple(CodeChunk.model_validate(c) for c in inputs["chunks"]),
            policy=TraversalPolicyV1(**policy),
            budget=TraversalBudgetV1(**inputs["budget"]),
            scope_limits=s6.AdmissionScopeLimitsV1(**inputs["scope_limits"]),
            index_limits=IndexLimitsV1(**inputs["index_limits"]),
        )
    doc = json.loads(m7.serialize_native_handoff(h))
    for key in ("b3_run", "b4_run"):
        assert UUID(doc[key]["run_id"]) != UUID(saved[key]["run_id"])
        doc[key]["run_id"] = saved[key]["run_id"]
    assert doc == saved
    saved_ids = {
        saved[key]["scorer"]: saved[key]["run_id"] for key in ("b3_run", "b4_run")
    }
    assert [
        r.model_dump(mode="json") | {"run_id": saved_ids[r.scorer]}
        for r in m7.shared_results(h)
    ] == inputs["expected_rows"]
    if name == "alternatives":
        omitted, projected = h.inventory
        assert (
            omitted.projection,
            omitted.nonrepresentable_reasons,
            omitted.seen_events,
        ) == ("shared_omitted", ("fileless_targets",), (0, 1, 2))
        assert projected.seen_events == (3,)
        assert [e.candidate_ordinal for e in h.events] == [None, 0, 1, None]
        assert [e.outcome for e in h.events] == [
            "candidates_opened",
            "discovered",
            "unavailable_endpoint",
            "unresolved",
        ]
    elif name == "limited":
        assert h.trace.stopped_by == ("max_retained_steps",)
        assert h.trace.termination == "resource_limit" and not h.trace.scope_exhausted
        assert h.trace.counters.retained_steps == 4
        assert {l.status for l in h.b4.diagnostics.links} == {
            "selected",
            "selection_budget_excluded",
            "missing_cover",
        }
    else:
        assert h.trace.scope_exhausted and h.trace.stopped_by == ()
        assert len(h.events) == 5


def test_invalid_budget_and_injected_internals_fail_before_acquisition(
    guarded, monkeypatch
):
    acquire = spy(monkeypatch, nt, "execute_common_traversal_and_project")

    class Subclass(int):
        pass

    with issued(guarded) as args:
        for cap in (-1, True, 1.0, None, Subclass(1)):
            with pytest.raises(ValueError, match="budget"):
                pair(args, guarded, cap=cap)
        for name in ("common", "projection", "resources", "corpus", "windows_by_slot"):
            with pytest.raises(TypeError, match=name):
                pair(args, guarded, **{name: object()})
        acquire.assert_not_called()
        assert s6.get_producer_output_v1(args["authority"], args["produced"]) is guarded


def test_native_rejections_do_not_fall_back_or_consume_caller_scope(
    guarded, monkeypatch
):
    forbidden = Mock(side_effect=AssertionError("legacy fallback"))
    for cls in (GraphRetriever, ExactVectorIndex, BM25Index):
        monkeypatch.setattr(cls, "search", forbidden)
    monkeypatch.setattr(BM25Index, "hybrid_search", forbidden)
    with issued(guarded) as args, issued(guarded) as other:
        q = args["query"]
        revision = q.revision.model_copy(update={"commit": "b" * 40})
        bad = replace(args["expected_binding"], fingerprint="0" * 64)
        for changes, reason in (
            ({"query": q.model_copy(update={"revision": revision})}, "revision"),
            ({"produced": other["produced"]}, "receipt"),
            ({"expected_binding": bad}, "binding"),
            ({"chunks": (chunk(fid(guarded, "app.py"), "forged"),)}, "text differs"),
            ({"seeds": ("0" * 32,)}, "Seed is absent"),
            (
                {"candidate": replay(cases("alternatives")[0])},
                "differs from independently",
            ),
        ):
            with pytest.raises(ValueError, match=reason):
                pair(args, guarded, **changes)
        assert pair(args, guarded).binding == args["expected_binding"]
        assert (
            s6.get_producer_output_v1(other["authority"], other["produced"]) is guarded
        )
        forbidden.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["projection", "validation", "cleanup", "interrupted"]
)
def test_publication_is_atomic_and_cleanup_preserves_primary(
    guarded, monkeypatch, fault
):
    primary = (
        KeyboardInterrupt("interrupt")
        if fault == "interrupted"
        else RuntimeError(fault)
    )
    order = []

    def track(patch, name):
        original = getattr(nt, name)

        def release(*args):
            order.append(name)
            original(*args)
            if fault == "interrupted":
                raise RuntimeError(name)
            if fault == "cleanup" and name == "release_traversal_result_v1":
                raise primary

        patch.setattr(nt, name, release)

    with issued(guarded) as args:
        with monkeypatch.context() as patch:
            for name in (
                "release_traversal_result_v1",
                "release_adjacency_index_v1",
                "cleanup_m2_resources",
            ):
                track(patch, name)
            if fault == "projection":
                patch.setattr(
                    s6, "get_traversal_event_evidence_v1", Mock(side_effect=primary)
                )
            if fault in ("validation", "interrupted"):
                patch.setattr(m7, "validate_retrieval_runs", Mock(side_effect=primary))
            with pytest.raises(type(primary)) as caught:
                pair(args, guarded, chunks=guarded_chunks(guarded))
            assert caught.value is primary
        assert order == [
            "release_traversal_result_v1",
            "release_adjacency_index_v1",
            "cleanup_m2_resources",
        ]
        if fault == "interrupted":
            assert len(primary.__notes__) == 3
            for name, note in zip(order, primary.__notes__, strict=True):
                assert name in note
        assert s6.get_producer_output_v1(args["authority"], args["produced"]) is guarded
        assert pair(args, guarded).trace.counters.retained_steps == 5


@pytest.mark.parametrize("fault", ["windows", "inventory"])
def test_lost_internal_inventory_prevents_publication(guarded, monkeypatch, fault):
    original = nt.execute_common_traversal_and_project

    def disrupt(**kwargs):
        p, r = original(**kwargs)
        if fault == "windows":
            changed = replace(p.common_input, buckets=(*p.common_input.buckets,))
            return replace(p, common_input=changed), r
        return p, replace(r, admission=replace(r.admission, _fresh_chunks=()))

    with issued(guarded) as args:
        with monkeypatch.context() as patch:
            patch.setattr(nt, "execute_common_traversal_and_project", disrupt)
            with pytest.raises(ValueError, match="inventory"):
                pair(args, guarded, chunks=guarded_chunks(guarded))
        assert pair(args, guarded).binding == args["expected_binding"]
