"""Independent BFS traces and counters; fixture source is never executed."""

import copy
from dataclasses import FrozenInstanceError, fields, replace
from unittest.mock import patch

import pytest

from src.ingestion.snapshot import ingest_snapshot
from src.knowledge_graph import adjacency as ix
from src.knowledge_graph import admission as a
from src.knowledge_graph import traversal as t
from src.knowledge_graph.consumer_contract import (
    RevisionV1,
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.schemas.graph import RelationKind, Resolution
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_adjacency import opened
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)

POLICY = t.TraversalPolicyV1(kinds=(RelationKind.IMPORTS,))
BUDGET = t.TraversalBudgetV1(3, 256, 4096, 4096, 16)


def graph_for(edges):
    return build(
        producers(
            [
                (f"{name}.py", "".join(f"import {target}\n" for target in targets))
                for name, targets in edges.items()
            ]
        )
    )


def ids(graph, *names):
    rev = graph.content.revision.to_shared()
    return tuple(rev.file_id_for(f"{name}.py") for name in names)


@pytest.fixture
def factory():
    owners = []

    def make(graph, *, limits=None):
        owner, scope, _receipt, handle = opened(graph, scope_limits=limits)
        owners.append(owner)
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        return scope, handle, index

    yield make
    for owner in owners:
        a.close_admission_authority_v1(owner)


def bfs(context, start, *, budget=BUDGET, policy=POLICY):
    return t.breadth_first_v1(*context, start, policy=policy, budget=budget)


def counts(result):
    c = result.counters
    return (
        c.discovered_nodes,
        c.retained_visits,
        c.expanded_nodes,
        c.expanded_states,
        c.completed_expansions,
        c.occurrence_examinations,
        c.candidate_examinations,
        c.retained_steps,
    )


def test_default_policy_and_explicit_experimental_budget():
    assert t.TraversalPolicyV1() == t.TraversalPolicyV1(
        "forward", (RelationKind.CALLS,), "resolved_only", "s6-native-endpoints/1"
    )
    assert BUDGET == t.TraversalBudgetV1(3, 256, 4096, 4096, 16)


def test_empty_graph_and_zero_limits(factory):
    context = factory(graph_for({}))
    result = t.expand_neighborhood_v1(
        *context, (), policy=POLICY, budget=t.TraversalBudgetV1(0, 0, 0, 0, 0)
    )
    assert result.seeds == result.visits == result.steps == ()
    assert counts(result) == (0,) * 8
    assert result.termination == "frontier_exhausted" and result.scope_exhausted
    assert not result.depth_boundary_reached and result.stopped_by == ()


def test_fifo_diamond_cycle_parallel_selfloop_and_witness(factory):
    graph = graph_for(
        {"a": ("b", "c", "b", "a"), "b": ("d",), "c": ("d",), "d": ("a",), "z": ()}
    )
    context = factory(graph)
    A, B, C, D, _ = ids(graph, "a", "b", "c", "d", "z")
    result = bfs(context, A)
    assert [(v.node_id, v.seed_id, v.depth, v.parent_step) for v in result.visits] == [
        (A, A, 0, None),
        (B, A, 1, 0),
        (C, A, 1, 1),
        (D, A, 2, 4),
    ]
    assert [s.outcome for s in result.steps] == [
        "discovered",
        "discovered",
        "already_discovered",
        "self_loop",
        "discovered",
        "already_discovered",
        "already_discovered",
    ]
    assert [s.identity for s in result.steps] == [
        (RelationKind.IMPORTS, A, n) for n in range(4)
    ] + [
        (RelationKind.IMPORTS, B, 0),
        (RelationKind.IMPORTS, C, 0),
        (RelationKind.IMPORTS, D, 0),
    ]
    assert [s.from_visit for s in result.steps] == [0, 0, 0, 0, 1, 2, 3]
    assert [s.to_visit for s in result.steps] == [1, 2, None, None, 3, None, None]
    assert counts(result) == (4, 4, 4, 4, 4, 7, 0, 7)
    assert result.termination == "frontier_exhausted"
    again = bfs(context, A)
    assert result == again and result is not again
    assert a._require_result(context[0], context[1], again).result is again


def test_multi_seed_stable_dedup_and_root_provenance(factory):
    graph = graph_for({"a": ("c",), "b": ("c", "d"), "c": (), "d": ()})
    context = factory(graph)
    A, B, C, D = ids(graph, "a", "b", "c", "d")
    result = t.expand_neighborhood_v1(*context, (B, A, B), policy=POLICY, budget=BUDGET)
    assert result.seeds == (B, A)
    assert [(v.node_id, v.seed_id, v.depth, v.parent_step) for v in result.visits] == [
        (B, B, 0, None),
        (A, A, 0, None),
        (C, B, 1, 0),
        (D, B, 1, 1),
    ]
    assert result.counters.input_seeds == 3 and result.counters.effective_seeds == 2
    assert result.steps[-1].outcome == "already_discovered"


@pytest.mark.parametrize(
    "budget,expected,termination,boundary,stops",
    [
        (
            t.TraversalBudgetV1(0, 1, 0, 0, 1),
            (1, 1, 0, 0, 0, 0, 0, 0),
            "depth_scope_exhausted",
            True,
            (),
        ),
        (
            t.TraversalBudgetV1(1, 2, 1, 1, 1),
            (2, 2, 1, 1, 1, 1, 0, 1),
            "depth_scope_exhausted",
            True,
            (),
        ),
        (
            t.TraversalBudgetV1(2, 2, 1, 1, 1),
            (2, 2, 2, 2, 2, 1, 0, 1),
            "frontier_exhausted",
            False,
            (),
        ),
        (
            t.TraversalBudgetV1(2, 1, 1, 1, 1),
            (1, 1, 1, 1, 0, 1, 0, 1),
            "resource_limit",
            False,
            ("max_discovered_nodes",),
        ),
        (
            t.TraversalBudgetV1(2, 2, 0, 0, 1),
            (1, 1, 1, 1, 0, 0, 0, 0),
            "resource_limit",
            False,
            ("max_edge_examinations", "max_retained_steps"),
        ),
        (
            t.TraversalBudgetV1(2, 2, 0, 1, 1),
            (1, 1, 1, 1, 0, 0, 0, 0),
            "resource_limit",
            False,
            ("max_edge_examinations",),
        ),
        (
            t.TraversalBudgetV1(2, 2, 1, 0, 1),
            (1, 1, 1, 1, 0, 0, 0, 0),
            "resource_limit",
            False,
            ("max_retained_steps",),
        ),
    ],
)
def test_exact_architecture_counter_table(
    factory, budget, expected, termination, boundary, stops
):
    graph = graph_for({"a": ("b",), "b": ()})
    result = bfs(factory(graph), ids(graph, "a")[0], budget=budget)
    assert counts(result) == expected
    assert (result.termination, result.depth_boundary_reached, result.stopped_by) == (
        termination,
        boundary,
        stops,
    )
    assert result.scope_exhausted == (not stops)
    if stops == ("max_discovered_nodes",):
        assert result.steps[-1].outcome == "node_budget_blocked"
        assert result.steps[-1].to_node_id == ids(graph, "b")[0]
        assert result.steps[-1].to_visit is None


def test_isolated_zero_work_budget_expands_naturally(factory):
    graph = graph_for({"a": ()})
    result = bfs(
        factory(graph), ids(graph, "a")[0], budget=t.TraversalBudgetV1(1, 1, 0, 0, 1)
    )
    assert counts(result) == (1, 1, 1, 1, 1, 0, 0, 0)
    assert result.termination == "frontier_exhausted"


@pytest.mark.parametrize(
    "direction,start,expected",
    [
        ("forward", "b", ("b", "c")),
        ("reverse", "b", ("b", "a")),
        ("bidirectional", "b", ("b", "a", "c")),
    ],
)
def test_native_direction_is_not_walk_direction(factory, direction, start, expected):
    graph = graph_for({"a": ("b",), "b": ("c",), "c": ()})
    result = bfs(
        factory(graph),
        ids(graph, start)[0],
        budget=replace(BUDGET, max_depth=1),
        policy=replace(POLICY, direction=direction),
    )
    assert tuple(v.node_id for v in result.visits) == ids(graph, *expected)
    A, B, C = ids(graph, "a", "b", "c")
    for step in result.steps:
        assert (step.native_source_id, step.native_target_id) == (
            (A, B) if step.identity[1] == A else (B, C)
        )
        if step.walk_direction == "reverse":
            assert step.to_node_id == step.native_source_id


def uncertain_graph():
    config = configuration(roots=("one", "two"))
    return build(
        producers([("one/app.py", "import app\n"), ("two/app.py", "")], config=config)
    )


@pytest.mark.parametrize(
    "direction,start,candidate_ordinals,outcomes,expected",
    [
        ("forward", 0, (0, 1), ("self_loop", "discovered"), (2, 2, 1, 1, 1, 1, 2, 3)),
        ("reverse", 0, (0,), ("self_loop",), (1, 1, 1, 1, 1, 1, 1, 2)),
        ("reverse", 1, (1,), ("discovered",), (2, 2, 1, 1, 1, 1, 1, 2)),
        (
            "bidirectional",
            0,
            (0, 1),
            ("self_loop", "discovered"),
            (2, 2, 1, 1, 1, 1, 2, 3),
        ),
        ("bidirectional", 1, (1,), ("discovered",), (2, 2, 1, 1, 1, 1, 1, 2)),
    ],
)
def test_exact_candidate_incidence_table(
    factory, direction, start, candidate_ordinals, outcomes, expected
):
    graph = uncertain_graph()
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("one/app.py")
    B = graph.content.revision.to_shared().file_id_for("two/app.py")
    result = bfs(
        context,
        (A, B)[start],
        budget=replace(BUDGET, max_depth=1),
        policy=replace(POLICY, direction=direction, uncertainty="explore_candidates"),
    )
    assert result.steps[0].outcome == "candidates_opened"
    assert result.steps[0].native_target_id is None
    assert tuple(s.candidate_ordinal for s in result.steps[1:]) == candidate_ordinals
    assert tuple(s.outcome for s in result.steps[1:]) == outcomes
    assert counts(result) == expected
    for step in result.steps:
        assert step.identity == (RelationKind.IMPORTS, A, 0)
        assert step.native_source_id == A and step.resolution is Resolution.UNCERTAIN
    for step in result.steps[1:]:
        assert step.native_target_id == (A, B)[step.candidate_ordinal]


def test_uncertainty_exclusion_and_opening_budget(factory):
    graph = uncertain_graph()
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("one/app.py")
    excluded = bfs(context, A)
    assert [s.outcome for s in excluded.steps] == ["uncertain_excluded"]
    assert counts(excluded) == (1, 1, 1, 1, 1, 1, 0, 1)
    opened = bfs(
        context,
        A,
        budget=t.TraversalBudgetV1(1, 3, 1, 1, 1),
        policy=replace(POLICY, uncertainty="explore_candidates"),
    )
    assert [s.outcome for s in opened.steps] == ["candidates_opened"]
    assert counts(opened) == (1, 1, 1, 1, 0, 1, 0, 1)
    assert opened.stopped_by == ("max_edge_examinations", "max_retained_steps")


def test_collapsed_choices_preserve_original_ordinals_and_reverse_events(factory):
    config = configuration(roots=("", "src"))
    graph = build(
        producers(
            [
                ("src/__init__.py", ""),
                ("src/pkg/__init__.py", ""),
                ("src/pkg/app.py", "from . import child\n"),
                ("src/pkg/child.py", ""),
            ],
            config=config,
        )
    )
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("src/pkg/app.py")
    B = graph.content.revision.to_shared().file_id_for("src/pkg/child.py")
    result = bfs(
        context,
        B,
        budget=replace(BUDGET, max_depth=1),
        policy=replace(POLICY, direction="reverse", uncertainty="explore_candidates"),
    )
    assert [s.candidate_ordinal for s in result.steps] == [None, 0, 1]
    assert [s.outcome for s in result.steps] == [
        "candidates_opened",
        "discovered",
        "already_discovered",
    ]
    assert all(s.to_node_id == A for s in result.steps[1:])
    assert counts(result) == (2, 2, 1, 1, 1, 1, 2, 3)
    assert (
        graph.content.records[0].shared_value is None
    )  # collapsed native choice omission survives


def test_fileless_candidate_is_charged_without_invented_endpoint(factory):
    config = configuration(roots=("one", "two"))
    graph = build(
        producers(
            [("app.py", "import pkg\n"), ("one/pkg.py", ""), ("two/pkg/leaf.py", "")],
            config=config,
        )
    )
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("app.py")
    result = bfs(context, A, policy=replace(POLICY, uncertainty="explore_candidates"))
    assert [s.candidate_ordinal for s in result.steps] == [None, 0, 1]
    assert result.steps[-1].outcome == "unavailable_endpoint"
    assert (
        result.steps[-1].native_target_id
        is result.steps[-1].to_node_id
        is result.steps[-1].to_visit
        is None
    )
    assert counts(result) == (2, 2, 2, 2, 2, 1, 2, 3)


def test_unresolved_and_filtered_occurrences_are_charged(factory):
    graph = graph_for({"a": ("missing",)})
    context = factory(graph)
    A = ids(graph, "a")[0]
    result = bfs(context, A)
    assert [s.outcome for s in result.steps] == ["unresolved"]
    filtered = bfs(context, A, policy=t.TraversalPolicyV1())
    assert [s.outcome for s in filtered.steps] == ["kind_excluded"]
    for r in (result, filtered):
        assert counts(r) == (1, 1, 1, 1, 1, 1, 0, 1)
        assert r.steps[0].native_target_id is None


def test_singleton_uncertainty_and_unknown_execution_guards(factory):
    graph = build(
        producers(
            [("app.py", "if flag:\n def maybe(): pass\nmaybe()\nf=lambda: hidden()\n")]
        )
    )
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("app.py")
    result = bfs(
        context, A, policy=t.TraversalPolicyV1(uncertainty="explore_candidates")
    )
    calls = [r for r in graph.content.records if r.identity[0] is RelationKind.CALLS]
    assert calls[0].consolidated_resolution.state is Resolution.UNCERTAIN
    assert len(calls[0].consolidated_resolution.candidates) == 1
    candidate = next(
        s
        for s in result.steps
        if s.identity == calls[0].identity and s.candidate_ordinal == 0
    )
    assert (
        candidate.resolution is Resolution.UNCERTAIN
        and candidate.outcome == "discovered"
    )
    assert calls[1].shared_value is None
    assert (
        next(s for s in result.steps if s.identity == calls[1].identity).outcome
        == "unresolved"
    )


@pytest.mark.parametrize("field", [f.name for f in fields(t.TraversalBudgetV1)])
@pytest.mark.parametrize("invalid", [True, -1, 1.0, "1", None])
def test_budget_requires_exact_nonnegative_integers(field, invalid):
    with pytest.raises((TypeError, ValueError)):
        replace(BUDGET, **{field: invalid})


@pytest.mark.parametrize(
    "change",
    [
        {"direction": "sideways"},
        {"direction": True},
        {"uncertainty": "certain"},
        {"topology_profile": "other"},
        {"kinds": ()},
        {"kinds": []},
        {"kinds": (RelationKind.IMPORTS, RelationKind.CALLS)},
        {"kinds": (RelationKind.CALLS, RelationKind.CALLS)},
        {"kinds": ("calls",)},
    ],
)
def test_invalid_policy_rejected(change):
    with pytest.raises((TypeError, ValueError)):
        replace(POLICY, **change)


@pytest.mark.parametrize(
    "seeds,budget",
    [
        ("not-a-tuple", BUDGET),
        ((True,), BUDGET),
        (("bad",), BUDGET),
        ((), None),
    ],
)
def test_invalid_query_is_atomic(factory, seeds, budget):
    context = factory(graph_for({"a": ()}))
    with pytest.raises((TypeError, ValueError)):
        t.expand_neighborhood_v1(*context, seeds, policy=POLICY, budget=budget)
    assert context[0]._results == {} and context[0]._pending_results == 0


def test_raw_seed_limit_precedes_dedup_and_node_limit(factory):
    graph = graph_for({"a": (), "b": ()})
    context = factory(graph)
    A, B = ids(graph, "a", "b")
    for seeds, budget in [
        ((A, A), replace(BUDGET, max_seeds=1)),
        ((A,), replace(BUDGET, max_discovered_nodes=0)),
        ((A, B), replace(BUDGET, max_discovered_nodes=1)),
        (("repo@" + "f" * 40 + ":missing.py",), BUDGET),
    ]:
        with pytest.raises(ValueError):
            t.expand_neighborhood_v1(*context, seeds, policy=POLICY, budget=budget)
    assert context[0]._results == {}


@pytest.mark.parametrize("copy_index", [copy.copy, lambda i: replace(i)])
def test_copied_or_equal_index_not_issued(factory, copy_index):
    graph = graph_for({"a": ()})
    scope, handle, index = factory(graph)
    with pytest.raises(a.AdmissionError):
        bfs((scope, handle, copy_index(index)), ids(graph, "a")[0])
    assert scope._results == {}


def test_index_deepcopy_is_rejected_by_immutable_mapping(factory):
    context = factory(graph_for({"a": ()}))
    with pytest.raises(TypeError, match="mappingproxy"):
        copy.deepcopy(context[2])


def test_foreign_index_and_process_rejected_before_work(factory):
    graph = graph_for({"a": ()})
    first, second = factory(graph), factory(graph)
    with patch.object(t, "_bfs", side_effect=AssertionError("must not search")):
        with pytest.raises(a.AdmissionError):
            bfs((*first[:2], second[2]), ids(graph, "a")[0])
        with (
            patch.object(a.os, "getpid", return_value=-1),
            pytest.raises(a.AdmissionError),
        ):
            bfs(first, ids(graph, "a")[0])


def test_public_values_are_immutable_guard_free_and_bound(factory):
    graph = graph_for({"a": ("b",), "b": ()})
    context = factory(graph)
    result = bfs(context, ids(graph, "a")[0])
    assert result.binding == context[2].binding
    assert result.query_target is None and result.algorithm == "bfs"
    for value, name in [
        (result, "seeds"),
        (result.visits[0], "depth"),
        (result.steps[0], "outcome"),
        (result.counters, "retained_steps"),
        (result.policy, "direction"),
        (result.budget, "max_depth"),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, None)
    names = {
        f.name
        for cls in (t.TraversalResultV1, t.VisitV1, t.TraversalStepV1)
        for f in fields(cls)
    }
    assert not names & {
        "graph",
        "guards",
        "context",
        "condition",
        "header",
        "authority",
        "admission",
    }
    assert result.steps[0].to_visit == 1


@pytest.mark.parametrize(
    "change",
    [
        {"scope_exhausted": False},
        {"depth_boundary_reached": True},
        {"seeds": ()},
        {"algorithm": "unapproved"},
        {"query_target": "bad"},
        {"termination": "target_found"},
        {"stopped_by": ("max_retained_steps", "max_edge_examinations")},
        {"steps": []},
        {"visits": []},
        {"scope_exhausted": 1},
    ],
)
def test_invalid_result_values_not_accepted(factory, change):
    graph = graph_for({"a": ("b",), "b": ()})
    result = bfs(factory(graph), ids(graph, "a")[0])
    with pytest.raises((TypeError, ValueError)):
        replace(result, **change)


@pytest.mark.parametrize(
    "change",
    [
        {"ordinal": True},
        {"from_visit": -1},
        {"to_visit": None},
        {"outcome": "made_up"},
        {"walk_direction": "bidirectional"},
        {"candidate_ordinal": 0},
        {"native_target_id": None},
        {"outcome": "unresolved", "to_visit": None},
        {"outcome": "kind_excluded", "to_visit": None},
    ],
)
def test_invalid_step_shape(factory, change):
    graph = graph_for({"a": ("b",), "b": ()})
    step = bfs(factory(graph), ids(graph, "a")[0]).steps[0]
    with pytest.raises((TypeError, ValueError)):
        replace(step, **change)


def test_atomic_constructor_or_publication_failure_releases_reservation(factory):
    graph = graph_for({"a": ()})
    context = factory(graph)
    for helper in ("_bfs",):
        with (
            patch.object(
                t, helper, side_effect=RuntimeError("independent construction defect")
            ),
            pytest.raises(RuntimeError),
        ):
            bfs(context, ids(graph, "a")[0])
    assert context[0]._results == {} and context[0]._pending_results == 0
    result = bfs(context, ids(graph, "a")[0])
    assert a._require_result(*context[:2], result).result is result


def test_reference_fifo_oracle_bounded_topologies(factory):
    # Independent node-only oracle, without production adjacency/traversal helpers.
    fixtures = [
        {"a": ("b", "c"), "b": ("d",), "c": ("d",), "d": ()},
        {"a": ("a", "b", "b"), "b": ("a",), "c": ()},
        {"a": (), "b": (), "c": ()},
    ]
    for edges in fixtures:
        graph = graph_for(edges)
        context = factory(graph)
        for depth in range(4):
            labels = ["a"]
            depths = {"a": 0}
            position = 0
            while position < len(labels):
                current = labels[position]
                position += 1
                if depths[current] == depth:
                    continue
                for target in edges[current]:
                    if target not in depths:
                        depths[target] = depths[current] + 1
                        labels.append(target)
            result = bfs(
                context, ids(graph, "a")[0], budget=replace(BUDGET, max_depth=depth)
            )
            assert tuple(v.node_id for v in result.visits) == ids(graph, *labels)
            assert [v.depth for v in result.visits] == [
                depths[label] for label in labels
            ]


def test_historical_pinned_producer_replay_and_deterministic_traversal(tmp_path):
    revision = commit_fixture(
        tmp_path, {"a.py": b"import b\nimport b\n", "b.py": b"import a\n"}
    )
    write_files(tmp_path, {"a.py": b"import newer\n"})
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-m", "newer fixture")
    write_files(tmp_path, {"a.py": b"dirty_only()\n"})
    config = configuration()
    observed = []

    def runner(*, plan):
        source = ingest_snapshot(
            tmp_path,
            revision,
            plan.producer_config.ingestion.to_policy(),
            allowed_root=tmp_path,
        )
        observed.append(source)
        snapshot, parsed, _ = producers(source=source, config=plan.producer_config)
        return build_graph_evidence_v1(
            snapshot, parsed, producer_config=plan.producer_config
        )

    owner = a.create_admission_authority_v1(
        plan=a.AuthorizedProducerPlanV1(
            str(tmp_path), RevisionV1.from_shared(revision), config
        ),
        producer=runner,
        limits=a.AuthorityLimitsV1(),
    )
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        first, rebuilt = (
            a.run_authorized_producer_v1(owner),
            a.run_authorized_producer_v1(owner),
        )
        original = a.get_producer_output_v1(owner, first)
        candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
        handle = a.admit_replayed_graph_evidence_v1(
            owner, scope, candidate, produced=rebuilt
        )
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        A, B = revision.file_id_for("a.py"), revision.file_id_for("b.py")
        result = bfs((scope, handle, index), A)
        repeat = bfs((scope, handle, index), A)
        assert result == repeat and result is not repeat
        assert result.binding.revision == RevisionV1.from_shared(revision)
        assert tuple(v.node_id for v in result.visits) == (A, B)
        assert [s.identity for s in result.steps] == [
            (RelationKind.IMPORTS, A, 0),
            (RelationKind.IMPORTS, A, 1),
            (RelationKind.IMPORTS, B, 0),
        ]
        assert [s.outcome for s in result.steps] == [
            "discovered",
            "already_discovered",
            "already_discovered",
        ]
        assert observed[0] is not observed[1]
        assert observed[0].source_texts[A] == "import b\nimport b\n"
        assert (
            original.fingerprint == a.get_producer_output_v1(owner, rebuilt).fingerprint
        )
    finally:
        a.close_admission_authority_v1(owner)


@pytest.mark.parametrize(
    "work,trace,expected_stop",
    [
        (1, 8, ("max_edge_examinations",)),
        (8, 1, ("max_retained_steps",)),
        (1, 1, ("max_edge_examinations", "max_retained_steps")),
    ],
)
def test_positive_budget_stops_before_next_occurrence(
    factory, work, trace, expected_stop
):
    graph = graph_for({"a": ("b", "c"), "b": (), "c": ()})
    result = bfs(
        factory(graph),
        ids(graph, "a")[0],
        budget=t.TraversalBudgetV1(2, 3, work, trace, 1),
    )
    assert counts(result) == (2, 2, 1, 1, 0, 1, 0, 1)
    assert result.steps[0].outcome == "discovered"
    assert result.stopped_by == expected_stop and not result.scope_exhausted


def test_candidate_node_block_is_charged_after_opening(factory):
    graph = uncertain_graph()
    A = graph.content.revision.to_shared().file_id_for("one/app.py")
    result = bfs(
        factory(graph),
        A,
        budget=t.TraversalBudgetV1(2, 1, 3, 3, 1),
        policy=replace(POLICY, uncertainty="explore_candidates"),
    )
    assert [s.outcome for s in result.steps] == [
        "candidates_opened",
        "self_loop",
        "node_budget_blocked",
    ]
    assert [s.candidate_ordinal for s in result.steps] == [None, 0, 1]
    assert counts(result) == (1, 1, 1, 1, 0, 1, 2, 3)
    assert result.stopped_by == ("max_discovered_nodes",)


def test_bidirectional_resolved_selfloop_is_examined_once(factory):
    graph = graph_for({"a": ("a",)})
    result = bfs(
        factory(graph),
        ids(graph, "a")[0],
        policy=replace(POLICY, direction="bidirectional"),
        budget=t.TraversalBudgetV1(1, 1, 1, 1, 1),
    )
    assert counts(result) == (1, 1, 1, 1, 1, 1, 0, 1)
    assert result.steps[0].outcome == "self_loop"
    assert result.steps[0].walk_direction == "forward"
    assert result.termination == "frontier_exhausted"


def test_well_formed_missing_seed_is_atomic(factory):
    context = factory(graph_for({"a": ()}))
    with pytest.raises(ValueError, match="absent"):
        bfs(context, "0" * 32)
    assert context[0]._results == {} and context[0]._pending_results == 0


@pytest.mark.parametrize(
    "change",
    [
        {"ordinal": 7},
        {"from_visit": 4},
        {"to_visit": 0},
        {"outcome": "already_discovered", "to_visit": None},
        {"outcome": "self_loop", "to_visit": None},
        {"outcome": "node_budget_blocked", "to_visit": None},
        {"outcome": "shallower_revisit"},
    ],
)
def test_forged_discovery_history_rejected(factory, change):
    graph = graph_for({"a": ("b",), "b": ()})
    result = bfs(factory(graph), ids(graph, "a")[0])
    bad_step = replace(result.steps[0], **change)
    with pytest.raises(ValueError):
        replace(result, steps=(bad_step,))


@pytest.mark.parametrize(
    "change",
    [
        {"node_id": "0" * 32},
        {"seed_id": "0" * 32},
        {"depth": 2},
        {"parent_step": 4},
        {"ordinal": 4},
    ],
)
def test_forged_parent_witness_rejected(factory, change):
    graph = graph_for({"a": ("b",), "b": ()})
    result = bfs(factory(graph), ids(graph, "a")[0])
    bad_child = replace(result.visits[1], **change)
    with pytest.raises(ValueError):
        replace(result, visits=(result.visits[0], bad_child))


def test_counter_and_root_invariants():
    with pytest.raises(ValueError):
        t.VisitV1(0, "a" * 32, "a" * 32, 1, None)
    with pytest.raises(ValueError):
        t.VisitV1(0, "a" * 32, "b" * 32, 0, None)
    with pytest.raises(ValueError):
        t.TraversalCountersV1(0, 1, 1, 1, 0, 0, 0, 0, 0, 0)


def test_historical_uncertain_candidates_remain_native_and_pinned(tmp_path):
    revision = commit_fixture(
        tmp_path, {"one/app.py": b"import app\nimport app\n", "two/app.py": b""}
    )
    write_files(tmp_path, {"one/app.py": b"import newer\n"})
    git(tmp_path, "add", "one/app.py")
    git(tmp_path, "commit", "-m", "later uncertain fixture")
    write_files(tmp_path, {"one/app.py": b"dirty_only()\n"})
    config = configuration(roots=("one", "two"))

    def runner(*, plan):
        source = ingest_snapshot(
            tmp_path,
            revision,
            plan.producer_config.ingestion.to_policy(),
            allowed_root=tmp_path,
        )
        return build(producers(source=source, config=plan.producer_config))

    owner = a.create_admission_authority_v1(
        plan=a.AuthorizedProducerPlanV1(
            str(tmp_path), RevisionV1.from_shared(revision), config
        ),
        producer=runner,
        limits=a.AuthorityLimitsV1(),
    )
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(owner)
        original = a.get_producer_output_v1(owner, receipt)
        rebuilt = a.run_authorized_producer_v1(owner)
        handle = a.admit_replayed_graph_evidence_v1(
            owner,
            scope,
            decode_graph_evidence_v1(canonical_graph_evidence_v1(original)),
            produced=rebuilt,
        )
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        A = revision.file_id_for("one/app.py")
        policy = replace(POLICY, uncertainty="explore_candidates")
        result = bfs((scope, handle, index), A, policy=policy)
        assert result == bfs((scope, handle, index), A, policy=policy)
        assert result.binding.revision == RevisionV1.from_shared(revision)
        assert [s.candidate_ordinal for s in result.steps] == [None, 0, 1, None, 0, 1]
        assert [s.outcome for s in result.steps] == [
            "candidates_opened",
            "self_loop",
            "discovered",
            "candidates_opened",
            "self_loop",
            "already_discovered",
        ]
        assert [s.identity for s in result.steps] == [
            (RelationKind.IMPORTS, A, 0)
        ] * 3 + [(RelationKind.IMPORTS, A, 1)] * 3
        assert all(s.resolution is Resolution.UNCERTAIN for s in result.steps)
    finally:
        a.close_admission_authority_v1(owner)


def dfs(context, start, *, budget=BUDGET, policy=POLICY):
    return t.depth_first_v1(*context, start, policy=policy, budget=budget)


def path(context, source, target, *, budget=BUDGET, policy=POLICY):
    return t.minimum_hop_path_v1(*context, source, target, policy=policy, budget=budget)


def test_dfs_mandatory_shallower_reopening_keeps_old_witness(factory):
    graph = graph_for({"a": ("b", "x"), "b": ("c",), "c": ("x",), "x": ("y",), "y": ()})
    context = factory(graph)
    A, B, C, X, Y = ids(graph, "a", "b", "c", "x", "y")
    result = dfs(context, A)
    assert [(v.node_id, v.depth, v.parent_step) for v in result.visits] == [
        (A, 0, None),
        (B, 1, 0),
        (C, 2, 1),
        (X, 3, 2),
        (X, 1, 3),
        (Y, 2, 4),
    ]
    assert [v.seed_id for v in result.visits] == [A] * 6
    assert [s.outcome for s in result.steps] == ["discovered"] * 3 + [
        "shallower_revisit",
        "discovered",
    ]
    assert [s.from_visit for s in result.steps] == [0, 1, 2, 0, 4]
    assert [s.to_visit for s in result.steps] == [1, 2, 3, 4, 5]
    assert counts(result) == (5, 6, 5, 5, 5, 5, 0, 5)
    assert result.algorithm == "dfs" and result.termination == "depth_scope_exhausted"
    assert result.depth_boundary_reached and result.scope_exhausted
    assert result.visits[3].parent_step == 2 and result.visits[3].depth == 3
    assert result.visits[4].parent_step == 3 and result.visits[4].depth == 1
    assert result == dfs(context, A)
    site = a.get_traversal_event_site_v1(
        *context[:2], a.TraversalEventRefV1(result, 3), expected_binding=result.binding
    )
    assert (
        site.choice.outcome == "shallower_revisit" and site.choice.native_target_id == X
    )


def test_dfs_multiple_strict_improvements_at_exact_unique_node_capacity(factory):
    graph = graph_for(
        {
            "a": ("b", "x"),
            "b": ("c", "x"),
            "c": ("d",),
            "d": ("x",),
            "x": ("y",),
            "y": ("z",),
            "z": (),
        }
    )
    context = factory(graph)
    A = ids(graph, "a")[0]
    result = dfs(context, A, budget=t.TraversalBudgetV1(4, 7, 32, 32, 1))
    assert [v.depth for v in result.visits] == [0, 1, 2, 3, 4, 2, 3, 4, 1, 2, 3]
    assert [s.outcome for s in result.steps] == ["discovered"] * 4 + [
        "shallower_revisit",
        "discovered",
        "discovered",
    ] + ["shallower_revisit"] * 3
    assert counts(result) == (7, 11, 7, 9, 9, 10, 0, 10)
    assert result.stopped_by == () and result.scope_exhausted


def test_dfs_depth_first_order_parent_resumption_parallel_cycle_and_selfloop(factory):
    graph = graph_for(
        {"a": ("b", "c", "b", "a"), "b": ("d",), "c": ("d",), "d": ("a",)}
    )
    context = factory(graph)
    A, B, C, D = ids(graph, "a", "b", "c", "d")
    result = dfs(context, A, budget=replace(BUDGET, max_depth=4))
    assert tuple(v.node_id for v in result.visits) == (A, B, D, C)
    assert [s.identity for s in result.steps] == [
        (RelationKind.IMPORTS, A, 0),
        (RelationKind.IMPORTS, B, 0),
        (RelationKind.IMPORTS, D, 0),
        (RelationKind.IMPORTS, A, 1),
        (RelationKind.IMPORTS, C, 0),
        (RelationKind.IMPORTS, A, 2),
        (RelationKind.IMPORTS, A, 3),
    ]
    assert [s.outcome for s in result.steps] == [
        "discovered",
        "discovered",
        "already_discovered",
        "discovered",
        "already_discovered",
        "already_discovered",
        "self_loop",
    ]
    assert counts(result) == (4, 4, 4, 4, 4, 7, 0, 7)
    assert all(
        s.to_visit is None
        for s in result.steps
        if s.outcome in ("already_discovered", "self_loop")
    )
    assert not any(s.outcome == "shallower_revisit" for s in result.steps)


@pytest.mark.parametrize(
    "depth,expected,termination",
    [
        (0, (1, 1, 0, 0, 0, 0, 0, 0), "depth_scope_exhausted"),
        (1, (1, 1, 1, 1, 1, 0, 0, 0), "frontier_exhausted"),
    ],
)
def test_dfs_isolated_and_depth_zero(factory, depth, expected, termination):
    graph = graph_for({"a": ()})
    result = dfs(
        factory(graph),
        ids(graph, "a")[0],
        budget=t.TraversalBudgetV1(depth, 1, 0, 0, 1),
    )
    assert counts(result) == expected and result.termination == termination


@pytest.mark.parametrize(
    "budget,expected,stops",
    [
        (
            t.TraversalBudgetV1(3, 4, 0, 0, 1),
            (1, 1, 1, 1, 0, 0, 0, 0),
            ("max_edge_examinations", "max_retained_steps"),
        ),
        (
            t.TraversalBudgetV1(3, 4, 1, 8, 1),
            (2, 2, 2, 2, 0, 1, 0, 1),
            ("max_edge_examinations",),
        ),
        (
            t.TraversalBudgetV1(3, 4, 8, 1, 1),
            (2, 2, 2, 2, 0, 1, 0, 1),
            ("max_retained_steps",),
        ),
        (
            t.TraversalBudgetV1(3, 4, 1, 1, 1),
            (2, 2, 2, 2, 0, 1, 0, 1),
            ("max_edge_examinations", "max_retained_steps"),
        ),
        (
            t.TraversalBudgetV1(3, 3, 2, 2, 1),
            (3, 3, 3, 3, 2, 2, 0, 2),
            ("max_edge_examinations", "max_retained_steps"),
        ),
        (
            t.TraversalBudgetV1(3, 3, 8, 8, 1),
            (3, 3, 3, 3, 2, 3, 0, 3),
            ("max_discovered_nodes",),
        ),
    ],
)
def test_dfs_global_resource_stop_counts_suspended_expansions(
    factory, budget, expected, stops
):
    graph = graph_for({"a": ("b", "c"), "b": ("d",), "c": (), "d": ()})
    result = dfs(factory(graph), ids(graph, "a")[0], budget=budget)
    assert counts(result) == expected
    assert result.stopped_by == stops and result.termination == "resource_limit"
    assert not result.scope_exhausted


@pytest.mark.parametrize("cap", [3, 4])
def test_dfs_shallower_revisit_respects_event_capacity(factory, cap):
    graph = graph_for({"a": ("b", "x"), "b": ("c",), "c": ("x",), "x": ("y",), "y": ()})
    context = factory(graph)
    result = dfs(
        context, ids(graph, "a")[0], budget=t.TraversalBudgetV1(3, 5, cap, cap, 1)
    )
    assert result.counters.edge_examinations == cap
    assert result.stopped_by == ("max_edge_examinations", "max_retained_steps")
    assert result.counters.retained_visits == cap + 1
    assert sum(s.outcome == "shallower_revisit" for s in result.steps) == cap - 3
    assert ids(graph, "y")[0] not in {v.node_id for v in result.visits}


@pytest.mark.parametrize(
    "direction,start,expected",
    [
        ("forward", "b", ("b", "c")),
        ("reverse", "b", ("b", "a")),
        ("bidirectional", "b", ("b", "a", "c")),
    ],
)
def test_dfs_directions_keep_native_endpoints(factory, direction, start, expected):
    graph = graph_for({"a": ("b",), "b": ("c",), "c": ()})
    result = dfs(
        factory(graph),
        ids(graph, start)[0],
        policy=replace(POLICY, direction=direction),
        budget=replace(BUDGET, max_depth=1),
    )
    assert tuple(v.node_id for v in result.visits) == ids(graph, *expected)
    for step in result.steps:
        assert step.identity[1] == step.native_source_id
        assert step.to_node_id == (
            step.native_target_id
            if step.walk_direction == "forward"
            else step.native_source_id
        )


def test_dfs_candidate_cursor_resumes_after_child_without_reopening_base(factory):
    config = configuration(roots=("one", "two"))
    graph = build(
        producers(
            [
                ("one/app.py", "import app\nimport app\n"),
                ("two/app.py", "import absent\n"),
            ],
            config=config,
        )
    )
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("one/app.py")
    B = graph.content.revision.to_shared().file_id_for("two/app.py")
    result = dfs(context, A, policy=replace(POLICY, uncertainty="explore_candidates"))
    assert [s.outcome for s in result.steps] == [
        "candidates_opened",
        "self_loop",
        "discovered",
        "unresolved",
        "candidates_opened",
        "self_loop",
        "already_discovered",
    ]
    assert [s.candidate_ordinal for s in result.steps] == [None, 0, 1, None, None, 0, 1]
    assert [s.from_visit for s in result.steps] == [0, 0, 0, 1, 0, 0, 0]
    assert result.steps[3].native_source_id == B
    assert counts(result) == (2, 2, 2, 2, 2, 3, 4, 7)


@pytest.mark.parametrize(
    "direction,start,ordinals,outcomes",
    [
        ("forward", 0, (None, 0, 1), ("candidates_opened", "self_loop", "discovered")),
        ("reverse", 0, (None, 0), ("candidates_opened", "self_loop")),
        ("reverse", 1, (None, 1), ("candidates_opened", "discovered")),
        (
            "bidirectional",
            0,
            (None, 0, 1),
            ("candidates_opened", "self_loop", "discovered"),
        ),
        ("bidirectional", 1, (None, 1), ("candidates_opened", "discovered")),
    ],
)
def test_dfs_exact_candidate_incidence_choices(
    factory, direction, start, ordinals, outcomes
):
    graph = uncertain_graph()
    context = factory(graph)
    names = ("one/app.py", "two/app.py")
    seed = graph.content.revision.to_shared().file_id_for(names[start])
    result = dfs(
        context,
        seed,
        policy=replace(POLICY, direction=direction, uncertainty="explore_candidates"),
        budget=replace(BUDGET, max_depth=1),
    )
    assert tuple(s.candidate_ordinal for s in result.steps) == ordinals
    assert tuple(s.outcome for s in result.steps) == outcomes
    assert result.counters.occurrence_examinations == 1
    assert result.counters.candidate_examinations == len(ordinals) - 1


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_fileless_and_singleton_uncertainty(factory, driver):
    graph = build(
        producers(
            [("app.py", "import pkg\n"), ("one/pkg.py", ""), ("two/pkg/leaf.py", "")],
            config=configuration(roots=("one", "two")),
        )
    )
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("app.py")
    B = graph.content.revision.to_shared().file_id_for("one/pkg.py")
    policy = replace(POLICY, uncertainty="explore_candidates")
    if driver == "dfs":
        trace = dfs(context, A, policy=policy)
        assert trace.steps[-1].outcome == "unavailable_endpoint"
        assert (
            trace.steps[-1].candidate_ordinal == 1
            and trace.steps[-1].to_node_id is None
        )
    else:
        result = path(context, A, B, policy=policy)
        assert (
            result.status == "found"
            and result.witness.uncertainty == "contains_candidates"
        )
        assert [s.candidate_ordinal for s in result.trace.steps] == [None, 0]
    singleton = build(
        producers(
            [("app.py", "if flag:\n def maybe(): pass\nmaybe()\nf=lambda: hidden()\n")]
        )
    )
    singleton_context = factory(singleton)
    A = singleton.content.revision.to_shared().file_id_for("app.py")
    target = next(
        s.symbol_id for s in singleton.content.symbols if s.qualified_name == "maybe"
    )
    policy = t.TraversalPolicyV1(uncertainty="explore_candidates")
    if driver == "dfs":
        trace = dfs(singleton_context, A, policy=policy)
        assert any(
            s.outcome == "unresolved" for s in trace.steps
        )  # unknown guard context still observed
        assert any(
            s.candidate_ordinal == 0 and s.resolution is Resolution.UNCERTAIN
            for s in trace.steps
        )
    else:
        result = path(singleton_context, A, target, policy=policy)
        assert result.witness.uncertainty == "contains_candidates"
        assert result.trace.steps[-1].candidate_ordinal == 0


def test_minimum_hop_diamond_witness_and_immediate_target_termination(factory):
    graph = graph_for({"a": ("b", "c"), "b": ("d", "z"), "c": ("d",), "d": (), "z": ()})
    context = factory(graph)
    A, B, C, D, _ = ids(graph, "a", "b", "c", "d", "z")
    result = path(context, A, D)
    assert result.status == "found" and result.witness == t.PathWitnessV1(
        (A, B, D), (0, 2), "resolved_static"
    )
    assert result.witness.hop_count == 2
    assert tuple(v.node_id for v in result.trace.visits) == (A, B, C, D)
    assert [s.identity for s in result.trace.steps] == [
        (RelationKind.IMPORTS, A, 0),
        (RelationKind.IMPORTS, A, 1),
        (RelationKind.IMPORTS, B, 0),
    ]
    assert counts(result.trace) == (4, 4, 2, 2, 1, 3, 0, 3)
    assert (
        result.trace.termination == "target_found" and not result.trace.scope_exhausted
    )
    assert result == path(context, A, D)


@pytest.mark.parametrize("depth", [0, 3])
def test_minimum_hop_self_path_needs_only_seed_admission(factory, depth):
    graph = graph_for({"a": ("b",), "b": ()})
    context = factory(graph)
    A = ids(graph, "a")[0]
    result = path(context, A, A, budget=t.TraversalBudgetV1(depth, 1, 0, 0, 1))
    assert result.witness == t.PathWitnessV1((A,), (), "resolved_static")
    assert counts(result.trace) == (1, 1, 0, 0, 0, 0, 0, 0)
    assert result.trace.depth_boundary_reached == (depth == 0)
    assert result.trace.stopped_by == () and result.trace.termination == "target_found"


@pytest.mark.parametrize(
    "budget,status,termination,expected,boundary,stops",
    [
        (
            t.TraversalBudgetV1(1, 2, 1, 1, 1),
            "found",
            "target_found",
            (2, 2, 1, 1, 0, 1, 0, 1),
            True,
            (),
        ),
        (
            t.TraversalBudgetV1(0, 2, 0, 0, 1),
            "not_found_within_scope",
            "depth_scope_exhausted",
            (1, 1, 0, 0, 0, 0, 0, 0),
            True,
            (),
        ),
        (
            t.TraversalBudgetV1(2, 1, 1, 1, 1),
            "truncated",
            "resource_limit",
            (1, 1, 1, 1, 0, 1, 0, 1),
            False,
            ("max_discovered_nodes",),
        ),
        (
            t.TraversalBudgetV1(2, 2, 0, 0, 1),
            "truncated",
            "resource_limit",
            (1, 1, 1, 1, 0, 0, 0, 0),
            False,
            ("max_edge_examinations", "max_retained_steps"),
        ),
        (
            t.TraversalBudgetV1(2, 2, 1, 0, 1),
            "truncated",
            "resource_limit",
            (1, 1, 1, 1, 0, 0, 0, 0),
            False,
            ("max_retained_steps",),
        ),
    ],
)
def test_minimum_hop_exact_counter_and_boundary_table(
    factory, budget, status, termination, expected, boundary, stops
):
    graph = graph_for({"a": ("b",), "b": ()})
    result = path(factory(graph), *ids(graph, "a", "b"), budget=budget)
    assert (result.status, result.trace.termination) == (status, termination)
    assert counts(result.trace) == expected
    assert (
        result.trace.depth_boundary_reached == boundary
        and result.trace.stopped_by == stops
    )
    assert (result.witness is not None) == (status == "found")


def test_minimum_hop_absence_is_scoped_not_global(factory):
    graph = graph_for({"a": ("b",), "b": ("c",), "c": (), "z": ()})
    context = factory(graph)
    A, B, C, Z = ids(graph, "a", "b", "c", "z")
    limited = path(context, A, C, budget=replace(BUDGET, max_depth=1))
    assert limited.status == "not_found_within_scope" and limited.witness is None
    assert limited.trace.termination == "depth_scope_exhausted"
    assert tuple(v.node_id for v in limited.trace.visits) == (A, B)
    disconnected = path(context, A, Z)
    assert (
        disconnected.status == "not_found_within_scope"
        and disconnected.trace.termination == "frontier_exhausted"
    )
    excluded = path(context, A, B, policy=t.TraversalPolicyV1())
    assert excluded.status == "not_found_within_scope"
    assert [s.outcome for s in excluded.trace.steps] == ["kind_excluded"]


@pytest.mark.parametrize(
    "direction,source,target,expected",
    [
        ("forward", "a", "c", ("a", "b", "c")),
        ("reverse", "c", "a", ("c", "b", "a")),
        ("bidirectional", "b", "a", ("b", "a")),
    ],
)
def test_minimum_hop_walk_direction_parent_continuity_and_joins(
    factory, direction, source, target, expected
):
    graph = graph_for({"a": ("b",), "b": ("c",), "c": ()})
    context = factory(graph)
    result = path(
        context,
        *ids(graph, source, target),
        policy=replace(POLICY, direction=direction),
    )
    assert result.witness.node_ids == ids(graph, *expected)
    assert result.witness.hop_count == len(expected) - 1
    for n, ordinal in enumerate(result.witness.step_ordinals):
        step = result.trace.steps[ordinal]
        assert (
            result.trace.visits[step.from_visit].node_id == result.witness.node_ids[n]
        )
        assert step.to_node_id == result.witness.node_ids[n + 1]
        assert result.trace.visits[step.to_visit].parent_step == ordinal
        event = a.TraversalEventRefV1(result.trace, ordinal)
        evidence = a.get_traversal_event_evidence_v1(
            *context[:2], event, expected_binding=result.trace.binding
        )
        assert evidence.occurrence.identity == step.identity
        assert evidence.choice.native_source_id == step.native_source_id
        assert evidence.choice.walk_direction == step.walk_direction


def test_minimum_hops_does_not_optimize_uncertainty(factory):
    graph = build(
        producers(
            [
                (
                    "a.py",
                    "import lib\nfrom lib import target\nif flag:\n from other import target\ndef bridge(): lib.target()\ntarget(); bridge()\n",
                ),
                ("lib.py", "def target(): pass\n"),
                ("other.py", "def target(): pass\n"),
            ]
        )
    )
    context = factory(graph)
    source = graph.content.revision.to_shared().file_id_for("a.py")
    lib = graph.content.revision.to_shared().file_id_for("lib.py")
    target = next(
        s.symbol_id
        for s in graph.content.symbols
        if s.qualified_name == "target" and s.location.file_id == lib
    )
    resolved = path(context, source, target, policy=t.TraversalPolicyV1())
    assert resolved.status == "found" and resolved.witness.hop_count == 2
    assert resolved.witness.uncertainty == "resolved_static"
    candidate = path(
        context,
        source,
        target,
        policy=t.TraversalPolicyV1(uncertainty="explore_candidates"),
    )
    assert candidate.status == "found" and candidate.witness.hop_count == 1
    assert candidate.witness.uncertainty == "contains_candidates"


def test_minimum_hop_parallel_occurrence_uses_first_native_identity(factory):
    graph = graph_for({"a": ("b", "b"), "b": ("a",)})
    context = factory(graph)
    A, B = ids(graph, "a", "b")
    result = path(context, A, B)
    assert result.witness.step_ordinals == (0,)
    assert result.trace.steps[0].identity == (RelationKind.IMPORTS, A, 0)
    assert len(result.trace.steps) == 1


@pytest.mark.parametrize("driver", ["dfs", "path"])
@pytest.mark.parametrize("invalid", [True, "bad", "0" * 32, None])
def test_s63_invalid_query_is_atomic(factory, driver, invalid):
    graph = graph_for({"a": ()})
    context = factory(graph)
    with pytest.raises((TypeError, ValueError)):
        if driver == "dfs":
            dfs(context, invalid)
        else:
            path(context, ids(graph, "a")[0], invalid)
    assert context[0]._results == {} and context[0]._pending_results == 0


@pytest.mark.parametrize("driver", ["dfs", "path"])
@pytest.mark.parametrize(
    "budget", [replace(BUDGET, max_seeds=0), replace(BUDGET, max_discovered_nodes=0)]
)
def test_s63_seed_capacity_is_required_even_for_self_path(factory, driver, budget):
    graph = graph_for({"a": ()})
    context = factory(graph)
    A = ids(graph, "a")[0]
    with pytest.raises(ValueError):
        dfs(context, A, budget=budget) if driver == "dfs" else path(
            context, A, A, budget=budget
        )
    assert context[0]._results == {}


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_invalid_index_cannot_allocate_search(factory, driver):
    graph = graph_for({"a": ()})
    scope, handle, index = factory(graph)
    A = ids(graph, "a")[0]
    with (
        patch.object(
            t, "_SearchState", side_effect=AssertionError("must validate first")
        ),
        pytest.raises(a.AdmissionError),
    ):
        dfs((scope, handle, copy.copy(index)), A) if driver == "dfs" else path(
            (scope, handle, copy.copy(index)), A, A
        )


@pytest.mark.parametrize(
    "field,invalid",
    [("node_ids", []), ("step_ordinals", []), ("uncertainty", "certain")],
)
def test_invalid_path_witness_types_and_labels(field, invalid):
    witness = t.PathWitnessV1(("a" * 32, "b" * 32), (0,), "resolved_static")
    with pytest.raises((TypeError, ValueError)):
        replace(witness, **{field: invalid})


@pytest.mark.parametrize(
    "nodes,ordinals,label",
    [
        ((), (), "resolved_static"),
        (("a" * 32,), (), "contains_candidates"),
        (("a" * 32, "a" * 32), (0,), "resolved_static"),
        (("a" * 32, "b" * 32), (True,), "resolved_static"),
        (("a" * 32, "b" * 32, "c" * 32), (1, 0), "resolved_static"),
    ],
)
def test_invalid_path_witness_value_invariants(nodes, ordinals, label):
    with pytest.raises((TypeError, ValueError)):
        t.PathWitnessV1(nodes, ordinals, label)


@pytest.mark.parametrize(
    "change",
    [
        {"status": "truncated"},
        {"status": "not_found_within_scope"},
        {"witness": None},
        {"status": "other"},
    ],
)
def test_shortest_path_status_and_witness_cannot_contradict_trace(factory, change):
    graph = graph_for({"a": ("b",), "b": ()})
    result = path(factory(graph), *ids(graph, "a", "b"))
    with pytest.raises((TypeError, ValueError)):
        replace(result, **change)


def test_shortest_path_witness_substitution_and_immutability(factory):
    graph = graph_for({"a": ("b",), "b": ()})
    result = path(factory(graph), *ids(graph, "a", "b"))
    with pytest.raises(ValueError, match="parent events"):
        replace(
            result, witness=replace(result.witness, uncertainty="contains_candidates")
        )
    for value, name in [
        (result, "status"),
        (result.witness, "node_ids"),
        (result.trace, "steps"),
    ]:
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, None)


def test_shortest_path_wrapper_failure_does_not_publish_trace(factory):
    graph = graph_for({"a": ("b",), "b": ()})
    context = factory(graph)
    with (
        patch.object(
            t,
            "_witness_from_trace",
            side_effect=RuntimeError("witness construction defect"),
        ),
        pytest.raises(RuntimeError),
    ):
        path(context, *ids(graph, "a", "b"))
    assert context[0]._results == {} and context[0]._pending_results == 0


def test_bounded_independent_walk_and_fifo_oracles(factory):
    fixtures = [
        {"a": ("b", "x"), "b": ("c",), "c": ("x",), "x": ("y",), "y": ()},
        {"a": ("b", "c"), "b": ("d",), "c": ("d",), "d": ()},
        {"a": ("a", "b", "b"), "b": ("a",), "z": ()},
    ]
    for edges in fixtures:
        graph = graph_for(edges)
        context = factory(graph)
        source = ids(graph, "a")[0]
        for depth in range(5):
            # Independent exhaustive BOUNDED WALKS oracle (test only).
            pending = [("a", 0)]
            reachable = set()
            while pending:
                node, hops = pending.pop()
                reachable.add(node)
                if hops < depth:
                    pending.extend((child, hops + 1) for child in edges[node])
            result = dfs(context, source, budget=replace(BUDGET, max_depth=depth))
            assert {v.node_id for v in result.visits} == set(
                ids(graph, *sorted(reachable))
            )
            a.release_traversal_result_v1(*context[:2], result)
            # Independent list FIFO oracle retains deterministic name paths.
            routes = {"a": ("a",)}
            fifo = ["a"]
            while fifo:
                node = fifo.pop(0)
                if len(routes[node]) - 1 == depth:
                    continue
                for child in edges[node]:
                    if child not in routes:
                        routes[child] = (*routes[node], child)
                        fifo.append(child)
            for target in edges:
                answer = path(
                    context,
                    source,
                    ids(graph, target)[0],
                    budget=replace(BUDGET, max_depth=depth),
                )
                assert (answer.status == "found") == (target in routes)
                if target in routes:
                    assert answer.witness.node_ids == ids(graph, *routes[target])
                a.release_traversal_result_v1(*context[:2], answer.trace)


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_pinned_historical_replay_candidate_identity_and_join(tmp_path, driver):
    revision = commit_fixture(
        tmp_path, {"one/app.py": b"import app\nimport app\n", "two/app.py": b""}
    )
    write_files(tmp_path, {"one/app.py": b"newer_only()\n"})
    git(tmp_path, "add", "one/app.py")
    git(tmp_path, "commit", "-m", "newer s63 fixture")
    write_files(tmp_path, {"one/app.py": b"dirty_only()\n"})
    config = configuration(roots=("one", "two"))
    inputs = []

    def runner(*, plan):
        source = ingest_snapshot(
            tmp_path,
            revision,
            plan.producer_config.ingestion.to_policy(),
            allowed_root=tmp_path,
        )
        inputs.append(source)
        return build(producers(source=source, config=plan.producer_config))

    owner = a.create_admission_authority_v1(
        plan=a.AuthorizedProducerPlanV1(
            str(tmp_path), RevisionV1.from_shared(revision), config
        ),
        producer=runner,
        limits=a.AuthorityLimitsV1(),
    )
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        first, rebuilt = (
            a.run_authorized_producer_v1(owner),
            a.run_authorized_producer_v1(owner),
        )
        graph = a.get_producer_output_v1(owner, first)
        handle = a.admit_replayed_graph_evidence_v1(
            owner,
            scope,
            decode_graph_evidence_v1(canonical_graph_evidence_v1(graph)),
            produced=rebuilt,
        )
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        context = (scope, handle, index)
        A = revision.file_id_for("one/app.py")
        B = revision.file_id_for("two/app.py")
        policy = replace(POLICY, uncertainty="explore_candidates")
        before = bfs(context, A, policy=policy)
        if driver == "dfs":
            trace = dfs(context, A, policy=policy)
            assert trace == dfs(context, A, policy=policy)
            assert [s.candidate_ordinal for s in trace.steps] == [
                None,
                0,
                1,
                None,
                0,
                1,
            ]
        else:
            answer = path(context, A, B, policy=policy)
            trace = answer.trace
            assert answer.witness == t.PathWitnessV1(
                (A, B), (2,), "contains_candidates"
            )
        assert trace.binding.revision == RevisionV1.from_shared(revision)
        assert (
            inputs[0] is not inputs[1]
            and inputs[0].source_texts[A] == "import app\nimport app\n"
        )
        event = a.TraversalEventRefV1(trace, 2)
        joined = a.get_traversal_event_evidence_v1(
            scope, handle, event, expected_binding=trace.binding
        )
        assert (
            joined.occurrence
            is a.get_producer_output_v1(owner, rebuilt).content.records[0]
        )
        assert joined.choice.identity == (RelationKind.IMPORTS, A, 0)
        assert (
            joined.choice.candidate_ordinal == 1 and joined.choice.native_target_id == B
        )
        assert joined.choice.resolution is Resolution.UNCERTAIN
        assert before == bfs(context, A, policy=policy)
    finally:
        a.close_admission_authority_v1(owner)


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_collapsed_choice_ordinals_cannot_substitute_issued_event(factory, driver):
    config = configuration(roots=("", "src"))
    graph = build(
        producers(
            [
                ("src/__init__.py", ""),
                ("src/pkg/__init__.py", ""),
                ("src/pkg/app.py", "from . import child\n"),
                ("src/pkg/child.py", ""),
            ],
            config=config,
        )
    )
    context = factory(graph)
    A = graph.content.revision.to_shared().file_id_for("src/pkg/app.py")
    B = graph.content.revision.to_shared().file_id_for("src/pkg/child.py")
    policy = replace(POLICY, uncertainty="explore_candidates")
    trace = (
        dfs(context, A, policy=policy)
        if driver == "dfs"
        else path(context, A, B, policy=policy).trace
    )
    event = a.TraversalEventRefV1(trace, 1)
    actual = a.get_traversal_event_evidence_v1(
        *context[:2], event, expected_binding=trace.binding
    )
    assert actual.occurrence.shared_value is None
    assert actual.choice.candidate_ordinal == 0 and actual.choice.native_target_id == B
    substituted = replace(actual.choice, candidate_ordinal=1)
    assert a.validate_traversal_choice_v1(*context, substituted, policy=policy)
    with pytest.raises(ValueError, match="exact issued event"):
        a.get_traversal_event_site_v1(
            *context[:2],
            event,
            expected_binding=trace.binding,
            expected_choice=substituted,
        )
    if driver == "dfs":
        other = a.get_traversal_event_site_v1(
            *context[:2],
            a.TraversalEventRefV1(trace, 2),
            expected_binding=trace.binding,
        )
        assert (
            other.choice.candidate_ordinal == 1
            and other.choice.outcome == "already_discovered"
        )
    else:
        assert len(trace.steps) == 2  # no examination of the second alternative


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_empty_graph_has_no_valid_single_start(factory, driver):
    context = factory(graph_for({}))
    with pytest.raises(ValueError, match="absent"):
        dfs(context, "0" * 32) if driver == "dfs" else path(context, "0" * 32, "1" * 32)
    assert not context[0]._results


def test_minimum_hop_does_not_advance_cursor_after_target_event(factory):
    graph = graph_for({"a": ("b", "c"), "b": (), "c": ()})
    context = factory(graph)
    first = context[2].outgoing[ids(graph, "a")[0]][0]

    def one_offer(*args):
        yield first
        raise AssertionError("Target-found must not peek the next edge")

    with patch.object(t, "_incidences", side_effect=one_offer):
        result = path(context, *ids(graph, "a", "b"))
    assert result.status == "found" and len(result.trace.steps) == 1
    assert result.trace.counters.completed_expansions == 0


def test_dfs_construction_failure_does_not_publish_result(factory):
    graph = graph_for({"a": ()})
    context = factory(graph)
    with (
        patch.object(t, "_dfs", side_effect=RuntimeError("cursor construction defect")),
        pytest.raises(RuntimeError),
    ):
        dfs(context, ids(graph, "a")[0])
    assert context[0]._results == {} and context[0]._pending_results == 0


@pytest.mark.parametrize(
    "change",
    [
        {"node_ids": ("0" * 32, "1" * 32)},
        {"step_ordinals": (1,)},
    ],
)
def test_minimum_hop_foreign_witness_cannot_replace_native_parent_links(
    factory, change
):
    graph = graph_for({"a": ("b",), "b": ()})
    result = path(factory(graph), *ids(graph, "a", "b"))
    with pytest.raises(ValueError, match="parent events"):
        replace(result, witness=replace(result.witness, **change))


def test_dfs_candidate_cursor_survives_nonempty_child_expansion(factory):
    graph = build(
        producers(
            [
                ("app.py", "import pkg\n"),
                ("one/pkg.py", "import helper\n"),
                ("two/pkg.py", "import helper\n"),
                ("one/helper.py", ""),
            ],
            config=configuration(roots=("one", "two")),
        )
    )
    context = factory(graph)
    rev = graph.content.revision.to_shared()
    A, B, C, H = (
        rev.file_id_for(name)
        for name in ("app.py", "one/pkg.py", "two/pkg.py", "one/helper.py")
    )
    result = dfs(context, A, policy=replace(POLICY, uncertainty="explore_candidates"))
    assert tuple(v.node_id for v in result.visits) == (A, B, H, C)
    assert [s.outcome for s in result.steps] == [
        "candidates_opened",
        "discovered",
        "discovered",
        "discovered",
        "already_discovered",
    ]
    assert [s.from_visit for s in result.steps] == [0, 0, 1, 0, 3]
    assert [s.candidate_ordinal for s in result.steps] == [None, 0, None, 1, None]
    assert counts(result) == (4, 4, 4, 4, 4, 3, 2, 5)


def test_dfs_cannot_label_equal_depth_as_shallower_revisit(factory):
    graph = graph_for({"a": ("b", "b"), "b": ()})
    A, B = ids(graph, "a", "b")
    original = dfs(factory(graph), A)
    visits = (*original.visits, t.VisitV1(2, B, A, 1, 1))
    steps = (
        original.steps[0],
        replace(original.steps[1], outcome="shallower_revisit", to_visit=2),
    )
    with pytest.raises(ValueError, match="strictly improve"):
        replace(
            original,
            visits=visits,
            steps=steps,
            counters=replace(original.counters, retained_visits=3),
        )


def test_dfs_cannot_hide_required_shallower_reopening_as_observation(factory):
    graph = graph_for({"a": ("b", "x"), "b": ("c",), "c": ("x",), "x": ("y",), "y": ()})
    result = dfs(factory(graph), ids(graph, "a")[0])
    steps = (
        *result.steps[:3],
        replace(result.steps[3], outcome="already_discovered", to_visit=None),
        *result.steps[4:],
    )
    with pytest.raises(ValueError, match="Already-discovered"):
        replace(result, steps=steps)


def test_minimum_hop_wrapper_rejects_witness_on_truncated_trace(factory):
    graph = graph_for({"a": ("b",), "b": ()})
    A, B = ids(graph, "a", "b")
    result = path(factory(graph), A, B, budget=t.TraversalBudgetV1(2, 2, 0, 0, 1))
    with pytest.raises(ValueError, match="Only found"):
        replace(result, witness=t.PathWitnessV1((A, B), (0,), "resolved_static"))


def test_dfs_target_query_value_is_rejected(factory):
    graph = graph_for({"a": ("b",), "b": ()})
    A, B = ids(graph, "a", "b")
    result = dfs(factory(graph), A)
    with pytest.raises(ValueError, match="require minimum-hop BFS"):
        replace(result, query_target=B)
