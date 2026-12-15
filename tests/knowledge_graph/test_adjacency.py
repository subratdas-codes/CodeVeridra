"""Independent native topology expectations; fixture source is never executed."""

import ast
import copy
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from types import MappingProxyType
from unittest.mock import patch

import pytest
from pydantic import BaseModel

from src.knowledge_graph import adjacency as ix
from src.knowledge_graph import admission as a
from src.knowledge_graph.consumer_contract import GraphEvidenceV1, NodeV1, RevisionV1
from src.knowledge_graph.consumer_serialization import (
    canonical_value_bytes,
    fingerprint_content_bytes,
)
from src.schemas.graph import NodeKind, RelationKind, Resolution
from tests.knowledge_graph.test_admission import authority_for
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)


@pytest.fixture(scope="module")
def graph():
    return build(
        producers(
            [
                (
                    "app.py",
                    "from lib import send\nimport absent\nsend(); send()\ndef loop(): loop()\nif flag:\n def choose(): pass\nelse:\n def choose(): pass\nchoose()\nf=lambda: hidden()\n",
                ),
                ("lib.py", "def send(): pass\n"),
            ]
        )
    )


def opened(graph, *, scope_limits=None):
    owner = authority_for(graph)
    scope = a.open_admission_scope_v1(
        owner, limits=scope_limits or a.AdmissionScopeLimitsV1()
    )
    receipt = a.run_authorized_producer_v1(owner)
    handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
    return owner, scope, receipt, handle


@pytest.fixture
def context(graph):
    data = opened(graph)
    yield data
    a.close_admission_authority_v1(data[0])


def test_native_inventory_order_parallel_calls_self_loop_and_unknown_guards(
    context, graph
):
    _, scope, _, handle = context
    index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    assert index.nodes == graph.content.nodes
    assert tuple(r.identity for r in index.records) == tuple(
        r.identity for r in graph.content.records
    )
    assert index.binding == a.lookup_issued_admission_v1(scope, handle).binding
    assert set(index.outgoing) == set(index.incoming) == set(index.node_by_id)
    fid = graph.content.revision.to_shared().file_id_for("app.py")
    send = next(
        s.symbol_id for s in graph.content.symbols if s.qualified_name == "send"
    )
    # Independent occurrence expectations: two module-level calls on one line.
    for ordinal in (0, 1):
        rid = (RelationKind.CALLS, fid, ordinal)
        record = index.record_by_identity[rid]
        assert record.source_id == fid
        assert record.resolution is Resolution.RESOLVED
        assert record.selected == ix.EndpointRefV1(None, send, "present")
        assert record.candidates == ()
    assert [
        i.identity for i in index.incoming[send] if i.identity[0] is RelationKind.CALLS
    ] == [(RelationKind.CALLS, fid, 0), (RelationKind.CALLS, fid, 1)]
    loop = next(
        s.symbol_id for s in graph.content.symbols if s.qualified_name == "loop"
    )
    recursive = index.record_by_identity[(RelationKind.CALLS, fid, 2)]
    assert recursive.source_id == recursive.selected.node_id == loop
    assert any(i.identity == recursive.identity for i in index.incoming[loop])
    assert any(i.identity == recursive.identity for i in index.outgoing[loop])
    unknown = next(
        r
        for r in graph.content.records
        if r.call and r.context.execution_guards is None
    )
    assert unknown.shared_value is None
    assert unknown.identity in index.record_by_identity
    unresolved = next(
        r
        for r in index.records
        if r.identity[0] is RelationKind.IMPORTS
        and r.resolution is Resolution.UNRESOLVED
    )
    assert unresolved.selected is None and unresolved.candidates == ()
    assert any(
        i.identity == unresolved.identity and i.choice_ordinals == ()
        for i in index.outgoing[unresolved.source_id]
    )
    for bucket in index.outgoing.values():
        assert [i.record_rank for i in bucket] == sorted(i.record_rank for i in bucket)
        assert all(i.walk_direction == "forward" for i in bucket)
    for bucket in index.incoming.values():
        assert [i.record_rank for i in bucket] == sorted(i.record_rank for i in bucket)
        assert all(i.walk_direction == "reverse" for i in bucket)


@pytest.mark.parametrize(
    "entries,config,expected_nodes,expected_ordinals",
    [
        (
            [("app.py", "if flag:\n def target(): pass\ntarget()\n")],
            None,
            "singleton",
            (0,),
        ),
        (
            [
                ("src/__init__.py", ""),
                ("src/pkg/__init__.py", ""),
                ("src/pkg/app.py", "from . import child"),
                ("src/pkg/child.py", ""),
            ],
            "collapse",
            "src/pkg/child.py",
            (0, 1),
        ),
        (
            [("app.py", "import pkg"), ("one/pkg.py", ""), ("two/pkg/leaf.py", "")],
            "fileless",
            "one/pkg.py",
            (0,),
        ),
    ],
)
def test_uncertain_singleton_collapsed_and_fileless_native_positions(
    entries, config, expected_nodes, expected_ordinals
):
    policies = (
        configuration(roots=("", "src"))
        if config == "collapse"
        else (
            configuration(roots=("one", "two"))
            if config == "fileless"
            else configuration()
        )
    )
    graph = build(producers(entries, config=policies))
    owner, scope, _, handle = opened(graph)
    try:
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        dependency = next(
            r for r in index.records if r.identity[0] is not RelationKind.DEFINES
        )
        assert (
            dependency.resolution is Resolution.UNCERTAIN
            and dependency.selected is None
        )
        if expected_nodes == "singleton":
            node = next(
                s.symbol_id
                for s in graph.content.symbols
                if s.qualified_name == "target"
            )
            assert dependency.candidates == (ix.EndpointRefV1(0, node, "present"),)
        else:
            node = graph.content.revision.to_shared().file_id_for(expected_nodes)
            assert dependency.candidates[0] == ix.EndpointRefV1(0, node, "present")
            assert dependency.candidates[1] == (
                ix.EndpointRefV1(1, node, "present")
                if config == "collapse"
                else ix.EndpointRefV1(1, None, "fileless")
            )
        incoming = next(
            i for i in index.incoming[node] if i.identity == dependency.identity
        )
        assert incoming.choice_ordinals == expected_ordinals
        binding = a.lookup_issued_admission_v1(scope, handle).binding
        native = a.get_occurrence_evidence_v1(
            scope, handle, dependency.identity, expected_binding=binding
        )
        assert native.consolidated_resolution.state is Resolution.UNCERTAIN
        if config:
            assert native.shared_value is None
            assert native.nonrepresentable_reasons == (
                ("distinct_targets_share_node",)
                if config == "collapse"
                else ("fileless_targets",)
            )
    finally:
        a.close_admission_authority_v1(owner)


@pytest.mark.parametrize(
    "entries,limits,expected_nodes",
    [
        ([], ix.IndexLimitsV1(0, 0, 0), 0),
        ([("empty.py", "")], ix.IndexLimitsV1(1, 0, 0), 1),
        ([("bad.py", "if :")], ix.IndexLimitsV1(1, 0, 0), 1),
    ],
)
def test_empty_isolated_and_rejected_file_nodes(entries, limits, expected_nodes):
    graph = build(producers(entries))
    owner, scope, _, handle = opened(graph)
    try:
        index = ix.build_adjacency_index_v1(scope, handle, limits=limits)
        assert len(index.nodes) == expected_nodes and index.records == ()
        assert all(
            not bucket
            for bucket in (*index.outgoing.values(), *index.incoming.values())
        )
    finally:
        a.close_admission_authority_v1(owner)


def synthetic_index():
    """Hand-specified topology ONLY; it grants no admission/issuance."""
    A, B = "a" * 32, "b" * 32
    rid = (RelationKind.CALLS, A, 7)
    binding = a.ArtifactBindingV1(
        RevisionV1("synthetic", "c" * 40),
        "codeveridra.graph-evidence/1",
        "codeveridra.graph-evidence.sha256/1",
        "0" * 64,
    )
    nodes = (NodeV1(A, NodeKind.FILE), NodeV1(B, NodeKind.SYMBOL))
    record = ix.TopologyRecordV1(
        rid,
        A,
        Resolution.UNCERTAIN,
        None,
        (
            ix.EndpointRefV1(0, A, "present"),
            ix.EndpointRefV1(1, B, "present"),
            ix.EndpointRefV1(2, A, "present"),
            ix.EndpointRefV1(3, B, "present"),
            ix.EndpointRefV1(4, None, "fileless"),
        ),
    )
    by_node, by_record = {A: nodes[0], B: nodes[1]}, {rid: record}
    outgoing = {A: (ix.IncidenceV1(rid, 0, "forward", (0, 1, 2, 3, 4)),), B: ()}
    incoming = {
        A: (ix.IncidenceV1(rid, 0, "reverse", (0, 2)),),
        B: (ix.IncidenceV1(rid, 0, "reverse", (1, 3)),),
    }
    index = ix.AdjacencyIndexV1(
        binding,
        "s6-native-endpoints/1",
        nodes,
        (record,),
        by_node,
        by_record,
        outgoing,
        incoming,
    )
    return index, (by_node, by_record, outgoing, incoming)


def test_hand_specified_candidate_groups_are_not_deduplicated_or_renumbered():
    index, inputs = synthetic_index()
    A, B = "a" * 32, "b" * 32
    assert index.incoming[A][0].choice_ordinals == (0, 2)
    assert index.incoming[B][0].choice_ordinals == (1, 3)
    assert index.outgoing[A][0].choice_ordinals == (0, 1, 2, 3, 4)
    assert index.records[0].candidates[4].node_id is None
    for caller in inputs:
        caller.clear()
    assert tuple(index.node_by_id) == (A, B)
    assert index.incoming[B][0].choice_ordinals == (1, 3)


def test_topology_is_recursively_immutable_and_guard_free(context):
    _, scope, _, handle = context
    index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    with pytest.raises(FrozenInstanceError):
        index.topology_profile = "changed"
    for mapping in (
        index.node_by_id,
        index.record_by_identity,
        index.incoming,
        index.outgoing,
    ):
        assert type(mapping) is MappingProxyType
        with pytest.raises(TypeError):
            mapping["bad"] = ()
    pending = [index]
    while pending:
        value = pending.pop()
        assert not isinstance(
            value,
            (
                BaseModel,
                ast.AST,
                GraphEvidenceV1,
                a.AdmissionHandleV1,
                a.AdmissionScopeV1,
                a.TrustedAdmissionAuthorityV1,
            ),
        )
        if is_dataclass(value):
            assert not (
                {f.name for f in fields(value)}
                & {
                    "graph",
                    "context",
                    "conditions",
                    "guards",
                    "headers",
                    "authority",
                    "admission",
                }
            )
            pending.extend(getattr(value, f.name) for f in fields(value))
        elif isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, MappingProxyType):
            pending.extend(value.keys())
            pending.extend(value.values())


def test_repeated_index_values_equal_but_issuance_is_exact(context):
    _, scope, _, handle = context
    first = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    second = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    assert first == second and first is not second
    for copied in (copy.copy(first), replace(first)):
        assert copied == first and copied is not first
        with pytest.raises(a.AdmissionError):
            ix.release_adjacency_index_v1(scope, handle, copied)
    ix.release_adjacency_index_v1(scope, handle, first)
    with pytest.raises(a.AdmissionError):
        ix.release_adjacency_index_v1(scope, handle, first)
    assert a._require_index(scope, handle, second).index is second


@pytest.mark.parametrize(
    "limits,passes",
    [
        (ix.IndexLimitsV1(2, 2, 2), True),
        (ix.IndexLimitsV1(3, 3, 3), True),
        (ix.IndexLimitsV1(1, 2, 2), False),
        (ix.IndexLimitsV1(2, 1, 2), False),
        (ix.IndexLimitsV1(2, 2, 1), False),
    ],
)
def test_independent_exact_count_boundaries_before_allocation(limits, passes):
    # Exactly one file, one symbol, one DEFINES and one resolved CALLS: N=R=A=2.
    graph = build(producers([("app.py", "def f(): pass\nf()\n")]))
    owner, scope, _, handle = opened(graph)
    try:
        if passes:
            index = ix.build_adjacency_index_v1(scope, handle, limits=limits)
            assert len(index.nodes) == len(index.records) == 2
        else:
            with (
                patch.object(
                    ix,
                    "_construct",
                    side_effect=AssertionError("allocated before preflight"),
                ),
                pytest.raises(ValueError, match="limit"),
            ):
                ix.build_adjacency_index_v1(scope, handle, limits=limits)
            assert not scope._indexes and scope._pending_indexes == 0
    finally:
        a.close_admission_authority_v1(owner)


@pytest.mark.parametrize("field", ["max_nodes", "max_records", "max_alternatives"])
@pytest.mark.parametrize(
    "value,error",
    [
        (True, TypeError),
        (False, TypeError),
        (-1, ValueError),
        (1.5, TypeError),
        (None, TypeError),
    ],
)
def test_index_limits_reject_bool_negative_or_wrong_types(field, value, error):
    with pytest.raises(error):
        ix.IndexLimitsV1(**{field: value})


def test_index_defaults():
    assert ix.IndexLimitsV1() == ix.IndexLimitsV1(100_000, 250_000, 500_000)


def test_invalid_admission_and_capacity_fail_before_preflight(context, graph):
    _, scope, _, handle = context
    with (
        patch.object(
            ix, "_preflight", side_effect=AssertionError("preflight before issuance")
        ),
        pytest.raises(a.AdmissionError),
    ):
        ix.build_adjacency_index_v1(scope, copy.copy(handle), limits=ix.IndexLimitsV1())
    with pytest.raises(TypeError):
        ix.build_adjacency_index_v1(scope, handle, limits={})
    owner, limited, _, token = opened(
        graph, scope_limits=a.AdmissionScopeLimitsV1(1, 1, 0)
    )
    try:
        first = ix.build_adjacency_index_v1(limited, token, limits=ix.IndexLimitsV1())
        with (
            patch.object(
                ix, "_preflight", side_effect=AssertionError("preflight when full")
            ),
            pytest.raises(a.AdmissionError),
        ):
            ix.build_adjacency_index_v1(limited, token, limits=ix.IndexLimitsV1())
        ix.release_adjacency_index_v1(limited, token, first)
        assert (
            ix.build_adjacency_index_v1(limited, token, limits=ix.IndexLimitsV1())
            == first
        )
        zero = a.open_admission_scope_v1(
            owner, limits=a.AdmissionScopeLimitsV1(1, 0, 0)
        )
        receipt = a.run_authorized_producer_v1(owner)
        new = a.admit_local_graph_evidence_v1(owner, zero, produced=receipt)
        with pytest.raises(a.AdmissionError):
            ix.build_adjacency_index_v1(zero, new, limits=ix.IndexLimitsV1())
    finally:
        a.close_admission_authority_v1(owner)


@pytest.mark.parametrize(
    "failure",
    [
        ValueError("bad projection"),
        MemoryError("allocation"),
        RuntimeError("implementation"),
    ],
)
def test_projection_failures_never_publish_and_recover_capacity(context, failure):
    _, scope, _, handle = context
    with (
        patch.object(ix, "_construct", side_effect=failure),
        pytest.raises(type(failure), match=str(failure)),
    ):
        ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    assert not scope._indexes and scope._pending_indexes == 0
    assert ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())


def test_late_close_or_binding_corruption_cannot_publish(context):
    owner, scope, _, handle = context
    construct = ix._construct

    def wrong_binding(graph, binding):
        return replace(
            construct(graph, binding), binding=replace(binding, fingerprint="0" * 64)
        )

    with (
        patch.object(ix, "_construct", side_effect=wrong_binding),
        pytest.raises(ValueError, match="binding"),
    ):
        ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    assert not scope._indexes and scope._pending_indexes == 0

    def closes(graph, binding):
        index = construct(graph, binding)
        a.close_admission_scope_v1(owner, scope)
        return index

    with (
        patch.object(ix, "_construct", side_effect=closes),
        pytest.raises(a.AdmissionError),
    ):
        ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
    assert not scope._indexes and scope._pending_indexes == 0


def test_foreign_index_and_sibling_admission_do_not_authorize_release(context, graph):
    owner, scope, receipt, first_handle = context
    index = ix.build_adjacency_index_v1(scope, first_handle, limits=ix.IndexLimitsV1())
    second_handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
    with pytest.raises(a.AdmissionError):
        ix.release_adjacency_index_v1(scope, second_handle, index)
    other_owner, other_scope, _, other_handle = opened(graph)
    try:
        with pytest.raises(a.AdmissionError):
            ix.release_adjacency_index_v1(other_scope, other_handle, index)
        with pytest.raises(TypeError):
            ix.release_adjacency_index_v1(scope, first_handle, {})
        unissued, _ = synthetic_index()
        with pytest.raises(a.AdmissionError):
            ix.release_adjacency_index_v1(scope, first_handle, unissued)
    finally:
        a.close_admission_authority_v1(other_owner)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("candidate_ordinal", True, TypeError),
        ("candidate_ordinal", -1, ValueError),
        ("node_id", "bad", ValueError),
        ("availability", "unknown", ValueError),
        ("availability", "fileless", ValueError),
    ],
)
def test_endpoint_values_reject_contradictions(field, value, error):
    values = {"candidate_ordinal": 0, "node_id": "a" * 32, "availability": "present"}
    values[field] = value
    with pytest.raises(error):
        ix.EndpointRefV1(**values)


@pytest.mark.parametrize(
    "state,selected,candidates",
    [
        (Resolution.RESOLVED, None, ()),
        (Resolution.RESOLVED, ix.EndpointRefV1(0, "a" * 32, "present"), ()),
        (Resolution.UNCERTAIN, None, ()),
        (Resolution.UNCERTAIN, None, (ix.EndpointRefV1(1, "a" * 32, "present"),)),
        (Resolution.UNRESOLVED, ix.EndpointRefV1(None, "a" * 32, "present"), ()),
    ],
)
def test_topology_state_contradictions(state, selected, candidates):
    with pytest.raises(ValueError):
        ix.TopologyRecordV1(
            (RelationKind.CALLS, "a" * 32, 0), "a" * 32, state, selected, candidates
        )


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"record_rank": True}, TypeError),
        ({"walk_direction": "both"}, ValueError),
        ({"choice_ordinals": (1, 1)}, ValueError),
        ({"choice_ordinals": (3, 1)}, ValueError),
        ({"choice_ordinals": (None, 1)}, TypeError),
        ({"choice_ordinals": [1]}, TypeError),
    ],
)
def test_incidence_rejects_invalid_shape_or_order(changes, error):
    data = {
        "identity": (RelationKind.CALLS, "a" * 32, 0),
        "record_rank": 0,
        "walk_direction": "forward",
        "choice_ordinals": (0, 1),
    }
    data.update(changes)
    with pytest.raises(error):
        ix.IncidenceV1(**data)


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "duplicate_nodes",
        "duplicate_records",
        "node_lookup",
        "record_lookup",
        "missing_bucket",
        "wrong_rank",
        "wrong_direction",
        "out_choices",
        "incoming_choices",
        "missing_incoming",
        "source",
        "target",
    ],
)
def test_public_index_rejects_structural_contradictions(fault):
    index, _ = synthetic_index()
    A, B = "a" * 32, "b" * 32
    kwargs = {}
    if fault == "profile":
        kwargs["topology_profile"] = "other"
    elif fault == "duplicate_nodes":
        kwargs["nodes"] = index.nodes + (index.nodes[0],)
    elif fault == "duplicate_records":
        kwargs["records"] = index.records * 2
    elif fault == "node_lookup":
        kwargs["node_by_id"] = {}
    elif fault == "record_lookup":
        kwargs["record_by_identity"] = {}
    elif fault == "missing_bucket":
        kwargs["outgoing"] = {A: index.outgoing[A]}
    elif fault in ("wrong_rank", "wrong_direction", "out_choices"):
        item = index.outgoing[A][0]
        item = replace(
            item,
            **(
                {"record_rank": 1}
                if fault == "wrong_rank"
                else {"walk_direction": "reverse"}
                if fault == "wrong_direction"
                else {"choice_ordinals": (0, 1)}
            ),
        )
        kwargs["outgoing"] = {A: (item,), B: ()}
    elif fault in ("incoming_choices", "missing_incoming"):
        kwargs["incoming"] = {
            A: index.incoming[A],
            B: ()
            if fault == "missing_incoming"
            else (replace(index.incoming[B][0], choice_ordinals=(0, 2)),),
        }
    else:
        record = index.records[0]
        if fault == "source":
            record = replace(record, source_id="d" * 32)
        else:
            record = replace(
                record,
                candidates=(
                    replace(record.candidates[0], node_id="d" * 32),
                    *record.candidates[1:],
                ),
            )
        kwargs.update(records=(record,), record_by_identity={record.identity: record})
    with pytest.raises(ValueError):
        replace(index, **kwargs)


@pytest.mark.parametrize("field", ["node_by_id", "incoming"])
def test_index_requires_mapping_boundaries(field):
    index, _ = synthetic_index()
    with pytest.raises(TypeError):
        replace(index, **{field: []})


@pytest.mark.parametrize("choices", [(), (5,)])
def test_incoming_cannot_claim_empty_or_nonexistent_choice(choices):
    index, _ = synthetic_index()
    A, B = "a" * 32, "b" * 32
    invalid = replace(index.incoming[B][0], choice_ordinals=choices)
    with pytest.raises(ValueError):
        replace(index, incoming={A: index.incoming[A], B: (invalid,)})


def test_definition_and_resolved_fileless_shapes_do_not_fabricate_endpoints():
    A, B = "a" * 32, "b" * 32
    with pytest.raises(ValueError):
        ix.TopologyRecordV1(
            (RelationKind.DEFINES, A, B),
            A,
            Resolution.RESOLVED,
            ix.EndpointRefV1(None, A, "present"),
            (),
        )
    record = ix.TopologyRecordV1(
        (RelationKind.IMPORTS, A, 0),
        A,
        Resolution.RESOLVED,
        ix.EndpointRefV1(None, None, "fileless"),
        (),
    )
    assert record.resolution is Resolution.RESOLVED
    assert record.selected.node_id is None and record.candidates == ()


def test_synthetic_unknown_guards_do_not_remove_an_available_native_endpoint():
    # Deliberately SYNTHETIC context metadata, not claimed producer provenance.
    # The real S4 resolver returns no target for anonymous-scope calls. This
    # controlled unit runner exercises the broader immutable contract domain.
    graph = build(producers([("app.py", "def target(): pass\ntarget()\n")]))
    (original_call,) = [r for r in graph.content.records if r.call]
    unknown = replace(
        original_call,
        context=replace(
            original_call.context,
            execution_context="unsupported_anonymous_scope",
            execution_guards=None,
            producer_limitations=("anonymous_scope",),
            verification_limitations=("anonymous_scope",),
        ),
        shared_value=None,
        nonrepresentable_reasons=("unknown_execution_guards",),
    )
    records = tuple(
        unknown if r.identity == unknown.identity else r for r in graph.content.records
    )
    content = replace(
        graph.content,
        records=records,
        projected_identities=tuple(
            r.identity for r in records if r.shared_value is not None
        ),
        omitted_identities=(unknown.identity,),
    )
    graph = GraphEvidenceV1(
        content,
        graph.fingerprint_policy,
        fingerprint_content_bytes(canonical_value_bytes(content)),
    )
    owner, scope, _, handle = opened(graph)
    try:
        (call,) = [r for r in graph.content.records if r.call]
        assert call.context.execution_guards is None and call.shared_value is None
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        target = next(
            s.symbol_id for s in graph.content.symbols if s.qualified_name == "target"
        )
        topology = index.record_by_identity[call.identity]
        choices = (
            (topology.selected,)
            if topology.selected is not None
            else topology.candidates
        )
        assert any(e.node_id == target for e in choices)
        assert any(i.identity == call.identity for i in index.incoming[target])
    finally:
        a.close_admission_authority_v1(owner)


def test_same_revision_topology_equivalence_is_not_artifact_equality():
    entries = [("app.py", "def target(): pass\nif flag: target()\n")]
    original = configuration()
    changed = replace(
        original,
        conditions=replace(
            original.conditions,
            max_guard_entries=original.conditions.max_guard_entries + 1,
        ),
    )
    first_graph, second_graph = (
        build(producers(entries, config=original)),
        build(producers(entries, config=changed)),
    )
    first = opened(first_graph)
    second = opened(second_graph)
    try:
        x = ix.build_adjacency_index_v1(first[1], first[3], limits=ix.IndexLimitsV1())
        y = ix.build_adjacency_index_v1(second[1], second[3], limits=ix.IndexLimitsV1())
        assert x.binding.revision == y.binding.revision
        assert x.binding != y.binding and x != y
        assert x.nodes == y.nodes and x.records == y.records
        assert x.outgoing == y.outgoing and x.incoming == y.incoming
        with pytest.raises(ValueError, match="binding"):
            a.get_occurrence_evidence_v1(
                first[1], first[3], x.records[0].identity, expected_binding=y.binding
            )
    finally:
        a.close_admission_authority_v1(first[0])
        a.close_admission_authority_v1(second[0])
