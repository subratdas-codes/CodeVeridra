"""Structural HF2 fixtures. No producer, admission, search or selector is run."""

from dataclasses import FrozenInstanceError, fields, replace
from uuid import UUID

import pytest

from src.knowledge_graph import adjacency, admission
from src.knowledge_graph.admission import ArtifactBindingV1, TraversalEventRefV1
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    FileV1,
    LocationV1,
    RevisionV1,
    SourceFragmentV1,
    TransitionEvidenceV1,
)
from src.knowledge_graph.traversal import (
    TraversalBudgetV1,
    TraversalCountersV1,
    TraversalPolicyV1,
    TraversalResultV1,
    TraversalStepV1,
    VisitV1,
    breadth_first_v1,
)
from src.retrieval import native_contracts as n
from src.schemas.code import BranchKind
from src.schemas.graph import RelationKind, Resolution
from src.schemas.retrieval import chunk_id_for
from tests.knowledge_graph.test_adjacency import opened
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)

REVISION = RevisionV1("fixture", "a" * 40)
FID = REVISION.to_shared().file_id_for("App.py")
FILE = FileV1(FID, REVISION, "App.py", 3)
BINDING = ArtifactBindingV1(
    REVISION,
    "codeveridra.graph-evidence/1",
    "codeveridra.graph-evidence.sha256/1",
    "b" * 64,
)
SITE = LocationV1(FID, 3, 3)
IDENTITY = (RelationKind.CALLS, FID, 4)
CONDITION = (FID, 0)
FALSE = BranchKind.IF_FALSE
GUARD_SPAN = LocationV1(FID, 1, 1)
SITE_REQUEST = n.BaseRequest(0, "site", None, 0, SITE)
BASE = n.BaseEvent(0, "unresolved", "eligible", "no_walked_endpoint", (SITE_REQUEST,))
WINDOW = n.Window(chunk_id_for(SITE.to_shared(), "fixture"), SITE)
HEADER = n.GuardRequest(0, 0, CONDITION, FALSE, "condition_header", 0, GUARD_SPAN)
TRANSITION = replace(HEADER, role="transition_header", span=LocationV1(FID, 2, 2))
GUARDS = n.GuardEvent(0, "known", (HEADER, TRANSITION))
SITE_LINK = n.Link(SITE_REQUEST, "selected", WINDOW, 1)
RANK = n.RankedChunk(1, WINDOW)


def fragment(line, text):
    return SourceFragmentV1(
        ByteSpanV1(FID, line, 0, line, len(text.encode("utf-8"))), text
    )


@pytest.fixture
def pair():
    transition = TransitionEvidenceV1(CONDITION, "else", None, fragment(2, "else:"))
    guard = n.GuardDetail(
        0, 0, CONDITION, FALSE, "if", fragment(1, "if α:"), transition
    )
    detail = n.EvidenceDetail(
        0,
        "module",
        "known",
        (),
        (),
        "send()",
        fragment(3, "send()"),
        fragment(3, "send"),
        "send",
        (guard,),
    )
    # The transition lacks a covering chunk; the guard has a cover outside the cap.
    guard_window = n.Window(chunk_id_for(GUARD_SPAN.to_shared(), "fixture"), GUARD_SPAN)
    guard_links = (
        n.Link(HEADER, "selection_budget_excluded", guard_window, None),
        n.Link(TRANSITION, "missing_cover", None, None),
    )
    b3 = n.B3SelectionResult((RANK,), n.B3SelectionDiagnostics((BASE,), (SITE_LINK,)))
    b4 = n.B4SelectionResult(
        (RANK,), n.B4SelectionDiagnostics((BASE,), (GUARDS,), (SITE_LINK, *guard_links))
    )
    trace = n.TraceSummary(
        "bfs",
        (FID,),
        TraversalPolicyV1(),
        TraversalBudgetV1(1, 5, 5, 5, 1),
        TraversalCountersV1(1, 1, 1, 1, 1, 1, 1, 1, 0, 1),
        "frontier_exhausted",
        True,
        False,
        (),
    )
    event = n.EventRecord(
        0,
        IDENTITY,
        None,
        FID,
        None,
        "forward",
        FID,
        None,
        Resolution.UNRESOLVED,
        "unresolved",
        0,
        None,
        FID,
        0,
        SITE,
        None,
    )
    return n.NativeD5Handoff(
        "d5.native-pair/2",
        UUID(int=1),
        BINDING,
        trace,
        1,
        (event,),
        (n.OccurrenceRecord(IDENTITY, "projected", (), (0,)),),
        (detail,),
        (FILE,),
        tuple(
            n.ChunkRecord(w.chunk_id, w.location, "fixture")
            for w in (WINDOW, guard_window)
        ),
        n.ModeRun(UUID(int=2), "d5.native-b3/2"),
        b3,
        n.ModeRun(UUID(int=3), "d5.native-b4/2"),
        b4,
    )


def test_detached_pair_and_selector_projections(pair):
    common = n.CommonInput(((WINDOW,),), (BASE,))
    guards = n.GuardInput((GUARDS,))
    assert tuple(f.name for f in fields(common)) == ("buckets", "events")
    assert tuple(f.name for f in fields(WINDOW)) == ("chunk_id", "location")
    assert common.events == pair.b3.diagnostics.events == pair.b4.diagnostics.events
    assert guards.events == pair.b4.diagnostics.guard_events
    assert [link.status for link in pair.b4.diagnostics.links] == [
        "selected",
        "selection_budget_excluded",
        "missing_cover",
    ]
    assert pair.inventory[0].identity == IDENTITY
    assert (
        pair.events[0].physical_site == pair.evidence[0].call_source.span.to_location()
    )


def test_live_references_have_local_scope_and_matching_order(pair):
    trace = pair.trace
    step = TraversalStepV1(
        0,
        0,
        IDENTITY,
        None,
        FID,
        None,
        "forward",
        None,
        None,
        Resolution.UNRESOLVED,
        "unresolved",
    )
    result = TraversalResultV1(
        BINDING,
        "bfs",
        trace.policy,
        trace.budget,
        (FID,),
        None,
        (VisitV1(0, FID, FID, 0, None),),
        (step,),
        trace.counters,
        trace.termination,
        True,
        False,
        (),
    )
    live = n.LiveTrace(result, (TraversalEventRefV1(result, 0),))
    assert live.refs[0].result is live.result
    with pytest.raises(ValueError):
        replace(live, refs=())
    with pytest.raises(ValueError):
        replace(live, result=replace(result))
    with pytest.raises(TypeError):
        replace(pair, trace=live)
    with pytest.raises(TypeError):
        replace(pair, evidence=live.refs)


def test_frozen_slotted_records_and_nested_collections(pair):
    objects = (
        pair,
        pair.trace,
        pair.b3,
        pair.b4.diagnostics,
        BASE,
        WINDOW,
        HEADER,
        SITE_LINK,
    )
    for record in objects:
        assert not hasattr(record, "__dict__")
        field = fields(record)[0].name
        with pytest.raises(FrozenInstanceError):
            setattr(record, field, getattr(record, field))
    with pytest.raises(TypeError):
        pair.b4.diagnostics.links[0] = SITE_LINK
    with pytest.raises(FrozenInstanceError):
        WINDOW.location.end_line = 3
    with pytest.raises(TypeError):
        replace(BASE, requests=[SITE_REQUEST])


class Capability:
    def __getattr__(self, name):
        raise AssertionError(f"Unexpected property access {name}")


class ForeignWindow(n.Window):
    pass


@pytest.mark.parametrize(
    "buckets,events",
    [
        ([()], ()),
        (([WINDOW],), ()),
        (((Capability(),),), ()),
        (((ForeignWindow(WINDOW.chunk_id, SITE),),), ()),
        (((lambda: None,),), ()),
        ((), (GUARDS,)),
        ((), (Capability(),)),
        ((), (BASE,)),
    ],
)
def test_common_input_rejects_mutable_foreign_and_unbound_values(buckets, events):
    with pytest.raises((TypeError, ValueError)):
        n.CommonInput(buckets, events)


def test_bucket_and_request_alignment():
    assert n.CommonInput(((),), (BASE,)).events == (BASE,)
    other = n.Window("e" * 32, LocationV1("f" * 32, 1, 1))
    for buckets in (
        ((WINDOW, WINDOW),),
        ((WINDOW, other),),
        ((WINDOW,), (replace(WINDOW, chunk_id="d" * 32),)),
    ):
        with pytest.raises(ValueError):
            n.CommonInput(buckets, (BASE,))
    with pytest.raises(ValueError):
        n.CommonInput(((other,),), (BASE,))


class DerivedInt(int):
    pass


@pytest.mark.parametrize("bad", [True, 1.0, DerivedInt(1), -1])
def test_exact_nonnegative_integers(pair, bad):
    for record, name in [
        (SITE_REQUEST, "event"),
        (SITE_REQUEST, "file_slot"),
        (HEADER, "position"),
        (pair, "selection_budget"),
        (pair.events[0], "from_depth"),
    ]:
        with pytest.raises((TypeError, ValueError)):
            replace(record, **{name: bad})


@pytest.mark.parametrize(
    "status,best,rank",
    [
        ("selected", None, 1),
        ("selected", WINDOW, None),
        ("selected", WINDOW, True),
        ("selected", WINDOW, 0),
        ("selected", WINDOW, -1),
        ("missing_cover", WINDOW, None),
        ("missing_cover", None, 1),
        ("selection_budget_excluded", None, None),
        ("selection_budget_excluded", WINDOW, 1),
        ("other", None, None),
    ],
)
def test_link_status_and_rank(status, best, rank):
    with pytest.raises((TypeError, ValueError)):
        n.Link(SITE_REQUEST, status, best, rank)


def test_cover_and_rank_alignment(pair):
    with pytest.raises(ValueError):
        replace(SITE_LINK, best=replace(WINDOW, location=GUARD_SPAN))
    for rows in [
        (RANK, RANK),
        (replace(RANK, rank=2),),
        (RANK, replace(RANK, rank=2)),
        (),
    ]:
        with pytest.raises(ValueError):
            replace(pair.b3, ranked=rows)
    with pytest.raises(ValueError):
        replace(
            pair.b3,
            diagnostics=replace(
                pair.b3.diagnostics, links=(replace(SITE_LINK, rank=2),)
            ),
        )
    with pytest.raises(TypeError):
        replace(pair.b3, diagnostics=pair.b4.diagnostics)
    with pytest.raises(ValueError):
        replace(pair.b3.diagnostics, links=(pair.b4.diagnostics.links[1],))


def test_optional_roles_literals_and_ordinals():
    for change in (
        {"role": "definition"},
        {"symbol_id": FID},
        {"role": "destination_definition"},
    ):
        with pytest.raises(ValueError):
            replace(SITE_REQUEST, **change)
    definition = replace(SITE_REQUEST, role="destination_definition", symbol_id=FID)
    assert replace(
        BASE,
        outcome="self_loop",
        definition_state="requested",
        requests=(SITE_REQUEST, definition),
    )
    for change in (
        {"requests": ()},
        {"event": 1},
        {"outcome": "invented"},
        {"disposition": "node_limit"},
        {"definition_state": "requested"},
        {"requests": (definition, SITE_REQUEST)},
    ):
        with pytest.raises(ValueError):
            replace(BASE, **change)
    with pytest.raises(ValueError):
        n.OccurrenceRecord(IDENTITY, "projected", (), (-1,))
    with pytest.raises(TypeError):
        n.OccurrenceRecord((RelationKind.CALLS, FID, True), "projected", (), ())


def test_native_candidate_identity_and_direction(pair):
    event = replace(
        pair.events[0],
        outcome="already_discovered",
        resolution=Resolution.UNCERTAIN,
        candidate_ordinal=2,
        native_target_id="2" * 32,
        walked_destination_id="2" * 32,
    )
    assert event.candidate_ordinal == 2 and event.identity == IDENTITY
    reverse = replace(
        event,
        walk_direction="reverse",
        walked_from_id=event.native_target_id,
        walked_destination_id=FID,
    )
    assert reverse.native_source_id == FID
    for change in (
        {"candidate_ordinal": None},
        {"candidate_ordinal": True},
        {"candidate_ordinal": -1},
        {"resolution": Resolution.RESOLVED},
        {"walk_direction": "reverse"},
        {"to_visit": 2},
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(event, **change)


def test_guard_state_and_transition_consistency(pair):
    empty = n.GuardEvent(0, "known_empty", ())
    unknown = replace(empty, state="unknown")
    assert unknown != empty
    assert replace(
        BASE,
        outcome="kind_excluded",
        disposition="policy_excluded",
        definition_state="excluded",
        requests=(),
    )
    for state in ("known_empty", "unknown", "excluded", "invalid"):
        with pytest.raises(ValueError):
            replace(GUARDS, state=state)
    for requests in (
        (),
        (TRANSITION,),
        (HEADER, TRANSITION, TRANSITION),
        (replace(HEADER, position=1),),
        (HEADER, replace(TRANSITION, event=1)),
    ):
        with pytest.raises(ValueError):
            replace(GUARDS, requests=requests)
    detail = pair.evidence[0]
    assert replace(detail, execution_state="known_empty", guards=()).guards == ()
    assert replace(
        detail,
        execution_state="unknown",
        execution_context="unsupported_anonymous_scope",
        guards=(),
    )
    for change in (
        {"execution_state": "unknown"},
        {"execution_state": "known_empty"},
        {"callee": None},
        {"selector_text": None},
        {"call_source": None},
        {"event": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            replace(detail, **change)


def test_diagnostics_keep_multiple_occurrence_links_at_one_rank(pair):
    other = replace(SITE_REQUEST, event=1)
    events = (BASE, replace(BASE, event=1, requests=(other,)))
    diag = n.B3SelectionDiagnostics(
        events, (SITE_LINK, replace(SITE_LINK, request=other))
    )
    assert len(replace(pair.b3, diagnostics=diag).ranked) == 1
    with pytest.raises(ValueError):
        replace(diag, links=(SITE_LINK,))
    with pytest.raises(ValueError):
        replace(pair.b4.diagnostics, links=tuple(reversed(pair.b4.diagnostics.links)))


def test_portable_inventory_cross_checks(pair):
    for change in (
        {"selection_budget": 0},
        {"selection_budget": 2},
        {"files": ()},
        {"files": (FILE, FILE)},
        {"chunks": pair.chunks[:1]},
        {"chunks": pair.chunks * 2},
        {"events": ()},
        {"inventory": ()},
        {"inventory": (replace(pair.inventory[0], seen_events=()),)},
        {"evidence": ()},
        {"evidence": pair.evidence * 2},
        {"b4_run": pair.b3_run},
        {"version": "d5.native-pair/1"},
        {
            "evidence": (
                replace(pair.evidence[0], guards=(), execution_state="known_empty"),
            )
        },
    ):
        with pytest.raises(ValueError):
            replace(pair, **change)
    guard = replace(pair.evidence[0].guards[0], transition=None)
    with pytest.raises(ValueError):
        replace(pair, evidence=(replace(pair.evidence[0], guards=(guard,)),))
    with pytest.raises(TypeError):
        replace(pair, binding=Capability())


def test_unvisited_omission_and_empty_run(pair):
    zero = TraversalCountersV1(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    omitted = n.OccurrenceRecord(
        IDENTITY, "shared_omitted", ("unknown_execution_guards",), ()
    )
    handoff = replace(
        pair,
        selection_budget=0,
        trace=replace(pair.trace, seeds=(), counters=zero),
        events=(),
        inventory=(omitted,),
        evidence=(),
        chunks=(),
        b3=n.B3SelectionResult((), n.B3SelectionDiagnostics((), ())),
        b4=n.B4SelectionResult((), n.B4SelectionDiagnostics((), (), ())),
    )
    assert handoff.inventory[0].seen_events == ()
    with pytest.raises(ValueError):
        replace(omitted, nonrepresentable_reasons=())
    with pytest.raises(ValueError):
        replace(pair.trace, termination="resource_limit")


def test_legacy_imports_and_future_interfaces():
    from src.retrieval.chunking import chunk_file
    from src.retrieval.graph_search import GraphRetriever
    from src.retrieval.hybrid import BM25Index
    from src.retrieval.rerank import Reranker
    from src.retrieval.vector_search import ExactVectorIndex

    assert all(
        callable(entry)
        for entry in (chunk_file, GraphRetriever, BM25Index, Reranker, ExactVectorIndex)
    )
    for name in ("retrieve_native_pair", "select_b3_chunks", "select_b4_chunks"):
        assert not hasattr(n, name)


def test_paired_common_coverage_is_independent_of_rank(pair):
    missing = n.Link(SITE_REQUEST, "missing_cover", None, None)
    arm = n.B3SelectionResult((), n.B3SelectionDiagnostics((BASE,), (missing,)))
    with pytest.raises(ValueError, match="covering windows"):
        replace(pair, b3=arm)
    # Both arms can name the same best at cap zero without ranking it.
    excluded = replace(SITE_LINK, status="selection_budget_excluded", rank=None)
    b3 = n.B3SelectionResult((), n.B3SelectionDiagnostics((BASE,), (excluded,)))
    b4 = n.B4SelectionResult(
        (),
        replace(pair.b4.diagnostics, links=(excluded, *pair.b4.diagnostics.links[1:])),
    )
    assert replace(pair, selection_budget=0, b3=b3, b4=b4).b4.ranked == ()


def test_policy_exclusion_keeps_site_and_omission_without_guard_detail(pair):
    event = replace(
        pair.events[0], outcome="uncertain_excluded", resolution=Resolution.UNCERTAIN
    )
    base = n.BaseEvent(0, event.outcome, "policy_excluded", "excluded", ())
    guard = n.GuardEvent(0, "excluded", ())
    b3 = n.B3SelectionResult((), n.B3SelectionDiagnostics((base,), ()))
    b4 = n.B4SelectionResult((), n.B4SelectionDiagnostics((base,), (guard,), ()))
    omission = n.OccurrenceRecord(
        IDENTITY, "shared_omitted", ("fileless_targets",), (0,)
    )
    result = replace(
        pair, events=(event,), inventory=(omission,), evidence=(), b3=b3, b4=b4
    )
    assert (result.events[0].physical_site, result.inventory[0].seen_events) == (
        SITE,
        (0,),
    )
    with pytest.raises(ValueError):
        replace(result, evidence=pair.evidence)
    with pytest.raises(ValueError):
        n.B4SelectionDiagnostics((base,), (replace(guard, state="known_empty"),), ())


def test_detached_definitions_and_noncall_evidence(pair):
    identity = (RelationKind.DEFINES, FID, "d" * 32)
    symbol = identity[2]
    event = replace(
        pair.events[0],
        identity=identity,
        outcome="discovered",
        native_target_id=symbol,
        walked_destination_id=symbol,
        resolution=Resolution.RESOLVED,
        definition_symbol_id=symbol,
        to_visit=1,
    )
    occurrence = replace(SITE_REQUEST, role="occurrence_definition", symbol_id=symbol)
    destination = replace(occurrence, role="destination_definition")
    base = n.BaseEvent(
        0,
        event.outcome,
        "eligible",
        "requested",
        (SITE_REQUEST, occurrence, destination),
    )
    links = tuple(replace(SITE_LINK, request=q) for q in base.requests)
    guards = n.GuardEvent(0, "known_empty", ())
    b3 = n.B3SelectionResult((RANK,), n.B3SelectionDiagnostics((base,), links))
    b4 = n.B4SelectionResult(
        (RANK,), n.B4SelectionDiagnostics((base,), (guards,), links)
    )
    detail = n.EvidenceDetail(
        0, "module", "known_empty", (), (), "Defined", None, None, None, ()
    )
    trace = replace(
        pair.trace,
        policy=TraversalPolicyV1(kinds=(RelationKind.DEFINES,)),
        termination="depth_scope_exhausted",
        depth_boundary_reached=True,
        counters=replace(pair.trace.counters, retained_visits=2, discovered_nodes=2),
    )
    result = replace(
        pair,
        trace=trace,
        events=(event,),
        inventory=(replace(pair.inventory[0], identity=identity),),
        evidence=(detail,),
        b3=b3,
        b4=b4,
    )
    assert len(result.b3.diagnostics.links) == 3
    assert result.b3.ranked == (RANK,)


def test_inconsistent_guard_coordinates_or_summary(pair):
    with pytest.raises(ValueError):
        n.GuardEvent(0, "known", (HEADER, replace(HEADER, position=1)))
    with pytest.raises(ValueError):
        replace(pair.evidence[0], callee=fragment(2, "other"))
    with pytest.raises(ValueError):
        replace(pair.evidence[0], execution_context="unsupported-context")
    with pytest.raises(ValueError):
        replace(pair.trace, budget=replace(pair.trace.budget, max_retained_steps=0))


@pytest.fixture(scope="module")
def issued_event_graphs():
    graphs = {
        "resolved": build(
            producers([("a.py", "import b\nimport a\nimport missing\n"), ("b.py", "")])
        ),
        "uncertain": build(
            producers(
                [("one/app.py", "import app\n"), ("two/app.py", "")],
                config=configuration(roots=("one", "two")),
            )
        ),
        "fileless": build(
            producers(
                [
                    ("app.py", "import pkg\n"),
                    ("one/pkg.py", ""),
                    ("two/pkg/leaf.py", ""),
                ],
                config=configuration(roots=("one", "two")),
            )
        ),
    }
    owners = []
    try:
        contexts = {}
        for name, graph in graphs.items():
            owner, scope, _, handle = opened(graph)
            owners.append(owner)
            index = adjacency.build_adjacency_index_v1(
                scope, handle, limits=adjacency.IndexLimitsV1()
            )
            contexts[name] = (graph.content.revision.to_shared(), scope, handle, index)
        yield contexts
    finally:
        for owner in owners:
            admission.close_admission_authority_v1(owner)


@pytest.mark.parametrize(
    "graph_name,seed_path,direction,kinds,uncertainty,node_limit,expected",
    [
        (
            "resolved",
            "a.py",
            "forward",
            (RelationKind.CALLS,),
            "resolved_only",
            3,
            (("kind_excluded", None, None, None),) * 3,
        ),
        (
            "resolved",
            "a.py",
            "reverse",
            (RelationKind.CALLS,),
            "resolved_only",
            3,
            (("kind_excluded", None, None, None),),
        ),
        (
            "resolved",
            "b.py",
            "reverse",
            (RelationKind.CALLS,),
            "resolved_only",
            3,
            (("kind_excluded", None, None, None),),
        ),
        (
            "resolved",
            "a.py",
            "forward",
            (RelationKind.IMPORTS,),
            "resolved_only",
            1,
            (("node_budget_blocked", None, "b.py", None),),
        ),
        (
            "resolved",
            "b.py",
            "reverse",
            (RelationKind.IMPORTS,),
            "resolved_only",
            1,
            (("node_budget_blocked", None, "a.py", None),),
        ),
        (
            "resolved",
            "a.py",
            "forward",
            (RelationKind.IMPORTS,),
            "resolved_only",
            3,
            (
                ("discovered", None, "b.py", 1),
                ("self_loop", None, "a.py", None),
                ("unresolved", None, None, None),
            ),
        ),
        (
            "resolved",
            "a.py",
            "reverse",
            (RelationKind.IMPORTS,),
            "resolved_only",
            3,
            (("self_loop", None, "a.py", None),),
        ),
        (
            "uncertain",
            "one/app.py",
            "forward",
            (RelationKind.IMPORTS,),
            "resolved_only",
            3,
            (("uncertain_excluded", None, None, None),),
        ),
        (
            "uncertain",
            "two/app.py",
            "reverse",
            (RelationKind.IMPORTS,),
            "resolved_only",
            3,
            (("uncertain_excluded", None, None, None),),
        ),
        (
            "uncertain",
            "two/app.py",
            "reverse",
            (RelationKind.IMPORTS,),
            "explore_candidates",
            3,
            (
                ("candidates_opened", None, None, None),
                ("discovered", 1, "one/app.py", 1),
            ),
        ),
        (
            "fileless",
            "app.py",
            "forward",
            (RelationKind.IMPORTS,),
            "explore_candidates",
            3,
            (
                ("candidates_opened", None, None, None),
                ("discovered", 0, "one/pkg.py", 1),
                ("unavailable_endpoint", 1, None, None),
            ),
        ),
    ],
)
def test_event_record_accepts_issued_s6_choices(
    issued_event_graphs,
    graph_name,
    seed_path,
    direction,
    kinds,
    uncertainty,
    node_limit,
    expected,
):
    revision, scope, handle, index = issued_event_graphs[graph_name]
    seed = revision.file_id_for(seed_path)
    trace = breadth_first_v1(
        scope,
        handle,
        index,
        seed,
        policy=TraversalPolicyV1(
            direction=direction, kinds=kinds, uncertainty=uncertainty
        ),
        budget=TraversalBudgetV1(1, node_limit, 16, 16, 1),
    )
    observed = []
    excluded_targets = {}
    for step in trace.steps:
        joined = admission.get_traversal_event_site_v1(
            scope,
            handle,
            TraversalEventRefV1(trace, step.ordinal),
            expected_binding=trace.binding,
        )
        choice = joined.choice
        visit = trace.visits[step.from_visit]
        event = n.EventRecord(
            step.ordinal,
            choice.identity,
            choice.candidate_ordinal,
            choice.native_source_id,
            choice.native_target_id,
            choice.walk_direction,
            choice.walked_from_id,
            choice.walked_destination_id,
            choice.resolution,
            choice.outcome,
            step.from_visit,
            step.to_visit,
            visit.seed_id,
            visit.depth,
            joined.site.site,
            joined.site.definition_symbol_id,
        )
        assert event.walk_direction == direction
        assert event.walked_from_id == seed
        if event.outcome == "kind_excluded":
            selected = index.record_by_identity[event.identity].selected
            assert event.native_target_id is None
            if selected is not None:
                assert event.resolution is Resolution.RESOLVED
                excluded_targets[event.identity[2]] = selected.node_id
                with pytest.raises(ValueError, match="null choice fields"):
                    replace(event, native_target_id=selected.node_id)
        elif event.walked_destination_id is not None:
            expected_target = (
                event.walked_destination_id if direction == "forward" else seed
            )
            assert event.native_target_id == expected_target
        else:
            assert event.native_target_id is None
        observed.append(
            (
                event.outcome,
                event.candidate_ordinal,
                event.walked_destination_id,
                event.to_visit,
            )
        )
    assert observed == [
        (outcome, ordinal, revision.file_id_for(path) if path else None, visit)
        for outcome, ordinal, path, visit in expected
    ]
    if kinds == (RelationKind.CALLS,):
        targets = ("b.py", "a.py") if direction == "forward" else (seed_path,)
        assert set(excluded_targets.values()) == {
            revision.file_id_for(path) for path in targets
        }
