"""M6 Adversarial, Lifecycle and Legacy Compatibility Tests.

Covers:
1. Forged and copied admission handles, scopes, indexes and traversal results.
2. Expired, released and invalidated resources.
3. Foreign authority, revision and artifact-binding substitution.
4. Incorrect native occurrence and candidate ordinal association.
5. Substituted projection, event reference and condition evidence.
6. B3 guard isolation and B4 exact-event authorization.
7. Matched traversal, ordinary requests and selection budgets.
8. Deterministic ranking, missing coverage and resource truncation.
9. Cleanup order, interruption handling and primary exception preservation.
10. Independent legacy retrieval operation.
11. No silent V2-to-legacy fallback following native validation failure.
"""

import subprocess
import sys
from copy import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.knowledge_graph import admission as s6
from src.knowledge_graph.adjacency import IndexLimitsV1, release_adjacency_index_v1
from src.knowledge_graph.consumer_contract import LocationV1
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_traversal as nt
from src.retrieval.graph_search import GraphRetriever
from src.retrieval.hybrid import BM25Index
from src.retrieval.native_b3 import select_b3_chunks
from src.retrieval.native_b4 import (
    project_b4_guards,
    select_b4_chunks,
    select_matched_chunks,
)
from src.retrieval.native_contracts import (
    B3SelectionDiagnostics,
    B3SelectionResult,
    B4SelectionDiagnostics,
    B4SelectionResult,
    BaseEvent,
    BaseRequest,
    CommonInput,
    GuardEvent,
    GuardInput,
    GuardRequest,
    LiveTrace,
    Window,
)
from src.retrieval.rerank import FakeScorer, Reranker
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.code import BranchKind
from src.schemas.graph import RelationKind
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)
from tests.retrieval.test_native_adapter import chunk, issued, replay
from tests.retrieval.test_native_b4 import live
from tests.retrieval.test_native_traversal import fid, options
from tests.retrieval.test_rerank import PIN, QUERY, guarded_handoff
from tests.retrieval.test_vector_search import (
    QUESTION,
    REVISION,
    ControlledEncoder,
    corpus_for,
    ranking,
)

FILE_A = "a" * 32
FILE_B = "b" * 32
SYM_1 = "c" * 32
SYM_2 = "d" * 32
CHUNK_1 = "1" * 32
CHUNK_2 = "2" * 32
CHUNK_A = "a" * 32
CHUNK_B = "b" * 32


def _loc(file_id, start_line, end_line):
    """Create a LocationV1 with valid file_id."""
    return LocationV1(file_id, start_line, end_line)


def _win(chunk_id, file_id, start_line, end_line):
    """Create a Window with valid file_id."""
    return Window(
        chunk_id=chunk_id,
        location=LocationV1(file_id, start_line, end_line),
    )


def _bkt(*windows):
    """Create a bucket tuple."""
    return tuple(windows)


def _breq(
    event=0,
    role="site",
    symbol_id=None,
    file_slot=0,
    file_id=FILE_A,
    start_line=1,
    end_line=1,
):
    """Create a BaseRequest."""
    return BaseRequest(
        event=event,
        role=role,
        symbol_id=symbol_id,
        file_slot=file_slot,
        span=LocationV1(file_id, start_line, end_line),
    )


def _eligible_event(event=0):
    """Create a properly structured eligible event with site + occ_def + dest_def on same file."""
    return BaseEvent(
        event=event,
        outcome="discovered",
        disposition="eligible",
        definition_state="requested",
        requests=(
            _breq(event=event, role="site", file_id=FILE_A, file_slot=0),
            _breq(
                event=event,
                role="occurrence_definition",
                symbol_id=SYM_1,
                file_id=FILE_A,
                file_slot=0,
            ),
            _breq(
                event=event,
                role="destination_definition",
                symbol_id=SYM_2,
                file_id=FILE_A,
                file_slot=0,
            ),
        ),
    )


def _eligible_event_two_files(event=0):
    """Create eligible event with requests spanning FILE_A (slot 0) and FILE_B (slot 1)."""
    return BaseEvent(
        event=event,
        outcome="discovered",
        disposition="eligible",
        definition_state="requested",
        requests=(
            _breq(event=event, role="site", file_id=FILE_A, file_slot=0),
            _breq(
                event=event,
                role="occurrence_definition",
                symbol_id=SYM_1,
                file_id=FILE_A,
                file_slot=0,
            ),
            _breq(
                event=event,
                role="destination_definition",
                symbol_id=SYM_2,
                file_id=FILE_B,
                file_slot=1,
            ),
        ),
    )


def _bevt_excluded(event=0):
    """Create an excluded BaseEvent with no requests."""
    return BaseEvent(
        event=event,
        outcome="kind_excluded",
        disposition="policy_excluded",
        definition_state="excluded",
        requests=(),
    )


def _greq(
    event=0,
    position=0,
    condition=(FILE_A, 1),
    branch=BranchKind.IF_TRUE,
    role="condition_header",
    file_slot=0,
):
    """Create a GuardRequest."""
    return GuardRequest(
        event=event,
        position=position,
        condition=condition,
        branch=branch,
        role=role,
        file_slot=file_slot,
        span=LocationV1(condition[0], 1, 1),
    )


def _common_single_file():
    """CommonInput with one file, one eligible event."""
    return CommonInput(
        buckets=((_win(CHUNK_1, FILE_A, 1, 10),),),
        events=(_eligible_event(0),),
    )


def _common_two_files():
    """CommonInput with two files, one eligible event spanning both."""
    return CommonInput(
        buckets=(
            (_win(CHUNK_1, FILE_A, 1, 10),),
            (_win(CHUNK_2, FILE_B, 1, 10),),
        ),
        events=(_eligible_event_two_files(0),),
    )


def _guards_single_file():
    """GuardInput for single file."""
    return GuardInput(
        events=(
            GuardEvent(
                event=0,
                state="known",
                requests=(
                    GuardRequest(
                        event=0,
                        position=0,
                        condition=(FILE_A, 1),
                        branch=BranchKind.IF_TRUE,
                        role="condition_header",
                        file_slot=0,
                        span=LocationV1(FILE_A, 1, 1),
                    ),
                ),
            ),
        ),
    )


def _guards_excluded():
    """GuardInput for excluded event."""
    return GuardInput(
        events=(GuardEvent(event=0, state="excluded", requests=()),),
    )


def test_b3_selector_ignores_guards():
    common = _common_single_file()
    guards = _guards_single_file()

    b3_result = select_b3_chunks(common, selection_budget=5)
    b4_result = select_b4_chunks(common, guards, selection_budget=5)

    assert isinstance(b3_result.diagnostics, B3SelectionDiagnostics)
    assert isinstance(b4_result.diagnostics, B4SelectionDiagnostics)
    empty = GuardInput((GuardEvent(0, "known_empty", ()),))
    left, right = select_matched_chunks(common, empty, selection_budget=5)
    assert left == b3_result
    assert left.diagnostics.links == right.diagnostics.links
    assert [link.request for link in left.diagnostics.links] == list(
        common.events[0].requests
    )
    assert b4_result.diagnostics.links[1].request is guards.events[0].requests[0]


def test_b4_requires_exact_guard_events():
    """B4 selector must reject misaligned guard events (count mismatch)."""
    common = _common_single_file()
    guards = GuardInput(
        events=(
            GuardEvent(event=0, state="known", requests=(_greq(event=0, position=0),)),
            GuardEvent(
                event=1, state="known", requests=(_greq(event=1, position=0),)
            ),  # Extra event
        )
    )

    with pytest.raises(ValueError, match="zip.*longer"):
        select_b4_chunks(common, guards, selection_budget=5)


def test_b4_requires_exact_eligibility_match():
    common = _common_single_file()
    guards = _guards_excluded()

    with pytest.raises(
        ValueError, match="Guard event alignment or eligibility differs"
    ):
        select_b4_chunks(common, guards, selection_budget=5)


def test_b4_guard_requests_must_match_site_file_slot():
    common = _common_two_files()
    guards = GuardInput(
        events=(
            GuardEvent(
                event=0,
                state="known",
                requests=(
                    GuardRequest(
                        event=0,
                        position=0,
                        condition=(FILE_A, 1),
                        branch=BranchKind.IF_TRUE,
                        role="condition_header",
                        file_slot=1,  # Wrong file_slot
                        span=LocationV1(FILE_A, 1, 1),
                    ),
                ),
            ),
        )
    )

    with pytest.raises(
        ValueError, match="Guard file slot differs from the physical site"
    ):
        select_b4_chunks(common, guards, selection_budget=5)


def test_b4_excluded_events_offer_no_guard_requests():
    common = CommonInput(
        buckets=(_bkt(_win(CHUNK_1, FILE_A, 1, 10)),),
        events=(_bevt_excluded(0),),
    )
    guards = _guards_excluded()

    result = select_b4_chunks(common, guards, selection_budget=5)
    assert isinstance(result, B4SelectionResult)
    assert result.ranked == result.diagnostics.links == ()
    assert result.diagnostics.events == common.events


def test_select_matched_chunks_runs_both_arms():
    common = _common_single_file()
    guards = _guards_single_file()

    b3_result, b4_result = select_matched_chunks(common, guards, selection_budget=5)

    assert isinstance(b3_result, B3SelectionResult)
    assert isinstance(b4_result, B4SelectionResult)
    assert b3_result.ranked == b4_result.ranked
    assert [link.rank for link in b3_result.diagnostics.links] == [1, 1, 1]
    assert [link.rank for link in b4_result.diagnostics.links] == [1, 1, 1, 1]


def test_select_matched_chunks_zero_budget_preserves_diagnostics():
    common = _common_single_file()
    guards = _guards_single_file()

    b3_result, b4_result = select_matched_chunks(common, guards, selection_budget=0)

    assert b3_result.ranked == ()
    assert b4_result.ranked == ()
    assert [link.status for link in b3_result.diagnostics.links] == [
        "selection_budget_excluded"
    ] * 3
    assert [link.status for link in b4_result.diagnostics.links] == [
        "selection_budget_excluded"
    ] * 4


def test_select_matched_chunks_budget_exclusion_distinguishes_missing_cover():
    common = _common_two_files()
    header = replace(_greq(), span=_loc(FILE_A, 10, 11))
    guards = GuardInput((GuardEvent(0, "known", (header,)),))
    left, right = select_matched_chunks(common, guards, selection_budget=1)
    assert [link.status for link in left.diagnostics.links] == [
        "selected",
        "selected",
        "selection_budget_excluded",
    ]
    assert [link.status for link in right.diagnostics.links] == [
        "selected",
        "missing_cover",
        "selected",
        "selection_budget_excluded",
    ]
    assert right.diagnostics.links[1].best is None
    assert right.diagnostics.links[-1].best == common.buckets[1][0]


def test_select_matched_chunks_common_requests_identical():
    common = _common_single_file()
    guards = _guards_single_file()

    b3_result, b4_result = select_matched_chunks(common, guards, selection_budget=5)

    b4_common_links = [
        link
        for link in b4_result.diagnostics.links
        if type(link.request) is BaseRequest
    ]

    assert len(b4_common_links) == 3
    for b3_link, b4_link in zip(
        b3_result.diagnostics.links, b4_common_links, strict=True
    ):
        assert b3_link.best == b4_link.best
        assert b3_link.request is b4_link.request


def test_deterministic_ranking_same_inputs_same_ranks():
    common = CommonInput(
        buckets=((_win(CHUNK_A, FILE_A, 1, 10), _win(CHUNK_B, FILE_A, 11, 20)),),
        events=(_eligible_event(0),),
    )
    guards = _guards_single_file()

    r1 = select_b4_chunks(common, guards, selection_budget=5)
    r2 = select_b4_chunks(common, guards, selection_budget=5)

    assert r1.ranked == r2.ranked
    assert [link.rank for link in r1.diagnostics.links] == [
        link.rank for link in r2.diagnostics.links
    ]
    assert [link.rank for link in r1.diagnostics.links] == [1, 1, 1, 1]


def test_missing_cover_for_out_of_bounds_request():
    """Request spanning lines not covered by any window must yield missing_cover."""
    common = CommonInput(
        buckets=(_bkt(_win(CHUNK_1, FILE_A, 1, 10)),),
        events=(
            BaseEvent(
                event=0,
                outcome="discovered",
                disposition="eligible",
                definition_state="requested",
                requests=(
                    _breq(
                        event=0, role="site", file_id=FILE_A, start_line=50, end_line=60
                    ),
                    _breq(
                        event=0,
                        role="occurrence_definition",
                        symbol_id=SYM_1,
                        file_id=FILE_A,
                    ),
                    _breq(
                        event=0,
                        role="destination_definition",
                        symbol_id=SYM_2,
                        file_id=FILE_A,
                    ),
                ),
            ),
        ),
    )
    guards = _guards_single_file()

    result = select_b4_chunks(common, guards, selection_budget=5)

    missing_links = [
        link for link in result.diagnostics.links if link.status == "missing_cover"
    ]
    assert [link.request for link in missing_links] == [common.events[0].requests[0]]


def test_native_contract_rejection_raises_not_fallback():
    """Contract validation failure must raise, not fall back."""

    with pytest.raises(
        ValueError, match="Only a definition request identifies a symbol"
    ):
        BaseRequest(
            event=0,
            role="site",
            symbol_id=SYM_1,
            file_slot=0,
            span=_loc(FILE_A, 1, 1),
        )


def test_native_budget_validation_raises_not_fallback():
    """Invalid selection budget must raise, not fall back."""
    common = _common_single_file()
    guards = _guards_single_file()

    for budget in [-1, 1.0, True, None, "5"]:
        with pytest.raises((TypeError, ValueError)):
            select_b3_chunks(common, selection_budget=budget)
        with pytest.raises((TypeError, ValueError)):
            select_b4_chunks(common, guards, selection_budget=budget)
        with pytest.raises((TypeError, ValueError)):
            nt._rank_ordered_requests(common.buckets, [], budget)


def test_ordered_requests_yields_correct_sequence():
    from src.retrieval.native_b4 import _ordered_requests

    common = CommonInput(
        buckets=(_bkt(_win(CHUNK_1, FILE_A, 1, 10)),),
        events=(_eligible_event(0),),
    )
    guards = _guards_single_file()

    ordered = list(_ordered_requests(common, guards))
    roles = [q.role for q in ordered]

    expected = [
        "site",
        "condition_header",
        "occurrence_definition",
        "destination_definition",
    ]
    assert roles == expected


def test_ordered_requests_excluded_event_yields_nothing():
    from src.retrieval.native_b4 import _ordered_requests

    common = CommonInput(
        buckets=(_bkt(_win(CHUNK_1, FILE_A, 1, 10)),),
        events=(_bevt_excluded(0),),
    )
    guards = _guards_excluded()

    ordered = list(_ordered_requests(common, guards))
    assert ordered == []


def test_rank_ordered_requests_stable_tie_breaking():
    w1 = _win(CHUNK_A, FILE_A, 1, 10)
    w2 = _win(CHUNK_B, FILE_A, 1, 10)
    buckets = (_bkt(w2, w1),)
    requests = [
        _breq(
            event=0, role="site", file_slot=0, file_id=FILE_A, start_line=1, end_line=10
        )
    ]

    links, ranked = nt._rank_ordered_requests(buckets, requests, selection_budget=5)

    assert len(ranked) == 1
    assert links[0].best == w1
    assert ranked[0].window.chunk_id == CHUNK_A


def test_rank_ordered_requests_budget_zero_yields_no_ranked():
    w = _win(CHUNK_1, FILE_A, 1, 10)
    buckets = (_bkt(w),)
    requests = [_breq(event=0, role="site", file_slot=0, file_id=FILE_A)]

    links, ranked = nt._rank_ordered_requests(buckets, requests, selection_budget=0)

    assert ranked == ()
    assert [link.status for link in links] == ["selection_budget_excluded"]


def test_rank_ordered_requests_repeated_link_same_chunk_same_rank():
    w = _win(CHUNK_1, FILE_A, 1, 10)
    buckets = (_bkt(w),)
    requests = [
        _breq(event=0, role="site", file_slot=0, file_id=FILE_A),
        _breq(event=1, role="site", file_slot=0, file_id=FILE_A),
    ]

    links, ranked = nt._rank_ordered_requests(buckets, requests, selection_budget=5)

    assert len(ranked) == 1
    assert links[0].rank == links[1].rank == 1


@pytest.mark.parametrize("invalid_input", [None, 1, 1.0, True, "string", [], {}, set()])
def test_native_b4_rejects_invalid_common_input(invalid_input):
    guards = _guards_single_file()
    with pytest.raises(TypeError, match="Expected exact CommonInput and GuardInput"):
        select_b4_chunks(invalid_input, guards, selection_budget=5)


@pytest.mark.parametrize("invalid_input", [None, 1, 1.0, True, "string", [], {}, set()])
def test_native_b4_rejects_invalid_guard_input(invalid_input):
    common = _common_single_file()
    with pytest.raises(TypeError, match="Expected exact CommonInput and GuardInput"):
        select_b4_chunks(common, invalid_input, selection_budget=5)


@pytest.mark.parametrize("invalid_budget", [-1, 1.0, True, None, "5", -100])
def test_native_b4_rejects_invalid_budget(invalid_budget):
    common = _common_single_file()
    guards = _guards_single_file()
    with pytest.raises((TypeError, ValueError)):
        select_b4_chunks(common, guards, selection_budget=invalid_budget)


@pytest.fixture(scope="module")
def graph():
    return build(
        producers(
            [
                (
                    "app.py",
                    "from lib import send\nif ready:\n    send()\nelif fallback:\n    send()\nelse:\n    send()\n",
                ),
                ("lib.py", "def send(): pass\n"),
            ]
        )
    )


def test_forged_and_copied_resources_are_rejected(graph):
    with live(graph, fid(graph, "app.py")) as (projection, resources, auth):
        admission = resources.admission
        # S6 deliberately makes copies of opaque capabilities unissued.
        for handle in (object.__new__(s6.AdmissionHandleV1), copy(admission.handle)):
            with pytest.raises(s6.AdmissionError):
                project_b4_guards(
                    projection,
                    replace(resources, admission=replace(admission, handle=handle)),
                    **auth,
                )
        with pytest.raises(s6.AdmissionError, match="scope"):
            project_b4_guards(
                projection,
                replace(
                    resources, admission=replace(admission, scope=copy(admission.scope))
                ),
                **auth,
            )
        with pytest.raises(ValueError, match="index"):
            project_b4_guards(
                projection, replace(resources, index=replace(resources.index)), **auth
            )
        cloned = replace(resources.result)
        refs = tuple(
            s6.TraversalEventRefV1(cloned, i) for i in range(len(cloned.steps))
        )
        with pytest.raises(ValueError, match="reference"):
            LiveTrace(resources.result, refs)
        changed = replace(projection, live_trace=LiveTrace(cloned, refs))
        with pytest.raises(ValueError, match="original"):
            project_b4_guards(changed, resources, **auth)
        with pytest.raises(s6.AdmissionError, match="result"):
            project_b4_guards(changed, replace(resources, result=cloned), **auth)
        assert len(project_b4_guards(projection, resources, **auth)[1]) == 3


@pytest.mark.parametrize(
    "expired", ["handle", "index", "result", "scope", "receipt", "authority"]
)
def test_expired_resources_rejected_at_projection(graph, expired):
    with issued(graph) as args:
        p, r = nt.execute_common_traversal_and_project(
            **options(args, fid(graph, "app.py"))
        )
        scope, handle = r.admission.scope, r.admission.handle
        auth = {
            "produced": args["produced"],
            "expected_binding": args["expected_binding"],
        }
        releases = {
            "handle": lambda: s6.invalidate_admission_v1(scope, handle),
            "scope": lambda: s6.close_admission_scope_v1(r.authority, scope),
            "index": lambda: release_adjacency_index_v1(scope, handle, r.index),
            "result": lambda: s6.release_traversal_result_v1(scope, handle, r.result),
            "receipt": lambda: s6.release_producer_run_v1(
                r.authority, auth["produced"]
            ),
            "authority": lambda: s6.close_admission_authority_v1(r.authority),
        }
        releases[expired]()
        with pytest.raises(s6.AdmissionError):
            project_b4_guards(p, r, **auth)
        # The issued fixture closes the owner and remaining dependencies on exit.
        if expired == "receipt":
            assert (
                s6.lookup_issued_admission_v1(scope, handle).binding
                == auth["expected_binding"]
            )
        elif expired != "authority":
            assert s6.get_producer_output_v1(r.authority, auth["produced"]) is graph


def test_equal_artifact_foreign_owner_and_revision(graph):
    seed = fid(graph, "app.py")
    with (
        live(graph, seed) as (p, r, auth),
        live(graph, seed) as (other, foreign, other_auth),
    ):
        assert other_auth["expected_binding"] == auth["expected_binding"]
        with pytest.raises(s6.AdmissionError, match="another authority"):
            project_b4_guards(p, replace(r, authority=foreign.authority), **other_auth)
        with pytest.raises(s6.AdmissionError, match="receipt"):
            project_b4_guards(p, r, **other_auth)
        with pytest.raises(ValueError, match="original"):
            project_b4_guards(other, r, **auth)
        binding = auth["expected_binding"]
        for wrong in (
            replace(binding, revision=replace(binding.revision, commit="b" * 40)),
            replace(binding, fingerprint="0" * 64),
        ):
            with pytest.raises(ValueError, match="binding"):
                project_b4_guards(
                    p, r, produced=auth["produced"], expected_binding=wrong
                )


def test_occurrence_endpoint_site_and_common_substitution(graph):
    with live(graph, fid(graph, "app.py")) as (p, r, auth):
        excluded, first, second, last = p.event_records
        assert first.outcome == "discovered" and second.outcome == "already_discovered"
        for changed in (
            replace(first, identity=second.identity),
            replace(first, native_target_id=SYM_1, walked_destination_id=SYM_1),
            replace(first, physical_site=second.physical_site),
        ):
            with pytest.raises(ValueError, match="choice|site"):
                project_b4_guards(
                    replace(p, event_records=(excluded, changed, second, last)),
                    r,
                    **auth,
                )
        base = p.common_input.events[1]
        site, definition = base.requests
        replaced = replace(base, requests=(site, replace(definition, symbol_id=SYM_1)))
        common = replace(
            p.common_input,
            events=(p.common_input.events[0], replaced, *p.common_input.events[2:]),
        )
        with pytest.raises(ValueError, match="requests"):
            project_b4_guards(replace(p, common_input=common), r, **auth)
        swapped = replace(p.live_trace.refs[1], step_ordinal=2)
        with pytest.raises(ValueError, match="reference"):
            replace(
                p.live_trace,
                refs=(p.live_trace.refs[0], swapped, *p.live_trace.refs[2:]),
            )


def test_reverse_candidate_cannot_be_renumbered():
    g = build(
        producers(
            [("one/app.py", "import app\n"), ("two/app.py", "")],
            config=configuration(roots=("one", "two")),
        )
    )
    policy = TraversalPolicyV1("reverse", (RelationKind.IMPORTS,), "explore_candidates")
    with live(g, fid(g, "two/app.py"), policy=policy) as (p, r, auth):
        opening, candidate = p.event_records
        assert candidate.candidate_ordinal == 1
        forged = replace(
            p, event_records=(opening, replace(candidate, candidate_ordinal=0))
        )
        with pytest.raises(ValueError, match="choice"):
            project_b4_guards(forged, r, **auth)
        assert [d.event for d in project_b4_guards(p, r, **auth)[1]] == [0, 1]


@pytest.mark.parametrize("fault", ["condition", "transition"])
def test_contradictory_execution_evidence(graph, monkeypatch, fault):
    with live(graph, fid(graph, "app.py")) as (p, r, auth):
        original = s6.get_traversal_event_evidence_v1

        def corrupt(*args, **kwargs):
            full = original(*args, **kwargs)
            if full.event.step_ordinal != 2:
                return full
            context = full.occurrence.context
            outer, inner = context.execution_guards
            if fault == "transition":
                outer = replace(
                    outer,
                    transition=replace(
                        outer.transition, next_condition=(outer.condition[0], 99)
                    ),
                )
            else:
                inner = replace(inner, condition=(inner.condition[0], 99))
            chain = (outer, inner)
            changed = replace(context, lexical_guards=chain, execution_guards=chain)
            return replace(full, occurrence=replace(full.occurrence, context=changed))

        monkeypatch.setattr(s6, "get_traversal_event_evidence_v1", corrupt)
        message = "Elif transition" if fault == "transition" else "matching condition"
        with pytest.raises(ValueError, match=message):
            project_b4_guards(p, r, **auth)


def test_one_truncated_trace_feeds_both_selectors(graph, monkeypatch):
    expand = Mock(wraps=nt.expand_neighborhood_v1)
    monkeypatch.setattr(nt, "expand_neighborhood_v1", expand)
    app = fid(graph, "app.py")
    chunks = (
        chunk(app, "    send()\n", 3, 3),
        chunk(app, "if ready:\n", 2, 2),
        chunk(fid(graph, "lib.py"), "def send(): pass\n"),
    )
    with live(graph, app, chunks=chunks, budget=TraversalBudgetV1(1, 8, 32, 2, 1)) as (
        p,
        r,
        auth,
    ):
        guards, details = project_b4_guards(p, r, **auth)
        assert (r.result.termination, r.result.stopped_by) == (
            "resource_limit",
            ("max_retained_steps",),
        )
        assert r.result.counters.retained_steps == 2
        assert [(e.event, e.outcome) for e in p.event_records] == [
            (0, "kind_excluded"),
            (1, "discovered"),
        ]
        assert [d.event for d in details] == [1]
        assert [ref.step_ordinal for ref in p.live_trace.refs] == [0, 1]
    left, right = select_matched_chunks(p.common_input, guards, selection_budget=2)
    expand.assert_called_once()
    assert [row.window.chunk_id for row in left.ranked] == [
        chunks[0].chunk_id,
        chunks[2].chunk_id,
    ]
    assert [row.window.chunk_id for row in right.ranked] == [
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    ]
    assert left.diagnostics.events == right.diagnostics.events == p.common_input.events
    assert [link.status for link in right.diagnostics.links] == [
        "selected",
        "selected",
        "selection_budget_excluded",
    ]
    assert left.diagnostics.links[1].request is right.diagnostics.links[2].request


@pytest.mark.parametrize("failure", ["corpus", "admission", "index", "result", "seeds"])
def test_native_failures_never_use_legacy_and_allow_retry(graph, monkeypatch, failure):
    legacy_calls = []

    def forbidden(*args, **kwargs):
        legacy_calls.append("fallback")
        pytest.fail("Native failure entered legacy retrieval")

    for cls, name in (
        (GraphRetriever, "search"),
        (ExactVectorIndex, "search"),
        (BM25Index, "search"),
        (BM25Index, "hybrid_search"),
        (Reranker, "rerank"),
    ):
        monkeypatch.setattr(cls, name, forbidden)
    seed = fid(graph, "app.py")
    limits = s6.AdmissionScopeLimitsV1
    changes, reason = {
        "corpus": ({"chunks": (chunk(seed, "wrong"),)}, "text differs"),
        "admission": ({"scope_limits": limits(max_admissions=0)}, "Admission capacity"),
        "index": ({"index_limits": IndexLimitsV1(max_nodes=0)}, "index limit"),
        "result": ({"scope_limits": limits(max_results=0)}, "result capacity"),
        "seeds": ({"seeds": (seed, seed, seed)}, "max_seeds"),
    }[failure]
    with issued(graph) as args:
        opts = options(args, seed)
        with pytest.raises(ValueError, match=reason):
            nt.execute_common_traversal_and_project(**(opts | changes))
        p, r = nt.execute_common_traversal_and_project(**opts)
        try:
            with pytest.raises(ValueError, match="binding"):
                project_b4_guards(
                    p,
                    r,
                    produced=args["produced"],
                    expected_binding=replace(r.result.binding, fingerprint="0" * 64),
                )
            with pytest.raises(ValueError, match="budget"):
                select_b3_chunks(p.common_input, selection_budget=False)
            assert len(p.event_records) == 4
        finally:
            nt.cleanup_m3_resources(r)
        assert s6.get_producer_output_v1(args["authority"], args["produced"]) is graph
    assert legacy_calls == []


def test_primary_interruption_survives_three_secondary_failures(graph, monkeypatch):
    primary = KeyboardInterrupt("stop projection")
    calls = []

    def instrument(patch, name, label):
        release = getattr(nt, name)

        def observed(*args):
            calls.append(label)
            release(*args)
            raise RuntimeError(label)

        patch.setattr(nt, name, observed)

    with issued(graph) as args:
        opts = options(args, fid(graph, "app.py"))
        with monkeypatch.context() as patch:
            patch.setattr(nt, "get_traversal_event_site_v1", Mock(side_effect=primary))
            instrument(patch, "release_traversal_result_v1", "result")
            instrument(patch, "release_adjacency_index_v1", "index")
            instrument(patch, "cleanup_m2_resources", "scope")
            with pytest.raises(KeyboardInterrupt) as caught:
                nt.execute_common_traversal_and_project(**opts)
        assert caught.value is primary
        assert calls == ["result", "index", "scope"]
        assert primary.__notes__ == [
            "result release also failed: RuntimeError('result')",
            "index release also failed: RuntimeError('index')",
            "scope close also failed: RuntimeError('scope')",
        ]
        p, r = nt.execute_common_traversal_and_project(**opts)
        nt.cleanup_m3_resources(r)
        assert p.live_trace.result is r.result
        assert s6.get_producer_output_v1(r.authority, args["produced"]) is graph


def test_legacy_guarded_pipeline_independent_of_native(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Legacy retrieval entered the native pipeline")

    monkeypatch.setattr(nt, "execute_common_traversal_and_project", forbidden)
    monkeypatch.setattr(s6, "get_traversal_event_evidence_v1", forbidden)
    data, hybrid, graph = guarded_handoff()
    (step,) = graph.steps
    assert [c.expression for c in step.relationship.conditions] == ["ready", "approved"]
    assert step.seed in hybrid.fused
    outcome = Reranker(PIN, **data).rerank(
        QUERY, FakeScorer(), hybrid=hybrid, graph=graph
    )
    best = outcome.results[0]
    assert best.chunk_id == step.spans[data["chunks"][-1].location]
    assert (
        data["chunks"][-1].text
        == "    if ready:\n        if approved:\n            send_invoice()\n"
    )
    assert best.rank == 1 and best.raw_score == 5


def test_legacy_vector_round_trip():
    corpus = corpus_for()
    encoder = ControlledEncoder()
    index = ExactVectorIndex(
        REVISION, encoder.spec, encoder.encode_chunks(corpus["chunks"]), **corpus
    )
    restored = ExactVectorIndex.from_json(
        index.to_json(), REVISION, encoder.spec, **corpus
    )
    hits = restored.search(QUESTION, encoder, top_k=5)
    assert [h.raw_score for h in hits] == pytest.approx([1, 1, 0.6, 0, -1])
    assert ranking(hits) == ranking(index.search(QUESTION, encoder, top_k=5))


def test_zero_step_trace_still_requires_issued_result(graph):
    with live(graph, fid(graph, "app.py"), budget=TraversalBudgetV1(0, 2, 2, 2, 1)) as (
        p,
        r,
        auth,
    ):
        assert p.live_trace.refs == ()
        assert project_b4_guards(p, r, **auth) == (GuardInput(()), ())
        copied = replace(r.result)
        substituted = replace(p, live_trace=LiveTrace(copied, ()))
        with pytest.raises(s6.AdmissionError, match="result"):
            project_b4_guards(substituted, replace(r, result=copied), **auth)
        with pytest.raises(TypeError, match="projection and resources"):
            project_b4_guards(p.common_input, r, **auth)
        with pytest.raises(TypeError, match="projection and resources"):
            project_b4_guards(p, r.admission, **auth)


def test_replay_failure_then_verified_guard_provenance(graph):
    alternate = build(
        producers([("app.py", "send()\n"), ("lib.py", "def send(): pass\n")])
    )
    with issued(graph) as args:
        opts = options(args, fid(graph, "app.py"))
        with pytest.raises(
            ValueError, match="differs from independently rebuilt canonical content"
        ):
            nt.execute_common_traversal_and_project(
                **(opts | {"candidate": replay(alternate)})
            )
        p, r = nt.execute_common_traversal_and_project(
            **(opts | {"candidate": replay(graph)})
        )
        try:
            info = s6.lookup_issued_admission_v1(r.admission.scope, r.admission.handle)
            assert info.basis == "independent_replay"
            guards, details = project_b4_guards(
                p,
                r,
                produced=args["produced"],
                expected_binding=args["expected_binding"],
            )
            assert [g.state for g in guards.events] == [
                "excluded",
                "known",
                "known",
                "known",
            ]
            assert [d.call_source.span.start_line for d in details] == [3, 5, 7]
            assert [d.callee.text for d in details] == ["send"] * 3
            outer, inner = details[-1].guards
            assert (outer.header.text, outer.transition.header.text) == (
                "if ready:",
                "elif fallback:",
            )
            assert (inner.header.text, inner.transition.header.text) == (
                "elif fallback:",
                "else:",
            )
            assert outer.transition.next_condition == inner.condition
        finally:
            nt.cleanup_m3_resources(r)
        with pytest.raises(s6.AdmissionError):
            s6.lookup_issued_admission_v1(r.admission.scope, r.admission.handle)
        assert s6.get_producer_output_v1(args["authority"], args["produced"]) is graph


def test_unsupported_scope_never_supplies_lexical_guard_to_selector():
    g = build(
        producers(
            [("app.py", "outside()\nif ready:\n    job=lambda: hidden()\n    send()\n")]
        )
    )
    with live(g, fid(g, "app.py")) as (p, r, auth):
        guards, details = project_b4_guards(p, r, **auth)
    assert [d.execution_state for d in details] == ["known_empty", "unknown", "known"]
    assert details[1].verification_limitations == ("anonymous_scope",)
    assert details[1].guards == ()
    left, right = select_matched_chunks(p.common_input, guards, selection_budget=0)
    assert [link.request.event for link in left.diagnostics.links] == [0, 1, 2]
    assert [
        (link.request.event, link.request.role) for link in right.diagnostics.links
    ] == [(0, "site"), (1, "site"), (2, "site"), (2, "condition_header")]
    assert [link.status for link in right.diagnostics.links] == ["missing_cover"] * 4


def test_legacy_imports_and_chunking_in_fresh_interpreter():
    # The parent process has already imported the native stack during collection.
    script = r"""
import sys
from src.retrieval import graph_search, hybrid, rerank, vector_search
from src.retrieval.chunking import chunk_file
from tests.retrieval.test_chunking import pinned_file

rows = chunk_file(pinned_file(3), "one\r\ntwo\rthree\n", chunk_size=2, overlap=1)
print([(c.location.start_line, c.location.end_line, c.text) for c in rows])
print(sorted(m for m in sys.modules if m.startswith("src.retrieval.native_")))
"""
    process = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    assert process.stdout.splitlines() == [
        repr([(1, 2, "one\r\ntwo\r"), (2, 3, "two\rthree\n")]),
        "[]",
    ]
