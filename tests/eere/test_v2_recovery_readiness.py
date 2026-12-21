"""Native V2 source readiness uses actual independent judgments."""

from dataclasses import replace
from uuid import uuid4

import pytest

from src.eere._offline_recovery_readiness import _plan_offline_read
from src.eere.replay_v2 import AdmissionError
from src.eere.verification_v2 import DecisionV2, ReasonCodeV2
from src.schemas.recovery import ObligationKind, RecoveryAction
from src.schemas.repository import read_source_span
from tests.eere import test_call_target_v2 as calls
from tests.eere import test_guard_verification_v2 as guards
from tests.eere.test_native_answer_readiness import _target

call_history = calls.history
guard_history = guards.history


def _plan(case, verifier, **changes):
    options = {
        "query": case.query,
        "answer": case.answer,
        "obligation": case.obligation,
        "assertion": case.prop,
        "graph": case.handle,
        "evidence": case.evidence,
        "remaining_global_attempts": 3,
        "max_attempts_per_obligation": 3,
    }
    return _plan_offline_read(verifier, **(options | changes))


@pytest.fixture
def guard_gap(guard_history):
    case = guards.build_case(guard_history, 3, "inner_else", (7,))
    return case, guards.registered(case)[2]


def test_guard_gap_proposes_only_the_next_pinned_source_location(guard_gap):
    case, verifier = guard_gap
    ready = _plan(case, verifier)
    assert ready.reason == "source_read_eligible"
    assert ready.judgment.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING
    assert ready.judgment.occurrence_id == case.identity
    assert ready.scope.answer.answer_id == case.answer.answer_id
    assert ready.scope.answer.revision == case.query.revision
    assert ready.scope.obligation_id == case.obligation.obligation_id
    assert ready.scope.artifact.fingerprint == case.artifact.fingerprint
    assert ready.source_read.required_spans == ready.judgment.missing_spans[:1]
    assert (
        read_source_span(
            ready.source_read.location.to_shared(),
            case.query.revision,
            files={row.file_id: row.to_shared() for row in case.artifact.content.files},
            source_texts=case.artifact.content.source_texts,
        )
        == "if ready:\r\n"
    )
    assert list(case.answer.claims[0].evidence_ids) == list(case.evidence)


def test_distinct_follow_on_read_is_eligible_but_duplicates_do_not_retry(guard_gap):
    case, verifier = guard_gap
    attempted = ()
    for line in (2, 4, 6):
        row = _plan(case, verifier, attempted=attempted, max_attempts_per_obligation=4)
        assert row.source_read.location.start_line == line
        attempted += (row.source_read,)
    blocked = _plan(case, verifier, attempted=attempted, max_attempts_per_obligation=4)
    assert blocked.reason == "target_already_attempted"
    assert blocked.source_read is None
    with pytest.raises(ValueError, match="duplicate"):
        _plan(case, verifier, attempted=(attempted[0], attempted[0]))


@pytest.mark.parametrize("limit", ["global", "obligation", "exhausted"])
def test_zero_and_exhausted_budgets_prevent_new_targets(guard_gap, limit):
    case, verifier = guard_gap
    first = _plan(case, verifier).source_read
    result = _plan(
        case,
        verifier,
        **{
            "global": {"remaining_global_attempts": 0},
            "obligation": {"max_attempts_per_obligation": 0},
            "exhausted": {"attempted": (first,), "max_attempts_per_obligation": 1},
        }[limit],
    )
    assert result.reason == "budget_exhausted" and result.source_read is None


@pytest.mark.parametrize(
    "action", [RecoveryAction.FOLLOW_GRAPH, RecoveryAction.SEARCH_CHUNKS]
)
def test_native_dispatch_remains_blocked_with_verified_gap(guard_gap, action):
    case, verifier = guard_gap
    result = _plan(case, verifier, requested_action=action)
    assert result.reason == "native_dispatch_unavailable"
    assert result.source_read is None
    assert result.judgment.missing_spans


@pytest.mark.parametrize("kind", ["satisfied", "mismatch"])
def test_satisfied_or_semantically_wrong_claims_do_not_generate_reads(
    guard_history, kind
):
    case = guards.build_case(guard_history, 3, "inner_else", (7, 6, 4, 2))
    if kind == "mismatch":
        guards.change(case, expected_guards=case.prop.expected_guards[::-1])
    result = _plan(case, guards.registered(case)[2])
    assert result.source_read is None
    assert (result.reason, result.judgment.decision) == (
        ("already_supported", DecisionV2.SUPPORTED)
        if kind == "satisfied"
        else ("semantic_mismatch", DecisionV2.MISMATCH)
    )


def test_alternatives_preserve_original_candidate_order_without_suggesting_a_read(
    call_history,
):
    revision = call_history[3]
    targets = {calls.symbol(revision, "app.py", line, "choose") for line in (9, 11)}
    case = calls.target_case(
        call_history,
        ordinal=5,
        source="choose()",
        selector="choose",
        coords=(12, 0, 12, 8),
        target=next(iter(targets)),
        name="choose",
    )
    result = _plan(case, calls.registered(case)[2])
    native = next(
        row for row in case.artifact.content.records if row.identity == case.identity
    )
    assert {target for _, target in result.original_candidates} == targets
    assert result.original_candidates == tuple(
        enumerate(native.native_resolution.candidate_ids)
    )
    assert result.reason == "no_source_gap"
    assert (
        result.judgment.decision is DecisionV2.AMBIGUOUS and result.source_read is None
    )


def test_runtime_obligation_reports_unavailable_without_a_static_verdict(call_history):
    case = _target(call_history, None)
    _, _, verifier = calls.provision(case.auth)
    runtime = case.obligation.model_copy(
        update={"kind": ObligationKind.RUNTIME_OBSERVATION}
    )
    result = _plan(
        case,
        verifier,
        obligation=runtime,
        assertion=None,
        requested_action=RecoveryAction.CHECK_RUN_RECORD,
    )
    assert result.reason == "runtime_unavailable"
    assert result.judgment is result.source_read is None
    with pytest.raises(ValueError, match="static assertion"):
        _plan(case, verifier, obligation=runtime)


@pytest.mark.parametrize(
    "field",
    ["verifier", "action", "budget", "scope", "admission", "proposition", "revision"],
)
def test_untrusted_planning_inputs_fail_closed(guard_gap, field):
    case, verifier = guard_gap
    if field == "verifier":
        with pytest.raises(TypeError, match="trusted V2"):
            _plan(case, object())
    elif field == "action":
        with pytest.raises(TypeError, match="recovery action"):
            _plan(case, verifier, requested_action="read_source")
    elif field == "budget":
        with pytest.raises(ValueError, match="nonnegative integers"):
            _plan(case, verifier, max_attempts_per_obligation=True)
    elif field == "scope":
        first = _plan(case, verifier).source_read
        other = first.scope.answer.model_copy(update={"answer_id": uuid4()})
        foreign = replace(first, scope=replace(first.scope, answer=other))
        with pytest.raises(ValueError, match="exact recovery scope"):
            _plan(case, verifier, attempted=(foreign,))
    elif field == "admission":
        with pytest.raises(AdmissionError, match="No live"):
            _plan(case, verifier, graph=case.twin)
    elif field == "revision":
        with pytest.raises(ValueError, match="revision differs"):
            _plan(
                case,
                verifier,
                query=case.query.model_copy(update={"revision": case.newer}),
            )
    else:
        with pytest.raises(TypeError, match="GuardPropositionV2"):
            _plan(case, verifier, assertion=None)
