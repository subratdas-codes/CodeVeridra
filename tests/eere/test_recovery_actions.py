"""K4 recovery using pinned synthetic source and the real K1–K3 pipeline."""

import json
from dataclasses import replace
from uuid import UUID

import pytest

from src.eere.diagnosis import SuppliedHistory, diagnose_review
from src.eere.diagnostic_types import (
    AvailabilityFact,
    AvailabilityObservation,
    AvailabilityProvenance,
    DiagnosticReason,
    ObservationReference,
    RuntimeResource,
    Scope,
)
from src.eere.obligations import generate_obligations
from src.eere.recovery import (
    FollowGraphBatch,
    RecoveryContext,
    RunRecordBatch,
    RunRecordPlan,
    SearchChunksBatch,
    plan_check_run_record,
    plan_follow_graph,
    plan_read_source,
    plan_search_chunks,
    recover_check_run_record,
    recover_follow_graph,
    recover_read_source,
    recover_search_chunks,
)
from src.eere.review import ObligationBatch, ReviewState, review_answer
from src.schemas.evidence import evidence_id_for
from src.schemas.graph import Resolution
from src.schemas.recovery import (
    EvidenceStatus,
    ObligationKind,
    RecoveryAction,
    validate_recovery_result,
)
from src.schemas.repository import read_source_span
from src.schemas.retrieval import CodeChunk, RetrievalResult, chunk_id_for
from tests.eere import test_review as reviewed
from tests.eere.test_diagnosis import diagnostic_args, review_fixture
from tests.eere.test_guards import case
from tests.eere.test_symbol_verification import Fixture, call_case


def context_from(data):
    review = review_answer(**data)
    diagnosis = diagnose_review(review, **diagnostic_args(data))
    return RecoveryContext(
        review=review,
        diagnosis=diagnosis,
        **{
            key: data[key]
            for key in (
                "query",
                "answer",
                "evidence",
                "files",
                "source_texts",
                "nodes",
                "symbols",
                "relationships",
            )
        },
    )


def billing_context(*, incorrect=False, ambiguous=False, transition=False):
    expected = ((2, 2, "ready", True), (3, 3, "approved", True))
    text = reviewed.shared.BILLING
    if transition:
        text = "if ready:\n    pass\nelse:\n    send()"
        expected = ((1, 1, "ready", False),)
    prepared = case(
        text=text,
        expected=expected,
        line=4,
        cited=[(2, 3)] if incorrect else [(1, 2), (4, 4)] if transition else [(4, 4)],
        owner=None if transition else ("charge", 1, 4),
    )
    fixture, _, data = prepared
    if incorrect:
        (prop,) = data["associations"]
        data["associations"] = [replace(prop, conditions=prop.conditions[::-1])]
    if ambiguous:
        fixture.edges.append(fixture.edges[0])
    return context_from(review_fixture(prepared))


def definition_context(*, irrelevant=False, missing_text=False):
    fixture = Fixture()
    target = fixture.symbol("send", 17, 17)
    fixture.edge("defines", fixture.file.file_id, fixture.loc(17), "send", target)
    data, other = fixture.handoff(
        definition=True,
        owner=fixture.file.file_id,
        target=target,
        site=fixture.loc(12 if irrelevant else 17),
        cited=[],
    )
    args = review_fixture((fixture, other, data))
    if missing_text:
        args["source_texts"] = {}
    return context_from(args)


def retrieve(context, **kwargs):
    obligation = context.review.obligations[0].obligation
    return recover_read_source(
        context,
        obligation.obligation_id,
        max_recovery_attempts=kwargs.pop("budget", 1),
        **kwargs,
    )


def test_billing_precise_read_and_candidate_lineage():
    context = billing_context()
    original = context.answer.model_dump()
    calls = []

    def reader(location, revision, **kwargs):
        calls.append(location)
        return read_source_span(location, revision, **kwargs)

    guard, runtime = generate_obligations(
        context.query, files=context.files, draft=context.answer
    )
    plan = plan_read_source(context, guard.obligation_id)
    assert plan.location.start_line == 2 and plan.location.end_line == 4
    assert json.loads(plan.target) == [
        context.query.revision.repo_id,
        context.query.revision.commit,
        plan.file.file_id,
        plan.file.path,
        2,
        4,
    ]
    assert plan == plan_read_source(context, guard.obligation_id)
    outcome = retrieve(context, reader=reader)
    assert calls == [plan.location]
    assert outcome.plan == plan
    assert outcome.candidate.evidence_id == evidence_id_for(plan.location)
    result = outcome.result
    assert result.status is EvidenceStatus.SATISFIED
    assert result.supporting_evidence_ids == [
        *context.answer.claims[0].evidence_ids,
        outcome.candidate.evidence_id,
    ]
    (attempt,) = result.attempts
    assert (attempt.attempt_no, attempt.action, attempt.target) == (
        1,
        RecoveryAction.READ_SOURCE,
        plan.target,
    )
    assert attempt.found_evidence_ids == [outcome.candidate.evidence_id]
    assert context.answer.model_dump() == original
    assert outcome.candidate_answer.answer_id != context.answer.answer_id
    assert outcome.candidate_review.previous_answer_id == context.answer.answer_id
    assert outcome.candidate_answer.claims[0].evidence_ids == [
        *context.answer.claims[0].evidence_ids,
        outcome.candidate.evidence_id,
    ]
    assert retrieve(context).candidate_answer == outcome.candidate_answer
    validate_recovery_result(
        result,
        guard,
        context.query,
        max_recovery_attempts=1,
        evidence=context.evidence | {outcome.candidate.evidence_id: outcome.candidate},
        files=context.files,
        source_texts=context.source_texts,
    )
    deferred = recover_read_source(
        context, runtime.obligation_id, max_recovery_attempts=1, reader=reader
    )
    assert deferred.result.status is EvidenceStatus.MISSING
    assert deferred.plan is None and deferred.result.attempts == []
    assert calls == [plan.location]


@pytest.mark.parametrize("irrelevant", [False, True])
def test_definition_candidate_found_vs_supported(irrelevant):
    context = definition_context(irrelevant=irrelevant)
    outcome = retrieve(context)
    expected_line = 12 if irrelevant else 17
    assert (outcome.plan.location.start_line, outcome.plan.location.end_line) == (
        expected_line,
        expected_line,
    )
    assert outcome.result.attempts[0].found_evidence_ids == [
        outcome.candidate.evidence_id
    ]
    if irrelevant:
        assert outcome.result.status is EvidenceStatus.MISSING
        assert not outcome.result.supporting_evidence_ids
        assert (
            outcome.candidate_review.summary.rows[0].leaf.diagnostics[0].reason
            is DiagnosticReason.MISSING_DEFINITION
        )
    else:
        assert outcome.result.status is EvidenceStatus.SATISFIED
        assert outcome.result.supporting_evidence_ids == [outcome.candidate.evidence_id]


def test_read_completes_citations_but_preserves_incorrect_guard_order():
    context = billing_context(incorrect=True)
    outcome = retrieve(context)
    assert outcome.plan.location.start_line == outcome.plan.location.end_line == 4
    assert outcome.result.attempts[0].found_evidence_ids == [
        outcome.candidate.evidence_id
    ]
    assert outcome.result.status is EvidenceStatus.MISSING
    assert not outcome.result.supporting_evidence_ids
    fact = outcome.candidate_review.summary.rows[0].leaf.diagnostics[0]
    assert fact.difference == "order_or_multiplicity"


def test_transition_line_is_included_even_outside_guard_header():
    outcome = retrieve(billing_context(transition=True))
    assert (outcome.plan.location.start_line, outcome.plan.location.end_line) == (3, 4)
    assert outcome.result.status is EvidenceStatus.SATISFIED


def test_valid_but_changed_graph_cannot_replay_original_findings():
    context = billing_context()
    changed = replace(context, relationships=())

    def unexpected(*args, **kwargs):
        pytest.fail("read before replay agreed with the original diagnosis")

    with pytest.raises(ValueError, match="diagnosis and source review disagree"):
        retrieve(changed, reader=unexpected)


def test_missing_defines_edge_is_not_a_source_citation_gap():
    fixture = Fixture()
    data, other = fixture.handoff(
        definition=True,
        owner=fixture.file.file_id,
        target=fixture.symbol("send", 17, 17),
        site=fixture.loc(17),
        cited=[fixture.loc(17)],
    )
    context = context_from(review_fixture((fixture, other, data)))
    obligation = context.review.obligations[0].obligation
    assert (
        context.diagnosis.findings[0].fact.reason
        is DiagnosticReason.MISSING_DEFINES_EDGE
    )
    assert plan_read_source(context, obligation.obligation_id) is None
    outcome = retrieve(context)
    assert outcome.result.status is EvidenceStatus.MISSING
    assert outcome.result.attempts == []


@pytest.mark.parametrize("mode", ["unlinked", "ambiguous", "runtime"])
def test_no_precise_target_never_calls_reader(mode):
    def unexpected(*args, **kwargs):
        pytest.fail("read without a precise target")

    if mode == "unlinked":
        data = review_fixture(case())
        data["propositions"] = []
        context = context_from(data)
    else:
        context = billing_context(ambiguous=mode == "ambiguous")
    obligation = context.review.obligations[-1 if mode == "runtime" else 0].obligation
    assert plan_read_source(context, obligation.obligation_id) is None
    outcome = recover_read_source(
        context, obligation.obligation_id, max_recovery_attempts=1, reader=unexpected
    )
    assert outcome.result.status is EvidenceStatus.MISSING
    assert outcome.result.attempts == []


@pytest.mark.parametrize(
    "mode", ["default_absent", "error", "incomplete", "wrong_content"]
)
def test_unreadable_candidate_records_one_attempt_and_stays_missing(mode):
    context = definition_context(missing_text=mode == "default_absent")

    def reader(location, revision, **kwargs):
        if mode == "error":
            raise OSError("synthetic reader error")
        return "" if mode == "incomplete" else "def fake(): pass\n"

    outcome = retrieve(
        context, **({} if mode == "default_absent" else {"reader": reader})
    )
    assert outcome.candidate is None and outcome.candidate_review is None
    assert outcome.result.status is EvidenceStatus.MISSING
    (attempt,) = outcome.result.attempts
    assert attempt.attempt_no == 1 and attempt.found_evidence_ids == []


def test_budget_and_replayed_history_advance_consecutively():
    context = billing_context()

    def unexpected(*args, **kwargs):
        pytest.fail("read despite exhausted budget")

    assert retrieve(context, budget=0, reader=unexpected).result.attempts == []
    prior = retrieve(context, reader=lambda *args, **kwargs: "")
    scope = Scope(
        query_id=context.query.query_id,
        revision=context.query.revision,
        answer_id=context.answer.answer_id,
    )
    history = SuppliedHistory(scope, (prior.result,))
    assert (
        retrieve(context, history=history, reader=unexpected).result.attempts
        == prior.result.attempts
    )
    after = retrieve(context, budget=2, history=history)
    assert after.result.attempts[:-1] == prior.result.attempts
    assert after.result.attempts[-1].attempt_no == 2
    assert after.result.status is EvidenceStatus.SATISFIED
    assert len(history.results[0].attempts) == 1
    with pytest.raises(ValueError, match="history belongs"):
        retrieve(
            context,
            budget=2,
            history=replace(
                history, scope=scope.model_copy(update={"answer_id": UUID(int=999)})
            ),
            reader=unexpected,
        )


@pytest.mark.parametrize(
    "damage",
    [
        "query",
        "revision",
        "answer",
        "file_id",
        "range",
        "forged_finding",
        "obligation",
        "budget",
    ],
)
def test_invalid_context_rejected_before_action(damage):
    context = billing_context()
    obligation_id = context.review.obligations[0].obligation.obligation_id
    budget = 1

    def unexpected(*args, **kwargs):
        pytest.fail("read from invalid handoff")

    if damage == "query":
        context = replace(
            context, query=context.query.model_copy(update={"query_id": UUID(int=999)})
        )
    elif damage == "revision":
        context = replace(
            context,
            query=context.query.model_copy(
                update={
                    "revision": context.query.revision.model_copy(
                        update={"commit": "f" * 40}
                    )
                }
            ),
        )
    elif damage == "answer":
        context = replace(
            context,
            answer=context.answer.model_copy(update={"answer_id": UUID(int=999)}),
        )
    elif damage in ("file_id", "range"):
        source = next(iter(context.files.values()))
        bad = source.model_copy(
            update={"file_id": "f" * 32} if damage == "file_id" else {"line_count": 1}
        )
        context = replace(context, files={source.file_id: bad})
    elif damage == "forged_finding":
        context = replace(
            context,
            diagnosis=replace(
                context.diagnosis, findings=context.diagnosis.findings[1:]
            ),
        )
    elif damage == "obligation":
        obligation_id = UUID(int=999)
    else:
        budget = -1
    with pytest.raises(ValueError):
        recover_read_source(
            context, obligation_id, max_recovery_attempts=budget, reader=unexpected
        )


@pytest.mark.parametrize("mode", ["multirow", "unassociated", "wrong_assertion"])
def test_read_audit_valid_open_review_without_actionable_span(mode):
    prepared = case(cited=[(4, 4)]) if mode != "wrong_assertion" else case()
    _, _, data = prepared
    if mode == "wrong_assertion":
        (prop,) = data["associations"]
        data["associations"] = [replace(prop, conditions=prop.conditions[::-1])]
    args = review_fixture(prepared)
    (slot,) = args["propositions"]
    if mode == "multirow":
        args["propositions"].append(slot.model_copy(update={"ordinal": 1}))
    elif mode == "unassociated":
        (link,) = slot.links
        args["propositions"] = [
            slot.model_copy(
                update={"links": (link.model_copy(update={"candidates": ()}),)}
            )
        ]
    context = context_from(args)

    def unexpected(*args, **kwargs):
        pytest.fail("reader received an unplanned action")

    outcome = retrieve(context, reader=unexpected)
    assert outcome.plan is None
    assert outcome.result.status is EvidenceStatus.MISSING
    assert outcome.result.attempts == []


def test_read_audit_rejects_history_with_unknown_found_evidence():
    context = billing_context()
    previous = retrieve(context, reader=lambda *a, **kw: "")
    (attempt,) = previous.result.attempts
    forged = previous.result.model_copy(
        update={
            "attempts": [attempt.model_copy(update={"found_evidence_ids": ["f" * 32]})],
        }
    )
    scope = Scope(
        query_id=context.query.query_id,
        revision=context.query.revision,
        answer_id=context.answer.answer_id,
    )

    def unexpected(*args, **kwargs):
        pytest.fail("reader ran despite invalid history")

    with pytest.raises(ValueError, match="unknown or misindexed evidence"):
        retrieve(
            context,
            budget=2,
            history=SuppliedHistory(scope, (forged,)),
            reader=unexpected,
        )


def follow_fixture(*, mode="unresolved", cross_file=False, conditional=False):
    fixture = Fixture()
    line = 10 if mode == "source_ambiguous" else 8
    owner = fixture.symbol("dispatch", 7, 15)
    target_file = (
        fixture.add_file("worker.py", "def send(): pass")
        if cross_file
        else fixture.file
    )
    target_line = 1 if cross_file else 17
    target = fixture.symbol("send", target_line, target_line, file=target_file)
    unrelated = fixture.symbol("other", 18, 18)
    site = fixture.loc(line)
    resolved = fixture.edge("calls", owner, site, "send", target=target)
    fixture.edges.clear()
    if mode == "uncertain":
        fixture.edge("calls", owner, site, "send", candidates=(unrelated, target))
    elif mode != "missing":
        first = fixture.edge(
            "calls", owner, site, "send", target=target if mode == "supported" else None
        )
        if mode == "edge_ambiguous":
            fixture.edges.append(first)
    data, other = fixture.handoff(
        definition=False,
        owner=owner,
        target=target,
        site=site,
        cited=[site],
    )
    args = review_fixture((fixture, other, data))
    if conditional:
        obligation = data["obligation"]
        second = obligation.model_copy(update={"obligation_id": UUID(int=909)})
        args["obligations"] = ObligationBatch(
            query_id=data["query"].query_id,
            revision=fixture.revision,
            obligations=(obligation, second),
        )
        (slot,) = args["propositions"]
        (link,) = slot.links
        (association,) = link.candidates
        args["propositions"] = [
            slot.model_copy(
                update={
                    "links": (
                        link.model_copy(update={"alternative_group": 0}),
                        reviewed.assoc(
                            replace(association, obligation_id=second.obligation_id),
                            alternative_group=0,
                        ),
                    ),
                }
            )
        ]
    return context_from(args), data["obligation"], resolved, unrelated


@pytest.mark.parametrize(
    "mode,cross_file", [("unresolved", False), ("missing", True), ("uncertain", True)]
)
def test_follow_resolved_producer_edge_reverifies_original_answer(mode, cross_file):
    context, obligation, resolved, _ = follow_fixture(mode=mode, cross_file=cross_file)
    original = context.answer.model_dump_json()
    graph = tuple(context.relationships)
    seen = []

    def follower(plan):
        seen.append(plan)
        return FollowGraphBatch(plan.scope, (resolved,))

    plan = plan_follow_graph(context, obligation.obligation_id)
    assert json.loads(plan.target) == [
        context.query.revision.repo_id,
        context.query.revision.commit,
        resolved.source_id,
        resolved.site.file_id,
        resolved.site.start_line,
        resolved.site.end_line,
        "send",
    ]
    assert resolved.target_id not in plan.target
    outcome = recover_follow_graph(
        context, obligation.obligation_id, max_recovery_attempts=1, follower=follower
    )
    assert seen == [plan]
    assert outcome.original_edges == graph and outcome.found_edges == (resolved,)
    assert outcome.result.status is EvidenceStatus.SATISFIED
    assert (
        outcome.result.supporting_evidence_ids == context.answer.claims[0].evidence_ids
    )
    (attempt,) = outcome.result.attempts
    assert (
        attempt.attempt_no,
        attempt.action,
        attempt.target,
        attempt.found_evidence_ids,
    ) == (1, RecoveryAction.FOLLOW_GRAPH, plan.target, [])
    assert outcome.candidate_review.answer_id == context.answer.answer_id
    assert (
        context.answer.model_dump_json() == original
        and tuple(context.relationships) == graph
    )
    replay = recover_follow_graph(
        context, obligation.obligation_id, max_recovery_attempts=1, follower=follower
    )
    assert replay == outcome and seen == [plan, plan]
    validate_recovery_result(
        outcome.result,
        obligation,
        context.query,
        max_recovery_attempts=1,
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "unresolved",
        "uncertain",
        "empty",
        "irrelevant",
        "duplicate_edges",
        "conditional",
        "error",
    ],
)
def test_open_graph_outcomes_and_edge_order(mode):
    context, obligation, resolved, unrelated = follow_fixture(
        mode="uncertain" if mode == "uncertain" else "unresolved",
        conditional=mode == "conditional",
    )
    returned = (resolved,)
    if mode == "empty":
        returned = ()
    elif mode == "irrelevant":
        returned = (resolved.model_copy(update={"target_id": unrelated}),)
    elif mode == "duplicate_edges":
        returned = (resolved, resolved, context.relationships[0])

    def follower(plan):
        if mode == "error":
            raise OSError("test graph response failure")
        return FollowGraphBatch(plan.scope, returned)

    outcome = recover_follow_graph(
        context,
        obligation.obligation_id,
        max_recovery_attempts=1,
        follower=None if mode in ("unresolved", "uncertain") else follower,
    )
    assert outcome.result.status is EvidenceStatus.MISSING
    assert outcome.result.supporting_evidence_ids == []
    assert outcome.result.attempts[0].found_evidence_ids == []
    if mode in ("unresolved", "uncertain"):
        assert outcome.found_edges == tuple(context.relationships)
        assert outcome.found_edges[0].resolution is (
            Resolution.UNRESOLVED if mode == "unresolved" else Resolution.UNCERTAIN
        )
        assert (
            outcome.found_edges[0].candidate_ids
            == context.relationships[0].candidate_ids
        )
    elif mode == "duplicate_edges":
        assert outcome.found_edges == returned
        assert (
            outcome.candidate_review.obligations[0].summary.state
            is ReviewState.AMBIGUOUS
        )
    elif mode == "conditional":
        assert outcome.candidate_review.summary.rows[0].leaf.supporting_ids
        assert (
            outcome.candidate_review.obligations[0].summary.state
            is ReviewState.AMBIGUOUS
        )
    elif mode == "irrelevant":
        assert (
            outcome.candidate_review.summary.rows[0].leaf.diagnostics[0].reason
            is DiagnosticReason.TARGET_MISMATCH
        )
    else:
        assert not outcome.found_edges and outcome.candidate_review is None


@pytest.mark.parametrize("mode", ["source_ambiguous", "edge_ambiguous", "supported"])
def test_known_ambiguity_or_support_does_not_follow(mode):
    context, obligation, _, _ = follow_fixture(mode=mode)

    def unexpected(plan):
        pytest.fail("followed a non-actionable call occurrence")

    assert plan_follow_graph(context, obligation.obligation_id) is None
    outcome = recover_follow_graph(
        context, obligation.obligation_id, max_recovery_attempts=1, follower=unexpected
    )
    assert outcome.plan is None and outcome.result.attempts == []


@pytest.mark.parametrize(
    "damage",
    ["revision", "query", "answer", "occurrence", "node", "tuple", "foreign_target"],
)
def test_rejects_invalid_graph_response_after_one_attempt(damage):
    context, obligation, resolved, _ = follow_fixture()

    def follower(plan):
        scope = plan.scope
        edge = resolved
        if damage == "revision":
            scope = scope.model_copy(
                update={
                    "revision": scope.revision.model_copy(update={"commit": "f" * 40})
                }
            )
        elif damage in ("query", "answer"):
            scope = scope.model_copy(update={damage + "_id": UUID(int=99)})
        elif damage == "occurrence":
            edge = edge.model_copy(update={"target_text": "different"})
        elif damage == "node":
            edge = edge.model_copy(update={"target_id": "f" * 32})
        elif damage == "foreign_target":
            edge = edge.model_copy(
                update={"site": edge.site.model_copy(update={"file_id": "f" * 32})}
            )
        return FollowGraphBatch(scope, [edge] if damage == "tuple" else (edge,))

    outcome = recover_follow_graph(
        context, obligation.obligation_id, max_recovery_attempts=1, follower=follower
    )
    assert outcome.result.status is EvidenceStatus.MISSING
    assert len(outcome.result.attempts) == 1 and outcome.found_edges == ()
    assert "invalid evidence" in outcome.result.reason


def test_graph_preflight_budget_and_history_never_follow_early():
    context, obligation, resolved, _ = follow_fixture()
    oid = obligation.obligation_id

    def unexpected(plan):
        pytest.fail("graph action ran before validation or beyond budget")

    first = recover_follow_graph(context, oid, max_recovery_attempts=1)
    scope = first.plan.scope
    history = SuppliedHistory(scope, (first.result,))
    for budget, old in [(0, None), (1, history)]:
        outcome = recover_follow_graph(
            context, oid, max_recovery_attempts=budget, history=old, follower=unexpected
        )
        assert outcome.result.attempts == (first.result.attempts if old else [])
    with pytest.raises(ValueError, match="history belongs"):
        recover_follow_graph(
            context,
            oid,
            max_recovery_attempts=2,
            history=replace(
                history, scope=scope.model_copy(update={"answer_id": UUID(int=999)})
            ),
            follower=unexpected,
        )
    for corrupted in (
        replace(
            context, query=context.query.model_copy(update={"query_id": UUID(int=99)})
        ),
        replace(
            context,
            query=context.query.model_copy(
                update={
                    "revision": context.query.revision.model_copy(
                        update={"commit": "f" * 40}
                    ),
                }
            ),
        ),
        replace(
            context,
            answer=context.answer.model_copy(update={"answer_id": UUID(int=99)}),
        ),
        replace(
            context,
            relationships=(resolved.model_copy(update={"target_id": "f" * 32}),),
        ),
        replace(context, relationships=(resolved,)),
    ):
        with pytest.raises(ValueError):
            recover_follow_graph(
                corrupted, oid, max_recovery_attempts=1, follower=unexpected
            )
    followup = recover_follow_graph(
        context,
        oid,
        max_recovery_attempts=2,
        history=history,
        follower=lambda plan: FollowGraphBatch(plan.scope, (resolved,)),
    )
    assert followup.result.attempts[:-1] == first.result.attempts
    assert followup.result.attempts[-1].attempt_no == 2
    assert followup.result.status is EvidenceStatus.SATISFIED


def test_follow_replaces_only_requested_occurrence_in_candidate_review(monkeypatch):
    from src.eere import recovery

    context, obligation, resolved, unrelated = follow_fixture()
    before = context.relationships[0]
    elsewhere = resolved.model_copy(
        update={
            "site": resolved.site.model_copy(update={"start_line": 9, "end_line": 9}),
            "target_text": "other",
            "target_id": unrelated,
        }
    )
    context = replace(context, relationships=(elsewhere, before))
    graph_inputs = []
    review = recovery.review_answer

    def observe(*args, relationships, **kwargs):
        graph_inputs.append(tuple(relationships))
        return review(*args, relationships=relationships, **kwargs)

    monkeypatch.setattr(recovery, "review_answer", observe)
    result = recover_follow_graph(
        context,
        obligation.obligation_id,
        max_recovery_attempts=1,
        follower=lambda plan: FollowGraphBatch(plan.scope, (resolved,)),
    )
    assert graph_inputs == [(elsewhere, before), (elsewhere, resolved)]
    assert result.result.status is EvidenceStatus.SATISFIED
    assert context.relationships == (elsewhere, before)


def test_follow_without_a_reviewed_association_does_not_run():
    data, other = call_case(Fixture(), resolution="unresolved")
    args = review_fixture((None, other, data))
    (slot,) = args["propositions"]
    (link,) = slot.links
    args["propositions"] = [
        slot.model_copy(update={"links": (link.model_copy(update={"candidates": ()}),)})
    ]
    context = context_from(args)
    oid = data["obligation"].obligation_id

    def unexpected(plan):
        pytest.fail("followed a call without a reviewed association")

    assert plan_follow_graph(context, oid) is None
    result = recover_follow_graph(
        context, oid, max_recovery_attempts=1, follower=unexpected
    )
    assert result.result.status is EvidenceStatus.MISSING
    assert result.result.attempts == []


def search_chunk(context, start, end, version="fixture-v1"):
    source = next(iter(context.files.values()))
    location = source_location(source.file_id, start, end)
    return CodeChunk(
        chunk_id=chunk_id_for(location, version),
        location=location,
        text=read_source_span(
            location,
            context.query.revision,
            files=context.files,
            source_texts=context.source_texts,
        ),
        chunker_version=version,
    )


def source_location(file_id, start, end):
    from src.schemas.repository import SourceLocation

    return SourceLocation(file_id=file_id, start_line=start, end_line=end)


def ranked(plan, chunk, *, run=1, rank=1, score=2.0):
    return RetrievalResult(
        query_id=plan.request.query_id,
        run_id=UUID(int=run),
        chunk_id=chunk.chunk_id,
        method="bm25",
        scorer="fixture",
        rank=rank,
        raw_score=score,
    )


def test_chunk_search_keeps_ranked_provenance_and_verifies_only_support():
    context = billing_context()
    obligation = context.review.obligations[0].obligation
    irrelevant = search_chunk(context, 6, 7)
    useful = search_chunk(context, 2, 4)
    same_span = search_chunk(context, 2, 4, version="fixture-v2")
    original = context.answer.model_dump()
    called = []

    def provider(plan):
        called.append(plan)
        return SearchChunksBatch(
            plan.scope,
            plan.request,
            (
                ranked(plan, irrelevant, rank=1, score=99.0),
                ranked(plan, useful, rank=2, score=3.0),
                ranked(plan, useful, run=2, score=1.0),
                ranked(plan, same_span, run=2, rank=2, score=0.5),
            ),
            {item.chunk_id: item for item in (useful, same_span, irrelevant)},
        )

    plan = plan_search_chunks(context, obligation.obligation_id, max_hits=4)
    assert plan == plan_search_chunks(context, obligation.obligation_id, max_hits=4)
    assert plan.request.query_id == context.query.query_id
    assert plan.request.revision == context.query.revision
    assert "send" in plan.request.text and "guard_evidence_missing" in plan.request.text
    outcome = recover_search_chunks(
        context,
        obligation.obligation_id,
        max_recovery_attempts=1,
        max_hits=4,
        provider=provider,
    )
    rerun = recover_search_chunks(
        context,
        obligation.obligation_id,
        max_recovery_attempts=1,
        max_hits=4,
        provider=provider,
    )
    assert called == [plan, plan]
    assert rerun == outcome and outcome.plan == plan
    assert [hit.chunk_id for hit in outcome.batch.results] == [
        irrelevant.chunk_id,
        useful.chunk_id,
        useful.chunk_id,
        same_span.chunk_id,
    ]
    assert [
        (hit.run_id.int, hit.rank, hit.raw_score) for hit in outcome.batch.results
    ] == [
        (1, 1, 99.0),
        (1, 2, 3.0),
        (2, 1, 1.0),
        (2, 2, 0.5),
    ]
    unrelated_id, useful_id = (item.evidence_id for item in outcome.candidates)
    assert outcome.result.status is EvidenceStatus.SATISFIED
    assert outcome.result.supporting_evidence_ids == [
        *context.answer.claims[0].evidence_ids,
        useful_id,
    ]
    (attempt,) = outcome.result.attempts
    assert (attempt.action, attempt.attempt_no, attempt.target) == (
        RecoveryAction.SEARCH_CHUNKS,
        1,
        plan.target,
    )
    assert attempt.found_evidence_ids == [unrelated_id, useful_id]
    assert context.answer.model_dump() == original
    assert outcome.candidate_answer.answer_id != context.answer.answer_id
    assert outcome.candidate_review.previous_answer_id == context.answer.answer_id
    validate_recovery_result(
        outcome.result,
        obligation,
        context.query,
        max_recovery_attempts=1,
        evidence=context.evidence
        | {item.evidence_id: item for item in outcome.candidates},
        files=context.files,
        source_texts=context.source_texts,
    )


@pytest.mark.parametrize("mode", ["empty", "irrelevant", "error"])
def test_chunk_search_open_results(mode):
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    chunk = search_chunk(context, 6, 7)

    def provider(plan):
        if mode == "error":
            raise OSError("fixture failure")
        if mode == "empty":
            return SearchChunksBatch(plan.scope, plan.request, (), {})
        return SearchChunksBatch(
            plan.scope, plan.request, (ranked(plan, chunk),), {chunk.chunk_id: chunk}
        )

    outcome = recover_search_chunks(
        context, oid, max_recovery_attempts=1, provider=provider
    )
    assert outcome.result.status is EvidenceStatus.MISSING
    assert outcome.result.supporting_evidence_ids == []
    assert len(outcome.result.attempts) == 1
    assert outcome.result.attempts[0].found_evidence_ids == (
        [evidence_id_for(chunk.location)] if mode == "irrelevant" else []
    )


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate_chunk_in_run",
        "duplicate_rank",
        "stale_answer",
        "stale_request",
        "cross_revision",
        "foreign_file",
        "wrong_identity",
        "wrong_source",
        "wrong_location",
        "wrong_query",
        "unknown_chunk",
        "extra_chunk",
        "misindexed_chunk",
        "invalid_score",
        "invalid_model",
        "invalid_batch",
        "unordered_batch",
        "too_many",
    ],
)
def test_chunk_search_rejects_invalid_batches_atomically(damage):
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    valid = search_chunk(context, 2, 4)
    other = search_chunk(context, 6, 7)

    def provider(plan):
        result = ranked(plan, valid)
        chunks = {valid.chunk_id: valid}
        scope, request = plan.scope, plan.request
        results = (result,)
        if damage == "duplicate_chunk_in_run":
            results += (ranked(plan, valid, rank=2),)
        elif damage == "duplicate_rank":
            results += (ranked(plan, other),)
            chunks[other.chunk_id] = other
        elif damage == "too_many":
            results = tuple(ranked(plan, valid, run=run) for run in range(4))
        elif damage == "stale_answer":
            scope = scope.model_copy(update={"answer_id": UUID(int=88)})
        elif damage == "stale_request":
            request = request.model_copy(update={"text": "stale terms"})
        elif damage == "cross_revision":
            scope = scope.model_copy(
                update={
                    "revision": scope.revision.model_copy(update={"commit": "2" * 40})
                }
            )
        elif damage == "foreign_file":
            foreign = context.query.revision.model_copy(update={"commit": "2" * 40})
            location = source_location(foreign.file_id_for("billing.py"), 2, 4)
            chunk = CodeChunk(
                chunk_id=chunk_id_for(location, valid.chunker_version),
                location=location,
                text=valid.text,
                chunker_version=valid.chunker_version,
            )
            chunks = {chunk.chunk_id: chunk}
            results = (ranked(plan, chunk),)
        elif damage == "wrong_identity":
            chunks[valid.chunk_id] = valid.model_copy(
                update={"chunker_version": "other-version"}
            )
        elif damage == "wrong_source":
            chunks[valid.chunk_id] = valid.model_copy(update={"text": valid.text + "X"})
        elif damage == "wrong_location":
            location = source_location(valid.location.file_id, 2, 100)
            chunk = CodeChunk(
                chunk_id=chunk_id_for(location, valid.chunker_version),
                location=location,
                text=valid.text,
                chunker_version=valid.chunker_version,
            )
            chunks = {chunk.chunk_id: chunk}
            results = (ranked(plan, chunk),)
        elif damage == "wrong_query":
            results = (result.model_copy(update={"query_id": UUID(int=999)}),)
        elif damage == "unknown_chunk":
            chunks.clear()
        elif damage == "extra_chunk":
            chunks[other.chunk_id] = other
        elif damage == "misindexed_chunk":
            chunks[valid.chunk_id] = other
        elif damage == "invalid_score":
            results = (result.model_copy(update={"raw_score": float("inf")}),)
        elif damage == "invalid_model":
            results = (result.model_dump(),)
        elif damage == "invalid_batch":
            return None
        elif damage == "unordered_batch":
            results = list(results)
        return SearchChunksBatch(scope, request, results, chunks)

    outcome = recover_search_chunks(
        context, oid, max_recovery_attempts=1, max_hits=3, provider=provider
    )
    assert outcome.result.status is EvidenceStatus.MISSING
    (attempt,) = outcome.result.attempts
    assert attempt.found_evidence_ids == []
    assert outcome.batch is None and outcome.candidate_answer is None
    assert "invalid evidence" in outcome.result.reason


def test_search_budget_history_and_runtime_do_not_invoke_provider():
    context = billing_context()
    guard, runtime = [item.obligation for item in context.review.obligations]

    def unexpected(plan):
        pytest.fail("search invoked for an invalid or ineligible request")

    empty = lambda plan: SearchChunksBatch(plan.scope, plan.request, (), {})
    first = recover_search_chunks(
        context, guard.obligation_id, max_recovery_attempts=1, provider=empty
    )
    history = SuppliedHistory(first.plan.scope, (first.result,))
    result = recover_search_chunks(
        context,
        guard.obligation_id,
        max_recovery_attempts=1,
        history=history,
        provider=unexpected,
    )
    assert result.result.attempts == first.result.attempts
    assert "budget exhausted" in result.result.reason
    resumed = recover_search_chunks(
        context,
        guard.obligation_id,
        max_recovery_attempts=2,
        history=history,
        provider=empty,
    )
    assert resumed.result.attempts[:-1] == first.result.attempts
    assert resumed.result.attempts[-1].attempt_no == 2
    assert not recover_search_chunks(
        context, guard.obligation_id, max_recovery_attempts=0, provider=unexpected
    ).result.attempts
    blocked = recover_search_chunks(
        context, runtime.obligation_id, max_recovery_attempts=1, provider=unexpected
    )
    assert (
        blocked.plan is None
        and blocked.result.status is EvidenceStatus.MISSING
        and not blocked.result.attempts
    )
    with pytest.raises(ValueError, match="max_hits"):
        recover_search_chunks(
            context,
            guard.obligation_id,
            max_recovery_attempts=1,
            max_hits=True,
            provider=unexpected,
        )


@pytest.mark.parametrize("scenario", ["definition", "incorrect_guard"])
def test_chunk_search_uses_k2_for_definition_and_incorrect_guard(scenario):
    context = (
        definition_context()
        if scenario == "definition"
        else billing_context(incorrect=True)
    )
    oid = context.review.obligations[0].obligation.obligation_id
    chunk = (
        search_chunk(context, 17, 17)
        if scenario == "definition"
        else search_chunk(context, 2, 4)
    )

    def provider(plan):
        return SearchChunksBatch(
            plan.scope, plan.request, (ranked(plan, chunk),), {chunk.chunk_id: chunk}
        )

    result = recover_search_chunks(
        context, oid, max_recovery_attempts=1, provider=provider
    )
    assert result.result.attempts[0].found_evidence_ids == [
        evidence_id_for(chunk.location)
    ]
    leaf = result.candidate_review.summary.rows[0].leaf
    if scenario == "definition":
        assert result.result.status is EvidenceStatus.SATISFIED
        assert result.result.supporting_evidence_ids == [
            evidence_id_for(chunk.location)
        ]
    else:
        assert result.result.status is EvidenceStatus.MISSING
        assert not result.result.supporting_evidence_ids
        assert leaf.diagnostics[0].difference == "order_or_multiplicity"


def test_search_preflight_rejects_stale_answer_and_changed_graph():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id

    def unexpected(plan):
        pytest.fail("search invoked before verifying the input")

    stale = replace(
        context, answer=context.answer.model_copy(update={"answer_id": UUID(int=81)})
    )
    changed = replace(context, relationships=())
    for invalid in (stale, changed):
        with pytest.raises(ValueError):
            recover_search_chunks(
                invalid, oid, max_recovery_attempts=1, provider=unexpected
            )


@pytest.mark.parametrize("scenario", ["missing_association", "semantic_only"])
def test_search_defers_open_obligations_without_evidence_gap(scenario):
    fixture, other, data = case()
    if scenario == "semantic_only":
        (prop,) = data["associations"]
        data["associations"] = [replace(prop, conditions=prop.conditions[::-1])]
    args = review_fixture((fixture, other, data))
    if scenario == "missing_association":
        (slot,) = args["propositions"]
        (link,) = slot.links
        args["propositions"] = [
            slot.model_copy(
                update={"links": (link.model_copy(update={"candidates": ()}),)}
            )
        ]
    context = context_from(args)
    oid = data["obligation"].obligation_id

    def unexpected(plan):
        pytest.fail("search ran without an eligible evidence gap")

    assert plan_search_chunks(context, oid) is None
    result = recover_search_chunks(
        context, oid, max_recovery_attempts=1, provider=unexpected
    )
    assert result.result.status is EvidenceStatus.MISSING
    assert result.result.attempts == []


def runtime_fixture(*, negative=False):
    context = context_from(review_fixture(case(runtime=True, negative=negative)))
    (obligation,) = (
        view.obligation
        for view in context.review.obligations
        if view.obligation.kind is ObligationKind.RUNTIME_OBSERVATION
    )
    target = RunRecordPlan(
        query_id=context.query.query_id,
        revision=context.query.revision,
        answer_id=context.answer.answer_id,
        obligation_id=obligation.obligation_id,
        resource=RuntimeResource(
            producer="fixture-ci", run_id="job-184", record_id="dispatch"
        ),
    )
    return context, obligation, target


def runtime_batch(plan, observation=AvailabilityObservation.AVAILABLE):
    reference = ObservationReference(
        query_id=plan.query_id,
        revision=plan.revision,
        answer_id=plan.answer_id,
        obligation_id=plan.obligation_id,
        resource=plan.resource,
        reference="fixture:job-184:dispatch",
    )
    fact = AvailabilityFact(
        **reference.model_dump(),
        observation=observation,
        provenance=AvailabilityProvenance.DECLARED,
        inventory_complete=True,
    )
    return RunRecordBatch((fact,), (reference,))


def run_lookup(context, obligation, target, provider, *, budget=1, history=None):
    return recover_check_run_record(
        context,
        obligation.obligation_id,
        known_targets=(target,),
        max_recovery_attempts=budget,
        provider=provider,
        history=history,
    )


@pytest.mark.parametrize("negative", [False, True])
@pytest.mark.parametrize("observation", list(AvailabilityObservation))
def test_run_record_observations_do_not_resolve_execution(negative, observation):
    context, obligation, target = runtime_fixture(negative=negative)
    original = context.answer.model_dump()
    seen = []

    def provider(plan):
        seen.append(plan)
        return runtime_batch(plan, observation)

    assert (
        plan_check_run_record(
            context, obligation.obligation_id, known_targets=(target, target)
        )
        == target
    )
    assert not seen
    outcome = run_lookup(context, obligation, target, provider)
    assert run_lookup(context, obligation, target, provider) == outcome
    assert seen == [target, target]
    assert outcome.batch == runtime_batch(target, observation)
    assert outcome.result.status is EvidenceStatus.MISSING
    assert not outcome.result.supporting_evidence_ids
    (attempt,) = outcome.result.attempts
    assert attempt.action is RecoveryAction.CHECK_RUN_RECORD
    assert attempt.target == target.target and attempt.attempt_no == 1
    assert not attempt.found_evidence_ids
    assert json.loads(attempt.target)["revision"] == context.query.revision.model_dump()
    assert context.answer.model_dump() == original
    validate_recovery_result(
        outcome.result,
        obligation,
        context.query,
        max_recovery_attempts=1,
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
    )


@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "failure",
        "type",
        "list",
        "reference_list",
        "oversize",
        "oversize_references",
        "wrong_job",
        "wrong_producer",
        "wrong_record",
        "revision",
        "repository",
        "answer",
        "query",
        "obligation",
        "no_provenance",
        "orphan",
        "contradictory",
        "authenticated",
    ],
)
def test_run_record_empty_failed_and_invalid_responses(damage):
    context, obligation, target = runtime_fixture()
    calls = []

    def provider(plan):
        calls.append(plan)
        batch = runtime_batch(plan)
        fact, ref = batch.observations[0], batch.references[0]
        if damage == "failure":
            raise RuntimeError("provider fixture failed")
        if damage == "empty":
            return RunRecordBatch((), ())
        if damage == "type":
            return {"observations": (), "references": ()}
        if damage == "list":
            return replace(batch, observations=[fact])
        if damage == "reference_list":
            return replace(batch, references=[ref])
        if damage == "oversize":
            return replace(batch, observations=(fact,) * 9)
        if damage == "oversize_references":
            return replace(batch, references=(ref,) * 9)
        if damage == "no_provenance":
            return replace(batch, references=())
        if damage == "orphan":
            return replace(batch, observations=())
        if damage == "contradictory":
            other = runtime_batch(plan, AvailabilityObservation.UNAVAILABLE)
            return RunRecordBatch(
                (fact, other.observations[0].model_copy(update={"reference": "other"})),
                (ref, other.references[0].model_copy(update={"reference": "other"})),
            )
        if damage == "authenticated":
            return replace(
                batch,
                observations=(
                    fact.model_copy(
                        update={"provenance": AvailabilityProvenance.AUTHENTICATED}
                    ),
                ),
            )
        altered_resources = {
            "wrong_job": {"run_id": "job-185"},
            "wrong_producer": {"producer": "another-ci"},
            "wrong_record": {"record_id": "unrelated"},
        }
        if damage in altered_resources:
            updated = {
                "resource": plan.resource.model_copy(update=altered_resources[damage])
            }
        elif damage in {"revision", "repository"}:
            revision_update = (
                {"commit": "c" * 40} if damage == "revision" else {"repo_id": "other"}
            )
            updated = {"revision": plan.revision.model_copy(update=revision_update)}
        else:
            updated = {f"{damage}_id": UUID(int=99)}
        return RunRecordBatch(
            (fact.model_copy(update=updated),), (ref.model_copy(update=updated),)
        )

    outcome = run_lookup(context, obligation, target, provider)
    assert calls == [target]
    assert outcome.result.status is EvidenceStatus.MISSING
    assert not outcome.result.supporting_evidence_ids
    (attempt,) = outcome.result.attempts
    assert (attempt.attempt_no, attempt.action, attempt.target) == (
        1,
        RecoveryAction.CHECK_RUN_RECORD,
        target.target,
    )
    assert not attempt.found_evidence_ids
    if damage == "empty":
        assert outcome.batch == RunRecordBatch((), ())
        assert "no observations" in outcome.result.reason
    else:
        assert outcome.batch is None
        expected = "provider failed" if damage == "failure" else "failed validation"
        assert expected in outcome.result.reason


def test_run_record_unbound_ambiguous_and_omitted_obligations_do_not_execute():
    context, obligation, target = runtime_fixture()

    def unexpected(plan):
        pytest.fail("unselected run record target must not execute")

    other = target.model_copy(
        update={"resource": target.resource.model_copy(update={"run_id": "job-185"})}
    )
    for targets in ((), (target, other), (other, target)):
        assert (
            plan_check_run_record(
                context, obligation.obligation_id, known_targets=targets
            )
            is None
        )
        outcome = recover_check_run_record(
            context,
            obligation.obligation_id,
            known_targets=targets,
            max_recovery_attempts=1,
            provider=unexpected,
        )
        assert outcome.plan is None and not outcome.result.attempts
        assert outcome.result.status is EvidenceStatus.MISSING

    billing = billing_context()
    guard, runtime = (item.obligation for item in billing.review.obligations)
    scoped = target.model_copy(
        update={
            "query_id": billing.query.query_id,
            "answer_id": billing.answer.answer_id,
            "revision": billing.query.revision,
            "obligation_id": runtime.obligation_id,
        }
    )
    omitted = run_lookup(billing, runtime, scoped, unexpected)
    assert omitted.plan is None and not omitted.result.attempts
    with pytest.raises(ValueError, match="require a runtime obligation"):
        plan_check_run_record(
            billing,
            guard.obligation_id,
            known_targets=(
                scoped.model_copy(update={"obligation_id": guard.obligation_id}),
            ),
        )


def test_run_record_preflight_and_budget_preserve_actual_history():
    context, obligation, target = runtime_fixture()

    def unexpected(plan):
        pytest.fail("invalid or exhausted request must not execute")

    zero = run_lookup(context, obligation, target, unexpected, budget=0)
    assert zero.plan == target and not zero.result.attempts
    first = run_lookup(context, obligation, target, runtime_batch)
    scope = Scope(
        query_id=target.query_id, answer_id=target.answer_id, revision=target.revision
    )
    history = SuppliedHistory(scope, (first.result,))
    exhausted = run_lookup(context, obligation, target, unexpected, history=history)
    assert exhausted.result.attempts == first.result.attempts
    assert "budget exhausted" in exhausted.result.reason
    second = run_lookup(
        context, obligation, target, runtime_batch, budget=2, history=history
    )
    assert second.result.attempts[:-1] == first.result.attempts
    assert second.result.attempts[-1].attempt_no == 2
    with pytest.raises(ValueError, match="budget"):
        run_lookup(context, obligation, target, unexpected, budget=True)
    with pytest.raises(ValueError, match="history belongs"):
        run_lookup(
            context,
            obligation,
            target,
            unexpected,
            history=replace(
                history, scope=scope.model_copy(update={"answer_id": UUID(int=99)})
            ),
        )
    for update in (
        {"answer_id": UUID(int=99)},
        {"query_id": UUID(int=99)},
        {"obligation_id": UUID(int=99)},
        {"revision": target.revision.model_copy(update={"commit": "c" * 40})},
    ):
        with pytest.raises(ValueError, match="another scope or obligation"):
            run_lookup(
                context, obligation, target.model_copy(update=update), unexpected
            )
    with pytest.raises(ValueError, match="run_id"):
        run_lookup(
            context,
            obligation,
            target.model_copy(
                update={
                    "resource": target.resource.model_copy(
                        update={"run_id": "last job"}
                    )
                }
            ),
            unexpected,
        )
    with pytest.raises(TypeError, match="callable"):
        run_lookup(context, obligation, target, None)
    with pytest.raises(TypeError, match="must be a tuple"):
        plan_check_run_record(context, obligation.obligation_id, known_targets=[target])


def test_k4_final_replay_preserves_scope_lineage_and_action_history():
    billing = billing_context()
    guard, _ = (row.obligation for row in billing.review.obligations)
    graph, call, edge, _ = follow_fixture(cross_file=True)
    runtime, execution, target = runtime_fixture(negative=True)
    originals = [ctx.answer.model_dump() for ctx in (billing, graph, runtime)]
    unrelated = search_chunk(billing, 6, 7)
    useful = search_chunk(billing, 2, 4)

    def replay():
        # A read was executed but returned an incomplete span.
        read = retrieve(billing, reader=lambda *args, **kwargs: "")
        assert read.result.status is EvidenceStatus.MISSING
        assert (read.plan.location.start_line, read.plan.location.end_line) == (2, 4)
        assert read.candidate is None
        history = SuppliedHistory(read.plan.scope, (read.result,))

        def search(plan):
            return SearchChunksBatch(
                plan.scope,
                plan.request,
                (ranked(plan, unrelated), ranked(plan, useful, rank=2)),
                {chunk.chunk_id: chunk for chunk in (unrelated, useful)},
            )

        found = recover_search_chunks(
            billing,
            guard.obligation_id,
            history=history,
            max_recovery_attempts=2,
            provider=search,
        )
        followed = recover_follow_graph(
            graph,
            call.obligation_id,
            max_recovery_attempts=1,
            follower=lambda plan: FollowGraphBatch(plan.scope, (edge,)),
        )
        looked_up = run_lookup(runtime, execution, target, runtime_batch)
        return read, found, followed, looked_up

    outcomes = replay()
    assert replay() == outcomes
    read, found, followed, looked_up = outcomes
    first, second = found.result.attempts
    assert first == read.result.attempts[0]
    assert (first.action, first.attempt_no, first.found_evidence_ids) == (
        RecoveryAction.READ_SOURCE,
        1,
        [],
    )
    assert (second.action, second.attempt_no) == (RecoveryAction.SEARCH_CHUNKS, 2)
    irrelevant_id, useful_id = second.found_evidence_ids
    assert useful_id in found.result.supporting_evidence_ids
    assert irrelevant_id not in found.result.supporting_evidence_ids
    assert found.result.status is EvidenceStatus.SATISFIED
    assert found.candidate_review.previous_answer_id == billing.answer.answer_id
    assert found.candidate_answer.answer_id != billing.answer.answer_id
    assert followed.found_edges == (edge,)
    assert followed.result.status is EvidenceStatus.SATISFIED
    assert followed.result.attempts[0].action is RecoveryAction.FOLLOW_GRAPH
    assert followed.result.attempts[0].found_evidence_ids == []
    assert followed.candidate_review.answer_id == graph.answer.answer_id
    assert (
        looked_up.batch.observations
        and looked_up.result.status is EvidenceStatus.MISSING
    )
    assert looked_up.result.attempts[0].action is RecoveryAction.CHECK_RUN_RECORD
    assert looked_up.result.supporting_evidence_ids == []
    assert [ctx.answer.model_dump() for ctx in (billing, graph, runtime)] == originals
    assert (
        read.plan.scope.revision == found.plan.scope.revision == billing.query.revision
    )
    assert followed.plan.scope.revision == graph.query.revision
    assert looked_up.plan.revision == runtime.query.revision

    with pytest.raises(ValueError, match="another scope"):
        run_lookup(
            runtime,
            execution,
            target.model_copy(
                update={
                    "revision": target.revision.model_copy(update={"commit": "c" * 40})
                }
            ),
            lambda plan: pytest.fail(
                "cross-revision final replay reached runtime provider"
            ),
        )
