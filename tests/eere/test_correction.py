"""K5 accounting and progress with real K2 reviews, K3 projections, and K4 attempts."""

import json
from dataclasses import replace
from uuid import UUID

import pytest

from src.eere.correction import (
    BudgetDecision,
    LoopStop,
    ProgressKind,
    RetryAuthorization,
    StepDecision,
    _proposal_target_state,
    _target_blocked,
    _terminal_stop,
    assess_duplicate_attempt,
    assess_recovery_budget,
    compare_recovery_progress,
    execute_recovery_step,
    run_recovery_loop,
    select_recovery_proposals,
)
from src.eere.diagnosis import SuppliedHistory, diagnose_review
from src.eere.diagnostic_types import AvailabilityObservation, Scope
from src.eere.recovery import (
    FollowGraphBatch,
    FollowGraphPlan,
    ReadSourceOutcome,
    ReadSourcePlan,
    RunRecordPlan,
    SearchChunksBatch,
    plan_follow_graph,
    plan_read_source,
    plan_search_chunks,
    recover_follow_graph,
    recover_read_source,
    recover_search_chunks,
)
from src.eere.review import ObligationBatch, ReviewState, review_answer
from src.eere.verification import Decision, Proposition
from src.schemas.generation import AnswerClaim
from src.schemas.graph import Resolution
from src.schemas.recovery import (
    EvidenceObligation,
    EvidenceStatus,
    RecoveryAction,
    RecoveryResult,
    validate_recovery_result,
)
from tests.eere.test_recovery_actions import (
    billing_context,
    context_from,
    follow_fixture,
    ranked,
    retrieve,
    reviewed,
    run_lookup,
    runtime_batch,
    runtime_fixture,
    search_chunk,
)


def scope_of(context):
    return Scope(
        query_id=context.query.query_id,
        revision=context.query.revision,
        answer_id=context.answer.answer_id,
    )


def assess(context, *, oid=None, limit=1, eligible=True, history=None):
    return assess_recovery_budget(
        context,
        oid
        if oid is not None
        else context.review.obligations[0].obligation.obligation_id,
        max_recovery_attempts=limit,
        action_eligible=eligible,
        history=history,
    )


def unexpected(*args, **kwargs):
    pytest.fail("unexpected provider invocation")


def test_direct_support_takes_precedence_at_zero_budget():
    context, obligation, _, _ = follow_fixture(mode="supported")
    outcome = assess(context, oid=obligation.obligation_id, limit=0, eligible=False)
    assert outcome.decision is BudgetDecision.SATISFIED
    assert outcome.result.status is EvidenceStatus.SATISFIED
    assert (
        outcome.result.supporting_evidence_ids == context.answer.claims[0].evidence_ids
    )
    assert outcome.result.attempts == []
    assert outcome.attempts_used == outcome.remaining_attempts == 0
    assert outcome.scope == scope_of(context) and outcome.history_scope is None


@pytest.mark.parametrize(
    ("limit", "eligible", "decision"),
    [
        (0, True, BudgetDecision.BUDGET_EXHAUSTED),
        (0, False, BudgetDecision.BUDGET_EXHAUSTED),
        (1, False, BudgetDecision.NO_ELIGIBLE_ACTION),
        (1, True, BudgetDecision.MAY_ATTEMPT),
    ],
)
def test_open_bill_stop_conditions(limit, eligible, decision):
    context = billing_context()
    result = assess(context, limit=limit, eligible=eligible)
    assert result.decision is decision
    assert result.result.status is EvidenceStatus.MISSING
    assert result.result.reason
    assert result.result.attempts == []
    assert result.attempts_used == 0 and result.remaining_attempts == limit


def test_planning_skip_and_rejected_action_add_no_attempts():
    context = billing_context()
    guard, runtime = (row.obligation for row in context.review.obligations)
    assert plan_read_source(context, guard.obligation_id) is not None
    skipped = recover_read_source(
        context, runtime.obligation_id, max_recovery_attempts=1, reader=unexpected
    )
    assert skipped.plan is None
    with pytest.raises(ValueError, match="budget"):
        retrieve(context, budget=-1, reader=unexpected)
    history = SuppliedHistory(scope_of(context), (skipped.result,))
    guard_state = assess(context, history=history)
    runtime_state = assess(
        context, oid=runtime.obligation_id, eligible=False, history=history
    )
    assert guard_state.history_scope is None
    assert guard_state.decision is BudgetDecision.MAY_ATTEMPT
    assert runtime_state.history_scope == history.scope
    assert runtime_state.decision is BudgetDecision.NO_ELIGIBLE_ACTION
    assert guard_state.result.attempts == runtime_state.result.attempts == []
    assert guard_state.remaining_attempts == runtime_state.remaining_attempts == 1


def test_executed_failures_count_per_obligation_and_replay_consecutively():
    context = billing_context()
    calls = []

    def reader(location, revision, **kwargs):
        calls.append((location, revision))
        return ""

    first = retrieve(context, reader=reader)
    history = SuppliedHistory(first.plan.scope, (first.result,))
    before = assess(context, limit=2, history=history)
    assert before == assess(context, limit=2, history=history)
    assert before.decision is BudgetDecision.MAY_ATTEMPT
    assert before.attempts_used == before.remaining_attempts == 1
    assert before.result.attempts == first.result.attempts and len(calls) == 1
    runtime = context.review.obligations[1].obligation
    other = assess(context, oid=runtime.obligation_id, limit=2, history=history)
    assert other.attempts_used == 0 and other.remaining_attempts == 2
    second = retrieve(context, budget=2, history=history, reader=reader)
    after = assess(
        context, limit=2, history=SuppliedHistory(first.plan.scope, (second.result,))
    )
    assert after.decision is BudgetDecision.BUDGET_EXHAUSTED
    assert after.result.attempts[:-1] == first.result.attempts
    assert [item.attempt_no for item in after.result.attempts] == [1, 2]
    assert all(not item.found_evidence_ids for item in after.result.attempts)
    assert after.attempts_used == 2 and after.remaining_attempts == 0
    assert len(calls) == 2
    assert history.results == (first.result,)


def test_revised_k4_support_preserves_previous_answer_history_at_limit():
    context = billing_context()
    recovered = retrieve(context)
    evidence = context.evidence | {recovered.candidate.evidence_id: recovered.candidate}
    current = replace(
        context,
        answer=recovered.candidate_answer,
        review=recovered.candidate_review,
        evidence=evidence,
        diagnosis=diagnose_review(
            recovered.candidate_review,
            query=context.query,
            answer=recovered.candidate_answer,
            evidence=evidence,
            files=context.files,
            source_texts=context.source_texts,
        ),
    )
    history = SuppliedHistory(recovered.plan.scope, (recovered.result,))
    state = assess(current, history=history, eligible=False)
    assert state.decision is BudgetDecision.SATISFIED
    assert state.result == recovered.result
    assert state.attempts_used == 1 and state.remaining_attempts == 0
    assert state.scope.answer_id == recovered.candidate_answer.answer_id
    assert state.history_scope.answer_id == context.answer.answer_id
    assert state.scope.query_id == state.history_scope.query_id
    assert state.scope.revision == state.history_scope.revision
    validate_recovery_result(
        state.result,
        current.review.obligations[0].obligation,
        current.query,
        max_recovery_attempts=1,
        evidence=evidence,
        files=current.files,
        source_texts=current.source_texts,
    )
    original = assess(replace(context, evidence=evidence), history=history)
    assert original.result.status is EvidenceStatus.MISSING
    assert original.result.attempts == state.result.attempts


@pytest.mark.parametrize("invalid", [-1, True, 1.0, "1", None])
def test_invalid_budget_is_rejected(invalid):
    with pytest.raises(ValueError, match="nonnegative integer"):
        assess(billing_context(), limit=invalid)


def test_reject_non_boolean_eligibility_and_unknown_obligation():
    context = billing_context()
    with pytest.raises(TypeError, match="eligibility"):
        assess(context, eligible=1)
    with pytest.raises(ValueError, match="unknown recovery obligation"):
        assess(context, oid=UUID(int=99))


@pytest.mark.parametrize(
    "damage",
    [
        "type",
        "scope type",
        "results type",
        "record type",
        "query",
        "revision",
        "repo",
        "answer",
    ],
)
def test_reject_malformed_or_foreign_history_scope(damage):
    context = billing_context()
    first = retrieve(context, reader=lambda *args, **kwargs: "")
    history = SuppliedHistory(first.plan.scope, (first.result,))
    if damage == "type":
        history = {"scope": history.scope, "results": history.results}
    elif damage == "scope type":
        history = replace(history, scope=history.scope.model_dump())
    elif damage == "results type":
        history = replace(history, results=list(history.results))
    elif damage == "record type":
        history = replace(history, results=(first.result.model_dump(),))
    else:
        if damage in {"repo", "revision"}:
            patch = (
                {"repo_id": "elsewhere"} if damage == "repo" else {"commit": "c" * 40}
            )
            update = {"revision": history.scope.revision.model_copy(update=patch)}
        else:
            update = {f"{damage}_id": UUID(int=99)}
        history = replace(history, scope=history.scope.model_copy(update=update))
    with pytest.raises(
        TypeError if damage.endswith("type") else ValueError,
        match="scoped recovery history"
        if damage.endswith("type")
        else "history belongs",
    ):
        assess(context, history=history)


@pytest.mark.parametrize(
    "damage", ["gap", "duplicate", "unknown", "evidence", "over budget"]
)
def test_reject_inconsistent_attempt_history(damage):
    context = billing_context()
    first = retrieve(context, reader=lambda *args, **kwargs: "")
    record = first.result
    (attempt,) = record.attempts
    limit = 1
    match = "unknown or duplicate history obligation"
    if damage == "duplicate":
        history = SuppliedHistory(first.plan.scope, (record, record))
    else:
        if damage == "gap":
            record = record.model_copy(
                update={"attempts": [attempt.model_copy(update={"attempt_no": 2})]}
            )
            match = "consecutive"
        elif damage == "unknown":
            record = record.model_copy(update={"obligation_id": UUID(int=99)})
        elif damage == "evidence":
            record = record.model_copy(
                update={
                    "attempts": [
                        attempt.model_copy(update={"found_evidence_ids": ["f" * 32]})
                    ]
                }
            )
            match = "unknown or misindexed evidence ID"
        else:
            limit = 0
            match = "budget exceeded"
        history = SuppliedHistory(first.plan.scope, (record,))
    with pytest.raises(ValueError, match=match):
        assess(context, limit=limit, history=history)


def test_cross_revision_query_cannot_use_existing_review_or_history():
    context = billing_context()
    other_commit = context.query.revision.model_copy(update={"commit": "c" * 40})
    stale = replace(
        context, query=context.query.model_copy(update={"revision": other_commit})
    )
    with pytest.raises(ValueError, match="review identity"):
        assess(stale)


def test_runtime_history_counts_lookup_but_cannot_promote_declared_absence():
    context, obligation, target = runtime_fixture(negative=True)
    outcome = run_lookup(
        context,
        obligation,
        target,
        lambda plan: runtime_batch(plan, AvailabilityObservation.UNAVAILABLE),
    )
    assert (
        outcome.batch.observations[0].observation is AvailabilityObservation.UNAVAILABLE
    )
    assert outcome.result.status is EvidenceStatus.MISSING
    claimed_absence = outcome.result.model_copy(
        update={"status": EvidenceStatus.UNAVAILABLE}
    )
    history = SuppliedHistory(scope_of(context), (claimed_absence,))
    assessment = assess(
        context, oid=obligation.obligation_id, limit=2, eligible=False, history=history
    )
    assert assessment.decision is BudgetDecision.NO_ELIGIBLE_ACTION
    assert assessment.attempts_used == assessment.remaining_attempts == 1
    assert assessment.result.attempts == outcome.result.attempts
    assert assessment.result.status is EvidenceStatus.MISSING
    assert not assessment.result.supporting_evidence_ids
    assert not assessment.result.attempts[0].found_evidence_ids


def test_runtime_history_cannot_claim_satisfaction_using_static_citations():
    context, obligation, _ = runtime_fixture()
    forged = RecoveryResult(
        obligation_id=obligation.obligation_id,
        status=EvidenceStatus.SATISFIED,
        supporting_evidence_ids=list(context.evidence),
    )
    with pytest.raises(ValueError, match="source evidence cannot satisfy"):
        assess(
            context,
            oid=obligation.obligation_id,
            history=SuppliedHistory(scope_of(context), (forged,)),
        )


def recheck(context, **updates):
    args = {
        field: getattr(context, field)
        for field in (
            "query",
            "answer",
            "evidence",
            "files",
            "source_texts",
            "nodes",
            "symbols",
            "relationships",
        )
    }
    args["obligations"] = ObligationBatch(
        query_id=context.query.query_id,
        revision=context.query.revision,
        obligations=tuple(item.obligation for item in context.review.obligations),
    )
    args["propositions"] = [
        slot for claim in context.review.claims for slot in claim.slots
    ]
    return context_from(args | updates)


def revise_billing(context, claims, *, version=501, **updates):
    answer = context.answer.model_copy(
        update={"answer_id": UUID(int=version), "claims": claims}
    )
    (template,) = context.review.claims[0].slots
    slots = [
        template.model_copy(
            update={
                "answer_id": answer.answer_id,
                "claim_index": i,
                "links": tuple(
                    link.model_copy(
                        update={
                            "candidates": tuple(
                                replace(prop, answer_id=answer.answer_id, claim_index=i)
                                for prop in link.candidates
                            )
                        }
                    )
                    for link in template.links
                ),
            }
        )
        for i, claim in enumerate(claims)
        if claim.text == context.answer.claims[template.claim_index].text
    ]
    return recheck(
        context,
        answer=answer,
        previous_answer=context.answer,
        propositions=slots,
        **updates,
    )


def duplicate(context, oid, plan, history=None):
    return assess_duplicate_attempt(
        context, oid, plan, max_recovery_attempts=2, history=history
    )


def progress(before, after, *, oid=None, old=None, new=None):
    return compare_recovery_progress(
        before,
        after,
        oid
        if oid is not None
        else before.review.obligations[0].obligation.obligation_id,
        max_recovery_attempts=2,
        before_history=old,
        after_history=new,
    )


def test_duplicate_read_uses_executed_history_and_canonical_range():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(context, oid)
    assert duplicate(context, oid, plan).matching_attempt_numbers == ()
    skipped = retrieve(context, budget=0, reader=unexpected)
    no_attempt = SuppliedHistory(plan.scope, (skipped.result,))
    assert duplicate(context, oid, plan, no_attempt).matching_attempt_numbers == ()
    outcome = retrieve(context, reader=lambda *args, **kwargs: "")
    (recorded,) = outcome.result.attempts
    formatted = recorded.model_copy(
        update={"target": json.dumps(json.loads(recorded.target), indent=2)}
    )
    history = SuppliedHistory(
        plan.scope, (outcome.result.model_copy(update={"attempts": [formatted]}),)
    )
    first = duplicate(context, oid, plan, history)
    assert first == duplicate(context, oid, plan, history)
    assert first.matching_attempt_numbers == (1,)
    assert first.target.revision == context.query.revision
    assert (
        first.target.obligation_id == oid
        and first.target.action is RecoveryAction.READ_SOURCE
    )
    assert first.budget.decision is BudgetDecision.MAY_ATTEMPT
    assert first.budget.attempts_used == 1 and first.budget.remaining_attempts == 1
    different = replace(
        plan, location=plan.location.model_copy(update={"start_line": 3})
    )
    assert duplicate(context, oid, different, history).matching_attempt_numbers == ()
    search = plan_search_chunks(context, oid)
    assert duplicate(context, oid, search, history).matching_attempt_numbers == ()
    retried = retrieve(
        context, budget=2, history=history, reader=lambda *args, **kwargs: ""
    )
    repeated = duplicate(
        context, oid, plan, SuppliedHistory(plan.scope, (retried.result,))
    )
    assert repeated.matching_attempt_numbers == (1, 2)
    assert repeated.budget.decision is BudgetDecision.BUDGET_EXHAUSTED


def test_search_duplicate_survives_answer_wrapper_change_but_respects_hit_limit():
    before = billing_context()
    oid = before.review.obligations[0].obligation.obligation_id
    outcome = recover_search_chunks(
        before,
        oid,
        max_recovery_attempts=1,
        provider=lambda plan: SearchChunksBatch(plan.scope, plan.request, (), {}),
    )
    history = SuppliedHistory(outcome.plan.scope, (outcome.result,))
    after = revise_billing(before, before.answer.claims)
    search = plan_search_chunks(after, oid)
    assert search.scope.answer_id != outcome.plan.scope.answer_id
    found = duplicate(after, oid, search, history)
    assert found.matching_attempt_numbers == (1,)
    assert found.budget.history_scope == outcome.plan.scope
    more_hits = replace(search, max_hits=search.max_hits + 1)
    assert duplicate(after, oid, more_hits, history).matching_attempt_numbers == ()
    changed = replace(
        search, request=search.request.model_copy(update={"text": "another search"})
    )
    assert duplicate(after, oid, changed, history).matching_attempt_numbers == ()


def test_follow_duplicate_is_a_fact_even_when_graph_changed():
    context, obligation, edge, _ = follow_fixture()
    oid = obligation.obligation_id
    executed = recover_follow_graph(context, oid, max_recovery_attempts=1)
    history = SuppliedHistory(executed.plan.scope, (executed.result,))
    changed = recheck(context, relationships=(edge,))
    found = duplicate(changed, oid, executed.plan, history)
    assert found.matching_attempt_numbers == (1,)
    assert found.budget.decision is BudgetDecision.SATISFIED
    verified = progress(context, changed, oid=oid, new=history)
    assert verified.kind is ProgressKind.SATISFIED
    assert verified.before.scope.answer_id == verified.after.scope.answer_id
    new_site = replace(
        executed.plan,
        site=executed.plan.site.model_copy(update={"start_line": 9, "end_line": 9}),
    )
    assert duplicate(changed, oid, new_site, history).matching_attempt_numbers == ()


def test_run_record_duplicate_keeps_producer_run_and_record_identity():
    context, obligation, plan = runtime_fixture()
    oid = obligation.obligation_id
    executed = run_lookup(context, obligation, plan, runtime_batch)
    (recorded,) = executed.result.attempts
    reordered = recorded.model_copy(
        update={"target": json.dumps(json.loads(recorded.target), sort_keys=True)}
    )
    history = SuppliedHistory(
        scope_of(context),
        (executed.result.model_copy(update={"attempts": [reordered]}),),
    )
    found = duplicate(context, oid, plan, history)
    assert found.matching_attempt_numbers == (1,)
    assert found.budget.result.status is EvidenceStatus.MISSING
    for field, value in (
        ("producer", "new-ci"),
        ("run_id", "job-185"),
        ("record_id", "other-event"),
    ):
        alternate = plan.model_copy(
            update={"resource": plan.resource.model_copy(update={field: value})}
        )
        assert (
            duplicate(context, oid, alternate, history).matching_attempt_numbers == ()
        )


@pytest.mark.parametrize(
    "damage",
    [
        "malformed",
        "wrong revision",
        "wrong query",
        "wrong obligation",
        "attempt sequence",
    ],
)
def test_duplicate_rejects_bad_history_even_for_a_different_action(damage):
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    executed = recover_search_chunks(
        context,
        oid,
        max_recovery_attempts=1,
        provider=lambda plan: SearchChunksBatch(plan.scope, plan.request, (), {}),
    )
    (attempt,) = executed.result.attempts
    target = json.loads(attempt.target)
    match = "JSON"
    if damage == "malformed":
        attempt = attempt.model_copy(update={"target": "{broken"})
    elif damage == "attempt sequence":
        attempt = attempt.model_copy(update={"attempt_no": 2})
        match = "consecutive"
    else:
        idx, value = {
            "wrong revision": (3, "c" * 40),
            "wrong query": (0, UUID(int=99).hex),
            "wrong obligation": (6, UUID(int=99).hex),
        }[damage]
        target[idx] = value
        attempt = attempt.model_copy(update={"target": json.dumps(target)})
        match = "another revision|query or obligation"
    history = SuppliedHistory(
        executed.plan.scope,
        (executed.result.model_copy(update={"attempts": [attempt]}),),
    )
    with pytest.raises(ValueError, match=match):
        duplicate(context, oid, plan_read_source(context, oid), history)


def test_duplicate_rejects_unrelated_or_malformed_plan_fields():
    context = billing_context()
    guard, runtime = (
        view.obligation.obligation_id for view in context.review.obligations
    )
    read = plan_read_source(context, guard)
    with pytest.raises(ValueError, match="scope or obligation"):
        duplicate(context, runtime, read)
    with pytest.raises(TypeError, match="K4 recovery plan"):
        duplicate(context, guard, {"target": read.target})
    with pytest.raises(ValueError, match="scope or obligation"):
        duplicate(
            context,
            guard,
            replace(
                read, scope=read.scope.model_copy(update={"answer_id": UUID(int=99)})
            ),
        )
    with pytest.raises(ValueError, match="different file_id"):
        duplicate(
            context,
            guard,
            replace(
                read, location=read.location.model_copy(update={"file_id": "f" * 32})
            ),
        )
    stale = read.file.revision.model_copy(update={"commit": "c" * 40})
    with pytest.raises(ValueError, match="another revision"):
        duplicate(
            context,
            guard,
            replace(read, file=read.file.model_copy(update={"revision": stale})),
        )
    search = plan_search_chunks(context, guard)
    with pytest.raises(ValueError, match="another query or revision"):
        duplicate(
            context,
            guard,
            replace(
                search,
                request=search.request.model_copy(update={"query_id": UUID(int=99)}),
            ),
        )


def test_duplicate_rejects_inconsistent_recorded_physical_selectors():
    read_context = billing_context()
    read = retrieve(read_context, reader=lambda *args, **kwargs: "")
    graph, graph_obligation, _, _ = follow_fixture()
    followed = recover_follow_graph(
        graph, graph_obligation.obligation_id, max_recovery_attempts=1
    )
    runtime, runtime_obligation, runtime_plan = runtime_fixture()
    lookup = run_lookup(runtime, runtime_obligation, runtime_plan, runtime_batch)
    for context, plan, result, field, value, expected in (
        (read_context, read.plan, read.result, 3, "other.py", "pinned path"),
        (graph, followed.plan, followed.result, 6, "  ", "call spelling"),
        (
            runtime,
            runtime_plan,
            lookup.result,
            "obligation_id",
            str(UUID(int=99)),
            "query or obligation",
        ),
    ):
        (attempt,) = result.attempts
        target = json.loads(attempt.target)
        target[field] = value
        altered = attempt.model_copy(update={"target": json.dumps(target)})
        history = SuppliedHistory(
            scope_of(context), (result.model_copy(update={"attempts": [altered]}),)
        )
        with pytest.raises(ValueError, match=expected):
            duplicate(context, result.obligation_id, plan, history)


def test_progress_counts_irrelevant_retrieval_as_candidate_only():
    before = billing_context()
    oid = before.review.obligations[0].obligation.obligation_id
    chunk = search_chunk(before, 6, 7)
    outcome = recover_search_chunks(
        before,
        oid,
        max_recovery_attempts=1,
        provider=lambda plan: SearchChunksBatch(
            plan.scope,
            plan.request,
            (ranked(plan, chunk, score=99.0),),
            {chunk.chunk_id: chunk},
        ),
    )
    (candidate,) = outcome.candidates
    after = revise_billing(
        before,
        outcome.candidate_answer.claims,
        evidence=before.evidence | {candidate.evidence_id: candidate},
    )
    history = SuppliedHistory(outcome.plan.scope, (outcome.result,))
    delta = progress(before, after, new=history)
    assert delta == progress(before, after, new=history)
    assert delta.kind is ProgressKind.CANDIDATES_ONLY
    assert (
        delta.new_candidate_ids
        == delta.unverified_candidate_ids
        == (candidate.evidence_id,)
    )
    assert delta.added_verified_assertions == 0
    assert delta.after.result.status is EvidenceStatus.MISSING
    assert delta.after.result.attempts == outcome.result.attempts


def test_progress_distinguishes_verified_partial_support_and_satisfaction():
    before = billing_context()
    outcome = retrieve(before)
    evidence = before.evidence | {outcome.candidate.evidence_id: outcome.candidate}
    partial = revise_billing(
        before,
        [outcome.candidate_answer.claims[0], before.answer.claims[0]],
        evidence=evidence,
    )
    history = SuppliedHistory(outcome.plan.scope, (outcome.result,))
    delta = progress(before, partial, new=history)
    assert partial.review.obligations[0].summary.state is ReviewState.PARTIAL
    assert delta.kind is ProgressKind.VERIFIED_PROGRESS
    assert delta.added_verified_assertions == 1 and delta.lost_verified_assertions == 0
    assert delta.after.result.status is EvidenceStatus.MISSING
    assert delta.new_candidate_ids == (outcome.candidate.evidence_id,)
    assert delta.unverified_candidate_ids == ()
    solved = revise_billing(before, outcome.candidate_answer.claims, evidence=evidence)
    satisfied = progress(before, solved, new=history)
    assert satisfied.kind is ProgressKind.SATISFIED
    assert (
        satisfied.after.result.supporting_evidence_ids
        == outcome.result.supporting_evidence_ids
    )
    assert satisfied.before.attempts_used == 0 and satisfied.after.attempts_used == 1


@pytest.mark.parametrize("conditional", [False, True])
def test_graph_progress_distinguishes_candidates_and_conditional_support(conditional):
    before, obligation, edge, other = follow_fixture(conditional=conditional)
    if not conditional:
        edge = edge.model_copy(
            update={
                "resolution": Resolution.UNCERTAIN,
                "target_id": None,
                "candidate_ids": [edge.target_id, other],
            }
        )
    oid = obligation.obligation_id
    followed = recover_follow_graph(
        before,
        oid,
        max_recovery_attempts=1,
        follower=lambda plan: FollowGraphBatch(plan.scope, (edge,)),
    )
    after = recheck(before, relationships=followed.found_edges)
    delta = progress(
        before,
        after,
        oid=oid,
        new=SuppliedHistory(followed.plan.scope, (followed.result,)),
    )
    assert delta.after.result.status is EvidenceStatus.MISSING
    assert delta.added_verified_assertions == 0
    assert delta.new_candidate_ids == ()
    if conditional:
        assert delta.kind is ProgressKind.CONDITIONAL_SUPPORT
        assert delta.added_conditional_assertions == 1
    else:
        assert delta.kind is ProgressKind.CANDIDATES_ONLY
        assert delta.new_graph_candidate_ids == tuple(edge.candidate_ids)


def test_progress_does_not_count_extra_citations_for_already_verified_support():
    before = billing_context()
    recovered = retrieve(before)
    evidence = before.evidence | {recovered.candidate.evidence_id: recovered.candidate}
    solved = revise_billing(
        before, recovered.candidate_answer.claims, evidence=evidence
    )
    unnecessary = search_chunk(before, 6, 7)
    other = recover_search_chunks(
        before,
        before.review.obligations[0].obligation.obligation_id,
        max_recovery_attempts=1,
        provider=lambda plan: SearchChunksBatch(
            plan.scope,
            plan.request,
            (ranked(plan, unnecessary),),
            {unnecessary.chunk_id: unnecessary},
        ),
    ).candidates[0]
    citation = solved.answer.claims[0]
    revised = revise_billing(
        solved,
        [
            citation.model_copy(
                update={"evidence_ids": [*citation.evidence_ids, other.evidence_id]}
            )
        ],
        version=502,
        evidence=evidence | {other.evidence_id: other},
    )
    delta = progress(solved, revised)
    assert delta.kind is ProgressKind.CANDIDATES_ONLY
    assert (
        delta.new_candidate_ids
        == delta.unverified_candidate_ids
        == (other.evidence_id,)
    )
    assert delta.added_verified_assertions == delta.lost_verified_assertions == 0
    assert (
        delta.before.result.status
        is delta.after.result.status
        is EvidenceStatus.SATISFIED
    )
    assert progress(solved, solved).kind is ProgressKind.UNCHANGED


def test_progress_reports_loss_on_valid_revised_answer():
    initial = billing_context()
    recovered = retrieve(initial)
    supported = revise_billing(
        initial,
        recovered.candidate_answer.claims,
        evidence=initial.evidence
        | {recovered.candidate.evidence_id: recovered.candidate},
    )
    regressed = revise_billing(supported, initial.answer.claims, version=502)
    delta = progress(supported, regressed)
    assert delta.kind is ProgressKind.REGRESSED
    assert delta.lost_verified_assertions == 1 and delta.added_verified_assertions == 0
    assert delta.after.result.status is EvidenceStatus.MISSING


def test_progress_rejects_same_version_edits_wrong_ancestor_or_foreign_revision():
    before = billing_context()
    outcome = retrieve(before)
    revised = revise_billing(
        before,
        outcome.candidate_answer.claims,
        evidence=before.evidence | {outcome.candidate.evidence_id: outcome.candidate},
    )
    same_id = replace(
        revised,
        answer=revised.answer.model_copy(update={"answer_id": before.answer.answer_id}),
    )
    unrelated = replace(
        revised, review=replace(revised.review, previous_answer_id=UUID(int=99))
    )
    for invalid in (same_id, unrelated):
        with pytest.raises(ValueError, match="answer lineage"):
            progress(before, invalid)
    revision = before.query.revision.model_copy(update={"commit": "c" * 40})
    stale = replace(
        revised, query=revised.query.model_copy(update={"revision": revision})
    )
    with pytest.raises(ValueError, match="pinned query and revision"):
        progress(before, stale)


def test_progress_rejects_changed_obligation_despite_matching_id():
    before = billing_context()
    guard, runtime = (item.obligation for item in before.review.obligations)
    changed = guard.model_copy(
        update={"requirement": "Find different guards for this call."}
    )
    after = recheck(
        before,
        obligations=ObligationBatch(
            query_id=before.query.query_id,
            revision=before.query.revision,
            obligations=(changed, runtime),
        ),
    )
    with pytest.raises(ValueError, match="same obligation"):
        progress(before, after)


def test_progress_rejects_replaced_or_dropped_history_and_stale_target():
    before = billing_context()
    executed = retrieve(before, reader=lambda *args, **kwargs: "")
    history = SuppliedHistory(executed.plan.scope, (executed.result,))
    with pytest.raises(ValueError, match="append-only"):
        progress(before, before, old=history)
    (attempt,) = executed.result.attempts
    target = json.loads(attempt.target)
    target[1] = "c" * 40
    stale = attempt.model_copy(update={"target": json.dumps(target)})
    overwritten = SuppliedHistory(
        executed.plan.scope, (executed.result.model_copy(update={"attempts": [stale]}),)
    )
    with pytest.raises(ValueError, match="append-only"):
        progress(before, before, old=history, new=overwritten)
    with pytest.raises(ValueError, match="another revision"):
        progress(before, before, new=overwritten)


def test_progress_replays_k2_to_reject_structurally_valid_forged_support():
    context = billing_context()
    review = context.review
    row = review.summary.rows[0]
    (short_citation,) = context.answer.claims[0].evidence_ids
    forged_row = replace(
        row,
        leaf=replace(
            row.leaf,
            decision=Decision.SUPPORTED,
            diagnostics=(),
            supporting_ids=(short_citation,),
        ),
    )

    def forged_summary(summary, state):
        return replace(
            summary, state=state, rows=(forged_row,), supporting_ids=(short_citation,)
        )

    guard, runtime = review.obligations
    claim = review.claims[0]
    fabricated = replace(
        review,
        summary=forged_summary(review.summary, ReviewState.PARTIAL),
        claims=(
            replace(
                claim, summary=forged_summary(claim.summary, ReviewState.SUPPORTED)
            ),
            *review.claims[1:],
        ),
        obligations=(
            replace(
                guard, summary=forged_summary(guard.summary, ReviewState.SUPPORTED)
            ),
            runtime,
        ),
    )
    diagnosis = diagnose_review(
        fabricated,
        query=context.query,
        answer=context.answer,
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
    )
    with pytest.raises(ValueError, match="replayed K2 support"):
        progress(context, replace(context, review=fabricated, diagnosis=diagnosis))


def test_runtime_attempt_without_verified_evidence_is_not_progress():
    context, obligation, target = runtime_fixture(negative=True)
    executed = run_lookup(context, obligation, target, runtime_batch)
    result = progress(
        context,
        context,
        oid=obligation.obligation_id,
        new=SuppliedHistory(scope_of(context), (executed.result,)),
    )
    assert result.kind is ProgressKind.UNCHANGED
    assert result.after.result.status is EvidenceStatus.MISSING
    assert result.after.attempts_used == 1 and result.before.attempts_used == 0
    assert not result.after.result.supporting_evidence_ids


def step(context, plan, *, oid=None, limit=2, **options):
    return execute_recovery_step(
        context,
        oid
        if oid is not None
        else context.review.obligations[0].obligation.obligation_id,
        plan,
        max_recovery_attempts=limit,
        **options,
    )


def test_controlled_step_stops_on_support_budget_or_no_action():
    supported, obligation, _, _ = follow_fixture(mode="supported")
    done = step(
        supported, None, oid=obligation.obligation_id, limit=0, follower=unexpected
    )
    assert done.decision is StepDecision.STOPPED
    assert done.budget.decision is BudgetDecision.SATISFIED

    draft = billing_context()
    oid = draft.review.obligations[0].obligation.obligation_id
    zero = step(draft, plan_read_source(draft, oid), limit=0, reader=unexpected)
    assert zero.decision is StepDecision.STOPPED
    assert zero.budget.decision is BudgetDecision.BUDGET_EXHAUSTED
    ineligible = step(draft, None, reader=unexpected)
    assert ineligible.budget.decision is BudgetDecision.NO_ELIGIBLE_ACTION
    for result in (done, zero, ineligible):
        assert result.receipt is None and result.history.results == ()
        assert result.budget.attempts_used == 0 and result.progress is None


def test_controlled_read_accepts_only_reverified_candidate_and_replays():
    draft = billing_context()
    original = draft.answer.model_dump()
    oid = draft.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(draft, oid)
    recovered = step(draft, plan)
    assert recovered == step(draft, plan)
    assert recovered.decision is StepDecision.EXECUTED
    assert recovered.progress.kind is ProgressKind.SATISFIED
    assert recovered.observed.candidate_answer == recovered.context.answer
    assert recovered.context.review.previous_answer_id == draft.answer.answer_id
    assert draft.answer.model_dump() == original
    assert recovered.budget.decision is BudgetDecision.SATISFIED
    assert recovered.budget.attempts_used == recovered.budget.remaining_attempts == 1
    (result,) = recovered.history.results
    (attempt,) = result.attempts
    assert attempt == recovered.receipt.attempt
    assert attempt.attempt_no == 1 and attempt.action is RecoveryAction.READ_SOURCE
    assert recovered.observed.candidate.evidence_id in result.supporting_evidence_ids
    assert recovered.history.scope.answer_id == recovered.context.answer.answer_id


@pytest.mark.parametrize("action", ["read", "follow", "search", "runtime"])
def test_controlled_provider_failure_consumes_exactly_one_attempt(action):
    calls = []

    def failed(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("provider fixture failure")

    if action in {"read", "search"}:
        context = billing_context()
        oid = context.review.obligations[0].obligation.obligation_id
        plan = (
            plan_read_source(context, oid)
            if action == "read"
            else plan_search_chunks(context, oid)
        )
        opts = {"reader" if action == "read" else "search_provider": failed}
    elif action == "follow":
        context, obligation, _, _ = follow_fixture()
        oid = obligation.obligation_id
        plan = plan_follow_graph(context, oid)
        opts = {"follower": failed}
    else:
        context, obligation, plan = runtime_fixture()
        oid = obligation.obligation_id
        opts = {"run_record_provider": failed}
    result = step(context, plan, oid=oid, limit=1, **opts)
    assert len(calls) == 1
    assert result.decision is StepDecision.PROVIDER_FAILED
    assert result.progress.kind is ProgressKind.UNCHANGED
    assert result.context.answer == context.answer
    assert result.budget.attempts_used == 1 and result.budget.remaining_attempts == 0
    assert result.budget.result.status is EvidenceStatus.MISSING
    (attempt,) = result.budget.result.attempts
    assert attempt == result.receipt.attempt and attempt.target == plan.target
    assert attempt.found_evidence_ids == []


def test_controlled_duplicates_require_latest_receipt_and_changed_evidence():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(context, oid)
    first = step(context, plan, limit=3, reader=lambda *args, **kwargs: "")
    dup = step(context, plan, limit=3, history=first.history, reader=unexpected)
    assert dup.decision is StepDecision.DUPLICATE_SKIPPED
    assert dup.history == first.history and dup.budget.attempts_used == 1
    assert dup.receipt is None and dup.progress is None
    authorization = RetryAuthorization(first.receipt, context)
    same = step(
        context,
        plan,
        limit=3,
        history=first.history,
        retry=authorization,
        reader=unexpected,
    )
    assert (
        same.decision is StepDecision.RETRY_REJECTED and same.history == first.history
    )

    # A fresh answer ID alone cannot authorize a repeat.
    rewrapped = revise_billing(context, context.answer.claims)
    wrapped = step(
        rewrapped,
        plan_read_source(rewrapped, oid),
        limit=3,
        history=first.history,
        retry=authorization,
        reader=unexpected,
    )
    assert wrapped.decision is StepDecision.RETRY_REJECTED

    # A valid new citation in the reviewed guard claim changes its evidence context.
    chunk = search_chunk(context, 6, 7)
    fetched = recover_search_chunks(
        context,
        oid,
        max_recovery_attempts=1,
        provider=lambda request: SearchChunksBatch(
            request.scope,
            request.request,
            (ranked(request, chunk),),
            {chunk.chunk_id: chunk},
        ),
    )
    (candidate,) = fetched.candidates
    changed = revise_billing(
        context,
        fetched.candidate_answer.claims,
        evidence=context.evidence | {candidate.evidence_id: candidate},
    )
    changed_plan = plan_read_source(changed, oid)
    calls = []

    def incomplete(*args, **kwargs):
        calls.append(args)
        return ""

    second = step(
        changed,
        changed_plan,
        limit=3,
        history=first.history,
        retry=authorization,
        reader=incomplete,
    )
    assert len(calls) == 1 and second.decision is StepDecision.PROVIDER_FAILED
    assert second.budget.result.attempts[0] == first.receipt.attempt
    assert second.receipt.attempt.attempt_no == 2
    assert second.budget.remaining_attempts == 1
    old_receipt = step(
        changed,
        changed_plan,
        limit=3,
        history=second.history,
        retry=authorization,
        reader=unexpected,
    )
    assert old_receipt.decision is StepDecision.RETRY_REJECTED


def test_controlled_search_keeps_irrelevant_candidates_out_of_accepted_answer():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    plan = plan_search_chunks(context, oid)
    irrelevant = search_chunk(context, 6, 7)
    calls = []

    def provider(request):
        calls.append(request)
        return SearchChunksBatch(
            request.scope,
            request.request,
            (ranked(request, irrelevant),),
            {irrelevant.chunk_id: irrelevant},
        )

    result = step(context, plan, search_provider=provider)
    assert calls == [plan]
    assert result.decision is StepDecision.EXECUTED
    assert result.progress.kind is ProgressKind.CANDIDATES_ONLY
    (candidate,) = result.observed.candidates
    assert result.progress.unverified_candidate_ids == (candidate.evidence_id,)
    assert result.context.answer == context.answer
    assert result.context.evidence[candidate.evidence_id] == candidate
    assert not result.budget.result.supporting_evidence_ids
    assert result.receipt.attempt.found_evidence_ids == [candidate.evidence_id]


def test_controlled_search_accepts_supported_revision_and_audits_malformed_response():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    plan = plan_search_chunks(context, oid)
    chunk = search_chunk(context, 2, 4)
    success = step(
        context,
        plan,
        search_provider=lambda request: SearchChunksBatch(
            request.scope,
            request.request,
            (ranked(request, chunk),),
            {chunk.chunk_id: chunk},
        ),
    )
    assert success.budget.result.status is EvidenceStatus.SATISFIED
    assert success.context.answer == success.observed.candidate_answer
    assert success.context.review.previous_answer_id == context.answer.answer_id
    assert (
        success.receipt.attempt.found_evidence_ids[0]
        in success.budget.result.supporting_evidence_ids
    )

    malformed = step(context, plan, search_provider=lambda request: {"wrong": request})
    assert malformed.progress.kind is ProgressKind.UNCHANGED
    assert malformed.context.answer == context.answer
    assert malformed.budget.attempts_used == 1
    assert malformed.observed.batch is None
    assert "invalid evidence" in malformed.observed.result.reason


def test_controlled_follow_reverifies_and_accepts_same_answer_on_improved_graph():
    context, obligation, edge, _ = follow_fixture(cross_file=True)
    oid = obligation.obligation_id
    plan = plan_follow_graph(context, oid)
    followed = step(
        context,
        plan,
        oid=oid,
        follower=lambda req: FollowGraphBatch(req.scope, (edge,)),
    )
    assert followed.progress.kind is ProgressKind.SATISFIED
    assert followed.budget.result.status is EvidenceStatus.SATISFIED
    assert followed.context.answer == context.answer
    assert tuple(followed.context.relationships) == (edge,)
    assert tuple(context.relationships) != (edge,)
    assert followed.receipt.attempt.action is RecoveryAction.FOLLOW_GRAPH
    assert not followed.receipt.attempt.found_evidence_ids


@pytest.mark.parametrize(
    "declaration",
    [AvailabilityObservation.AVAILABLE, AvailabilityObservation.UNAVAILABLE],
)
def test_controlled_runtime_never_promotes_observations_to_support(declaration):
    context, obligation, plan = runtime_fixture(negative=True)
    result = step(
        context,
        plan,
        oid=obligation.obligation_id,
        run_record_provider=lambda request: runtime_batch(request, declaration),
    )
    assert result.decision is StepDecision.EXECUTED
    assert result.progress.kind is ProgressKind.UNCHANGED
    assert result.observed.batch.observations[0].observation is declaration
    assert result.budget.result.status is EvidenceStatus.MISSING
    assert not result.budget.result.supporting_evidence_ids
    assert result.receipt.attempt.action is RecoveryAction.CHECK_RUN_RECORD
    retry = step(
        context,
        plan,
        oid=obligation.obligation_id,
        history=result.history,
        retry=RetryAuthorization(result.receipt, context),
        run_record_provider=unexpected,
    )
    assert retry.decision is StepDecision.RETRY_REJECTED


def test_controlled_regression_rejects_graph_that_breaks_another_verified_obligation():
    base = billing_context()
    recovered = retrieve(base)
    guarded = revise_billing(
        base,
        recovered.candidate_answer.claims,
        evidence=base.evidence | {recovered.candidate.evidence_id: recovered.candidate},
    )
    (edge,) = guarded.relationships
    guard, runtime = (item.obligation for item in guarded.review.obligations)
    call = EvidenceObligation(
        obligation_id=UUID(int=503),
        query_id=guarded.query.query_id,
        kind="call_target",
        requirement="Identify which function charge calls.",
    )
    fragment = "charge() calls send()."
    index = len(guarded.answer.claims)
    answer = guarded.answer.model_copy(
        update={
            "claims": [
                *guarded.answer.claims,
                AnswerClaim(
                    text=fragment, evidence_ids=[recovered.candidate.evidence_id]
                ),
            ]
        }
    )
    declaration = Proposition(
        answer.answer_id,
        index,
        call.obligation_id,
        fragment,
        edge.source_id,
        edge.site,
        edge.target_id,
        "send",
        "send",
    )
    slots = [slot for entry in guarded.review.claims for slot in entry.slots]
    slots.append(
        reviewed.slot(
            guarded.query, answer, index, 0, fragment, [reviewed.assoc(declaration)]
        )
    )
    unresolved = edge.model_copy(
        update={"target_id": None, "resolution": Resolution.UNRESOLVED}
    )
    context = recheck(
        guarded,
        answer=answer,
        previous_answer=base.answer,
        propositions=slots,
        relationships=(unresolved,),
        obligations=ObligationBatch(
            query_id=guarded.query.query_id,
            revision=guarded.query.revision,
            obligations=(guard, runtime, call),
        ),
    )
    assert context.review.obligations[0].summary.state is ReviewState.SUPPORTED
    plan = plan_follow_graph(context, call.obligation_id)
    broken = edge.model_copy(update={"conditions": []})
    result = step(
        context,
        plan,
        oid=call.obligation_id,
        follower=lambda req: FollowGraphBatch(req.scope, (broken,)),
    )
    assert result.decision is StepDecision.REGRESSION_REJECTED
    assert result.regressed_obligations == (guard.obligation_id,)
    assert result.progress.kind is ProgressKind.SATISFIED
    assert result.context.answer == context.answer
    assert result.context.relationships == context.relationships
    assert result.context.review.obligations[0].summary.state is ReviewState.SUPPORTED
    assert result.budget.result.status is EvidenceStatus.MISSING
    assert result.budget.attempts_used == 1
    assert result.history.results[0].attempts == result.observed.result.attempts


def test_controlled_rejects_stale_or_forged_plan_malformed_history_and_provider_before_execution():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(context, oid)
    stale = plan.scope.model_copy(
        update={
            "revision": context.query.revision.model_copy(update={"commit": "c" * 40})
        }
    )
    with pytest.raises(ValueError, match="scope or obligation"):
        step(context, replace(plan, scope=stale), reader=unexpected)
    shifted = replace(plan, location=plan.location.model_copy(update={"start_line": 3}))
    with pytest.raises(ValueError, match="current pinned K4 plan"):
        step(context, shifted, reader=unexpected)
    with pytest.raises(TypeError, match="scoped recovery history"):
        step(context, plan, history={"results": ()}, reader=unexpected)
    with pytest.raises(TypeError, match="retry authorization"):
        step(context, plan, retry=True, reader=unexpected)
    with pytest.raises(TypeError, match="callable provider"):
        step(context, plan_search_chunks(context, oid))


def test_controlled_rejects_retry_proof_for_wrong_prior_scope():
    context = billing_context()
    oid = context.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(context, oid)
    first = step(context, plan, reader=lambda *args, **kwargs: "")
    forged = replace(
        first.receipt,
        scope=first.receipt.scope.model_copy(update={"answer_id": UUID(int=999)}),
        evidence_key=("forged",),
    )
    decision = step(
        context,
        plan,
        history=first.history,
        retry=RetryAuthorization(forged, context),
        reader=unexpected,
    )
    assert decision.decision is StepDecision.RETRY_REJECTED
    assert decision.history == first.history


def test_controlled_retains_other_obligations_when_rebasing_history():
    context = billing_context()
    guard, runtime = (
        row.obligation.obligation_id for row in context.review.obligations
    )
    other = RecoveryResult(
        obligation_id=runtime,
        status=EvidenceStatus.MISSING,
        reason="No runtime evidence.",
    )
    before = SuppliedHistory(scope_of(context), (other,))
    result = step(context, plan_read_source(context, guard), history=before)
    assert result.history.results[0] == other
    assert result.history.results[1].obligation_id == guard
    assert result.history.scope.answer_id != before.scope.answer_id
    assert before.results == (other,)


def test_loop_prefers_exact_read_and_keeps_runtime_uncertainty_open():
    context = billing_context()
    proposals = select_recovery_proposals(context, max_recovery_attempts=2)
    guard = context.review.obligations[0].obligation
    assert [
        (item.obligation_id, item.priority, type(item.plan).__name__)
        for item in proposals
    ] == [
        (guard.obligation_id, 0, "ReadSourcePlan"),
        (guard.obligation_id, 2, "SearchChunksPlan"),
    ]
    run = run_recovery_loop(
        context,
        max_recovery_attempts=2,
        max_total_attempts=2,
        max_proposals=4,
    )
    # The guard obligation is satisfied, while the separate runtime obligation
    # remains unassociated/omitted because no exact run identity was supplied.
    assert run.stop is LoopStop.NO_ELIGIBLE_ACTION
    assert run.attempts_executed == 1
    assert run.proposals_considered == 1
    assert run.steps[0].receipt.attempt.action is RecoveryAction.READ_SOURCE
    assert run.context.answer.answer_id != context.answer.answer_id
    assert run.context.review.previous_answer_id == context.answer.answer_id
    assert run.history.results[0].status is EvidenceStatus.SATISFIED
    assert len(run.history.results) == 1
    assert (
        run.context.diagnosis.obligations[1].review.summary.state is ReviewState.OMITTED
    )


def test_selector_follows_only_an_independently_planned_call_occurrence():
    open_call, obligation, _, _ = follow_fixture()
    proposals = select_recovery_proposals(open_call, max_recovery_attempts=2)
    follow = next(item for item in proposals if isinstance(item.plan, FollowGraphPlan))
    assert follow.obligation_id == obligation.obligation_id
    assert follow.priority == 1

    ambiguous, ambiguous_obligation, _, _ = follow_fixture(mode="edge_ambiguous")
    ambiguous_proposals = select_recovery_proposals(ambiguous, max_recovery_attempts=2)
    assert all(
        not isinstance(item.plan, FollowGraphPlan)
        for item in ambiguous_proposals
        if item.obligation_id == ambiguous_obligation.obligation_id
    )


def test_selector_omits_unplannable_targets_and_accepts_supplied_run_identity():
    source_gap = billing_context(ambiguous=True)
    source_plans = select_recovery_proposals(source_gap, max_recovery_attempts=2)
    assert all(not isinstance(item.plan, ReadSourcePlan) for item in source_plans)

    absent_edge, absent_obligation, _, _ = follow_fixture(mode="edge_ambiguous")
    graph_plans = select_recovery_proposals(absent_edge, max_recovery_attempts=2)
    assert all(
        not isinstance(item.plan, FollowGraphPlan)
        for item in graph_plans
        if item.obligation_id == absent_obligation.obligation_id
    )

    runtime, obligation, target = runtime_fixture()
    runtime_plans = select_recovery_proposals(
        runtime,
        max_recovery_attempts=2,
        known_run_targets={obligation.obligation_id: (target,)},
    )
    run_plan = next(
        item for item in runtime_plans if isinstance(item.plan, RunRecordPlan)
    )
    assert run_plan.obligation_id == obligation.obligation_id
    assert run_plan.priority == 3


def test_loop_continues_to_another_obligation_after_irrelevant_candidate():
    context = billing_context()
    guard, runtime = (item.obligation for item in context.review.obligations)
    irrelevant = search_chunk(context, 6, 7)
    run = run_recovery_loop(
        context,
        max_recovery_attempts=1,
        max_total_attempts=2,
        max_proposals=4,
        reader=lambda *args, **kwargs: "",
        search_provider=lambda plan: SearchChunksBatch(
            plan.scope,
            plan.request,
            (ranked(plan, irrelevant),),
            {irrelevant.chunk_id: irrelevant},
        ),
    )
    assert run.stop is LoopStop.BUDGET_EXHAUSTED
    assert run.attempts_executed == 1 and run.proposals_considered == 1
    assert run.context.review.obligations[0].obligation == guard
    assert run.context.review.obligations[1].obligation == runtime
    assert run.context.review.obligations[0].summary.state is ReviewState.OPEN
    assert run.context.answer == context.answer
    assert run.history.results[0].attempts[0].action is RecoveryAction.READ_SOURCE


def test_loop_honors_proposal_and_total_attempt_caps():
    context = billing_context()
    no_proposals = run_recovery_loop(
        context,
        max_recovery_attempts=2,
        max_total_attempts=2,
        max_proposals=0,
        reader=unexpected,
    )
    assert no_proposals.stop is LoopStop.PROPOSAL_LIMIT
    assert no_proposals.proposals_considered == no_proposals.attempts_executed == 0
    none = run_recovery_loop(
        context,
        max_recovery_attempts=2,
        max_total_attempts=0,
        max_proposals=2,
        reader=unexpected,
    )
    assert none.stop is LoopStop.ATTEMPT_LIMIT
    assert none.proposals_considered == none.attempts_executed == 0

    prior = retrieve(context, reader=lambda *args, **kwargs: "")
    history = SuppliedHistory(prior.plan.scope, (prior.result,))
    spent = run_recovery_loop(
        context,
        max_recovery_attempts=1,
        max_total_attempts=3,
        max_proposals=3,
        history=history,
        reader=unexpected,
    )
    assert spent.stop is LoopStop.BUDGET_EXHAUSTED
    assert spent.attempts_executed == 0
    assert spent.history == history


def test_loop_stops_satisfied_empty_inventory_without_using_budget():
    context = billing_context()
    empty_review = review_answer(
        context.query,
        context.answer,
        obligations=(),
        propositions=(),
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
        nodes=context.nodes,
        symbols=context.symbols,
        relationships=context.relationships,
    )
    empty_diagnosis = diagnose_review(
        empty_review,
        query=context.query,
        answer=context.answer,
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
    )
    empty = replace(context, review=empty_review, diagnosis=empty_diagnosis)
    run = run_recovery_loop(
        empty,
        max_recovery_attempts=0,
        max_total_attempts=0,
        max_proposals=0,
        reader=unexpected,
    )
    assert run.stop is LoopStop.NO_OBLIGATIONS
    assert run.attempts_executed == run.proposals_considered == 0
    assert run.steps == ()


def test_terminal_stop_distinguishes_satisfaction_unavailability_and_open_work():
    first, second = UUID(int=710), UUID(int=711)
    assert _terminal_stop(()) is LoopStop.NO_OBLIGATIONS
    assert _terminal_stop(((first, EvidenceStatus.SATISFIED),)) is LoopStop.SATISFIED
    assert (
        _terminal_stop(((first, EvidenceStatus.UNAVAILABLE),)) is LoopStop.UNAVAILABLE
    )
    assert (
        _terminal_stop(
            (
                (first, EvidenceStatus.SATISFIED),
                (second, EvidenceStatus.UNAVAILABLE),
            )
        )
        is LoopStop.UNAVAILABLE
    )
    assert (
        _terminal_stop(
            (
                (first, EvidenceStatus.SATISFIED),
                (second, EvidenceStatus.MISSING),
            )
        )
        is None
    )


def test_blocked_target_reopens_for_changed_context_but_executed_target_stays_blocked():
    context = billing_context()
    rewrapped = revise_billing(context, context.answer.claims)
    obligation_id = context.review.obligations[0].obligation.obligation_id
    proposal = next(
        item
        for item in select_recovery_proposals(context, max_recovery_attempts=3)
        if item.obligation_id == obligation_id and isinstance(item.plan, ReadSourcePlan)
    )
    identity, original_key = _proposal_target_state(context, proposal)
    rewrapped_proposal = next(
        item
        for item in select_recovery_proposals(rewrapped, max_recovery_attempts=3)
        if item.obligation_id == obligation_id and isinstance(item.plan, ReadSourcePlan)
    )
    rewrapped_identity, rewrapped_key = _proposal_target_state(
        rewrapped, rewrapped_proposal
    )
    assert rewrapped.answer.answer_id != context.answer.answer_id
    assert rewrapped_identity == identity and rewrapped_key == original_key
    rejected = {identity: original_key}
    assert _target_blocked(identity, original_key, set(), rejected)
    assert _target_blocked(identity, rewrapped_key, set(), rejected)

    chunk = search_chunk(context, 6, 7)
    fetched = recover_search_chunks(
        context,
        obligation_id,
        max_recovery_attempts=1,
        provider=lambda request: SearchChunksBatch(
            request.scope,
            request.request,
            (ranked(request, chunk),),
            {chunk.chunk_id: chunk},
        ),
    )
    candidate = fetched.candidates[0]
    changed = revise_billing(
        context,
        fetched.candidate_answer.claims,
        evidence=context.evidence | {candidate.evidence_id: candidate},
    )
    changed_proposal = next(
        item
        for item in select_recovery_proposals(changed, max_recovery_attempts=3)
        if item.obligation_id == obligation_id and isinstance(item.plan, ReadSourcePlan)
    )
    changed_identity, changed_key = _proposal_target_state(changed, changed_proposal)
    assert changed_identity == identity and changed_key != original_key
    assert not _target_blocked(identity, changed_key, set(), rejected)
    assert _target_blocked(identity, changed_key, {identity}, rejected)


def test_loop_rejects_k4_result_without_one_consecutive_attempt(monkeypatch):
    from src.eere import correction

    context = billing_context()
    obligation_id = context.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(context, obligation_id)
    malformed = ReadSourceOutcome(
        RecoveryResult(
            obligation_id=obligation_id,
            status=EvidenceStatus.MISSING,
            reason="Provider did not return a valid attempt record.",
        ),
        plan,
    )
    monkeypatch.setattr(
        correction, "recover_read_source", lambda *args, **kwargs: malformed
    )
    with pytest.raises(ValueError, match="exactly one consecutive attempt"):
        run_recovery_loop(
            context,
            max_recovery_attempts=2,
            max_total_attempts=2,
            max_proposals=2,
            reader=lambda *args, **kwargs: "unused",
        )


def test_loop_deterministic_order_replay_and_runtime_uncertainty():
    first = billing_context()
    second = billing_context()
    assert select_recovery_proposals(
        first, max_recovery_attempts=2
    ) == select_recovery_proposals(second, max_recovery_attempts=2)
    run_a = run_recovery_loop(
        first, max_recovery_attempts=2, max_total_attempts=3, max_proposals=4
    )
    run_b = run_recovery_loop(
        second, max_recovery_attempts=2, max_total_attempts=3, max_proposals=4
    )
    assert run_a == run_b
    runtime, runtime_obligation, _ = runtime_fixture(negative=True)
    unresolved = run_recovery_loop(
        runtime,
        max_recovery_attempts=1,
        max_total_attempts=2,
        max_proposals=4,
    )
    assert unresolved.stop is LoopStop.NO_ELIGIBLE_ACTION
    assert unresolved.attempts_executed == 0
    assert unresolved.history.results == ()
    assert runtime_obligation.kind.value == "runtime_observation"


def test_loop_skips_satisfied_rows_and_never_repeats_duplicate_plans():
    context, _obligation, _, _ = follow_fixture(mode="supported")
    completed = run_recovery_loop(
        context,
        max_recovery_attempts=0,
        max_total_attempts=0,
        max_proposals=0,
        follower=unexpected,
    )
    assert completed.stop is LoopStop.SATISFIED and completed.steps == ()

    unresolved = billing_context()
    oid = unresolved.review.obligations[0].obligation.obligation_id
    attempted = recover_read_source(
        unresolved, oid, max_recovery_attempts=2, reader=lambda *a, **k: ""
    )
    history = SuppliedHistory(attempted.plan.scope, (attempted.result,))
    proposals = select_recovery_proposals(
        unresolved, max_recovery_attempts=2, history=history
    )
    assert proposals
    assert all(item.plan.target != attempted.plan.target for item in proposals)
    rerun = run_recovery_loop(
        unresolved,
        max_recovery_attempts=2,
        max_total_attempts=2,
        max_proposals=4,
        history=history,
        reader=unexpected,
        search_provider=lambda plan: SearchChunksBatch(
            plan.scope, plan.request, (), {}
        ),
    )
    assert rerun.attempts_executed == 1
    assert rerun.history.results[0].attempts[0].action is RecoveryAction.READ_SOURCE
    assert rerun.history.results[0].attempts[1].action is RecoveryAction.SEARCH_CHUNKS
    assert (
        rerun.history.results[0].attempts[0].target
        != rerun.history.results[0].attempts[1].target
    )


def test_loop_moves_to_next_action_after_retry_authorization_is_rejected():
    context = billing_context()
    obligation_id = context.review.obligations[0].obligation.obligation_id
    plan = plan_read_source(context, obligation_id)
    first = execute_recovery_step(
        context,
        obligation_id,
        plan,
        max_recovery_attempts=3,
        reader=lambda *args, **kwargs: "",
    )
    # The same evidence context cannot authorize this repeated read. SEARCH is a
    # distinct eligible target and must still be considered by the bounded loop.
    run = run_recovery_loop(
        context,
        max_recovery_attempts=3,
        max_total_attempts=2,
        max_proposals=3,
        history=first.history,
        retry_authorizations=(RetryAuthorization(first.receipt, context),),
        reader=unexpected,
        search_provider=lambda request: SearchChunksBatch(
            request.scope, request.request, (), {}
        ),
    )
    assert [step.decision for step in run.steps] == [
        StepDecision.RETRY_REJECTED,
        StepDecision.EXECUTED,
    ]
    assert run.attempts_executed == 1
    assert run.history.results[0].attempts[-1].action is RecoveryAction.SEARCH_CHUNKS


def test_proposal_selector_rejects_malformed_bounds_and_retry_records():
    context = billing_context()
    with pytest.raises(ValueError, match="recovery budget"):
        select_recovery_proposals(context, max_recovery_attempts=True)
    for max_hits in (0, True):
        with pytest.raises(ValueError, match="max_hits"):
            select_recovery_proposals(
                context, max_recovery_attempts=1, max_hits=max_hits
            )
    with pytest.raises(TypeError, match="retry authorizations"):
        select_recovery_proposals(
            context, max_recovery_attempts=1, retry_authorizations=(object(),)
        )


@pytest.mark.parametrize("value", [True, -1, 1.5, "2"])
def test_loop_rejects_malformed_global_limits(value):
    context = billing_context()
    with pytest.raises(ValueError, match="max_total_attempts"):
        run_recovery_loop(
            context,
            max_recovery_attempts=2,
            max_total_attempts=value,
            max_proposals=2,
            reader=unexpected,
        )
    with pytest.raises(ValueError, match="max_proposals"):
        run_recovery_loop(
            context,
            max_recovery_attempts=2,
            max_total_attempts=2,
            max_proposals=value,
            reader=unexpected,
        )
