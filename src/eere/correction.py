"""Account for recovery attempts, repeated targets, and verified progress."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import UUID

from pydantic import NonNegativeInt, PositiveInt, TypeAdapter

from src.eere.diagnosis import (
    SuppliedHistory,
    diagnose_review,
    project_recovery_results,
)
from src.eere.diagnostic_types import (
    CitationGap,
    GuardGap,
    MissingRuntime,
    OccurrenceGap,
    OpenBinding,
    Scope,
)
from src.eere.recovery import (
    FollowGraphBatch,
    FollowGraphOutcome,
    FollowGraphPlan,
    ReadSourceOutcome,
    ReadSourcePlan,
    RecoveryContext,
    RunRecordBatch,
    RunRecordOutcome,
    RunRecordPlan,
    SearchChunksBatch,
    SearchChunksOutcome,
    SearchChunksPlan,
    _candidate_graph,
    _replay_original,
    plan_check_run_record,
    plan_follow_graph,
    plan_read_source,
    plan_search_chunks,
    recover_check_run_record,
    recover_follow_graph,
    recover_read_source,
    recover_search_chunks,
)
from src.eere.review import ReviewState
from src.eere.verification import Decision, Proposition, PropositionJudgment
from src.schemas.recovery import (
    EvidenceStatus,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryResult,
)
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    read_source_span,
    validate_location,
)


class BudgetDecision(StrEnum):
    MAY_ATTEMPT = "may_attempt"
    SATISFIED = "satisfied"
    UNAVAILABLE = "unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NO_ELIGIBLE_ACTION = "no_eligible_action"


_TERMINAL_STATUS = {
    EvidenceStatus.SATISFIED: BudgetDecision.SATISFIED,
    EvidenceStatus.UNAVAILABLE: BudgetDecision.UNAVAILABLE,
}


@dataclass(frozen=True)
class BudgetAssessment:
    """An accounting snapshot for one obligation in the currently reviewed answer."""

    scope: Scope
    history_scope: Scope | None
    result: RecoveryResult
    decision: BudgetDecision
    max_recovery_attempts: int
    attempts_used: int

    @property
    def remaining_attempts(self) -> int:
        return self.max_recovery_attempts - self.attempts_used


def assess_recovery_budget(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    max_recovery_attempts: int,
    action_eligible: bool,
    history: SuppliedHistory | None = None,
) -> BudgetAssessment:
    """Assess one obligation without selecting, reserving, or executing an action.

    Pass eligibility from the caller's planning step. Historical results supply
    attempt records, while the current K3 projection determines evidence status.
    """
    if type(max_recovery_attempts) is not int or max_recovery_attempts < 0:
        raise ValueError("recovery budget must be a nonnegative integer")
    if type(action_eligible) is not bool:
        raise TypeError("action eligibility must be a boolean")
    if history is not None and (
        not isinstance(history, SuppliedHistory)
        or not isinstance(history.scope, Scope)
        or not isinstance(history.results, tuple)
        or any(not isinstance(record, RecoveryResult) for record in history.results)
    ):
        raise TypeError("expected scoped recovery history with a tuple of results")

    projection = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
        history=history,
        history_budget=max_recovery_attempts,
    )
    current = next(
        (item for item in projection.results if item.obligation_id == obligation_id),
        None,
    )
    if current is None:
        raise ValueError("unknown recovery obligation")
    saved = projection.history
    prior = next(
        (
            item
            for item in (saved.results if saved else ())
            if item.obligation_id == obligation_id
        ),
        None,
    )
    attempts = prior.attempts if prior else []
    used = len(attempts)

    decision = _TERMINAL_STATUS.get(current.status)
    if decision is None:
        if used == max_recovery_attempts:
            decision = BudgetDecision.BUDGET_EXHAUSTED
        elif not action_eligible:
            decision = BudgetDecision.NO_ELIGIBLE_ACTION
        else:
            decision = BudgetDecision.MAY_ATTEMPT

    return BudgetAssessment(
        scope=Scope(
            query_id=context.query.query_id,
            revision=context.query.revision,
            answer_id=context.answer.answer_id,
        ),
        history_scope=saved.scope if prior else None,
        result=RecoveryResult(
            obligation_id=current.obligation_id,
            status=current.status,
            reason=current.reason,
            supporting_evidence_ids=current.supporting_evidence_ids,
            attempts=attempts,
        ),
        decision=decision,
        max_recovery_attempts=max_recovery_attempts,
        attempts_used=used,
    )


@dataclass(frozen=True)
class ActionTarget:
    """Identity of a request, independent of answer wrappers and JSON formatting."""

    revision: CommitRef
    obligation_id: UUID
    action: RecoveryAction
    selector: tuple[str | int, ...]


@dataclass(frozen=True)
class DuplicateAssessment:
    target: ActionTarget
    matching_attempt_numbers: tuple[int, ...]
    budget: BudgetAssessment


_READ_TARGET = TypeAdapter(tuple[str, str, SourceID, str, PositiveInt, PositiveInt])
_FOLLOW_TARGET = TypeAdapter(
    tuple[str, str, SourceID, SourceID, PositiveInt, PositiveInt, str]
)
_SEARCH_TARGET = TypeAdapter(
    tuple[UUID, UUID, str, str, NonNegativeInt, NonNegativeInt, UUID, str, PositiveInt]
)
_PLAN_ACTIONS = {
    ReadSourcePlan: RecoveryAction.READ_SOURCE,
    FollowGraphPlan: RecoveryAction.FOLLOW_GRAPH,
    SearchChunksPlan: RecoveryAction.SEARCH_CHUNKS,
    RunRecordPlan: RecoveryAction.CHECK_RUN_RECORD,
}


def _target_identity(scope, obligation_id, action, serialized):
    revision = scope.revision
    if action == RecoveryAction.READ_SOURCE:
        repo, commit, file_id, path, start, end = _READ_TARGET.validate_json(
            serialized, strict=True
        )
        SourceLocation(file_id=file_id, start_line=start, end_line=end)
        selector = (file_id, path, start, end)
    elif action == RecoveryAction.FOLLOW_GRAPH:
        repo, commit, caller, file_id, start, end, spelling = (
            _FOLLOW_TARGET.validate_json(serialized, strict=True)
        )
        SourceLocation(file_id=file_id, start_line=start, end_line=end)
        if not spelling.strip():
            raise ValueError("graph recovery target requires a call spelling")
        selector = (caller, file_id, start, end, spelling)
    elif action == RecoveryAction.SEARCH_CHUNKS:
        query_id, _, repo, commit, _, _, oid, text, max_hits = (
            _SEARCH_TARGET.validate_json(serialized, strict=True)
        )
        if query_id != scope.query_id or oid != obligation_id or not text.strip():
            raise ValueError("search target differs from its query or obligation")
        selector = (text, max_hits)
    else:
        record = RunRecordPlan.model_validate_json(serialized)
        repo, commit = record.revision.repo_id, record.revision.commit
        if record.query_id != scope.query_id or record.obligation_id != obligation_id:
            raise ValueError("run record target differs from its query or obligation")
        selector = (
            record.resource.producer,
            record.resource.run_id,
            record.resource.record_id,
        )
    if (repo, commit) != (revision.repo_id, revision.commit):
        raise ValueError("recovery target belongs to another revision")
    if action == RecoveryAction.READ_SOURCE:
        SourceFile.check_path(path)
        if file_id != revision.file_id_for(path):
            raise ValueError("read target file identity does not match its pinned path")
    return ActionTarget(revision, obligation_id, action, selector)


def _check_replayed_support(context):
    if _replay_original(context) != context.review:
        raise ValueError("review does not match replayed K2 support")


def assess_duplicate_attempt(
    context: RecoveryContext,
    obligation_id: UUID,
    plan: ReadSourcePlan | FollowGraphPlan | SearchChunksPlan | RunRecordPlan,
    *,
    max_recovery_attempts: int,
    history: SuppliedHistory | None = None,
) -> DuplicateAssessment:
    """Find equivalent executed requests and leave retry policy to the caller."""
    action = _PLAN_ACTIONS.get(type(plan))
    if action is None:
        raise TypeError("expected a K4 recovery plan")
    budget = assess_recovery_budget(
        context,
        obligation_id,
        max_recovery_attempts=max_recovery_attempts,
        action_eligible=True,
        history=history,
    )
    if isinstance(plan, RunRecordPlan):
        plan_scope = Scope(
            query_id=plan.query_id, revision=plan.revision, answer_id=plan.answer_id
        )
        planned_obligation = plan.obligation_id
    else:
        plan_scope = plan.scope
        planned_obligation = plan.row.obligation_id
    if plan_scope != budget.scope or planned_obligation != obligation_id:
        raise ValueError("plan belongs to another scope or obligation")
    if isinstance(plan, ReadSourcePlan):
        if plan.file.revision != budget.scope.revision:
            raise ValueError("read target belongs to another revision")
        validate_location(plan.location, plan.file)
    if isinstance(plan, SearchChunksPlan) and (
        plan.request.query_id != budget.scope.query_id
        or plan.request.revision != budget.scope.revision
    ):
        raise ValueError("search request belongs to another query or revision")

    target = _target_identity(budget.scope, obligation_id, action, plan.target)
    matches = tuple(
        attempt.attempt_no
        for attempt in budget.result.attempts
        if _target_identity(budget.scope, obligation_id, attempt.action, attempt.target)
        == target
    )
    _check_replayed_support(context)
    return DuplicateAssessment(target, matches, budget)


class ProgressKind(StrEnum):
    UNCHANGED = "unchanged"
    CANDIDATES_ONLY = "candidates_only"
    CONDITIONAL_SUPPORT = "conditional_support"
    VERIFIED_PROGRESS = "verified_progress"
    SATISFIED = "satisfied"
    REGRESSED = "regressed"


@dataclass(frozen=True)
class ProgressAssessment:
    kind: ProgressKind
    before: BudgetAssessment
    after: BudgetAssessment
    new_candidate_ids: tuple[SourceID, ...]
    unverified_candidate_ids: tuple[SourceID, ...]
    new_graph_candidate_ids: tuple[SourceID, ...]
    added_verified_assertions: int
    lost_verified_assertions: int
    added_conditional_assertions: int


def _assertion_key(proposition):
    # Answer IDs, citation IDs and presentation text are not the reviewed assertion.
    site = (proposition.owner_id, proposition.site, proposition.call_spelling)
    if isinstance(proposition, Proposition):
        return (
            *site,
            proposition.claimed_symbol_id,
            proposition.claimed_qualified_name,
        )
    return (*site, proposition.conditions)


@dataclass
class _ProgressInputs:
    verified: set[tuple[object, ...]]
    conditional: set[tuple[object, ...]]
    supporting_ids: set[SourceID]
    citations: dict[SourceID, None]
    graph_candidates: dict[SourceID, None]


def _progress_inputs(context, obligation):
    checked = _ProgressInputs(set(), set(), set(), {}, {})
    conflicts = {
        key
        for conflict in context.review.conflicts
        for key in (conflict.first, conflict.second)
    }
    for row in obligation.summary.rows:
        leaf = row.leaf
        claim = context.answer.claims[row.key.claim_index]
        checked.citations.update(dict.fromkeys(claim.evidence_ids))
        if isinstance(leaf, PropositionJudgment):
            for occurrence in leaf.occurrences:
                checked.graph_candidates.update(dict.fromkeys(occurrence.candidate_ids))
        if leaf.decision == Decision.SUPPORTED and row.key not in conflicts:
            key = _assertion_key(leaf.associations[0])
            if row.alternative_group is None:
                checked.verified.add(key)
            else:
                checked.conditional.add(key)
            checked.supporting_ids.update(leaf.supporting_ids)
    return checked


def compare_recovery_progress(
    before: RecoveryContext,
    after: RecoveryContext,
    obligation_id: UUID,
    *,
    max_recovery_attempts: int,
    before_history: SuppliedHistory | None = None,
    after_history: SuppliedHistory | None = None,
) -> ProgressAssessment:
    """Compare replayed K2/K3 states and append-only history for one obligation."""
    if before.query != after.query:
        raise ValueError(
            "progress comparison requires the same pinned query and revision"
        )
    if before.answer.answer_id == after.answer.answer_id:
        valid_lineage = (
            before.answer == after.answer
            and before.review.previous_answer_id == after.review.previous_answer_id
        )
    else:
        valid_lineage = after.review.previous_answer_id == before.answer.answer_id
    if not valid_lineage:
        raise ValueError(
            "progress comparison requires unchanged or directly revised answer lineage"
        )
    old, new = (
        assess_recovery_budget(
            context,
            obligation_id,
            max_recovery_attempts=max_recovery_attempts,
            action_eligible=False,
            history=history,
        )
        for context, history in ((before, before_history), (after, after_history))
    )
    before_obligation, after_obligation = (
        next(
            item
            for item in context.review.obligations
            if item.obligation.obligation_id == obligation_id
        )
        for context in (before, after)
    )
    if before_obligation.obligation != after_obligation.obligation:
        raise ValueError("progress comparison requires the same obligation")
    if new.result.attempts[: old.attempts_used] != old.result.attempts:
        raise ValueError("progress comparison requires append-only attempt history")
    for attempt in new.result.attempts:
        _target_identity(new.scope, obligation_id, attempt.action, attempt.target)
    for context in (before, after):
        _check_replayed_support(context)

    first = _progress_inputs(before, before_obligation)
    last = _progress_inputs(after, after_obligation)
    known = set(before.evidence) | {
        eid for attempt in old.result.attempts for eid in attempt.found_evidence_ids
    }
    candidates = dict.fromkeys(
        eid
        for attempt in new.result.attempts[old.attempts_used :]
        for eid in attempt.found_evidence_ids
    )
    candidates.update(last.citations)
    new_ids = tuple(eid for eid in candidates if eid not in known)
    unverified = tuple(eid for eid in new_ids if eid not in last.supporting_ids)
    graph_ids = tuple(
        eid for eid in last.graph_candidates if eid not in first.graph_candidates
    )
    added = last.verified - first.verified
    lost = first.verified - last.verified
    conditional = last.conditional - first.conditional - last.verified

    if lost or (
        old.result.status == EvidenceStatus.SATISFIED
        and new.result.status != EvidenceStatus.SATISFIED
    ):
        kind = ProgressKind.REGRESSED
    elif (
        new.result.status == EvidenceStatus.SATISFIED
        and old.result.status != EvidenceStatus.SATISFIED
    ):
        kind = ProgressKind.SATISFIED
    elif added:
        kind = ProgressKind.VERIFIED_PROGRESS
    elif conditional:
        kind = ProgressKind.CONDITIONAL_SUPPORT
    elif new_ids or graph_ids:
        kind = ProgressKind.CANDIDATES_ONLY
    else:
        kind = ProgressKind.UNCHANGED

    return ProgressAssessment(
        kind,
        old,
        new,
        new_ids,
        unverified,
        graph_ids,
        len(added),
        len(lost),
        len(conditional),
    )


_Plan = ReadSourcePlan | FollowGraphPlan | SearchChunksPlan | RunRecordPlan
_Outcome = (
    ReadSourceOutcome | FollowGraphOutcome | SearchChunksOutcome | RunRecordOutcome
)


class StepDecision(StrEnum):
    STOPPED = "stopped"
    DUPLICATE_SKIPPED = "duplicate_skipped"
    RETRY_REJECTED = "retry_rejected"
    EXECUTED = "executed"
    PROVIDER_FAILED = "provider_failed"
    REGRESSION_REJECTED = "regression_rejected"


@dataclass(frozen=True)
class ExecutionReceipt:
    """Bind a K4 attempt to the reviewed evidence context at invocation."""

    scope: Scope
    target: ActionTarget
    attempt: RecoveryAttempt
    evidence_key: tuple[object, ...]


@dataclass(frozen=True)
class RetryAuthorization:
    """Explicitly request a retry with proof from the latest equivalent execution."""

    receipt: ExecutionReceipt
    previous_context: RecoveryContext


@dataclass(frozen=True)
class ControlledRecoveryStep:
    decision: StepDecision
    context: RecoveryContext
    budget: BudgetAssessment
    history: SuppliedHistory
    progress: ProgressAssessment | None = None
    observed: _Outcome | None = None
    receipt: ExecutionReceipt | None = None
    regressed_obligations: tuple[UUID, ...] = ()


@dataclass(frozen=True)
class RecoveryProposal:
    obligation_id: UUID
    plan: _Plan
    priority: int
    inventory_order: int
    retry: RetryAuthorization | None = None


class LoopStop(StrEnum):
    SATISFIED = "satisfied"
    UNAVAILABLE = "unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"
    NO_ELIGIBLE_ACTION = "no_eligible_action"
    NO_OBLIGATIONS = "no_obligations"
    PROPOSAL_LIMIT = "proposal_limit"
    ATTEMPT_LIMIT = "attempt_limit"


@dataclass(frozen=True)
class CorrectionRun:
    context: RecoveryContext
    history: SuppliedHistory
    steps: tuple[ControlledRecoveryStep, ...]
    proposals_considered: int
    attempts_executed: int
    stop: LoopStop


@dataclass(frozen=True)
class _BudgetedProposal:
    proposal: RecoveryProposal
    budget: BudgetAssessment
    repeat: DuplicateAssessment


def _terminal_stop(states):
    """Return a terminal result only when the current inventory proves one."""
    if not states:
        return LoopStop.NO_OBLIGATIONS
    statuses = tuple(status for _, status in states)
    if not all(
        status in (EvidenceStatus.SATISFIED, EvidenceStatus.UNAVAILABLE)
        for status in statuses
    ):
        return None
    if any(status == EvidenceStatus.UNAVAILABLE for status in statuses):
        return LoopStop.UNAVAILABLE
    return LoopStop.SATISFIED


def _proposal_target_state(context, proposal):
    action = _PLAN_ACTIONS[type(proposal.plan)]
    scope = Scope(
        query_id=context.query.query_id,
        revision=context.query.revision,
        answer_id=context.answer.answer_id,
    )
    identity = (proposal.obligation_id, action, proposal.plan.target)
    target = _target_identity(
        scope, proposal.obligation_id, action, proposal.plan.target
    )
    return identity, _execution_evidence(context, target)


def _target_blocked(identity, evidence_key, executed_targets, rejected_evidence):
    """Block completed targets or rejection repeats in an unchanged evidence context."""
    return (
        identity in executed_targets or rejected_evidence.get(identity) == evidence_key
    )


def select_recovery_proposals(
    context: RecoveryContext,
    *,
    max_recovery_attempts: int,
    history: SuppliedHistory | None = None,
    known_run_targets: dict[UUID, tuple[RunRecordPlan, ...]] | None = None,
    max_hits: int = 8,
    retry_authorizations: tuple[RetryAuthorization, ...] = (),
) -> tuple[RecoveryProposal, ...]:
    """Build a stable queue from the current structured K3 obligation findings."""
    if type(max_recovery_attempts) is not int or max_recovery_attempts < 0:
        raise ValueError("recovery budget must be a nonnegative integer")
    if type(max_hits) is not int or max_hits < 1:
        raise ValueError("max_hits must be a positive integer")
    project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        evidence=context.evidence,
        files=context.files,
        source_texts=context.source_texts,
        history=history,
        history_budget=max_recovery_attempts,
    )
    results = {
        result.obligation_id: result
        for result in (
            project_recovery_results(
                context.diagnosis,
                review=context.review,
                query=context.query,
                answer=context.answer,
                evidence=context.evidence,
                files=context.files,
                source_texts=context.source_texts,
            ).results
        )
    }
    auth_by_target = {}
    for authorization in retry_authorizations:
        if not isinstance(authorization, RetryAuthorization):
            raise TypeError("retry authorizations must be typed records")
        auth_by_target[authorization.receipt.target] = authorization

    proposals = []
    for order, view in enumerate(context.diagnosis.obligations):
        obligation = view.review.obligation
        result = results[obligation.obligation_id]
        if result.status in (EvidenceStatus.SATISFIED, EvidenceStatus.UNAVAILABLE):
            continue
        fact_types = tuple(
            type(context.diagnosis.findings[ref].fact) for ref in view.finding_refs
        )
        candidates = []
        if any(kind is GuardGap or kind is CitationGap for kind in fact_types):
            read = plan_read_source(context, obligation.obligation_id)
            if read is not None:
                candidates.append((0, read))
        if any(kind is OccurrenceGap or kind is OpenBinding for kind in fact_types):
            follow = plan_follow_graph(context, obligation.obligation_id)
            if follow is not None:
                candidates.append((1, follow))
        search = plan_search_chunks(
            context, obligation.obligation_id, max_hits=max_hits
        )
        if search is not None:
            candidates.append((2, search))
        if any(kind is MissingRuntime for kind in fact_types):
            targets = (known_run_targets or {}).get(obligation.obligation_id, ())
            runtime = plan_check_run_record(
                context, obligation.obligation_id, known_targets=targets
            )
            if runtime is not None:
                candidates.append((3, runtime))

        for priority, plan in candidates:
            target_identity = _target_identity(
                Scope(
                    query_id=context.query.query_id,
                    revision=context.query.revision,
                    answer_id=context.answer.answer_id,
                ),
                obligation.obligation_id,
                _PLAN_ACTIONS[type(plan)],
                plan.target,
            )
            authorization = auth_by_target.get(target_identity)
            repeat = assess_duplicate_attempt(
                context,
                obligation.obligation_id,
                plan,
                max_recovery_attempts=max_recovery_attempts,
                history=history,
            )
            if repeat.matching_attempt_numbers and authorization is None:
                continue
            proposals.append(
                RecoveryProposal(
                    obligation.obligation_id, plan, priority, order, authorization
                )
            )
    return tuple(
        sorted(
            proposals,
            key=lambda item: (item.priority, item.inventory_order, item.plan.target),
        )
    )


def _proposal_budget(context, proposal, history, limit):
    budget = assess_recovery_budget(
        context,
        proposal.obligation_id,
        max_recovery_attempts=limit,
        action_eligible=True,
        history=history,
    )
    repeat = assess_duplicate_attempt(
        context,
        proposal.obligation_id,
        proposal.plan,
        max_recovery_attempts=limit,
        history=history,
    )
    return _BudgetedProposal(proposal, budget, repeat)


def run_recovery_loop(
    context: RecoveryContext,
    *,
    max_recovery_attempts: int,
    max_total_attempts: int,
    max_proposals: int,
    history: SuppliedHistory | None = None,
    known_run_targets: dict[UUID, tuple[RunRecordPlan, ...]] | None = None,
    retry_authorizations: tuple[RetryAuthorization, ...] = (),
    reader: Callable[..., str] | None = None,
    follower: Callable[[FollowGraphPlan], FollowGraphBatch] | None = None,
    search_provider: Callable[[SearchChunksPlan], SearchChunksBatch] | None = None,
    run_record_provider: Callable[[RunRecordPlan], RunRecordBatch] | None = None,
) -> CorrectionRun:
    """Execute caller-planned K4 steps with independent attempt and proposal caps."""
    if type(max_total_attempts) is not int or max_total_attempts < 0:
        raise ValueError("max_total_attempts must be nonnegative")
    if type(max_proposals) is not int or max_proposals < 0:
        raise ValueError("max_proposals must be nonnegative")
    current = context
    saved = history or SuppliedHistory(
        Scope(
            query_id=context.query.query_id,
            revision=context.query.revision,
            answer_id=context.answer.answer_id,
        ),
        (),
    )
    steps = []
    considered = 0
    executed = 0
    executed_targets: set[tuple[UUID, RecoveryAction, str]] = set()
    rejected_evidence: dict[tuple[UUID, RecoveryAction, str], tuple] = {}
    while True:
        projection = project_recovery_results(
            current.diagnosis,
            review=current.review,
            query=current.query,
            answer=current.answer,
            evidence=current.evidence,
            files=current.files,
            source_texts=current.source_texts,
            history=saved,
            history_budget=max_recovery_attempts,
        )
        states = tuple(
            (view.review.obligation.obligation_id, result.status)
            for view, result in zip(
                current.diagnosis.obligations, projection.results, strict=True
            )
        )
        stop = _terminal_stop(states)
        if stop is not None:
            break
        proposals = select_recovery_proposals(
            current,
            max_recovery_attempts=max_recovery_attempts,
            history=saved,
            known_run_targets=known_run_targets,
            retry_authorizations=retry_authorizations,
        )
        proposals = tuple(
            proposal
            for proposal in proposals
            if not _target_blocked(
                *_proposal_target_state(current, proposal),
                executed_targets,
                rejected_evidence,
            )
        )
        if not proposals:
            budgets = tuple(
                assess_recovery_budget(
                    current,
                    oid,
                    max_recovery_attempts=max_recovery_attempts,
                    action_eligible=False,
                    history=saved,
                )
                for oid, status in states
                if status == EvidenceStatus.MISSING
            )
            stop = (
                LoopStop.BUDGET_EXHAUSTED
                if budgets
                and all(
                    item.decision == BudgetDecision.BUDGET_EXHAUSTED for item in budgets
                )
                else LoopStop.NO_ELIGIBLE_ACTION
            )
            break
        if considered >= max_proposals:
            stop = LoopStop.PROPOSAL_LIMIT
            break
        if executed >= max_total_attempts:
            stop = LoopStop.ATTEMPT_LIMIT
            break
        ranked = [
            _proposal_budget(current, proposal, saved, max_recovery_attempts)
            for proposal in proposals
        ]
        eligible = [
            item
            for item in ranked
            if item.budget.decision == BudgetDecision.MAY_ATTEMPT
        ]
        if not eligible:
            stop = (
                LoopStop.BUDGET_EXHAUSTED
                if ranked
                and all(
                    item.budget.decision == BudgetDecision.BUDGET_EXHAUSTED
                    for item in ranked
                )
                else LoopStop.NO_ELIGIBLE_ACTION
            )
            break
        chosen = eligible[0].proposal
        considered += 1
        chosen_identity, chosen_evidence_key = _proposal_target_state(current, chosen)
        step_result = execute_recovery_step(
            current,
            chosen.obligation_id,
            chosen.plan,
            max_recovery_attempts=max_recovery_attempts,
            history=saved,
            retry=chosen.retry,
            reader=reader,
            follower=follower,
            search_provider=search_provider,
            run_record_provider=run_record_provider,
        )
        steps.append(step_result)
        if step_result.receipt is not None:
            executed_targets.add(chosen_identity)
            executed += 1
            current, saved = step_result.context, step_result.history
        else:
            rejected_evidence[chosen_identity] = chosen_evidence_key
    return CorrectionRun(current, saved, tuple(steps), considered, executed, stop)


def _expected_plan(context, obligation_id, plan):
    if isinstance(plan, ReadSourcePlan):
        return plan_read_source(context, obligation_id)
    if isinstance(plan, FollowGraphPlan):
        return plan_follow_graph(context, obligation_id)
    if isinstance(plan, SearchChunksPlan):
        return plan_search_chunks(context, obligation_id, max_hits=plan.max_hits)
    return plan_check_run_record(context, obligation_id, known_targets=(plan,))


def _execution_evidence(context, target):
    # Current runtime contracts expose no verified evidence change for an exact run.
    if target.action == RecoveryAction.CHECK_RUN_RECORD:
        return ()
    obligation = next(
        item
        for item in context.review.obligations
        if item.obligation.obligation_id == target.obligation_id
    )
    related_claims = {row.key.claim_index for row in obligation.summary.rows}
    cited = tuple(
        sorted(
            {
                span.evidence.evidence_id
                for index in related_claims
                for span in context.review.claims[index].trace.citations
            }
        )
    )
    if target.action == RecoveryAction.READ_SOURCE:
        return cited, target.selector[0] in context.source_texts
    if target.action == RecoveryAction.FOLLOW_GRAPH:
        caller, file_id, start, end, spelling = target.selector
        location = SourceLocation(file_id=file_id, start_line=start, end_line=end)
        edges = tuple(
            edge.model_dump_json()
            for edge in context.relationships
            if (edge.source_id, edge.site, edge.target_text)
            == (caller, location, spelling)
        )
        return cited, edges
    return (cited,)


def _retry_allowed(context, plan, repeat, evidence_key, retry):
    receipt = retry.receipt
    latest = repeat.budget.result.attempts[repeat.matching_attempt_numbers[-1] - 1]
    if receipt.attempt != latest or receipt.target != repeat.target:
        return False
    if evidence_key == receipt.evidence_key:
        return False
    previous = retry.previous_context
    if (
        receipt.scope.query_id != previous.query.query_id
        or receipt.scope.revision != previous.query.revision
        or receipt.scope.answer_id != previous.answer.answer_id
    ):
        return False
    compare_recovery_progress(
        previous,
        context,
        repeat.target.obligation_id,
        max_recovery_attempts=repeat.budget.max_recovery_attempts,
    )
    previous_plan = _expected_plan(previous, repeat.target.obligation_id, plan)
    return (
        previous_plan is not None
        and previous_plan.target == latest.target
        and _execution_evidence(previous, repeat.target) == receipt.evidence_key
    )


def _step_history(scope, history, result):
    records = {
        item.obligation_id: item for item in (history.results if history else ())
    }
    records[result.obligation_id] = result
    return SuppliedHistory(scope, tuple(records.values()))


def _candidate_context(context, outcome):
    if isinstance(outcome, ReadSourceOutcome):
        candidates = (outcome.candidate,) if outcome.candidate is not None else ()
    elif isinstance(outcome, SearchChunksOutcome):
        candidates = outcome.candidates
    else:
        candidates = ()
    evidence = dict(context.evidence)
    evidence.update((item.evidence_id, item) for item in candidates)
    if outcome.candidate_review is None:
        return replace(context, evidence=evidence)
    if isinstance(outcome, FollowGraphOutcome):
        answer = context.answer
        relationships = _candidate_graph(
            context.relationships, outcome.plan, outcome.found_edges
        )
    else:
        answer = outcome.candidate_answer
        relationships = context.relationships
    return replace(
        context,
        evidence=evidence,
        relationships=relationships,
        answer=answer,
        review=outcome.candidate_review,
        diagnosis=diagnose_review(
            outcome.candidate_review,
            query=context.query,
            answer=answer,
            evidence=evidence,
            files=context.files,
            source_texts=context.source_texts,
        ),
    )


def _regressed_obligations(before, after):
    after_obligations = {
        item.obligation.obligation_id: item for item in after.review.obligations
    }
    regressed = []
    for old in before.review.obligations:
        new = after_obligations[old.obligation.obligation_id]
        if (
            old.summary.state == ReviewState.SUPPORTED
            and new.summary.state != ReviewState.SUPPORTED
        ) or _progress_inputs(before, old).verified - _progress_inputs(
            after, new
        ).verified:
            regressed.append(old.obligation.obligation_id)
    return tuple(regressed)


def execute_recovery_step(
    context: RecoveryContext,
    obligation_id: UUID,
    plan: _Plan | None,
    *,
    max_recovery_attempts: int,
    history: SuppliedHistory | None = None,
    retry: RetryAuthorization | None = None,
    reader: Callable[..., str] | None = None,
    follower: Callable[[FollowGraphPlan], FollowGraphBatch] | None = None,
    search_provider: Callable[[SearchChunksPlan], SearchChunksBatch] | None = None,
    run_record_provider: Callable[[RunRecordPlan], RunRecordBatch] | None = None,
) -> ControlledRecoveryStep:
    """Run at most one caller-selected K4 action and reconcile its verified result."""
    if retry is not None and (
        not isinstance(retry, RetryAuthorization)
        or not isinstance(retry.receipt, ExecutionReceipt)
        or not isinstance(retry.previous_context, RecoveryContext)
    ):
        raise TypeError(
            "expected retry authorization with an execution receipt and prior context"
        )
    if plan is None:
        budget = assess_recovery_budget(
            context,
            obligation_id,
            max_recovery_attempts=max_recovery_attempts,
            action_eligible=False,
            history=history,
        )
        _check_replayed_support(context)
        return ControlledRecoveryStep(
            StepDecision.STOPPED,
            context,
            budget,
            history or SuppliedHistory(budget.scope, ()),
        )
    repeat = assess_duplicate_attempt(
        context,
        obligation_id,
        plan,
        max_recovery_attempts=max_recovery_attempts,
        history=history,
    )
    before = repeat.budget
    original_history = history or SuppliedHistory(before.scope, ())
    if before.decision != BudgetDecision.MAY_ATTEMPT:
        return ControlledRecoveryStep(
            StepDecision.STOPPED, context, before, original_history
        )
    if _expected_plan(context, obligation_id, plan) != plan:
        raise ValueError("selected plan differs from the current pinned K4 plan")
    evidence_key = _execution_evidence(context, repeat.target)
    if repeat.matching_attempt_numbers:
        if retry is None:
            return ControlledRecoveryStep(
                StepDecision.DUPLICATE_SKIPPED, context, before, original_history
            )
        if not _retry_allowed(context, plan, repeat, evidence_key, retry):
            return ControlledRecoveryStep(
                StepDecision.RETRY_REJECTED, context, before, original_history
            )

    common = {"max_recovery_attempts": max_recovery_attempts, "history": history}
    provider_failed = False

    def checked(provider):
        if not callable(provider):
            raise TypeError("selected recovery action requires a callable provider")

        def invoke(*args, **kwargs):
            nonlocal provider_failed
            try:
                return provider(*args, **kwargs)
            except Exception as exc:
                # The callback ran. Let K4 record its normal failed attempt.
                provider_failed = True
                raise OSError("recovery provider failed") from exc

        return invoke

    if isinstance(plan, ReadSourcePlan):
        outcome = recover_read_source(
            context,
            obligation_id,
            reader=read_source_span if reader is None else checked(reader),
            **common,
        )
        provider_failed |= outcome.candidate is None
    elif isinstance(plan, FollowGraphPlan):
        outcome = recover_follow_graph(
            context,
            obligation_id,
            follower=None if follower is None else checked(follower),
            **common,
        )
    elif isinstance(plan, SearchChunksPlan):
        outcome = recover_search_chunks(
            context,
            obligation_id,
            provider=checked(search_provider),
            max_hits=plan.max_hits,
            **common,
        )
    else:
        outcome = recover_check_run_record(
            context,
            obligation_id,
            provider=checked(run_record_provider),
            known_targets=(plan,),
            **common,
        )

    attempts = outcome.result.attempts
    if (
        outcome.plan != plan
        or len(attempts) != before.attempts_used + 1
        or attempts[:-1] != before.result.attempts
        or attempts[-1].action != repeat.target.action
        or attempts[-1].target != plan.target
    ):
        raise ValueError(
            "K4 did not return exactly one consecutive attempt for the selected plan"
        )
    receipt = ExecutionReceipt(before.scope, repeat.target, attempts[-1], evidence_key)
    observed_history = _step_history(before.scope, history, outcome.result)
    candidate = (
        replace(context, evidence=dict(context.evidence))
        if isinstance(outcome, RunRecordOutcome)
        else _candidate_context(context, outcome)
    )
    progress = compare_recovery_progress(
        context,
        candidate,
        obligation_id,
        max_recovery_attempts=max_recovery_attempts,
        before_history=history,
        after_history=observed_history,
    )
    regressions = _regressed_obligations(context, candidate)
    if (
        progress.kind in (ProgressKind.VERIFIED_PROGRESS, ProgressKind.SATISFIED)
        and not regressions
    ):
        accepted = candidate
    else:
        accepted = replace(context, evidence=candidate.evidence)
    budget = assess_recovery_budget(
        accepted,
        obligation_id,
        max_recovery_attempts=max_recovery_attempts,
        action_eligible=False,
        history=observed_history,
    )
    result_history = _step_history(budget.scope, history, budget.result)
    if regressions:
        decision = StepDecision.REGRESSION_REJECTED
    elif provider_failed:
        decision = StepDecision.PROVIDER_FAILED
    else:
        decision = StepDecision.EXECUTED
    return ControlledRecoveryStep(
        decision,
        accepted,
        budget,
        result_history,
        progress,
        outcome,
        receipt,
        regressions,
    )
