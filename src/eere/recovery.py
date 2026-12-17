"""Plan and execute bounded recovery actions at a pinned snapshot."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from uuid import UUID, uuid5

from src.eere.diagnosis import (
    DiagnosisReport,
    ObligationDiagnosis,
    SuppliedHistory,
    project_recovery_results,
)
from src.eere.diagnostic_types import (
    AvailabilityFact,
    CitationGap,
    DiagnosticReason,
    GuardGap,
    MissingRuntime,
    ObservationReference,
    OccurrenceGap,
    OpenBinding,
    RuntimeResource,
    Scope,
)
from src.eere.review import (
    AnswerReview,
    ObligationBatch,
    ReviewState,
    RowKey,
    review_answer,
)
from src.schemas.code import CodeSymbol
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    RelationKind,
    validate_relationship,
)
from src.schemas.recovery import (
    EvidenceStatus,
    ObligationKind,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryResult,
    validate_recovery_result,
)
from src.schemas.repository import (
    SourceFile,
    SourceID,
    SourceLocation,
    read_source_span,
    validate_location,
)
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)


@dataclass(frozen=True)
class RecoveryContext:
    query: UserQuery
    answer: GeneratedAnswer
    review: AnswerReview
    diagnosis: DiagnosisReport
    evidence: Mapping[SourceID, SourceEvidence]
    files: Mapping[SourceID, SourceFile]
    source_texts: Mapping[SourceID, str]
    nodes: Mapping[SourceID, GraphNode]
    symbols: Mapping[SourceID, CodeSymbol]
    relationships: Sequence[GraphRelationship]


@dataclass(frozen=True)
class ReadSourcePlan:
    scope: Scope
    row: RowKey
    file: SourceFile
    location: SourceLocation

    @property
    def target(self) -> str:
        return json.dumps(
            (
                self.scope.revision.repo_id,
                self.scope.revision.commit,
                self.file.file_id,
                self.file.path,
                self.location.start_line,
                self.location.end_line,
            ),
            separators=(",", ":"),
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class ReadSourceOutcome:
    result: RecoveryResult
    plan: ReadSourcePlan | None
    candidate: SourceEvidence | None = None
    candidate_answer: GeneratedAnswer | None = None
    candidate_review: AnswerReview | None = None


def _snapshot(context: RecoveryContext):
    return {
        "evidence": context.evidence,
        "files": context.files,
        "source_texts": context.source_texts,
    }


def _plan(report: DiagnosisReport, view: ObligationDiagnosis, files):
    obligation = view.review.obligation
    summary = view.review.summary
    if summary.state != ReviewState.OPEN or len(summary.rows) != 1:
        return None
    (row,) = summary.rows
    if len(row.leaf.associations) != 1:
        return None
    (association,) = row.leaf.associations
    site = association.site
    facts = tuple(report.findings[index].fact for index in view.finding_refs)
    if obligation.kind == ObligationKind.BRANCH_CONDITION:
        gaps = [fact for fact in facts if isinstance(fact, GuardGap)]
        if not gaps:
            return None
        endpoints = [site.start_line, site.end_line]
        for gap in gaps:
            if gap.site.file_id != site.file_id:
                return None
            endpoints.extend(gap.missing_lines)
        start, end = min(endpoints), max(endpoints)
    elif obligation.kind == ObligationKind.SOURCE_DEFINITION:
        citations = [fact for fact in facts if isinstance(fact, CitationGap)]
        if len(citations) != 1:
            return None
        required = citations[0].required
        if required.file_id != site.file_id:
            return None
        start, end = required.start_line, required.end_line
    else:
        return None
    file = files[site.file_id]
    location = SourceLocation(file_id=file.file_id, start_line=start, end_line=end)
    validate_location(location, file)
    return ReadSourcePlan(
        Scope(
            query_id=report.query_id,
            revision=report.revision,
            answer_id=report.answer_id,
        ),
        row.key,
        file,
        location,
    )


def _obligation_view(
    report: DiagnosisReport, obligation_id: UUID
) -> ObligationDiagnosis:
    for view in report.obligations:
        if view.review.obligation.obligation_id == obligation_id:
            return view
    raise ValueError("unknown recovery obligation")


def plan_read_source(
    context: RecoveryContext, obligation_id: UUID
) -> ReadSourcePlan | None:
    """Derive a bounded target from a validated diagnosis."""
    project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        **_snapshot(context),
    )
    return _plan(
        context.diagnosis,
        _obligation_view(context.diagnosis, obligation_id),
        context.files,
    )


def _review(
    context: RecoveryContext, answer: GeneratedAnswer, evidence, *, candidate=False
):
    slots = [slot for claim in context.review.claims for slot in claim.slots]
    if candidate:
        slots = [
            slot.model_copy(
                update={
                    "answer_id": answer.answer_id,
                    "links": tuple(
                        link.model_copy(
                            update={
                                "candidates": tuple(
                                    replace(prop, answer_id=answer.answer_id)
                                    for prop in link.candidates
                                ),
                            }
                        )
                        for link in slot.links
                    ),
                }
            )
            for slot in slots
        ]
    return review_answer(
        context.query,
        answer,
        obligations=ObligationBatch(
            query_id=context.query.query_id,
            revision=context.query.revision,
            obligations=tuple(item.obligation for item in context.review.obligations),
        ),
        propositions=slots,
        evidence=evidence,
        files=context.files,
        source_texts=context.source_texts,
        nodes=context.nodes,
        symbols=context.symbols,
        relationships=context.relationships,
        previous_answer=context.answer if candidate else None,
    )


def _candidate_answer(
    context: RecoveryContext, plan: ReadSourcePlan, candidate: SourceEvidence
):
    return _answer_with_evidence(
        context,
        plan.row,
        (candidate.evidence_id,),
        f"read_source:{plan.row.claim_index}:{plan.row.obligation_id}:{plan.target}",
    )


def _answer_with_evidence(context, row, evidence_ids, version_key):
    claims = list(context.answer.claims)
    original = claims[row.claim_index]
    claims[row.claim_index] = AnswerClaim(
        text=original.text,
        evidence_ids=list(dict.fromkeys([*original.evidence_ids, *evidence_ids])),
    )
    return GeneratedAnswer(
        query_id=context.query.query_id,
        answer_id=uuid5(context.answer.answer_id, version_key),
        claims=claims,
    )


def _replay_original(context: RecoveryContext):
    replay = _review(context, context.answer, context.evidence)
    # Reconstruct the review with the original obligation inventory and answer lineage.
    return replace(
        replay,
        inventory_origin=context.review.inventory_origin,
        previous_answer_id=context.review.previous_answer_id,
    )


def _read_candidate(plan: ReadSourcePlan, context: RecoveryContext, reader):
    try:
        span = reader(
            plan.location,
            plan.scope.revision,
            files=context.files,
            source_texts=context.source_texts,
        )
        if reader is not read_source_span and span != read_source_span(
            plan.location,
            plan.scope.revision,
            files=context.files,
            source_texts=context.source_texts,
        ):
            return None
    except (ValueError, OSError):
        return None
    return SourceEvidence(
        evidence_id=evidence_id_for(plan.location), location=plan.location
    )


def recover_read_source(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    max_recovery_attempts: int,
    history: SuppliedHistory | None = None,
    reader: Callable[..., str] = read_source_span,
) -> ReadSourceOutcome:
    """Run one read when budget and structured findings identify a precise target."""
    snapshot = _snapshot(context)
    projection = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        history=history,
        history_budget=max_recovery_attempts,
        **snapshot,
    )
    view = _obligation_view(projection.diagnosis, obligation_id)
    obligation = view.review.obligation
    initial = next(
        item for item in projection.results if item.obligation_id == obligation_id
    )
    attempts = [
        attempt
        for result in (projection.history.results if projection.history else ())
        if result.obligation_id == obligation_id
        for attempt in result.attempts
    ]
    plan = _plan(projection.diagnosis, view, context.files)
    evidence = dict(context.evidence)
    candidate = None
    revised = None
    checked = None
    result = RecoveryResult.model_validate(
        initial.model_dump() | {"attempts": attempts}
    )
    if plan is not None:
        if len(attempts) == max_recovery_attempts:
            result = RecoveryResult.model_validate(
                result.model_dump()
                | {"reason": "Read budget exhausted. " + initial.reason}
            )
        else:
            project_recovery_results(
                context.diagnosis,
                review=_replay_original(context),
                query=context.query,
                answer=context.answer,
                **snapshot,
            )
            candidate = _read_candidate(plan, context, reader)
            found_ids = []
            supporting_ids = []
            reason = (
                "Pinned source read failed or returned incomplete content. "
                + initial.reason
            )
            if candidate is not None:
                evidence[candidate.evidence_id] = candidate
                found_ids = [candidate.evidence_id]
                revised = _candidate_answer(context, plan, candidate)
                checked = _review(context, revised, evidence, candidate=True)
                summary = next(
                    item.summary
                    for item in checked.obligations
                    if item.obligation.obligation_id == obligation_id
                )
                reason = "Recovered source did not establish support for the reviewed assertion."
                if (
                    summary.state == ReviewState.SUPPORTED
                    and candidate.evidence_id in summary.supporting_ids
                ):
                    supporting_ids = list(summary.supporting_ids)
                    reason = None
            attempt = RecoveryAttempt(
                attempt_no=len(attempts) + 1,
                action=RecoveryAction.READ_SOURCE,
                target=plan.target,
                found_evidence_ids=found_ids,
            )
            result = RecoveryResult(
                obligation_id=obligation_id,
                status=EvidenceStatus.SATISFIED
                if supporting_ids
                else EvidenceStatus.MISSING,
                attempts=[*attempts, attempt],
                supporting_evidence_ids=supporting_ids,
                reason=reason,
            )
    validate_recovery_result(
        result,
        obligation,
        context.query,
        max_recovery_attempts=max_recovery_attempts,
        **(snapshot | {"evidence": evidence}),
    )
    return ReadSourceOutcome(result, plan, candidate, revised, checked)


@dataclass(frozen=True)
class FollowGraphPlan:
    scope: Scope
    row: RowKey
    caller_id: SourceID
    site: SourceLocation
    spelling: str

    @property
    def target(self) -> str:
        return json.dumps(
            (
                self.scope.revision.repo_id,
                self.scope.revision.commit,
                self.caller_id,
                self.site.file_id,
                self.site.start_line,
                self.site.end_line,
                self.spelling,
            ),
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def matches(self, edge: GraphRelationship) -> bool:
        return edge.kind == RelationKind.CALLS and (
            edge.source_id,
            edge.site,
            edge.target_text,
        ) == (self.caller_id, self.site, self.spelling)


@dataclass(frozen=True)
class FollowGraphBatch:
    """Ordered observations from a provider for a pinned recovery request."""

    scope: Scope
    relationships: tuple[GraphRelationship, ...]


@dataclass(frozen=True)
class FollowGraphOutcome:
    result: RecoveryResult
    plan: FollowGraphPlan | None
    original_edges: tuple[GraphRelationship, ...] = ()
    found_edges: tuple[GraphRelationship, ...] = ()
    candidate_review: AnswerReview | None = None


def _follow_plan(
    report: DiagnosisReport, view: ObligationDiagnosis
) -> FollowGraphPlan | None:
    summary = view.review.summary
    if (
        view.review.obligation.kind != ObligationKind.CALL_TARGET
        or summary.state not in (ReviewState.OPEN, ReviewState.AMBIGUOUS)
        or len(summary.rows) != 1
    ):
        return None
    (row,) = summary.rows
    if len(row.leaf.associations) != 1:
        return None
    (association,) = row.leaf.associations
    for ref in view.finding_refs:
        fact = report.findings[ref].fact
        if isinstance(fact, OpenBinding):
            # K2 emits this only after a unique AST call agrees with the graph edge.
            (binding,) = row.leaf.occurrences
            spelling = binding.spelling
        elif (
            isinstance(fact, OccurrenceGap)
            and fact.reason == DiagnosticReason.GRAPH_SOURCE_DISAGREEMENT
            and len(fact.source_spellings) == 1
            and not fact.graph_candidates
        ):
            (spelling,) = fact.source_spellings
        else:
            continue
        return FollowGraphPlan(
            Scope(
                query_id=report.query_id,
                revision=report.revision,
                answer_id=report.answer_id,
            ),
            row.key,
            association.owner_id,
            association.site,
            spelling,
        )
    return None


def plan_follow_graph(
    context: RecoveryContext,
    obligation_id: UUID,
) -> FollowGraphPlan | None:
    projection = project_recovery_results(
        context.diagnosis,
        review=_replay_original(context),
        query=context.query,
        answer=context.answer,
        **_snapshot(context),
    )
    return _follow_plan(
        projection.diagnosis, _obligation_view(projection.diagnosis, obligation_id)
    )


def _follow_edges(plan, context, original_edges, follower):
    try:
        batch = (
            FollowGraphBatch(plan.scope, original_edges)
            if follower is None
            else follower(plan)
        )
        if not isinstance(batch, FollowGraphBatch) or batch.scope != plan.scope:
            raise ValueError("Graph response scope differs from the pinned request.")
        if not isinstance(batch.relationships, tuple):
            raise TypeError("Graph response requires an ordered relationship tuple.")
        edges = []
        for edge in batch.relationships:
            record = (
                GraphRelationship.model_validate(edge.model_dump())
                if isinstance(edge, GraphRelationship)
                else None
            )
            if record is None or not plan.matches(record):
                raise ValueError("Graph response contains an unrelated occurrence.")
            validate_relationship(
                record,
                nodes=context.nodes,
                symbols=context.symbols,
                files=context.files,
            )
            edges.append(record)
    except (TypeError, ValueError, OSError) as exc:
        # Report the failed action without making provider errors authoritative.
        return (
            (),
            f"Graph follow failed or returned invalid evidence ({type(exc).__name__}).",
        )
    return tuple(edges), None


def _candidate_graph(relationships, plan, observed):
    # Replace just this occurrence's view. Preserve the order of the returned
    # edges and of every unrelated edge. The original graph remains available.
    revised = []
    replaced = False
    for edge in relationships:
        if not plan.matches(edge):
            revised.append(edge)
        elif not replaced:
            revised.extend(observed)
            replaced = True
    if not replaced:
        revised.extend(observed)
    return tuple(revised)


def recover_follow_graph(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    max_recovery_attempts: int,
    history: SuppliedHistory | None = None,
    follower: Callable[[FollowGraphPlan], FollowGraphBatch] | None = None,
) -> FollowGraphOutcome:
    """Follow one scoped occurrence and verify an independent candidate graph view."""
    snapshot = _snapshot(context)
    projection = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        history=history,
        history_budget=max_recovery_attempts,
        **snapshot,
    )
    view = _obligation_view(projection.diagnosis, obligation_id)
    obligation = view.review.obligation
    initial = next(
        item for item in projection.results if item.obligation_id == obligation_id
    )
    attempts = [
        attempt
        for item in (projection.history.results if projection.history else ())
        if item.obligation_id == obligation_id
        for attempt in item.attempts
    ]
    plan = _follow_plan(projection.diagnosis, view)
    status = initial.status
    reason = initial.reason
    supporting_ids = initial.supporting_evidence_ids
    original_edges = ()
    found_edges = ()
    checked = None
    if plan is not None:
        if len(attempts) == max_recovery_attempts:
            reason = "Graph follow budget exhausted. " + initial.reason
        else:
            project_recovery_results(
                context.diagnosis,
                review=_replay_original(context),
                query=context.query,
                answer=context.answer,
                **snapshot,
            )
            original_edges = tuple(
                GraphRelationship.model_validate(edge.model_dump())
                for edge in context.relationships
                if plan.matches(edge)
            )
            found_edges, reason = _follow_edges(plan, context, original_edges, follower)
            attempts.append(
                RecoveryAttempt(
                    attempt_no=len(attempts) + 1,
                    action=RecoveryAction.FOLLOW_GRAPH,
                    target=plan.target,
                    # Graph relationships carry no shared source-evidence IDs.
                    found_evidence_ids=[],
                )
            )
            if found_edges:
                graph = _candidate_graph(context.relationships, plan, found_edges)
                checked = _replay_original(replace(context, relationships=graph))
                summary = next(
                    item.summary
                    for item in checked.obligations
                    if item.obligation.obligation_id == obligation_id
                )
                if summary.state == ReviewState.SUPPORTED:
                    status = EvidenceStatus.SATISFIED
                    supporting_ids = list(summary.supporting_ids)
                else:
                    reason = "Followed graph candidates did not establish support for the reviewed call."
            elif reason is None:
                reason = "No matching graph relationships returned for the pinned occurrence."
    result = RecoveryResult(
        obligation_id=obligation_id,
        status=status,
        attempts=attempts,
        supporting_evidence_ids=supporting_ids,
        reason=reason,
    )
    validate_recovery_result(
        result,
        obligation,
        context.query,
        max_recovery_attempts=max_recovery_attempts,
        **snapshot,
    )
    return FollowGraphOutcome(result, plan, original_edges, found_edges, checked)


@dataclass(frozen=True)
class SearchChunksPlan:
    scope: Scope
    row: RowKey
    request: UserQuery
    max_hits: int

    @property
    def target(self) -> str:
        return json.dumps(
            (
                self.scope.query_id.hex,
                self.scope.answer_id.hex,
                self.scope.revision.repo_id,
                self.scope.revision.commit,
                self.row.claim_index,
                self.row.ordinal,
                self.row.obligation_id.hex,
                self.request.text,
                self.max_hits,
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class SearchChunksBatch:
    """Provider echo plus ordered rankings and their exact chunk inventory."""

    scope: Scope
    request: UserQuery
    results: tuple[RetrievalResult, ...]
    chunks: Mapping[SourceID, CodeChunk]


@dataclass(frozen=True)
class SearchChunksOutcome:
    result: RecoveryResult
    plan: SearchChunksPlan | None
    batch: SearchChunksBatch | None = None
    candidates: tuple[SourceEvidence, ...] = ()
    candidate_answer: GeneratedAnswer | None = None
    candidate_review: AnswerReview | None = None


def _search_plan(report, view, max_hits):
    if type(max_hits) is not int or max_hits < 1:
        raise ValueError("max_hits must be a positive integer")
    obligation = view.review.obligation
    summary = view.review.summary
    if (
        obligation.kind == ObligationKind.RUNTIME_OBSERVATION
        or summary.state != ReviewState.OPEN
        or len(summary.rows) != 1
    ):
        return None
    (row,) = summary.rows
    if len(row.leaf.associations) != 1:
        return None
    (association,) = row.leaf.associations
    reasons = tuple(
        dict.fromkeys(
            fact.reason.value
            for index in view.finding_refs
            if isinstance(fact := report.findings[index].fact, (CitationGap, GuardGap))
        )
    )
    if not reasons:
        return None
    # Reviewed names are search terms, independent of support decisions.
    identifier = association.call_spelling
    if identifier is None:
        identifier = association.claimed_qualified_name
    request = UserQuery(
        query_id=report.query_id,
        revision=report.revision,
        text=f"{obligation.kind.value} {identifier} {' '.join(reasons)}",
    )
    return SearchChunksPlan(
        Scope(
            query_id=report.query_id,
            revision=report.revision,
            answer_id=report.answer_id,
        ),
        row.key,
        request,
        max_hits,
    )


def plan_search_chunks(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    max_hits: int = 8,
) -> SearchChunksPlan | None:
    """Build a bounded request from validated citation or guard findings."""
    project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        **_snapshot(context),
    )
    return _search_plan(
        context.diagnosis,
        _obligation_view(context.diagnosis, obligation_id),
        max_hits,
    )


def _search_batch(context, plan, provider):
    batch = provider(plan)
    if not isinstance(batch, SearchChunksBatch):
        raise TypeError("Expected a scoped retrieval batch.")
    if batch.scope != plan.scope or batch.request != plan.request:
        raise ValueError(
            "Retrieval response scope or request differs from the pinned search."
        )
    if not isinstance(batch.results, tuple) or not isinstance(batch.chunks, Mapping):
        raise TypeError("Expected an ordered ranking and keyed chunk inventory.")
    if len(batch.results) > plan.max_hits or len(batch.chunks) > plan.max_hits:
        raise ValueError("Retrieval provider exceeded the hit limit.")
    if not all(isinstance(hit, RetrievalResult) for hit in batch.results) or not all(
        isinstance(chunk, CodeChunk) for chunk in batch.chunks.values()
    ):
        raise TypeError("Expected shared retrieval result and chunk records.")
    results = tuple(
        RetrievalResult.model_validate(hit.model_dump()) for hit in batch.results
    )
    if any(hit.query_id != plan.request.query_id for hit in results):
        raise ValueError("Retrieval hit belongs to another query.")
    chunks = {
        key: CodeChunk.model_validate(chunk.model_dump())
        for key, chunk in batch.chunks.items()
    }
    validate_retrieval_runs(results, chunks=chunks)
    if chunks.keys() != {hit.chunk_id for hit in results}:
        raise ValueError("Chunk inventory differs from the returned ranking.")
    for chunk in chunks.values():
        validate_chunk(
            chunk,
            plan.scope.revision,
            files=context.files,
            source_texts=context.source_texts,
        )
    return SearchChunksBatch(
        plan.scope, plan.request, results, MappingProxyType(chunks)
    )


def _search_candidates(batch):
    locations = dict.fromkeys(
        batch.chunks[hit.chunk_id].location for hit in batch.results
    )
    return tuple(
        SourceEvidence(evidence_id=evidence_id_for(location), location=location)
        for location in locations
    )


def recover_search_chunks(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    max_recovery_attempts: int,
    provider: Callable[[SearchChunksPlan], SearchChunksBatch],
    max_hits: int = 8,
    history: SuppliedHistory | None = None,
) -> SearchChunksOutcome:
    """Execute one bounded retrieval and reverify candidate citations at the pinned revision."""
    snapshot = _snapshot(context)
    projection = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        history=history,
        history_budget=max_recovery_attempts,
        **snapshot,
    )
    view = _obligation_view(projection.diagnosis, obligation_id)
    obligation = view.review.obligation
    initial = next(
        item for item in projection.results if item.obligation_id == obligation_id
    )
    attempts = [
        attempt
        for item in (projection.history.results if projection.history else ())
        if item.obligation_id == obligation_id
        for attempt in item.attempts
    ]
    plan = _search_plan(projection.diagnosis, view, max_hits)
    status, reason = initial.status, initial.reason
    supporting_ids = initial.supporting_evidence_ids
    batch = revised = checked = None
    candidates = ()
    evidence = dict(context.evidence)
    if plan is not None:
        if len(attempts) == max_recovery_attempts:
            reason = "Chunk search budget exhausted. " + initial.reason
        else:
            project_recovery_results(
                context.diagnosis,
                review=_replay_original(context),
                query=context.query,
                answer=context.answer,
                **snapshot,
            )
            found_ids = []
            try:
                batch = _search_batch(context, plan, provider)
            except (TypeError, ValueError, OSError) as exc:
                reason = f"Chunk search failed or returned invalid evidence ({type(exc).__name__})."
            else:
                candidates = _search_candidates(batch)
                found_ids = [candidate.evidence_id for candidate in candidates]
                if found_ids:
                    evidence.update(
                        (candidate.evidence_id, candidate) for candidate in candidates
                    )
                    version_key = json.dumps(("search_chunks", plan.target, found_ids))
                    revised = _answer_with_evidence(
                        context, plan.row, found_ids, version_key
                    )
                    checked = _review(context, revised, evidence, candidate=True)
                    summary = next(
                        item.summary
                        for item in checked.obligations
                        if item.obligation.obligation_id == obligation_id
                    )
                    if summary.state == ReviewState.SUPPORTED and not set(
                        found_ids
                    ).isdisjoint(summary.supporting_ids):
                        status = EvidenceStatus.SATISFIED
                        supporting_ids = list(summary.supporting_ids)
                        reason = None
                    else:
                        reason = "Retrieved citations did not establish support for the reviewed assertion."
                else:
                    reason = (
                        "Chunk search returned no candidates for the pinned request."
                    )
            attempts.append(
                RecoveryAttempt(
                    attempt_no=len(attempts) + 1,
                    action=RecoveryAction.SEARCH_CHUNKS,
                    target=plan.target,
                    found_evidence_ids=found_ids,
                )
            )
    result = RecoveryResult(
        obligation_id=obligation_id,
        status=status,
        attempts=attempts,
        supporting_evidence_ids=supporting_ids,
        reason=reason,
    )
    validate_recovery_result(
        result,
        obligation,
        context.query,
        max_recovery_attempts=max_recovery_attempts,
        **(snapshot | {"evidence": evidence}),
    )
    return SearchChunksOutcome(result, plan, batch, candidates, revised, checked)


class RunRecordPlan(Scope):
    """An exact record selector established outside the answer and lookup response."""

    obligation_id: UUID
    resource: RuntimeResource

    @property
    def target(self) -> str:
        return self.model_dump_json()


@dataclass(frozen=True)
class RunRecordBatch:
    observations: tuple[AvailabilityFact, ...]
    references: tuple[ObservationReference, ...]


@dataclass(frozen=True)
class RunRecordOutcome:
    result: RecoveryResult
    plan: RunRecordPlan | None
    batch: RunRecordBatch | None = None


def _run_record_plan(report, view, known_targets):
    if not isinstance(known_targets, tuple):
        raise TypeError("known run record targets must be a tuple")
    scope = Scope(
        query_id=report.query_id, revision=report.revision, answer_id=report.answer_id
    )
    obligation = view.review.obligation
    targets = set()
    for supplied in known_targets:
        target = RunRecordPlan.model_validate(supplied)
        if (
            target.query_id != scope.query_id
            or target.revision != scope.revision
            or target.answer_id != scope.answer_id
            or target.obligation_id != obligation.obligation_id
        ):
            raise ValueError("run record target belongs to another scope or obligation")
        targets.add(target)
    if obligation.kind != ObligationKind.RUNTIME_OBSERVATION and targets:
        raise ValueError("run record targets require a runtime obligation")
    if len(targets) == 1 and any(
        isinstance(report.findings[ref].fact, MissingRuntime)
        for ref in view.finding_refs
    ):
        return targets.pop()
    return None


def plan_check_run_record(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    known_targets: tuple[RunRecordPlan, ...] = (),
) -> RunRecordPlan | None:
    """Plan a lookup only when pre-established inputs select one exact record."""
    projection = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        **_snapshot(context),
    )
    return _run_record_plan(
        projection.diagnosis,
        _obligation_view(projection.diagnosis, obligation_id),
        known_targets,
    )


def _validate_run_record_batch(context, plan, batch):
    if (
        not isinstance(batch, RunRecordBatch)
        or not isinstance(batch.observations, tuple)
        or not isinstance(batch.references, tuple)
        or len(batch.observations) > 8
        or len(batch.references) > 8
    ):
        raise ValueError("expected a bounded run record batch of at most eight entries")
    checked = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        availability=batch.observations,
        references=batch.references,
        runtime_resources={plan.obligation_id: plan.resource},
        **_snapshot(context),
    )
    if any(ref.obligation_id != plan.obligation_id for ref in checked.references) or {
        ref.reference for ref in checked.references
    } != {fact.reference for fact in checked.observations}:
        raise ValueError("run record batch contains unrelated provenance")
    return RunRecordBatch(checked.observations, checked.references)


def recover_check_run_record(
    context: RecoveryContext,
    obligation_id: UUID,
    *,
    max_recovery_attempts: int,
    provider: Callable[[RunRecordPlan], RunRecordBatch],
    known_targets: tuple[RunRecordPlan, ...] = (),
    history: SuppliedHistory | None = None,
) -> RunRecordOutcome:
    """Look up one selected record without promoting observations to evidence."""
    snapshot = _snapshot(context)
    projection = project_recovery_results(
        context.diagnosis,
        review=context.review,
        query=context.query,
        answer=context.answer,
        history=history,
        history_budget=max_recovery_attempts,
        **snapshot,
    )
    view = _obligation_view(projection.diagnosis, obligation_id)
    initial = next(
        item for item in projection.results if item.obligation_id == obligation_id
    )
    attempts = [
        attempt
        for item in (projection.history.results if projection.history else ())
        if item.obligation_id == obligation_id
        for attempt in item.attempts
    ]
    plan = _run_record_plan(projection.diagnosis, view, known_targets)
    reason = initial.reason
    batch = None
    if plan is not None:
        if len(attempts) == max_recovery_attempts:
            reason = "Run record lookup budget exhausted. " + initial.reason
        else:
            if not callable(provider):
                raise TypeError("run record provider must be callable")
            project_recovery_results(
                context.diagnosis,
                review=_replay_original(context),
                query=context.query,
                answer=context.answer,
                **snapshot,
            )
            try:
                response = provider(plan)
            except Exception:  # noqa: BLE001 - account for any executed provider failure
                reason = "Run record provider failed. " + initial.reason
            else:
                try:
                    batch = _validate_run_record_batch(context, plan, response)
                except (TypeError, ValueError):
                    reason = "Run record response failed validation. " + initial.reason
                else:
                    message = (
                        "Run record observations retained without verified execution evidence."
                        if batch.observations
                        else "Run record lookup returned no observations."
                    )
                    reason = message + " " + initial.reason
            attempts.append(
                RecoveryAttempt(
                    attempt_no=len(attempts) + 1,
                    action=RecoveryAction.CHECK_RUN_RECORD,
                    target=plan.target,
                )
            )
    result = RecoveryResult(
        obligation_id=obligation_id,
        status=initial.status,
        attempts=attempts,
        supporting_evidence_ids=initial.supporting_evidence_ids,
        reason=reason,
    )
    validate_recovery_result(
        result,
        view.review.obligation,
        context.query,
        max_recovery_attempts=max_recovery_attempts,
        **snapshot,
    )
    return RunRecordOutcome(result, plan, batch)
