"""Validate scoped handoffs and diagnose a single reviewed answer version."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from uuid import UUID

from pydantic import TypeAdapter

from src.eere import diagnostic_types as dt
from src.eere import review as k2
from src.eere.guards import GuardJudgment, GuardProposition
from src.eere.obligations import generate_obligations
from src.eere.verification import (
    ClaimProvenance,
    Decision,
    Proposition,
    PropositionJudgment,
    _validate_association,
    trace_claim_provenance,
)
from src.schemas.evidence import SourceEvidence, validate_evidence
from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.graph import Resolution
from src.schemas.recovery import (
    EvidenceObligation,
    EvidenceStatus,
    ObligationKind,
    RecoveryResult,
    validate_recovery_result,
)
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)

_FACT = TypeAdapter(dt.DiagnosticFact)


def _check_site(site, query, files):
    site = SourceLocation.model_validate(site.model_dump())
    source = files.get(site.file_id)
    if source is None or source.revision != query.revision:
        raise ValueError("fact site outside query snapshot")
    validate_location(site, source)


def _check_judgment(judgment, scope, query, traces, obligations, files):
    if not isinstance(judgment, (PropositionJudgment, GuardJudgment)):
        raise TypeError("expected a K2 judgment")
    if judgment.scope != scope or judgment.answer_id != scope.answer_id:
        raise ValueError("judgment query, revision or answer version mismatch")
    if type(judgment.claim_index) is not int or not 0 <= judgment.claim_index < len(
        traces
    ):
        raise ValueError("unknown judgment claim")
    obligation = obligations.get(judgment.obligation_id)
    if obligation is None:
        raise ValueError("unknown judgment obligation")
    symbolic = obligation.kind in (
        ObligationKind.SOURCE_DEFINITION,
        ObligationKind.CALL_TARGET,
    )
    if not isinstance(judgment, PropositionJudgment if symbolic else GuardJudgment):
        raise TypeError("judgment and obligation kind disagree")
    trace = traces[judgment.claim_index]
    cited = tuple(s.evidence.evidence_id for s in trace.citations)
    if any(eid not in cited for eid in judgment.supporting_ids):
        raise ValueError("support outside claim citations")
    for prop in judgment.associations:
        if not isinstance(prop, Proposition if symbolic else GuardProposition):
            raise TypeError("association kind mismatch")
        _validate_association(prop, trace, obligation, query, files)
    if not isinstance(judgment.decision, Decision):
        raise TypeError("invalid judgment decision")
    if (judgment.decision == Decision.SUPPORTED) != bool(judgment.supporting_ids) or (
        judgment.decision == Decision.SUPPORTED and judgment.diagnostics
    ):
        raise ValueError("supported judgment requires evidence and no gap facts")
    if isinstance(judgment, PropositionJudgment):
        for occurrence in judgment.occurrences:
            _check_site(occurrence.site, query, files)
    if not isinstance(judgment.diagnostics, tuple):
        raise TypeError("diagnostics must be an immutable tuple")
    if judgment.decision != Decision.SUPPORTED and not judgment.diagnostics:
        raise ValueError("open diagnostic handoff lacks a decision-point fact")
    runtime = obligation.kind == ObligationKind.RUNTIME_OBSERVATION
    if runtime and judgment.decision == Decision.SUPPORTED:
        raise ValueError("static citations cannot support runtime execution")
    count = len(judgment.associations)
    if count != 1:
        expected = dt.AssociationGap(
            reason=dt.DiagnosticReason.MISSING_ASSOCIATION
            if count == 0
            else dt.DiagnosticReason.AMBIGUOUS_ASSOCIATION
        )
        decision = Decision.INSUFFICIENT if count == 0 else Decision.AMBIGUOUS
        if judgment.diagnostics != (expected,) or judgment.decision != decision:
            raise ValueError("association inventory and judgment disagree")
    for raw in judgment.diagnostics:
        if not isinstance(raw, dt.DiagnosticFact):
            raise TypeError("expected a typed decision-point fact")
        fact = _FACT.validate_python(raw, strict=True)
        if isinstance(fact, dt.SiteFact):
            _check_site(fact.site, query, files)
        if isinstance(fact, dt.CitationGap):
            _check_site(fact.required, query, files)
            if fact.evidence_ids != cited:
                raise ValueError("diagnostic citation references differ from claim")
        if isinstance(fact, dt.OccurrenceGap):
            for candidate in fact.graph_candidates:
                _check_site(candidate.site, query, files)
        if isinstance(fact, dt.TargetMismatch):
            _check_site(fact.observed_site, query, files)
        if isinstance(fact, dt.AssertionGap):
            for condition in (*fact.asserted, *fact.observed):
                _check_site(condition.location, query, files)
        if (
            isinstance(fact, dt.GuardGap)
            and max(fact.missing_lines) > files[fact.site.file_id].line_count
        ):
            raise ValueError("guard lines outside snapshot")
        if isinstance(fact, dt.AssociationGap):
            if count == 1:
                raise ValueError("association gap on a uniquely associated judgment")
            continue
        if runtime != isinstance(fact, dt.MissingRuntime) or (
            runtime and judgment.decision != Decision.INSUFFICIENT
        ):
            raise ValueError("runtime diagnostic and obligation disagree")
        if (judgment.decision == Decision.MISMATCH) != isinstance(
            fact, dt.TargetMismatch
        ):
            raise ValueError("mismatch decision and diagnostic disagree")
        if symbolic and isinstance(fact, (dt.GuardGap, dt.AssertionGap)):
            raise ValueError("guard diagnostic on symbolic obligation")
        if not symbolic and isinstance(fact, (dt.TargetMismatch, dt.OpenBinding)):
            raise ValueError("target diagnostic on guard obligation")


def validate_diagnostic_inputs(
    query: UserQuery,
    answer: GeneratedAnswer,
    *,
    obligations: Sequence[EvidenceObligation],
    traces: Sequence[ClaimProvenance],
    judgments: Sequence[PropositionJudgment | GuardJudgment] = (),
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    availability: Sequence[dt.AvailabilityFact] = (),
    references: Sequence[dt.ObservationReference] = (),
    runtime_resources: Mapping[UUID, dt.RuntimeResource] | None = None,
) -> None:
    """Check one supplied answer version. Empty observation inventories are valid."""
    query = UserQuery.model_validate(query.model_dump())
    scope = dt.Scope(
        query_id=query.query_id, answer_id=answer.answer_id, revision=query.revision
    )
    obligations = tuple(
        EvidenceObligation.model_validate(o.model_dump()) for o in obligations
    )
    indexed = {o.obligation_id: o for o in obligations}
    if len(indexed) != len(obligations):
        raise ValueError("duplicate obligation IDs")
    for key, source in files.items():
        SourceFile.model_validate(source.model_dump())
        if key != source.file_id or source.revision != query.revision:
            raise ValueError("file outside query snapshot")
    for key, record in evidence.items():
        SourceEvidence.model_validate(record.model_dump())
        if record.evidence_id != key:
            raise ValueError("misindexed evidence")
        validate_evidence(
            record, query.revision, files=files, source_texts=source_texts
        )
    expected = trace_claim_provenance(
        query,
        answer,
        obligations=obligations,
        evidence=evidence,
        files=files,
        source_texts=source_texts,
    )
    if tuple(traces) != tuple(expected):
        raise ValueError("claim trace identity, order, text or citations mismatch")
    for judgment in judgments:
        _check_judgment(judgment, scope, query, traces, indexed, files)

    _validate_observations(
        scope,
        indexed,
        evidence,
        availability,
        references,
        {oid: (resource,) for oid, resource in (runtime_resources or {}).items()},
    )


def _validate_observations(
    scope, indexed, evidence, availability, references, resources
):
    permitted = {}
    catalog = {}
    for oid, records in resources.items():
        checked = tuple(dt.RuntimeResource.model_validate(r) for r in records)
        runs = {}
        for resource in checked:
            if runs.setdefault(resource.producer, resource.run_id) != resource.run_id:
                raise ValueError(
                    "runtime alternatives belong to different jobs for the same producer"
                )
        permitted[oid] = frozenset(checked)
        catalog[oid] = checked
        if (
            oid not in indexed
            or indexed[oid].kind != ObligationKind.RUNTIME_OBSERVATION
        ):
            raise ValueError("runtime identity requires a runtime obligation")

    inventory = {}
    for supplied in references:
        ref = dt.ObservationReference.model_validate(supplied)
        if (ref.query_id, ref.answer_id, ref.revision) != (
            scope.query_id,
            scope.answer_id,
            scope.revision,
        ):
            raise ValueError("observation scope mismatch")
        obligation = indexed.get(ref.obligation_id)
        if obligation is None:
            raise ValueError("unknown observation obligation")
        if obligation.kind == ObligationKind.RUNTIME_OBSERVATION:
            if not isinstance(
                ref.resource, dt.RuntimeResource
            ) or ref.resource not in permitted.get(ref.obligation_id, ()):
                raise ValueError("runtime resource or job scope mismatch")
        elif not isinstance(ref.resource, str) or ref.resource not in evidence:
            raise ValueError("unknown source evidence reference")
        if ref.reference in inventory:
            raise ValueError("duplicate provenance reference")
        inventory[ref.reference] = ref

    observations = {}
    facts = []
    for supplied_fact in availability:
        fact = dt.AvailabilityFact.model_validate(supplied_fact)
        expected_ref = inventory.get(fact.reference)
        if expected_ref is None or any(
            getattr(fact, key) != getattr(expected_ref, key)
            for key in dt.ObservationReference.model_fields
        ):
            raise ValueError("missing or mismatched availability provenance reference")
        previous = observations.setdefault(fact.resource, fact.observation)
        if previous != fact.observation:
            raise ValueError("inconsistent availability observations")
        facts.append(fact)
    return (
        tuple(facts),
        tuple(inventory.values()),
        tuple((oid, catalog[oid]) for oid in indexed if oid in catalog),
    )


class FindingKind(StrEnum):
    CONFLICT = "conflict"
    ALTERNATIVE = "competing_assignment"
    FACT = "verification_fact"
    UNCITED = "uncited_claim"
    UNASSOCIATED = "unassociated_claim"
    UNLINKED = "unlinked_fragment"
    OMITTED = "omitted_obligation"
    EMPTY = "empty_obligation_inventory"


@dataclass(frozen=True)
class Finding:
    """The position in DiagnosisReport.findings is the answer-local reference."""

    kind: FindingKind
    row_keys: tuple[k2.RowKey, ...] = ()
    fact: dt.DiagnosticFact | None = None
    claim_index: int | None = None
    ordinal: int | None = None
    obligation_id: UUID | None = None


@dataclass(frozen=True)
class _FindingView:
    finding_refs: tuple[int, ...]

    @property
    def primary(self) -> int | None:
        return self.finding_refs[0] if self.finding_refs else None

    @property
    def secondary(self) -> tuple[int, ...]:
        return self.finding_refs[1:]


@dataclass(frozen=True)
class ClaimDiagnosis(_FindingView):
    review: k2.ClaimReview


@dataclass(frozen=True)
class ObligationDiagnosis(_FindingView):
    review: k2.ObligationReview


@dataclass(frozen=True)
class DiagnosisReport:
    query_id: UUID
    revision: CommitRef
    answer_id: UUID
    previous_answer_id: UUID | None
    inventory_origin: str
    summary: k2.Summary
    conflicts: tuple[k2.Conflict, ...]
    findings: tuple[Finding, ...]
    claims: tuple[ClaimDiagnosis, ...]
    obligations: tuple[ObligationDiagnosis, ...]


_REVIEW = TypeAdapter(k2.AnswerReview)
_JUDGMENTS = {
    GuardJudgment: TypeAdapter(GuardJudgment),
    PropositionJudgment: TypeAdapter(PropositionJudgment),
}


def _check_summary(actual, rows, affected, *, gaps=False, empty=k2.ReviewState.OPEN):
    expected = k2._summary(rows, affected, gaps=gaps, empty=empty)
    if actual != expected:
        raise ValueError("review summary rows, state or supporting IDs disagree")
    # K2 deliberately excludes diagnostic metadata from judgment equality.
    for presented, canonical in zip(actual.rows, expected.rows, strict=True):
        if (presented.leaf.scope, presented.leaf.diagnostics) != (
            canonical.leaf.scope,
            canonical.leaf.diagnostics,
        ):
            raise ValueError(
                "grouped leaf diagnostic metadata differs from canonical row"
            )


def _check_resolved_call(leaf):
    if (
        len(leaf.occurrences) != 1
        or leaf.occurrences[0].resolution != Resolution.RESOLVED
    ):
        raise ValueError("resolved call judgment requires one resolved occurrence")
    (binding,) = leaf.occurrences
    (prop,) = leaf.associations
    if (binding.site, binding.owner_id) != (prop.site, prop.owner_id) or (
        prop.call_spelling is not None and prop.call_spelling != binding.spelling
    ):
        raise ValueError("resolved occurrence differs from reviewed call site")
    if leaf.decision == Decision.SUPPORTED:
        if binding.target_id != prop.claimed_symbol_id:
            raise ValueError("supported call target differs from resolved occurrence")
    else:
        for fact in leaf.diagnostics:
            if (fact.site, fact.asserted_id, fact.asserted_name, fact.observed_id) != (
                prop.site,
                prop.claimed_symbol_id,
                prop.claimed_qualified_name,
                binding.target_id,
            ):
                raise ValueError(
                    "target mismatch fact differs from reviewed occurrence"
                )


def _check_review(review, query, answer, evidence, files, source_texts):
    if (review.query_id, review.revision, review.answer_id) != (
        query.query_id,
        query.revision,
        answer.answer_id,
    ) or review.previous_answer_id == review.answer_id:
        raise ValueError("review identity or previous answer version mismatch")
    obligations = tuple(item.obligation for item in review.obligations)
    indexed = {item.obligation_id: item for item in obligations}
    traces = tuple(item.trace for item in review.claims)
    rows = review.summary.rows
    validate_diagnostic_inputs(
        query,
        answer,
        obligations=obligations,
        traces=traces,
        judgments=tuple(row.leaf for row in rows),
        evidence=evidence,
        files=files,
        source_texts=source_texts,
    )
    if source_texts.keys() - files.keys():
        raise ValueError("source texts outside reviewed inventory")
    if review.inventory_origin == "generated":
        if obligations != tuple(generate_obligations(query, files=files, draft=answer)):
            raise ValueError("generated obligation inventory mismatch")
    elif review.inventory_origin != "supplied" and not (
        review.inventory_origin == "explicit_empty" and not obligations
    ):
        raise ValueError("invalid obligation inventory origin")

    slots = tuple(slot for claim in review.claims for slot in claim.slots)
    ranks = {oid: i for i, oid in enumerate(indexed)}
    if slots != k2._ordered_slots(slots, query, answer, traces, ranks):
        raise ValueError("noncanonical slot or link order")
    by_claim = defaultdict(list)
    by_obligation = defaultdict(list)
    declarations = {}
    for claim in review.claims:
        for slot in claim.slots:
            if slot.claim_index != claim.trace.claim_index:
                raise ValueError("slot belongs to a different claim")
            for link in slot.links:
                key = k2.RowKey(
                    claim_index=slot.claim_index,
                    ordinal=slot.ordinal,
                    obligation_id=link.obligation_id,
                )
                offset = len(declarations)
                if offset >= len(rows) or rows[offset].key != key:
                    raise ValueError("missing, duplicate or misordered review row")
                row = rows[offset]
                leaf = row.leaf
                if (
                    leaf.claim_index,
                    leaf.obligation_id,
                    leaf.associations,
                    row.alternative_group,
                ) != (
                    key.claim_index,
                    key.obligation_id,
                    link.candidates,
                    link.alternative_group,
                ) or any(p.fragment != slot.fragment for p in leaf.associations):
                    raise ValueError("row disagrees with its reviewed slot or link")
                kind = indexed[key.obligation_id].kind
                if kind == ObligationKind.CALL_TARGET and leaf.decision in (
                    Decision.SUPPORTED,
                    Decision.MISMATCH,
                ):
                    _check_resolved_call(leaf)
                declarations[key] = link.incompatible_with
                by_claim[key.claim_index].append(row)
                by_obligation[key.obligation_id].append(row)
    if len(rows) != len(declarations):
        raise ValueError("extra review row outside slot inventory")

    expected = k2._conflicts(rows, declarations, indexed)
    if tuple((c.first, c.second) for c in review.conflicts) != tuple(
        (c.first, c.second) for c in expected
    ):
        raise ValueError(
            "conflict endpoints differ from established review relationships"
        )
    affected = {key for c in expected for key in (c.first, c.second)}
    gaps = False
    for claim in review.claims:
        unlinked = any(not slot.links for slot in claim.slots)
        _check_summary(
            claim.summary,
            by_claim[claim.trace.claim_index],
            affected,
            gaps=unlinked,
            empty=k2.ReviewState.UNASSOCIATED,
        )
        gaps |= unlinked or claim.unassociated
    for requirement in review.obligations:
        members = by_obligation[requirement.obligation.obligation_id]
        _check_summary(
            requirement.summary, members, affected, empty=k2.ReviewState.OMITTED
        )
        gaps |= not members
    _check_summary(
        review.summary,
        rows,
        affected,
        gaps=gaps,
        empty=k2.ReviewState.OPEN if indexed else k2.ReviewState.EMPTY,
    )


def _detach_review(review: k2.AnswerReview) -> k2.AnswerReview:
    """Copy validated canonical rows using their concrete judgment schemas."""
    rows = []
    for row in review.summary.rows:
        # An empty association list fits either arm of ReviewRow's JSON union.
        codec = _JUDGMENTS[type(row.leaf)]
        rows.append(
            replace(
                row,
                key=k2.RowKey.model_validate(row.key.model_dump()),
                leaf=codec.validate_json(codec.dump_json(row.leaf, warnings="error")),
            )
        )
    rows_by_key = {row.key: row for row in rows}

    def without_rows(group):
        return replace(group, summary=replace(group.summary, rows=()))

    shell = replace(
        without_rows(review),
        claims=tuple(without_rows(group) for group in review.claims),
        obligations=tuple(without_rows(group) for group in review.obligations),
    )
    detached = _REVIEW.validate_json(_REVIEW.dump_json(shell, warnings="error"))

    def restore_group(group, original):
        members = tuple(rows_by_key[row.key] for row in original.summary.rows)
        return replace(group, summary=replace(group.summary, rows=members))

    return replace(
        detached,
        summary=replace(detached.summary, rows=tuple(rows)),
        claims=tuple(
            restore_group(group, original)
            for group, original in zip(detached.claims, review.claims, strict=True)
        ),
        obligations=tuple(
            restore_group(group, original)
            for group, original in zip(
                detached.obligations, review.obligations, strict=True
            )
        ),
    )


def diagnose_review(
    review: k2.AnswerReview,
    *,
    query: UserQuery,
    answer: GeneratedAnswer,
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> DiagnosisReport:
    """Project an internally consistent review into immutable claim and obligation views."""
    _check_review(review, query, answer, evidence, files, source_texts)
    review = _detach_review(review)
    findings, by_claim, by_obligation = _finding_index(review)
    return DiagnosisReport(
        review.query_id,
        review.revision,
        review.answer_id,
        review.previous_answer_id,
        review.inventory_origin,
        review.summary,
        review.conflicts,
        tuple(findings),
        tuple(
            ClaimDiagnosis(tuple(by_claim[c.trace.claim_index]), c)
            for c in review.claims
        ),
        tuple(
            ObligationDiagnosis(tuple(by_obligation[o.obligation.obligation_id]), o)
            for o in review.obligations
        ),
    )


def _finding_index(review):
    findings = []
    by_claim = defaultdict(list)
    by_obligation = defaultdict(list)

    def emit(finding):
        ref = len(findings)
        findings.append(finding)
        claims = dict.fromkeys(key.claim_index for key in finding.row_keys)
        obligations = dict.fromkeys(key.obligation_id for key in finding.row_keys)
        if finding.claim_index is not None:
            claims[finding.claim_index] = None
        if finding.obligation_id is not None:
            obligations[finding.obligation_id] = None
        for index in claims:
            by_claim[index].append(ref)
        for oid in obligations:
            by_obligation[oid].append(ref)

    for conflict in review.conflicts:
        emit(Finding(FindingKind.CONFLICT, (conflict.first, conflict.second)))
    # Stable partition of rows. Keep all facts of each row together in emission order.
    for priority in (True, False):
        for row in review.summary.rows:
            competing = row.alternative_group is not None
            if (competing or row.leaf.decision == Decision.AMBIGUOUS) != priority:
                continue
            if competing:
                emit(Finding(FindingKind.ALTERNATIVE, (row.key,)))
            for fact in row.leaf.diagnostics:
                emit(Finding(FindingKind.FACT, (row.key,), fact))
    for claim in review.claims:
        index = claim.trace.claim_index
        if claim.uncited:
            emit(Finding(FindingKind.UNCITED, claim_index=index))
        if claim.unassociated:
            emit(Finding(FindingKind.UNASSOCIATED, claim_index=index))
        for slot in claim.slots:
            if not slot.links:
                emit(
                    Finding(
                        FindingKind.UNLINKED, claim_index=index, ordinal=slot.ordinal
                    )
                )
    for item in review.obligations:
        if item.summary.state == k2.ReviewState.OMITTED:
            emit(
                Finding(
                    FindingKind.OMITTED, obligation_id=item.obligation.obligation_id
                )
            )
    if not review.obligations:
        emit(Finding(FindingKind.EMPTY))
    return findings, by_claim, by_obligation


@dataclass(frozen=True)
class SuppliedHistory:
    """Earlier shared results with their caller-supplied scope, retained as history."""

    scope: dt.Scope
    results: tuple[RecoveryResult, ...]


@dataclass(frozen=True)
class RecoveryProjection:
    """Initial results in obligation order and the evidence behind their classification."""

    diagnosis: DiagnosisReport
    results: tuple[RecoveryResult, ...]
    observations: tuple[dt.AvailabilityFact, ...]
    references: tuple[dt.ObservationReference, ...]
    runtime_resources: tuple[tuple[UUID, tuple[dt.RuntimeResource, ...]], ...]
    history: SuppliedHistory | None


_FINDINGS = TypeAdapter(tuple[Finding, ...])


def _check_projection_report(
    report, review, query, answer, evidence, files, source_texts
):
    """Anchor transported summaries and findings to the separately supplied K2 review."""
    if not isinstance(report, DiagnosisReport) or not all(
        isinstance(items, tuple)
        for items in (report.claims, report.obligations, report.findings)
    ):
        raise TypeError("expected a diagnosis report with immutable inventories")
    _check_review(review, query, answer, evidence, files, source_texts)
    presented = k2.AnswerReview(
        report.query_id,
        report.revision,
        report.answer_id,
        report.previous_answer_id,
        report.inventory_origin,
        tuple(c.review for c in report.claims),
        tuple(o.review for o in report.obligations),
        report.conflicts,
        report.summary,
    )
    # Judgment equality excludes diagnostic metadata. Compare the complete typed transport.
    if _REVIEW.dump_json(presented, warnings="error") != _REVIEW.dump_json(
        review, warnings="error"
    ):
        raise ValueError("diagnosis and source review disagree")
    findings, by_claim, by_obligation = _finding_index(review)
    if _FINDINGS.dump_json(report.findings, warnings="error") != _FINDINGS.dump_json(
        tuple(findings), warnings="error"
    ):
        raise ValueError("diagnostic findings differ from reviewed facts")
    for view in (*report.claims, *report.obligations):
        expected = (
            by_claim[view.review.trace.claim_index]
            if isinstance(view, ClaimDiagnosis)
            else by_obligation[view.review.obligation.obligation_id]
        )
        if view.finding_refs != tuple(expected) or any(
            type(ref) is not int for ref in view.finding_refs
        ):
            raise ValueError("diagnostic finding references disagree with inventory")


def _missing_reason(report, view, observations):
    descriptions = []
    for ref in view.finding_refs:
        finding = report.findings[ref]
        fact = finding.fact
        if isinstance(fact, dt.GuardGap):
            label = f"{fact.position.value} {fact.reason.value.replace('_', ' ')} at lines {', '.join(map(str, fact.missing_lines))}"
        elif isinstance(fact, dt.AssertionGap):
            label = f"{fact.reason.value.replace('_', ' ')} ({fact.difference.replace('_', ' ')})"
        else:
            label = (
                fact.reason.value if fact is not None else finding.kind.value
            ).replace("_", " ")
        descriptions.append(label)
    reason = f"{view.review.obligation.kind.value} review is {view.review.summary.state.value}."
    if descriptions:
        reason += " Findings: " + ", ".join(dict.fromkeys(descriptions)) + "."
    if any(not obs.inventory_complete for obs in observations):
        reason += " Supplied availability inventory is incomplete."
    if any(
        obs.observation == dt.AvailabilityObservation.UNAVAILABLE
        for obs in observations
    ):
        reason += " Reported resource absence has no independent authority."
    return reason


def _initial_result(report, view, observations):
    obligation = view.review.obligation
    summary = view.review.summary
    if summary.state == k2.ReviewState.SUPPORTED:
        return RecoveryResult(
            obligation_id=obligation.obligation_id,
            status=EvidenceStatus.SATISFIED,
            supporting_evidence_ids=list(summary.supporting_ids),
        )
    # No supported producer attests to absence across all permitted alternatives.
    return RecoveryResult(
        obligation_id=obligation.obligation_id,
        status=EvidenceStatus.MISSING,
        reason=_missing_reason(report, view, observations),
    )


def project_recovery_results(
    report: DiagnosisReport,
    *,
    review: k2.AnswerReview,
    query: UserQuery,
    answer: GeneratedAnswer,
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    availability: Sequence[dt.AvailabilityFact] = (),
    references: Sequence[dt.ObservationReference] = (),
    runtime_resources: Mapping[
        UUID, dt.RuntimeResource | tuple[dt.RuntimeResource, ...]
    ]
    | None = None,
    history: SuppliedHistory | None = None,
    history_budget: int = 0,
) -> RecoveryProjection:
    """Validate an initial, zero-attempt projection. Producer declarations cannot prove absence."""
    _check_projection_report(
        report, review, query, answer, evidence, files, source_texts
    )
    scope = dt.Scope(
        query_id=query.query_id, revision=query.revision, answer_id=answer.answer_id
    )
    inventory = {
        item.obligation.obligation_id: item.obligation for item in review.obligations
    }
    observations, provenance, catalog = _validate_observations(
        scope,
        inventory,
        evidence,
        availability,
        references,
        {
            oid: value if isinstance(value, tuple) else (value,)
            for oid, value in (runtime_resources or {}).items()
        },
    )
    validation = {"evidence": evidence, "files": files, "source_texts": source_texts}

    if type(history_budget) is not int or history_budget < 0:
        raise ValueError("history budget must be a nonnegative integer")
    if history is not None:
        history = SuppliedHistory(
            dt.Scope.model_validate(history.scope.model_dump()), history.results
        )
        if (history.scope.query_id, history.scope.revision) != (
            scope.query_id,
            scope.revision,
        ) or history.scope.answer_id not in (
            scope.answer_id,
            report.previous_answer_id,
        ):
            raise ValueError("history belongs to another scope or answer version")
        saved = []
        seen = set()
        for supplied in history.results:
            record = RecoveryResult.model_validate(supplied.model_dump())
            oid = record.obligation_id
            if oid not in inventory or oid in seen:
                raise ValueError("unknown or duplicate history obligation")
            validate_recovery_result(
                record,
                inventory[oid],
                query,
                max_recovery_attempts=history_budget,
                **validation,
            )
            seen.add(oid)
            saved.append(record)
        history = SuppliedHistory(history.scope, tuple(saved))

    by_obligation = defaultdict(list)
    established = {
        eid
        for item in review.obligations
        if item.summary.state == k2.ReviewState.SUPPORTED
        for eid in item.summary.supporting_ids
    }
    for obs in observations:
        if (
            obs.observation == dt.AvailabilityObservation.UNAVAILABLE
            and obs.resource in established
        ):
            raise ValueError(
                "unavailable observation contradicts established supporting evidence"
            )
        by_obligation[obs.obligation_id].append(obs)
    results = []
    for view in report.obligations:
        obligation = view.review.obligation
        result = _initial_result(report, view, by_obligation[obligation.obligation_id])
        validate_recovery_result(
            result, obligation, query, max_recovery_attempts=0, **validation
        )
        results.append(result)
    return RecoveryProjection(
        report, tuple(results), observations, provenance, catalog, history
    )
