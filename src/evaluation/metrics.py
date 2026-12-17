"""Independent evaluation populations and review validation."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from fractions import Fraction
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.eere.verification import trace_claim_provenance
from src.schemas.evaluation import EvaluationResult, MetricKind
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceFile, SourceID

_Nonblank = Annotated[str, Field(pattern=r"\S")]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def _digest(domain: str, payload: object) -> str:
    encoded = json.dumps(
        [domain, payload], ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def answer_fingerprint(answer: GeneratedAnswer) -> str:
    """Bind the ID, query ID, and exact ordered claims and evidence IDs."""
    validated = GeneratedAnswer.model_validate(answer.model_dump(warnings=False))
    return _digest("eere-evaluation-answer-v1", validated.model_dump(mode="json"))


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class AssessmentBinding(_Record):
    manifest_id: UUID
    manifest_fingerprint: _Digest
    protocol: _Nonblank
    protocol_version: _Nonblank
    label_set_id: _Nonblank
    label_set_version: _Nonblank


class ReviewManifest(_Record):
    manifest_id: UUID
    protocol: _Nonblank
    protocol_version: _Nonblank
    label_set_id: _Nonblank
    label_set_version: _Nonblank
    reviewer_reference: _Nonblank
    query_id: UUID
    query_text: _Nonblank
    revision: CommitRef
    answer_id: UUID
    answer_fingerprint: _Digest
    # None means unknown; () means the reviewer confirmed an empty inventory.
    obligations: tuple[EvidenceObligation, ...] | None

    @property
    def binding(self) -> AssessmentBinding:
        return AssessmentBinding(
            manifest_id=self.manifest_id,
            manifest_fingerprint=_digest(
                "eere-evaluation-manifest-v1", self.model_dump(mode="json")
            ),
            protocol=self.protocol,
            protocol_version=self.protocol_version,
            label_set_id=self.label_set_id,
            label_set_version=self.label_set_version,
        )


class ClaimVerdict(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    PARTIAL = "partial"
    AMBIGUOUS = "ambiguous"


class ObligationVerdict(StrEnum):
    SATISFIED = "satisfied"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"
    AMBIGUOUS = "ambiguous"
    PARTIAL = "partial"
    OMITTED = "omitted"


class ClaimAssessment(_Record):
    binding: AssessmentBinding
    claim_index: Annotated[int, Field(ge=0)]
    verdict: ClaimVerdict
    rationale: _Nonblank


class UnavailabilityJustification(_Record):
    """Reviewer references for a finding of unavailability under the protocol."""

    protocol_rule: _Nonblank
    evidence_reference: _Nonblank


class ObligationAssessment(_Record):
    binding: AssessmentBinding
    obligation_id: UUID
    verdict: ObligationVerdict
    rationale: _Nonblank
    unavailability_justification: UnavailabilityJustification | None = None


class EvaluationReport(_Record):
    """Validated populations and verdicts for downstream metric calculation."""

    manifest: ReviewManifest
    cited_claim_indices: tuple[int, ...]
    uncited_claim_indices: tuple[int, ...]
    claim_assessments: tuple[ClaimAssessment, ...]
    obligation_assessments: tuple[ObligationAssessment, ...]

    @property
    def obligation_ids(self) -> tuple[UUID, ...] | None:
        if self.manifest.obligations is None:
            return None
        return tuple(item.obligation_id for item in self.manifest.obligations)

    @property
    def unreviewed_claim_indices(self) -> tuple[int, ...]:
        reviewed = {assessment.claim_index for assessment in self.claim_assessments}
        return tuple(
            index for index in self.cited_claim_indices if index not in reviewed
        )

    @property
    def unreviewed_obligation_ids(self) -> tuple[UUID, ...] | None:
        ids = self.obligation_ids
        if ids is None:
            return None
        reviewed = {item.obligation_id for item in self.obligation_assessments}
        return tuple(
            obligation_id for obligation_id in ids if obligation_id not in reviewed
        )


class CitationSupportEvaluation(_Record):
    result: EvaluationResult
    audit: EvaluationReport


class ObligationResolutionEvaluation(_Record):
    result: EvaluationResult
    audit: EvaluationReport


class ExpectedCase(_Record):
    case_id: _Nonblank
    review_manifest: ReviewManifest


class AggregationManifest(_Record):
    benchmark_id: _Nonblank
    system_id: _Nonblank
    run_id: _Nonblank
    metric: MetricKind
    protocol: _Nonblank
    protocol_version: _Nonblank
    label_set_id: _Nonblank
    label_set_version: _Nonblank
    cases: tuple[ExpectedCase, ...]


class CaseSubmission(_Record):
    """Original scoring inputs for one expected case."""

    case_id: _Nonblank
    query: UserQuery
    answer: GeneratedAnswer
    review_manifest: ReviewManifest
    claim_assessments: tuple[ClaimAssessment, ...] = ()
    obligation_assessments: tuple[ObligationAssessment, ...] = ()
    evidence: dict[SourceID, SourceEvidence]
    files: dict[SourceID, SourceFile]
    source_texts: dict[SourceID, str]


class CaseEvaluation(_Record):
    case_id: _Nonblank
    result: EvaluationResult
    audit: EvaluationReport
    source_fingerprint: _Digest


class EvaluationAggregate(_Record):
    manifest: AggregationManifest
    cases: tuple[CaseEvaluation, ...]
    measured_case_ids: tuple[str, ...]
    empty_case_ids: tuple[str, ...]
    missing_case_ids: tuple[str, ...]
    unmeasured_case_ids: tuple[str, ...]
    passed: int | None
    total: int | None
    micro_rate: float | None
    macro_rate: float | None
    aggregation_fingerprint: _Digest


def _protocol_identifier(manifest: ReviewManifest) -> str:
    # Encode the name and version without delimiter ambiguity.
    return json.dumps(
        [manifest.protocol, manifest.protocol_version], separators=(",", ":")
    )


def evaluate_answer(
    query: UserQuery,
    answer: GeneratedAnswer,
    manifest: ReviewManifest,
    *,
    claim_assessments: Sequence[ClaimAssessment] = (),
    obligation_assessments: Sequence[ObligationAssessment] = (),
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> EvaluationReport:
    """Validate and order independent labels. No rates are computed here."""
    query = UserQuery.model_validate(query.model_dump(warnings=False))
    answer = GeneratedAnswer.model_validate(answer.model_dump(warnings=False))
    manifest = ReviewManifest.model_validate(manifest.model_dump(warnings=False))
    if (query.query_id, query.text, query.revision) != (
        manifest.query_id,
        manifest.query_text,
        manifest.revision,
    ) or answer.query_id != query.query_id:
        raise ValueError("query or revision does not match review manifest")
    if (
        answer.answer_id != manifest.answer_id
        or answer_fingerprint(answer) != manifest.answer_fingerprint
    ):
        raise ValueError("answer version or contents do not match review manifest")

    obligations = manifest.obligations or ()
    by_id = {item.obligation_id: item for item in obligations}
    if len(by_id) != len(obligations):
        raise ValueError("duplicate obligation in review manifest")
    anchored_files = dict.fromkeys(
        item.anchor.file_id for item in obligations if item.anchor is not None
    )
    for file_id in anchored_files:
        if file_id in files:
            SourceFile.model_validate(files[file_id].model_dump(warnings=False))
    traces = trace_claim_provenance(
        query,
        answer,
        obligations=obligations,
        evidence=evidence,
        files=files,
        source_texts=source_texts,
    )
    cited = tuple(trace.claim_index for trace in traces if trace.citations)
    uncited = tuple(trace.claim_index for trace in traces if not trace.citations)
    binding = manifest.binding

    eligible_claims = set(cited)
    claims = {}
    for submitted_claim in claim_assessments:
        claim = ClaimAssessment.model_validate(
            submitted_claim.model_dump(warnings=False)
        )
        if claim.binding != binding:
            raise ValueError("claim assessment binding does not match review manifest")
        if claim.claim_index not in eligible_claims:
            raise ValueError("claim assessment references an uncited or unknown claim")
        if claim.claim_index in claims:
            raise ValueError("duplicate claim assessment")
        claims[claim.claim_index] = claim

    if manifest.obligations is None and obligation_assessments:
        raise ValueError("cannot assess obligations with an unknown inventory")
    reviewed_obligations = {}
    for submitted_obligation in obligation_assessments:
        assessment = ObligationAssessment.model_validate(
            submitted_obligation.model_dump(warnings=False)
        )
        if assessment.binding != binding:
            raise ValueError(
                "obligation assessment binding does not match review manifest"
            )
        obligation = by_id.get(assessment.obligation_id)
        if obligation is None:
            raise ValueError("obligation assessment references an unknown obligation")
        if assessment.obligation_id in reviewed_obligations:
            raise ValueError("duplicate obligation assessment")
        if (
            obligation.kind == ObligationKind.RUNTIME_OBSERVATION
            and assessment.verdict == ObligationVerdict.SATISFIED
        ):
            raise ValueError(
                "runtime satisfaction requires an approved runtime evidence handoff"
            )
        reviewed_obligations[assessment.obligation_id] = assessment

    return EvaluationReport(
        manifest=manifest,
        cited_claim_indices=cited,
        uncited_claim_indices=uncited,
        claim_assessments=tuple(claims[index] for index in cited if index in claims),
        obligation_assessments=tuple(
            reviewed_obligations[oid] for oid in by_id if oid in reviewed_obligations
        ),
    )


def evaluate_citation_support(
    query: UserQuery,
    answer: GeneratedAnswer,
    manifest: ReviewManifest,
    *,
    claim_assessments: Sequence[ClaimAssessment] = (),
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> CitationSupportEvaluation:
    """Score the complete cited-claim population using independent verdicts."""
    audit = evaluate_answer(
        query,
        answer,
        manifest,
        claim_assessments=claim_assessments,
        evidence=evidence,
        files=files,
        source_texts=source_texts,
    )
    passed = total = None
    reason = None
    if audit.unreviewed_claim_indices:
        reason = "Citation support review is incomplete."
    else:
        total = len(audit.cited_claim_indices)
        passed = sum(
            item.verdict is ClaimVerdict.SUPPORTED for item in audit.claim_assessments
        )
        if total == 0:
            reason = "The answer has no cited claims."

    return CitationSupportEvaluation(
        result=EvaluationResult(
            answer_id=audit.manifest.answer_id,
            metric=MetricKind.CITATION_SUPPORT_RATE,
            protocol=_protocol_identifier(audit.manifest),
            passed=passed,
            total=total,
            reason=reason,
        ),
        audit=audit,
    )


def evaluate_obligation_resolution(
    query: UserQuery,
    answer: GeneratedAnswer,
    manifest: ReviewManifest,
    *,
    obligation_assessments: Sequence[ObligationAssessment] = (),
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> ObligationResolutionEvaluation:
    """Score the independent obligation inventory using final reviewer verdicts."""
    audit = evaluate_answer(
        query,
        answer,
        manifest,
        obligation_assessments=obligation_assessments,
        evidence=evidence,
        files=files,
        source_texts=source_texts,
    )
    for assessment in audit.obligation_assessments:
        if (
            assessment.verdict is ObligationVerdict.UNAVAILABLE
            and assessment.unavailability_justification is None
        ):
            raise ValueError("unavailable verdict requires protocol justification")

    obligation_ids = audit.obligation_ids
    passed = total = None
    reason = None
    if obligation_ids is None:
        reason = "The required obligation inventory is unknown."
    elif audit.unreviewed_obligation_ids:
        reason = "Obligation resolution review is incomplete."
    else:
        total = len(obligation_ids)
        passed = sum(
            item.verdict is ObligationVerdict.SATISFIED
            for item in audit.obligation_assessments
        )
        if total == 0:
            reason = "The review manifest has no required obligations."

    return ObligationResolutionEvaluation(
        result=EvaluationResult(
            answer_id=audit.manifest.answer_id,
            metric=MetricKind.OBLIGATION_RESOLUTION_RATE,
            protocol=_protocol_identifier(audit.manifest),
            passed=passed,
            total=total,
            reason=reason,
        ),
        audit=audit,
    )


def _review_version(
    manifest: ReviewManifest | AggregationManifest,
) -> tuple[str, str, str, str]:
    return (
        manifest.protocol,
        manifest.protocol_version,
        manifest.label_set_id,
        manifest.label_set_version,
    )


def _population(
    manifest: AggregationManifest,
) -> tuple[AggregationManifest, dict[str, ReviewManifest]]:
    manifest = AggregationManifest.model_validate(manifest.model_dump(warnings=False))
    cases: dict[str, ReviewManifest] = {}
    answer_ids: set[UUID] = set()
    queries: set[tuple[UUID, str, str]] = set()
    for case in manifest.cases:
        review = case.review_manifest
        snapshot_query = (
            review.query_id,
            review.revision.repo_id,
            review.revision.commit,
        )
        if case.case_id in cases:
            raise ValueError("duplicate expected case ID")
        if review.answer_id in answer_ids or snapshot_query in queries:
            raise ValueError("duplicate expected answer or pinned query")
        if _review_version(review) != _review_version(manifest):
            raise ValueError("incompatible expected review protocol or label set")
        obligations = review.obligations or ()
        if len({item.obligation_id for item in obligations}) != len(obligations):
            raise ValueError("duplicate obligation in expected review")
        if any(item.query_id != review.query_id for item in obligations):
            raise ValueError("foreign obligation in expected review")
        cases[case.case_id] = review
        answer_ids.add(review.answer_id)
        queries.add(snapshot_query)
    return manifest, cases


def validate_matched_populations(
    first: AggregationManifest, second: AggregationManifest
) -> None:
    """Require equivalent benchmark cases, with independent answer reviews."""
    first, left = _population(first)
    second, right = _population(second)
    if (first.benchmark_id, first.metric, _review_version(first)) != (
        second.benchmark_id,
        second.metric,
        _review_version(second),
    ):
        raise ValueError("incompatible benchmark, metric, protocol, or label set")
    if left.keys() != right.keys():
        raise ValueError("benchmark case populations differ")
    for case_id, a in left.items():
        b = right[case_id]
        if a.obligations is None or b.obligations is None:
            raise ValueError(f"benchmark obligation inventory is unknown: {case_id}")
        if (a.query_id, a.query_text, a.revision, a.obligations) != (
            b.query_id,
            b.query_text,
            b.revision,
            b.obligations,
        ):
            raise ValueError(
                f"benchmark query, revision, or obligations differ: {case_id}"
            )


def _score_case(submission: CaseSubmission, metric: MetricKind) -> CaseEvaluation:
    source_inputs = {
        "evidence": submission.evidence,
        "files": submission.files,
        "source_texts": submission.source_texts,
    }
    query, answer, review = (
        submission.query,
        submission.answer,
        submission.review_manifest,
    )
    if metric is MetricKind.CITATION_SUPPORT_RATE:
        if submission.obligation_assessments:
            raise ValueError("citation support accepts only claim assessments")
        score = evaluate_citation_support(
            query,
            answer,
            review,
            claim_assessments=submission.claim_assessments,
            **source_inputs,
        )
    else:
        if submission.claim_assessments:
            raise ValueError(
                "obligation resolution accepts only obligation assessments"
            )
        score = evaluate_obligation_resolution(
            query,
            answer,
            review,
            obligation_assessments=submission.obligation_assessments,
            **source_inputs,
        )
    return CaseEvaluation(
        case_id=submission.case_id,
        result=score.result,
        audit=score.audit,
        source_fingerprint=_digest(
            "eere-aggregation-source-v1",
            submission.model_dump(mode="json", include=set(source_inputs)),
        ),
    )


def aggregate_evaluation(
    manifest: AggregationManifest, submissions: Sequence[CaseSubmission]
) -> EvaluationAggregate:
    """Recompute per-answer scores and project one metric for a locked population."""
    manifest, expected = _population(manifest)
    submitted: dict[str, CaseSubmission] = {}
    for item in submissions:
        if vars(item).keys() - CaseSubmission.model_fields.keys():
            raise ValueError("unexpected submission fields")
        case = CaseSubmission.model_validate(item.model_dump(warnings=False))
        if case.case_id not in expected:
            raise ValueError(f"unexpected submission: {case.case_id}")
        if case.case_id in submitted:
            raise ValueError(f"duplicate submission: {case.case_id}")
        if case.review_manifest.binding != expected[case.case_id].binding:
            raise ValueError(
                f"submission does not match expected review: {case.case_id}"
            )
        submitted[case.case_id] = case

    cases = tuple(
        _score_case(submitted[key], manifest.metric)
        for key in expected
        if key in submitted
    )
    missing = tuple(key for key in expected if key not in submitted)
    measured = []
    empty = []
    unmeasured = []
    passed = total = 0
    macro_sum = Fraction(0)
    for case in cases:
        p, n = case.result.passed, case.result.total
        if p is None or n is None:
            unmeasured.append(case.case_id)
        elif n == 0:
            empty.append(case.case_id)
        else:
            measured.append(case.case_id)
            passed += p
            total += n
            macro_sum += Fraction(p, n)

    complete = not (missing or unmeasured)
    fingerprint = _digest(
        "eere-aggregation-v1",
        [
            manifest.model_dump(mode="json"),
            [case.model_dump(mode="json") for case in cases],
        ],
    )
    return EvaluationAggregate(
        manifest=manifest,
        cases=cases,
        measured_case_ids=tuple(measured),
        empty_case_ids=tuple(empty),
        missing_case_ids=missing,
        unmeasured_case_ids=tuple(unmeasured),
        passed=passed if complete else None,
        total=total if complete else None,
        micro_rate=float(Fraction(passed, total)) if complete and total else None,
        macro_rate=float(macro_sum / len(measured)) if complete and measured else None,
        aggregation_fingerprint=fingerprint,
    )


class MeasurementKind(StrEnum):
    SYNTHETIC_FIXTURE = "synthetic_fixture"
    EXECUTED_BENCHMARK = "executed_benchmark"


class EvaluationRunInput(_Record):
    measurement_kind: MeasurementKind
    csr_manifest: AggregationManifest
    orr_manifest: AggregationManifest
    csr_submissions: tuple[CaseSubmission, ...] = ()
    orr_submissions: tuple[CaseSubmission, ...] = ()


class EvaluationRunReport(_Record):
    format_version: Literal["eere-evaluation-report-v1"] = "eere-evaluation-report-v1"
    measurement_kind: MeasurementKind
    csr: EvaluationAggregate
    orr: EvaluationAggregate
    report_fingerprint: _Digest


class CaseDelta(_Record):
    case_id: _Nonblank
    percentage_points: float | None
    reason: str | None


class MetricComparison(_Record):
    metric: MetricKind
    micro_percentage_points: float | None
    macro_percentage_points: float | None
    headline_reason: str | None
    cases: tuple[CaseDelta, ...]


class EvaluationRunComparison(_Record):
    format_version: Literal["eere-evaluation-comparison-v1"] = (
        "eere-evaluation-comparison-v1"
    )
    baseline: EvaluationRunReport
    candidate: EvaluationRunReport
    csr: MetricComparison
    orr: MetricComparison


def _run_identity(manifest: AggregationManifest) -> tuple[str, str, str]:
    return manifest.benchmark_id, manifest.system_id, manifest.run_id


def build_evaluation_report(run: EvaluationRunInput) -> EvaluationRunReport:
    """Build a report from the registered manifests and original submissions."""
    if not isinstance(run.measurement_kind, MeasurementKind):
        raise TypeError("invalid evaluation measurement kind")
    csr, cited_cases = _population(run.csr_manifest)
    orr, required_cases = _population(run.orr_manifest)
    if (
        csr.metric is not MetricKind.CITATION_SUPPORT_RATE
        or orr.metric is not MetricKind.OBLIGATION_RESOLUTION_RATE
    ):
        raise ValueError("a report requires one CSR and one ORR manifest in that order")
    if _run_identity(csr) != _run_identity(orr) or _review_version(
        csr
    ) != _review_version(orr):
        raise ValueError("CSR and ORR must describe the same run and review versions")
    if cited_cases.keys() != required_cases.keys():
        raise ValueError("CSR and ORR expected case populations differ")
    for case_id, review in cited_cases.items():
        if review.binding != required_cases[case_id].binding:
            raise ValueError(f"CSR and ORR review bindings differ: {case_id}")

    citation = aggregate_evaluation(csr, run.csr_submissions)
    obligation = aggregate_evaluation(orr, run.orr_submissions)
    return EvaluationRunReport(
        measurement_kind=run.measurement_kind,
        csr=citation,
        orr=obligation,
        report_fingerprint=_digest(
            "eere-evaluation-report-v1",
            [
                run.measurement_kind.value,
                citation.aggregation_fingerprint,
                obligation.aggregation_fingerprint,
            ],
        ),
    )


def _case_rate(case: CaseEvaluation) -> Fraction | None:
    p, n = case.result.passed, case.result.total
    return Fraction(p, n) if p is not None and n else None


def _case_delta(
    case_id: str, left: CaseEvaluation | None, right: CaseEvaluation | None
) -> CaseDelta:
    if left is None or right is None:
        return CaseDelta(
            case_id=case_id,
            percentage_points=None,
            reason="Case missing on one or both sides.",
        )
    a, b = _case_rate(left), _case_rate(right)
    if a is None or b is None:
        return CaseDelta(
            case_id=case_id,
            percentage_points=None,
            reason="Case rate undefined on one or both sides.",
        )
    return CaseDelta(
        case_id=case_id, percentage_points=float(100 * (b - a)), reason=None
    )


def _exact_rates(aggregate: EvaluationAggregate) -> tuple[Fraction, Fraction] | None:
    p, n = aggregate.passed, aggregate.total
    if p is None or not n:
        return None
    rates = [rate for case in aggregate.cases if (rate := _case_rate(case)) is not None]
    return Fraction(p, n), sum(rates, Fraction(0)) / len(rates)


def _compare_metric(
    left: EvaluationAggregate, right: EvaluationAggregate
) -> MetricComparison:
    validate_matched_populations(left.manifest, right.manifest)
    left_cases = {case.case_id: case for case in left.cases}
    right_cases = {case.case_id: case for case in right.cases}
    a, b = _exact_rates(left), _exact_rates(right)
    micro = macro = None
    reason = None
    if a is None or b is None:
        reason = "Aggregate rate undefined on one or both sides."
    elif set(left.measured_case_ids) != set(right.measured_case_ids):
        reason = "Measured case populations differ."
    else:
        micro = float(100 * (b[0] - a[0]))
        macro = float(100 * (b[1] - a[1]))
    return MetricComparison(
        metric=left.manifest.metric,
        micro_percentage_points=micro,
        macro_percentage_points=macro,
        headline_reason=reason,
        cases=tuple(
            _case_delta(
                case.case_id,
                left_cases.get(case.case_id),
                right_cases.get(case.case_id),
            )
            for case in left.manifest.cases
        ),
    )


def compare_evaluation_runs(
    baseline: EvaluationRunInput, candidate: EvaluationRunInput
) -> EvaluationRunComparison:
    left = build_evaluation_report(baseline)
    right = build_evaluation_report(candidate)
    if left.measurement_kind != right.measurement_kind:
        raise ValueError(
            "synthetic fixtures and executed benchmarks cannot be compared"
        )
    return EvaluationRunComparison(
        baseline=left,
        candidate=right,
        csr=_compare_metric(left.csr, right.csr),
        orr=_compare_metric(left.orr, right.orr),
    )


_Report = EvaluationRunReport | EvaluationRunComparison


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def evaluation_report_json(report: _Report) -> str:
    """Serialize a report from the builders or replay validators."""
    return _canonical_json(report.model_dump(mode="json"))


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON report key")
        result[key] = value
    return result


def _check_report_replay(payload: str, rebuilt: _Report) -> None:
    received = json.loads(payload, object_pairs_hook=_unique_json_object)
    if _canonical_json(received) != evaluation_report_json(rebuilt):
        raise ValueError("imported evaluation report does not match replay")


def validate_evaluation_report_json(
    payload: str, run: EvaluationRunInput
) -> EvaluationRunReport:
    """Accept an import only when it matches original-input replay."""
    rebuilt = build_evaluation_report(run)
    _check_report_replay(payload, rebuilt)
    return rebuilt


def validate_evaluation_comparison_json(
    payload: str, baseline: EvaluationRunInput, candidate: EvaluationRunInput
) -> EvaluationRunComparison:
    rebuilt = compare_evaluation_runs(baseline, candidate)
    _check_report_replay(payload, rebuilt)
    return rebuilt


def _rate_text(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.2%}"


def _pp_text(value: float | None) -> str:
    return "undefined" if value is None else f"{value:+.2f} pp"


def _counts_text(passed: int | None, total: int | None) -> str:
    return "unmeasured" if passed is None else f"{passed}/{total}"


def _render_run(report: EvaluationRunReport) -> list[str]:
    header = (
        "Synthetic fixture results"
        if report.measurement_kind is MeasurementKind.SYNTHETIC_FIXTURE
        else "Executed benchmark measurements (caller declared)"
    )
    manifest = report.csr.manifest
    lines = [
        (
            f"{header} | benchmark {_canonical_json(manifest.benchmark_id)}"
            f" | system {_canonical_json(manifest.system_id)} | run {_canonical_json(manifest.run_id)}"
        ),
        (
            f"Protocol {_canonical_json(_review_version(manifest)[:2])}"
            f" | label set {_canonical_json(_review_version(manifest)[2:])}"
            f" | report {report.report_fingerprint}"
        ),
    ]
    for name, aggregate in (("CSR", report.csr), ("ORR", report.orr)):
        lines.append(
            f"{name}: {_counts_text(aggregate.passed, aggregate.total)}"
            f" | micro {_rate_text(aggregate.micro_rate)} | macro {_rate_text(aggregate.macro_rate)}"
            f" | measured {len(aggregate.measured_case_ids)}/{len(aggregate.manifest.cases)}"
            f" | aggregate {aggregate.aggregation_fingerprint}"
        )
        cases = {case.case_id: case for case in aggregate.cases}
        for expected in aggregate.manifest.cases:
            case = cases.get(expected.case_id)
            review = expected.review_manifest
            lines.append(
                f"  {_canonical_json(expected.case_id)} | query {review.query_id}"
                f" | revision {_canonical_json(review.revision.repo_id)}@{review.revision.commit}"
                f" | answer {review.answer_id} | review {review.binding.manifest_fingerprint}"
            )
            if case is None:
                lines.append("    missing case")
                continue
            result, audit = case.result, case.audit
            lines.append(
                f"    {_counts_text(result.passed, result.total)} | {_rate_text(result.rate)}"
                f" | source {case.source_fingerprint}"
            )
            if result.reason is not None:
                lines.append(f"    {_canonical_json(result.reason)}")
            lines.append(
                f"    uncited claims {_canonical_json(audit.uncited_claim_indices)}"
            )
            if aggregate.manifest.metric is MetricKind.CITATION_SUPPORT_RATE:
                lines.append(
                    f"    unreviewed claims {_canonical_json(audit.unreviewed_claim_indices)}"
                )
                for item in audit.claim_assessments:
                    lines.append(f"    claim {item.claim_index}: {item.verdict}")
            else:
                unreviewed = audit.unreviewed_obligation_ids
                ids = (
                    "unknown"
                    if unreviewed is None
                    else _canonical_json([str(key) for key in unreviewed])
                )
                lines.append(f"    unreviewed obligations {ids}")
                for item in audit.obligation_assessments:
                    lines.append(f"    obligation {item.obligation_id}: {item.verdict}")
    return lines


def render_evaluation_report(report: _Report) -> str:
    """Render the same canonical audit in plain text."""
    if isinstance(report, EvaluationRunReport):
        return "\n".join(_render_run(report))
    lines = [
        "Baseline",
        *_render_run(report.baseline),
        "Candidate",
        *_render_run(report.candidate),
    ]
    for name, comparison in (("CSR", report.csr), ("ORR", report.orr)):
        lines.append(
            f"{name} delta: micro {_pp_text(comparison.micro_percentage_points)}"
            f" | macro {_pp_text(comparison.macro_percentage_points)}"
        )
        if comparison.headline_reason is not None:
            lines.append(f"  {comparison.headline_reason}")
        for case in comparison.cases:
            suffix = f" | {case.reason}" if case.reason is not None else ""
            lines.append(
                f"  {_canonical_json(case.case_id)}: {_pp_text(case.percentage_points)}{suffix}"
            )
    return "\n".join(lines)
