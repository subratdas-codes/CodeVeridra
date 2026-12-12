"""Pinned benchmark definitions and run metadata, without execution."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import StrEnum
from io import StringIO
from typing import Annotated, Self
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.evaluation.metrics import MeasurementKind, ReviewManifest, answer_fingerprint
from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)

_Nonblank = Annotated[str, Field(pattern=r"\S")]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Count = Annotated[int, Field(ge=0)]
_Positive = Annotated[int, Field(gt=0)]


def _digest(domain: str, payload: object) -> str:
    text = json.dumps(
        [domain, payload], ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class BenchmarkSplit(StrEnum):
    SMOKE = "smoke"
    DEVELOPMENT = "development"
    HELD_OUT = "held_out"


class QuestionCategory(StrEnum):
    DEFINITION = "definition"
    LEXICAL = "lexical"
    CROSS_FILE = "cross_file"
    GUARDS = "guards"
    AMBIGUITY = "ambiguity"
    HISTORICAL_UNICODE = "historical_unicode"
    RUNTIME_UNCERTAINTY = "runtime_uncertainty"
    UNSUPPORTED = "unsupported"


class BenchmarkCase(_Record):
    """Public case metadata. Only the query belongs in the system prompt."""

    case_id: _Nonblank
    group_id: _Nonblank
    split: BenchmarkSplit
    category: QuestionCategory
    query: UserQuery

    @property
    def fingerprint(self) -> str:
        return _digest("eere-benchmark-case-v1", self.model_dump(mode="json"))


class BenchmarkManifest(_Record):
    """System-facing registry with no ground truth or retrieval labels."""

    benchmark_id: _Nonblank
    version: _Nonblank
    synthetic: bool
    protocol: _Nonblank
    protocol_version: _Nonblank
    label_set_id: _Nonblank
    label_set_version: _Nonblank
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1)


class ObligationExpectation(_Record):
    obligation: EvidenceObligation
    acceptable_claims: tuple[_Nonblank, ...] = ()
    # Spans inside a group are jointly required. Groups are alternatives.
    evidence_alternatives: tuple[tuple[SourceLocation, ...], ...] = ()
    uncertainty: _Nonblank | None = None


class RelevanceJudgment(_Record):
    span: SourceLocation
    relevant: bool


class RelevanceCoverage(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


class BenchmarkLabels(_Record):
    """Reviewer-only ground truth, bound to an exact registered question."""

    case_id: _Nonblank
    case_fingerprint: _Digest
    reviewer_reference: _Nonblank
    expectations: tuple[ObligationExpectation, ...]
    relevance_population: tuple[SourceLocation, ...]
    relevance_judgments: tuple[RelevanceJudgment, ...]
    relevance_coverage: RelevanceCoverage


class ValidatedBenchmark(_Record):
    manifest: BenchmarkManifest
    labels: tuple[BenchmarkLabels, ...]
    dataset_fingerprint: _Digest


def _check_span(
    span: SourceLocation, revision: CommitRef, files: Mapping[SourceID, SourceFile]
) -> None:
    file = files.get(span.file_id)
    if file is None:
        raise ValueError("unknown benchmark evidence file")
    if file.revision != revision:
        raise ValueError("benchmark evidence crosses the pinned revision")
    validate_location(span, file)


def _validate_labels(
    labels: BenchmarkLabels,
    case: BenchmarkCase,
    files: Mapping[SourceID, SourceFile],
    obligation_ids: set[UUID],
) -> BenchmarkLabels:
    if labels.case_fingerprint != case.fingerprint:
        raise ValueError("benchmark labels do not match the registered case")
    for expectation in labels.expectations:
        obligation = expectation.obligation
        if obligation.query_id != case.query.query_id:
            raise ValueError("benchmark obligation belongs to another query")
        if obligation.obligation_id in obligation_ids:
            raise ValueError("duplicate benchmark obligation ID")
        obligation_ids.add(obligation.obligation_id)
        if obligation.anchor is not None:
            _check_span(obligation.anchor, case.query.revision, files)
        if obligation.kind is ObligationKind.RUNTIME_OBSERVATION and (
            expectation.uncertainty is None
            or expectation.evidence_alternatives
            or expectation.acceptable_claims
        ):
            raise ValueError(
                "runtime ground truth must preserve uncertainty without static proof"
            )
        if not expectation.evidence_alternatives and expectation.uncertainty is None:
            raise ValueError(
                "benchmark expectation needs evidence alternatives or uncertainty"
            )
        if expectation.evidence_alternatives and not expectation.acceptable_claims:
            raise ValueError("evidence alternatives require acceptable claims")
        groups = set()
        for group in expectation.evidence_alternatives:
            spans = frozenset(group)
            if not group or len(spans) != len(group) or spans in groups:
                raise ValueError("empty or duplicate benchmark evidence alternative")
            groups.add(spans)
            for span in group:
                _check_span(span, case.query.revision, files)

    population = set(labels.relevance_population)
    if len(population) != len(labels.relevance_population):
        raise ValueError("duplicate benchmark relevance span")
    for span in labels.relevance_population:
        _check_span(span, case.query.revision, files)
    judgments = {}
    for item in labels.relevance_judgments:
        if item.span not in population or item.span in judgments:
            raise ValueError("duplicate or out-of-population relevance judgment")
        judgments[item.span] = item
    complete = len(judgments) == len(population)
    if complete != (labels.relevance_coverage is RelevanceCoverage.COMPLETE):
        raise ValueError("relevance coverage disagrees with the declared population")
    return labels.model_copy(
        update={
            "relevance_judgments": tuple(
                judgments[span]
                for span in labels.relevance_population
                if span in judgments
            )
        }
    )


def validate_benchmark(
    manifest: BenchmarkManifest,
    labels: Sequence[BenchmarkLabels],
    *,
    files: Mapping[SourceID, SourceFile],
) -> ValidatedBenchmark:
    """Lock case and label identities, splits, and pinned source spans."""
    manifest = BenchmarkManifest.model_validate(manifest.model_dump(warnings=False))
    checked_files = {}
    for key, file in files.items():
        checked = SourceFile.model_validate(file.model_dump(warnings=False))
        if checked.file_id != key:
            raise ValueError("misindexed benchmark source file")
        checked_files[key] = checked
    snapshots = {file.revision for file in checked_files.values()}

    cases = {}
    groups: dict[str, BenchmarkSplit] = {}
    query_ids = set()
    questions = set()
    for case in manifest.cases:
        if case.query.revision not in snapshots:
            raise ValueError("benchmark case has no registered source snapshot")
        question_key = (case.query.revision, case.query.text)
        if (
            case.case_id in cases
            or case.query.query_id in query_ids
            or question_key in questions
        ):
            raise ValueError("duplicate benchmark case or query")
        if groups.setdefault(case.group_id, case.split) is not case.split:
            raise ValueError("benchmark group crosses splits")
        cases[case.case_id] = case
        query_ids.add(case.query.query_id)
        questions.add(question_key)

    indexed = {}
    for item in labels:
        label = BenchmarkLabels.model_validate(item.model_dump(warnings=False))
        if label.case_id not in cases or label.case_id in indexed:
            raise ValueError("duplicate or unknown benchmark label case")
        indexed[label.case_id] = label
    if indexed.keys() != cases.keys():
        raise ValueError("missing reviewer labels for expected benchmark cases")
    obligation_ids: set[UUID] = set()
    ordered = tuple(
        _validate_labels(indexed[key], case, checked_files, obligation_ids)
        for key, case in cases.items()
    )
    return ValidatedBenchmark(
        manifest=manifest,
        labels=ordered,
        dataset_fingerprint=_digest(
            "eere-benchmark-dataset-v1",
            [
                manifest.model_dump(mode="json"),
                [item.model_dump(mode="json") for item in ordered],
            ],
        ),
    )


def benchmark_review_manifest(
    benchmark: ValidatedBenchmark,
    case_id: str,
    answer: GeneratedAnswer,
    *,
    manifest_id: UUID,
) -> ReviewManifest:
    """Project independent obligations into the K6 answer-specific review boundary."""
    for case, labels in zip(benchmark.manifest.cases, benchmark.labels, strict=True):
        if case.case_id == case_id:
            break
    else:
        raise ValueError("unknown benchmark case")
    if answer.query_id != case.query.query_id:
        raise ValueError("answer belongs to another benchmark query")
    public = benchmark.manifest
    return ReviewManifest(
        manifest_id=manifest_id,
        protocol=public.protocol,
        protocol_version=public.protocol_version,
        label_set_id=public.label_set_id,
        label_set_version=public.label_set_version,
        reviewer_reference=f"{labels.reviewer_reference} [dataset {benchmark.dataset_fingerprint}]",
        query_id=case.query.query_id,
        query_text=case.query.text,
        revision=case.query.revision,
        answer_id=answer.answer_id,
        answer_fingerprint=answer_fingerprint(answer),
        obligations=tuple(item.obligation for item in labels.expectations),
    )


class RagArm(StrEnum):
    VECTOR = "vector"
    HYBRID = "hybrid"
    GRAPH = "graph"
    GUARDED = "guarded"
    GUARDED_EERE = "guarded_eere"


class ComponentPin(_Record):
    component: _Nonblank
    version: _Nonblank


class ExperimentConfig(_Record):
    """Frozen configuration metadata for an intended arm."""

    arm: RagArm
    dataset_fingerprint: _Digest
    split: BenchmarkSplit
    measurement_kind: MeasurementKind
    components: tuple[ComponentPin, ...] = Field(min_length=1)
    index_fingerprint: _Digest | None = None
    decoding_profile: _Nonblank
    seed: _Count | None = None
    top_k: _Positive
    context_token_limit: _Positive
    max_graph_hops: _Count
    max_model_calls: _Positive
    max_recovery_attempts: _Count

    @model_validator(mode="after")
    def check_arm(self) -> Self:
        if len({item.component for item in self.components}) != len(self.components):
            raise ValueError("duplicate experiment component")
        if self.arm in (RagArm.VECTOR, RagArm.HYBRID) and self.max_graph_hops:
            raise ValueError("non-graph arms cannot expand the graph")
        if self.arm is not RagArm.GUARDED_EERE and self.max_recovery_attempts:
            raise ValueError("only the EERE arm has a recovery budget")
        return self

    @property
    def fingerprint(self) -> str:
        return _digest("eere-experiment-config-v1", self.model_dump(mode="json"))


class RunStatus(StrEnum):
    NOT_RUN = "not_run"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"
    SUCCEEDED = "succeeded"


class RunCost(_Record):
    latency_ns: _Count
    retrieval_calls: _Count
    model_calls: _Count
    recovery_attempts: _Count


class RunRecord(_Record):
    """One case outcome. An unavailable arm has no answer or measurements."""

    run_id: UUID
    case_id: _Nonblank
    config_fingerprint: _Digest
    status: RunStatus
    answer_id: UUID | None = None
    cost: RunCost | None = None
    reason: _Nonblank | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if self.status is RunStatus.SUCCEEDED:
            if self.answer_id is None or self.cost is None:
                raise ValueError("successful run requires an answer and measured cost")
        else:
            if self.reason is None or self.answer_id is not None:
                raise ValueError(
                    "unsuccessful or unexecuted run requires a reason and no answer"
                )
            if self.status is not RunStatus.FAILED and self.cost is not None:
                raise ValueError("unexecuted run cannot carry measured cost")
        return self


def validate_run_record(
    record: RunRecord, config: ExperimentConfig, benchmark: ValidatedBenchmark
) -> RunRecord:
    """Check configuration, split membership, and budgets without running an arm."""
    config = ExperimentConfig.model_validate(config.model_dump(warnings=False))
    record = RunRecord.model_validate(record.model_dump(warnings=False))
    if (
        config.dataset_fingerprint != benchmark.dataset_fingerprint
        or record.config_fingerprint != config.fingerprint
    ):
        raise ValueError("run, configuration, and benchmark fingerprints do not match")
    if (
        benchmark.manifest.synthetic
        and config.measurement_kind is not MeasurementKind.SYNTHETIC_FIXTURE
    ):
        raise ValueError(
            "synthetic benchmark cannot be marked as an executed benchmark"
        )
    if not any(
        case.case_id == record.case_id and case.split is config.split
        for case in benchmark.manifest.cases
    ):
        raise ValueError("run case does not belong to the configured benchmark split")
    if record.cost is not None and (
        record.cost.model_calls > config.max_model_calls
        or record.cost.recovery_attempts > config.max_recovery_attempts
    ):
        raise ValueError("run cost exceeds the configured budget")
    return record


class SyntheticPilot(_Record):
    dataset: ValidatedBenchmark
    files: dict[SourceID, SourceFile]
    source_texts: dict[SourceID, str]


def synthetic_pilot() -> SyntheticPilot:
    """In-memory corpus and independent labels for plumbing checks only."""
    smoke = CommitRef(repo_id="synthetic/billing", commit="1" * 40)
    dev = CommitRef(repo_id="synthetic/utility", commit="2" * 40)
    held = CommitRef(repo_id="synthetic/dispatch", commit="3" * 40)
    historical = CommitRef(repo_id="synthetic/unicode", commit="4" * 40)
    later = CommitRef(repo_id=historical.repo_id, commit="5" * 40)
    files: dict[SourceID, SourceFile] = {}
    source_texts: dict[SourceID, str] = {}
    cases: list[BenchmarkCase] = []
    labels: list[BenchmarkLabels] = []

    def source(revision, path, text):
        file_id = revision.file_id_for(path)
        files[file_id] = SourceFile(
            file_id=file_id,
            revision=revision,
            path=path,
            line_count=sum(1 for _ in StringIO(text, newline="")),
        )
        source_texts[file_id] = text
        return file_id

    def span(file_id, start, end):
        return SourceLocation(file_id=file_id, start_line=start, end_line=end)

    def add(
        case_id,
        group,
        split,
        category,
        revision,
        question,
        expectations,
        unjudged=(),
        irrelevant=(),
    ):
        query_id = uuid5(NAMESPACE_URL, f"codeveridra-k7-pilot:{case_id}")
        case = BenchmarkCase(
            case_id=case_id,
            group_id=group,
            split=split,
            category=category,
            query=UserQuery(query_id=query_id, revision=revision, text=question),
        )
        rows = []
        for index, (
            kind,
            requirement,
            anchor,
            claim,
            evidence,
            uncertainty,
        ) in enumerate(expectations):
            rows.append(
                ObligationExpectation(
                    obligation=EvidenceObligation(
                        obligation_id=uuid5(query_id, str(index)),
                        query_id=query_id,
                        kind=kind,
                        requirement=requirement,
                        anchor=anchor,
                    ),
                    acceptable_claims=(claim,) if claim else (),
                    evidence_alternatives=(evidence,) if evidence else (),
                    uncertainty=uncertainty,
                )
            )
        relevant = tuple(
            dict.fromkeys(
                location
                for row in rows
                for group in row.evidence_alternatives
                for location in group
            )
        )
        cases.append(case)
        labels.append(
            BenchmarkLabels(
                case_id=case_id,
                case_fingerprint=case.fingerprint,
                reviewer_reference="manually specified synthetic pilot expectations",
                expectations=tuple(rows),
                relevance_population=relevant + irrelevant + unjudged,
                relevance_judgments=tuple(
                    RelevanceJudgment(span=location, relevant=location in relevant)
                    for location in relevant + irrelevant
                ),
                relevance_coverage=RelevanceCoverage.INCOMPLETE
                if unjudged
                else RelevanceCoverage.COMPLETE,
            )
        )

    billing = source(
        smoke,
        "billing.py",
        "def charge(ready, approved):\n    if ready:\n        if approved:\n            send()\n\ndef send():\n    pass\n",
    )
    add(
        "billing-smoke",
        "billing",
        BenchmarkSplit.SMOKE,
        QuestionCategory.GUARDS,
        smoke,
        "What guards send(), and did it run in the last job?",
        (
            (
                "branch_condition",
                "Establish both guards.",
                span(billing, 4, 4),
                "Both ready and approved must hold.",
                (span(billing, 2, 4),),
                None,
            ),
            (
                "runtime_observation",
                "Establish whether the call ran.",
                span(billing, 4, 4),
                None,
                (),
                "No authorized run record is supplied.",
            ),
        ),
    )
    utility = source(
        dev, "util.py", "def normalize_port(value):\n    return int(value)\n"
    )
    for case_id, category, question in (
        (
            "port-definition",
            QuestionCategory.DEFINITION,
            "Where is normalize_port defined?",
        ),
        (
            "port-paraphrase",
            QuestionCategory.LEXICAL,
            "Which helper converts a configured port string to an integer?",
        ),
    ):
        add(
            case_id,
            "port-helper",
            BenchmarkSplit.DEVELOPMENT,
            category,
            dev,
            question,
            (
                (
                    "source_definition",
                    "Identify the port helper.",
                    span(utility, 1, 2),
                    "normalize_port in util.py.",
                    (span(utility, 1, 2),),
                    None,
                ),
            ),
        )
    dispatch = source(
        held,
        "dispatch.py",
        "from delivery import send\n\ndef dispatch(ready, approved):\n"
        "    if ready:\n        if approved:\n            send()\n"
        "    else:\n        defer()\n\ndef dynamic(handler):\n    handler()\n",
    )
    delivery = source(held, "delivery.py", "def send():\n    pass\n")
    backup = source(held, "backup.py", "def send():\n    return None\n")
    held_rows = (
        (
            "dispatch-target",
            QuestionCategory.CROSS_FILE,
            "Which send does dispatch invoke?",
            (
                "call_target",
                "Resolve the imported target.",
                span(dispatch, 6, 6),
                "dispatch calls delivery.send.",
                (span(dispatch, 1, 1), span(dispatch, 6, 6), span(delivery, 1, 1)),
                None,
            ),
        ),
        (
            "dispatch-else",
            QuestionCategory.GUARDS,
            "When does dispatch defer?",
            (
                "branch_condition",
                "Establish the else-branch polarity.",
                span(dispatch, 8, 8),
                "defer is called on the false branch of ready.",
                (span(dispatch, 4, 8),),
                None,
            ),
        ),
        (
            "ambiguous-send",
            QuestionCategory.AMBIGUITY,
            "Where is send defined without a module qualifier?",
            (
                "source_definition",
                "Identify the intended send definition.",
                None,
                None,
                (),
                "The name alone is ambiguous between delivery.py and backup.py.",
            ),
        ),
        (
            "dynamic-handler",
            QuestionCategory.UNSUPPORTED,
            "Which callable will dynamic invoke?",
            (
                "call_target",
                "Resolve the runtime-supplied callable.",
                span(dispatch, 11, 11),
                None,
                (),
                "The call target depends on the runtime argument.",
            ),
        ),
        (
            "dispatch-runtime",
            QuestionCategory.RUNTIME_UNCERTAINTY,
            "Did dispatch call send in the last job?",
            (
                "runtime_observation",
                "Establish execution of send.",
                span(dispatch, 6, 6),
                None,
                (),
                "Static guards and call sites do not determine execution.",
            ),
        ),
    )
    for case_id, category, question, expectation in held_rows:
        add(
            case_id,
            "dispatch-family",
            BenchmarkSplit.HELD_OUT,
            category,
            held,
            question,
            (expectation,),
            unjudged=(span(dispatch, 10, 11),) if case_id == "dispatch-target" else (),
            irrelevant=(span(backup, 1, 2),) if case_id == "dispatch-target" else (),
        )
    unicode = source(historical, "units.py", "def Kelvin():\r\n    return 1\r")
    source(later, "units.py", "def Celsius():\n    return 2\n")
    add(
        "historical-kelvin",
        "units-history",
        BenchmarkSplit.HELD_OUT,
        QuestionCategory.HISTORICAL_UNICODE,
        historical,
        "Where is Kelvin defined at the historical revision?",
        (
            (
                "source_definition",
                "Identify the historical Unicode definition.",
                span(unicode, 1, 2),
                "Kelvin is defined in units.py with source spelling Kelvin.",
                (span(unicode, 1, 2),),
                None,
            ),
        ),
    )
    manifest = BenchmarkManifest(
        benchmark_id="synthetic-k7-pilot",
        version="1",
        synthetic=True,
        protocol="independent-source-review",
        protocol_version="1",
        label_set_id="synthetic-k7-pilot-labels",
        label_set_version="1",
        cases=tuple(cases),
    )
    return SyntheticPilot(
        dataset=validate_benchmark(manifest, labels, files=files),
        files=files,
        source_texts=source_texts,
    )
