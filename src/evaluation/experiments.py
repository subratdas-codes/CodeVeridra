"""Bounded fixture execution and a separate independent review handoff."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from time import monotonic_ns
from typing import Annotated, TypeVar
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.eere.correction import LoopStop, StepDecision, run_recovery_loop
from src.eere.diagnosis import diagnose_review
from src.eere.recovery import (
    FollowGraphBatch,
    FollowGraphPlan,
    RecoveryContext,
    SearchChunksBatch,
    SearchChunksOutcome,
    SearchChunksPlan,
)
from src.eere.review import ReviewedSlot, review_answer
from src.evaluation.benchmark import (
    ExperimentConfig,
    RagArm,
    RunCost,
    RunRecord,
    RunStatus,
    ValidatedBenchmark,
    benchmark_review_manifest,
    validate_run_record,
)
from src.evaluation.metrics import (
    AggregationManifest,
    CaseSubmission,
    ClaimAssessment,
    EvaluationRunInput,
    EvaluationRunReport,
    ExpectedCase,
    MeasurementKind,
    ObligationAssessment,
    ReviewManifest,
    build_evaluation_report,
    evaluate_citation_support,
    evaluate_obligation_resolution,
)
from src.schemas.code import CodeSymbol
from src.schemas.evaluation import MetricKind
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import GeneratedAnswer, UserQuery, validate_answer
from src.schemas.graph import GraphNode, GraphRelationship, validate_relationship
from src.schemas.recovery import RecoveryAction
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    read_source_span,
)

_Count = Annotated[int, Field(ge=0)]
_Nonblank = Annotated[str, Field(pattern=r"\S")]
_T = TypeVar("_T")


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


def _fingerprint(domain: str, payload: object) -> str:
    data = json.dumps(
        [domain, payload], ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("ascii")).hexdigest()


class FixtureCorpus(_Record):
    revision: CommitRef
    files: dict[SourceID, SourceFile]
    source_texts: dict[SourceID, str]
    nodes: dict[SourceID, GraphNode] = Field(default_factory=dict)
    symbols: dict[SourceID, CodeSymbol] = Field(default_factory=dict)
    relationships: tuple[GraphRelationship, ...] = ()


class RetrievalRequest(_Record):
    query: UserQuery
    top_k: int
    lexical_fusion: bool
    graph_hops: int
    include_guards: bool


class ContextSpan(_Record):
    evidence: SourceEvidence
    text: str


class GenerationRequest(_Record):
    query: UserQuery
    context: tuple[ContextSpan, ...]
    answer_id: UUID
    decoding_profile: str
    seed: int | None
    max_output_tokens: int


class DraftReply(_Record):
    answer: GeneratedAnswer
    slots: tuple[ReviewedSlot, ...] = ()
    input_tokens: _Count | None = None
    output_tokens: _Count | None = None


class ReadRequest(_Record):
    query: UserQuery
    span: ContextSpan


@dataclass(frozen=True)
class InitialFixture:
    """Trusted local fixture callbacks, versioned in ExperimentConfig."""

    version: str
    retrieve: Callable[[RetrievalRequest], tuple[SourceLocation, ...]]
    generate: Callable[[GenerationRequest], DraftReply]


@dataclass(frozen=True)
class RecoveryFixture:
    version: str
    read: Callable[[ReadRequest], str]
    follow: Callable[[FollowGraphPlan], FollowGraphBatch]
    search: Callable[[SearchChunksPlan], SearchChunksBatch]


class RunnerLimits(_Record):
    max_retrieval_calls: _Count
    max_model_tokens: _Count
    max_output_tokens: _Count
    max_proposals: _Count
    max_attempts_per_obligation: _Count


class Stage(StrEnum):
    RETRIEVE = "retrieve"
    MODEL = "model"
    RECOVER_READ = "recover_read"
    RECOVER_GRAPH = "recover_graph"
    RECOVER_SEARCH = "recover_search"


_RECOVERY_STAGES = {
    RecoveryAction.READ_SOURCE: Stage.RECOVER_READ,
    RecoveryAction.FOLLOW_GRAPH: Stage.RECOVER_GRAPH,
    RecoveryAction.SEARCH_CHUNKS: Stage.RECOVER_SEARCH,
}


class Receipt(_Record):
    stage: Stage
    accepted: bool
    latency_ns: _Count | None
    input_tokens: _Count | None = None
    output_tokens: _Count | None = None

    @model_validator(mode="after")
    def check_token_stage(self):
        if (self.input_tokens is not None or self.output_tokens is not None) and (
            self.stage is not Stage.MODEL or not self.accepted
        ):
            raise ValueError("only accepted model receipts may carry token usage")
        return self


class Telemetry(_Record):
    receipts: tuple[Receipt, ...] = ()

    @property
    def model_calls(self) -> int:
        return sum(item.stage is Stage.MODEL for item in self.receipts)

    @property
    def retrieval_calls(self) -> int:
        return len(self.receipts) - self.model_calls

    @property
    def recovery_attempts(self) -> int:
        return self.retrieval_calls - sum(
            item.stage is Stage.RETRIEVE for item in self.receipts
        )

    @property
    def model_tokens(self) -> int | None:
        calls = tuple(item for item in self.receipts if item.stage is Stage.MODEL)
        if not calls or any(
            item.input_tokens is None or item.output_tokens is None for item in calls
        ):
            return None
        return sum(item.input_tokens + item.output_tokens for item in calls)

    def measured_cost(self) -> RunCost | None:
        if not self.receipts or any(item.latency_ns is None for item in self.receipts):
            return None
        return RunCost(
            latency_ns=sum(item.latency_ns for item in self.receipts),
            retrieval_calls=self.retrieval_calls,
            model_calls=self.model_calls,
            recovery_attempts=self.recovery_attempts,
        )


class Artifact(_Record):
    query: UserQuery
    context: tuple[ContextSpan, ...]
    answer: GeneratedAnswer

    @property
    def fingerprint(self) -> str:
        return _fingerprint("eere-fixture-answer-v1", self.model_dump(mode="json"))


class Disposition(StrEnum):
    UNAVAILABLE = "unavailable"
    SKIPPED = "skipped"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    SUCCEEDED = "succeeded"


_RUN_STATUS = {
    Disposition.UNAVAILABLE: RunStatus.UNAVAILABLE,
    Disposition.SKIPPED: RunStatus.NOT_RUN,
    Disposition.FAILED: RunStatus.FAILED,
    Disposition.INCOMPLETE: RunStatus.FAILED,
    Disposition.SUCCEEDED: RunStatus.SUCCEEDED,
}


class TrialOutcome(_Record):
    arm: RagArm
    record: RunRecord
    disposition: Disposition
    initial: Artifact | None = None
    final: Artifact | None = None
    physical: Telemetry
    logical: Telemetry
    incremental: Telemetry
    recovery_stop: LoopStop | None = None

    @property
    def awaiting_review(self) -> bool:
        return self.disposition is Disposition.SUCCEEDED


class OfflineExperiment(_Record):
    dataset_fingerprint: str
    configs: tuple[ExperimentConfig, ...]
    limits: RunnerLimits
    outcomes: tuple[TrialOutcome, ...]


class _BudgetBlocked(ValueError):
    pass


class _FixtureFailure(ValueError):
    pass


def _tick(clock: Callable[[], int]) -> int | None:
    try:
        value = clock()
    except Exception:  # noqa: BLE001 - telemetry failure leaves latency unknown
        return None
    return value if type(value) is int and value >= 0 else None


class _Meter:
    def __init__(
        self,
        config: ExperimentConfig,
        limits: RunnerLimits,
        clock: Callable[[], int],
        prefix: Telemetry | None = None,
    ) -> None:
        self.config = config
        self.limits = limits
        self.clock = clock
        prefix = prefix or Telemetry()
        self.prefix = prefix
        self.receipts: list[Receipt] = []
        self.retrieval_calls = prefix.retrieval_calls
        self.model_calls = prefix.model_calls
        self.recovery_attempts = prefix.recovery_attempts
        # B5's shared prefix is followed only by K5 retrieval callbacks.
        self.model_reserved = 0

    @property
    def retrieval_remaining(self) -> int:
        return self.limits.max_retrieval_calls - self.retrieval_calls

    def call(self, stage: Stage, invoke: Callable[[], _T], *, reserve: int = 0) -> _T:
        if stage is Stage.MODEL:
            if (
                self.model_calls >= self.config.max_model_calls
                or self.model_reserved + reserve > self.limits.max_model_tokens
            ):
                raise _BudgetBlocked("model budget exhausted")
        elif self.retrieval_remaining <= 0 or (
            stage is not Stage.RETRIEVE
            and self.recovery_attempts >= self.config.max_recovery_attempts
        ):
            raise _BudgetBlocked("retrieval or recovery budget exhausted")

        start = _tick(self.clock)
        if stage is Stage.MODEL:
            self.model_calls += 1
            self.model_reserved += reserve
        else:
            self.retrieval_calls += 1
            self.recovery_attempts += int(stage is not Stage.RETRIEVE)
        accepted = False
        input_tokens = output_tokens = None
        try:
            result = invoke()
            if isinstance(result, DraftReply):
                input_tokens, output_tokens = result.input_tokens, result.output_tokens
            accepted = True
            return result
        except Exception:  # noqa: BLE001 - sanitize arbitrary local fixture errors
            raise _FixtureFailure(
                f"{stage.value} fixture callback failed or returned invalid data"
            ) from None
        finally:
            end = _tick(self.clock)
            latency = (
                end - start
                if start is not None and end is not None and end >= start
                else None
            )
            self.receipts.append(
                Receipt(
                    stage=stage,
                    accepted=accepted,
                    latency_ns=latency,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )


def _pin(config: ExperimentConfig, name: str) -> str | None:
    return next(
        (item.version for item in config.components if item.component == name), None
    )


def _same_prefix(first: ExperimentConfig, second: ExperimentConfig) -> bool:
    excluded = {"arm", "max_model_calls", "max_recovery_attempts"}
    a = first.model_dump(exclude=excluded | {"components"})
    b = second.model_dump(exclude=excluded | {"components"})

    def components(config):
        return {
            item.component: item.version
            for item in config.components
            if item.component != "offline-recovery"
        }

    return a == b and components(first) == components(second)


def _run_identity(config: ExperimentConfig, case_id: str, limits: RunnerLimits) -> UUID:
    payload = [config.fingerprint, case_id, limits.model_dump(mode="json")]
    return uuid5(NAMESPACE_URL, _fingerprint("eere-fixture-run-v1", payload))


def _initial_answer_id(
    query: UserQuery,
    config: ExperimentConfig,
    context: tuple[ContextSpan, ...],
    output_allowance: int,
) -> UUID:
    # Gold labels contribute to the dataset digest. Neither it nor the run ID is
    # visible to a fixture, directly or through the initial answer ID.
    public = config.model_dump(mode="json", exclude={"dataset_fingerprint"})
    payload = [
        query.model_dump(mode="json"),
        public,
        [span.model_dump(mode="json") for span in context],
        output_allowance,
    ]
    return uuid5(NAMESPACE_URL, _fingerprint("eere-fixture-draft-v1", payload))


def _validated_corpus(corpus: FixtureCorpus, revision: CommitRef) -> FixtureCorpus:
    corpus = FixtureCorpus.model_validate(corpus.model_dump(warnings=False))
    if (
        corpus.revision != revision
        or corpus.files.keys() != corpus.source_texts.keys()
        or any(
            key != file.file_id or file.revision != revision
            for key, file in corpus.files.items()
        )
    ):
        raise ValueError("fixture corpus does not match the pinned query snapshot")
    return corpus


def _span(location: SourceLocation, corpus: FixtureCorpus) -> ContextSpan:
    location = SourceLocation.model_validate(location.model_dump())
    return ContextSpan(
        evidence=SourceEvidence(
            evidence_id=evidence_id_for(location), location=location
        ),
        text=read_source_span(
            location,
            corpus.revision,
            files=corpus.files,
            source_texts=corpus.source_texts,
        ),
    )


def _tokens(text: str) -> int:
    """Whitespace units for deterministic fixture accounting, not provider tokens."""
    return len(text.split())


def _make_draft(
    query: UserQuery,
    fixture: InitialFixture,
    config: ExperimentConfig,
    corpus: FixtureCorpus,
    meter: _Meter,
) -> tuple[Artifact, tuple[ReviewedSlot, ...]]:
    request = RetrievalRequest(
        query=query,
        top_k=config.top_k,
        lexical_fusion=config.arm is not RagArm.VECTOR,
        graph_hops=config.max_graph_hops,
        include_guards=config.arm is RagArm.GUARDED,
    )

    def retrieve():
        hits = fixture.retrieve(request)
        if (
            not isinstance(hits, tuple)
            or len(hits) > request.top_k
            or len(set(hits)) != len(hits)
        ):
            raise ValueError("invalid ordered retrieval spans")
        return tuple(_span(location, corpus) for location in hits)

    context = meter.call(Stage.RETRIEVE, retrieve)
    if not context:
        raise _BudgetBlocked("no context was retrieved")
    context_tokens = sum(_tokens(item.text) for item in context)
    if context_tokens > config.context_token_limit:
        raise _BudgetBlocked("retrieved context exceeds token limit")
    input_tokens = _tokens(query.text) + context_tokens
    allowance = meter.limits.max_output_tokens
    if allowance == 0:
        raise _BudgetBlocked("no output tokens reserved")
    answer_id = _initial_answer_id(query, config, context, allowance)
    generate_request = GenerationRequest(
        query=query,
        context=context,
        answer_id=answer_id,
        decoding_profile=config.decoding_profile,
        seed=config.seed,
        max_output_tokens=allowance,
    )

    def generate():
        reply = fixture.generate(generate_request)
        if not isinstance(reply, DraftReply):
            raise TypeError("expected a fixture draft reply")
        reply = DraftReply.model_validate_json(reply.model_dump_json(warnings="error"))
        if reply.answer.answer_id != answer_id:
            raise ValueError("fixture returned an unexpected answer ID")
        output_tokens = sum(_tokens(claim.text) for claim in reply.answer.claims)
        if (
            output_tokens > allowance
            or (reply.input_tokens is not None and reply.input_tokens != input_tokens)
            or (
                reply.output_tokens is not None and reply.output_tokens != output_tokens
            )
        ):
            raise ValueError("invalid fixture token usage")
        validate_answer(
            reply.answer,
            query,
            evidence={item.evidence.evidence_id: item.evidence for item in context},
            files=corpus.files,
            source_texts=corpus.source_texts,
        )
        return reply

    reply = meter.call(Stage.MODEL, generate, reserve=input_tokens + allowance)
    return Artifact(query=query, context=context, answer=reply.answer), reply.slots


def _recover(
    initial: Artifact,
    slots: tuple[ReviewedSlot, ...],
    fixture: RecoveryFixture,
    corpus: FixtureCorpus,
    meter: _Meter,
) -> tuple[Artifact, LoopStop, bool]:
    query, answer = initial.query, initial.answer
    evidence = {item.evidence.evidence_id: item.evidence for item in initial.context}
    source_inputs = {
        "evidence": evidence,
        "files": corpus.files,
        "source_texts": corpus.source_texts,
    }
    review = review_answer(
        query,
        answer,
        propositions=slots,
        **source_inputs,
        nodes=corpus.nodes,
        symbols=corpus.symbols,
        relationships=corpus.relationships,
    )
    diagnosis = diagnose_review(review, query=query, answer=answer, **source_inputs)
    context = RecoveryContext(
        query,
        answer,
        review,
        diagnosis,
        **source_inputs,
        nodes=corpus.nodes,
        symbols=corpus.symbols,
        relationships=corpus.relationships,
    )

    def read(location, revision, *, files, source_texts):
        if revision != query.revision:
            raise ValueError("recovery read crossed the pinned snapshot")
        request = ReadRequest(query=query, span=_span(location, corpus))

        def invoke():
            text = fixture.read(request)
            if text != request.span.text:
                raise ValueError("recovery read returned incorrect source")
            return text

        return meter.call(Stage.RECOVER_READ, invoke)

    def follow(plan):
        def invoke():
            batch = fixture.follow(plan)
            if (
                not isinstance(batch, FollowGraphBatch)
                or batch.scope != plan.scope
                or not isinstance(batch.relationships, tuple)
                or any(
                    not isinstance(edge, GraphRelationship) or not plan.matches(edge)
                    for edge in batch.relationships
                )
            ):
                raise ValueError("fixture graph response does not match the occurrence")
            for edge in batch.relationships:
                validate_relationship(
                    GraphRelationship.model_validate(edge.model_dump(warnings="error")),
                    nodes=corpus.nodes,
                    symbols=corpus.symbols,
                    files=corpus.files,
                )
            return batch

        return meter.call(Stage.RECOVER_GRAPH, invoke)

    def search(plan):
        def invoke():
            # K5's max_hits is part of its target identity.
            batch = fixture.search(plan)
            if (
                not isinstance(batch, SearchChunksBatch)
                or batch.scope != plan.scope
                or batch.request != plan.request
                or len(batch.results) > plan.max_hits
                or len(batch.chunks) > plan.max_hits
            ):
                raise ValueError("fixture recovery search exceeded the hit budget")
            return batch

        return meter.call(Stage.RECOVER_SEARCH, invoke)

    run = run_recovery_loop(
        context,
        max_recovery_attempts=min(
            meter.config.max_recovery_attempts, meter.limits.max_attempts_per_obligation
        ),
        max_total_attempts=min(
            meter.config.max_recovery_attempts, meter.retrieval_remaining
        ),
        max_proposals=meter.limits.max_proposals,
        reader=read,
        follower=follow,
        search_provider=search,
    )
    executed = tuple(step for step in run.steps if step.receipt is not None)
    if run.attempts_executed != len(executed) or tuple(
        _RECOVERY_STAGES.get(step.receipt.attempt.action) for step in executed
    ) != tuple(receipt.stage for receipt in meter.receipts):
        raise ValueError("K5 recovery attempts do not match fixture calls")
    for index, step in enumerate(executed):
        if step.decision is StepDecision.PROVIDER_FAILED or (
            isinstance(step.observed, SearchChunksOutcome)
            and step.observed.batch is None
        ):
            # K4 can reject nested evidence after the fixture returned its envelope.
            meter.receipts[index] = meter.receipts[index].model_copy(
                update={"accepted": False}
            )
    final = run.context.answer
    changed = final != answer
    validate_answer(
        final,
        query,
        evidence=run.context.evidence,
        files=corpus.files,
        source_texts=corpus.source_texts,
        previous_answer=answer if changed else None,
    )
    cited = dict.fromkeys(eid for claim in final.claims for eid in claim.evidence_ids)
    extra = tuple(
        _span(run.context.evidence[key].location, corpus)
        for key in cited
        if key not in evidence
    )
    return (
        Artifact(query=query, context=initial.context + extra, answer=final),
        run.stop,
        any(not receipt.accepted for receipt in meter.receipts),
    )


def _finish(
    benchmark: ValidatedBenchmark,
    config: ExperimentConfig,
    case_id: str,
    run_id: UUID,
    disposition: Disposition,
    *,
    meter: _Meter | None = None,
    initial: Artifact | None = None,
    final: Artifact | None = None,
    reason: str | None = None,
    stop: LoopStop | None = None,
) -> TrialOutcome:
    physical = Telemetry(receipts=tuple(meter.receipts)) if meter else Telemetry()
    logical = (
        Telemetry(receipts=meter.prefix.receipts + physical.receipts)
        if meter
        else physical
    )
    cost = logical.measured_cost()
    if disposition is Disposition.SUCCEEDED and cost is None:
        disposition = Disposition.INCOMPLETE
        reason = "The fixture produced an answer but its latency is unknown."
    status = _RUN_STATUS[disposition]
    record = validate_run_record(
        RunRecord(
            run_id=run_id,
            case_id=case_id,
            config_fingerprint=config.fingerprint,
            status=status,
            reason=reason,
            answer_id=final.answer.answer_id if status is RunStatus.SUCCEEDED else None,
            cost=cost if status in (RunStatus.SUCCEEDED, RunStatus.FAILED) else None,
        ),
        config,
        benchmark,
    )
    return TrialOutcome(
        arm=config.arm,
        record=record,
        disposition=disposition,
        initial=initial,
        final=final,
        physical=physical,
        logical=logical,
        incremental=physical if config.arm is RagArm.GUARDED_EERE else Telemetry(),
        recovery_stop=stop,
    )


def run_offline_experiment(
    benchmark: ValidatedBenchmark,
    configs: Sequence[ExperimentConfig],
    *,
    corpora: Mapping[CommitRef, FixtureCorpus],
    initial_fixtures: Mapping[RagArm, InitialFixture],
    limits: RunnerLimits,
    recovery_fixture: RecoveryFixture | None = None,
    clock: Callable[[], int] = monotonic_ns,
) -> OfflineExperiment:
    """Execute local synthetic callbacks in case order, then B1–B5 order."""
    limits = RunnerLimits.model_validate(limits.model_dump(warnings=False))
    indexed = {}
    for supplied in configs:
        config = ExperimentConfig.model_validate(supplied.model_dump(warnings=False))
        if config.arm in indexed:
            raise ValueError("duplicate offline arm configuration")
        if (
            config.dataset_fingerprint != benchmark.dataset_fingerprint
            or config.measurement_kind is not MeasurementKind.SYNTHETIC_FIXTURE
        ):
            raise ValueError(
                "offline runner requires configurations for this synthetic fixture dataset"
            )
        indexed[config.arm] = config
    if not indexed or len({config.split for config in indexed.values()}) != 1:
        raise ValueError("offline arms must select one common benchmark split")
    if not benchmark.manifest.synthetic:
        raise ValueError("offline runner accepts only synthetic fixture datasets")
    if (
        RagArm.GUARDED in indexed
        and RagArm.GUARDED_EERE in indexed
        and not _same_prefix(indexed[RagArm.GUARDED], indexed[RagArm.GUARDED_EERE])
    ):
        raise ValueError("B4 and B5 must pin the same initial configuration")
    ordered = tuple(indexed[arm] for arm in RagArm if arm in indexed)
    cases = tuple(
        case for case in benchmark.manifest.cases if case.split == ordered[0].split
    )
    if not cases:
        raise ValueError("the selected split has no registered cases")
    snapshots = {
        revision: _validated_corpus(corpora[revision], revision)
        for revision in dict.fromkeys(case.query.revision for case in cases)
        if revision in corpora
    }
    outcomes = []
    for case in cases:
        corpus = snapshots.get(case.query.revision)
        guarded = None
        slots = ()
        for config in ordered:
            run_id = _run_identity(config, case.case_id, limits)
            finish = partial(_finish, benchmark, config, case.case_id, run_id)
            if corpus is None:
                outcomes.append(
                    finish(
                        Disposition.UNAVAILABLE,
                        reason="Pinned fixture corpus is unavailable.",
                    )
                )
                continue
            if config.arm is RagArm.GUARDED_EERE:
                if (
                    recovery_fixture is None
                    or _pin(config, "offline-recovery") != recovery_fixture.version
                ):
                    outcomes.append(
                        finish(
                            Disposition.UNAVAILABLE,
                            reason="Pinned recovery fixture is unavailable.",
                        )
                    )
                    continue
                if guarded is None:
                    outcomes.append(
                        finish(
                            Disposition.UNAVAILABLE,
                            reason="Compatible B4 fixture is unavailable.",
                        )
                    )
                    continue
                if guarded.final is None:
                    outcomes.append(
                        finish(
                            Disposition.SKIPPED, reason="The B4 prefix did not finish."
                        )
                    )
                    continue
                initial = guarded.final.model_copy(deep=True)
                meter = _Meter(config, limits, clock, prefix=guarded.logical)
                try:
                    final, stop, failed = _recover(
                        initial.model_copy(deep=True),
                        slots,
                        recovery_fixture,
                        corpus,
                        meter,
                    )
                    if failed:
                        outcome = finish(
                            Disposition.FAILED,
                            initial=initial,
                            final=final,
                            meter=meter,
                            reason="A K5 fixture recovery attempt failed.",
                            stop=stop,
                        )
                    elif stop in (
                        LoopStop.ATTEMPT_LIMIT,
                        LoopStop.BUDGET_EXHAUSTED,
                        LoopStop.PROPOSAL_LIMIT,
                    ):
                        outcome = finish(
                            Disposition.INCOMPLETE,
                            initial=initial,
                            final=final,
                            meter=meter,
                            reason=f"K5 stopped at {stop.value}.",
                            stop=stop,
                        )
                    else:
                        outcome = finish(
                            Disposition.SUCCEEDED,
                            initial=initial,
                            final=final,
                            meter=meter,
                            stop=stop,
                        )
                except (ValueError, TypeError, OSError):
                    outcome = finish(
                        Disposition.FAILED,
                        initial=initial,
                        meter=meter,
                        reason="K5 fixture recovery failed validation.",
                    )
            else:
                fixture = initial_fixtures.get(config.arm)
                if (
                    fixture is None
                    or _pin(config, "offline-initial") != fixture.version
                ):
                    outcomes.append(
                        finish(
                            Disposition.UNAVAILABLE,
                            reason="Pinned initial fixture is unavailable.",
                        )
                    )
                    continue
                meter = _Meter(config, limits, clock)
                try:
                    draft, reviewed_slots = _make_draft(
                        case.query,
                        fixture,
                        config,
                        corpus,
                        meter,
                    )
                    outcome = finish(
                        Disposition.SUCCEEDED,
                        initial=draft.model_copy(deep=True),
                        final=draft,
                        meter=meter,
                    )
                    if config.arm is RagArm.GUARDED:
                        slots = reviewed_slots
                except _BudgetBlocked as exc:
                    outcome = finish(
                        Disposition.INCOMPLETE
                        if meter.receipts
                        else Disposition.SKIPPED,
                        meter=meter,
                        reason=str(exc),
                    )
                except (ValueError, TypeError, OSError) as exc:
                    reason = (
                        str(exc)
                        if isinstance(exc, _FixtureFailure)
                        else "Initial fixture failed validation."
                    )
                    outcome = finish(Disposition.FAILED, meter=meter, reason=reason)
                if config.arm is RagArm.GUARDED:
                    guarded = outcome
            outcomes.append(outcome)
    return OfflineExperiment(
        dataset_fingerprint=benchmark.dataset_fingerprint,
        configs=ordered,
        limits=limits,
        outcomes=tuple(outcomes),
    )


class IndependentReview(_Record):
    case_id: _Nonblank
    claims: tuple[ClaimAssessment, ...] = ()
    obligations: tuple[ObligationAssessment, ...] = ()


class EvaluationHandoff(_Record):
    missing_answer_cases: tuple[str, ...]
    unreviewed_cases: tuple[str, ...]
    inputs: EvaluationRunInput | None = None
    report: EvaluationRunReport | None = None


def review_manifest_for_trial(
    benchmark: ValidatedBenchmark, trial: TrialOutcome
) -> ReviewManifest:
    if (
        not trial.awaiting_review
        or trial.record.status is not RunStatus.SUCCEEDED
        or trial.final is None
    ):
        raise ValueError("trial has no completed answer to review")
    manifest = benchmark_review_manifest(
        benchmark,
        trial.record.case_id,
        trial.final.answer,
        manifest_id=uuid5(trial.record.run_id, "independent-review"),
    )
    if trial.record.answer_id != manifest.answer_id:
        raise ValueError("recorded answer ID differs from the final artifact")
    if (
        trial.final.query.query_id,
        trial.final.query.revision,
        trial.final.query.text,
    ) != (manifest.query_id, manifest.revision, manifest.query_text):
        raise ValueError("the final artifact does not match the benchmark query")
    return manifest


def _validate_trial_ledger(
    trial: TrialOutcome,
    config: ExperimentConfig,
    limits: RunnerLimits,
) -> None:
    ledger = trial.logical
    status = _RUN_STATUS[trial.disposition]
    expected_cost = (
        ledger.measured_cost()
        if status in (RunStatus.SUCCEEDED, RunStatus.FAILED)
        else None
    )
    recovery = trial.arm is RagArm.GUARDED_EERE
    phase = tuple(item.stage for item in trial.physical.receipts)
    prefix = (Stage.RETRIEVE, Stage.MODEL)
    if (
        trial.record.status is not status
        or trial.record.cost != expected_cost
        or ledger.retrieval_calls > limits.max_retrieval_calls
        or ledger.model_calls > config.max_model_calls
        or ledger.recovery_attempts
        > min(config.max_recovery_attempts, limits.max_proposals)
        or (status in (RunStatus.NOT_RUN, RunStatus.UNAVAILABLE) and ledger.receipts)
    ):
        raise ValueError(
            "run status, cost, or budget does not match the receipt ledger"
        )
    if recovery:
        if trial.incremental != trial.physical or any(item in prefix for item in phase):
            raise ValueError("invalid recovery receipt ledger")
    elif (
        trial.physical != ledger
        or trial.incremental.receipts
        or phase != prefix[: len(phase)]
    ):
        raise ValueError("invalid initial receipt ledger")
    if trial.awaiting_review:
        if trial.initial is None or trial.final is None:
            raise ValueError("successful trial requires initial and final artifacts")
        if tuple(item.stage for item in ledger.receipts[:2]) != prefix or any(
            not item.accepted for item in ledger.receipts
        ):
            raise ValueError(
                "successful trial requires accepted receipts in its ledger"
            )
        model = ledger.receipts[1]
        input_units = _tokens(trial.initial.query.text) + sum(
            _tokens(span.text) for span in trial.initial.context
        )
        output_units = sum(_tokens(claim.text) for claim in trial.initial.answer.claims)
        if (
            limits.max_output_tokens == 0
            or input_units + limits.max_output_tokens > limits.max_model_tokens
            or output_units > limits.max_output_tokens
            or (model.input_tokens is not None and model.input_tokens != input_units)
            or (model.output_tokens is not None and model.output_tokens != output_units)
        ):
            raise ValueError("successful trial has invalid model telemetry")


def _validate_final_lineage(
    trial: TrialOutcome,
    config: ExperimentConfig,
    limits: RunnerLimits,
    guarded: TrialOutcome | None,
) -> None:
    initial, final = trial.initial, trial.final
    if trial.arm is not RagArm.GUARDED_EERE:
        if initial != final or initial.answer.answer_id != _initial_answer_id(
            initial.query, config, initial.context, limits.max_output_tokens
        ):
            raise ValueError("final artifact differs from its initial answer")
        return
    if (
        guarded is None
        or not guarded.awaiting_review
        or guarded.final != initial
        or trial.logical.receipts != guarded.logical.receipts + trial.physical.receipts
    ):
        raise ValueError("recovery trial does not match its B4 prefix")
    before, after = initial.answer, final.answer
    initial_ids = {span.evidence.evidence_id for span in initial.context}
    added_ids = tuple(
        dict.fromkeys(
            eid
            for claim in after.claims
            for eid in claim.evidence_ids
            if eid not in initial_ids
        )
    )
    if (
        initial.query != final.query
        or final.context[: len(initial.context)] != initial.context
        or tuple(
            span.evidence.evidence_id for span in final.context[len(initial.context) :]
        )
        != added_ids
        or len(before.claims) != len(after.claims)
        or any(
            original.text != revised.text
            or revised.evidence_ids[: len(original.evidence_ids)]
            != original.evidence_ids
            for original, revised in zip(before.claims, after.claims, strict=True)
        )
        or (
            before != after
            and (
                not trial.physical.receipts
                or before.answer_id == after.answer_id
                or before.claims == after.claims
            )
        )
    ):
        raise ValueError("invalid recovery answer lineage")


def build_offline_evaluation(
    benchmark: ValidatedBenchmark,
    experiment: OfflineExperiment,
    arm: RagArm,
    *,
    corpora: Mapping[CommitRef, FixtureCorpus],
    reviews: Sequence[IndependentReview] = (),
) -> EvaluationHandoff:
    """Build and replay K6 inputs only after independent review is supplied."""
    if experiment.dataset_fingerprint != benchmark.dataset_fingerprint:
        raise ValueError("experiment belongs to another benchmark")
    experiment = OfflineExperiment.model_validate(
        experiment.model_dump(warnings="error")
    )
    configs = {item.arm: item for item in experiment.configs}
    if len(configs) != len(experiment.configs):
        raise ValueError("duplicate arm configuration in experiment")
    config = configs.get(arm)
    if config is None:
        raise ValueError("unknown experiment arm")
    cases = tuple(
        case.case_id for case in benchmark.manifest.cases if case.split is config.split
    )
    guarded_config = configs.get(RagArm.GUARDED)
    include_guarded = arm is RagArm.GUARDED_EERE and guarded_config is not None
    if include_guarded and not _same_prefix(guarded_config, config):
        raise ValueError("incompatible B4 prefix configurations")
    trials = {}
    guarded_trials = {}
    for trial in experiment.outcomes:
        if trial.arm is arm:
            trial_config, index = config, trials
        elif include_guarded and trial.arm is RagArm.GUARDED:
            trial_config, index = guarded_config, guarded_trials
        else:
            continue
        record = validate_run_record(trial.record, trial_config, benchmark)
        if record.run_id != _run_identity(
            trial_config, record.case_id, experiment.limits
        ):
            raise ValueError("trial run identity does not match the recorded limits")
        if record.case_id in index:
            raise ValueError("duplicate trial for evaluation")
        _validate_trial_ledger(trial, trial_config, experiment.limits)
        index[record.case_id] = trial
    indexed = {}
    for supplied in reviews:
        review = IndependentReview.model_validate(supplied.model_dump(warnings=False))
        if (
            review.case_id in indexed
            or review.case_id not in trials
            or not trials[review.case_id].awaiting_review
        ):
            raise ValueError("duplicate or ineligible independent review")
        indexed[review.case_id] = review
    missing = tuple(
        key
        for key in cases
        if key not in trials
        or not trials[key].awaiting_review
        or trials[key].final is None
    )
    missing_keys = set(missing)
    expected = []
    csr = []
    orr = []
    pending = []
    for key in cases:
        if key in missing_keys:
            continue
        trial = trials[key]
        artifact = trial.final
        manifest = review_manifest_for_trial(benchmark, trial)
        guarded = guarded_trials.get(key)
        if guarded is not None and guarded.awaiting_review:
            _validate_final_lineage(guarded, guarded_config, experiment.limits, None)
        _validate_final_lineage(trial, config, experiment.limits, guarded)
        snapshot = corpora.get(manifest.revision)
        if snapshot is None:
            raise ValueError("final artifact requires its pinned source corpus")
        corpus = _validated_corpus(snapshot, manifest.revision)
        if any(
            _span(span.evidence.location, corpus) != span for span in artifact.context
        ):
            raise ValueError("final artifact does not match pinned source")
        source_inputs = {
            "case_id": key,
            "query": artifact.query,
            "answer": artifact.answer,
            "review_manifest": manifest,
            "files": corpus.files,
            "source_texts": corpus.source_texts,
            "evidence": {
                item.evidence.evidence_id: item.evidence for item in artifact.context
            },
        }
        review = indexed.get(key, IndependentReview(case_id=key))
        if missing:
            # Audit genuine completed answers without publishing a reduced population.
            scoring = {
                name: source_inputs[name]
                for name in ("evidence", "files", "source_texts")
            }
            citation_score = evaluate_citation_support(
                artifact.query,
                artifact.answer,
                manifest,
                claim_assessments=review.claims,
                **scoring,
            )
            obligation_score = evaluate_obligation_resolution(
                artifact.query,
                artifact.answer,
                manifest,
                obligation_assessments=review.obligations,
                **scoring,
            )
            if (
                citation_score.result.total is None
                or obligation_score.result.total is None
            ):
                pending.append(key)
            continue
        expected.append(ExpectedCase(case_id=key, review_manifest=manifest))
        csr.append(CaseSubmission(**source_inputs, claim_assessments=review.claims))
        orr.append(
            CaseSubmission(**source_inputs, obligation_assessments=review.obligations)
        )
    if missing:
        return EvaluationHandoff(
            missing_answer_cases=missing, unreviewed_cases=tuple(pending)
        )
    public = benchmark.manifest
    common = {
        "benchmark_id": public.benchmark_id,
        "system_id": arm.value,
        "run_id": _fingerprint(
            "eere-fixture-arm-v1",
            [config.fingerprint, experiment.limits.model_dump(mode="json")],
        ),
        "protocol": public.protocol,
        "protocol_version": public.protocol_version,
        "label_set_id": public.label_set_id,
        "label_set_version": public.label_set_version,
        "cases": tuple(expected),
    }
    inputs = EvaluationRunInput(
        measurement_kind=MeasurementKind.SYNTHETIC_FIXTURE,
        csr_manifest=AggregationManifest(
            metric=MetricKind.CITATION_SUPPORT_RATE, **common
        ),
        orr_manifest=AggregationManifest(
            metric=MetricKind.OBLIGATION_RESOLUTION_RATE, **common
        ),
        csr_submissions=tuple(csr),
        orr_submissions=tuple(orr),
    )
    report = build_evaluation_report(inputs)
    unreviewed = set(report.csr.unmeasured_case_ids) | set(
        report.orr.unmeasured_case_ids
    )
    return EvaluationHandoff(
        missing_answer_cases=(),
        unreviewed_cases=tuple(key for key in cases if key in unreviewed),
        inputs=inputs,
        report=report,
    )
