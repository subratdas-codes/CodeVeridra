"""Offline accounting over the published production receipt and K6 contracts."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import Disposition, Receipt, Stage
from src.evaluation.metrics import EvaluationRunInput
from src.evaluation.production_adapters import (
    HybridStage,
    HybridStageReceipt,
    QueryEncodingReceipt,
)
from src.evaluation.production_protocol import (
    _RECOVERY_OPERATIONS,
    CaseMeasurements,
    InitialExecution,
    Invocation,
    MeasurementSpec,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    PublicExecutionInput,
    RecoveryExecution,
    _checked,
    _ledger,
    _measurement_states,
    compare_production_measurements,
    validate_b5_lineage,
    validate_initial_execution,
)
from src.schemas.generation import UserQuery
from src.schemas.repository import SourceFile, SourceID


@dataclass(frozen=True, slots=True)
class OfflineMeasurement:
    observation: CaseMeasurements
    plan_fingerprint: str
    config_fingerprint: str
    population_fingerprint: str
    measurement_fingerprint: str
    arm: RagArm
    physical_invocations: int | None
    logical_invocations: int | None
    retries: int | None
    timing_basis: Literal["offline-monotonic", "synthetic"]
    token_basis: Literal["unavailable", "synthetic"]
    synthetic_usage: tuple[int, int] | None
    encoder_input_tokens: int | None
    encoding_invocations: int
    fusion_invocations: int


def _auxiliary_intervals(invocations, receipts, encoding, fusion, plan):
    if type(encoding) is not tuple or type(fusion) is not tuple or len(fusion) > 1:
        raise ValueError("expected immutable encoder receipts and at most one fusion")
    intervals = {
        call.invocation_id: (
            call.operation,
            call.offset_ns,
            call.offset_ns + row.receipt.latency_ns,
        )
        for call, row in zip(invocations, receipts, strict=True)
    }
    seen = set(intervals)
    parents = set()
    for nested in encoding:
        if (
            type(nested) is not QueryEncodingReceipt
            or type(nested.invocation_id) is not UUID
            or nested.invocation_id in seen
        ):
            raise ValueError("invalid or duplicate encoder invocation")
        parent = intervals.get(nested.parent_invocation_id)
        if (
            parent is None
            or parent[0] is not Operation.VECTOR
            or nested.parent_invocation_id in parents
            or type(nested.offset_ns) is not int
            or type(nested.latency_ns) is not int
            or nested.latency_ns < 0
            or not parent[1]
            <= nested.offset_ns
            <= nested.offset_ns + nested.latency_ns
            <= parent[2]
            or (
                nested.input_tokens is not None
                and (type(nested.input_tokens) is not int or nested.input_tokens < 0)
            )
        ):
            raise ValueError(
                "encoder interval or usage contradicts its owning vector search"
            )
        seen.add(nested.invocation_id)
        parents.add(nested.parent_invocation_id)
    if not fusion:
        return 0
    (row,) = fusion
    if type(row) is not HybridStageReceipt:
        raise ValueError("invalid fusion receipt")
    receipt = _checked(Receipt, row.receipt)
    if (
        row.stage is not HybridStage.FUSION
        or row.invocation is not None
        or row.physical is not None
        or type(row.invocation_id) is not UUID
        or row.invocation_id in seen
        or type(row.offset_ns) is not int
        or row.offset_ns < 0
        or receipt.stage is not Stage.RETRIEVE
        or receipt.latency_ns is None
        or receipt.latency_ns > plan.budget.retrieval_deadline_ns
    ):
        raise ValueError("invalid or duplicate fusion receipt")
    fused_end = row.offset_ns + receipt.latency_ns
    if any(
        start < fused_end and row.offset_ns < end
        for _, start, end in intervals.values()
    ):
        raise ValueError("fusion overlaps another physical interval")
    if fused_end > plan.budget.case_deadline_ns:
        raise ValueError("fusion exceeds case budget")
    lexical = next(
        (
            call.offset_ns + physical.receipt.latency_ns
            for call, physical in zip(invocations, receipts, strict=True)
            if call.operation is Operation.LEXICAL and physical.receipt.accepted
        ),
        None,
    )
    if lexical is None or row.offset_ns < lexical:
        raise ValueError("fusion requires an accepted lexical search")
    if any(
        call.operation not in (Operation.VECTOR, Operation.LEXICAL)
        and (not receipt.accepted or call.offset_ns < fused_end)
        for call in invocations
    ):
        raise ValueError("fusion must succeed before downstream work")
    return fused_end


def _initial_progress(invocations, receipts, controls, budget) -> bool:
    operations = [Operation.VECTOR]
    for field, operation in (
        ("lexical", Operation.LEXICAL),
        ("graph", Operation.GRAPH),
        ("guard_expansion", Operation.GUARD_EXPANSION),
    ):
        if controls[field]:
            operations.append(operation)
    operations.append(Operation.GENERATE)

    position = retries = 0
    previous_failure = None
    for call, row in zip(invocations, receipts, strict=True):
        if position == len(operations) or call.operation is not operations[position]:
            raise ValueError("initial retrieval or generation intervention differs")
        if call.retry_of != previous_failure:
            raise ValueError("unauthorized initial invocation retry")
        if previous_failure is not None:
            retries += 1
            maximum = (
                budget["generation_retries"]
                if call.operation is Operation.GENERATE
                else budget["retrieval_retries"]
            )
            if retries > maximum:
                raise ValueError("unauthorized initial invocation retry")
        if row.receipt.accepted:
            position += 1
            previous_failure = None
            retries = 0
        else:
            previous_failure = call.invocation_id
    return position == len(operations)


def _verified_prefix(
    plan,
    arm,
    public,
    invocations,
    receipts,
    prefix_length,
    execution,
    b4,
    attempts,
    files,
    source_texts,
):
    """Validate the artifact and match it against the exact measured ledger."""
    if execution is None:
        if any(value is not None for value in (b4, attempts, files, source_texts)):
            raise ValueError("incomplete execution provenance")
        return 0
    if files is None or source_texts is None:
        raise ValueError("execution provenance requires pinned source")
    execution = _checked(InitialExecution, execution)
    if execution.artifact.query != UserQuery.model_validate(public["initial"]["query"]):
        raise ValueError("execution query does not match the registered case")
    if (
        execution.invocations != invocations[:prefix_length]
        or execution.receipts != receipts[:prefix_length]
    ):
        raise ValueError(
            "measurement ledger differs from the supplied execution prefix"
        )
    if arm is not RagArm.GUARDED_EERE:
        if b4 is not None or attempts is not None:
            raise ValueError("B4 reuse and recovery provenance require B5")
        validate_initial_execution(
            plan, arm, execution, files=files, source_texts=source_texts
        )
        return 0
    if b4 is None or attempts is None:
        raise ValueError("B5 requires the original frozen B4 and recorded attempts")
    validate_b5_lineage(
        plan,
        b4=b4,
        b5_initial=execution,
        invocations=invocations[prefix_length:],
        physical_receipts=receipts[prefix_length:],
        logical_receipts=receipts,
        attempts=attempts,
        files=files,
        source_texts=source_texts,
    )
    return prefix_length


def collect_measurements(
    plan: ProductionExecutionPlan,
    spec: MeasurementSpec,
    case_id: str,
    arm: RagArm,
    *,
    disposition: Disposition,
    case_started_ns: int | None = None,
    case_finished_ns: int | None = None,
    invocations: tuple[Invocation, ...] = (),
    receipts: tuple[PhysicalReceipt, ...] = (),
    reused_prefix: int = 0,
    answer_id: UUID | None = None,
    execution: InitialExecution | None = None,
    b4: InitialExecution | None = None,
    attempts: tuple[RecoveryExecution, ...] | None = None,
    files: Mapping[SourceID, SourceFile] | None = None,
    source_texts: Mapping[SourceID, str] | None = None,
    synthetic_timing: bool = False,
    synthetic_usage: Mapping[UUID, tuple[int, int]] | None = None,
    encoding: tuple[QueryEncodingReceipt, ...] = (),
    fusion: tuple[HybridStageReceipt, ...] = (),
) -> OfflineMeasurement:
    """Collect verified execution or preserve partial receipts as diagnostics.

    Success requires the initial artifact and pinned source. For B5, supply the
    initial execution carried by B5, the original frozen B4, and the recorded
    recovery attempts. The published lineage validator establishes the reuse.
    """
    public = json.loads(PublicExecutionInput(plan, case_id, arm).to_json())
    config = plan.arm_config(arm)
    spec = _checked(MeasurementSpec, spec)
    pins = {
        p["component"]: p["version"]
        for p in json.loads(plan.protocol.to_json())["pins"]
    }
    if pins["measurement"] != spec.fingerprint:
        raise ValueError("measurement specification differs from protocol")
    if type(synthetic_timing) is not bool or type(reused_prefix) is not int:
        raise ValueError("invalid timing basis or reused prefix")
    end = _ledger(invocations, receipts, plan, max_graph_hops=config.max_graph_hops)
    end = max(end, _auxiliary_intervals(invocations, receipts, encoding, fusion, plan))
    budget = public["initial"]["budget"]
    model_calls = sum(call.operation is Operation.GENERATE for call in invocations)
    retrieval_calls = len(invocations) - model_calls
    if model_calls > budget["max_model_calls"]:
        raise ValueError("measurement exceeds the model invocation budget")
    if retrieval_calls > budget["max_retrieval_calls"]:
        raise ValueError("measurement exceeds the retrieval invocation budget")
    initial_count = next(
        (
            index
            for index, call in enumerate(invocations)
            if call.operation in _RECOVERY_OPERATIONS
        ),
        len(invocations),
    )
    complete = _initial_progress(
        invocations[:initial_count],
        receipts[:initial_count],
        public["initial"]["controls"],
        budget,
    )
    recovery_count = len(invocations) - initial_count
    if recovery_count:
        recovery = public["recovery"]
        if recovery is None or not complete:
            raise ValueError("recovery requires B5 with a complete B4 prefix")
        if recovery_count > recovery["max_attempts"]:
            raise ValueError("measurement exceeds the recovery invocation budget")
        for call in invocations[initial_count:]:
            if call.operation not in _RECOVERY_OPERATIONS:
                raise ValueError("B5 requires a recovery-only suffix")
            if call.retry_of is not None:
                raise ValueError("unauthorized recovery retry")
    if disposition is Disposition.SUCCEEDED and (
        not complete
        or execution is None
        or any(not row.receipt.accepted for row in receipts[initial_count:])
        or (fusion and not fusion[0].receipt.accepted)
    ):
        raise ValueError(
            "successful measurement requires a complete verified execution"
        )
    verified_prefix = _verified_prefix(
        plan,
        arm,
        public,
        invocations,
        receipts,
        initial_count,
        execution,
        b4,
        attempts,
        files,
        source_texts,
    )
    if reused_prefix != 0 and reused_prefix != verified_prefix:
        raise ValueError("reused prefix differs from the verified frozen B4 execution")
    if answer_id is not None and (
        execution is None or answer_id != execution.artifact.answer.answer_id
    ):
        raise ValueError("measurement answer differs from the verified execution")
    elapsed = None
    if case_started_ns is not None or case_finished_ns is not None:
        if (
            type(case_started_ns) is not int
            or type(case_finished_ns) is not int
            or not 0 <= case_started_ns <= case_finished_ns
        ):
            raise ValueError("invalid monotonic case interval")
        elapsed = case_finished_ns - case_started_ns
        if not end <= elapsed <= plan.budget.case_deadline_ns:
            raise ValueError("case interval contradicts the execution ledger or budget")
    unexecuted = disposition in (Disposition.SKIPPED, Disposition.UNAVAILABLE)
    if unexecuted and (invocations or fusion):
        raise ValueError("unexecuted case has physical work")
    has_counts = not unexecuted and (bool(invocations or fusion) or elapsed is not None)
    # An unverified B5 ledger can show logical work, but cannot attribute new work.
    has_physical_counts = has_counts and (
        arm is not RagArm.GUARDED_EERE or verified_prefix != 0
    )
    estimates = dict(synthetic_usage or {})
    model_ids = {
        row.invocation_id for row in receipts if row.receipt.stage is Stage.MODEL
    }
    if not estimates.keys() <= model_ids or any(
        type(pair) is not tuple
        or len(pair) != 2
        or any(type(value) is not int or value < 0 for value in pair)
        for pair in estimates.values()
    ):
        raise ValueError("invalid synthetic generation usage association")
    if any(
        row.receipt.input_tokens is not None or row.receipt.output_tokens is not None
        for row in receipts
    ):
        raise ValueError("offline provider usage must be unavailable")
    totals = (
        (
            sum(pair[0] for pair in estimates.values()),
            sum(pair[1] for pair in estimates.values()),
        )
        if model_ids and model_ids == estimates.keys()
        else None
    )
    observation = CaseMeasurements(
        case_id=case_id,
        disposition=disposition,
        answer_id=answer_id,
        latency_ns=elapsed,
        retrieval_calls=retrieval_calls if has_counts else None,
        model_calls=model_calls if has_counts else None,
        recovery_attempts=recovery_count if has_counts else None,
    )
    _measurement_states(observation)
    return OfflineMeasurement(
        observation=observation,
        plan_fingerprint=plan.fingerprint,
        config_fingerprint=config.fingerprint,
        population_fingerprint=config.dataset_fingerprint,
        measurement_fingerprint=spec.fingerprint,
        arm=arm,
        physical_invocations=(
            len(invocations)
            - verified_prefix
            + (len(fusion) if not verified_prefix else 0)
            if has_physical_counts
            else None
        ),
        logical_invocations=len(invocations) if has_counts else None,
        retries=(
            sum(call.retry_of is not None for call in invocations[verified_prefix:])
            if has_physical_counts
            else None
        ),
        timing_basis="synthetic" if synthetic_timing else "offline-monotonic",
        token_basis="synthetic" if estimates else "unavailable",
        synthetic_usage=totals,
        encoder_input_tokens=sum(row.input_tokens for row in encoding)
        if encoding and all(row.input_tokens is not None for row in encoding)
        else None,
        encoding_invocations=len(encoding),
        fusion_invocations=len(fusion),
    )


def review_offline_measurements(
    plan: ProductionExecutionPlan,
    spec: MeasurementSpec,
    *,
    baseline: tuple[OfflineMeasurement, ...],
    candidate: tuple[OfflineMeasurement, ...],
    baseline_review: EvaluationRunInput,
    candidate_review: EvaluationRunInput,
):
    """Delegate denominator and review checks to K6 and the production protocol."""

    def observations(rows):
        if type(rows) is not tuple:
            raise ValueError("expected immutable offline observations")
        selected_arm = None
        for row in rows:
            if type(row) is not OfflineMeasurement:
                raise ValueError("expected an offline measurement")
            config = plan.arm_config(row.arm)
            if selected_arm is not None and row.arm is not selected_arm:
                raise ValueError("each comparison side requires a single arm")
            selected_arm = row.arm
            if (
                row.plan_fingerprint != plan.fingerprint
                or row.config_fingerprint != config.fingerprint
                or row.population_fingerprint != config.dataset_fingerprint
                or row.measurement_fingerprint != spec.fingerprint
                or row.observation.input_tokens is not None
                or row.observation.output_tokens is not None
            ):
                raise ValueError("offline measurement identity or usage differs")
        return tuple(row.observation for row in rows)

    return compare_production_measurements(
        plan,
        spec,
        baseline=observations(baseline),
        candidate=observations(candidate),
        baseline_review=baseline_review,
        candidate_review=candidate_review,
    )
