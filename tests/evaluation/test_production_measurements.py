import json
from dataclasses import replace
from uuid import UUID

import pytest

from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import Disposition, Stage
from src.evaluation.production_adapters import (
    HybridStage,
    HybridStageReceipt,
    VectorStatus,
)
from src.evaluation.production_measurements import (
    collect_measurements,
    review_offline_measurements,
)
from src.evaluation.production_protocol import (
    Invocation,
    MeasurementSpec,
    MeasurementState,
    Operation,
    ProductionProtocol,
)
from tests.evaluation import test_production_protocol as fixtures
from tests.evaluation.test_production_adapters import hybrid_adapter, hybrid_fixture
from tests.evaluation.test_production_protocol import _physical

plan = fixtures.plan
execution_args = fixtures.execution_args
measured_runs = fixtures.measured_runs
trace = fixtures.trace
recovery_trace = fixtures.recovery_trace


@pytest.fixture
def measurement_trace(measured_runs, trace):
    plan, spec, _, _ = measured_runs
    _, initial, source = trace
    case_id = json.loads(plan.protocol.to_json())["benchmark"]["cases"][0]["case_id"]

    def execution(arm):
        return initial(arm).model_copy(
            update={
                "plan_fingerprint": plan.fingerprint,
                "config_fingerprint": plan.arm_config(arm).fingerprint,
            }
        )

    return plan, spec, case_id, execution, source


def _measure_execution(measurement_trace, arm, execution, **overrides):
    plan, spec, case_id, _, source = measurement_trace
    options = dict(
        disposition=Disposition.SUCCEEDED,
        answer_id=execution.artifact.answer.answer_id,
        execution=execution,
        invocations=execution.invocations,
        receipts=execution.receipts,
        **source,
    )
    return collect_measurements(plan, spec, case_id, arm, **(options | overrides))


def test_case_wall_time_and_zero_synthetic_usage(measurement_trace):
    _, _, _, initial, _ = measurement_trace
    execution = initial(RagArm.HYBRID)
    call = execution.invocations[-1]
    report = _measure_execution(
        measurement_trace,
        RagArm.HYBRID,
        execution,
        case_started_ns=10,
        case_finished_ns=20,
        synthetic_timing=True,
        synthetic_usage={call.invocation_id: (0, 0)},
    )
    assert report.observation.latency_ns == 10
    assert report.observation.model_calls == 1
    assert report.physical_invocations == 3
    assert (
        report.observation.input_tokens is None
        and report.observation.output_tokens is None
    )
    assert report.synthetic_usage == (0, 0)
    assert report.token_basis == "synthetic" and report.timing_basis == "synthetic"


def test_reused_prefix_and_failed_dispatch_count_once(
    measurement_trace, recovery_trace
):
    _, _, _, initial, _ = measurement_trace
    _, recovery = recovery_trace
    b4 = initial(RagArm.GUARDED)
    (call,) = recovery["invocations"]
    report = _measure_execution(
        measurement_trace,
        RagArm.GUARDED_EERE,
        b4.model_copy(deep=True),
        disposition=Disposition.INCOMPLETE,
        invocations=b4.invocations + (call,),
        receipts=b4.receipts + (_physical(call, Stage.RECOVER_READ, accepted=False),),
        b4=b4,
        attempts=recovery["attempts"],
        reused_prefix=5,
        case_started_ns=0,
        case_finished_ns=15,
    )
    assert report.physical_invocations == 1 and report.logical_invocations == 6
    assert report.observation.retrieval_calls == 5
    assert report.observation.recovery_attempts == 1


def test_unavailable_observation_preserves_independent_review(measured_runs):
    plan, spec, observed, review = measured_runs
    rows = tuple(
        collect_measurements(
            plan, spec, item.case_id, RagArm.HYBRID, disposition=Disposition.UNAVAILABLE
        )
        for item in observed
    )
    comparison = review_offline_measurements(
        plan,
        spec,
        baseline=rows,
        candidate=rows,
        baseline_review=review(),
        candidate_review=review(candidate=True),
    )
    assert all(
        row.provider_usage is MeasurementState.UNDEFINED for row in comparison.baseline
    )
    assert all(
        row.csr_result is not None and row.orr_result is not None
        for row in comparison.baseline
    )
    assert comparison.headline_blockers
    with pytest.raises(ValueError, match="duplicate"):
        review_offline_measurements(
            plan,
            spec,
            baseline=rows + rows,
            candidate=rows,
            baseline_review=review(),
            candidate_review=review(candidate=True),
        )


@pytest.mark.parametrize("interval", [(1, 0), (True, 1), (0, float("inf"))])
def test_bad_case_clock_rejected(measured_runs, interval):
    plan, spec, observed, _ = measured_runs
    with pytest.raises(ValueError, match="monotonic"):
        collect_measurements(
            plan,
            spec,
            observed[0].case_id,
            RagArm.HYBRID,
            disposition=Disposition.INCOMPLETE,
            case_started_ns=interval[0],
            case_finished_ns=interval[1],
        )


def test_existing_b2_encoder_and_fusion_do_not_double_count():
    state, lexical = hybrid_fixture()
    spec = MeasurementSpec()
    payload = json.loads(state.plan.protocol.to_json())
    for pin in payload["pins"]:
        if pin["component"] == "measurement":
            pin["version"] = spec.fingerprint
    state.plan = replace(
        state.plan, protocol=ProductionProtocol.from_json(json.dumps(payload))
    )
    state.runner.encoder_tokens = 0
    actual = hybrid_adapter(state, lexical).retrieve()
    rows = (actual.vector.physical, actual.lexical.physical)
    calls = (actual.vector.invocation, actual.lexical.invocation)
    options = {
        "disposition": Disposition.INCOMPLETE,
        "case_started_ns": 0,
        "case_finished_ns": state.runner.now,
        "invocations": calls,
        "receipts": rows,
        "fusion": (actual.fusion,),
        "encoding": (actual.vector.encoding,),
    }
    measured = collect_measurements(
        state.plan, spec, "case-1", RagArm.HYBRID, **options
    )
    assert measured.observation.latency_ns == state.runner.now
    assert measured.observation.retrieval_calls == 2
    assert measured.physical_invocations == 3
    assert measured.encoding_invocations == measured.fusion_invocations == 1
    assert (
        measured.encoder_input_tokens == 0 and measured.observation.input_tokens is None
    )
    with pytest.raises(ValueError, match="encoder interval"):
        collect_measurements(
            state.plan,
            spec,
            "case-1",
            RagArm.HYBRID,
            **(
                options
                | {"encoding": (replace(actual.vector.encoding, latency_ns=999),)}
            ),
        )


@pytest.mark.parametrize("arm", list(RagArm))
def test_complete_arm_sequences_bind_execution_provenance(
    measurement_trace, recovery_trace, arm
):
    plan, _, _, initial, _ = measurement_trace
    if arm is RagArm.GUARDED_EERE:
        _, recovery = recovery_trace
        b4 = initial(RagArm.GUARDED)
        execution = b4.model_copy(deep=True)
        options = {
            "b4": b4,
            "invocations": b4.invocations + recovery["invocations"],
            "receipts": b4.receipts + recovery["physical_receipts"],
            "attempts": recovery["attempts"],
        }
    else:
        execution = initial(arm)
        options = {}
    report = _measure_execution(measurement_trace, arm, execution, **options)
    assert report.arm is arm
    assert report.plan_fingerprint == plan.fingerprint
    assert report.config_fingerprint == plan.arm_config(arm).fingerprint
    assert report.observation.disposition is Disposition.SUCCEEDED
    assert report.observation.model_calls == 1
    assert report.observation.retrieval_calls == list(RagArm).index(arm) + 1
    assert report.physical_invocations == (1 if options else len(execution.invocations))
    assert report.observation.recovery_attempts == int(bool(options))
    assert report.logical_invocations == len(execution.invocations) + int(bool(options))


def test_hf1_f01_b3_rejects_guard_after_valid_topology(measurement_trace):
    plan, spec, case_id, initial, _ = measurement_trace
    b4 = initial(RagArm.GUARDED)
    with pytest.raises(ValueError, match="intervention differs"):
        collect_measurements(
            plan,
            spec,
            case_id,
            RagArm.GRAPH,
            disposition=Disposition.INCOMPLETE,
            invocations=b4.invocations[:-1],
            receipts=b4.receipts[:-1],
        )


@pytest.mark.parametrize("with_ledger", [False, True])
def test_hf1_f02_b1_success_requires_complete_verified_execution(
    measurement_trace, with_ledger
):
    plan, spec, case_id, initial, _ = measurement_trace
    b1 = initial(RagArm.VECTOR)
    with pytest.raises(ValueError, match="complete verified execution"):
        collect_measurements(
            plan,
            spec,
            case_id,
            RagArm.VECTOR,
            disposition=Disposition.SUCCEEDED,
            invocations=b1.invocations if with_ledger else (),
            receipts=b1.receipts if with_ledger else (),
            answer_id=b1.artifact.answer.answer_id,
        )


def _ledger_for(operations):
    calls = []
    receipts = []
    for index, (operation, accepted) in enumerate(operations):
        previous = calls[-1] if calls and calls[-1].operation is operation else None
        call = Invocation(
            invocation_id=UUID(int=index + 1),
            operation=operation,
            offset_ns=2 * index,
            retry_of=previous.invocation_id if previous is not None else None,
        )
        stage = {
            Operation.GENERATE: Stage.MODEL,
            Operation.READ_SOURCE: Stage.RECOVER_READ,
        }.get(operation, Stage.RETRIEVE)
        calls.append(call)
        receipts.append(_physical(call, stage, accepted=accepted))
    return tuple(calls), tuple(receipts)


def test_hf1_f03_b1_rejects_three_model_calls(measurement_trace):
    plan, spec, case_id, _, _ = measurement_trace
    assert plan.arm_config(RagArm.VECTOR).max_model_calls == 2
    calls, rows = _ledger_for(
        [(Operation.VECTOR, True)]
        + [(Operation.GENERATE, False)] * 2
        + [(Operation.GENERATE, True)]
    )
    with pytest.raises(ValueError, match="model invocation budget"):
        collect_measurements(
            plan,
            spec,
            case_id,
            RagArm.VECTOR,
            disposition=Disposition.INCOMPLETE,
            invocations=calls,
            receipts=rows,
        )


def test_hf1_f04_rejects_mixed_arms_on_either_comparison_side(measured_runs):
    plan, spec, cases, review = measured_runs

    def rows(arms):
        return tuple(
            collect_measurements(
                plan, spec, item.case_id, arm, disposition=Disposition.UNAVAILABLE
            )
            for item, arm in zip(cases, arms, strict=True)
        )

    mixed = rows((RagArm.GRAPH, RagArm.GUARDED))
    graph = rows((RagArm.GRAPH, RagArm.GRAPH))
    guarded = rows((RagArm.GUARDED, RagArm.GUARDED))
    reviews = {"baseline_review": review(), "candidate_review": review(candidate=True)}
    for left, right in ((mixed, guarded), (graph, mixed)):
        with pytest.raises(ValueError, match="single arm"):
            review_offline_measurements(
                plan, spec, baseline=left, candidate=right, **reviews
            )
    accepted = review_offline_measurements(
        plan, spec, baseline=graph, candidate=guarded, **reviews
    )
    assert len(accepted.baseline) == len(accepted.candidate) == 2


@pytest.mark.parametrize("retrieval_retries", [0, 1])
def test_interrupted_run_can_end_in_failure_without_starting_a_retry(
    measurement_trace, retrieval_retries
):
    plan, spec, case_id, _, _ = measurement_trace
    plan = replace(
        plan,
        budget=plan.budget.model_copy(update={"retrieval_retries": retrieval_retries}),
    )
    calls, rows = _ledger_for([(Operation.VECTOR, False)] * (1 + retrieval_retries))
    result = collect_measurements(
        plan,
        spec,
        case_id,
        RagArm.VECTOR,
        disposition=Disposition.INCOMPLETE,
        invocations=calls,
        receipts=rows,
    )
    assert (
        result.observation.retrieval_calls == result.physical_invocations == len(calls)
    )
    assert result.retries == retrieval_retries
    assert result.observation.answer_id is None


@pytest.mark.parametrize(
    "bad_lineage", ["missing", "foreign", "after_success", "exhausted"]
)
def test_invalid_retry_lineage(measurement_trace, bad_lineage):
    plan, spec, case_id, _, _ = measurement_trace
    calls, rows = _ledger_for(
        [(Operation.VECTOR, bad_lineage == "after_success"), (Operation.VECTOR, True)]
    )
    operation = calls[1]
    if bad_lineage in ("missing", "foreign"):
        operation = operation.model_copy(
            update={"retry_of": None if bad_lineage == "missing" else UUID(int=50)}
        )
    if bad_lineage == "exhausted":
        plan = replace(
            plan, budget=plan.budget.model_copy(update={"retrieval_retries": 0})
        )
    with pytest.raises(ValueError, match="retry|intervention differs"):
        collect_measurements(
            plan,
            spec,
            case_id,
            RagArm.VECTOR,
            disposition=Disposition.INCOMPLETE,
            invocations=(calls[0], operation),
            receipts=rows,
        )


@pytest.mark.parametrize("overflow", ["retrieval", "recovery"])
def test_retrieval_and_recovery_budget_overflow(measurement_trace, overflow):
    plan, spec, case_id, _, _ = measurement_trace
    initial = [
        Operation.VECTOR,
        Operation.LEXICAL,
        Operation.GRAPH,
        Operation.GUARD_EXPANSION,
    ]
    if overflow == "retrieval":
        arm = RagArm.GUARDED
        operations = [(op, accepted) for op in initial for accepted in (False, True)]
    else:
        arm = RagArm.GUARDED_EERE
        operations = [(op, True) for op in initial + [Operation.GENERATE]]
        operations += [(Operation.READ_SOURCE, True)] * 3
    calls, rows = _ledger_for(operations)
    with pytest.raises(ValueError, match=f"{overflow} invocation budget"):
        collect_measurements(
            plan,
            spec,
            case_id,
            arm,
            disposition=Disposition.INCOMPLETE,
            invocations=calls,
            receipts=rows,
        )


@pytest.mark.parametrize("change", ["plan", "config", "arm"])
def test_comparison_rejects_measurement_substitution(measured_runs, change):
    plan, spec, observed, review = measured_runs
    other = replace(
        plan, budget=plan.budget.model_copy(update={"case_deadline_ns": 101})
    )
    selected = other if change == "plan" else plan
    row = collect_measurements(
        selected,
        spec,
        observed[0].case_id,
        RagArm.GRAPH,
        disposition=Disposition.UNAVAILABLE,
    )
    if change == "config":
        row = replace(
            row, config_fingerprint=plan.arm_config(RagArm.GUARDED).fingerprint
        )
    if change == "arm":
        row = replace(row, arm=RagArm.GUARDED)
    with pytest.raises(ValueError, match="identity"):
        review_offline_measurements(
            plan,
            spec,
            baseline=(row,),
            candidate=(),
            baseline_review=review(),
            candidate_review=review(candidate=True),
        )


@pytest.mark.parametrize("change", ["plan", "config", "answer", "case"])
def test_collection_rejects_execution_substitution(
    measurement_trace, measured_runs, change
):
    plan, spec, case_id, initial, _ = measurement_trace
    execution = initial(RagArm.VECTOR)
    if change == "case":
        _, _, observed, _ = measured_runs
        other_case = next(row.case_id for row in observed if row.case_id != case_id)
        measurement_trace = (plan, spec, other_case, *measurement_trace[3:])
    if change in ("plan", "config"):
        field = f"{change}_fingerprint"
        execution = execution.model_copy(update={field: "0" * 64})
    with pytest.raises(
        ValueError, match="configuration drift|answer differs|registered case"
    ):
        _measure_execution(
            measurement_trace,
            RagArm.VECTOR,
            execution,
            **({"answer_id": UUID(int=99)} if change == "answer" else {}),
        )


@pytest.mark.parametrize(
    "change", ["artifact", "receipts", "length", "attempt", "retry", "suffix"]
)
def test_b5_rejects_prefix_and_recovery_substitution(
    measurement_trace, recovery_trace, change
):
    _, _, _, initial, _ = measurement_trace
    _, recovery = recovery_trace
    b4 = initial(RagArm.GUARDED)
    options = {
        "b4": b4,
        "attempts": recovery["attempts"],
        "invocations": b4.invocations + recovery["invocations"],
        "receipts": b4.receipts + recovery["physical_receipts"],
    }
    (call,) = recovery["invocations"]
    expected = {
        "artifact": "exact B4",
        "receipts": "supplied execution prefix",
        "length": "reused prefix",
        "attempt": "attempt number",
        "retry": "recovery retry",
        "suffix": "recovery-only suffix",
    }
    if change == "artifact":
        artifact = b4.artifact.model_copy(
            update={
                "answer": b4.artifact.answer.model_copy(
                    update={"answer_id": UUID(int=999)}
                )
            }
        )
        options["b4"] = b4.model_copy(update={"artifact": artifact})
    if change == "receipts":
        options["receipts"] = (
            _physical(b4.invocations[0], Stage.RETRIEVE, latency=1),
        ) + options["receipts"][1:]
    if change == "length":
        options["reused_prefix"] = len(b4.invocations) - 1
    if change == "attempt":
        (row,) = recovery["attempts"]
        options["attempts"] = (
            row.model_copy(
                update={"attempt": row.attempt.model_copy(update={"attempt_no": 2})}
            ),
        )
    if change == "retry":
        options["invocations"] = b4.invocations + (
            call.model_copy(update={"retry_of": UUID(int=50)}),
        )
    if change == "suffix":
        extra = Invocation(
            invocation_id=UUID(int=90), operation=Operation.VECTOR, offset_ns=12
        )
        options["invocations"] += (extra,)
        options["receipts"] += (_physical(extra, Stage.RETRIEVE),)
    with pytest.raises(ValueError, match=expected[change]):
        _measure_execution(measurement_trace, RagArm.GUARDED_EERE, b4, **options)


def test_unverified_b5_ledger_is_diagnostic_only(measurement_trace):
    plan, spec, case_id, initial, _ = measurement_trace
    b4 = initial(RagArm.GUARDED)
    kwargs = {
        "disposition": Disposition.INCOMPLETE,
        "invocations": b4.invocations,
        "receipts": b4.receipts,
    }
    result = collect_measurements(plan, spec, case_id, RagArm.GUARDED_EERE, **kwargs)
    assert result.logical_invocations == 5
    assert result.physical_invocations is result.retries is None
    with pytest.raises(ValueError, match="verified frozen B4"):
        collect_measurements(
            plan, spec, case_id, RagArm.GUARDED_EERE, reused_prefix=5, **kwargs
        )


def test_verified_b5_zero_new_work_keeps_prefix_fusion_logical(measurement_trace):
    _, _, _, initial, _ = measurement_trace
    b4 = initial(RagArm.GUARDED)
    # The fusion takes no clock ticks and is ordered between lexical and graph work.
    fusion = HybridStageReceipt(
        stage=HybridStage.FUSION,
        invocation_id=UUID(int=90),
        offset_ns=4,
        receipt=b4.receipts[1].receipt.model_copy(update={"latency_ns": 0}),
        status=VectorStatus.SUCCESS,
        invocation=None,
        physical=None,
        native_run_id=None,
        content_fingerprint=None,
        results=(),
        context=(),
    )
    baseline = _measure_execution(
        measurement_trace, RagArm.GUARDED, b4, fusion=(fusion,)
    )
    candidate = _measure_execution(
        measurement_trace,
        RagArm.GUARDED_EERE,
        b4.model_copy(deep=True),
        b4=b4,
        attempts=(),
        fusion=(fusion,),
    )
    assert baseline.physical_invocations == 6
    assert candidate.physical_invocations == candidate.retries == 0
    assert candidate.observation.recovery_attempts == 0
    assert candidate.logical_invocations == baseline.logical_invocations == 5
    assert candidate.fusion_invocations == baseline.fusion_invocations == 1


def test_valid_generation_retry_preserves_unknown_real_usage(measurement_trace):
    _, _, _, initial, _ = measurement_trace
    b1 = initial(RagArm.VECTOR)
    calls, rows = _ledger_for(
        [
            (Operation.VECTOR, True),
            (Operation.GENERATE, False),
            (Operation.GENERATE, True),
        ]
    )
    execution = b1.model_copy(update={"invocations": calls, "receipts": rows})
    report = _measure_execution(
        measurement_trace,
        RagArm.VECTOR,
        execution,
        synthetic_usage={calls[-1].invocation_id: (0, 0)},
    )
    assert report.observation.model_calls == 2
    assert report.retries == 1
    assert report.observation.input_tokens is report.observation.output_tokens is None
    assert report.token_basis == "synthetic" and report.synthetic_usage is None
