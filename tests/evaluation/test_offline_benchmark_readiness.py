"""Separate offline acceptance fixtures for the five evaluation interventions."""

import hashlib
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.eere.recovery import plan_read_source
from src.evaluation.benchmark import RagArm, synthetic_pilot, validate_benchmark
from src.evaluation.experiments import Disposition
from src.evaluation.metrics import (
    compare_evaluation_runs,
    evaluation_report_json,
    validate_evaluation_comparison_json,
)
from src.evaluation.production_adapters import VectorStatus
from src.evaluation.production_generation_adapters import ScriptedAnswerProvider
from src.evaluation.production_graph_adapters import (
    retrieve_graph_offline,
    validate_matched_graph_runs,
)
from src.evaluation.production_measurements import (
    collect_measurements,
    review_offline_measurements,
)
from src.evaluation.production_protocol import (
    MeasurementSpec,
    MeasurementState,
    Operation,
    ProductionProtocol,
    PublicExecutionInput,
)
from src.evaluation.production_recovery_adapters import freeze_b4, recover_scoped
from src.retrieval import native_b4
from src.schemas.recovery import RecoveryAction
from tests.evaluation import test_metrics as metric_fixtures
from tests.evaluation import test_production_generation_adapters as generation_fixtures
from tests.evaluation import test_production_graph_adapters as graph_fixtures
from tests.evaluation import test_production_protocol as protocol_fixtures
from tests.evaluation import test_production_recovery_adapters as recovery_fixtures
from tests.evaluation.test_production_adapters import (
    SyntheticDeadlineRunner,
    hybrid_adapter,
    hybrid_fixture,
)

review_inputs = metric_fixtures.review_inputs
reporting_runs = metric_fixtures.reporting_runs
generation_inputs = generation_fixtures.generation_inputs
graph_setup = graph_fixtures.graph_setup
plan = protocol_fixtures.plan
execution_args = protocol_fixtures.execution_args
measured_runs = protocol_fixtures.measured_runs
frozen_read = recovery_fixtures.frozen_read


def test_versioned_synthetic_dataset_replays_before_review(tmp_path):
    pilot = synthetic_pilot()
    dataset = pilot.dataset
    assert dataset.manifest.synthetic
    rebuilt = validate_benchmark(
        dataset.manifest, dataset.labels[::-1], files=pilot.files
    )
    assert rebuilt == dataset
    for case, label in zip(dataset.manifest.cases, dataset.labels, strict=True):
        assert label.case_fingerprint == case.fingerprint
        assert set(case.query.model_dump()) == {"query_id", "revision", "text"}
        assert "acceptable_claims" not in case.model_dump_json()
        assert any(
            file.revision == case.query.revision for file in pilot.files.values()
        )
    first, *other = dataset.labels
    invalid = first.model_copy(update={"case_fingerprint": "0" * 64})
    with pytest.raises(ValueError, match="labels do not match the registered case"):
        validate_benchmark(dataset.manifest, [invalid, *other], files=pilot.files)
    evidence = {
        "dataset": dataset.model_dump(mode="json"),
        "source_texts": dict(pilot.source_texts),
        "source_files": {
            key: file.model_dump(mode="json") for key, file in pilot.files.items()
        },
    }
    (tmp_path / "SYNTHETIC_DATASET_MANIFEST.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8"
    )


def test_matched_configuration_and_independent_k6_report_replay(
    measured_runs, reporting_runs, tmp_path
):
    plan, _, _, _ = measured_runs
    configurations = [plan.arm_config(arm) for arm in RagArm]
    assert len({config.fingerprint for config in configurations}) == 5
    assert len({config.dataset_fingerprint for config in configurations}) == 1
    assert len({config.split for config in configurations}) == 1
    projections = [
        json.loads(PublicExecutionInput(plan, "case-1", arm).to_json())
        for arm in RagArm
    ]
    assert all(
        item["initial"]["query"] == projections[0]["initial"]["query"]
        for item in projections
    )
    assert all("fixture-review-labels" not in json.dumps(item) for item in projections)
    left, right = reporting_runs
    report = compare_evaluation_runs(left, right)
    assert (report.baseline.csr.passed, report.baseline.csr.total) == (0, 1)
    assert (report.candidate.csr.passed, report.candidate.csr.total) == (1, 1)
    assert (report.baseline.orr.passed, report.baseline.orr.total) == (0, 2)
    assert (report.candidate.orr.passed, report.candidate.orr.total) == (1, 2)
    payload = evaluation_report_json(report)
    assert validate_evaluation_comparison_json(payload, left, right) == report
    assert evaluation_report_json(compare_evaluation_runs(left, right)) == payload
    altered = json.loads(payload)
    altered["candidate"]["orr"]["total"] = 3
    with pytest.raises(ValueError, match="replay|differs"):
        validate_evaluation_comparison_json(json.dumps(altered), left, right)
    (tmp_path / "K6_SYNTHETIC_COMPARISON.json").write_text(payload, encoding="utf-8")


def test_incomplete_comparison_keeps_measured_zero_missing_and_undefined_distinct(
    measured_runs,
):
    plan, spec, cases, review = measured_runs
    first, second = cases
    measured_zero = collect_measurements(
        plan,
        spec,
        first.case_id,
        RagArm.VECTOR,
        disposition=Disposition.INCOMPLETE,
        case_started_ns=0,
        case_finished_ns=0,
    )
    unavailable = collect_measurements(
        plan,
        spec,
        second.case_id,
        RagArm.HYBRID,
        disposition=Disposition.UNAVAILABLE,
    )
    output = review_offline_measurements(
        plan,
        spec,
        baseline=(measured_zero,),
        candidate=(unavailable,),
        baseline_review=review(),
        candidate_review=review(candidate=True),
    )
    baseline = {case.case_id: case for case in output.baseline}
    candidate = {case.case_id: case for case in output.candidate}
    assert baseline[first.case_id].observation.latency_ns == 0
    assert baseline[first.case_id].observation.retrieval_calls == 0
    assert baseline[first.case_id].invocation_counts is MeasurementState.INCOMPLETE
    assert candidate[first.case_id].latency is MeasurementState.MISSING
    assert candidate[second.case_id].latency is MeasurementState.UNDEFINED
    assert candidate[second.case_id].orr_result.total == 0
    assert candidate[second.case_id].orr is MeasurementState.UNDEFINED
    assert output.csr is output.orr is None and output.headline_blockers


def test_b1_and_b2_keep_actual_retry_and_fusion_work_separate():
    state, lexical = hybrid_fixture(top_k=2)
    b1 = state.adapter()
    vector = b1.retrieve()
    assert vector.status is VectorStatus.SUCCESS
    assert [row.invocation.operation for row in b1.ledger] == [Operation.VECTOR]
    b2 = hybrid_adapter(state, lexical)
    lexical.fail = "lexical"
    failed = b2.retrieve()
    lexical.fail = None
    recovered = b2.retrieve(retry_of=failed.lexical.invocation_id)
    assert recovered.status is VectorStatus.SUCCESS
    assert recovered.vector is failed.vector
    assert recovered.vector.content_fingerprint == vector.content_fingerprint
    assert recovered.vector.native_run_id != vector.native_run_id
    assert recovered.lexical.invocation.retry_of == failed.lexical.invocation_id
    assert recovered.fusion.invocation is recovered.fusion.physical is None
    assert b2.logical_retrieval_calls == 3
    assert [call[0] for call in lexical.calls] == ["lexical", "lexical", "fusion"]


def test_b2_fixture_provider_receives_only_public_generation_context(generation_inputs):
    state, ranking = generation_inputs
    draft = generation_fixtures.run_generation(
        state, ranking, ScriptedAnswerProvider((("Authored offline claim.", (0,)),))
    )
    assert draft.disposition == "success"
    request = json.loads(draft.request_json)
    assert set(request["query"]) == {"query_id", "revision", "text"}
    assert (
        "fixture-review-labels" not in draft.request_json
        and "expectations" not in request
    )
    assert draft.artifact.answer.claims[0].evidence_ids == [
        draft.artifact.context[0].evidence.evidence_id
    ]
    (attempt,) = draft.attempts
    assert attempt.synthetic_tokens[0] > 0
    assert attempt.physical_receipt.receipt.input_tokens is None
    assert attempt.physical_receipt.receipt.output_tokens is None


def test_b3_and_b4_make_separate_issued_invocations_with_guard_isolation(
    graph_setup, monkeypatch
):
    plan, _, options = graph_setup
    guard_operation = Mock(wraps=native_b4.project_b4_guards)
    monkeypatch.setattr(native_b4, "project_b4_guards", guard_operation)
    b3 = retrieve_graph_offline(plan, "case-1", RagArm.GRAPH, **options)
    guard_operation.assert_not_called()
    b4 = retrieve_graph_offline(plan, "case-1", RagArm.GUARDED, **options)
    guard_operation.assert_called_once()
    validate_matched_graph_runs(b3, b4)
    assert not b3.guard_evidence and b4.guard_evidence
    assert b3.trace == b4.trace
    assert b3.run.run_id != b4.run.run_id
    assert [row.invocation.operation for row in b3.attempts] == [Operation.GRAPH]
    assert [row.invocation.operation for row in b4.attempts] == [
        Operation.GRAPH,
        Operation.GUARD_EXPANSION,
    ]
    assert (
        b3.attempts[0].invocation.invocation_id
        != b4.attempts[0].invocation.invocation_id
    )


def test_b5_prefix_reuse_charges_only_the_real_offline_recovery_dispatch(frozen_read):
    plan, context, b4, case_id, obligation_id = frozen_read
    spec = MeasurementSpec()
    config_json = json.loads(plan.protocol.to_json())
    for pin in config_json["pins"]:
        if pin["component"] == "measurement":
            pin["version"] = spec.fingerprint
    plan = replace(plan, protocol=ProductionProtocol.from_json(json.dumps(config_json)))
    b4 = b4.model_copy(update={"plan_fingerprint": plan.fingerprint})
    frozen = freeze_b4(plan, case_id, b4, context)
    runner = SyntheticDeadlineRunner()
    runner.now = 10
    target = plan_read_source(context, obligation_id)
    source_hash = hashlib.sha256(
        context.source_texts[target.location.file_id].encode()
    ).hexdigest()
    result = recover_scoped(
        plan,
        frozen,
        b4,
        context,
        obligation_id,
        RecoveryAction.READ_SOURCE,
        runner=runner,
        case_started_ns=0,
        source_sha256=source_hash,
    )
    measured = collect_measurements(
        plan,
        spec,
        case_id,
        RagArm.GUARDED_EERE,
        disposition=Disposition.SUCCEEDED,
        execution=result.initial,
        b4=b4,
        attempts=result.attempts,
        invocations=b4.invocations + result.invocations,
        receipts=result.logical_receipts,
        files=context.files,
        source_texts=context.source_texts,
        answer_id=b4.artifact.answer.answer_id,
        case_started_ns=0,
        case_finished_ns=runner.now,
        synthetic_timing=True,
    )
    assert result.initial == frozen.initial == b4
    assert result.logical_receipts == b4.receipts + result.receipts
    assert measured.logical_invocations == len(b4.invocations) + 1
    assert measured.physical_invocations == measured.observation.recovery_attempts == 1
    assert measured.observation.model_calls == 1
    assert measured.observation.input_tokens is None
