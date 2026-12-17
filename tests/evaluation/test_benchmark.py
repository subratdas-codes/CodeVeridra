from uuid import UUID

import pytest
from pydantic import ValidationError

from src.evaluation.benchmark import (
    BenchmarkCase,
    BenchmarkSplit,
    ComponentPin,
    ExperimentConfig,
    QuestionCategory,
    RagArm,
    RelevanceCoverage,
    RelevanceJudgment,
    RunCost,
    RunRecord,
    RunStatus,
    benchmark_review_manifest,
    synthetic_pilot,
    validate_benchmark,
    validate_run_record,
)
from src.evaluation.metrics import (
    AggregationManifest,
    CaseSubmission,
    ClaimAssessment,
    ClaimVerdict,
    EvaluationRunInput,
    ExpectedCase,
    MeasurementKind,
    ObligationAssessment,
    ObligationVerdict,
    compare_evaluation_runs,
    evaluation_report_json,
    validate_evaluation_comparison_json,
)
from src.schemas.evaluation import MetricKind
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer
from src.schemas.recovery import ObligationKind
from src.schemas.repository import CommitRef, SourceLocation, read_source_span


@pytest.fixture
def pilot():
    return synthetic_pilot()


def _case(pilot, key):
    return next(item for item in pilot.dataset.manifest.cases if item.case_id == key)


def _labels(pilot, key):
    return next(item for item in pilot.dataset.labels if item.case_id == key)


def _replace_case(pilot, case, labels=None):
    manifest = pilot.dataset.manifest.model_copy(
        update={
            "cases": tuple(
                case if item.case_id == case.case_id else item
                for item in pilot.dataset.manifest.cases
            )
        }
    )
    rows = (
        pilot.dataset.labels
        if labels is None
        else tuple(
            labels if item.case_id == labels.case_id else item
            for item in pilot.dataset.labels
        )
    )
    return validate_benchmark(manifest, rows, files=pilot.files)


def test_pilot_covers_categories_and_keeps_billing_out_of_held_out(pilot):
    cases = pilot.dataset.manifest.cases
    assert pilot.dataset.manifest.synthetic
    assert {case.category for case in cases} == set(QuestionCategory)
    assert {case.split for case in cases} == set(BenchmarkSplit)
    assert [case.case_id for case in cases if case.split is BenchmarkSplit.SMOKE] == [
        "billing-smoke"
    ]
    definition = _case(pilot, "port-definition")
    paraphrase = _case(pilot, "port-paraphrase")
    assert definition.group_id == paraphrase.group_id
    assert definition.split is paraphrase.split is BenchmarkSplit.DEVELOPMENT
    assert _case(pilot, "dispatch-target").split is BenchmarkSplit.HELD_OUT


def test_pilot_pins_cross_file_evidence_and_historical_unicode(pilot):
    cross_case = _case(pilot, "dispatch-target")
    cross_labels = _labels(pilot, cross_case.case_id)
    (joint,) = cross_labels.expectations[0].evidence_alternatives
    assert len(joint) == 3
    assert {pilot.files[span.file_id].path for span in joint} == {
        "dispatch.py",
        "delivery.py",
    }
    assert {pilot.files[span.file_id].revision for span in joint} == {
        cross_case.query.revision
    }
    case = _case(pilot, "historical-kelvin")
    label = _labels(pilot, case.case_id)
    (location,) = label.expectations[0].evidence_alternatives[0]
    assert (
        read_source_span(
            location,
            case.query.revision,
            files=pilot.files,
            source_texts=pilot.source_texts,
        )
        == "def Kelvin():\r\n    return 1\r"
    )
    same_path = [file for file in pilot.files.values() if file.path == "units.py"]
    assert len({file.file_id for file in same_path}) == 2


def test_reviewer_ground_truth_is_not_a_system_input(pilot):
    case = _case(pilot, "billing-smoke")
    labels = _labels(pilot, case.case_id)
    assert set(case.query.model_dump()) == {"query_id", "revision", "text"}
    assert "expectations" not in pilot.dataset.manifest.model_dump_json()
    assert "Both ready and approved must hold." not in case.model_dump_json()
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BenchmarkCase.model_validate(case.model_dump() | {"labels": labels})
    assert any(
        item.obligation.kind is ObligationKind.RUNTIME_OBSERVATION and item.uncertainty
        for item in labels.expectations
    )


def test_dataset_fingerprint_replays_regardless_of_label_submission_order(pilot):
    dataset = pilot.dataset
    rows = tuple(
        item.model_copy(update={"relevance_judgments": item.relevance_judgments[::-1]})
        for item in dataset.labels[::-1]
    )
    assert validate_benchmark(dataset.manifest, rows, files=pilot.files) == dataset
    assert synthetic_pilot().dataset == dataset


@pytest.mark.parametrize("change", ["question", "split", "revision", "labels"])
def test_dataset_fingerprint_binds_semantic_inputs(pilot, change):
    case = _case(pilot, "historical-kelvin")
    label = _labels(pilot, case.case_id)
    if change == "question":
        case = case.model_copy(
            update={"query": case.query.model_copy(update={"text": "Find Kelvin."})}
        )
    elif change == "split":
        case = case.model_copy(update={"split": BenchmarkSplit.DEVELOPMENT})
    elif change == "revision":
        file = next(
            item
            for item in pilot.files.values()
            if item.path == "units.py" and item.revision != case.query.revision
        )
        location = SourceLocation(file_id=file.file_id, start_line=1, end_line=2)
        case = case.model_copy(
            update={"query": case.query.model_copy(update={"revision": file.revision})}
        )
        expectation = label.expectations[0]
        label = label.model_copy(
            update={
                "expectations": (
                    expectation.model_copy(
                        update={
                            "obligation": expectation.obligation.model_copy(
                                update={"anchor": location}
                            ),
                            "acceptable_claims": ("This revision defines Celsius.",),
                            "evidence_alternatives": ((location,),),
                        }
                    ),
                ),
                "relevance_population": (location,),
                "relevance_judgments": (
                    RelevanceJudgment(span=location, relevant=True),
                ),
            }
        )
    else:
        label = label.model_copy(
            update={"reviewer_reference": "Versioned second reviewer."}
        )
    label = label.model_copy(update={"case_fingerprint": case.fingerprint})
    changed = _replace_case(pilot, case, label)
    assert changed.dataset_fingerprint != pilot.dataset.dataset_fingerprint


@pytest.mark.parametrize(
    "damage", ["duplicate_id", "duplicate_query", "duplicate_text"]
)
def test_duplicate_case_identity_is_rejected(pilot, damage):
    first, second, *_ = pilot.dataset.manifest.cases
    if damage == "duplicate_id":
        extra = second.model_copy(update={"case_id": first.case_id})
    elif damage == "duplicate_query":
        extra = second.model_copy(update={"case_id": "extra"})
    else:
        extra = second.model_copy(
            update={
                "case_id": "extra",
                "query": second.query.model_copy(update={"query_id": UUID(int=90)}),
            }
        )
    manifest = pilot.dataset.manifest.model_copy(
        update={"cases": (*pilot.dataset.manifest.cases, extra)}
    )
    with pytest.raises(ValueError, match="duplicate benchmark case or query"):
        validate_benchmark(manifest, pilot.dataset.labels, files=pilot.files)


def test_group_split_leakage_rejected_even_with_different_questions(pilot):
    case = _case(pilot, "port-paraphrase").model_copy(
        update={"split": BenchmarkSplit.HELD_OUT}
    )
    label = _labels(pilot, "port-paraphrase").model_copy(
        update={"case_fingerprint": case.fingerprint}
    )
    with pytest.raises(ValueError, match="group crosses splits"):
        _replace_case(pilot, case, label)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "foreign", "stale"])
def test_label_inventory_and_case_binding_rejected(pilot, damage):
    first, *rest = pilot.dataset.labels
    labels, message = {
        "missing": (rest, "missing reviewer labels"),
        "duplicate": ([first, first, *rest], "duplicate or unknown"),
        "foreign": (
            [first.model_copy(update={"case_id": "unknown"}), *rest],
            "duplicate or unknown",
        ),
        "stale": (
            [first.model_copy(update={"case_fingerprint": "0" * 64}), *rest],
            "do not match",
        ),
    }[damage]
    with pytest.raises(ValueError, match=message):
        validate_benchmark(pilot.dataset.manifest, labels, files=pilot.files)


@pytest.mark.parametrize(
    "damage", ["query", "duplicate", "unknown_file", "other_revision", "bounds"]
)
def test_obligation_and_evidence_provenance(pilot, damage):
    case = _case(pilot, "port-definition")
    label = _labels(pilot, case.case_id)
    row = label.expectations[0]
    obligation = row.obligation
    if damage == "query":
        rows = (
            row.model_copy(
                update={
                    "obligation": obligation.model_copy(
                        update={"query_id": UUID(int=5)}
                    )
                }
            ),
        )
        message = "another query"
    elif damage == "duplicate":
        rows = (row, row)
        message = "duplicate benchmark obligation ID"
    else:
        location = obligation.anchor
        if damage == "unknown_file":
            location = location.model_copy(update={"file_id": "0" * 32})
            message = "unknown benchmark evidence file"
        elif damage == "other_revision":
            location = (
                _labels(pilot, "historical-kelvin").expectations[0].obligation.anchor
            )
            message = "crosses the pinned revision"
        else:
            location = location.model_copy(update={"end_line": 100})
            message = "exceeds the file"
        rows = (row.model_copy(update={"evidence_alternatives": ((location,),)}),)
    with pytest.raises(ValueError, match=message):
        _replace_case(pilot, case, label.model_copy(update={"expectations": rows}))


def test_misindexed_source_metadata_rejected(pilot):
    source = next(iter(pilot.files.values()))
    with pytest.raises(ValueError, match="misindexed"):
        validate_benchmark(
            pilot.dataset.manifest, pilot.dataset.labels, files={"0" * 32: source}
        )


def test_unresolved_question_still_requires_registered_snapshot(pilot):
    original = _case(pilot, "ambiguous-send")
    case = original.model_copy(
        update={
            "query": original.query.model_copy(
                update={"revision": CommitRef(repo_id="unknown", commit="7" * 40)}
            )
        }
    )
    labels = _labels(pilot, case.case_id).model_copy(
        update={"case_fingerprint": case.fingerprint}
    )
    with pytest.raises(ValueError, match="no registered source snapshot"):
        _replace_case(pilot, case, labels)


@pytest.mark.parametrize(
    "damage", ["empty", "duplicate_span", "duplicate_group", "no_claim", "no_basis"]
)
def test_evidence_alternative_and_rubric_rules(pilot, damage):
    case = _case(pilot, "port-definition")
    label = _labels(pilot, case.case_id)
    row = label.expectations[0]
    (group,) = row.evidence_alternatives
    updates, message = {
        "empty": ({"evidence_alternatives": ((),)}, "empty or duplicate"),
        "duplicate_span": (
            {"evidence_alternatives": (group + group,)},
            "empty or duplicate",
        ),
        "duplicate_group": (
            {"evidence_alternatives": (group, group)},
            "empty or duplicate",
        ),
        "no_claim": ({"acceptable_claims": ()}, "require acceptable claims"),
        "no_basis": (
            {"evidence_alternatives": ()},
            "needs evidence alternatives or uncertainty",
        ),
    }[damage]
    revised = label.model_copy(
        update={"expectations": (row.model_copy(update=updates),)}
    )
    with pytest.raises(ValueError, match=message):
        _replace_case(pilot, case, revised)


@pytest.mark.parametrize("change", ["evidence", "answer", "no_uncertainty"])
def test_runtime_ground_truth_never_accepts_static_proof(pilot, change):
    case = _case(pilot, "dispatch-runtime")
    label = _labels(pilot, case.case_id)
    row = label.expectations[0]
    updates = {
        "evidence": {"evidence_alternatives": ((row.obligation.anchor,),)},
        "answer": {"acceptable_claims": ("The call ran.",)},
        "no_uncertainty": {"uncertainty": None},
    }
    label = label.model_copy(
        update={"expectations": (row.model_copy(update=updates[change]),)}
    )
    with pytest.raises(ValueError, match="preserve uncertainty"):
        _replace_case(pilot, case, label)


def test_relevance_unjudged_is_distinct_from_negative(pilot):
    label = _labels(pilot, "dispatch-target")
    reviewed = {item.span for item in label.relevance_judgments}
    unjudged = set(label.relevance_population) - reviewed
    assert label.relevance_coverage is RelevanceCoverage.INCOMPLETE
    assert len(unjudged) == 1
    assert [
        (pilot.files[item.span.file_id].path, item.relevant)
        for item in label.relevance_judgments
        if not item.relevant
    ] == [("backup.py", False)]
    assert (
        _labels(pilot, "billing-smoke").relevance_coverage is RelevanceCoverage.COMPLETE
    )


@pytest.mark.parametrize(
    "damage", ["complete", "incomplete", "duplicate", "foreign", "duplicate_pool"]
)
def test_relevance_population_validation(pilot, damage):
    key = "dispatch-target" if damage == "complete" else "port-definition"
    case = _case(pilot, key)
    label = _labels(pilot, key)
    judgments = label.relevance_judgments
    updates, message = {
        "complete": (
            {"relevance_coverage": RelevanceCoverage.COMPLETE},
            "coverage disagrees",
        ),
        "incomplete": (
            {"relevance_coverage": RelevanceCoverage.INCOMPLETE},
            "coverage disagrees",
        ),
        "duplicate": (
            {"relevance_judgments": judgments + judgments},
            "duplicate or out-of-population",
        ),
        "foreign": (
            {
                "relevance_judgments": (
                    RelevanceJudgment(
                        span=_labels(pilot, "billing-smoke").relevance_population[0],
                        relevant=False,
                    ),
                )
            },
            "duplicate or out-of-population",
        ),
        "duplicate_pool": (
            {"relevance_population": label.relevance_population * 2},
            "duplicate benchmark relevance",
        ),
    }[damage]
    with pytest.raises(ValueError, match=message):
        _replace_case(pilot, case, label.model_copy(update=updates))


def _configuration(pilot, arm=RagArm.GUARDED_EERE):
    return ExperimentConfig(
        arm=arm,
        dataset_fingerprint=pilot.dataset.dataset_fingerprint,
        split=BenchmarkSplit.SMOKE,
        measurement_kind=MeasurementKind.SYNTHETIC_FIXTURE,
        components=(ComponentPin(component="fixture", version="1"),),
        decoding_profile="fixture-no-provider",
        top_k=5,
        context_token_limit=128,
        max_graph_hops=0 if arm in (RagArm.VECTOR, RagArm.HYBRID) else 2,
        max_model_calls=2,
        max_recovery_attempts=1 if arm is RagArm.GUARDED_EERE else 0,
    )


@pytest.mark.parametrize("arm", list(RagArm))
def test_all_arms_can_record_unavailability_without_results(pilot, arm):
    config = _configuration(pilot, arm)
    record = RunRecord(
        run_id=UUID(int=9),
        case_id="billing-smoke",
        config_fingerprint=config.fingerprint,
        status=RunStatus.UNAVAILABLE,
        reason="No approved execution adapter for this fixture record.",
    )
    assert validate_run_record(record, config, pilot.dataset) == record
    assert record.answer_id is record.cost is None
    assert (
        ExperimentConfig.model_validate_json(config.model_dump_json()).fingerprint
        == config.fingerprint
    )


@pytest.mark.parametrize("damage", ["duplicate", "graph", "recovery"])
def test_arm_configuration_validates_its_controls(pilot, damage):
    settings = _configuration(pilot, RagArm.VECTOR).model_dump()
    changes, message = {
        "duplicate": (
            {"components": settings["components"] * 2},
            "duplicate experiment component",
        ),
        "graph": ({"max_graph_hops": 1}, "non-graph"),
        "recovery": ({"max_recovery_attempts": 1}, "only the EERE arm"),
    }[damage]
    with pytest.raises(ValidationError, match=message):
        ExperimentConfig.model_validate(settings | changes)


def _measured(config):
    return RunRecord(
        run_id=UUID(int=10),
        case_id="billing-smoke",
        config_fingerprint=config.fingerprint,
        status=RunStatus.SUCCEEDED,
        answer_id=UUID(int=11),
        cost=RunCost(
            latency_ns=10, retrieval_calls=1, model_calls=2, recovery_attempts=1
        ),
    )


@pytest.mark.parametrize(
    "damage", ["config", "dataset", "split", "model", "recovery", "kind"]
)
def test_runtime_records_bind_config_split_and_cost(pilot, damage):
    config = _configuration(pilot)
    record = _measured(config)
    if damage == "config":
        config = config.model_copy(update={"top_k": 4})
        message = "fingerprints do not match"
    elif damage in ("dataset", "kind"):
        change, message = (
            ({"dataset_fingerprint": "0" * 64}, "fingerprints do not match")
            if damage == "dataset"
            else (
                {"measurement_kind": MeasurementKind.EXECUTED_BENCHMARK},
                "synthetic benchmark",
            )
        )
        config = config.model_copy(update=change)
        record = record.model_copy(update={"config_fingerprint": config.fingerprint})
    elif damage == "split":
        record = record.model_copy(update={"case_id": "port-definition"})
        message = "configured benchmark split"
    else:
        field = "model_calls" if damage == "model" else "recovery_attempts"
        record = record.model_copy(
            update={"cost": record.cost.model_copy(update={field: 3})}
        )
        message = "exceeds the configured budget"
    with pytest.raises(ValueError, match=message):
        validate_run_record(record, config, pilot.dataset)


def test_run_record_requires_status_appropriate_data(pilot):
    config = _configuration(pilot)
    record = _measured(config)
    assert validate_run_record(record, config, pilot.dataset) == record
    failed = record.model_copy(
        update={
            "status": RunStatus.FAILED,
            "answer_id": None,
            "reason": "Synthetic timeout.",
        }
    )
    assert validate_run_record(failed, config, pilot.dataset).cost == record.cost
    not_run = failed.model_copy(update={"status": RunStatus.NOT_RUN, "cost": None})
    assert validate_run_record(not_run, config, pilot.dataset).cost is None
    for change, message in (
        ({"cost": None}, "successful run requires"),
        ({"status": RunStatus.UNAVAILABLE}, "requires a reason and no answer"),
        (
            {
                "status": RunStatus.NOT_RUN,
                "answer_id": None,
                "reason": "Not scheduled.",
            },
            "unexecuted run cannot",
        ),
    ):
        with pytest.raises(ValidationError, match=message):
            validate_run_record(record.model_copy(update=change), config, pilot.dataset)


def _billing_review_run(pilot, *, revision):
    case = _case(pilot, "billing-smoke")
    labels = _labels(pilot, case.case_id)
    guard, execution = labels.expectations
    (guard_span,) = guard.evidence_alternatives[0]
    location = guard_span if revision else guard.obligation.anchor
    citation = SourceEvidence(evidence_id=evidence_id_for(location), location=location)
    answer = GeneratedAnswer(
        query_id=case.query.query_id,
        answer_id=UUID(int=41 if revision else 31),
        claims=[
            AnswerClaim(
                text=guard.acceptable_claims[0], evidence_ids=[citation.evidence_id]
            ),
            *([AnswerClaim(text=execution.uncertainty)] if revision else []),
        ],
    )
    review = benchmark_review_manifest(
        pilot.dataset,
        case.case_id,
        answer,
        manifest_id=UUID(int=42 if revision else 32),
    )
    assert pilot.dataset.dataset_fingerprint in review.reviewer_reference
    source_file = pilot.files[location.file_id]
    source_inputs = {
        "case_id": case.case_id,
        "query": case.query,
        "answer": answer,
        "review_manifest": review,
        "evidence": {citation.evidence_id: citation},
        "files": {source_file.file_id: source_file},
        "source_texts": {source_file.file_id: pilot.source_texts[source_file.file_id]},
    }
    csr = CaseSubmission(
        **source_inputs,
        claim_assessments=(
            ClaimAssessment(
                binding=review.binding,
                claim_index=0,
                verdict=ClaimVerdict.SUPPORTED
                if revision
                else ClaimVerdict.UNSUPPORTED,
                rationale="Synthetic reviewer checked the cited guard span.",
            ),
        ),
    )
    orr = CaseSubmission(
        **source_inputs,
        obligation_assessments=(
            ObligationAssessment(
                binding=review.binding,
                obligation_id=guard.obligation.obligation_id,
                verdict=ObligationVerdict.SATISFIED
                if revision
                else ObligationVerdict.MISSING,
                rationale="Only the revised span establishes both guards.",
            ),
            ObligationAssessment(
                binding=review.binding,
                obligation_id=execution.obligation.obligation_id,
                verdict=ObligationVerdict.MISSING
                if revision
                else ObligationVerdict.OMITTED,
                rationale=execution.uncertainty,
            ),
        ),
    )
    batch = {
        "benchmark_id": pilot.dataset.manifest.benchmark_id,
        "system_id": "revised-fixture" if revision else "draft-fixture",
        "run_id": "revision" if revision else "draft",
        "protocol": review.protocol,
        "protocol_version": review.protocol_version,
        "label_set_id": review.label_set_id,
        "label_set_version": review.label_set_version,
        "cases": (ExpectedCase(case_id=case.case_id, review_manifest=review),),
    }
    return EvaluationRunInput(
        measurement_kind=MeasurementKind.SYNTHETIC_FIXTURE,
        csr_manifest=AggregationManifest(
            metric=MetricKind.CITATION_SUPPORT_RATE, **batch
        ),
        orr_manifest=AggregationManifest(
            metric=MetricKind.OBLIGATION_RESOLUTION_RATE, **batch
        ),
        csr_submissions=(csr,),
        orr_submissions=(orr,),
    )


def test_synthetic_billing_uses_existing_k6_validated_reporting(pilot):
    draft = _billing_review_run(pilot, revision=False)
    revised = _billing_review_run(pilot, revision=True)
    report = compare_evaluation_runs(draft, revised)
    assert (report.baseline.csr.passed, report.baseline.orr.passed) == (0, 0)
    assert (report.candidate.csr.passed, report.candidate.csr.total) == (1, 1)
    assert (report.candidate.orr.passed, report.candidate.orr.total) == (1, 2)
    assert report.orr.micro_percentage_points == 50
    assert (
        report.candidate.orr.cases[0].audit.obligation_assessments[1].verdict
        is ObligationVerdict.MISSING
    )
    assert (
        validate_evaluation_comparison_json(
            evaluation_report_json(report), draft, revised
        )
        == report
    )


def test_review_manifest_rejects_unknown_case_or_wrong_answer_query(pilot):
    answer = GeneratedAnswer(
        query_id=UUID(int=70),
        answer_id=UUID(int=71),
        claims=[AnswerClaim(text="Unknown.")],
    )
    with pytest.raises(ValueError, match="unknown benchmark case"):
        benchmark_review_manifest(
            pilot.dataset, "no-case", answer, manifest_id=UUID(int=72)
        )
    with pytest.raises(ValueError, match="another benchmark query"):
        benchmark_review_manifest(
            pilot.dataset, "billing-smoke", answer, manifest_id=UUID(int=72)
        )
