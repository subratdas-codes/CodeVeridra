from dataclasses import replace
from itertools import count

import pytest

from src.eere.guards import GuardProposition
from src.eere.obligations import generate_obligations
from src.eere.recovery import FollowGraphBatch, SearchChunksBatch
from src.eere.review import Link, ReviewedSlot
from src.eere.verification import Proposition
from src.evaluation.benchmark import (
    BenchmarkSplit,
    ComponentPin,
    ExperimentConfig,
    ObligationExpectation,
    QuestionCategory,
    RagArm,
    RunStatus,
    synthetic_pilot,
    validate_benchmark,
)
from src.evaluation.experiments import (
    Disposition,
    DraftReply,
    FixtureCorpus,
    IndependentReview,
    InitialFixture,
    RecoveryFixture,
    RunnerLimits,
    Stage,
    build_offline_evaluation,
    review_manifest_for_trial,
    run_offline_experiment,
)
from src.evaluation.metrics import (
    ClaimAssessment,
    ClaimVerdict,
    MeasurementKind,
    ObligationAssessment,
    ObligationVerdict,
    evaluation_report_json,
    validate_evaluation_report_json,
)
from src.schemas.code import CodeSymbol, ExecutionCondition, symbol_id_for
from src.schemas.evidence import evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer
from src.schemas.graph import GraphNode, GraphRelationship, Resolution
from src.schemas.repository import SourceLocation

CLAIM = "Both ready and approved must hold."


@pytest.fixture
def billing():
    pilot = synthetic_pilot()
    case = pilot.dataset.manifest.cases[0]
    revision = case.query.revision
    file_id = revision.file_id_for("billing.py")
    file = pilot.files[file_id]

    def span(start, end):
        return SourceLocation(file_id=file_id, start_line=start, end_line=end)

    def symbol(name, start, end):
        location = span(start, end)
        return CodeSymbol(
            symbol_id=symbol_id_for(location, "function", name),
            qualified_name=name,
            kind="function",
            location=location,
        )

    owner, target = symbol("charge", 1, 4), symbol("send", 6, 7)
    guards = (
        ExecutionCondition(expression="ready", location=span(2, 2), branch="if_true"),
        ExecutionCondition(
            expression="approved", location=span(3, 3), branch="if_true"
        ),
    )
    call = GraphRelationship(
        source_id=owner.symbol_id,
        kind="calls",
        site=span(4, 4),
        target_text="send",
        resolution="resolved",
        target_id=target.symbol_id,
        conditions=list(guards),
    )
    corpus = FixtureCorpus(
        revision=revision,
        files={file_id: file},
        source_texts={file_id: pilot.source_texts[file_id]},
        symbols={owner.symbol_id: owner, target.symbol_id: target},
        nodes={
            file_id: GraphNode(node_id=file_id, kind="file"),
            owner.symbol_id: GraphNode(node_id=owner.symbol_id, kind="symbol"),
            target.symbol_id: GraphNode(node_id=target.symbol_id, kind="symbol"),
        },
        relationships=(call,),
    )
    events = []

    def retrieve(request):
        events.append(("retrieve", request))
        return (span(4, 4),)

    def generate(request):
        events.append(("generate", request))
        assert set(request.model_dump()) == {
            "query",
            "context",
            "answer_id",
            "decoding_profile",
            "seed",
            "max_output_tokens",
        }
        (item,) = request.context
        obligation = generate_obligations(request.query, files=corpus.files)[0]
        guard = GuardProposition(
            answer_id=request.answer_id,
            claim_index=0,
            obligation_id=obligation.obligation_id,
            fragment=CLAIM,
            owner_id=owner.symbol_id,
            site=call.site,
            call_spelling="send",
            conditions=guards,
        )
        slot = ReviewedSlot(
            query_id=request.query.query_id,
            revision=request.query.revision,
            answer_id=request.answer_id,
            claim_index=0,
            ordinal=0,
            start=0,
            end=len(CLAIM),
            fragment=CLAIM,
            links=(Link(obligation_id=obligation.obligation_id, candidates=(guard,)),),
        )
        return DraftReply(
            answer=GeneratedAnswer(
                answer_id=request.answer_id,
                query_id=request.query.query_id,
                claims=[
                    AnswerClaim(text=CLAIM, evidence_ids=[item.evidence.evidence_id])
                ],
            ),
            slots=(slot,),
            input_tokens=len(request.query.text.split()) + len(item.text.split()),
            output_tokens=len(CLAIM.split()),
        )

    def read(request):
        events.append(("read", request))
        return request.span.text

    def follow(plan):
        events.append(("follow", plan))
        return FollowGraphBatch(plan.scope, ())

    def search(plan):
        events.append(("search", plan))
        return SearchChunksBatch(plan.scope, plan.request, (), {})

    return {
        "pilot": pilot,
        "corpora": {revision: corpus},
        "initial": InitialFixture("initial-v1", retrieve, generate),
        "recovery": RecoveryFixture("read-v1", read, follow, search),
        "events": events,
        "span": span,
    }


def _config(billing, arm, **updates):
    pins = [ComponentPin(component="offline-initial", version="initial-v1")]
    if arm is RagArm.GUARDED_EERE:
        pins.append(ComponentPin(component="offline-recovery", version="read-v1"))
    values = {
        "arm": arm,
        "split": BenchmarkSplit.SMOKE,
        "dataset_fingerprint": billing["pilot"].dataset.dataset_fingerprint,
        "measurement_kind": MeasurementKind.SYNTHETIC_FIXTURE,
        "components": tuple(pins),
        "decoding_profile": "fixture",
        "top_k": 2,
        "context_token_limit": 32,
        "max_graph_hops": 0 if arm in (RagArm.VECTOR, RagArm.HYBRID) else 1,
        "max_model_calls": 1,
        "max_recovery_attempts": int(arm is RagArm.GUARDED_EERE),
    }
    return ExperimentConfig(**(values | updates))


def _run(billing, arms=(RagArm.GUARDED, RagArm.GUARDED_EERE), **updates):
    options = {
        "configs": [_config(billing, arm) for arm in arms],
        "corpora": billing["corpora"],
        "initial_fixtures": {
            arm: billing["initial"] for arm in RagArm if arm is not RagArm.GUARDED_EERE
        },
        "recovery_fixture": billing["recovery"],
        "limits": RunnerLimits(
            max_retrieval_calls=3,
            max_model_tokens=64,
            max_output_tokens=16,
            max_proposals=3,
            max_attempts_per_obligation=2,
        ),
        "clock": count(100, 5).__next__,
    }
    return run_offline_experiment(billing["pilot"].dataset, **(options | updates))


def test_all_arms_canonical_and_shared_prefix_is_charged_only_once(billing):
    result = _run(billing, tuple(reversed(tuple(RagArm))))
    assert tuple(trial.arm for trial in result.outcomes) == tuple(RagArm)
    assert all(trial.awaiting_review for trial in result.outcomes)
    assert all(trial.record.status is RunStatus.SUCCEEDED for trial in result.outcomes)
    requests = [value for stage, value in billing["events"] if stage == "retrieve"]
    assert [
        (item.lexical_fusion, item.graph_hops, item.include_guards) for item in requests
    ] == [(False, 0, False), (True, 0, False), (True, 1, False), (True, 1, True)]
    assert all(
        set(item.model_dump())
        == {"query", "top_k", "lexical_fusion", "graph_hops", "include_guards"}
        for item in requests
    )
    assert [stage for stage, _ in billing["events"]].count("generate") == 4
    assert [stage for stage, _ in billing["events"]].count("read") == 1
    b4, b5 = result.outcomes[-2:]
    assert b4.initial == b4.final == b5.initial
    assert b4.final is not b5.initial
    assert b4.initial.fingerprint == b5.initial.fingerprint
    assert b4.final.answer.answer_id != b5.final.answer.answer_id
    assert b4.final.answer.claims[0].evidence_ids == [
        evidence_id_for(billing["span"](4, 4))
    ]
    assert (
        evidence_id_for(billing["span"](2, 4)) in b5.final.answer.claims[0].evidence_ids
    )
    assert b5.physical == b5.incremental
    assert [item.stage for item in b5.physical.receipts] == [Stage.RECOVER_READ]
    assert b5.logical.receipts == b4.physical.receipts + b5.incremental.receipts
    assert b4.record.cost.latency_ns == 10 and b5.record.cost.latency_ns == 15
    assert b5.record.cost.retrieval_calls == 2 and b5.record.cost.recovery_attempts == 1
    assert b5.logical.model_tokens == b4.logical.model_tokens
    assert b5.incremental.model_tokens is None
    assert result == _run(billing, tuple(RagArm))


def test_unavailable_prefix_recovery_or_corpus_has_no_measurements(billing):
    unavailable = _run(billing, initial_fixtures={})
    assert all(
        item.disposition is Disposition.UNAVAILABLE for item in unavailable.outcomes
    )
    assert all(
        item.record.cost is None and not item.physical.receipts
        for item in unavailable.outcomes
    )
    assert billing["events"] == []
    assert _run(billing, corpora={}).outcomes[0].record.status is RunStatus.UNAVAILABLE
    no_recovery = _run(billing, recovery_fixture=None)
    assert no_recovery.outcomes[1].disposition is Disposition.UNAVAILABLE
    assert no_recovery.outcomes[1].record.cost is None
    assert (
        _run(billing, (RagArm.GUARDED_EERE,)).outcomes[0].disposition
        is Disposition.UNAVAILABLE
    )


@pytest.mark.parametrize(
    "damage", ["duplicate", "split", "dataset", "prefix", "no_configs"]
)
def test_runner_preflight_rejects_invalid_configurations(billing, damage):
    a, b = [_config(billing, arm) for arm in (RagArm.GUARDED, RagArm.GUARDED_EERE)]
    options = {
        "duplicate": ([a, a], "duplicate offline arm"),
        "split": (
            [a, b.model_copy(update={"split": BenchmarkSplit.DEVELOPMENT})],
            "common benchmark split",
        ),
        "dataset": (
            [a.model_copy(update={"dataset_fingerprint": "0" * 64})],
            "synthetic fixture dataset",
        ),
        "prefix": (
            [a, b.model_copy(update={"seed": 123})],
            "same initial configuration",
        ),
        "no_configs": ([], "common benchmark split"),
    }
    configs, reason = options[damage]
    with pytest.raises(ValueError, match=reason):
        _run(billing, configs=configs)
    assert billing["events"] == []


@pytest.mark.parametrize(
    ("changes", "config_changes", "status", "calls"),
    [
        ({"max_retrieval_calls": 0}, {}, Disposition.SKIPPED, []),
        ({"max_model_tokens": 0}, {}, Disposition.INCOMPLETE, ["retrieve"]),
        ({"max_output_tokens": 0}, {}, Disposition.INCOMPLETE, ["retrieve"]),
        ({}, {"context_token_limit": 1}, Disposition.FAILED, ["retrieve", "generate"]),
    ],
)
def test_budget_gate_runs_before_caller_code(
    billing, changes, config_changes, status, calls
):
    limits = RunnerLimits(
        max_retrieval_calls=3,
        max_model_tokens=64,
        max_output_tokens=16,
        max_proposals=3,
        max_attempts_per_obligation=2,
    )
    if config_changes:
        initial = replace(
            billing["initial"],
            generate=lambda request: (_ for _ in ()).throw(ValueError()),
        )
        # A two-token span makes this a context rejection before generation.
        initial = replace(initial, retrieve=lambda request: (billing["span"](2, 3),))
        trial = _run(
            billing,
            configs=[_config(billing, RagArm.VECTOR, **config_changes)],
            initial_fixtures={RagArm.VECTOR: initial},
        ).outcomes[0]
        assert trial.disposition is Disposition.INCOMPLETE
        assert trial.physical.model_calls == 0
        return
    trial = _run(
        billing, (RagArm.VECTOR,), limits=limits.model_copy(update=changes)
    ).outcomes[0]
    assert trial.disposition is status
    assert [stage for stage, _ in billing["events"]] == calls
    assert trial.final is None
    assert trial.physical.model_calls == 0


@pytest.mark.parametrize(
    "damage",
    ["reply", "query", "citation", "tokens", "failure", "output_limit"],
)
def test_failed_model_call_is_counted_and_unknown_usage_retained(billing, damage):
    original = billing["initial"]

    def generate(request):
        reply = original.generate(request)
        if damage == "failure":
            raise RuntimeError("private fixture payload")
        if damage == "tokens":
            return reply.model_copy(update={"input_tokens": 1000})
        if damage == "output_limit":
            return reply.model_copy(
                update={
                    "answer": reply.answer.model_copy(
                        update={"claims": [AnswerClaim(text="many " * 35)]}
                    )
                }
            )
        if damage == "citation":
            return reply.model_copy(
                update={
                    "answer": reply.answer.model_copy(
                        update={
                            "claims": [
                                AnswerClaim(
                                    text=CLAIM,
                                    evidence_ids=[
                                        evidence_id_for(billing["span"](2, 4))
                                    ],
                                )
                            ]
                        }
                    )
                }
            )
        if damage == "query":
            return reply.model_copy(
                update={
                    "answer": reply.answer.model_copy(
                        update={"query_id": reply.answer.answer_id}
                    )
                }
            )
        if damage == "reply":
            return reply.model_copy(
                update={
                    "answer": reply.answer.model_copy(
                        update={"answer_id": reply.answer.query_id}
                    )
                }
            )
        return reply

    options = {
        "initial_fixtures": {RagArm.VECTOR: replace(original, generate=generate)}
    }
    trial = _run(billing, (RagArm.VECTOR,), **options).outcomes[0]
    assert trial.disposition is Disposition.FAILED and trial.record.answer_id is None
    assert trial.physical.model_calls == 1
    assert trial.physical.model_tokens is None
    assert not trial.physical.receipts[-1].accepted
    assert "private fixture payload" not in trial.record.reason
    assert trial.record.cost.model_calls == 1


def test_bad_clock_keeps_executed_calls_and_the_answer_without_inventing_latency(
    billing,
):
    times = iter([0, 1, 2, 1])
    trial = _run(billing, (RagArm.VECTOR,), clock=times.__next__).outcomes[0]
    assert trial.disposition is Disposition.INCOMPLETE
    assert trial.final is not None and trial.record.answer_id is None
    assert trial.physical.model_calls == 1 and trial.physical.model_tokens > 0
    assert trial.physical.receipts[-1].accepted
    assert trial.physical.receipts[-1].latency_ns is None
    assert trial.record.cost is None


def test_missing_fixture_token_usage_is_not_zero(billing):
    original = billing["initial"]

    def generate(request):
        reply = original.generate(request)
        return reply.model_copy(update={"output_tokens": None})

    result = _run(
        billing,
        (RagArm.VECTOR,),
        initial_fixtures={RagArm.VECTOR: replace(original, generate=generate)},
    ).outcomes[0]
    assert result.awaiting_review
    assert result.physical.receipts[-1].input_tokens > 0
    assert result.physical.receipts[-1].output_tokens is None
    assert result.physical.model_tokens is None


@pytest.mark.parametrize(
    "damage", ["unknown", "duplicate", "too_many", "empty", "failure"]
)
def test_retrieval_does_not_produce_unpinned_context(billing, damage):
    span = billing["span"]
    other = span(1, 1).model_copy(update={"file_id": "f" * 32})

    def retrieve(request):
        if damage == "failure":
            raise RuntimeError("private fixture failure")
        return {
            "unknown": (other,),
            "duplicate": (span(1, 1), span(1, 1)),
            "too_many": (span(1, 1), span(2, 2), span(3, 3)),
            "empty": (),
        }[damage]

    trial = _run(
        billing,
        (RagArm.VECTOR,),
        initial_fixtures={
            RagArm.VECTOR: replace(billing["initial"], retrieve=retrieve)
        },
    ).outcomes[0]
    assert trial.disposition is (
        Disposition.INCOMPLETE if damage == "empty" else Disposition.FAILED
    )
    assert trial.physical.retrieval_calls == 1 and trial.physical.model_calls == 0


@pytest.mark.parametrize("kind", ["retrieval", "proposals", "attempts"])
def test_k5_limits_block_recovery_before_a_fixture_callback(billing, kind):
    limits = RunnerLimits(
        max_retrieval_calls=1 if kind == "retrieval" else 3,
        max_model_tokens=64,
        max_output_tokens=16,
        max_proposals=0 if kind == "proposals" else 3,
        max_attempts_per_obligation=0 if kind == "attempts" else 2,
    )
    b4, b5 = _run(billing, limits=limits).outcomes
    assert b4.awaiting_review and b5.disposition is Disposition.INCOMPLETE
    assert b5.initial == b4.final == b5.final
    assert b5.recovery_stop is not None
    assert b5.incremental.receipts == ()
    assert b5.logical.recovery_attempts == 0
    assert [stage for stage, _ in billing["events"]] == ["retrieve", "generate"]


@pytest.mark.parametrize("failure", ["wrong_text", "exception"])
def test_failed_recovery_invocation_keeps_b4_and_records_cost(billing, failure):
    def read(request):
        billing["events"].append(("read", request))
        if failure == "exception":
            raise OSError("private fixture path")
        return "not the pinned source"

    b4, b5 = _run(
        billing, recovery_fixture=replace(billing["recovery"], read=read)
    ).outcomes
    assert b4.awaiting_review and b5.disposition is Disposition.FAILED
    assert b5.initial == b5.final == b4.final
    assert [item.stage for item in b5.incremental.receipts] == [Stage.RECOVER_READ]
    assert not b5.incremental.receipts[0].accepted
    assert b5.record.cost.recovery_attempts == 1
    assert "private fixture path" not in b5.record.reason


def test_failed_b4_skips_b5_without_retrying_initial_generation(billing):
    def fail(request):
        billing["events"].append(("generate", request))
        raise RuntimeError("bad fixture")

    result = _run(
        billing,
        initial_fixtures={RagArm.GUARDED: replace(billing["initial"], generate=fail)},
    )
    b4, b5 = result.outcomes
    assert (
        b4.disposition is Disposition.FAILED and b5.disposition is Disposition.SKIPPED
    )
    assert b5.record.cost is None
    assert [stage for stage, _ in billing["events"]] == ["retrieve", "generate"]


def _independent(benchmark, trial, *, revised):
    manifest = review_manifest_for_trial(benchmark, trial)
    guard, runtime = manifest.obligations
    return IndependentReview(
        case_id=trial.record.case_id,
        claims=(
            ClaimAssessment(
                binding=manifest.binding,
                claim_index=0,
                verdict=ClaimVerdict.SUPPORTED if revised else ClaimVerdict.UNSUPPORTED,
                rationale="Independent synthetic guard review.",
            ),
        ),
        obligations=(
            ObligationAssessment(
                binding=manifest.binding,
                obligation_id=guard.obligation_id,
                verdict=ObligationVerdict.SATISFIED
                if revised
                else ObligationVerdict.MISSING,
                rationale="Reviewed required guards.",
            ),
            ObligationAssessment(
                binding=manifest.binding,
                obligation_id=runtime.obligation_id,
                verdict=ObligationVerdict.MISSING,
                rationale="No genuine execution record.",
            ),
        ),
    )


def test_independent_k6_replay_keeps_unreviewed_distinct_from_execution(billing):
    experiment = _run(billing)
    dataset = billing["pilot"].dataset
    corpora = billing["corpora"]
    baseline, revised = experiment.outcomes
    unreviewed = build_offline_evaluation(
        dataset, experiment, RagArm.GUARDED, corpora=corpora
    )
    assert unreviewed.unreviewed_cases == ("billing-smoke",)
    assert unreviewed.report.csr.micro_rate is None
    left, right = (
        build_offline_evaluation(
            dataset,
            experiment,
            trial.arm,
            corpora=corpora,
            reviews=[_independent(dataset, trial, revised=trial == revised)],
        )
        for trial in (baseline, revised)
    )
    assert left.unreviewed_cases == right.unreviewed_cases == ()
    assert (left.report.csr.passed, left.report.csr.total) == (0, 1)
    assert (left.report.orr.passed, left.report.orr.total) == (0, 2)
    assert (right.report.csr.passed, right.report.csr.total) == (1, 1)
    assert (right.report.orr.passed, right.report.orr.total) == (1, 2)
    assert (
        validate_evaluation_report_json(
            evaluation_report_json(right.report), right.inputs
        )
        == right.report
    )
    stale = _independent(dataset, baseline, revised=False)
    with pytest.raises(ValueError, match="assessment binding"):
        build_offline_evaluation(
            dataset, experiment, revised.arm, corpora=corpora, reviews=[stale]
        )


def test_missing_answer_does_not_create_k6_manifest_or_fake_review(billing):
    dataset = billing["pilot"].dataset
    experiment = _run(billing, recovery_fixture=None)
    b4, b5 = experiment.outcomes
    missing = build_offline_evaluation(
        dataset, experiment, b5.arm, corpora=billing["corpora"]
    )
    assert missing.missing_answer_cases == ("billing-smoke",)
    assert missing.inputs is missing.report is None
    with pytest.raises(ValueError, match="no completed answer"):
        review_manifest_for_trial(dataset, b5)
    with pytest.raises(ValueError, match="ineligible independent review"):
        build_offline_evaluation(
            dataset,
            experiment,
            b5.arm,
            corpora=billing["corpora"],
            reviews=[_independent(dataset, b4, revised=False)],
        )


def test_search_fallback_is_accounted_within_remaining_budget(billing):
    def fail_read(request):
        billing["events"].append(("read", request))
        raise OSError("fixture read failed")

    b4, b5 = _run(
        billing,
        configs=[
            _config(billing, RagArm.GUARDED),
            _config(billing, RagArm.GUARDED_EERE, max_recovery_attempts=2),
        ],
        recovery_fixture=replace(billing["recovery"], read=fail_read),
    ).outcomes
    assert [stage for stage, _ in billing["events"]] == [
        "retrieve",
        "generate",
        "read",
        "search",
    ]
    assert [item.stage for item in b5.incremental.receipts] == [
        Stage.RECOVER_READ,
        Stage.RECOVER_SEARCH,
    ]
    assert b5.incremental.recovery_attempts == 2
    assert b5.logical.retrieval_calls == 3
    assert b5.final == b4.final
    assert b5.disposition is Disposition.FAILED


def test_gold_changes_run_identity_without_reaching_fixture_inputs(billing):
    original = _run(billing, (RagArm.VECTOR,))
    events = tuple(billing["events"])
    billing["events"].clear()
    pilot = billing["pilot"]
    labels = list(pilot.dataset.labels)
    labels[0] = labels[0].model_copy(update={"reviewer_reference": "Another reviewer"})
    updated = validate_benchmark(pilot.dataset.manifest, labels, files=pilot.files)
    assert updated.dataset_fingerprint != original.dataset_fingerprint
    billing["pilot"] = pilot.model_copy(update={"dataset": updated})
    replay = _run(billing, (RagArm.VECTOR,))
    assert tuple(billing["events"]) == events
    assert replay.outcomes[0].record.run_id != original.outcomes[0].record.run_id
    assert replay.outcomes[0].final == original.outcomes[0].final


def test_multiple_cases_keep_manifest_order_and_do_not_score_a_shortened_population(
    billing,
):
    pilot = billing["pilot"]
    selected = tuple(
        case
        for case in pilot.dataset.manifest.cases
        if case.split is BenchmarkSplit.DEVELOPMENT
    )
    first, second = selected
    files = {
        key: file
        for key, file in pilot.files.items()
        if file.revision == first.query.revision
    }
    source_texts = {key: pilot.source_texts[key] for key in files}
    location = SourceLocation(file_id=next(iter(files)), start_line=1, end_line=1)
    corpora = {
        first.query.revision: FixtureCorpus(
            revision=first.query.revision, files=files, source_texts=source_texts
        )
    }

    def retrieve(request):
        billing["events"].append(("retrieve", request))
        if request.query == first.query:
            raise ValueError("one fixture case failed")
        return (location,)

    def generate(request):
        return DraftReply(
            answer=GeneratedAnswer(
                answer_id=request.answer_id,
                query_id=request.query.query_id,
                claims=[
                    AnswerClaim(
                        text="The source defines normalize_port.",
                        evidence_ids=[evidence_id_for(location)],
                    )
                ],
            )
        )

    fixture = InitialFixture("initial-v1", retrieve, generate)
    experiment = _run(
        billing,
        configs=[
            _config(billing, arm, split=BenchmarkSplit.DEVELOPMENT)
            for arm in (RagArm.HYBRID, RagArm.VECTOR)
        ],
        corpora=corpora,
        initial_fixtures={RagArm.VECTOR: fixture, RagArm.HYBRID: fixture},
    )
    assert [(trial.record.case_id, trial.arm) for trial in experiment.outcomes] == [
        (case.case_id, arm)
        for case in selected
        for arm in (RagArm.VECTOR, RagArm.HYBRID)
    ]
    result = build_offline_evaluation(
        pilot.dataset, experiment, RagArm.VECTOR, corpora=corpora
    )
    assert result.missing_answer_cases == (first.case_id,)
    assert result.unreviewed_cases == (second.case_id,)
    assert result.report is result.inputs is None


def test_offline_review_rejects_trial_transplanted_to_different_limits(billing):
    trial = _run(billing, (RagArm.VECTOR,))
    limits = trial.limits.model_copy(
        update={"max_proposals": trial.limits.max_proposals + 1}
    )
    changed = trial.model_copy(update={"limits": limits})
    with pytest.raises(ValueError, match="recorded limits"):
        build_offline_evaluation(
            billing["pilot"].dataset, changed, RagArm.VECTOR, corpora=billing["corpora"]
        )


@pytest.mark.parametrize("malformed", [False, True])
def test_k5_graph_callback_uses_the_pinned_occurrence_and_records_failure(
    billing, malformed
):
    pilot = billing["pilot"]
    original = pilot.dataset.manifest.cases[0]
    query = original.query.model_copy(
        update={"text": "Which function does charge call?"}
    )
    case = original.model_copy(
        update={"query": query, "category": QuestionCategory.CROSS_FILE}
    )
    manifest = pilot.dataset.manifest.model_copy(
        update={"cases": (case, *pilot.dataset.manifest.cases[1:])}
    )
    corpus = billing["corpora"][query.revision]
    (resolved,) = corpus.relationships
    citation = billing["span"](4, 4)
    (obligation,) = generate_obligations(query, files=corpus.files)
    original_labels = pilot.dataset.labels[0]
    label = original_labels.model_copy(
        update={
            "case_fingerprint": case.fingerprint,
            "expectations": (
                ObligationExpectation(
                    obligation=obligation,
                    acceptable_claims=("charge calls send.",),
                    evidence_alternatives=((citation,),),
                ),
            ),
        }
    )
    updated = validate_benchmark(
        manifest, (label, *pilot.dataset.labels[1:]), files=pilot.files
    )
    billing["pilot"] = pilot.model_copy(update={"dataset": updated})
    unresolved = resolved.model_copy(
        update={"resolution": Resolution.UNRESOLVED, "target_id": None}
    )
    billing["corpora"] = {
        query.revision: corpus.model_copy(update={"relationships": (unresolved,)})
    }

    def generate(request):
        fragment = "charge calls send."
        declaration = Proposition(
            request.answer_id,
            0,
            obligation.obligation_id,
            fragment,
            resolved.source_id,
            citation,
            resolved.target_id,
            "send",
            "send",
        )
        slot = ReviewedSlot(
            query_id=query.query_id,
            revision=query.revision,
            answer_id=request.answer_id,
            claim_index=0,
            ordinal=0,
            start=0,
            end=len(fragment),
            fragment=fragment,
            links=(
                Link(obligation_id=obligation.obligation_id, candidates=(declaration,)),
            ),
        )
        answer = GeneratedAnswer(
            answer_id=request.answer_id,
            query_id=query.query_id,
            claims=[
                AnswerClaim(text=fragment, evidence_ids=[evidence_id_for(citation)])
            ],
        )
        return DraftReply(answer=answer, slots=(slot,))

    def follow(plan):
        billing["events"].append(("follow", plan))
        assert plan.scope.revision == query.revision
        assert plan.site == citation
        scope = (
            plan.scope.model_copy(update={"answer_id": query.query_id})
            if malformed
            else plan.scope
        )
        return FollowGraphBatch(scope, (resolved,))

    graph_fixtures = {
        "initial_fixtures": {
            RagArm.GUARDED: replace(billing["initial"], generate=generate)
        },
        "recovery_fixture": replace(billing["recovery"], follow=follow),
    }
    b4, b5 = _run(billing, **graph_fixtures).outcomes
    assert b4.awaiting_review and b5.final == b4.final
    assert [item.stage for item in b5.incremental.receipts] == [Stage.RECOVER_GRAPH]
    assert b5.logical.retrieval_calls == 2 and b5.logical.recovery_attempts == 1
    assert b5.disposition is (
        Disposition.FAILED if malformed else Disposition.SUCCEEDED
    )
    trace = tuple(billing["events"])
    billing["events"].clear()
    relabeled = validate_benchmark(
        manifest,
        (
            label.model_copy(update={"reviewer_reference": "Review amended"}),
            *pilot.dataset.labels[1:],
        ),
        files=pilot.files,
    )
    billing["pilot"] = pilot.model_copy(update={"dataset": relabeled})
    _, replay = _run(billing, **graph_fixtures).outcomes
    assert tuple(billing["events"]) == trace
    assert replay.record.run_id != b5.record.run_id
    assert replay.final == b5.final and replay.physical == b5.physical


def test_initial_answer_version_binds_public_context(billing):
    first = _run(billing, (RagArm.VECTOR,)).outcomes[0]
    altered = replace(billing["initial"], retrieve=lambda _: (billing["span"](2, 4),))
    second = _run(
        billing, (RagArm.VECTOR,), initial_fixtures={RagArm.VECTOR: altered}
    ).outcomes[0]
    assert first.record.run_id == second.record.run_id
    assert first.final.answer.query_id == second.final.answer.query_id
    assert first.final.answer.answer_id != second.final.answer.answer_id
    assert first.final.fingerprint != second.final.fingerprint


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("cost", "receipt ledger"),
        ("phase", "receipt ledger"),
        ("draft_text", "initial answer"),
        ("b5_prefix", "B4 prefix"),
        ("b5_claim", "answer lineage"),
        ("b5_citations", "answer lineage"),
    ],
)
def test_audit_rejects_inconsistent_evaluation_handoffs(billing, damage, reason):
    experiment = _run(billing)
    baseline, recovered = experiment.outcomes
    arm = baseline.arm if damage in {"cost", "phase", "draft_text"} else recovered.arm
    trial = baseline if arm is baseline.arm else recovered
    if damage == "cost":
        cost = trial.record.cost.model_copy(update={"latency_ns": 0})
        trial = trial.model_copy(
            update={"record": trial.record.model_copy(update={"cost": cost})}
        )
    elif damage == "phase":
        receipts = tuple(reversed(trial.physical.receipts))
        ledger = trial.physical.model_copy(update={"receipts": receipts})
        trial = trial.model_copy(update={"physical": ledger, "logical": ledger})
    elif damage == "b5_prefix":
        initial = trial.initial.model_copy(
            update={
                "answer": trial.initial.answer.model_copy(
                    update={"answer_id": trial.final.answer.answer_id}
                ),
            }
        )
        trial = trial.model_copy(update={"initial": initial})
    else:
        (claim,) = trial.final.answer.claims
        if damage == "b5_citations":
            claim = claim.model_copy(update={"evidence_ids": claim.evidence_ids[1:]})
        else:
            claim = claim.model_copy(update={"text": "An unrelated replacement claim."})
        artifact = trial.final.model_copy(
            update={
                "answer": trial.final.answer.model_copy(update={"claims": [claim]}),
            }
        )
        trial = trial.model_copy(update={"final": artifact})
    outcomes = (trial, recovered) if arm is baseline.arm else (baseline, trial)
    corrupted = experiment.model_copy(update={"outcomes": outcomes})
    with pytest.raises(ValueError, match=reason):
        build_offline_evaluation(
            billing["pilot"].dataset, corrupted, arm, corpora=billing["corpora"]
        )


def test_audit_noop_recovery_keeps_a_detached_initial_snapshot(billing):
    settings = RunnerLimits(
        max_retrieval_calls=1,
        max_model_tokens=64,
        max_output_tokens=16,
        max_proposals=3,
        max_attempts_per_obligation=2,
    )
    baseline, recovered = _run(billing, limits=settings).outcomes
    assert recovered.initial == recovered.final == baseline.final
    recovered.final.answer.claims[0].evidence_ids.clear()
    assert recovered.initial == baseline.final
    assert baseline.final.answer.claims[0].evidence_ids == [
        evidence_id_for(billing["span"](4, 4))
    ]


@pytest.mark.parametrize("read_failed", [False, True])
def test_audit_reviewer_labels_do_not_change_any_public_billing_requests(
    billing, read_failed
):
    pilot = billing["pilot"]
    labels = list(pilot.dataset.labels)
    label = labels[0]
    first, runtime = label.expectations
    changed = first.model_copy(
        update={"acceptable_claims": ("A different gold interpretation.",)}
    )
    labels[0] = label.model_copy(
        update={
            "reviewer_reference": "Independent reviewer v2",
            "expectations": (changed, runtime),
        }
    )
    revised_dataset = validate_benchmark(
        pilot.dataset.manifest, labels, files=pilot.files
    )
    assert revised_dataset.dataset_fingerprint != pilot.dataset.dataset_fingerprint

    def read(request):
        billing["events"].append(("read", request))
        if read_failed:
            raise OSError("offline fixture read failed")
        return request.span.text

    def run():
        fixture = replace(billing["recovery"], read=read)
        configs = [
            _config(
                billing,
                arm,
                seed=67,
                max_recovery_attempts=2 if arm is RagArm.GUARDED_EERE else 0,
            )
            for arm in RagArm
        ]
        return _run(billing, configs=configs, recovery_fixture=fixture)

    original = run()
    public_trace = tuple(billing["events"])
    billing["events"].clear()
    billing["pilot"] = pilot.model_copy(update={"dataset": revised_dataset})
    replay = run()
    assert tuple(billing["events"]) == public_trace
    assert [request.seed for stage, request in public_trace if stage == "generate"] == [
        67
    ] * 4
    assert [stage for stage, _ in public_trace][-2:] == (
        ["read", "search"] if read_failed else ["generate", "read"]
    )
    for before, after in zip(original.outcomes, replay.outcomes, strict=True):
        assert before.record.run_id != after.record.run_id
        assert before.initial == after.initial and before.final == after.final
        assert before.physical == after.physical and before.logical == after.logical
        assert before.disposition is after.disposition
        assert before.recovery_stop is after.recovery_stop


def test_audit_clock_failure_cannot_skip_or_duplicate_executed_callbacks(billing):
    def unavailable():
        raise OSError("fixture clock disconnected")

    baseline, recovered = _run(billing, clock=unavailable).outcomes
    assert [name for name, _ in billing["events"]] == ["retrieve", "generate", "read"]
    assert baseline.disposition is recovered.disposition is Disposition.INCOMPLETE
    assert baseline.record.cost is recovered.record.cost is None
    assert recovered.final.answer.answer_id != baseline.final.answer.answer_id
    assert recovered.logical.recovery_attempts == 1
    assert all(
        item.accepted and item.latency_ns is None for item in recovered.logical.receipts
    )


def test_audit_misindexed_source_corpus_rejects_before_callbacks(billing):
    ((revision, snapshot),) = billing["corpora"].items()
    malformed = snapshot.model_copy(update={"source_texts": {}})
    with pytest.raises(ValueError, match="pinned query snapshot"):
        _run(billing, corpora={revision: malformed})
    assert billing["events"] == []


def test_audit_non_draft_response_consumes_one_model_call(billing):
    def generate(request):
        billing["events"].append(("generate", request))
        return {"answer": request.answer_id}

    baseline, recovered = _run(
        billing,
        initial_fixtures={
            RagArm.GUARDED: replace(billing["initial"], generate=generate)
        },
    ).outcomes
    assert baseline.disposition is Disposition.FAILED
    assert recovered.disposition is Disposition.SKIPPED
    assert baseline.physical.model_calls == 1 and baseline.physical.model_tokens is None
    assert [name for name, _ in billing["events"]] == ["retrieve", "generate"]


def test_audit_invalid_review_slots_leave_b4_valid_without_spending_k5_budget(billing):
    original = billing["initial"]

    def generate(request):
        reply = original.generate(request)
        (slot,) = reply.slots
        return reply.model_copy(
            update={
                "slots": (
                    slot.model_copy(update={"answer_id": request.query.query_id}),
                )
            }
        )

    baseline, recovered = _run(
        billing,
        initial_fixtures={RagArm.GUARDED: replace(original, generate=generate)},
    ).outcomes
    assert baseline.disposition is Disposition.SUCCEEDED
    assert recovered.disposition is Disposition.FAILED and recovered.final is None
    assert recovered.initial == baseline.final
    assert recovered.incremental.receipts == ()
    assert [name for name, _ in billing["events"]] == ["retrieve", "generate"]


@pytest.mark.parametrize("damage", ["scope", "nested"])
def test_audit_malformed_search_scope_fails_after_charging_exactly_one_search(
    billing, damage
):
    def read(request):
        billing["events"].append(("read", request))
        raise OSError("fixture read unavailable")

    def search(plan):
        billing["events"].append(("search", plan))
        if damage == "nested":
            # The envelope is pinned and within the hit cap. K4 rejects its nested record.
            return SearchChunksBatch(plan.scope, plan.request, (object(),), {})
        wrong = plan.scope.model_copy(update={"answer_id": plan.request.query_id})
        return SearchChunksBatch(wrong, plan.request, (), {})

    baseline, recovered = _run(
        billing,
        configs=[
            _config(billing, RagArm.GUARDED),
            _config(billing, RagArm.GUARDED_EERE, max_recovery_attempts=2),
        ],
        recovery_fixture=replace(billing["recovery"], read=read, search=search),
    ).outcomes
    assert recovered.disposition is Disposition.FAILED
    assert recovered.final == baseline.final
    assert [item.stage for item in recovered.incremental.receipts] == [
        Stage.RECOVER_READ,
        Stage.RECOVER_SEARCH,
    ]
    assert not any(item.accepted for item in recovered.incremental.receipts)
    assert recovered.logical.recovery_attempts == 2
    assert [name for name, _ in billing["events"]] == [
        "retrieve",
        "generate",
        "read",
        "search",
    ]


@pytest.mark.parametrize("difference", [-1, 0])
def test_audit_model_reservation_exact_boundary(billing, difference):
    query = billing["pilot"].dataset.manifest.cases[0].query
    # A single word, send(), is the only context for this fixture.
    units = len(query.text.split()) + 1 + 16
    settings = RunnerLimits(
        max_retrieval_calls=1,
        max_model_tokens=units + difference,
        max_output_tokens=16,
        max_proposals=0,
        max_attempts_per_obligation=0,
    )
    (trial,) = _run(billing, (RagArm.VECTOR,), limits=settings).outcomes
    assert trial.physical.model_calls == int(difference == 0)
    assert trial.disposition is (
        Disposition.SUCCEEDED if difference == 0 else Disposition.INCOMPLETE
    )


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("record_id", "recorded answer ID"),
        ("query", "benchmark query"),
        ("source", "pinned source"),
        ("no_corpus", "pinned source corpus"),
        ("duplicate", "duplicate trial"),
        ("arm", "unknown experiment arm"),
        ("dataset", "another benchmark"),
        ("telemetry", "token usage"),
    ],
)
def test_audit_rejects_malformed_import_even_without_reviewer_labels(
    billing, damage, reason
):
    experiment = _run(billing, (RagArm.VECTOR,))
    (trial,) = experiment.outcomes
    arm = trial.arm
    corpora = billing["corpora"]
    if damage == "record_id":
        trial = trial.model_copy(
            update={
                "record": trial.record.model_copy(
                    update={"answer_id": trial.record.run_id}
                )
            }
        )
    elif damage == "query":
        artifact = trial.final.model_copy(
            update={"query": trial.final.query.model_copy(update={"text": "Other?"})}
        )
        trial = trial.model_copy(update={"final": artifact})
    elif damage == "source":
        (span,) = trial.final.context
        # Keep draft and final coherent and let the pinned-source check compare bytes.
        ((revision, snapshot),) = corpora.items()
        file_id = span.evidence.location.file_id
        text = snapshot.source_texts[file_id].replace(
            "            send()", "            ping()"
        )
        corpora = {
            revision: snapshot.model_copy(update={"source_texts": {file_id: text}})
        }
    elif damage == "no_corpus":
        corpora = {}
    elif damage == "arm":
        arm = RagArm.HYBRID
    elif damage == "dataset":
        experiment = experiment.model_copy(update={"dataset_fingerprint": "a" * 64})
    elif damage == "telemetry":
        retrieval, model = trial.logical.receipts
        bad = retrieval.model_copy(update={"output_tokens": 1})
        ledger = trial.logical.model_copy(update={"receipts": (bad, model)})
        trial = trial.model_copy(update={"logical": ledger, "physical": ledger})
    experiment = experiment.model_copy(
        update={"outcomes": (trial, trial) if damage == "duplicate" else (trial,)}
    )
    with pytest.raises(ValueError, match=reason):
        build_offline_evaluation(
            billing["pilot"].dataset, experiment, arm, corpora=corpora
        )


@pytest.mark.parametrize("synthetic", [True, False])
def test_audit_preflight_rejects_empty_split_or_nonfixture_dataset(billing, synthetic):
    pilot = billing["pilot"]
    case = pilot.dataset.manifest.cases[0]
    labels = pilot.dataset.labels[0]
    manifest = pilot.dataset.manifest.model_copy(
        update={"cases": (case,), "synthetic": synthetic}
    )
    revised = validate_benchmark(manifest, (labels,), files=pilot.files)
    billing["pilot"] = pilot.model_copy(update={"dataset": revised})
    config = _config(billing, RagArm.VECTOR, split=BenchmarkSplit.DEVELOPMENT)
    with pytest.raises(
        ValueError, match="no registered cases" if synthetic else "only synthetic"
    ):
        _run(billing, configs=[config])
    assert billing["events"] == []
