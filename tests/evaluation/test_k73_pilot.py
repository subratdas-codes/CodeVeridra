"""Synthetic K7.3 integration through the public K7.1, K7.2 and K6 handoffs."""

from dataclasses import dataclass
from itertools import count
from uuid import uuid5

import pytest

from src.eere.correction import LoopStop
from src.eere.diagnosis import diagnose_review
from src.eere.guards import GuardProposition
from src.eere.obligations import generate_obligations
from src.eere.recovery import (
    FollowGraphBatch,
    RecoveryContext,
    SearchChunksBatch,
    recover_follow_graph,
)
from src.eere.review import Link, ObligationBatch, ReviewedSlot, review_answer
from src.eere.verification import Decision, Proposition
from src.evaluation.benchmark import (
    BenchmarkLabels,
    BenchmarkSplit,
    ComponentPin,
    ExperimentConfig,
    RagArm,
    RelevanceCoverage,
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
    compare_evaluation_runs,
    evaluation_report_json,
    validate_evaluation_comparison_json,
    validate_evaluation_report_json,
)
from src.schemas.code import CodeSymbol, ExecutionCondition, symbol_id_for
from src.schemas.evidence import evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer
from src.schemas.graph import GraphNode, GraphRelationship, Resolution
from src.schemas.recovery import (
    EvidenceObligation,
    EvidenceStatus,
    ObligationKind,
    RecoveryAction,
)
from src.schemas.repository import SourceLocation


@dataclass(frozen=True)
class Script:
    text: str
    hits: tuple[SourceLocation, ...]
    kind: ObligationKind
    edges: tuple[GraphRelationship, ...] = ()
    # Explicit alternatives for an ambiguous definition or an unsupported assertion.
    assertions: tuple[CodeSymbol, ...] = ()


def _corpora(source):
    corpora = {}
    for revision in dict.fromkeys(file.revision for file in source.files.values()):
        files = {
            key: file for key, file in source.files.items() if file.revision == revision
        }
        corpora[revision] = FixtureCorpus(
            revision=revision,
            files=files,
            source_texts={key: source.source_texts[key] for key in files},
            nodes={key: GraphNode(node_id=key, kind="file") for key in files},
        )
    return corpora


@pytest.fixture
def pilot():
    source = synthetic_pilot()
    corpora = _corpora(source)
    cases = {case.case_id: case for case in source.dataset.manifest.cases}

    def span(case_id, path, first, last):
        revision = cases[case_id].query.revision
        return SourceLocation(
            file_id=revision.file_id_for(path), start_line=first, end_line=last
        )

    def symbol(case_id, path, name, first, last):
        location = span(case_id, path, first, last)
        result = CodeSymbol(
            symbol_id=symbol_id_for(location, "function", name),
            qualified_name=name,
            kind="function",
            location=location,
        )
        corpus = corpora[cases[case_id].query.revision]
        corpus.symbols[result.symbol_id] = result
        corpus.nodes[result.symbol_id] = GraphNode(
            node_id=result.symbol_id, kind="symbol"
        )
        return result

    def call(owner, site, spelling, *, target=None, conditions=()):
        return GraphRelationship(
            source_id=owner.symbol_id,
            kind="calls",
            site=site,
            target_text=spelling,
            resolution="resolved" if target else "unresolved",
            target_id=target.symbol_id if target else None,
            conditions=list(conditions),
        )

    def defines(target):
        return GraphRelationship(
            source_id=target.location.file_id,
            kind="defines",
            site=target.location,
            target_text=target.qualified_name,
            resolution="resolved",
            target_id=target.symbol_id,
        )

    def guard(expression, location, branch="if_true"):
        return ExecutionCondition(
            expression=expression, location=location, branch=branch
        )

    billing = "billing-smoke"
    charge = symbol(billing, "billing.py", "charge", 1, 4)
    send = symbol(billing, "billing.py", "send", 6, 7)
    charge_call = call(
        charge,
        span(billing, "billing.py", 4, 4),
        "send",
        target=send,
        conditions=(
            guard("ready", span(billing, "billing.py", 2, 2)),
            guard("approved", span(billing, "billing.py", 3, 3)),
        ),
    )

    dispatch = "dispatch-target"
    dispatch_body = symbol(dispatch, "dispatch.py", "dispatch", 3, 8)
    delivery = symbol(dispatch, "delivery.py", "send", 1, 2)
    backup = symbol(dispatch, "backup.py", "send", 1, 2)
    dynamic = symbol(dispatch, "dispatch.py", "dynamic", 10, 11)
    dispatch_call = call(
        dispatch_body,
        span(dispatch, "dispatch.py", 6, 6),
        "send",
        target=delivery,
        conditions=(
            guard("ready", span(dispatch, "dispatch.py", 4, 4)),
            guard("approved", span(dispatch, "dispatch.py", 5, 5)),
        ),
    )
    defer = call(
        dispatch_body,
        span(dispatch, "dispatch.py", 8, 8),
        "defer",
        conditions=(guard("ready", span(dispatch, "dispatch.py", 4, 4), "if_false"),),
    )
    indirect = call(dynamic, span(dispatch, "dispatch.py", 11, 11), "handler")
    kelvin = symbol("historical-kelvin", "units.py", "Kelvin", 1, 2)

    definition = ObligationKind.SOURCE_DEFINITION
    target = ObligationKind.CALL_TARGET
    branch = ObligationKind.BRANCH_CONDITION
    scripts = {
        billing: Script(
            "Both ready and approved must hold.",
            (charge_call.site,),
            branch,
            (charge_call,),
        ),
        dispatch: Script(
            "Dispatch calls delivery.send.",
            (
                span(dispatch, "dispatch.py", 1, 1),
                dispatch_call.site,
                delivery.location,
            ),
            target,
            (dispatch_call,),
            (delivery,),
        ),
        "dispatch-else": Script(
            "Dispatch defers when ready is false.",
            (span(dispatch, "dispatch.py", 4, 8),),
            branch,
            (defer,),
        ),
        "ambiguous-send": Script(
            "Either file could define the unqualified send.",
            (delivery.location, backup.location),
            definition,
            (defines(delivery), defines(backup)),
            (delivery, backup),
        ),
        "dynamic-handler": Script(
            "Dynamic calls delivery.send.",
            (indirect.site, delivery.location),
            target,
            (indirect,),
            (delivery,),
        ),
        "dispatch-runtime": Script(
            "The static call does not establish what ran in the last job.",
            (dispatch_call.site,),
            ObligationKind.RUNTIME_OBSERVATION,
            (dispatch_call,),
        ),
        "historical-kelvin": Script(
            "The historical source defines Kelvin.",
            (kelvin.location,),
            definition,
            (defines(kelvin),),
            (kelvin,),
        ),
    }
    for case_id in ("port-definition", "port-paraphrase"):
        port = symbol(case_id, "util.py", "normalize_port", 1, 2)
        scripts[case_id] = Script(
            "normalize_port is the port conversion helper.",
            (port.location,),
            definition,
            (defines(port),),
            (port,),
        )
    edges = {revision: [] for revision in corpora}
    for key, script in scripts.items():
        accepted = edges[cases[key].query.revision]
        for edge in script.edges:
            if edge not in accepted:
                accepted.append(edge)
    corpora = {
        revision: corpus.model_copy(update={"relationships": tuple(edges[revision])})
        for revision, corpus in corpora.items()
    }
    return source, corpora, cases, scripts


def _slot(query, answer_id, obligation, script):
    if script.kind in {
        ObligationKind.BRANCH_CONDITION,
        ObligationKind.RUNTIME_OBSERVATION,
    }:
        edge = script.edges[0]
        candidates = (
            GuardProposition(
                answer_id=answer_id,
                claim_index=0,
                obligation_id=obligation.obligation_id,
                fragment=script.text,
                owner_id=edge.source_id,
                site=edge.site,
                call_spelling=edge.target_text,
                conditions=tuple(edge.conditions),
            ),
        )
    else:
        candidates = tuple(
            Proposition(
                answer_id,
                0,
                obligation.obligation_id,
                script.text,
                script.edges[0].source_id
                if script.kind is ObligationKind.CALL_TARGET
                else symbol.location.file_id,
                script.edges[0].site
                if script.kind is ObligationKind.CALL_TARGET
                else symbol.location,
                symbol.symbol_id,
                symbol.qualified_name,
                script.edges[0].target_text
                if script.kind is ObligationKind.CALL_TARGET
                else None,
            )
            for symbol in script.assertions
        )
    return ReviewedSlot(
        query_id=query.query_id,
        revision=query.revision,
        answer_id=answer_id,
        claim_index=0,
        ordinal=0,
        start=0,
        end=len(script.text),
        fragment=script.text,
        links=(Link(obligation_id=obligation.obligation_id, candidates=candidates),),
    )


def _run(
    pilot,
    split,
    *,
    dataset=None,
    missing_arm=None,
    failed_case=None,
    cross_revision=False,
    break_read=False,
    retrieval_cap=6,
    follow_edges=(),
    wrong_follow_scope=False,
):
    source, corpora, cases, scripts = pilot
    dataset = dataset or source.dataset
    public_scripts = {
        case.query.query_id: scripts[case.case_id] for case in cases.values()
    }
    trace = []

    def retrieve(request):
        trace.append(("retrieve", request))
        if failed_case and request.query.query_id == cases[failed_case].query.query_id:
            raise OSError("scripted retrieval failure")
        if (
            cross_revision
            and request.query.query_id == cases["historical-kelvin"].query.query_id
        ):
            latest = next(
                file
                for file in source.files.values()
                if file.revision.commit == "5" * 40
            )
            return (SourceLocation(file_id=latest.file_id, start_line=1, end_line=2),)
        return public_scripts[request.query.query_id].hits

    def generate(request):
        trace.append(("generate", request))
        script = public_scripts[request.query.query_id]
        # The runner's recovery path uses recognized K1 obligations only.
        obligations = generate_obligations(
            request.query, files=corpora[request.query.revision].files
        )
        slots = tuple(
            _slot(request.query, request.answer_id, item, script)
            for item in obligations
            if item.kind is script.kind
        )
        return DraftReply(
            answer=GeneratedAnswer(
                answer_id=request.answer_id,
                query_id=request.query.query_id,
                claims=[
                    AnswerClaim(
                        text=script.text,
                        evidence_ids=[
                            span.evidence.evidence_id for span in request.context
                        ],
                    )
                ],
            ),
            slots=slots,
            input_tokens=len(request.query.text.split())
            + sum(len(span.text.split()) for span in request.context),
            output_tokens=len(script.text.split()),
        )

    def read(request):
        trace.append(("read", request))
        if break_read:
            raise OSError("scripted source read failure")
        return request.span.text

    def follow(plan):
        trace.append(("follow", plan))
        scope = (
            plan.scope.model_copy(update={"answer_id": plan.scope.query_id})
            if wrong_follow_scope
            else plan.scope
        )
        return FollowGraphBatch(scope, follow_edges)

    def search(plan):
        trace.append(("search", plan))
        scope = (
            plan.scope.model_copy(update={"answer_id": plan.request.query_id})
            if break_read
            else plan.scope
        )
        return SearchChunksBatch(scope, plan.request, (), {})

    initial = InitialFixture("k73-script-v1", retrieve, generate)
    recovery = RecoveryFixture("k73-recovery-v1", read, follow, search)
    configs = tuple(
        ExperimentConfig(
            arm=arm,
            dataset_fingerprint=dataset.dataset_fingerprint,
            split=split,
            measurement_kind=MeasurementKind.SYNTHETIC_FIXTURE,
            components=(
                ComponentPin(component="offline-initial", version=initial.version),
            )
            + (
                (ComponentPin(component="offline-recovery", version=recovery.version),)
                if arm is RagArm.GUARDED_EERE
                else ()
            ),
            decoding_profile="scripted-v1",
            seed=71,
            top_k=3,
            context_token_limit=128,
            max_graph_hops=int(
                arm in (RagArm.GRAPH, RagArm.GUARDED, RagArm.GUARDED_EERE)
            ),
            max_model_calls=1,
            max_recovery_attempts=3 if arm is RagArm.GUARDED_EERE else 0,
        )
        for arm in reversed(tuple(RagArm))
    )
    result = run_offline_experiment(
        dataset,
        configs,
        corpora=corpora,
        initial_fixtures={
            arm: initial
            for arm in RagArm
            if arm not in (RagArm.GUARDED_EERE, missing_arm)
        },
        recovery_fixture=recovery,
        limits=RunnerLimits(
            max_retrieval_calls=retrieval_cap,
            max_model_tokens=256,
            max_output_tokens=32,
            max_proposals=4,
            max_attempts_per_obligation=3,
        ),
        clock=count(100, 5).__next__,
    )
    return result, tuple(trace)


# Review oracle is separate from fixture generation. These judgments are synthetic.
_HELD_VERDICTS = {
    "dispatch-target": (ClaimVerdict.SUPPORTED, ObligationVerdict.SATISFIED),
    "dispatch-else": (ClaimVerdict.SUPPORTED, ObligationVerdict.SATISFIED),
    "ambiguous-send": (ClaimVerdict.AMBIGUOUS, ObligationVerdict.AMBIGUOUS),
    "dynamic-handler": (ClaimVerdict.UNSUPPORTED, ObligationVerdict.MISSING),
    "dispatch-runtime": (ClaimVerdict.SUPPORTED, ObligationVerdict.MISSING),
    "historical-kelvin": (ClaimVerdict.SUPPORTED, ObligationVerdict.SATISFIED),
}


def _review(dataset, trial, claim_verdict, *obligation_verdicts):
    manifest = review_manifest_for_trial(dataset, trial)
    return IndependentReview(
        case_id=trial.record.case_id,
        claims=(
            ClaimAssessment(
                binding=manifest.binding,
                claim_index=0,
                verdict=claim_verdict,
                rationale="Independent synthetic review of the answer and its cited text.",
            ),
        ),
        obligations=tuple(
            ObligationAssessment(
                binding=manifest.binding,
                obligation_id=obligation.obligation_id,
                verdict=verdict,
                rationale="Independent synthetic review of the registered obligation.",
            )
            for obligation, verdict in zip(
                manifest.obligations, obligation_verdicts, strict=True
            )
        ),
    )


def _held_review(dataset, trial):
    return _review(dataset, trial, *_HELD_VERDICTS[trial.record.case_id])


def _assert_detached_citations(first, second):
    assert first.answer.claims is not second.answer.claims
    for left, right in zip(first.answer.claims, second.answer.claims, strict=True):
        assert left.evidence_ids is not right.evidence_ids


@pytest.mark.parametrize("split", tuple(BenchmarkSplit))
def test_matched_arms_use_one_shared_prefix_per_registered_case(pilot, split):
    source, corpora, _, _ = pilot
    result, trace = _run(pilot, split)
    case_ids = tuple(
        case.case_id for case in source.dataset.manifest.cases if case.split is split
    )
    assert [(trial.record.case_id, trial.arm) for trial in result.outcomes] == [
        (case_id, arm) for case_id in case_ids for arm in RagArm
    ]
    assert sum(stage == "generate" for stage, _ in trace) == 4 * len(case_ids)
    assert sum(stage == "retrieve" for stage, _ in trace) == 4 * len(case_ids)
    assert all(trial.disposition is Disposition.SUCCEEDED for trial in result.outcomes)
    if split is BenchmarkSplit.HELD_OUT:
        assert len(case_ids) == 6
        assert not any(stage in ("read", "follow", "search") for stage, _ in trace)
    for case_id in case_ids:
        baseline, recovered = [
            trial
            for trial in result.outcomes
            if trial.record.case_id == case_id
            and trial.arm in (RagArm.GUARDED, RagArm.GUARDED_EERE)
        ]
        assert baseline.final == recovered.initial
        assert baseline.final is not recovered.initial
        _assert_detached_citations(baseline.final, recovered.initial)
        _assert_detached_citations(recovered.initial, recovered.final)
        assert (
            recovered.logical.receipts
            == baseline.physical.receipts + recovered.incremental.receipts
        )
        assert recovered.physical == recovered.incremental
        assert recovered.physical.model_calls == 0
        if split is BenchmarkSplit.HELD_OUT:
            assert recovered.recovery_stop is LoopStop.NO_OBLIGATIONS
            assert recovered.logical.recovery_attempts == 0
            assert recovered.incremental.receipts == ()
    for arm in RagArm:
        handoff = build_offline_evaluation(source.dataset, result, arm, corpora=corpora)
        assert handoff.missing_answer_cases == ()
        assert handoff.unreviewed_cases == case_ids


def _review_artifact(artifact, corpus, script):
    query = artifact.query
    # Several pilot questions use wording outside the K1 grammar. Explicitly
    # review runner artifacts through the supported K2 obligation-batch API.
    obligation = EvidenceObligation(
        obligation_id=uuid5(query.query_id, "k73-explicit-verification"),
        query_id=query.query_id,
        kind=script.kind,
        requirement="Verify the pinned evidence for this scripted assertion.",
    )
    source = {
        "files": corpus.files,
        "source_texts": corpus.source_texts,
        "evidence": {
            span.evidence.evidence_id: span.evidence for span in artifact.context
        },
    }
    graph = {
        "nodes": corpus.nodes,
        "symbols": corpus.symbols,
        "relationships": corpus.relationships,
    }
    reviewed = review_answer(
        query,
        artifact.answer,
        obligations=ObligationBatch(
            query_id=query.query_id, revision=query.revision, obligations=(obligation,)
        ),
        propositions=(_slot(query, artifact.answer.answer_id, obligation, script),),
        **source,
        **graph,
    )
    return obligation, reviewed, source, graph


@pytest.mark.parametrize(
    ("case_id", "decision"),
    [
        ("dispatch-target", Decision.SUPPORTED),
        ("dispatch-else", Decision.SUPPORTED),
        ("ambiguous-send", Decision.AMBIGUOUS),
        ("dynamic-handler", Decision.INSUFFICIENT),
        ("dispatch-runtime", Decision.INSUFFICIENT),
        ("historical-kelvin", Decision.SUPPORTED),
    ],
)
def test_held_out_artifacts_keep_pinned_evidence_and_uncertainty(
    pilot, case_id, decision
):
    _, corpora, cases, scripts = pilot
    result, _ = _run(pilot, BenchmarkSplit.HELD_OUT)
    trial = next(
        trial
        for trial in result.outcomes
        if trial.arm is RagArm.GUARDED and trial.record.case_id == case_id
    )
    query = cases[case_id].query
    artifact = trial.final
    assert artifact.query == query
    script = scripts[case_id]
    corpus = corpora[query.revision]
    assert tuple(span.evidence.location for span in artifact.context) == script.hits
    assert artifact.answer.claims[0].evidence_ids == [
        evidence_id_for(hit) for hit in script.hits
    ]
    assert all(
        corpus.files[hit.file_id].revision == query.revision for hit in script.hits
    )

    _, reviewed, _, _ = _review_artifact(artifact, corpus, script)
    (row,) = reviewed.obligations[0].summary.rows
    assert row.leaf.decision is decision
    if case_id == "dispatch-target":
        assert script.edges[0].target_id == script.assertions[0].symbol_id
        assert corpus.files[script.assertions[0].location.file_id].path == "delivery.py"
    elif case_id == "dispatch-else":
        assert script.edges[0].conditions[0].branch == "if_false"
        assert "    else:\n" in artifact.context[0].text
    elif case_id == "ambiguous-send":
        assert len(row.leaf.associations) == 2
        assert not row.leaf.supporting_ids
    elif case_id == "dynamic-handler":
        assert script.edges[0].target_id is None
        assert row.leaf.diagnostics[0].reason.value == "unresolved_target"
    elif case_id == "dispatch-runtime":
        assert row.leaf.diagnostics[0].reason.value == "runtime_record_missing"
        assert not row.leaf.supporting_ids
    elif case_id == "historical-kelvin":
        assert artifact.context[0].text == "def \u212aelvin():\r\n    return 1\r"
        assert script.assertions[0].qualified_name == "Kelvin"


def test_billing_recovery_revisions_and_matched_synthetic_evaluation_replay(pilot):
    source, corpora, _, _ = pilot
    result, trace = _run(pilot, BenchmarkSplit.SMOKE)
    baseline, recovered = result.outcomes[-2:]
    _assert_detached_citations(baseline.initial, baseline.final)
    _assert_detached_citations(recovered.initial, recovered.final)
    _assert_detached_citations(baseline.final, recovered.final)
    query = baseline.final.query
    recovered_location = SourceLocation(
        file_id=query.revision.file_id_for("billing.py"), start_line=2, end_line=4
    )
    (read,) = [request for stage, request in trace if stage == "read"]
    assert read.span.evidence.location == recovered_location
    assert [receipt.stage for receipt in recovered.incremental.receipts] == [
        Stage.RECOVER_READ
    ]
    assert recovered.logical.retrieval_calls == 2
    assert recovered.incremental.recovery_attempts == 1
    assert recovered.final.answer.answer_id != baseline.final.answer.answer_id
    assert recovered.final.answer.claims[0].evidence_ids == [
        *baseline.final.answer.claims[0].evidence_ids,
        evidence_id_for(recovered_location),
    ]

    dataset = source.dataset
    baseline_review = _review(
        dataset,
        baseline,
        ClaimVerdict.UNSUPPORTED,
        ObligationVerdict.MISSING,
        ObligationVerdict.MISSING,
    )
    recovered_review = _review(
        dataset,
        recovered,
        ClaimVerdict.SUPPORTED,
        ObligationVerdict.SATISFIED,
        ObligationVerdict.MISSING,
    )
    before, after = (
        build_offline_evaluation(
            dataset, result, trial.arm, corpora=corpora, reviews=(review,)
        )
        for trial, review in (
            (baseline, baseline_review),
            (recovered, recovered_review),
        )
    )
    assert (before.report.csr.passed, before.report.csr.total) == (0, 1)
    assert (after.report.csr.passed, after.report.csr.total) == (1, 1)
    assert (before.report.orr.passed, before.report.orr.total) == (0, 2)
    assert (after.report.orr.passed, after.report.orr.total) == (1, 2)
    delta = compare_evaluation_runs(before.inputs, after.inputs)
    assert delta.baseline.measurement_kind is MeasurementKind.SYNTHETIC_FIXTURE
    assert delta.csr.micro_percentage_points == 100
    assert delta.orr.micro_percentage_points == 50
    assert (
        validate_evaluation_comparison_json(
            evaluation_report_json(delta),
            before.inputs,
            after.inputs,
        )
        == delta
    )
    with pytest.raises(ValueError, match="assessment binding"):
        build_offline_evaluation(
            dataset, result, recovered.arm, corpora=corpora, reviews=(baseline_review,)
        )
    invalid_runtime = _review(
        dataset,
        recovered,
        ClaimVerdict.SUPPORTED,
        ObligationVerdict.SATISFIED,
        ObligationVerdict.SATISFIED,
    )
    with pytest.raises(ValueError, match="runtime"):
        build_offline_evaluation(
            dataset, result, recovered.arm, corpora=corpora, reviews=(invalid_runtime,)
        )


def test_held_out_reports_replay_and_reject_incompatible_populations(pilot):
    source, corpora, _, _ = pilot
    held, original_trace = _run(pilot, BenchmarkSplit.HELD_OUT)
    smoke, _ = _run(pilot, BenchmarkSplit.SMOKE)
    dataset = source.dataset
    complete = build_offline_evaluation(
        dataset,
        held,
        RagArm.GUARDED,
        corpora=corpora,
        reviews=tuple(
            _held_review(dataset, trial)
            for trial in held.outcomes
            if trial.arm is RagArm.GUARDED
        ),
    )
    assert complete.unreviewed_cases == ()
    assert complete.report.measurement_kind is MeasurementKind.SYNTHETIC_FIXTURE
    assert (complete.report.csr.passed, complete.report.csr.total) == (4, 6)
    assert (complete.report.orr.passed, complete.report.orr.total) == (3, 6)
    payload = evaluation_report_json(complete.report)
    assert validate_evaluation_report_json(payload, complete.inputs) == complete.report
    replay, trace = _run(pilot, BenchmarkSplit.HELD_OUT)
    assert replay == held and trace == original_trace
    replayed = build_offline_evaluation(
        dataset,
        replay,
        RagArm.GUARDED,
        corpora=corpora,
        reviews=tuple(
            _held_review(dataset, trial)
            for trial in replay.outcomes
            if trial.arm is RagArm.GUARDED
        ),
    )
    assert evaluation_report_json(replayed.report) == payload
    smoke_report = build_offline_evaluation(
        dataset, smoke, RagArm.GUARDED, corpora=corpora
    )
    with pytest.raises(ValueError, match="case populations differ"):
        compare_evaluation_runs(complete.inputs, smoke_report.inputs)


@pytest.mark.parametrize("split", (BenchmarkSplit.SMOKE, BenchmarkSplit.HELD_OUT))
def test_relabeled_pilot_preserves_every_public_callback_and_answer(pilot, split):
    source, _, _, _ = pilot
    original, calls = _run(pilot, split)
    labels = tuple(
        item.model_copy(
            update={
                "reviewer_reference": "Second independent synthetic review",
                "expectations": tuple(
                    expectation.model_copy(
                        update={"acceptable_claims": ("A differently worded rubric.",)}
                    )
                    if expectation.acceptable_claims
                    else expectation
                    for expectation in item.expectations
                ),
            }
        )
        for item in source.dataset.labels
    )
    relabeled = validate_benchmark(source.dataset.manifest, labels, files=source.files)
    assert relabeled.dataset_fingerprint != original.dataset_fingerprint
    replay, replay_calls = _run(pilot, split, dataset=relabeled)
    assert calls == replay_calls
    assert {request.seed for stage, request in calls if stage == "generate"} == {71}
    for before, after in zip(original.outcomes, replay.outcomes, strict=True):
        assert before.record.run_id != after.record.run_id
        assert before.initial == after.initial and before.final == after.final
        assert before.disposition is after.disposition
        assert before.physical == after.physical and before.logical == after.logical


@pytest.mark.parametrize("fault", ["unavailable", "failure", "cross_revision"])
def test_missing_cases_withhold_headlines_and_keep_other_reviews_visible(pilot, fault):
    source, corpora, _, _ = pilot
    result, trace = _run(
        pilot,
        BenchmarkSplit.HELD_OUT,
        missing_arm=RagArm.GRAPH if fault == "unavailable" else None,
        failed_case="historical-kelvin" if fault == "failure" else None,
        cross_revision=fault == "cross_revision",
    )
    arm = RagArm.GRAPH if fault == "unavailable" else RagArm.GUARDED
    trials = tuple(trial for trial in result.outcomes if trial.arm is arm)
    failed = tuple(trial for trial in trials if not trial.awaiting_review)
    missing = tuple(trial.record.case_id for trial in failed)
    if fault == "unavailable":
        assert len(failed) == 6 and all(
            trial.disposition is Disposition.UNAVAILABLE for trial in failed
        )
        assert all(trial.physical.receipts == () for trial in failed)
    else:
        assert missing == ("historical-kelvin",)
        assert failed[0].disposition is Disposition.FAILED
        assert [item.stage for item in failed[0].physical.receipts] == [Stage.RETRIEVE]
        assert not any(
            stage == "generate" and request.query.revision.commit == "4" * 40
            for stage, request in trace
        )
    surviving = tuple(trial for trial in trials if trial.awaiting_review)
    handoff = build_offline_evaluation(
        source.dataset,
        result,
        arm,
        corpora=corpora,
        reviews=tuple(_held_review(source.dataset, trial) for trial in surviving),
    )
    assert handoff.missing_answer_cases == missing
    assert handoff.unreviewed_cases == ()
    assert handoff.report is handoff.inputs is None
    if surviving:
        partial = build_offline_evaluation(source.dataset, result, arm, corpora=corpora)
        assert partial.unreviewed_cases == tuple(
            trial.record.case_id for trial in surviving
        )


@pytest.mark.parametrize("failure", ["budget", "scope"])
def test_recovery_stop_or_invalid_scope_preserves_b4_and_charges_only_invocations(
    pilot, failure
):
    result, trace = _run(
        pilot,
        BenchmarkSplit.SMOKE,
        retrieval_cap=1 if failure == "budget" else 6,
        break_read=failure == "scope",
    )
    baseline, recovered = result.outcomes[-2:]
    assert baseline.disposition is Disposition.SUCCEEDED
    assert baseline.final == recovered.initial == recovered.final
    recovery_calls = [
        stage for stage, _ in trace if stage in ("read", "search", "follow")
    ]
    if failure == "budget":
        assert recovered.disposition is Disposition.INCOMPLETE
        assert recovered.incremental.receipts == ()
        assert recovery_calls == []
    else:
        assert recovered.disposition is Disposition.FAILED
        assert recovery_calls == ["read", "search"]
        assert [item.stage for item in recovered.incremental.receipts] == [
            Stage.RECOVER_READ,
            Stage.RECOVER_SEARCH,
        ]
        assert not any(item.accepted for item in recovered.incremental.receipts)
    assert recovered.logical.recovery_attempts == len(recovery_calls)


@pytest.mark.parametrize("wrong_scope", [False, True])
def test_cross_file_graph_follow_reviews_the_exact_pilot_answer(pilot, wrong_scope):
    _, corpora, _, scripts = pilot
    run, _ = _run(pilot, BenchmarkSplit.HELD_OUT)
    trial = next(
        trial
        for trial in run.outcomes
        if trial.record.case_id == "dispatch-target" and trial.arm is RagArm.GUARDED
    )
    artifact = trial.final
    query = artifact.query
    script = scripts["dispatch-target"]
    (resolved,) = script.edges
    unresolved = resolved.model_copy(
        update={"resolution": Resolution.UNRESOLVED, "target_id": None}
    )
    corpus = corpora[query.revision]
    before = corpus.model_copy(
        update={
            "relationships": tuple(
                unresolved if edge == resolved else edge
                for edge in corpus.relationships
            ),
        }
    )
    obligation, reviewed, source, graph = _review_artifact(artifact, before, script)
    assert (
        reviewed.obligations[0].summary.rows[0].leaf.decision is Decision.INSUFFICIENT
    )
    diagnosis = diagnose_review(reviewed, query=query, answer=artifact.answer, **source)
    context = RecoveryContext(
        query, artifact.answer, reviewed, diagnosis, **source, **graph
    )
    requests = []

    def follow(plan):
        requests.append(plan)
        scope = (
            plan.scope.model_copy(update={"answer_id": query.query_id})
            if wrong_scope
            else plan.scope
        )
        return FollowGraphBatch(scope, (resolved,))

    outcome = recover_follow_graph(
        context, obligation.obligation_id, max_recovery_attempts=1, follower=follow
    )
    (plan,) = requests
    assert plan.scope.revision == query.revision
    assert plan.scope.answer_id == artifact.answer.answer_id
    assert plan.site == resolved.site and plan.caller_id == resolved.source_id
    (attempt,) = outcome.result.attempts
    assert attempt.action is RecoveryAction.FOLLOW_GRAPH and attempt.attempt_no == 1
    assert attempt.found_evidence_ids == []
    assert outcome.original_edges == (unresolved,)
    if wrong_scope:
        assert outcome.result.status is EvidenceStatus.MISSING
        assert outcome.found_edges == () and outcome.candidate_review is None
    else:
        assert outcome.result.status is EvidenceStatus.SATISFIED
        assert outcome.found_edges == (resolved,)
        assert outcome.candidate_review.answer_id == artifact.answer.answer_id
        assert outcome.result.supporting_evidence_ids == [
            evidence_id_for(resolved.site)
        ]


@pytest.mark.parametrize("wrong_scope", [False, True], ids=["pinned", "wrong-answer"])
def test_runner_graph_follow_validates_scope_and_charges_one_attempt(
    pilot, wrong_scope
):
    source, corpora, cases, scripts = pilot
    script = scripts["dispatch-target"]
    (resolved,) = script.edges
    dispatch = cases["dispatch-target"]
    owner = corpora[dispatch.query.revision].symbols[resolved.source_id]
    # A separate interface probe exercises the supported K1 call-target form.
    # Registered benchmark questions, splits, and labels retain their original bytes.
    query = dispatch.query.model_copy(
        update={
            "query_id": uuid5(dispatch.query.query_id, "k73-graph-follow-interface"),
            "text": f"Which function does {owner.qualified_name} call?",
        }
    )
    probe = dispatch.model_copy(
        update={
            "case_id": "graph-follow-interface",
            "group_id": "graph-follow-interface",
            "split": BenchmarkSplit.SMOKE,
            "query": query,
        }
    )
    manifest = source.dataset.manifest.model_copy(
        update={"benchmark_id": "synthetic-k73-interface-probe", "cases": (probe,)}
    )
    labels = BenchmarkLabels(
        case_id=probe.case_id,
        case_fingerprint=probe.fingerprint,
        reviewer_reference="Synthetic interface probe with no scored review",
        expectations=(),
        relevance_population=(),
        relevance_judgments=(),
        relevance_coverage=RelevanceCoverage.COMPLETE,
    )
    dataset = validate_benchmark(manifest, (labels,), files=source.files)
    corpus = corpora[query.revision]
    unresolved = resolved.model_copy(
        update={"resolution": Resolution.UNRESOLVED, "target_id": None}
    )
    snapshot = corpus.model_copy(
        update={
            "relationships": tuple(
                unresolved if edge == resolved else edge
                for edge in corpus.relationships
            )
        }
    )
    probe_inputs = (
        source,
        {query.revision: snapshot},
        {probe.case_id: probe},
        {probe.case_id: script},
    )
    experiment, trace = _run(
        probe_inputs,
        BenchmarkSplit.SMOKE,
        dataset=dataset,
        retrieval_cap=2,
        follow_edges=(resolved,),
        wrong_follow_scope=wrong_scope,
    )
    baseline, recovered = experiment.outcomes[-2:]
    assert baseline.disposition is Disposition.SUCCEEDED
    assert recovered.disposition is (
        Disposition.FAILED if wrong_scope else Disposition.SUCCEEDED
    )
    if not wrong_scope:
        assert recovered.recovery_stop is LoopStop.SATISFIED
    assert baseline.final == recovered.initial == recovered.final
    assert recovered.final.answer.answer_id == baseline.final.answer.answer_id
    assert recovered.final.answer.claims[0].evidence_ids == [
        evidence_id_for(location) for location in script.hits
    ]

    (request,) = [request for stage, request in trace if stage == "follow"]
    assert (
        request.scope.query_id,
        request.scope.revision,
        request.scope.answer_id,
    ) == (query.query_id, query.revision, baseline.final.answer.answer_id)
    assert (request.caller_id, request.site, request.spelling) == (
        resolved.source_id,
        resolved.site,
        resolved.target_text,
    )
    assert not any(stage in ("read", "search") for stage, _ in trace)
    (receipt,) = recovered.incremental.receipts
    assert receipt.stage is Stage.RECOVER_GRAPH
    assert receipt.accepted == (not wrong_scope)
    assert receipt.latency_ns == 5
    assert recovered.physical == recovered.incremental
    assert recovered.logical.receipts == baseline.physical.receipts + (receipt,)
    assert recovered.record.cost.recovery_attempts == 1
    assert recovered.record.cost.retrieval_calls == 2
    assert recovered.record.cost.model_calls == 1
