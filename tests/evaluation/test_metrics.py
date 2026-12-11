import json
from uuid import UUID

import pytest
from pydantic import ValidationError

from src.evaluation.metrics import (
    AggregationManifest,
    CaseSubmission,
    CitationSupportEvaluation,
    ClaimAssessment,
    ClaimVerdict,
    EvaluationAggregate,
    EvaluationRunInput,
    ExpectedCase,
    MeasurementKind,
    ObligationAssessment,
    ObligationResolutionEvaluation,
    ObligationVerdict,
    ReviewManifest,
    UnavailabilityJustification,
    aggregate_evaluation,
    answer_fingerprint,
    build_evaluation_report,
    compare_evaluation_runs,
    evaluate_answer,
    evaluate_citation_support,
    evaluate_obligation_resolution,
    evaluation_report_json,
    render_evaluation_report,
    validate_evaluation_comparison_json,
    validate_evaluation_report_json,
    validate_matched_populations,
)
from src.schemas.evaluation import EvaluationResult, MetricKind
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.recovery import EvidenceObligation
from src.schemas.repository import CommitRef, SourceFile, SourceLocation

SOURCE = (
    "def charge(ready, approved):\n"
    "    if ready:\n"
    "        if approved:\n"
    "            send()\n"
    "\n"
    "def send():\n"
    "    pass\n"
)


@pytest.fixture
def review_inputs():
    revision = CommitRef(repo_id="synthetic/billing", commit="1" * 40)
    file_id = revision.file_id_for("billing.py")
    source = SourceFile(
        revision=revision, path="billing.py", file_id=file_id, line_count=7
    )
    call = SourceLocation(file_id=file_id, start_line=4, end_line=4)
    guards = SourceLocation(file_id=file_id, start_line=2, end_line=4)
    evidence = {
        evidence_id_for(location): SourceEvidence(
            evidence_id=evidence_id_for(location), location=location
        )
        for location in (call, guards)
    }
    query = UserQuery(
        query_id=UUID(int=1),
        revision=revision,
        text="What guards send(), and did it run in the last job?",
    )
    answer = GeneratedAnswer(
        query_id=query.query_id,
        answer_id=UUID(int=2),
        claims=[
            AnswerClaim(
                text="Both ready and approved guard send().",
                evidence_ids=list(evidence),
            ),
            AnswerClaim(text="The run outcome is unknown."),
            AnswerClaim(
                text="The send() call appears on line 4.",
                evidence_ids=[evidence_id_for(call)],
            ),
        ],
    )
    obligations = tuple(
        EvidenceObligation(
            query_id=query.query_id,
            obligation_id=UUID(int=oid),
            kind=kind,
            requirement=requirement,
            anchor=call,
        )
        for oid, kind, requirement in (
            (3, "branch_condition", "Identify the guards."),
            (4, "runtime_observation", "Establish whether the last job ran send()."),
        )
    )
    manifest = ReviewManifest(
        manifest_id=UUID(int=5),
        protocol="manual-source-review",
        protocol_version="1",
        label_set_id="billing-review",
        label_set_version="1",
        reviewer_reference="synthetic independent reviewer",
        query_id=query.query_id,
        query_text=query.text,
        revision=revision,
        answer_id=answer.answer_id,
        answer_fingerprint=answer_fingerprint(answer),
        obligations=obligations,
    )
    return {
        "query": query,
        "answer": answer,
        "manifest": manifest,
        "evidence": evidence,
        "files": {file_id: source},
        "source_texts": {file_id: SOURCE},
    }


def _claim(manifest, index, verdict=ClaimVerdict.SUPPORTED):
    return ClaimAssessment(
        binding=manifest.binding,
        claim_index=index,
        verdict=verdict,
        rationale="Review.",
    )


def _obligation(manifest, index, verdict):
    return ObligationAssessment(
        binding=manifest.binding,
        obligation_id=manifest.obligations[index].obligation_id,
        verdict=verdict,
        rationale="Review.",
    )


def test_billing_populations_and_partial_review_keep_all_eligible_items(review_inputs):
    manifest = review_inputs["manifest"]
    claim = _claim(manifest, 0)
    omitted = _obligation(manifest, 1, ObligationVerdict.OMITTED)
    report = evaluate_answer(
        **review_inputs, claim_assessments=(claim,), obligation_assessments=(omitted,)
    )
    assert report.cited_claim_indices == (0, 2)
    assert report.uncited_claim_indices == (1,)
    assert report.unreviewed_claim_indices == (2,)
    assert report.claim_assessments == (claim,)
    assert report.obligation_ids == (UUID(int=3), UUID(int=4))
    assert report.unreviewed_obligation_ids == (UUID(int=3),)
    assert report.obligation_assessments == (omitted,)


def test_ordering_preserves_independent_adverse_verdicts(review_inputs):
    manifest = review_inputs["manifest"]
    claims = (
        _claim(manifest, 0, ClaimVerdict.AMBIGUOUS),
        _claim(manifest, 2, ClaimVerdict.UNSUPPORTED),
    )
    obligations = (
        _obligation(manifest, 0, ObligationVerdict.MISSING),
        _obligation(manifest, 1, ObligationVerdict.UNAVAILABLE),
    )
    report = evaluate_answer(
        **review_inputs, claim_assessments=claims, obligation_assessments=obligations
    )
    assert report == evaluate_answer(
        **review_inputs,
        claim_assessments=claims[::-1],
        obligation_assessments=obligations[::-1],
    )
    assert report.claim_assessments == claims
    assert report.obligation_assessments == obligations
    assert report.unreviewed_claim_indices == ()
    assert report.unreviewed_obligation_ids == ()


@pytest.mark.parametrize("inventory", [None, ()])
def test_distinguishes_unknown_from_confirmed_empty_inventory(review_inputs, inventory):
    review_inputs["manifest"] = review_inputs["manifest"].model_copy(
        update={"obligations": inventory}
    )
    report = evaluate_answer(**review_inputs)
    assert report.obligation_ids is inventory
    assert report.unreviewed_obligation_ids is inventory
    assert report.unreviewed_claim_indices == (0, 2)


def test_uncited_only_answer_has_an_empty_citation_population(review_inputs):
    answer = review_inputs["answer"]
    answer = answer.model_copy(update={"claims": [answer.claims[1]]})
    review_inputs["answer"] = answer
    review_inputs["manifest"] = review_inputs["manifest"].model_copy(
        update={"answer_fingerprint": answer_fingerprint(answer)}
    )
    report = evaluate_answer(**review_inputs)
    assert report.cited_claim_indices == report.unreviewed_claim_indices == ()
    assert report.uncited_claim_indices == (0,)
    assert report.unreviewed_obligation_ids == report.obligation_ids


def test_fingerprint_is_stable_and_distinguishes_order_and_serialization(review_inputs):
    answer = review_inputs["answer"]
    assert answer_fingerprint(answer) == answer_fingerprint(
        GeneratedAnswer.model_validate_json(answer.model_dump_json())
    )
    variants = [
        answer.model_copy(update={"claims": answer.claims[::-1]}),
        answer.model_copy(update={"answer_id": UUID(int=100)}),
        answer.model_copy(update={"query_id": UUID(int=101)}),
        answer.model_copy(
            update={
                "claims": [
                    answer.claims[0].model_copy(
                        update={"evidence_ids": answer.claims[0].evidence_ids[::-1]}
                    ),
                    *answer.claims[1:],
                ]
            }
        ),
    ]
    for texts in (("ab", "c"), ("a", "bc"), ("K", "Kelvin"), ("K", "Kelvin")):
        variants.append(
            answer.model_copy(
                update={"claims": [AnswerClaim(text=text) for text in texts]}
            )
        )
    assert len({answer_fingerprint(item) for item in [answer, *variants]}) == 9


@pytest.mark.parametrize("item", ["claim", "obligation"])
@pytest.mark.parametrize(
    "change",
    [
        {"manifest_id": UUID(int=100)},
        {"protocol": "other"},
        {"protocol_version": "2"},
        {"label_set_id": "other"},
        {"label_set_version": "2"},
        {"reviewer_reference": "different reviewer"},
    ],
)
def test_assessments_bind_to_exact_manifest_and_versions(review_inputs, item, change):
    manifest = review_inputs["manifest"]
    claim = _claim(manifest, 0)
    obligation = _obligation(manifest, 0, ObligationVerdict.SATISFIED)
    review_inputs["manifest"] = manifest.model_copy(update=change)
    assessments = (
        {"claim_assessments": [claim]}
        if item == "claim"
        else {"obligation_assessments": [obligation]}
    )
    with pytest.raises(ValueError, match=f"{item} assessment binding"):
        evaluate_answer(**review_inputs, **assessments)


@pytest.mark.parametrize(
    ("target", "changes", "error"),
    [
        ("query", {"query_id": UUID(int=10)}, "query or revision"),
        ("query", {"text": "What actually ran?"}, "query or revision"),
        (
            "query",
            {"revision": CommitRef(repo_id="synthetic/billing", commit="2" * 40)},
            "query or revision",
        ),
        (
            "query",
            {"revision": CommitRef(repo_id="different/billing", commit="1" * 40)},
            "query or revision",
        ),
        ("answer", {"query_id": UUID(int=11)}, "query or revision"),
        ("answer", {"answer_id": UUID(int=12)}, "answer version"),
        (
            "answer",
            {"claims": [AnswerClaim(text="Different claim.")]},
            "answer version",
        ),
    ],
)
def test_rejects_other_query_snapshots_and_answer_versions(
    review_inputs, target, changes, error
):
    review_inputs[target] = review_inputs[target].model_copy(update=changes)
    with pytest.raises(ValueError, match=error):
        evaluate_answer(**review_inputs)


@pytest.mark.parametrize("index", [1, 3])
def test_ineligible_claim_assessments_fail(review_inputs, index):
    claim = _claim(review_inputs["manifest"], index)
    with pytest.raises(ValueError, match="uncited or unknown claim"):
        evaluate_answer(**review_inputs, claim_assessments=[claim])


def test_unknown_duplicate_and_unscoped_obligations_fail(review_inputs):
    manifest = review_inputs["manifest"]
    sample = _obligation(manifest, 0, ObligationVerdict.SATISFIED)
    alien = sample.model_copy(update={"obligation_id": UUID(int=99)})
    with pytest.raises(ValueError, match="unknown obligation"):
        evaluate_answer(**review_inputs, obligation_assessments=[alien])
    with pytest.raises(ValueError, match="duplicate obligation assessment"):
        evaluate_answer(**review_inputs, obligation_assessments=[sample, sample])
    unknown = manifest.model_copy(update={"obligations": None})
    with pytest.raises(ValueError, match="unknown inventory"):
        evaluate_answer(
            **(review_inputs | {"manifest": unknown}),
            obligation_assessments=[
                sample.model_copy(update={"binding": unknown.binding})
            ],
        )


def test_duplicate_claim_assessments_fail(review_inputs):
    claim = _claim(review_inputs["manifest"], 0)
    with pytest.raises(ValueError, match="duplicate claim assessment"):
        evaluate_answer(**review_inputs, claim_assessments=[claim, claim])


@pytest.mark.parametrize("damage", ["duplicate", "query", "anchor", "missing_file"])
def test_revalidates_manifest_obligations(review_inputs, damage):
    manifest = review_inputs["manifest"]
    obligation = manifest.obligations[0]
    if damage == "duplicate":
        records = (obligation, obligation)
        message = "duplicate obligation"
    elif damage == "query":
        records = (obligation.model_copy(update={"query_id": UUID(int=99)}),)
        message = "obligation and query IDs differ"
    elif damage == "missing_file":
        anchor = obligation.anchor.model_copy(update={"file_id": "0" * 32})
        records = (obligation.model_copy(update={"anchor": anchor}),)
        message = "unknown anchor file"
    else:
        anchor = obligation.anchor.model_copy(update={"end_line": 8})
        records = (obligation.model_copy(update={"anchor": anchor}),)
        message = "exceeds the file"
    review_inputs["manifest"] = manifest.model_copy(update={"obligations": records})
    with pytest.raises(ValueError, match=message):
        evaluate_answer(**review_inputs)


def test_rejects_forged_citation_identity(review_inputs):
    evidence = review_inputs["evidence"]
    key, record = next(iter(evidence.items()))
    evidence[key] = record.model_copy(
        update={"location": record.location.model_copy(update={"start_line": 3})}
    )
    with pytest.raises(ValueError, match="evidence_id does not match"):
        evaluate_answer(**review_inputs)


def test_rejects_forged_file_metadata_for_uncited_anchor(review_inputs):
    answer = review_inputs["answer"].model_copy(
        update={"claims": [AnswerClaim(text="No citations.")]}
    )
    review_inputs["answer"] = answer
    review_inputs["manifest"] = review_inputs["manifest"].model_copy(
        update={"answer_fingerprint": answer_fingerprint(answer)}
    )
    key, source = next(iter(review_inputs["files"].items()))
    review_inputs["files"][key] = source.model_copy(update={"path": "other.py"})
    with pytest.raises(ValueError, match="file_id does not match"):
        evaluate_answer(**review_inputs)


def test_runtime_satisfaction_requires_an_approved_evidence_handoff(review_inputs):
    assessment = _obligation(review_inputs["manifest"], 1, ObligationVerdict.SATISFIED)
    with pytest.raises(ValueError, match="runtime satisfaction"):
        evaluate_answer(**review_inputs, obligation_assessments=[assessment])


@pytest.mark.parametrize(
    "changes",
    [
        {"rationale": " \t"},
        {"claim_index": True},
        {"verdict": ObligationVerdict.OMITTED},
    ],
)
def test_revalidates_claim_assessments_at_the_boundary(review_inputs, changes):
    claim = _claim(review_inputs["manifest"], 0).model_copy(update=changes)
    with pytest.raises(ValidationError):
        evaluate_answer(**review_inputs, claim_assessments=[claim])


def _with_claims(inputs, claims, *, answer_id=2):
    answer = GeneratedAnswer(
        query_id=inputs["query"].query_id,
        answer_id=UUID(int=answer_id),
        claims=list(claims),
    )
    manifest = inputs["manifest"].model_copy(
        update={
            "answer_id": answer.answer_id,
            "answer_fingerprint": answer_fingerprint(answer),
        }
    )
    return inputs | {"answer": answer, "manifest": manifest}


def _score(inputs, verdicts):
    return evaluate_citation_support(
        **inputs,
        claim_assessments=[
            _claim(inputs["manifest"], index, verdict) for index, verdict in verdicts
        ],
    )


def test_csr_billing_draft_and_revision(review_inputs):
    guard, uncertainty, _ = review_inputs["answer"].claims
    call_id, guard_id = guard.evidence_ids
    draft = _with_claims(
        review_inputs, [AnswerClaim(text=guard.text, evidence_ids=[call_id])]
    )
    revised = _with_claims(
        review_inputs,
        [AnswerClaim(text=guard.text, evidence_ids=[guard_id]), uncertainty],
        answer_id=20,
    )
    before = _score(draft, [(0, ClaimVerdict.UNSUPPORTED)])
    after = _score(revised, [(0, ClaimVerdict.SUPPORTED)])
    assert (before.result.passed, before.result.total, before.result.rate) == (
        0,
        1,
        0.0,
    )
    assert (after.result.passed, after.result.total, after.result.rate) == (1, 1, 1.0)
    assert before.result.answer_id == draft["answer"].answer_id
    assert after.result.answer_id == revised["answer"].answer_id
    assert before.result.protocol == after.result.protocol
    assert after.result.metric is MetricKind.CITATION_SUPPORT_RATE
    assert after.audit.uncited_claim_indices == (1,)
    assert after.audit.unreviewed_obligation_ids == (UUID(int=3), UUID(int=4))
    with pytest.raises(ValueError, match="assessment binding"):
        evaluate_citation_support(
            **revised, claim_assessments=before.audit.claim_assessments
        )


def test_csr_counts_collective_citations_once_per_claim(review_inputs):
    source = next(iter(review_inputs["files"].values()))
    outer_guard = SourceLocation(file_id=source.file_id, start_line=2, end_line=2)
    inner_guard = SourceLocation(file_id=source.file_id, start_line=3, end_line=4)
    ids = [evidence_id_for(location) for location in (outer_guard, inner_guard)]
    review_inputs["evidence"].update(
        {
            evidence_id: SourceEvidence(evidence_id=evidence_id, location=location)
            for evidence_id, location in zip(
                ids, (outer_guard, inner_guard), strict=True
            )
        }
    )
    guard, _, call = review_inputs["answer"].claims
    inputs = _with_claims(
        review_inputs, [AnswerClaim(text=guard.text, evidence_ids=ids), call]
    )
    # Synthetic reviewer labels. The evaluator uses the supplied joint verdict.
    measurement = _score(
        inputs, [(0, ClaimVerdict.SUPPORTED), (1, ClaimVerdict.AMBIGUOUS)]
    )
    assert measurement.audit.cited_claim_indices == (0, 1)
    assert (
        measurement.result.passed,
        measurement.result.total,
        measurement.result.rate,
    ) == (
        1,
        2,
        0.5,
    )


def test_csr_adverse_verdicts_produce_measured_zero(review_inputs):
    claim = review_inputs["answer"].claims[0]
    inputs = _with_claims(review_inputs, [claim, claim, claim])
    verdicts = [ClaimVerdict.UNSUPPORTED, ClaimVerdict.PARTIAL, ClaimVerdict.AMBIGUOUS]
    measurement = _score(inputs, list(enumerate(verdicts)))
    assert (
        measurement.result.passed,
        measurement.result.total,
        measurement.result.rate,
    ) == (
        0,
        3,
        0.0,
    )
    assert measurement.result.reason is None
    assert [item.verdict for item in measurement.audit.claim_assessments] == verdicts


@pytest.mark.parametrize(
    ("verdicts", "unreviewed"),
    [([], (0, 2)), ([(0, ClaimVerdict.SUPPORTED)], (2,))],
)
def test_csr_incomplete_claim_reviews_have_no_counts(
    review_inputs, verdicts, unreviewed
):
    measurement = _score(review_inputs, verdicts)
    assert measurement.result.passed is None
    assert measurement.result.total is None
    assert measurement.result.rate is None
    assert "incomplete" in measurement.result.reason
    assert measurement.audit.cited_claim_indices == (0, 2)
    assert measurement.audit.unreviewed_claim_indices == unreviewed


def test_csr_confirmed_empty_cited_population_has_zero_denominator(review_inputs):
    inputs = _with_claims(review_inputs, [review_inputs["answer"].claims[1]])
    measurement = _score(inputs, [])
    assert (
        measurement.result.passed,
        measurement.result.total,
        measurement.result.rate,
    ) == (
        0,
        0,
        None,
    )
    assert "no cited claims" in measurement.result.reason
    assert measurement.audit.uncited_claim_indices == (0,)
    assert measurement.audit.unreviewed_claim_indices == ()


def test_csr_can_finish_with_unknown_obligation_inventory(review_inputs):
    manifest = review_inputs["manifest"].model_copy(update={"obligations": None})
    measurement = _score(
        review_inputs | {"manifest": manifest},
        [(0, ClaimVerdict.SUPPORTED), (2, ClaimVerdict.SUPPORTED)],
    )
    assert measurement.result.rate == 1.0
    assert measurement.audit.unreviewed_obligation_ids is None


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("duplicate", "duplicate claim assessment"),
        ("uncited", "uncited or unknown claim"),
        ("foreign", "assessment binding"),
        ("protocol", "assessment binding"),
        ("labels", "assessment binding"),
        ("changed_citations", "assessment binding"),
    ],
)
def test_csr_reuses_claim_assessment_validation(review_inputs, damage, message):
    manifest = review_inputs["manifest"]
    label = _claim(manifest, 0)
    labels = [label]
    if damage == "duplicate":
        labels.append(label)
    elif damage == "uncited":
        labels = [_claim(manifest, 1)]
    elif damage == "changed_citations":
        claim = review_inputs["answer"].claims[0]
        review_inputs = _with_claims(
            review_inputs,
            [AnswerClaim(text=claim.text, evidence_ids=claim.evidence_ids[:1])],
        )
    else:
        changes = {
            "foreign": {"manifest_id": UUID(int=200)},
            "protocol": {"protocol_version": "2"},
            "labels": {"label_set_version": "2"},
        }
        review_inputs["manifest"] = manifest.model_copy(update=changes[damage])
    with pytest.raises(ValueError, match=message):
        evaluate_citation_support(**review_inputs, claim_assessments=labels)


def test_csr_replay_has_canonical_audit_and_shared_round_trip(review_inputs):
    verdicts = [(0, ClaimVerdict.PARTIAL), (2, ClaimVerdict.SUPPORTED)]
    measurement = _score(review_inputs, verdicts)
    assert measurement == _score(review_inputs, verdicts[::-1])
    assert [item.claim_index for item in measurement.audit.claim_assessments] == [0, 2]
    assert json.loads(measurement.result.protocol) == ["manual-source-review", "1"]
    assert EvaluationResult.model_validate_json(
        measurement.result.model_dump_json()
    ) == (measurement.result)
    assert CitationSupportEvaluation.model_validate_json(
        measurement.model_dump_json()
    ) == (measurement)


def _score_obligations(inputs, verdicts):
    return evaluate_obligation_resolution(
        **inputs,
        obligation_assessments=[
            _obligation(inputs["manifest"], index, verdict)
            for index, verdict in verdicts
        ],
    )


def test_orr_billing_draft_and_revision(review_inputs):
    guard, uncertainty, _ = review_inputs["answer"].claims
    call_id, guard_id = guard.evidence_ids
    draft = _with_claims(
        review_inputs, [AnswerClaim(text=guard.text, evidence_ids=[call_id])]
    )
    revised = _with_claims(
        review_inputs,
        [AnswerClaim(text=guard.text, evidence_ids=[guard_id]), uncertainty],
        answer_id=20,
    )
    before = _score_obligations(
        draft, [(0, ObligationVerdict.MISSING), (1, ObligationVerdict.OMITTED)]
    )
    after = _score_obligations(
        revised, [(0, ObligationVerdict.SATISFIED), (1, ObligationVerdict.MISSING)]
    )
    assert (before.result.passed, before.result.total, before.result.rate) == (
        0,
        2,
        0.0,
    )
    assert (after.result.passed, after.result.total, after.result.rate) == (1, 2, 0.5)
    assert before.result.answer_id == draft["answer"].answer_id
    assert after.result.answer_id == revised["answer"].answer_id
    assert (
        before.result.metric
        is after.result.metric
        is MetricKind.OBLIGATION_RESOLUTION_RATE
    )
    assert (
        before.audit.obligation_ids
        == after.audit.obligation_ids
        == (
            UUID(int=3),
            UUID(int=4),
        )
    )
    assert before.audit.obligation_assessments[1].verdict is ObligationVerdict.OMITTED
    assert after.audit.unreviewed_claim_indices == (0,)
    assert after.audit.uncited_claim_indices == (1,)
    with pytest.raises(ValueError, match="assessment binding"):
        evaluate_obligation_resolution(
            **revised, obligation_assessments=before.audit.obligation_assessments
        )


def test_orr_complete_despite_incomplete_csr(review_inputs):
    csr = _score(review_inputs, [(0, ClaimVerdict.SUPPORTED)])
    orr = _score_obligations(
        review_inputs,
        [(0, ObligationVerdict.SATISFIED), (1, ObligationVerdict.MISSING)],
    )
    assert csr.result.rate is None
    assert orr.result.rate == 0.5
    assert orr.result.protocol == csr.result.protocol
    assert orr.audit.unreviewed_obligation_ids == ()


@pytest.mark.parametrize(
    "verdict",
    [
        ObligationVerdict.MISSING,
        ObligationVerdict.UNAVAILABLE,
        ObligationVerdict.AMBIGUOUS,
        ObligationVerdict.PARTIAL,
        ObligationVerdict.OMITTED,
    ],
)
def test_orr_keeps_adverse_verdicts_in_denominator(review_inputs, verdict):
    manifest = review_inputs["manifest"]
    assessment = _obligation(manifest, 1, verdict)
    if verdict is ObligationVerdict.UNAVAILABLE:
        assessment = assessment.model_copy(
            update={
                "rationale": "An independent review record confirms the job log expired.",
                "unavailability_justification": UnavailabilityJustification(
                    protocol_rule="A final retention record establishes unavailability.",
                    evidence_reference="synthetic retention record for the reviewed job",
                ),
            }
        )
    measurement = evaluate_obligation_resolution(
        **review_inputs,
        obligation_assessments=[
            _obligation(manifest, 0, ObligationVerdict.SATISFIED),
            assessment,
        ],
    )
    assert (
        measurement.result.passed,
        measurement.result.total,
        measurement.result.rate,
    ) == (
        1,
        2,
        0.5,
    )
    assert measurement.audit.obligation_assessments[1] == assessment


@pytest.mark.parametrize("reviewed", [False, True])
def test_orr_incomplete_review_has_no_counts(review_inputs, reviewed):
    verdicts = [(0, ObligationVerdict.SATISFIED)] if reviewed else []
    measurement = _score_obligations(review_inputs, verdicts)
    assert (
        measurement.result.passed,
        measurement.result.total,
        measurement.result.rate,
    ) == (
        None,
        None,
        None,
    )
    assert "incomplete" in measurement.result.reason
    assert measurement.audit.obligation_ids == (UUID(int=3), UUID(int=4))
    assert measurement.audit.unreviewed_obligation_ids == (
        (UUID(int=4),) if reviewed else measurement.audit.obligation_ids
    )


@pytest.mark.parametrize(
    ("inventory", "counts", "reason"),
    [(None, (None, None), "unknown"), ((), (0, 0), "no required")],
)
def test_orr_unknown_and_empty_inventories_are_distinct(
    review_inputs, inventory, counts, reason
):
    manifest = review_inputs["manifest"].model_copy(update={"obligations": inventory})
    measurement = _score_obligations(review_inputs | {"manifest": manifest}, [])
    assert (measurement.result.passed, measurement.result.total) == counts
    assert measurement.result.rate is None
    assert reason in measurement.result.reason
    assert measurement.audit.obligation_ids is inventory
    assert measurement.audit.unreviewed_obligation_ids is inventory


def test_orr_rejects_runtime_satisfaction_without_approved_handoff(review_inputs):
    with pytest.raises(ValueError, match="runtime satisfaction"):
        _score_obligations(review_inputs, [(1, ObligationVerdict.SATISFIED)])


def test_orr_does_not_accept_failed_retrieval_as_unavailability(review_inputs):
    assessment = _obligation(
        review_inputs["manifest"], 1, ObligationVerdict.UNAVAILABLE
    ).model_copy(update={"rationale": "Retrieval returned no results."})
    with pytest.raises(ValueError, match="requires protocol justification"):
        evaluate_obligation_resolution(
            **review_inputs, obligation_assessments=[assessment]
        )
    missing = assessment.model_copy(update={"verdict": ObligationVerdict.MISSING})
    audited = evaluate_obligation_resolution(
        **review_inputs, obligation_assessments=[missing]
    )
    assert audited.audit.obligation_assessments == (missing,)


def test_orr_revalidates_the_unavailability_justification(review_inputs):
    assessment = _obligation(
        review_inputs["manifest"], 1, ObligationVerdict.UNAVAILABLE
    )
    malformed = UnavailabilityJustification(
        protocol_rule="A final retention record establishes unavailability.",
        evidence_reference="retention record",
    ).model_copy(update={"evidence_reference": " "})
    with pytest.raises(ValidationError, match="evidence_reference"):
        evaluate_obligation_resolution(
            **review_inputs,
            obligation_assessments=[
                assessment.model_copy(
                    update={"unavailability_justification": malformed}
                )
            ],
        )


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("duplicate", "duplicate obligation assessment"),
        ("unknown", "unknown obligation"),
        ("inventory_unknown", "unknown inventory"),
        ("protocol", "assessment binding"),
        ("labels", "assessment binding"),
    ],
)
def test_orr_reuses_obligation_assessment_validation(review_inputs, damage, message):
    manifest = review_inputs["manifest"]
    assessment = _obligation(manifest, 0, ObligationVerdict.MISSING)
    assessments = [assessment]
    if damage == "duplicate":
        assessments.append(assessment)
    elif damage == "unknown":
        assessments = [assessment.model_copy(update={"obligation_id": UUID(int=90)})]
    elif damage == "inventory_unknown":
        manifest = manifest.model_copy(update={"obligations": None})
        review_inputs["manifest"] = manifest
        assessments = [assessment.model_copy(update={"binding": manifest.binding})]
    else:
        field = "protocol_version" if damage == "protocol" else "label_set_version"
        review_inputs["manifest"] = manifest.model_copy(update={field: "2"})
    with pytest.raises(ValueError, match=message):
        evaluate_obligation_resolution(
            **review_inputs, obligation_assessments=assessments
        )


def test_orr_replay_preserves_manifest_order_and_shared_result(review_inputs):
    manifest = review_inputs["manifest"]
    review_inputs["manifest"] = manifest.model_copy(
        update={"obligations": manifest.obligations[::-1]}
    )
    verdicts = [(0, ObligationVerdict.MISSING), (1, ObligationVerdict.SATISFIED)]
    measurement = _score_obligations(review_inputs, verdicts)
    assert measurement == _score_obligations(review_inputs, verdicts[::-1])
    assert measurement.audit.obligation_ids == (UUID(int=4), UUID(int=3))
    assert tuple(
        item.obligation_id for item in measurement.audit.obligation_assessments
    ) == (
        UUID(int=4),
        UUID(int=3),
    )
    assert json.loads(measurement.result.protocol) == ["manual-source-review", "1"]
    assert EvaluationResult.model_validate_json(
        measurement.result.model_dump_json()
    ) == (measurement.result)
    assert (
        ObligationResolutionEvaluation.model_validate_json(
            measurement.model_dump_json()
        )
        == measurement
    )


def _other_case(inputs):
    query = inputs["query"].model_copy(
        update={"query_id": UUID(int=101), "text": "Which conditions guard the call?"}
    )
    original = inputs["manifest"]
    answer = GeneratedAnswer(
        query_id=query.query_id,
        answer_id=UUID(int=102),
        claims=[inputs["answer"].claims[0]],
    )
    obligation = original.obligations[0].model_copy(
        update={"query_id": query.query_id, "obligation_id": UUID(int=103)}
    )
    review = original.model_copy(
        update={
            "manifest_id": UUID(int=105),
            "query_id": query.query_id,
            "query_text": query.text,
            "answer_id": answer.answer_id,
            "answer_fingerprint": answer_fingerprint(answer),
            "obligations": (obligation,),
        }
    )
    return inputs | {"query": query, "answer": answer, "manifest": review}


def _submission(inputs, case_id="billing", *, claims=(), obligations=()):
    review = inputs["manifest"]
    return CaseSubmission(
        case_id=case_id,
        query=inputs["query"],
        answer=inputs["answer"],
        review_manifest=review,
        claim_assessments=tuple(
            _claim(review, index, verdict) for index, verdict in claims
        ),
        obligation_assessments=tuple(
            _obligation(review, index, verdict) for index, verdict in obligations
        ),
        evidence=inputs["evidence"],
        files=inputs["files"],
        source_texts=inputs["source_texts"],
    )


def _batch(*submissions, metric=MetricKind.CITATION_SUPPORT_RATE, system="baseline"):
    return AggregationManifest(
        benchmark_id="billing-benchmark",
        system_id=system,
        run_id=f"{system}-run",
        metric=metric,
        protocol="manual-source-review",
        protocol_version="1",
        label_set_id="billing-review",
        label_set_version="1",
        cases=tuple(
            ExpectedCase(case_id=item.case_id, review_manifest=item.review_manifest)
            for item in submissions
        ),
    )


def test_aggregate_csr_micro_and_macro_use_different_weights(review_inputs):
    first = _submission(
        review_inputs, claims=[(0, ClaimVerdict.SUPPORTED), (2, ClaimVerdict.SUPPORTED)]
    )
    second = _submission(
        _other_case(review_inputs), "guard-only", claims=[(0, ClaimVerdict.UNSUPPORTED)]
    )
    manifest = _batch(first, second)
    result = aggregate_evaluation(manifest, [second, first])
    assert result == aggregate_evaluation(manifest, [first, second])
    assert result.measured_case_ids == ("billing", "guard-only")
    assert tuple(case.case_id for case in result.cases) == result.measured_case_ids
    assert (result.passed, result.total, result.micro_rate, result.macro_rate) == (
        2,
        3,
        2 / 3,
        0.5,
    )
    assert all(
        case.result.metric is MetricKind.CITATION_SUPPORT_RATE for case in result.cases
    )
    assert result.cases[0].audit.uncited_claim_indices == (1,)
    assert EvaluationAggregate.model_validate_json(result.model_dump_json()) == result


def test_aggregate_orr_keeps_adverse_and_omitted_obligations(review_inputs):
    first = _submission(
        review_inputs,
        obligations=[(0, ObligationVerdict.SATISFIED), (1, ObligationVerdict.MISSING)],
    )
    second = _submission(
        _other_case(review_inputs),
        "guard-only",
        obligations=[(0, ObligationVerdict.OMITTED)],
    )
    result = aggregate_evaluation(
        _batch(first, second, metric=MetricKind.OBLIGATION_RESOLUTION_RATE),
        [first, second],
    )
    assert (result.passed, result.total, result.micro_rate, result.macro_rate) == (
        1,
        3,
        1 / 3,
        0.25,
    )
    assert all(
        case.result.metric is MetricKind.OBLIGATION_RESOLUTION_RATE
        for case in result.cases
    )
    assert (
        result.cases[1].audit.obligation_assessments[0].verdict
        is ObligationVerdict.OMITTED
    )


def test_matched_billing_draft_and_revision_scores(review_inputs):
    guard, uncertainty, _ = review_inputs["answer"].claims
    call_id, guard_id = guard.evidence_ids
    draft = _with_claims(
        review_inputs, [AnswerClaim(text=guard.text, evidence_ids=[call_id])]
    )
    revision = _with_claims(
        review_inputs,
        [AnswerClaim(text=guard.text, evidence_ids=[guard_id]), uncertainty],
        answer_id=90,
    )
    for metric, before_labels, after_labels, rates in (
        (
            MetricKind.CITATION_SUPPORT_RATE,
            {"claims": [(0, ClaimVerdict.UNSUPPORTED)]},
            {"claims": [(0, ClaimVerdict.SUPPORTED)]},
            (0.0, 1.0),
        ),
        (
            MetricKind.OBLIGATION_RESOLUTION_RATE,
            {
                "obligations": [
                    (0, ObligationVerdict.MISSING),
                    (1, ObligationVerdict.OMITTED),
                ]
            },
            {
                "obligations": [
                    (0, ObligationVerdict.SATISFIED),
                    (1, ObligationVerdict.MISSING),
                ]
            },
            (0.0, 0.5),
        ),
    ):
        before = _submission(draft, **before_labels)
        after = _submission(revision, **after_labels)
        first = _batch(before, metric=metric)
        second = _batch(after, metric=metric, system="revised")
        validate_matched_populations(first, second)
        a = aggregate_evaluation(first, [before])
        b = aggregate_evaluation(second, [after])
        assert (a.micro_rate, b.micro_rate) == (a.macro_rate, b.macro_rate) == rates
        assert a.aggregation_fingerprint != b.aggregation_fingerprint


def test_aggregate_distinguishes_measured_zero_and_confirmed_empty(review_inputs):
    first = _submission(
        review_inputs, claims=[(0, ClaimVerdict.PARTIAL), (2, ClaimVerdict.AMBIGUOUS)]
    )
    second = _submission(
        _with_claims(
            _other_case(review_inputs), [AnswerClaim(text="Uncited.")], answer_id=102
        ),
        "empty",
    )
    result = aggregate_evaluation(_batch(first, second), [first, second])
    assert (result.passed, result.total, result.micro_rate, result.macro_rate) == (
        0,
        2,
        0.0,
        0.0,
    )
    assert result.measured_case_ids == ("billing",)
    assert result.empty_case_ids == ("empty",)
    assert result.cases[1].result.rate is None
    all_empty = aggregate_evaluation(_batch(second), [second])
    assert (
        all_empty.passed,
        all_empty.total,
        all_empty.micro_rate,
        all_empty.macro_rate,
    ) == (
        0,
        0,
        None,
        None,
    )
    assert all_empty.empty_case_ids == ("empty",)


def test_aggregate_withholds_rates_for_missing_case_and_incomplete_review(
    review_inputs,
):
    first = _submission(review_inputs, claims=[(0, ClaimVerdict.SUPPORTED)])
    second = _submission(
        _other_case(review_inputs), "guard-only", claims=[(0, ClaimVerdict.SUPPORTED)]
    )
    manifest = _batch(first, second)
    partial = aggregate_evaluation(manifest, [first])
    assert partial.missing_case_ids == ("guard-only",)
    assert partial.unmeasured_case_ids == ("billing",)
    assert (
        partial.passed
        is partial.total
        is partial.micro_rate
        is partial.macro_rate
        is None
    )
    both = aggregate_evaluation(manifest, [first, second])
    assert both.missing_case_ids == ()
    assert both.unmeasured_case_ids == ("billing",)
    assert both.measured_case_ids == ("guard-only",)
    assert both.micro_rate is both.macro_rate is None
    assert partial.aggregation_fingerprint != both.aggregation_fingerprint


def test_aggregate_withholds_unknown_orr_even_when_another_case_passes(review_inputs):
    unknown = review_inputs["manifest"].model_copy(update={"obligations": None})
    first = _submission(review_inputs | {"manifest": unknown})
    second = _submission(
        _other_case(review_inputs),
        "guard-only",
        obligations=[(0, ObligationVerdict.SATISFIED)],
    )
    result = aggregate_evaluation(
        _batch(first, second, metric=MetricKind.OBLIGATION_RESOLUTION_RATE),
        [second, first],
    )
    assert result.unmeasured_case_ids == ("billing",)
    assert result.measured_case_ids == ("guard-only",)
    assert "unknown" in result.cases[0].result.reason
    assert result.total is result.micro_rate is result.macro_rate is None


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("duplicate_case", "duplicate expected case"),
        ("duplicate_answer", "duplicate expected answer or pinned query"),
        ("duplicate_query", "duplicate expected answer or pinned query"),
        ("protocol", "incompatible expected review"),
        ("label_set", "incompatible expected review"),
        ("duplicate_obligation", "duplicate obligation"),
        ("foreign_obligation", "foreign obligation"),
    ],
)
def test_aggregate_rejects_invalid_expected_population(review_inputs, damage, message):
    first = _submission(review_inputs)
    second = _submission(_other_case(review_inputs), "second")
    if damage == "duplicate_case":
        second = second.model_copy(update={"case_id": first.case_id})
    else:
        a, b = first.review_manifest, second.review_manifest
        obligation = b.obligations[0]
        change = {
            "duplicate_answer": {"answer_id": a.answer_id},
            "duplicate_query": {"query_id": a.query_id},
            "protocol": {"protocol_version": "2"},
            "label_set": {"label_set_version": "2"},
            "duplicate_obligation": {"obligations": (obligation, obligation)},
            "foreign_obligation": {"obligations": a.obligations},
        }[damage]
        second = second.model_copy(
            update={"review_manifest": b.model_copy(update=change)}
        )
    with pytest.raises(ValueError, match=message):
        aggregate_evaluation(_batch(first, second), [])


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("duplicate", "duplicate submission"),
        ("unexpected", "unexpected submission"),
        ("short_inventory", "does not match expected review"),
        ("answer", "answer version or contents"),
        ("query_text", "query or revision"),
        ("revision", "query or revision"),
        ("stale_labels", "assessment binding"),
    ],
)
def test_aggregate_rejects_invalid_submissions(review_inputs, damage, message):
    first = _submission(review_inputs, claims=[(0, ClaimVerdict.SUPPORTED)])
    manifest = _batch(first)
    if damage == "duplicate":
        submissions = [first, first]
    elif damage == "unexpected":
        submissions = [first.model_copy(update={"case_id": "stranger"})]
    elif damage == "short_inventory":
        short = first.review_manifest.model_copy(
            update={"obligations": first.review_manifest.obligations[:1]}
        )
        submissions = [
            first.model_copy(
                update={
                    "review_manifest": short,
                    "claim_assessments": (_claim(short, 0),),
                }
            )
        ]
    elif damage == "answer":
        submissions = [
            first.model_copy(
                update={
                    "answer": first.answer.model_copy(
                        update={"answer_id": UUID(int=88)}
                    )
                }
            )
        ]
    elif damage in ("query_text", "revision"):
        changes = (
            {"text": "A changed query?"}
            if damage == "query_text"
            else {"revision": CommitRef(repo_id="synthetic/billing", commit="2" * 40)}
        )
        submissions = [
            first.model_copy(update={"query": first.query.model_copy(update=changes)})
        ]
    else:
        older = first.review_manifest.model_copy(update={"label_set_version": "older"})
        submissions = [
            first.model_copy(update={"claim_assessments": (_claim(older, 0),)})
        ]
    with pytest.raises(ValueError, match=message):
        aggregate_evaluation(manifest, submissions)


@pytest.mark.parametrize(
    ("metric", "message"),
    [
        (MetricKind.CITATION_SUPPORT_RATE, "only claim assessments"),
        (MetricKind.OBLIGATION_RESOLUTION_RATE, "only obligation assessments"),
    ],
)
def test_aggregate_rejects_labels_for_wrong_metric(review_inputs, metric, message):
    mixed = _submission(
        review_inputs,
        claims=[(0, ClaimVerdict.SUPPORTED)],
        obligations=[(0, ObligationVerdict.SATISFIED)],
    )
    with pytest.raises(ValueError, match=message):
        aggregate_evaluation(_batch(mixed, metric=metric), [mixed])


def test_aggregate_refuses_forged_counts_even_on_unchecked_model_copy(review_inputs):
    case = _submission(review_inputs)
    forged = case.model_copy(update={"passed": 1, "total": 1})
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CaseSubmission.model_validate(case.model_dump() | {"passed": 1, "total": 1})
    with pytest.raises(ValueError, match="unexpected submission fields"):
        aggregate_evaluation(_batch(case), [forged])


def test_aggregate_can_report_an_explicitly_empty_benchmark():
    result = aggregate_evaluation(_batch(), [])
    assert result.cases == result.measured_case_ids == result.missing_case_ids == ()
    assert (result.passed, result.total, result.micro_rate, result.macro_rate) == (
        0,
        0,
        None,
        None,
    )


def test_matched_populations_cannot_certify_unknown_inventories(review_inputs):
    review = review_inputs["manifest"].model_copy(update={"obligations": None})
    case = _submission(review_inputs | {"manifest": review})
    with pytest.raises(ValueError, match="inventory is unknown"):
        validate_matched_populations(_batch(case), _batch(case, system="other"))


@pytest.mark.parametrize(
    "damage", ["case", "text", "revision", "obligations", "version"]
)
def test_matched_populations_reject_incompatible_cases(review_inputs, damage):
    case = _submission(review_inputs)
    manifest = _batch(case)
    if damage == "case":
        other = case.model_copy(update={"case_id": "other"})
        message = "case populations differ"
    else:
        changes = {
            "text": {"query_text": "Different question?"},
            "revision": {
                "revision": CommitRef(repo_id="synthetic/billing", commit="2" * 40)
            },
            "obligations": {"obligations": ()},
            "version": {"protocol_version": "2"},
        }
        other = case.model_copy(
            update={
                "review_manifest": case.review_manifest.model_copy(
                    update=changes[damage]
                )
            }
        )
        message = "query, revision, or obligations differ"
    comparison = _batch(other, system="other")
    if damage == "version":
        comparison = comparison.model_copy(update={"protocol_version": "2"})
        message = "incompatible benchmark"
    with pytest.raises(ValueError, match=message):
        validate_matched_populations(manifest, comparison)


def test_aggregate_fingerprint_tracks_reviews_and_source_data(review_inputs):
    first = _submission(
        review_inputs,
        claims=[(0, ClaimVerdict.SUPPORTED), (2, ClaimVerdict.UNSUPPORTED)],
    )
    manifest = _batch(first)
    result = aggregate_evaluation(manifest, [first])
    reordered = first.model_copy(
        update={
            "claim_assessments": first.claim_assessments[::-1],
            "evidence": dict(reversed(tuple(first.evidence.items()))),
        }
    )
    assert result == aggregate_evaluation(manifest, [reordered])
    revised_reason = first.claim_assessments[0].model_copy(
        update={"rationale": "Other review."}
    )
    edited_label = first.model_copy(
        update={"claim_assessments": (revised_reason, first.claim_assessments[1])}
    )
    key = next(iter(first.source_texts))
    edited_source = first.model_copy(
        update={"source_texts": {key: SOURCE.replace("    pass", "    return None")}}
    )
    for changed in (edited_label, edited_source):
        replay = aggregate_evaluation(manifest, [changed])
        assert replay.micro_rate == result.micro_rate
        assert replay.aggregation_fingerprint != result.aggregation_fingerprint


def _run(csr, orr, *, system="baseline", kind=MeasurementKind.SYNTHETIC_FIXTURE):
    return EvaluationRunInput(
        measurement_kind=kind,
        csr_manifest=_batch(*csr, system=system),
        orr_manifest=_batch(
            *orr, metric=MetricKind.OBLIGATION_RESOLUTION_RATE, system=system
        ),
        csr_submissions=tuple(csr),
        orr_submissions=tuple(orr),
    )


@pytest.fixture
def reporting_runs(review_inputs):
    guard, uncertainty, _ = review_inputs["answer"].claims
    call_id, guard_id = guard.evidence_ids
    draft = _with_claims(
        review_inputs, [AnswerClaim(text=guard.text, evidence_ids=[call_id])]
    )
    revision = _with_claims(
        review_inputs,
        [AnswerClaim(text=guard.text, evidence_ids=[guard_id]), uncertainty],
        answer_id=90,
    )
    left = _run(
        [_submission(draft, claims=[(0, ClaimVerdict.UNSUPPORTED)])],
        [
            _submission(
                draft,
                obligations=[
                    (0, ObligationVerdict.MISSING),
                    (1, ObligationVerdict.OMITTED),
                ],
            )
        ],
    )
    right = _run(
        [_submission(revision, claims=[(0, ClaimVerdict.SUPPORTED)])],
        [
            _submission(
                revision,
                obligations=[
                    (0, ObligationVerdict.SATISFIED),
                    (1, ObligationVerdict.MISSING),
                ],
            )
        ],
        system="revised",
    )
    return left, right


def test_k6_billing_report_and_comparison_replay(reporting_runs):
    left, right = reporting_runs
    comparison = compare_evaluation_runs(left, right)
    assert (comparison.baseline.csr.passed, comparison.baseline.csr.total) == (0, 1)
    assert (comparison.candidate.csr.passed, comparison.candidate.csr.total) == (1, 1)
    assert (comparison.baseline.orr.passed, comparison.baseline.orr.total) == (0, 2)
    assert (comparison.candidate.orr.passed, comparison.candidate.orr.total) == (1, 2)
    assert (
        comparison.csr.micro_percentage_points
        == comparison.csr.macro_percentage_points
        == 100
    )
    assert (
        comparison.orr.micro_percentage_points
        == comparison.orr.macro_percentage_points
        == 50
    )
    assert comparison.orr.cases[0].percentage_points == 50
    assert comparison.orr.cases[0].reason is None
    report = comparison.candidate
    assert (
        validate_evaluation_report_json(evaluation_report_json(report), right) == report
    )
    payload = evaluation_report_json(comparison)
    assert "\n" not in payload
    assert validate_evaluation_comparison_json(payload, left, right) == comparison
    assert (
        validate_evaluation_comparison_json(
            json.dumps(json.loads(payload), indent=2), left, right
        )
        == comparison
    )
    text = render_evaluation_report(comparison)
    assert "Synthetic fixture results" in text
    assert "Executed benchmark measurements" not in text
    assert "CSR: 1/1 | micro 100.00% | macro 100.00%" in text
    assert "ORR: 1/2 | micro 50.00% | macro 50.00%" in text
    assert "+100.00 pp" in text and "+50.00 pp" in text
    assert "uncited claims [1]" in text
    assert f"obligation {UUID(int=4)}: missing" in text
    assert "synthetic/billing" in text and "1" * 40 in text
    assert report.report_fingerprint in text


@pytest.mark.parametrize(
    "change", ["system_id", "run_id", "benchmark_id", "review_version"]
)
def test_reporting_rejects_mismatched_run_metadata(reporting_runs, change):
    run, _ = reporting_runs
    orr = run.orr_manifest
    if change == "review_version":
        expected = orr.cases[0]
        review = expected.review_manifest.model_copy(
            update={"label_set_version": "other"}
        )
        orr = orr.model_copy(
            update={
                "label_set_version": "other",
                "cases": (expected.model_copy(update={"review_manifest": review}),),
            }
        )
    else:
        orr = orr.model_copy(update={change: "other"})
    with pytest.raises(ValueError, match="same run and review versions"):
        build_evaluation_report(run.model_copy(update={"orr_manifest": orr}))


@pytest.mark.parametrize(
    "change", ["query", "revision", "answer", "review", "obligations"]
)
def test_reporting_rejects_mismatched_case_bindings_even_without_submissions(
    reporting_runs, change
):
    run, _ = reporting_runs
    orr = run.orr_manifest
    expected = orr.cases[0]
    changes = {
        "query": {"query_text": "Changed question?"},
        "revision": {
            "revision": CommitRef(repo_id="synthetic/billing", commit="2" * 40)
        },
        "answer": {"answer_id": UUID(int=214)},
        "review": {"manifest_id": UUID(int=215)},
        "obligations": {"obligations": ()},
    }
    review = expected.review_manifest.model_copy(update=changes[change])
    orr = orr.model_copy(
        update={"cases": (expected.model_copy(update={"review_manifest": review}),)}
    )
    with pytest.raises(ValueError, match="review bindings differ"):
        build_evaluation_report(run.model_copy(update={"orr_manifest": orr}))


def test_reporting_requires_expected_metrics_cases_and_measurement_kind(reporting_runs):
    run, _ = reporting_runs
    with pytest.raises(ValueError, match="one CSR and one ORR"):
        build_evaluation_report(
            run.model_copy(update={"orr_manifest": run.csr_manifest})
        )
    with pytest.raises(ValueError, match="expected case populations"):
        build_evaluation_report(
            run.model_copy(
                update={
                    "orr_manifest": run.orr_manifest.model_copy(update={"cases": ()})
                }
            )
        )
    with pytest.raises(TypeError, match="measurement kind"):
        build_evaluation_report(
            run.model_copy(update={"measurement_kind": "benchmark"})
        )


def test_reporting_preserves_missing_empty_incomplete_and_unknown(review_inputs):
    empty_inputs = _with_claims(review_inputs, [AnswerClaim(text="No evidence cited.")])
    unknown = empty_inputs["manifest"].model_copy(update={"obligations": None})
    empty_inputs["manifest"] = unknown
    second = _other_case(review_inputs)
    run = _run(
        [_submission(empty_inputs), _submission(second, "second")],
        [_submission(empty_inputs), _submission(second, "second")],
    )
    run = run.model_copy(update={"csr_submissions": run.csr_submissions[:1]})
    report = build_evaluation_report(run)
    assert report.csr.empty_case_ids == ("billing",)
    assert report.csr.missing_case_ids == ("second",)
    assert report.orr.unmeasured_case_ids == ("billing", "second")
    assert report.csr.micro_rate is report.orr.macro_rate is None
    text = render_evaluation_report(report)
    for phrase in (
        "0/0 | undefined",
        "missing case",
        "inventory is unknown",
        "review is incomplete",
        "uncited claims [0]",
        "unreviewed obligations unknown",
        str(UUID(int=103)),
    ):
        assert phrase in text


def test_reporting_distinguishes_executed_runs_from_fixture_comparison(reporting_runs):
    left, right = reporting_runs
    declared = right.model_copy(
        update={"measurement_kind": MeasurementKind.EXECUTED_BENCHMARK}
    )
    report = build_evaluation_report(declared)
    assert "Executed benchmark measurements" in render_evaluation_report(report)
    assert (
        report.report_fingerprint != build_evaluation_report(right).report_fingerprint
    )
    with pytest.raises(ValueError, match="cannot be compared"):
        compare_evaluation_runs(left, declared)


def test_comparison_withholds_undefined_headlines_and_explains_case_gaps(
    reporting_runs,
):
    left, right = reporting_runs
    left = left.model_copy(update={"csr_submissions": ()})
    # The candidate submitted ORR, but the runtime obligation has no verdict.
    candidate_orr = right.orr_submissions[0]
    partial = candidate_orr.model_copy(
        update={"obligation_assessments": candidate_orr.obligation_assessments[:1]}
    )
    right = right.model_copy(update={"orr_submissions": (partial,)})
    result = compare_evaluation_runs(left, right)
    assert (
        result.csr.micro_percentage_points is result.csr.macro_percentage_points is None
    )
    assert (
        result.orr.micro_percentage_points is result.orr.macro_percentage_points is None
    )
    assert "undefined" in result.csr.headline_reason
    assert "missing" in result.csr.cases[0].reason
    assert "undefined" in result.orr.cases[0].reason
    assert "CSR delta: micro undefined | macro undefined" in render_evaluation_report(
        result
    )


def test_comparison_withholds_headlines_when_different_cases_are_measured(
    review_inputs,
):
    other = _other_case(review_inputs)
    empty = _with_claims(review_inputs, [AnswerClaim(text="Uncited.")], answer_id=20)
    empty_other = _with_claims(other, [AnswerClaim(text="Uncited.")], answer_id=120)
    left = _run(
        [
            _submission(
                review_inputs,
                claims=[(0, ClaimVerdict.SUPPORTED), (2, ClaimVerdict.SUPPORTED)],
            ),
            _submission(empty_other, "other"),
        ],
        [_submission(review_inputs), _submission(empty_other, "other")],
    )
    right = _run(
        [
            _submission(other, "other", claims=[(0, ClaimVerdict.SUPPORTED)]),
            _submission(empty),
        ],
        [_submission(empty), _submission(other, "other")],
        system="other",
    )
    result = compare_evaluation_runs(left, right)
    assert result.baseline.csr.micro_rate == result.candidate.csr.micro_rate == 1.0
    assert (
        result.csr.micro_percentage_points is result.csr.macro_percentage_points is None
    )
    assert result.csr.headline_reason == "Measured case populations differ."
    assert [case.case_id for case in result.csr.cases] == ["billing", "other"]
    assert all(case.percentage_points is None for case in result.csr.cases)


def test_comparison_calculates_exact_fraction_deltas_and_canonical_replay(
    review_inputs,
):
    original = review_inputs["answer"].claims[0]
    primary = _with_claims(review_inputs, [original] * 3)
    secondary = _other_case(review_inputs)
    primary2 = _with_claims(primary, primary["answer"].claims, answer_id=20)
    secondary2 = _with_claims(secondary, secondary["answer"].claims, answer_id=120)
    good, bad = ClaimVerdict.SUPPORTED, ClaimVerdict.UNSUPPORTED
    left = _run(
        [
            _submission(primary, claims=list(enumerate([good, bad, bad]))),
            _submission(secondary, "other", claims=[(0, good)]),
        ],
        [_submission(primary), _submission(secondary, "other")],
    )
    right = _run(
        [
            _submission(primary2, claims=list(enumerate([good, good, bad]))),
            _submission(secondary2, "other", claims=[(0, bad)]),
        ],
        [_submission(secondary2, "other"), _submission(primary2)],
        system="other",
    )
    result = compare_evaluation_runs(left, right)
    assert result.csr.micro_percentage_points == 0.0
    assert result.csr.macro_percentage_points == -100 / 3
    assert result.csr.cases[0].percentage_points == 100 / 3
    assert result.csr.cases[1].percentage_points == -100.0
    assert "macro -33.33 pp" in render_evaluation_report(result)
    changed = right.csr_submissions[0]
    reversed_labels = changed.model_copy(
        update={"claim_assessments": changed.claim_assessments[::-1]}
    )
    shuffled = right.model_copy(
        update={"csr_submissions": (right.csr_submissions[1], reversed_labels)}
    )
    assert evaluation_report_json(result) == evaluation_report_json(
        compare_evaluation_runs(left, shuffled)
    )


def test_comparison_rejects_unmatched_query_populations(reporting_runs):
    left, right = reporting_runs
    csr = right.csr_manifest.model_copy(update={"benchmark_id": "other-benchmark"})
    orr = right.orr_manifest.model_copy(update={"benchmark_id": "other-benchmark"})
    right = right.model_copy(update={"csr_manifest": csr, "orr_manifest": orr})
    with pytest.raises(ValueError, match="incompatible benchmark"):
        compare_evaluation_runs(left, right)


@pytest.mark.parametrize(
    ("path", "change"),
    [
        (("csr", "cases", 0, "result", "passed"), 0),
        (("csr", "cases", 0, "result", "total"), True),
        (("orr", "micro_rate"), 1.0),
        (("orr", "manifest", "label_set_version"), "forged"),
        (
            ("csr", "manifest", "cases", 0, "review_manifest", "revision", "commit"),
            "2" * 40,
        ),
        (("csr", "cases", 0, "source_fingerprint"), "0" * 64),
        (("orr", "manifest", "cases"), []),
        (("report_fingerprint",), "0" * 64),
        (("measurement_kind",), "executed_benchmark"),
    ],
)
def test_report_replay_rejects_forged_values(reporting_runs, path, change):
    _, run = reporting_runs
    payload = json.loads(evaluation_report_json(build_evaluation_report(run)))
    parent = payload
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = change
    with pytest.raises(ValueError, match="does not match replay"):
        validate_evaluation_report_json(json.dumps(payload), run)


def test_report_replay_rejects_duplicate_json_keys(reporting_runs):
    _, run = reporting_runs
    payload = evaluation_report_json(build_evaluation_report(run))
    duplicate = '{"measurement_kind":"executed_benchmark",' + payload[1:]
    with pytest.raises(ValueError, match="duplicate JSON report key"):
        validate_evaluation_report_json(duplicate, run)


def test_comparison_replay_rejects_forged_delta(reporting_runs):
    left, right = reporting_runs
    payload = json.loads(evaluation_report_json(compare_evaluation_runs(left, right)))
    payload["orr"]["micro_percentage_points"] = 100.0
    with pytest.raises(ValueError, match="does not match replay"):
        validate_evaluation_comparison_json(json.dumps(payload), left, right)
