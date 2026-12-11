"""Synthetic K1–K3 handoff tests through the public pipeline."""

from dataclasses import FrozenInstanceError, replace
from uuid import UUID

import pytest
from pydantic import ValidationError

from src.eere import diagnostic_types as dt
from src.eere import review as k2
from src.eere.diagnosis import (
    FindingKind,
    SuppliedHistory,
    diagnose_review,
    project_recovery_results,
    validate_diagnostic_inputs,
)
from src.eere.diagnostic_types import DiagnosticReason, GuardPosition
from src.eere.guards import GuardJudgment, verify_guard
from src.eere.obligations import generate_obligations
from src.eere.verification import (
    Decision,
    Proposition,
    PropositionJudgment,
    verify_proposition,
)
from src.schemas.generation import AnswerClaim, GeneratedAnswer
from src.schemas.recovery import (
    EvidenceStatus,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryResult,
    validate_recovery_result,
)
from tests.eere import test_review as reviewed
from tests.eere.test_guards import case
from tests.eere.test_symbol_verification import Fixture, call_case

R = DiagnosticReason


def test_diagnostic_reason_enum_values():
    """Test that DiagnosticReason has all expected stable values."""
    expected = {
        "missing_citation",
        "insufficient_span",
        "irrelevant_citation",
        "target_mismatch",
        "unresolved_target",
        "missing_defines_edge",
        "ambiguous_occurrence",
        "guard_evidence_missing",
        "guard_assertion_incorrect",
        "guard_assertion_incomplete",
        "runtime_record_unavailable",
        "runtime_record_missing",
        "unsupported_syntax",
        "unsupported_language",
        "cross_revision_fact",
        "wrong_job_scope",
        "missing_availability_provenance",
        "inconsistent_availability",
        "incomplete_permitted_inventory",
        "empty_search_not_proof",
        "budget_exhaustion_not_proof",
        "static_not_runtime_proof",
        "missing_definition",
        "graph_source_disagreement",
        "missing_branch_transition",
        "no_enclosing_guard",
        "source_text_missing",
        "missing_association",
        "ambiguous_association",
    }
    actual = {r.value for r in DiagnosticReason}
    assert expected == actual


def test_diagnostic_reason_string_comparison():
    """Test StrEnum string comparison works."""
    assert DiagnosticReason.MISSING_CITATION == "missing_citation"
    assert DiagnosticReason.TARGET_MISMATCH == "target_mismatch"
    assert DiagnosticReason.GUARD_EVIDENCE_MISSING in DiagnosticReason


def test_diagnostic_reason_iteration():
    """Test enum iteration."""
    reasons = list(DiagnosticReason)
    assert len(reasons) >= 20
    assert DiagnosticReason.MISSING_CITATION in reasons


# ============================================================================
# GuardPosition enum tests
# ============================================================================


def test_guard_position_enum():
    assert GuardPosition.OUTER == "outer"
    assert GuardPosition.MIDDLE == "middle"
    assert GuardPosition.INNER == "inner"
    assert GuardPosition.CALL_SITE == "call_site"


@pytest.fixture
def symbol_data():
    return call_case(Fixture())[0]


@pytest.fixture
def guard_data():
    return case()[2]


def test_verify_proposition_returns_judgment(symbol_data):
    leaf = verify_proposition(**symbol_data)
    assert type(leaf) is PropositionJudgment
    assert leaf.decision == Decision.SUPPORTED


def test_verify_guard_returns_judgment(guard_data):
    leaf = verify_guard(**guard_data)
    assert type(leaf) is GuardJudgment
    assert leaf.decision == Decision.SUPPORTED


@pytest.mark.parametrize(
    "producer,entry",
    [
        (lambda: call_case(Fixture())[0], verify_proposition),
        (lambda: case()[2], verify_guard),
    ],
)
def test_k2_judgment_fields_preserved(producer, entry):
    data = producer()
    leaf = entry(**data)
    assert leaf.answer_id == data["trace"].answer_id
    assert (
        leaf.claim_index == 0 and leaf.obligation_id == data["obligation"].obligation_id
    )
    assert leaf.associations == tuple(data["associations"])
    assert leaf.supporting_ids == tuple(
        s.evidence.evidence_id for s in data["trace"].citations
    )
    assert leaf.reason and leaf.diagnostics == ()
    if isinstance(leaf, PropositionJudgment):
        assert leaf.occurrences[0].target_id == leaf.associations[0].claimed_symbol_id
    assert leaf == replace(leaf, scope=None)


def test_extract_proposition_diagnostic_facts_missing_citation():
    data, _ = call_case(Fixture(), cited=False)
    leaf = verify_proposition(**data)
    (fact,) = leaf.diagnostics
    assert fact.reason == R.MISSING_CITATION and fact.evidence_ids == ()
    assert fact.required == data["associations"][0].site
    assert replace(leaf, reason="Wording edited").diagnostics == (fact,)
    data["associations"] = []
    assert verify_proposition(**data).diagnostics[0].reason == R.MISSING_ASSOCIATION


@pytest.mark.parametrize(
    "span,code", [((1, 1), R.IRRELEVANT_CITATION), ((8, 8), R.INSUFFICIENT_SPAN)]
)
def test_citation_overlap(span, code):
    f = Fixture()
    owner, target = f.symbol("dispatch", 7, 15), f.symbol("send", 17, 17)
    data, _ = f.handoff(
        definition=False,
        owner=owner,
        target=target,
        site=f.loc(8, 9),
        cited=[f.loc(*span)],
    )
    (fact,) = verify_proposition(**data).diagnostics
    assert fact.reason == code and fact.required == f.loc(8, 9)
    assert fact.evidence_ids == (data["trace"].citations[0].evidence.evidence_id,)


def test_extract_proposition_diagnostic_facts_target_mismatch():
    f = Fixture()
    data, _ = call_case(f)
    prop = data["associations"][0]
    other = f.symbol("other", 18, 18)
    data["associations"] = [
        replace(prop, claimed_symbol_id=other, claimed_qualified_name="other")
    ]
    leaf = verify_proposition(**data)
    (fact,) = leaf.diagnostics
    assert (fact.reason, fact.asserted_id, fact.observed_id) == (
        R.TARGET_MISMATCH,
        other,
        prop.claimed_symbol_id,
    )
    assert (fact.asserted_name, fact.observed_name, fact.observed_site) == (
        "other",
        "send",
        f.loc(17),
    )
    assert leaf.occurrences[0].site == fact.site


@pytest.mark.parametrize("resolution", ["uncertain", "unresolved"])
def test_extract_proposition_diagnostic_facts_unresolved_target(resolution):
    data, _ = call_case(Fixture(), resolution=resolution)
    leaf = verify_proposition(**data)
    (fact,) = leaf.diagnostics
    assert fact.reason == R.UNRESOLVED_TARGET and fact.resolution == resolution
    assert fact.candidate_ids == leaf.occurrences[0].candidate_ids


def test_extract_proposition_diagnostic_facts_ambiguous_occurrence():
    f = Fixture()
    data, _ = call_case(f, line=10)
    f.edges.append(f.edges[0])
    leaf = verify_proposition(**data)
    (fact,) = leaf.diagnostics
    assert fact.reason == R.AMBIGUOUS_OCCURRENCE
    assert (
        fact.source_spellings
        == tuple(c.spelling for c in fact.graph_candidates)
        == ("send", "send")
    )
    assert tuple(c.target_id for c in fact.graph_candidates) == tuple(
        b.target_id for b in leaf.occurrences
    )


@pytest.mark.parametrize(
    "line,code", [(16, R.MISSING_DEFINES_EDGE), (11, R.MISSING_DEFINITION)]
)
def test_definition_gaps(line, code):
    f = Fixture()
    data, _ = f.handoff(
        definition=True,
        owner=f.file.file_id,
        target=f.symbol("send", 16, 16),
        site=f.loc(line),
        cited=[f.loc(line)],
    )
    (fact,) = verify_proposition(**data).diagnostics
    assert fact.reason == code and fact.site == f.loc(line)


@pytest.mark.parametrize(
    "line,position", [(1, "outer"), (2, "middle"), (3, "inner"), (4, "call_site")]
)
def test_extract_guard_diagnostic_facts_guard_evidence_missing(line, position):
    _, _, data = case(cited=[(i, i) for i in range(1, 5) if i != line])
    fact = verify_guard(**data).diagnostics[0]
    assert (fact.reason, fact.position, fact.missing_lines) == (
        R.GUARD_EVIDENCE_MISSING,
        position,
        (line,),
    )


def test_branch_transition_and_header_are_independent():
    _, _, data = case(
        "if a: pass\nelse:\n    send()", [(1, 1, "a", False)], 3, [(3, 3)]
    )
    facts = verify_guard(**data).diagnostics
    assert [(f.reason, f.missing_lines) for f in facts] == [
        (R.GUARD_EVIDENCE_MISSING, (1,)),
        (R.MISSING_BRANCH_TRANSITION, (2,)),
    ]
    assert verify_guard(**data).diagnostics == facts


@pytest.mark.parametrize(
    "difference",
    ["polarity", "omission", "order_or_multiplicity", "expression_or_location"],
)
def test_assertion_differences(guard_data, difference):
    prop = guard_data["associations"][0]
    a, b, c = prop.conditions
    changes = {
        "polarity": (a, b.model_copy(update={"branch": "if_false"}), c),
        "omission": (a, c),
        "order_or_multiplicity": (c, b, a),
        "expression_or_location": (a, b.model_copy(update={"expression": "other"}), c),
    }
    asserted = changes[difference]
    guard_data["associations"] = [replace(prop, conditions=asserted)]
    (fact,) = verify_guard(**guard_data).diagnostics
    assert (fact.difference, fact.asserted, fact.observed) == (
        difference,
        asserted,
        prop.conditions,
    )
    assert fact.omitted_positions == (
        (GuardPosition.MIDDLE,) if difference == "omission" else ()
    )


@pytest.mark.parametrize(
    "change,code",
    [
        ("graph", R.GRAPH_SOURCE_DISAGREEMENT),
        ("duplicate", R.AMBIGUOUS_OCCURRENCE),
        ("unsupported", R.UNSUPPORTED_SYNTAX),
    ],
)
def test_guard_graph_and_language_boundaries(change, code):
    f, _, data = (
        case("while a:\n    send()", [], 2) if change == "unsupported" else case()
    )
    if change == "graph":
        f.edges[0] = f.edges[0].model_copy(update={"conditions": []})
    if change == "duplicate":
        f.edges.append(f.edges[0])
    (fact,) = verify_guard(**data).diagnostics
    assert fact.reason == code


@pytest.mark.parametrize("negative", [False, True])
def test_static_evidence_not_runtime_proof(negative):
    _, _, data = case(runtime=True, negative=negative)
    leaf = verify_guard(**data)
    (fact,) = leaf.diagnostics
    assert leaf.decision == Decision.INSUFFICIENT and leaf.supporting_ids == ()
    assert fact.reason == R.RUNTIME_RECORD_MISSING
    assert set(type(fact).model_fields) == {"site", "reason"}
    assert data["trace"].citations


def test_diagnostic_fact_with_mismatched_detail(guard_data):
    prop = guard_data["associations"][0]
    with pytest.raises(ValidationError):
        dt.MissingRuntime(site=prop.site, reason=R.MISSING_DEFINITION)
    with pytest.raises(ValidationError):
        dt.AssertionGap(
            site=prop.site,
            reason=R.GUARD_ASSERTION_INCOMPLETE,
            difference="polarity",
            asserted=(),
            observed=prop.conditions,
        )


def test_immutable_nested_collections():
    data, _ = call_case(Fixture(), resolution="uncertain")
    (fact,) = verify_proposition(**data).diagnostics
    with pytest.raises(ValidationError):
        fact.candidate_ids += ("a" * 32,)
    with pytest.raises(ValidationError):
        dt.OpenBinding(
            site=fact.site,
            resolution=fact.resolution,
            candidate_ids=list(fact.candidate_ids),
        )
    with pytest.raises(ValidationError):
        fact.site.end_line = 100


def handoff(runtime=False, *, prepared=None):
    _, other, data = case(runtime=runtime) if prepared is None else prepared
    trace = data["trace"]
    answer = GeneratedAnswer(
        answer_id=trace.answer_id,
        query_id=trace.query_id,
        claims=[
            AnswerClaim(
                text=t.claim_text,
                evidence_ids=[s.evidence.evidence_id for s in t.citations],
            )
            for t in (trace, other)
        ],
    )
    return {
        "query": data["query"],
        "answer": answer,
        "obligations": [data["obligation"]],
        "traces": [trace, other],
        "judgments": [
            (
                verify_proposition
                if isinstance(data["associations"][0], Proposition)
                else verify_guard
            )(**data)
        ],
        "evidence": {s.evidence.evidence_id: s.evidence for s in trace.citations},
        "files": data["files"],
        "source_texts": data["source_texts"],
    }


@pytest.fixture
def envelope():
    return handoff()


def test_extract_availability_facts_obligation_not_assessed(envelope):
    envelope["judgments"] = []
    assert (
        validate_diagnostic_inputs(**envelope, availability=(), references=()) is None
    )


def test_generate_diagnostic_report_validation_error_on_mismatch(envelope):
    envelope["query"] = envelope["query"].model_copy(update={"query_id": UUID(int=99)})
    with pytest.raises(ValueError, match="query IDs differ"):
        validate_diagnostic_inputs(**envelope)


@pytest.mark.parametrize(
    "bad",
    [
        "repo",
        "commit",
        "answer",
        "claim",
        "negative_claim",
        "obligation",
        "evidence",
        "support",
        "text",
        "site",
        "duplicate",
        "stale_scope",
    ],
)
def test_malformed_handoffs(envelope, bad):
    trace, other = envelope["traces"]
    (leaf,) = envelope["judgments"]
    if bad in ("repo", "commit"):
        revision = trace.revision.model_copy(
            update={"repo_id": "other"} if bad == "repo" else {"commit": "a" * 40}
        )
        envelope["traces"] = [replace(trace, revision=revision), other]
    elif bad == "answer":
        envelope["answer"] = envelope["answer"].model_copy(
            update={"answer_id": UUID(int=99)}
        )
    elif bad in ("claim", "negative_claim"):
        envelope["judgments"] = [replace(leaf, claim_index=2 if bad == "claim" else -1)]
    elif bad == "obligation":
        envelope["judgments"] = [replace(leaf, obligation_id=UUID(int=99))]
    elif bad == "evidence":
        envelope["evidence"] = {}
    elif bad == "support":
        envelope["judgments"] = [replace(leaf, supporting_ids=("a" * 32,))]
    elif bad == "text":
        envelope["traces"] = [replace(trace, claim_text="forged"), other]
    elif bad == "site":
        (prop,) = leaf.associations
        envelope["judgments"] = [
            replace(
                leaf,
                associations=(
                    replace(prop, site=prop.site.model_copy(update={"end_line": 100})),
                ),
            )
        ]
    elif bad == "duplicate":
        envelope["obligations"] *= 2
    else:
        envelope["judgments"] = [
            replace(
                leaf, scope=leaf.scope.model_copy(update={"answer_id": UUID(int=42)})
            )
        ]
    with pytest.raises(ValueError):
        validate_diagnostic_inputs(**envelope)


def observation(runtime=False):
    env = handoff(runtime)
    (leaf,) = env["judgments"]
    resource = (
        dt.RuntimeResource(producer="fixture", run_id="42", record_id="events")
        if runtime
        else next(iter(env["evidence"]))
    )
    ref = dt.ObservationReference(
        **leaf.scope.model_dump(),
        obligation_id=leaf.obligation_id,
        resource=resource,
        reference="fixture-observation-1",
    )
    fact = dt.AvailabilityFact(
        **ref.model_dump(),
        observation=dt.AvailabilityObservation.UNKNOWN,
        provenance=dt.AvailabilityProvenance.DECLARED,
    )
    env.update(availability=(fact,), references=(ref,))
    if runtime:
        env["runtime_resources"] = {leaf.obligation_id: resource}
    return env, ref, fact


@pytest.mark.parametrize(
    "provenance",
    [dt.AvailabilityProvenance.DECLARED, dt.AvailabilityProvenance.INFERRED],
)
def test_availability_provenance_declared_vs_authenticated(provenance):
    env, _ref, fact = observation()
    env["availability"] = (fact.model_copy(update={"provenance": provenance}),)
    assert validate_diagnostic_inputs(**env) is None
    assert fact.inventory_complete is False
    with pytest.raises(ValueError, match="authentication"):
        validate_diagnostic_inputs(
            **(
                env
                | {
                    "availability": (
                        fact.model_copy(
                            update={
                                "provenance": dt.AvailabilityProvenance.AUTHENTICATED
                            }
                        ),
                    )
                }
            )
        )


@pytest.mark.parametrize(
    "bad",
    [
        "wrong_job",
        "unknown_run",
        "file_as_runtime",
        "last_job",
        "missing_ref",
        "wrong_ref",
        "other_answer",
        "other_revision",
        "inconsistent",
    ],
)
def test_availability_boundaries(bad):
    env, ref, fact = observation(runtime=True)
    if bad == "wrong_job":
        env["runtime_resources"][ref.obligation_id] = ref.resource.model_copy(
            update={"run_id": "43"}
        )
    elif bad == "unknown_run":
        env["runtime_resources"] = {}
    elif bad == "file_as_runtime":
        env["references"] = (
            ref.model_copy(update={"resource": next(iter(env["files"]))}),
        )
    elif bad == "last_job":
        env["runtime_resources"][ref.obligation_id] = ref.resource.model_copy(
            update={"run_id": "last job"}
        )
    elif bad == "missing_ref":
        env["references"] = ()
    elif bad == "wrong_ref":
        env["availability"] = (fact.model_copy(update={"reference": "other"}),)
    elif bad == "other_answer":
        env["references"] = (ref.model_copy(update={"answer_id": UUID(int=19)}),)
    elif bad == "other_revision":
        env["references"] = (
            ref.model_copy(
                update={
                    "revision": ref.revision.model_copy(update={"commit": "9" * 40})
                }
            ),
        )
    else:
        env["availability"] += (
            fact.model_copy(
                update={"observation": dt.AvailabilityObservation.AVAILABLE}
            ),
        )
    with pytest.raises(ValueError):
        validate_diagnostic_inputs(**env)


def test_runtime_never_auto_unavailable():
    env, _ref, fact = observation(runtime=True)
    assert validate_diagnostic_inputs(**env) is None
    assert (
        fact.observation == dt.AvailabilityObservation.UNKNOWN
        and not fact.inventory_complete
    )
    assert (
        validate_diagnostic_inputs(
            **(env | {"availability": (), "references": (), "runtime_resources": {}})
        )
        is None
    )
    assert env["judgments"][0].diagnostics[0].reason == R.RUNTIME_RECORD_MISSING


@pytest.mark.parametrize(
    "limitation",
    [
        R.EMPTY_SEARCH_NOT_PROOF,
        R.BUDGET_EXHAUSTION_NOT_PROOF,
        R.UNSUPPORTED_SYNTAX,
        R.RUNTIME_RECORD_MISSING,
        R.INCOMPLETE_PERMITTED_INVENTORY,
    ],
)
def test_limited_observation_preserves_uncertainty(limitation):
    env, _, fact = observation(runtime=True)
    limited = fact.model_copy(update={"limitation": limitation})
    assert validate_diagnostic_inputs(**(env | {"availability": (limited,)})) is None
    with pytest.raises(ValueError, match="unavailability"):
        validate_diagnostic_inputs(
            **(
                env
                | {
                    "availability": (
                        limited.model_copy(
                            update={
                                "observation": dt.AvailabilityObservation.UNAVAILABLE
                            }
                        ),
                    )
                }
            )
        )


def test_inconsistent_complete_declarations_rejected():
    env, _, fact = observation()
    env["availability"] = tuple(
        fact.model_copy(update={"inventory_complete": True, "observation": value})
        for value in (
            dt.AvailabilityObservation.AVAILABLE,
            dt.AvailabilityObservation.UNAVAILABLE,
        )
    )
    with pytest.raises(ValueError, match="inconsistent availability"):
        validate_diagnostic_inputs(**env)


def test_symbolic_citation_boundary():
    f = Fixture()
    data, other = call_case(f, cited=False)
    env = handoff(prepared=(f, other, data))
    assert validate_diagnostic_inputs(**env) is None
    (leaf,) = env["judgments"]
    (fact,) = leaf.diagnostics
    with pytest.raises(ValueError, match="citation reason"):
        validate_diagnostic_inputs(
            **(
                env
                | {
                    "judgments": [
                        replace(
                            leaf,
                            diagnostics=(
                                fact.model_copy(update={"evidence_ids": ("a" * 32,)}),
                            ),
                        )
                    ]
                }
            )
        )


def test_guard_lines_must_belong_to_supplied_snapshot():
    env = handoff(prepared=case(cited=[(4, 4)]))
    assert validate_diagnostic_inputs(**env) is None
    (leaf,) = env["judgments"]
    fact = leaf.diagnostics[0].model_copy(update={"missing_lines": (44,)})
    with pytest.raises(ValueError, match="guard lines"):
        validate_diagnostic_inputs(
            **(env | {"judgments": [replace(leaf, diagnostics=(fact,))]})
        )


def test_validation_performs_no_recovery(monkeypatch):
    from src.schemas import recovery

    def unexpected(*args, **kwargs):
        pytest.fail("validation constructed a recovery record")

    monkeypatch.setattr(recovery.RecoveryAttempt, "__init__", unexpected)
    monkeypatch.setattr(recovery.RecoveryResult, "__init__", unexpected)
    env = handoff(prepared=case(cited=[(4, 4)]))
    snapshot = env["judgments"][0].diagnostics
    assert validate_diagnostic_inputs(**env) is None
    assert env["judgments"][0].diagnostics == snapshot


def test_runtime_leaf_cannot_relabel_static_citations_as_execution():
    env = handoff(runtime=True)
    (leaf,) = env["judgments"]
    forged = replace(
        leaf,
        decision=Decision.SUPPORTED,
        supporting_ids=tuple(env["evidence"]),
        diagnostics=(),
    )
    with pytest.raises(ValueError, match="runtime"):
        validate_diagnostic_inputs(**(env | {"judgments": [forged]}))


@pytest.mark.parametrize("remove", [True, False])
def test_association_diagnostic_agrees_with_inventory(envelope, remove):
    (leaf,) = envelope["judgments"]
    if remove:
        forged = replace(leaf, associations=())
    else:
        forged = replace(
            leaf,
            decision=Decision.INSUFFICIENT,
            supporting_ids=(),
            diagnostics=(dt.AssociationGap(reason=R.MISSING_ASSOCIATION),),
        )
    with pytest.raises(ValueError, match="association"):
        validate_diagnostic_inputs(**(envelope | {"judgments": [forged]}))


def test_mismatch_verdict_requires_target_difference():
    f = Fixture()
    data, other = call_case(f, resolution="unresolved")
    env = handoff(prepared=(f, other, data))
    (leaf,) = env["judgments"]
    with pytest.raises(ValueError, match="mismatch"):
        validate_diagnostic_inputs(
            **(env | {"judgments": [replace(leaf, decision=Decision.MISMATCH)]})
        )


@pytest.mark.parametrize(
    "damage,error,message",
    [
        ("raw", TypeError, "expected a K2 judgment"),
        ("wrong_family", TypeError, "obligation kind"),
        ("wrong_candidate", TypeError, "association kind"),
        ("decision_string", TypeError, "decision"),
        ("support_without_ids", ValueError, "requires evidence"),
        ("mutable_facts", TypeError, "immutable tuple"),
        ("lost_facts", ValueError, "lacks a decision-point fact"),
        ("raw_fact", TypeError, "typed decision-point"),
    ],
)
def test_transport_preserves_leaf_shape(damage, error, message):
    env = handoff(prepared=case(cited=[(4, 4)]))
    (leaf,) = env["judgments"]
    if damage == "raw":
        forged = (leaf, leaf.diagnostics)
    elif damage == "wrong_family":
        forged = verify_proposition(**call_case(Fixture())[0])
        forged = replace(
            forged,
            scope=leaf.scope,
            answer_id=leaf.answer_id,
            obligation_id=leaf.obligation_id,
        )
    elif damage == "wrong_candidate":
        symbolic, _ = call_case(Fixture())
        forged = replace(leaf, associations=tuple(symbolic["associations"]))
    elif damage == "decision_string":
        forged = replace(leaf, decision=leaf.decision.value)
    elif damage == "support_without_ids":
        forged = replace(leaf, decision=Decision.SUPPORTED)
    elif damage == "mutable_facts":
        forged = replace(leaf, diagnostics=list(leaf.diagnostics))
    elif damage == "lost_facts":
        forged = replace(leaf, diagnostics=())
    else:
        forged = replace(leaf, diagnostics=(leaf.diagnostics[0].model_dump(),))
    with pytest.raises(error, match=message):
        validate_diagnostic_inputs(**(env | {"judgments": [forged]}))


@pytest.mark.parametrize("count", [0, 2])
def test_real_association_gaps_survive_transport(envelope, count):
    _, _, data = case()
    data["associations"] *= count
    leaf = verify_guard(**data)
    assert leaf.diagnostics[0].reason == (
        R.AMBIGUOUS_ASSOCIATION if count else R.MISSING_ASSOCIATION
    )
    validate_diagnostic_inputs(**(envelope | {"judgments": [leaf]}))


@pytest.mark.parametrize(
    "damage,message",
    [
        ("file_key", "file outside"),
        ("evidence_key", "misindexed evidence"),
        ("runtime_on_static", "runtime identity"),
        ("unknown_obligation", "unknown observation"),
        ("unknown_evidence", "unknown source evidence"),
        ("duplicate_ref", "duplicate provenance"),
    ],
)
def test_inventory_foreign_keys(damage, message):
    env, ref, _ = observation()
    if damage == "file_key":
        env["files"] = {"a" * 32: next(iter(env["files"].values()))}
    elif damage == "evidence_key":
        env["evidence"] = {"a" * 32: next(iter(env["evidence"].values()))}
    elif damage == "runtime_on_static":
        env["runtime_resources"] = {
            ref.obligation_id: dt.RuntimeResource(
                producer="ci", run_id="42", record_id="log"
            )
        }
    elif damage == "unknown_obligation":
        env["references"] = (ref.model_copy(update={"obligation_id": UUID(int=42)}),)
    elif damage == "unknown_evidence":
        env["references"] = (ref.model_copy(update={"resource": "a" * 32}),)
    else:
        env["references"] = (ref, ref)
    with pytest.raises(ValueError, match=message):
        validate_diagnostic_inputs(**env)


@pytest.mark.parametrize("kind", ["occurrence", "target", "assertion"])
def test_nested_fact_sites_are_snapshot_bound(kind):
    if kind == "assertion":
        f, other, data = case()
        (prop,) = data["associations"]
        data["associations"] = [replace(prop, conditions=prop.conditions[:-1])]
    else:
        f = Fixture()
        data, other = call_case(f, line=10 if kind == "occurrence" else 8)
        if kind == "target":
            (prop,) = data["associations"]
            data["associations"] = [
                replace(
                    prop,
                    claimed_symbol_id=f.symbol("other", 18, 18),
                    claimed_qualified_name="other",
                )
            ]
    env = handoff(prepared=(f, other, data))
    validate_diagnostic_inputs(**env)
    (leaf,) = env["judgments"]
    (fact,) = leaf.diagnostics
    outside = fact.site.model_copy(update={"file_id": "f" * 32})
    if kind == "occurrence":
        candidate = fact.graph_candidates[0].model_copy(update={"site": outside})
        forged = fact.model_copy(update={"graph_candidates": (candidate,)})
    elif kind == "target":
        forged = fact.model_copy(update={"observed_site": outside})
    else:
        condition = fact.observed[0].model_copy(update={"location": outside})
        forged = fact.model_copy(update={"observed": (condition,)})
    with pytest.raises(ValueError, match="outside query snapshot"):
        validate_diagnostic_inputs(
            **(env | {"judgments": [replace(leaf, diagnostics=(forged,))]})
        )


def test_citation_gap_rejects_other_claim_evidence_and_wrong_range():
    f = Fixture()
    data, other = call_case(f)
    env = handoff(prepared=(f, other, data))
    (leaf,) = env["judgments"]
    site = leaf.associations[0].site
    with pytest.raises(ValueError, match="range outside"):
        dt.CitationGap(
            reason=R.IRRELEVANT_CITATION,
            site=site,
            required=f.loc(1),
            evidence_ids=leaf.supporting_ids,
        )
    gap = dt.CitationGap(
        reason=R.IRRELEVANT_CITATION, site=site, required=site, evidence_ids=("f" * 32,)
    )
    with pytest.raises(ValueError, match="references differ"):
        validate_diagnostic_inputs(
            **(
                env
                | {
                    "judgments": [
                        replace(
                            leaf,
                            decision=Decision.INSUFFICIENT,
                            supporting_ids=(),
                            diagnostics=(gap,),
                        )
                    ]
                }
            )
        )


@pytest.mark.parametrize(
    "update,message",
    [
        ({"target_id": None}, "resolved candidate"),
        ({"candidate_ids": ("a" * 32,)}, "alternative target IDs"),
    ],
)
def test_transported_graph_candidate_must_preserve_resolution(update, message):
    f = Fixture()
    data, other = call_case(f, line=10)
    env = handoff(prepared=(f, other, data))
    (leaf,) = env["judgments"]
    (fact,) = leaf.diagnostics
    candidate = fact.graph_candidates[0].model_copy(update=update)
    forged = fact.model_copy(update={"graph_candidates": (candidate,)})
    with pytest.raises(ValueError, match=message):
        validate_diagnostic_inputs(
            **(env | {"judgments": [replace(leaf, diagnostics=(forged,))]})
        )


def test_unresolved_target_cannot_carry_candidates():
    data, _ = call_case(Fixture(), resolution="uncertain")
    (fact,) = verify_proposition(**data).diagnostics
    with pytest.raises(ValueError, match="candidates disagree"):
        dt.OpenBinding.model_validate(
            fact.model_copy(update={"resolution": type(fact.resolution).UNRESOLVED})
        )


@pytest.mark.parametrize(
    "text,expression",
    [
        ("if send():\n    pass", "if-test"),
        ("def charge(x=send()):\n    pass", "default argument"),
    ],
)
def test_call_in_header_keeps_runtime_uncertainty(text, expression):
    _, _, data = case(text, [], 1)
    leaf = verify_guard(**data)
    assert leaf.decision == Decision.INSUFFICIENT, expression
    assert leaf.diagnostics[0].reason == R.UNSUPPORTED_SYNTAX


def test_runtime_obligation_rejects_transplanted_guard_fact():
    env = handoff(runtime=True)
    (leaf,) = env["judgments"]
    gap = verify_guard(**case(cited=[(4, 4)])[2]).diagnostics[0]
    with pytest.raises(ValueError, match="runtime diagnostic"):
        validate_diagnostic_inputs(
            **(env | {"judgments": [replace(leaf, diagnostics=(gap,))]})
        )


@pytest.mark.parametrize("symbolic", [True, False])
def test_fact_from_another_verifier_is_rejected(symbolic):
    f = Fixture()
    data, other = call_case(f, resolution="unresolved")
    symbol_env = handoff(prepared=(f, other, data))
    guard_env = handoff(prepared=case(cited=[(4, 4)]))
    env, wrong = (symbol_env, guard_env) if symbolic else (guard_env, symbol_env)
    (leaf,) = env["judgments"]
    alien = (
        wrong["judgments"][0]
        .diagnostics[0]
        .model_copy(update={"site": leaf.associations[0].site})
    )
    with pytest.raises(ValueError, match="diagnostic on"):
        validate_diagnostic_inputs(
            **(env | {"judgments": [replace(leaf, diagnostics=(alien,))]})
        )


@pytest.mark.parametrize("damage", ["file_key", "node_key", "unknown_target"])
def test_symbolic_verifier_rejects_corrupt_producer_inventory(damage):
    f = Fixture()
    data, _ = call_case(f)
    if damage == "file_key":
        data["files"] = {"a" * 32: f.file}
        message = "misindexed source file"
    elif damage == "node_key":
        data["nodes"] = dict(f.nodes)
        data["nodes"]["a" * 32] = f.nodes[f.file.file_id]
        message = "misindexed graph node"
    else:
        (prop,) = data["associations"]
        data["associations"] = [replace(prop, claimed_symbol_id="a" * 32)]
        message = "unknown owner or symbol"
    with pytest.raises(ValueError, match=message):
        verify_proposition(**data)


# Reuse the approved synthetic producers; each pytest case gets fresh records.
symbols_case = reviewed.symbols_case
billing, functions, graph = reviewed.billing, reviewed.functions, reviewed.graph
sources, call, query = reviewed.sources, reviewed.call, reviewed.query
chunk, initial_evidence = reviewed.chunk, reviewed.initial_evidence
draft, recovered = reviewed.draft, reviewed.recovered


def diagnostic_args(data):
    return {
        key: data[key]
        for key in ("query", "answer", "evidence", "files", "source_texts")
    }


def review_fixture(prepared):
    _, other, data = prepared
    trace = data["trace"]
    answer = GeneratedAnswer(
        answer_id=trace.answer_id,
        query_id=trace.query_id,
        claims=[
            AnswerClaim(
                text=t.claim_text,
                evidence_ids=[s.evidence.evidence_id for s in t.citations],
            )
            for t in (trace, other)
        ],
    )
    (prop,) = data["associations"]
    args = {
        key: data[key]
        for key in (
            "query",
            "files",
            "source_texts",
            "nodes",
            "symbols",
            "relationships",
        )
    }
    args.update(
        answer=answer,
        evidence={s.evidence.evidence_id: s.evidence for s in trace.citations},
        propositions=[
            reviewed.slot(
                data["query"], answer, 0, 0, prop.fragment, [reviewed.assoc(prop)]
            )
        ],
    )
    return args


class TestK32:
    def test_billing(
        self, query, graph, sources, call, draft, initial_evidence, recovered
    ):
        guard, runtime = reviewed.generate_obligations(query, files=sources["files"])
        evidence = {e.evidence_id: e for e in (initial_evidence, recovered)}
        args = dict(
            graph | sources,
            query=query,
            relationships=[call],
            evidence=evidence,
            answer=draft,
        )

        def slot_for(answer, index, ob):
            text = answer.claims[index].text
            prop = reviewed.GuardProposition(
                answer.answer_id,
                index,
                ob.obligation_id,
                text,
                call.source_id,
                call.site,
                "send",
                tuple(call.conditions) if ob == guard else (),
            )
            return reviewed.slot(query, answer, index, 0, text, [reviewed.assoc(prop)])

        args["propositions"] = [slot_for(draft, 0, guard)]
        before = diagnose_review(k2.review_answer(**args), **diagnostic_args(args))
        (claim,) = before.claims
        assert (
            claim.review.summary.rows[0] is before.obligations[0].review.summary.rows[0]
        )
        assert before.findings[0].fact is before.summary.rows[0].leaf.diagnostics[0]
        assert claim.finding_refs == before.obligations[0].finding_refs
        assert claim.primary == 0 and claim.secondary == (1,)
        assert [
            (before.findings[i].fact.position, before.findings[i].fact.missing_lines)
            for i in claim.finding_refs
        ] == [("outer", (2,)), ("inner", (3,))]
        omitted = before.findings[before.obligations[1].primary]
        assert (
            omitted.kind == FindingKind.OMITTED
            and omitted.obligation_id == runtime.obligation_id
            and not omitted.row_keys
        )

        revised = GeneratedAnswer(
            query_id=query.query_id,
            answer_id=UUID(int=91),
            claims=[
                AnswerClaim(
                    text=reviewed.shared.GUARD_CLAIM,
                    evidence_ids=[recovered.evidence_id],
                ),
                AnswerClaim(text=reviewed.shared.UNKNOWN_RUNTIME),
            ],
        )
        args.update(
            answer=revised,
            previous_answer=draft,
            propositions=[slot_for(revised, 0, guard), slot_for(revised, 1, runtime)],
        )
        after = diagnose_review(k2.review_answer(**args), **diagnostic_args(args))
        assert (
            after.previous_answer_id == before.answer_id
            and after.answer_id == revised.answer_id
        )
        assert after.claims[0].primary is None and after.claims[
            0
        ].review.summary.supporting_ids == (recovered.evidence_id,)
        req = after.obligations[1]
        assert (
            req.review.summary.state == k2.ReviewState.OPEN
            and not req.review.summary.supporting_ids
        )
        assert after.findings[req.primary].fact.reason == R.RUNTIME_RECORD_MISSING
        assert (
            after.claims[1].review.uncited and not after.claims[1].review.unassociated
        )
        assert after.findings[after.claims[1].secondary[0]].kind == FindingKind.UNCITED

    def test_empty_and_unlinked(self, symbols_case):
        data = symbols_case
        first = data["propositions"][0]
        data.update(
            obligations=(), propositions=[first.model_copy(update={"links": ()})]
        )
        result = diagnose_review(k2.review_answer(**data), **diagnostic_args(data))
        assert result.inventory_origin == "explicit_empty" and not result.obligations
        assert result.findings[-1].kind == FindingKind.EMPTY
        claim = result.claims[0]
        assert claim.review.unassociated and not claim.review.uncited
        a, b = (result.findings[i] for i in claim.finding_refs)
        assert (a.kind, b.kind, b.ordinal) == (
            FindingKind.UNASSOCIATED,
            FindingKind.UNLINKED,
            first.ordinal,
        )
        assert claim.review.slots[0].start == first.start and b.obligation_id is None

    def test_competing_assignments(self, symbols_case):
        data = symbols_case
        a, b, c = data["propositions"]
        text = data["answer"].claims[0].text
        links = [
            reviewed.assoc(
                replace(s.links[0].candidates[0], fragment=text), alternative_group=0
            )
            for s in (b, a)
        ]
        data["propositions"] = [
            reviewed.slot(data["query"], data["answer"], 0, 0, text, links),
            c,
        ]
        result = diagnose_review(k2.review_answer(**data), **diagnostic_args(data))
        assert len(result.claims[0].finding_refs) == 2
        assert len(result.obligations[1].review.summary.rows) == 2
        for row in result.claims[0].review.summary.rows:
            assert (
                row.alternative_group == 0
                and row.leaf.supporting_ids
                and not row.supported
            )
        assert not result.claims[0].review.summary.supporting_ids
        assert not result.obligations[0].review.summary.supporting_ids
        assert result.obligations[1].review.summary.supporting_ids == tuple(
            data["evidence"]
        )
        assert [f.kind for f in result.findings] == [FindingKind.ALTERNATIVE] * 2

    def test_two_ended_conflict(self, symbols_case):
        data = symbols_case
        a, b, c = data["propositions"]
        prop = c.links[0].candidates[0]
        changed = replace(
            prop, claimed_symbol_id=prop.owner_id, claimed_qualified_name="run"
        )
        data["propositions"] = [
            a,
            b,
            c.model_copy(update={"links": (reviewed.assoc(changed),)}),
        ]
        result = diagnose_review(k2.review_answer(**data), **diagnostic_args(data))
        (conflict,) = result.conflicts
        assert result.findings[0].row_keys == (conflict.first, conflict.second)
        assert result.findings[0].kind == FindingKind.CONFLICT
        assert [c.primary for c in result.claims] == [0, 0]
        group = result.obligations[1]
        assert (
            group.review.summary.state == k2.ReviewState.CONFLICT and group.primary == 0
        )
        assert result.findings[group.secondary[0]].fact.reason == R.TARGET_MISMATCH

    @pytest.mark.parametrize(
        "mode,reason",
        [
            ("middle", R.GUARD_EVIDENCE_MISSING),
            ("site", R.GUARD_EVIDENCE_MISSING),
            ("transition", R.MISSING_BRANCH_TRANSITION),
            ("polarity", R.GUARD_ASSERTION_INCORRECT),
            ("order", R.GUARD_ASSERTION_INCORRECT),
            ("omit", R.GUARD_ASSERTION_INCOMPLETE),
            ("graph", R.GRAPH_SOURCE_DISAGREEMENT),
            ("unsupported", R.UNSUPPORTED_SYNTAX),
            ("duplicates", R.AMBIGUOUS_OCCURRENCE),
            ("unresolved", R.UNRESOLVED_TARGET),
            ("definition", R.MISSING_DEFINITION),
            ("irrelevant", R.IRRELEVANT_CITATION),
            ("partial", R.INSUFFICIENT_SPAN),
            ("uncited", R.MISSING_CITATION),
        ],
    )
    def test_typed_projection(self, mode, reason):
        f = Fixture()
        if mode in ("duplicates", "unresolved", "uncited"):
            data, other = call_case(
                f,
                line=10 if mode == "duplicates" else 8,
                cited=mode != "uncited",
                resolution="unresolved" if mode == "unresolved" else "resolved",
            )
            if mode == "duplicates":
                f.edges.append(f.edges[0])
            prepared = f, other, data
        elif mode in ("definition", "irrelevant", "partial"):
            definition = mode == "definition"
            site = f.loc(11) if definition else f.loc(8, 9)
            data, other = f.handoff(
                definition=definition,
                owner=f.file.file_id if definition else f.symbol("dispatch", 7, 15),
                target=f.symbol("send", 16, 16),
                site=site,
                cited=[site if definition else f.loc(1 if mode == "irrelevant" else 8)],
            )
            prepared = f, other, data
        elif mode in ("middle", "site"):
            missing = 2 if mode == "middle" else 4
            prepared = case(cited=[(i, i) for i in range(1, 5) if i != missing])
        elif mode == "transition":
            prepared = case(
                "if a: pass\nelse:\n    send()",
                [(1, 1, "a", False)],
                3,
                [(1, 1), (3, 3)],
            )
        elif mode == "unsupported":
            prepared = case("while a:\n    send()", [], 2)
        else:
            f, other, data = prepared = case()
            (prop,) = data["associations"]
            a, b, c = prop.conditions
            if mode == "graph":
                f.edges[0] = f.edges[0].model_copy(update={"conditions": []})
            else:
                chain = {
                    "polarity": (
                        a,
                        b.model_copy(update={"branch": type(b.branch).IF_FALSE}),
                        c,
                    ),
                    "order": (c, b, a),
                    "omit": (a, c),
                }[mode]
                data["associations"] = [replace(prop, conditions=chain)]
        args = review_fixture(prepared)
        reviewed_answer = k2.review_answer(**args)
        report = diagnose_review(reviewed_answer, **diagnostic_args(args))
        facts = tuple(f.fact for f in report.findings if f.kind == FindingKind.FACT)
        (row,) = reviewed_answer.summary.rows
        assert facts == row.leaf.diagnostics and facts[0].reason == reason
        idx = report.claims[0].primary
        assert idx in report.obligations[0].finding_refs and report.findings[
            idx
        ].row_keys == (row.key,)
        if mode == "duplicates":
            assert (
                len(facts[0].graph_candidates) == 2
                and len(report.summary.rows[0].leaf.occurrences) == 2
            )
        if mode in ("middle", "site"):
            assert facts[0].position == ("middle" if mode == "middle" else "call_site")
        if mode in ("order", "polarity", "omit"):
            assert (
                facts[0].difference
                == {
                    "order": "order_or_multiplicity",
                    "polarity": "polarity",
                    "omit": "omission",
                }[mode]
            )

    def test_replay_lineage_and_immutable_report(self, monkeypatch):
        data = review_fixture(case(cited=[(4, 4)]))
        original = k2.review_answer(**data)
        args = diagnostic_args(data)
        first = diagnose_review(original, **args)
        verify = k2.verify_guard

        def reword(*args, **kw):
            return replace(verify(*args, **kw), reason="Updated editorial text.")

        monkeypatch.setattr(k2, "verify_guard", reword)
        edited = k2.review_answer(**data)
        from src.schemas import recovery

        def forbidden(*args, **kw):
            pytest.fail("diagnosis invoked verification or recovery")

        for scope, name in [
            (k2, "verify_guard"),
            (k2, "verify_proposition"),
            (recovery.RecoveryAttempt, "__init__"),
            (recovery.RecoveryResult, "__init__"),
        ]:
            monkeypatch.setattr(scope, name, forbidden)
        assert diagnose_review(original, **args) == first
        permuted = {
            key: dict(reversed(tuple(value.items())))
            if isinstance(value, dict)
            else value
            for key, value in args.items()
        }
        result = diagnose_review(edited, **permuted)
        assert result.findings == first.findings
        assert result.claims[0].finding_refs == first.claims[0].finding_refs
        assert result.summary.rows[0].leaf.reason == "Updated editorial text."
        assert (
            not result.summary.rows[0].leaf.supporting_ids
            and result.claims[0].review.trace.citations
        )
        assert not hasattr(result, "availability") and not hasattr(result, "attempts")
        with pytest.raises(FrozenInstanceError):
            result.findings = ()
        with pytest.raises(TypeError):
            result.claims[0].finding_refs[0] = 2
        with pytest.raises(ValidationError):
            result.findings[0].fact.site.start_line = 99

    @pytest.mark.parametrize(
        "damage,match",
        [
            ("answer", "identity"),
            ("query", "identity"),
            ("revision", "identity"),
            ("parent", "identity"),
            ("missing_claim", "claim trace"),
            ("duplicate_key", "review row"),
            ("extra_row", "extra review row"),
            ("foreign_row", "summary"),
            ("wrong_obligation_members", "summary"),
            ("wrong_claim_members", "summary"),
            ("bad_range", "fragment range"),
            ("bad_ordinal", "review row"),
            ("wrong_slot_claim", "different claim"),
            ("wrong_group", "slot or link"),
            ("singleton_group", "competing obligation"),
            ("slot_order", "slot or link order"),
            ("wrong_fragment", "slot or link"),
            ("dangling_conflict", "conflict endpoints"),
            ("state", "summary"),
            ("support", "summary"),
            ("generated_inventory", "generated obligation"),
            ("origin", "inventory origin"),
            ("grouped_scope", "metadata"),
            ("grouped_fact", "metadata"),
            ("source_text", "source texts"),
            ("binding", "resolved occurrence"),
        ],
    )
    def test_rejects_modified_review(self, symbols_case, damage, match):
        data = symbols_case
        review = k2.review_answer(**data)
        args = diagnostic_args(data)
        a, b, c = review.summary.rows
        first, second = review.claims
        ob0, ob1 = review.obligations
        s0, s1 = first.slots

        def rows(*records):
            return replace(review, summary=replace(review.summary, rows=records))

        def slots(*records):
            return replace(review, claims=(replace(first, slots=records), second))

        if damage in ("answer", "query"):
            review = replace(review, **{damage + "_id": UUID(int=87)})
        elif damage == "revision":
            review = replace(
                review,
                revision=review.revision.model_copy(update={"repo_id": "foreign"}),
            )
        elif damage == "parent":
            review = replace(review, previous_answer_id=review.answer_id)
        elif damage == "missing_claim":
            review = replace(review, claims=(first,))
        elif damage == "duplicate_key":
            review = rows(a, a, c)
        elif damage == "extra_row":
            review = rows(a, b, c, c)
        elif damage in ("wrong_claim_members", "foreign_row"):
            wrong = (
                (b, a)
                if damage == "wrong_claim_members"
                else (a, replace(b, key=b.key.model_copy(update={"ordinal": 44})))
            )
            review = replace(
                review,
                claims=(
                    replace(first, summary=replace(first.summary, rows=wrong)),
                    second,
                ),
            )
        elif damage == "wrong_obligation_members":
            review = replace(
                review, obligations=(replace(ob0, summary=ob1.summary), ob1)
            )
        elif damage in ("bad_range", "bad_ordinal"):
            review = slots(
                s0,
                s1.model_copy(
                    update={"end": 999} if damage == "bad_range" else {"ordinal": 42}
                ),
            )
        elif damage == "wrong_slot_claim":
            review = replace(
                review,
                claims=(
                    replace(first, slots=(s0,)),
                    replace(second, slots=(s1, *second.slots)),
                ),
            )
        elif damage == "wrong_group":
            review = rows(replace(a, alternative_group=0), b, c)
        elif damage == "singleton_group":
            link = s0.links[0].model_copy(update={"alternative_group": 0})
            review = slots(s0.model_copy(update={"links": (link,)}), s1)
        elif damage == "slot_order":
            review = slots(s1, s0)
        elif damage == "wrong_fragment":
            review = slots(s0.model_copy(update={"fragment": "send", "end": 4}), s1)
        elif damage == "dangling_conflict":
            review = replace(
                review,
                conflicts=(
                    k2.Conflict(
                        a.key, a.key.model_copy(update={"ordinal": 99}), "reviewed"
                    ),
                ),
            )
        elif damage in ("state", "support"):
            change = (
                {"state": k2.ReviewState.OPEN}
                if damage == "state"
                else {"supporting_ids": ()}
            )
            review = replace(review, summary=replace(review.summary, **change))
        elif damage == "generated_inventory":
            review = replace(review, obligations=tuple(reversed(review.obligations)))
        elif damage == "origin":
            review = replace(review, inventory_origin="explicit_empty")
        elif damage in ("grouped_scope", "grouped_fact"):
            change = (
                {"scope": None}
                if damage == "grouped_scope"
                else {
                    "diagnostics": (
                        dt.MissingRuntime(site=a.leaf.associations[0].site),
                    )
                }
            )
            altered = replace(a, leaf=replace(a.leaf, **change))
            review = replace(
                review,
                claims=(
                    replace(first, summary=replace(first.summary, rows=(altered, b))),
                    second,
                ),
            )
        elif damage == "binding":
            review = rows(a, replace(b, leaf=replace(b.leaf, occurrences=())), c)
        else:
            args["source_texts"] = args["source_texts"] | {"f" * 32: "unindexed"}
        with pytest.raises(ValueError, match=match):
            diagnose_review(review, **args)

    def test_supplied_inventory_and_verified_map_order(self, symbols_case):
        data = symbols_case
        data["obligations"] = reviewed.batch(data)
        # A second file makes map insertion order observable, including in source_texts.
        additional = Fixture(path="extra.py", text="pass")
        for key, extra in (
            ("files", additional.files),
            ("source_texts", additional.texts),
        ):
            data[key] = data[key] | extra
        review = k2.review_answer(**data)
        args = diagnostic_args(data)
        first = diagnose_review(review, **args)
        for key in ("files", "source_texts", "evidence"):
            args[key] = dict(reversed(tuple(args[key].items())))
        assert diagnose_review(review, **args) == first
        assert first.inventory_origin == "supplied" and first.findings == ()

    def test_ambiguous_rows_precede_ordinary_gaps(self, symbols_case):
        data = symbols_case
        a, b, c = data["propositions"]
        empty = a.links[0].model_copy(update={"candidates": ()})
        competing = b.links[0].model_copy(
            update={"candidates": b.links[0].candidates * 2}
        )
        data["propositions"] = [
            a.model_copy(update={"links": (empty,)}),
            b.model_copy(update={"links": (competing,)}),
            c,
        ]
        result = diagnose_review(k2.review_answer(**data), **diagnostic_args(data))
        assert [r.key.ordinal for r in result.claims[0].review.summary.rows] == [0, 1]
        assert [
            result.findings[i].fact.reason for i in result.claims[0].finding_refs
        ] == [R.AMBIGUOUS_ASSOCIATION, R.MISSING_ASSOCIATION]
        assert result.claims[0].review.summary.state == k2.ReviewState.AMBIGUOUS

    def test_explicit_conflict_survives_and_cannot_disappear(self, symbols_case):
        data = symbols_case
        a, b, c = data["propositions"]
        target = k2.RowKey(
            claim_index=c.claim_index,
            ordinal=c.ordinal,
            obligation_id=c.links[0].obligation_id,
        )
        link = a.links[0].model_copy(update={"incompatible_with": (target,)})
        data["propositions"] = [a.model_copy(update={"links": (link,)}), b, c]
        report = k2.review_answer(**data)
        result = diagnose_review(report, **diagnostic_args(data))
        assert result.findings[0].row_keys == (report.conflicts[0].first, target)
        assert all(req.primary == 0 for req in result.obligations)
        with pytest.raises(ValueError, match="conflict endpoints"):
            diagnose_review(replace(report, conflicts=()), **diagnostic_args(data))

    @pytest.mark.parametrize("damage", ["owner", "supported_target", "observed_target"])
    def test_forged_resolved_call_lineage(self, symbols_case, damage):
        data = symbols_case
        if damage == "observed_target":
            a, b, c = data["propositions"]
            prop = c.links[0].candidates[0]
            other = replace(
                prop, claimed_symbol_id=prop.owner_id, claimed_qualified_name="run"
            )
            data["propositions"] = [
                a,
                b,
                c.model_copy(update={"links": (reviewed.assoc(other),)}),
            ]
        report = k2.review_answer(**data)
        a, b, c = report.summary.rows
        leaf = c.leaf
        (binding,) = leaf.occurrences
        if damage == "observed_target":
            (fact,) = leaf.diagnostics
            forged = replace(
                leaf,
                diagnostics=(
                    fact.model_copy(update={"observed_id": binding.owner_id}),
                ),
            )
        else:
            change = (
                {"owner_id": binding.target_id}
                if damage == "owner"
                else {"target_id": binding.owner_id}
            )
            forged = replace(leaf, occurrences=(replace(binding, **change),))
        modified = replace(
            report,
            summary=replace(report.summary, rows=(a, b, replace(c, leaf=forged))),
        )
        with pytest.raises(ValueError, match="occurrence"):
            diagnose_review(modified, **diagnostic_args(data))


def projection_inputs(data):
    review = k2.review_answer(**data)
    args = diagnostic_args(data)
    report = diagnose_review(review, **args)
    return report, {"review": review, **args}


@pytest.mark.parametrize("judgment", [GuardJudgment, PropositionJudgment])
@pytest.mark.parametrize("associated", [False, True])
def test_diagnosis_preserves_concrete_judgment_round_trip(judgment, associated):
    if judgment is GuardJudgment:
        data = review_fixture(case(cited=[(4, 4)]))
    else:
        fixture = Fixture()
        handoff_data, other = call_case(fixture)
        data = review_fixture((fixture, other, handoff_data))
    if not associated:
        (slot,) = data["propositions"]
        (link,) = slot.links
        data["propositions"] = [
            slot.model_copy(
                update={"links": (link.model_copy(update={"candidates": ()}),)}
            )
        ]

    report, args = projection_inputs(data)
    (original,) = args["review"].summary.rows
    (copy,) = report.summary.rows
    assert type(original.leaf) is type(copy.leaf) is judgment
    assert copy.leaf is not original.leaf
    assert copy.leaf == original.leaf
    assert copy.leaf.scope == original.leaf.scope
    assert copy.leaf.diagnostics == original.leaf.diagnostics
    assert bool(copy.leaf.associations) is associated
    assert report.claims[0].review.trace == args["review"].claims[0].trace
    assert report.claims[0].review.summary.rows[0] is copy
    assert report.obligations[0].review.summary.rows[0] is copy
    projection = project_recovery_results(report, **args)
    assert projection.results[0].attempts == []
    assert projection.results[0].supporting_evidence_ids == list(
        copy.leaf.supporting_ids
    )
    if not associated:
        assert projection.results[0].status is EvidenceStatus.MISSING
        assert copy.leaf.diagnostics[0].reason is R.MISSING_ASSOCIATION


def runtime_observations(report, *states):
    oid = next(
        v.review.obligation.obligation_id
        for v in report.obligations
        if v.review.obligation.kind == "runtime_observation"
    )
    resources = tuple(
        dt.RuntimeResource(producer="fixture-ci", run_id="42", record_id=str(i))
        for i in range(len(states))
    )
    refs = tuple(
        dt.ObservationReference(
            query_id=report.query_id,
            answer_id=report.answer_id,
            revision=report.revision,
            obligation_id=oid,
            resource=r,
            reference=f"declared-{i}",
        )
        for i, r in enumerate(resources)
    )
    facts = tuple(
        dt.AvailabilityFact(
            **ref.model_dump(),
            observation=state,
            provenance=dt.AvailabilityProvenance.DECLARED,
            inventory_complete=True,
        )
        for ref, state in zip(refs, states, strict=True)
    )
    return {
        "availability": facts,
        "references": refs,
        "runtime_resources": {oid: resources},
    }


class TestK33:
    def test_billing_revision(
        self, query, graph, sources, call, draft, initial_evidence, recovered
    ):
        guard, runtime = reviewed.generate_obligations(query, files=sources["files"])
        data = dict(
            graph | sources,
            query=query,
            answer=draft,
            relationships=[call],
            evidence={e.evidence_id: e for e in (initial_evidence, recovered)},
        )

        def slot_for(answer, index, ob):
            text = answer.claims[index].text
            prop = reviewed.GuardProposition(
                answer.answer_id,
                index,
                ob.obligation_id,
                text,
                call.source_id,
                call.site,
                "send",
                tuple(call.conditions) if ob == guard else (),
            )
            return reviewed.slot(query, answer, index, 0, text, [reviewed.assoc(prop)])

        data["propositions"] = [slot_for(draft, 0, guard)]
        report, args = projection_inputs(data)
        before = project_recovery_results(report, **args)
        first, second = before.results
        assert first.status == second.status == EvidenceStatus.MISSING
        assert (
            "outer" in first.reason
            and "inner" in first.reason
            and "omitted" in second.reason
        )
        assert not first.supporting_evidence_ids and not second.supporting_evidence_ids
        revised = GeneratedAnswer(
            query_id=query.query_id,
            answer_id=UUID(int=91),
            claims=[
                AnswerClaim(
                    text=reviewed.shared.GUARD_CLAIM,
                    evidence_ids=[recovered.evidence_id],
                ),
                AnswerClaim(text=reviewed.shared.UNKNOWN_RUNTIME),
            ],
        )
        data.update(
            answer=revised,
            previous_answer=draft,
            propositions=[slot_for(revised, 0, guard), slot_for(revised, 1, runtime)],
        )
        report, args = projection_inputs(data)
        after = project_recovery_results(report, **args)
        assert after.diagnosis.previous_answer_id == before.diagnosis.answer_id
        a, b = after.results
        assert [r.obligation_id for r in after.results] == [
            guard.obligation_id,
            runtime.obligation_id,
        ]
        assert (a.status, a.supporting_evidence_ids, a.reason) == (
            EvidenceStatus.SATISFIED,
            [recovered.evidence_id],
            None,
        )
        assert (
            b.status == EvidenceStatus.MISSING
            and "runtime record missing" in b.reason
            and not b.supporting_evidence_ids
        )
        assert all(r.attempts == [] for r in (*before.results, *after.results))

    @pytest.mark.parametrize(
        "mode", ["partial", "conditional", "conflict", "ambiguous"]
    )
    def test_open_groups_do_not_leak_leaf_support(self, symbols_case, mode):
        data = symbols_case
        a, b, c = data["propositions"]
        if mode == "partial":
            data["propositions"] = [
                a,
                b,
                c.model_copy(
                    update={
                        "links": (c.links[0].model_copy(update={"candidates": ()}),)
                    }
                ),
            ]
        elif mode == "conditional":
            text = data["answer"].claims[0].text
            links = [
                reviewed.assoc(
                    replace(slot.links[0].candidates[0], fragment=text),
                    alternative_group=0,
                )
                for slot in (a, b)
            ]
            data["propositions"] = [
                reviewed.slot(data["query"], data["answer"], 0, 0, text, links),
                c,
            ]
        elif mode == "ambiguous":
            data["propositions"] = [
                a,
                b,
                c.model_copy(
                    update={
                        "links": (
                            c.links[0].model_copy(
                                update={"candidates": c.links[0].candidates * 2}
                            ),
                        )
                    }
                ),
            ]
        else:
            target = k2.RowKey(
                claim_index=c.claim_index,
                ordinal=c.ordinal,
                obligation_id=c.links[0].obligation_id,
            )
            data["propositions"] = [
                a,
                b.model_copy(
                    update={
                        "links": (
                            b.links[0].model_copy(
                                update={"incompatible_with": (target,)}
                            ),
                        )
                    }
                ),
                c,
            ]
        report, args = projection_inputs(data)
        projected = project_recovery_results(report, **args)
        view = report.obligations[-1]
        assert any(row.leaf.supporting_ids for row in view.review.summary.rows)
        assert (
            projected.results[-1].status == EvidenceStatus.MISSING
            and not projected.results[-1].supporting_evidence_ids
        )
        assert view.finding_refs and projected.diagnosis is report

    def test_empty_inventory(self, symbols_case):
        symbols_case.update(obligations=(), propositions=[])
        report, args = projection_inputs(symbols_case)
        assert project_recovery_results(report, **args).results == ()

    @pytest.mark.parametrize(
        "states",
        [
            (),
            ("unavailable",),
            ("unavailable", "unknown"),
            ("unavailable", "unavailable"),
            ("available",),
        ],
    )
    @pytest.mark.parametrize("negative", [False, True])
    def test_runtime_resource_alternatives(self, states, negative):
        report, args = projection_inputs(
            review_fixture(case(runtime=True, negative=negative))
        )
        supplied = runtime_observations(
            report, *(dt.AvailabilityObservation(v) for v in states)
        )
        result = project_recovery_results(report, **args, **supplied)
        assert (
            result.results[-1].status == EvidenceStatus.MISSING
            and result.results[-1].supporting_evidence_ids == []
        )
        assert result.results[-1].attempts == [] and result.results[-1].reason.strip()
        assert (
            result.observations == supplied["availability"]
            and result.references == supplied["references"]
        )
        assert dict(result.runtime_resources) == supplied["runtime_resources"]
        if "unavailable" in states:
            assert "no independent authority" in result.results[-1].reason

    @pytest.mark.parametrize(
        "damage",
        [
            "revision",
            "repo",
            "answer",
            "query",
            "unknown_oid",
            "missing_ref",
            "mixed_jobs",
            "wrong_job",
            "auth_label",
            "contradiction",
        ],
    )
    def test_bad_observations_rejected(self, damage):
        report, args = projection_inputs(review_fixture(case(runtime=True)))
        obs = runtime_observations(
            report,
            dt.AvailabilityObservation.UNKNOWN,
            dt.AvailabilityObservation.UNKNOWN,
        )
        a, b = obs["references"]
        if damage in ("revision", "repo"):
            rev = a.revision.model_copy(
                update={"commit": "a" * 40}
                if damage == "revision"
                else {"repo_id": "other"}
            )
            obs["references"] = (a.model_copy(update={"revision": rev}), b)
        elif damage in ("answer", "query", "unknown_oid"):
            field = {
                "query": "query_id",
                "answer": "answer_id",
                "unknown_oid": "obligation_id",
            }[damage]
            obs["references"] = (a.model_copy(update={field: UUID(int=42)}), b)
        elif damage == "missing_ref":
            obs["references"] = (b,)
        elif damage in ("mixed_jobs", "wrong_job"):
            other = a.resource.model_copy(update={"run_id": "43"})
            obs["runtime_resources"] = {
                a.obligation_id: (other, b.resource)
                if damage == "mixed_jobs"
                else (other,)
            }
        elif damage == "auth_label":
            obs["availability"] = (
                obs["availability"][0].model_copy(
                    update={"provenance": dt.AvailabilityProvenance.AUTHENTICATED}
                ),
            )
        else:
            obs["availability"] += (
                obs["availability"][0].model_copy(
                    update={"observation": dt.AvailabilityObservation.UNAVAILABLE}
                ),
            )
        with pytest.raises(ValueError):
            project_recovery_results(report, **args, **obs)

    @pytest.mark.parametrize(
        "limitation",
        [
            R.EMPTY_SEARCH_NOT_PROOF,
            R.BUDGET_EXHAUSTION_NOT_PROOF,
            R.UNSUPPORTED_SYNTAX,
            R.INCOMPLETE_PERMITTED_INVENTORY,
        ],
    )
    def test_limited_observations(self, limitation):
        report, args = projection_inputs(review_fixture(case(runtime=True)))
        obs = runtime_observations(report, dt.AvailabilityObservation.UNKNOWN)
        (fact,) = obs["availability"]
        obs["availability"] = (
            fact.model_copy(
                update={
                    "provenance": dt.AvailabilityProvenance.INFERRED,
                    "inventory_complete": False,
                    "limitation": limitation,
                }
            ),
        )
        result = project_recovery_results(report, **args, **obs)
        assert (
            result.observations[0].limitation == limitation
            and result.results[-1].status == EvidenceStatus.MISSING
        )
        assert "incomplete" in result.results[-1].reason

    @pytest.mark.parametrize(
        "damage",
        [
            "group_support",
            "query",
            "commit",
            "answer",
            "reordered",
            "forged_finding",
            "lost_secondary",
            "bool_ref",
            "forged_runtime",
        ],
    )
    def test_tampered_diagnosis(self, damage):
        report, args = projection_inputs(review_fixture(case(cited=[(4, 4)])))
        a, b = report.obligations
        if damage in ("group_support", "forged_runtime"):
            target = b if damage == "forged_runtime" else a
            summary = replace(
                target.review.summary,
                state=k2.ReviewState.SUPPORTED,
                supporting_ids=tuple(args["evidence"]),
            )
            replacement = replace(
                target, review=replace(target.review, summary=summary)
            )
            report = replace(
                report,
                obligations=(a, replacement) if target is b else (replacement, b),
            )
        elif damage == "forged_finding":
            report = replace(report, findings=report.findings[1:])
        elif damage in ("lost_secondary", "bool_ref"):
            change = (
                (False, *a.finding_refs[1:])
                if damage == "bool_ref"
                else a.finding_refs[:1]
            )
            report = replace(report, obligations=(replace(a, finding_refs=change), b))
        elif damage == "reordered":
            report = replace(report, obligations=(b, a))
        elif damage == "commit":
            report = replace(
                report, revision=report.revision.model_copy(update={"commit": "a" * 40})
            )
        else:
            report = replace(report, **{damage + "_id": UUID(int=99)})
        with pytest.raises(ValueError):
            project_recovery_results(report, **args)

    def test_prior_history_and_shared_validation(self, symbols_case, monkeypatch):
        from src.eere import diagnosis

        report, args = projection_inputs(symbols_case)
        obligation = report.obligations[0].review.obligation
        eid = next(iter(args["evidence"]))
        attempt = RecoveryAttempt(
            attempt_no=1,
            action=RecoveryAction.READ_SOURCE,
            target="synthetic fixture",
            found_evidence_ids=[eid],
        )
        prior = RecoveryResult(
            obligation_id=obligation.obligation_id,
            status=EvidenceStatus.MISSING,
            attempts=[attempt],
            reason="Earlier evidence gap.",
        )
        scope = dt.Scope(
            query_id=report.query_id,
            revision=report.revision,
            answer_id=report.answer_id,
        )
        history = SuppliedHistory(scope, (prior,))
        checked = []
        validator = diagnosis.validate_recovery_result

        def track(result, ob, query, **kw):
            checked.append((ob.obligation_id, kw["max_recovery_attempts"]))
            return validator(result, ob, query, **kw)

        monkeypatch.setattr(diagnosis, "validate_recovery_result", track)
        projected = project_recovery_results(
            report, **args, history=history, history_budget=1
        )
        assert checked == [(obligation.obligation_id, 1)] + [
            (r.obligation_id, 0) for r in projected.results
        ]
        assert projected.history == history and all(
            not r.attempts for r in projected.results
        )
        prior.attempts.clear()
        assert projected.history.results[0].attempts == [attempt]

    @pytest.mark.parametrize(
        "damage",
        [
            "wrong_scope",
            "wrong_oid",
            "duplicate",
            "budget",
            "negative_budget",
            "bad_found_id",
            "numbering",
        ],
    )
    def test_invalid_history(self, symbols_case, damage):
        report, args = projection_inputs(symbols_case)
        scope = dt.Scope(
            query_id=report.query_id,
            revision=report.revision,
            answer_id=report.answer_id,
        )
        oid = report.obligations[0].review.obligation.obligation_id
        attempt = RecoveryAttempt(
            attempt_no=1,
            action=RecoveryAction.READ_SOURCE,
            target="fixture",
            found_evidence_ids=["f" * 32] if damage == "bad_found_id" else [],
        )
        record = RecoveryResult(
            obligation_id=UUID(int=42) if damage == "wrong_oid" else oid,
            status=EvidenceStatus.MISSING,
            reason="open",
            attempts=[attempt],
        )
        if damage == "numbering":
            record.attempts.append(attempt)
        if damage == "wrong_scope":
            scope = scope.model_copy(update={"answer_id": UUID(int=42)})
        with pytest.raises(ValueError):
            project_recovery_results(
                report,
                **args,
                history=SuppliedHistory(
                    scope, (record, record) if damage == "duplicate" else (record,)
                ),
                history_budget={"negative_budget": -1, "budget": 0}.get(damage, 2),
            )

    def test_observation_contradicts_used_source(self, symbols_case):
        report, args = projection_inputs(symbols_case)
        a, b = report.obligations
        ref = dt.ObservationReference(
            query_id=report.query_id,
            revision=report.revision,
            answer_id=report.answer_id,
            obligation_id=b.review.obligation.obligation_id,
            resource=a.review.summary.supporting_ids[0],
            reference="supplier",
        )
        obs = dt.AvailabilityFact(
            **ref.model_dump(),
            observation=dt.AvailabilityObservation.UNAVAILABLE,
            provenance=dt.AvailabilityProvenance.DECLARED,
            inventory_complete=True,
        )
        with pytest.raises(ValueError, match="contradicts established"):
            project_recovery_results(
                report, **args, availability=[obs], references=[ref]
            )

    @pytest.mark.parametrize(
        "situation,code",
        [
            ("guard_assertion", R.GUARD_ASSERTION_INCOMPLETE),
            ("unsupported", R.UNSUPPORTED_SYNTAX),
            ("unresolved", R.UNRESOLVED_TARGET),
            ("duplicates", R.AMBIGUOUS_OCCURRENCE),
            ("definition", R.MISSING_DEFINITION),
            ("mismatch", R.TARGET_MISMATCH),
            ("irrelevant", R.IRRELEVANT_CITATION),
            ("partial_span", R.INSUFFICIENT_SPAN),
            ("missing_citation", R.MISSING_CITATION),
        ],
    )
    def test_diagnostic_basis_for_missing(self, situation, code):
        if situation == "guard_assertion":
            f, other, data = case()
            (prop,) = data["associations"]
            data["associations"] = [replace(prop, conditions=prop.conditions[:-1])]
        elif situation == "unsupported":
            f, other, data = case("while ready:\n    send()", [], 2)
        else:
            f = Fixture()
            if situation in ("definition", "irrelevant", "partial_span"):
                definition = situation == "definition"
                site = f.loc(11) if definition else f.loc(8, 9)
                data, other = f.handoff(
                    definition=definition,
                    owner=f.file.file_id if definition else f.symbol("dispatch", 7, 15),
                    target=f.symbol("send", 16, 16),
                    site=site,
                    cited=[
                        site
                        if definition
                        else f.loc(1 if situation == "irrelevant" else 8)
                    ],
                )
            else:
                data, other = call_case(
                    f,
                    line=10 if situation == "duplicates" else 8,
                    cited=situation != "missing_citation",
                    resolution="unresolved"
                    if situation == "unresolved"
                    else "resolved",
                )
                if situation == "duplicates":
                    f.edges.append(f.edges[0])
                if situation == "mismatch":
                    (prop,) = data["associations"]
                    data["associations"] = [
                        replace(
                            prop,
                            claimed_symbol_id=f.symbol("other", 18, 18),
                            claimed_qualified_name="other",
                        )
                    ]
        report, args = projection_inputs(review_fixture((f, other, data)))
        projected = project_recovery_results(report, **args)
        view, result = report.obligations[0], projected.results[0]
        assert (
            result.status == EvidenceStatus.MISSING
            and not result.supporting_evidence_ids
            and not result.attempts
        )
        assert projected.diagnosis.findings[view.primary].fact.reason == code
        assert code.value.replace("_", " ") in result.reason

    def test_group_evidence_order_and_no_verification_or_search(self, monkeypatch):
        from src.eere import diagnosis

        report, args = projection_inputs(review_fixture(case(cited=[(3, 4), (1, 2)])))
        expected = list(report.obligations[0].review.summary.supporting_ids)
        assert len(expected) == 2

        def forbidden(*args, **kwargs):
            pytest.fail(
                "initial projection ran a verifier, diagnosis or recovery action"
            )

        monkeypatch.setattr(diagnosis, "diagnose_review", forbidden)
        monkeypatch.setattr(k2, "verify_guard", forbidden)
        monkeypatch.setattr(k2, "verify_proposition", forbidden)
        monkeypatch.setattr(RecoveryAttempt, "__init__", forbidden)
        first = project_recovery_results(report, **args)
        permuted = dict(args, evidence=dict(reversed(tuple(args["evidence"].items()))))
        assert first == project_recovery_results(report, **permuted)
        assert first.results[0].supporting_evidence_ids == expected
        assert report.obligations[0].review.summary.supporting_ids == tuple(expected)

    def test_historical_static_ids_cannot_establish_runtime(self):
        report, args = projection_inputs(review_fixture(case(runtime=True)))
        oid = report.obligations[-1].review.obligation.obligation_id
        claimed = RecoveryResult(
            obligation_id=oid,
            status=EvidenceStatus.SATISFIED,
            supporting_evidence_ids=list(args["evidence"]),
        )
        scope = dt.Scope(
            query_id=report.query_id,
            revision=report.revision,
            answer_id=report.answer_id,
        )
        with pytest.raises(ValueError, match="source evidence cannot satisfy"):
            project_recovery_results(
                report, **args, history=SuppliedHistory(scope, (claimed,))
            )

    def test_one_producer_cannot_speak_for_another(self):
        report, args = projection_inputs(review_fixture(case(runtime=True)))
        supplied = runtime_observations(
            report,
            dt.AvailabilityObservation.UNAVAILABLE,
            dt.AvailabilityObservation.UNKNOWN,
        )
        a, b = supplied["references"]
        alternate = b.resource.model_copy(
            update={"producer": "archive", "run_id": "archived-50"}
        )
        b = b.model_copy(update={"resource": alternate})
        first, second = supplied["availability"]
        supplied.update(
            references=(a, b),
            availability=(first, second.model_copy(update={"resource": alternate})),
            runtime_resources={a.obligation_id: (a.resource, alternate)},
        )
        projected = project_recovery_results(report, **args, **supplied)
        assert projected.results[-1].status == EvidenceStatus.MISSING
        assert projected.references[1].resource == alternate

    def test_mutable_report_inventory_cannot_escape_boundary(self, symbols_case):
        report, args = projection_inputs(symbols_case)
        with pytest.raises(TypeError, match="immutable inventories"):
            project_recovery_results(
                replace(report, obligations=list(report.obligations)), **args
            )


class TestK34:
    def test_same_line_occurrences_remain_ambiguous_on_replay(self):
        fixture = Fixture()
        data, other = call_case(fixture, line=10)
        fixture.edges.append(fixture.edges[0])
        replay_inputs = review_fixture((fixture, other, data))
        report, args = projection_inputs(replay_inputs)
        view = report.obligations[0]
        fact = report.findings[view.primary].fact
        assert fact.reason is R.AMBIGUOUS_OCCURRENCE
        assert fact.source_spellings == ("send", "send")
        assert len(fact.graph_candidates) == 2
        assert fact.graph_candidates[0] == fact.graph_candidates[1]
        first = project_recovery_results(report, **args)
        (result,) = first.results
        assert result.status is EvidenceStatus.MISSING
        assert result.supporting_evidence_ids == result.attempts == []
        replay, replay_args = projection_inputs(replay_inputs)
        assert replay.findings == report.findings
        assert project_recovery_results(replay, **replay_args) == first

    @pytest.mark.parametrize("mode", ["correct", "swapped_guards", "negative_runtime"])
    def test_billing_replay_with_previous_results(
        self,
        query,
        graph,
        sources,
        call,
        draft,
        initial_evidence,
        recovered,
        mode,
        monkeypatch,
    ):
        def unexpected_attempt(*args, **kwargs):
            pytest.fail("A replay constructed a recovery attempt")

        monkeypatch.setattr(RecoveryAttempt, "__init__", unexpected_attempt)
        data = dict(
            graph | sources,
            query=query,
            answer=draft,
            relationships=[call],
            evidence={item.evidence_id: item for item in (initial_evidence, recovered)},
        )
        guard, runtime = generate_obligations(query, files=data["files"], draft=draft)

        def slot_for(answer, index, obligation, conditions):
            fragment = answer.claims[index].text
            prop = reviewed.GuardProposition(
                answer.answer_id,
                index,
                obligation.obligation_id,
                fragment,
                call.source_id,
                call.site,
                "send",
                conditions,
            )
            return reviewed.slot(
                query, answer, index, 0, fragment, [reviewed.assoc(prop)]
            )

        data["propositions"] = [slot_for(draft, 0, guard, tuple(call.conditions))]
        before, before_args = projection_inputs(data)
        initial = project_recovery_results(before, **before_args)
        assert [result.status for result in initial.results] == [
            EvidenceStatus.MISSING
        ] * 2
        assert [
            (finding.fact.position, finding.fact.missing_lines)
            for finding in before.findings
            if isinstance(finding.fact, dt.GuardGap)
        ] == [(GuardPosition.OUTER, (2,)), (GuardPosition.INNER, (3,))]
        assert (
            before.findings[before.obligations[1].primary].kind is FindingKind.OMITTED
        )

        conditions = tuple(call.conditions)
        guard_claim = reviewed.shared.GUARD_CLAIM
        if mode == "swapped_guards":
            conditions = conditions[::-1]
            guard_claim = "send() requires approved before ready."
        runtime_claim = (
            "The last job did not call send()."
            if mode == "negative_runtime"
            else "The last job called send()."
        )
        revised = GeneratedAnswer(
            query_id=query.query_id,
            answer_id=UUID(int=910),
            claims=[
                AnswerClaim(text=guard_claim, evidence_ids=[recovered.evidence_id]),
                AnswerClaim(text=runtime_claim, evidence_ids=[recovered.evidence_id]),
            ],
        )
        data.update(
            answer=revised,
            previous_answer=draft,
            propositions=[
                slot_for(revised, 0, guard, conditions),
                slot_for(revised, 1, runtime, ()),
            ],
        )
        history = SuppliedHistory(
            dt.Scope(
                query_id=query.query_id,
                revision=query.revision,
                answer_id=draft.answer_id,
            ),
            tuple(
                RecoveryResult.model_validate_json(result.model_dump_json())
                for result in initial.results
            ),
        )
        report, args = projection_inputs(data)
        observations = runtime_observations(
            report, dt.AvailabilityObservation.UNAVAILABLE
        )
        projection = project_recovery_results(
            report, **args, history=history, **observations
        )
        assert projection.history == history
        assert projection.diagnosis.previous_answer_id == draft.answer_id
        assert projection.diagnosis.answer_id == revised.answer_id
        assert projection.observations == observations["availability"]
        assert [item.review.obligation for item in report.obligations] == [
            guard,
            runtime,
        ]
        assert all(
            item.review.trace.revision == query.revision for item in report.claims
        )
        assert tuple(
            c.evidence.evidence_id for c in report.claims[1].review.trace.citations
        ) == (recovered.evidence_id,)
        guard_result, runtime_result = projection.results
        assert runtime_result.status is EvidenceStatus.MISSING
        assert runtime_result.supporting_evidence_ids == []
        assert (
            report.findings[report.obligations[1].primary].fact.reason
            is R.RUNTIME_RECORD_MISSING
        )
        if mode == "swapped_guards":
            assert guard_result.status is EvidenceStatus.MISSING
            assert (
                report.findings[report.obligations[0].primary].fact.difference
                == "order_or_multiplicity"
            )
        else:
            assert guard_result.status is EvidenceStatus.SATISFIED
            assert guard_result.supporting_evidence_ids == [recovered.evidence_id]
        for result, obligation in zip(
            projection.results, (guard, runtime), strict=True
        ):
            decoded = RecoveryResult.model_validate_json(result.model_dump_json())
            assert decoded == result and decoded.attempts == []
            validate_recovery_result(
                decoded,
                obligation,
                query,
                max_recovery_attempts=0,
                evidence=data["evidence"],
                files=data["files"],
                source_texts=data["source_texts"],
            )

        replay_data = dict(
            data,
            propositions=data["propositions"][::-1],
            evidence=dict(reversed(tuple(data["evidence"].items()))),
        )
        replay, replay_args = projection_inputs(replay_data)
        assert replay == report
        assert replay.findings == report.findings
        assert (
            project_recovery_results(
                replay, **replay_args, history=history, **observations
            )
            == projection
        )

    @pytest.mark.parametrize(
        "mode", ["verified", "conditional", "ambiguous", "conflicting"]
    )
    def test_definition_and_call_group_replay(self, symbols_case, mode):
        data = symbols_case
        definition, target, other = data["propositions"]
        if mode == "conditional":
            fragment = data["answer"].claims[0].text
            links = [
                reviewed.assoc(
                    replace(s.links[0].candidates[0], fragment=fragment),
                    alternative_group=7,
                )
                for s in (target, definition)
            ]
            data["propositions"] = [
                reviewed.slot(data["query"], data["answer"], 0, 0, fragment, links),
                other,
            ]
        elif mode == "ambiguous":
            link = target.links[0]
            data["propositions"] = [
                definition,
                target.model_copy(
                    update={
                        "links": (
                            link.model_copy(update={"candidates": link.candidates * 2}),
                        ),
                    }
                ),
                other,
            ]
        elif mode == "conflicting":
            key = k2.RowKey(
                claim_index=other.claim_index,
                ordinal=other.ordinal,
                obligation_id=other.links[0].obligation_id,
            )
            link = target.links[0].model_copy(update={"incompatible_with": (key,)})
            data["propositions"] = [
                definition,
                target.model_copy(update={"links": (link,)}),
                other,
            ]

        report, args = projection_inputs(data)
        outcome = project_recovery_results(report, **args)
        source, call_target = outcome.results
        assert [o.review.obligation.kind.value for o in report.obligations] == [
            "source_definition",
            "call_target",
        ]
        assert source.status is (
            EvidenceStatus.MISSING
            if mode == "conditional"
            else EvidenceStatus.SATISFIED
        )
        assert call_target.status is (
            EvidenceStatus.SATISFIED if mode == "verified" else EvidenceStatus.MISSING
        )
        call_rows = report.obligations[1].review.summary.rows
        assert any(row.leaf.supporting_ids for row in call_rows)
        assert all(result.attempts == [] for result in outcome.results)
        if mode == "conditional":
            assert any(
                row.leaf.supporting_ids and not row.supported for row in call_rows
            )
        elif mode == "ambiguous":
            assert any(
                fact.reason is R.AMBIGUOUS_ASSOCIATION
                for row in call_rows
                for fact in row.leaf.diagnostics
            )
        elif mode == "conflicting":
            assert (
                report.findings[report.obligations[1].primary].kind
                is FindingKind.CONFLICT
            )
        replay, replay_args = projection_inputs(
            dict(data, propositions=data["propositions"][::-1])
        )
        assert project_recovery_results(replay, **replay_args) == outcome

    @pytest.mark.parametrize(
        "damage, error",
        [
            ("stale_answer", "identity"),
            ("stale_revision", "identity"),
            ("evidence_map", "misindexed evidence"),
            ("forged_support", "diagnosis and source review disagree"),
            ("history_revision", "history belongs"),
            ("history_answer", "history belongs"),
        ],
    )
    def test_replay_rejects_tampering(self, symbols_case, damage, error):
        report, args = projection_inputs(symbols_case)
        original = project_recovery_results(report, **args)
        revision = report.revision.model_copy(update={"commit": "b" * 40})
        other_id = UUID(int=911)
        if damage == "stale_answer":
            args["answer"] = args["answer"].model_copy(update={"answer_id": other_id})
        elif damage == "stale_revision":
            args["query"] = args["query"].model_copy(update={"revision": revision})
        elif damage == "evidence_map":
            args["evidence"] = {"b" * 32: next(iter(args["evidence"].values()))}
        elif damage == "forged_support":
            first, second = report.obligations
            forged = replace(first.review.summary, supporting_ids=("b" * 32,))
            report = replace(
                report,
                obligations=(
                    replace(first, review=replace(first.review, summary=forged)),
                    second,
                ),
            )
        else:
            scope = dt.Scope(
                query_id=report.query_id,
                revision=revision if damage == "history_revision" else report.revision,
                answer_id=other_id if damage == "history_answer" else report.answer_id,
            )
            args["history"] = SuppliedHistory(scope, original.results)
        with pytest.raises(ValueError, match=error):
            project_recovery_results(report, **args)
