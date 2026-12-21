"""Authored answer fixtures at the independent native V2 review boundary."""

from copy import copy
from dataclasses import replace
from uuid import uuid4

import pytest

from src.eere.replay_v2 import AdmissionError, lookup_occurrence_v2
from src.eere.verification_v2 import DecisionV2, ReasonCodeV2
from src.schemas.code import BranchKind
from src.schemas.generation import validate_answer
from src.schemas.recovery import ObligationKind
from tests.eere import test_call_target_v2 as calls
from tests.eere import test_guard_verification_v2 as guards

call_history = calls.history
guard_history = guards.history


def _target(history, citations, *, ordinal=0, target_path="notifications.py"):
    return calls.target_case(
        history,
        ordinal=ordinal,
        source="notify()" if ordinal == 0 else "other_notify()",
        selector="notify" if ordinal == 0 else "other_notify",
        coords=(3, 0, 3, 8) if ordinal == 0 else (3, 10, 3, 24),
        target=calls.symbol(history[3], target_path, 1, "send_email"),
        name="send_email",
        citations=citations,
    )


def _validate_structure(case):
    assert (
        validate_answer(
            case.answer,
            case.query,
            evidence=case.evidence,
            files={row.file_id: row.to_shared() for row in case.artifact.content.files},
            source_texts=case.artifact.content.source_texts,
        )
        is None
    )


@pytest.mark.parametrize("citations", ["both", "call", "definition"])
def test_structurally_valid_answer_requires_claim_local_call_site(
    call_history, citations
):
    pin = call_history[3]
    site = calls.citation(pin.file_id_for("app.py"), 3)
    definition = calls.citation(pin.file_id_for("notifications.py"), 1)
    case = _target(
        call_history,
        {"both": (definition, site), "call": (site,), "definition": (definition,)}[
            citations
        ],
    )
    _validate_structure(case)
    _, _, verifier = calls.registered(case)
    result = calls.verify(verifier, case)
    if citations == "definition":
        assert result.decision is DecisionV2.INSUFFICIENT
        assert result.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING
        assert result.missing_spans == (case.occurrence.call_span,)
    else:
        assert result.decision is DecisionV2.SUPPORTED
        assert result.supporting_ids == (site.evidence_id,)
        assert not result.missing_spans


@pytest.mark.parametrize("variant", ["complete", "site_only", "wrong_order"])
def test_authored_guard_answer_requires_order_polarity_and_headers(
    guard_history, variant
):
    case = guards.build_case(
        guard_history,
        3,
        "inner_else",
        (7,) if variant == "site_only" else (7, 6, 4, 2),
        text="The call requires ready, then takes the false branch of approved.",
    )
    assert tuple(row.branch for row in case.prop.expected_guards) == (
        BranchKind.IF_TRUE,
        BranchKind.IF_FALSE,
    )
    if variant == "wrong_order":
        guards.change(case, expected_guards=case.prop.expected_guards[::-1])
    _validate_structure(case)
    _, _, verifier = guards.registered(case)
    result = guards.verify(verifier, case)
    assert result.claim.answer_id == case.answer.answer_id
    assert (
        result.reason_code
        is {
            "complete": ReasonCodeV2.GUARDS_CORROBORATED,
            "site_only": ReasonCodeV2.REQUIRED_CITATION_MISSING,
            "wrong_order": ReasonCodeV2.GUARD_SEQUENCE_MISMATCH,
        }[variant]
    )
    assert [span.start_line for span in result.missing_spans] == (
        [2, 4, 6] if variant == "site_only" else []
    )


def test_same_physical_line_citation_keeps_two_distinct_native_calls(call_history):
    site = calls.citation(call_history[3].file_id_for("app.py"), 3)
    left = _target(call_history, (site,))
    right = _target(call_history, (site,), ordinal=1, target_path="alternate.py")
    assert left.occurrence.call_span != right.occurrence.call_span
    assert left.target != right.target
    results = [calls.verify(calls.registered(case)[2], case) for case in (left, right)]
    assert [value.occurrence_id for value in results] == [left.identity, right.identity]
    assert all(value.supporting_ids == (site.evidence_id,) for value in results)


def test_two_original_alternatives_are_kept_without_promoting_either(call_history):
    old = call_history[3]
    targets = {calls.symbol(old, "app.py", line, "choose") for line in (9, 11)}
    for target in targets:
        case = calls.target_case(
            call_history,
            ordinal=5,
            source="choose()",
            selector="choose",
            coords=(12, 0, 12, 8),
            target=target,
            name="choose",
        )
        native = lookup_occurrence_v2(
            case.handle,
            case.identity,
            authority=case.auth,
            scope=case.auth.scope,
            artifact=case.artifact,
        )
        assert set(native.native_resolution.candidate_ids) == targets
        assert len(native.native_resolution.candidate_ids) == 2
        assert native.native_resolution.target_id is None
        result = calls.verify(calls.registered(case)[2], case)
        assert result.reason_code is ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED
        assert result.supporting_ids == ()


@pytest.mark.parametrize("substitution", ["answer", "query", "revision", "artifact"])
def test_review_rejects_cross_scope_substitution(call_history, substitution):
    case = _target(call_history, None)
    _, _, verifier = calls.registered(case)
    if substitution == "answer":
        change = {"answer": case.answer.model_copy(update={"answer_id": uuid4()})}
    elif substitution == "query":
        change = {"query": case.query.model_copy(update={"query_id": uuid4()})}
    elif substitution == "revision":
        change = {"query": case.query.model_copy(update={"revision": call_history[4]})}
    else:
        foreign = replace(
            case.auth,
            producer_config=replace(
                case.auth.producer_config, implementation_commit="b" * 40
            ),
        )
        foreign_handle = foreign.admit_fresh()
        assert (
            foreign.admitted_graph(foreign_handle, scope=foreign.scope).fingerprint
            != case.artifact.fingerprint
        )
        change = {"graph": foreign_handle}
    with pytest.raises(
        (AdmissionError, ValueError), match="binding differs|Unknown or revoked"
    ):
        calls.verify(verifier, case, **change)


@pytest.mark.parametrize("state", ["stale", "expired", "revoked", "copied", "foreign"])
def test_live_independent_admission_is_required(call_history, state):
    now = [0]
    auth = replace(call_history[0], ttl_ns=10, _clock=lambda: now[0])
    handle = auth.admit_fresh()
    history = (
        auth,
        handle,
        auth.admitted_graph(handle, scope=auth.scope),
        *call_history[3:],
    )
    case = _target(history, None)
    _, _, verifier = calls.registered(case)
    if state == "stale":
        auth.revoke(handle, scope=auth.scope)
        handle = auth.admit_fresh()
    elif state == "expired":
        now[0] = 10
    elif state == "revoked":
        auth.revoke(handle, scope=auth.scope)
    elif state == "copied":
        handle = copy(handle)
    else:
        handle = replace(auth).admit_fresh()
    with pytest.raises(AdmissionError, match="No live|Expired|Unknown or revoked"):
        calls.verify(verifier, case, graph=handle)


def test_source_quote_cannot_register_itself_or_prove_runtime(call_history):
    case = _target(call_history, None)
    quote = "Source excerpt: notify(); other_notify()"
    case.answer.claims[0] = case.answer.claims[0].model_copy(update={"text": quote})
    calls.change_assertion(
        case, claim=replace(case.binding, fragment=quote, claim_end=len(quote))
    )
    _validate_structure(case)
    writer, reader, verifier = calls.provision(case.auth)
    with pytest.raises(AdmissionError, match="registrar"):
        reader.register_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.review,
            graph=case.handle,
            evidence=case.evidence,
            reviewed_scope=case.scope,
        )
    with pytest.raises(AdmissionError, match="No live"):
        calls.verify(verifier, case)
    runtime = case.obligation.model_copy(
        update={"kind": ObligationKind.RUNTIME_OBSERVATION}
    )
    with pytest.raises(ValueError):
        writer.register_reviewed(
            case.query,
            case.answer,
            runtime,
            case.review,
            graph=case.handle,
            evidence=case.evidence,
            reviewed_scope=case.scope,
        )
    with pytest.raises(ValueError, match="call-target obligation"):
        calls.verify(verifier, case, obligation=runtime)
