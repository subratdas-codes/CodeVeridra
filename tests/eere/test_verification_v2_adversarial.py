"""K2.V2.5 Adversarial verification of trust boundaries, cross-process isolation,
and semantic verification integrity.

These tests independently challenge the approved K2 V2 architecture without
modifying any production code. They expose genuine defects if present and
verify that the enforcement invariants hold under adversarial conditions.
"""

import copy
import json
import multiprocessing
import os
import pickle
from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType, SimpleNamespace
from uuid import uuid4

import pytest

from src.eere.call_target_v2 import CallTargetVerifierV2
from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    ReplayedGraphEvidenceV2,
    admit_replayed_graph_v2,
    lookup_occurrence_v2,
)
from src.eere.verification_v2 import (
    AssertionIntakeV2,
    ClaimBindingV2,
    DecisionV2,
    JudgmentV2,
    OccurrenceAssertionV2,
    PropositionV2,
    ReasonCodeV2,
    ReviewedAssertionV2,
    ReviewedObligationScopeV2,
)
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    RevisionV1,
    SourceFragmentV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.schemas.code import BranchKind, SymbolKind, symbol_id_for
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind, Resolution
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceLocation
from tests.eere import test_call_target_v2 as target_fixtures
from tests.eere import test_guard_verification_v2 as guard_fixtures
from tests.eere import test_replay_v2 as replay_fixtures
from tests.eere.test_verification_v2 import citation, structural
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration
from tests.knowledge_graph.test_graph_evidence_replay import promote_singleton, seal

replay_history = replay_fixtures.history
semantic_target_history = target_fixtures.history
semantic_guard_history = guard_fixtures.history

# =====================================================================
# Test Fixtures
# =====================================================================

SCOPE_ADV = "adversarial-verification"

SOURCE_ADV = (
    "def send(): pass\n"
    "def process():\n"
    "    if flag:\n"
    "        send()\n"
    "    else:\n"
    "        missing()\n"
    "    if ready:\n"
    "        send()\n"
)


@pytest.fixture(scope="module")
def adv_history(tmp_path_factory):
    """Base history with multiple files for cross-artifact substitution tests."""
    root = tmp_path_factory.mktemp("adv-history")
    files = {
        "app.py": SOURCE_ADV,
        "lib.py": "def send(): pass\n",
    }
    old = commit_fixture(root, files)
    write_files(root, {"app.py": "newer()\n"})
    git(root, "add", "app.py")
    git(root, "commit", "-m", "newer fixture")
    newer = CommitRef(repo_id=old.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty_worktree()\n"})
    authority = ReplayAuthorityV2(
        RevisionV1.from_shared(old), configuration(), root, root, SCOPE_ADV
    )
    original = authority.rebuild()
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
    return root, old, newer, authority, original, candidate


@pytest.fixture(scope="module")
def admitted_adv(adv_history):
    _, _, _, authority, _, candidate = adv_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    return authority, handle, authority.admitted_graph(handle, scope=SCOPE_ADV)


@pytest.fixture(scope="module")
def call_target_history(tmp_path_factory):
    """History for call-target adversarial tests."""
    root = tmp_path_factory.mktemp("adv-call-target-history")
    old = commit_fixture(
        root,
        {
            "app.py": SOURCE_ADV,
            "notifications.py": "def send(): pass\r\n",
        },
    )
    write_files(root, {"app.py": "other()\n"})
    git(root, "add", "app.py")
    git(root, "commit", "-m", "newer")
    newer = CommitRef(repo_id=old.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty()\n"})
    authority = ReplayAuthorityV2(
        RevisionV1.from_shared(old), configuration(), root, root, SCOPE_ADV
    )
    original = authority.rebuild()
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    return (
        authority,
        handle,
        authority.admitted_graph(handle, scope=SCOPE_ADV),
        old,
        newer,
    )


def symbol(revision: RevisionV1, path: str, line: int, name: str):
    location = SourceLocation(
        file_id=revision.to_shared().file_id_for(path), start_line=line, end_line=line
    )
    return symbol_id_for(location, SymbolKind.FUNCTION, name)


def make_citation(revision: RevisionV1, file_id: str, line: int):
    loc = SourceLocation(file_id=file_id, start_line=line, end_line=line)
    return SourceEvidence(evidence_id=evidence_id_for(loc), location=loc)


def _build_assertion_fixture(admitted_adv):
    """Build a standard assertion fixture for adversarial tests."""
    authority, handle, graph = admitted_adv
    pin = graph.content.revision
    fid = pin.to_shared().file_id_for("app.py")
    calls = [r for r in graph.content.records if r.identity[0] is RelationKind.CALLS]
    first = calls[0]
    anchor = SourceFragmentV1(first.call.source.span, first.call.source.text)
    query = UserQuery(
        query_id=uuid4(),
        revision=pin.to_shared(),
        text="Which function does process() call?",
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.CALL_TARGET,
    )
    evidence = {
        make_citation(
            pin, fid, first.call.source.span.start_line
        ).evidence_id: make_citation(pin, fid, first.call.source.span.start_line)
    }
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[
            AnswerClaim(
                text="process() calls send().",
                evidence_ids=list(evidence),
            )
        ],
    )
    binding = ClaimBindingV2(
        query.query_id,
        pin,
        answer.answer_id,
        0,
        0,
        len("process() calls send()."),
        "process() calls send().",
        obligation.obligation_id,
    )
    occurrence = OccurrenceAssertionV2(
        first.identity,
        first.call.source.span,
        first.context.lexical_owner_id,
        first.context.body_owner_id,
        first.context.definition_field,
        first.context.execution_context,
        structural("send"),
    )
    target_id = symbol(pin, "app.py", 1, "send")
    prop = PropositionV2(binding, occurrence, target_id, "send")
    review = ReviewedAssertionV2(prop, "reviewer", "v1", (anchor,))
    scope = ReviewedObligationScopeV2(
        query.query_id,
        pin,
        obligation.obligation_id,
        obligation.requirement,
        obligation.kind,
        first.identity,
        None,
        None,
        (anchor,),
        "scope-reviewer",
        "v1",
    )
    registrar, reader = AssertionIntakeV2.provision(authority, scope=SCOPE_ADV)
    registrar.register_reviewed(
        query,
        answer,
        obligation,
        review,
        graph=handle,
        evidence=evidence,
        reviewed_scope=scope,
    )
    return SimpleNamespace(
        authority=authority,
        handle=handle,
        graph=graph,
        query=query,
        answer=answer,
        obligation=obligation,
        binding=binding,
        prop=prop,
        review=review,
        scope=scope,
        evidence=evidence,
        reader=reader,
        registrar=registrar,
        pin=pin,
        fid=fid,
        first=first,
        anchor=anchor,
    )


@pytest.fixture
def assertion_case(admitted_adv):
    return _build_assertion_fixture(admitted_adv)


def _build_call_target_case(call_target_history):
    """Build a call-target verification case."""
    authority, handle, graph, old, newer = call_target_history
    pin = graph.content.revision
    fid = pin.to_shared().file_id_for("app.py")
    calls = [r for r in graph.content.records if r.identity[0] is RelationKind.CALLS]
    first = calls[0]
    anchor = SourceFragmentV1(first.call.source.span, first.call.source.text)
    query = UserQuery(
        query_id=uuid4(),
        revision=pin.to_shared(),
        text="Which target does the first call resolve to?",
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.CALL_TARGET,
    )
    evidence = {
        make_citation(
            pin, fid, first.call.source.span.start_line
        ).evidence_id: make_citation(pin, fid, first.call.source.span.start_line)
    }
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[
            AnswerClaim(text="It resolves to send().", evidence_ids=list(evidence))
        ],
    )
    binding = ClaimBindingV2(
        query.query_id,
        pin,
        answer.answer_id,
        0,
        0,
        len("It resolves to send()."),
        "It resolves to send().",
        obligation.obligation_id,
    )
    occurrence = OccurrenceAssertionV2(
        first.identity,
        first.call.source.span,
        first.context.lexical_owner_id,
        first.context.body_owner_id,
        first.context.definition_field,
        first.context.execution_context,
        structural("send"),
    )
    target_id = symbol(pin, "app.py", 1, "send")
    prop = PropositionV2(binding, occurrence, target_id, "send")
    review = ReviewedAssertionV2(prop, "reviewer", "v1", (anchor,))
    scope = ReviewedObligationScopeV2(
        query.query_id,
        pin,
        obligation.obligation_id,
        obligation.requirement,
        obligation.kind,
        first.identity,
        target_id,
        "send",
        (anchor,),
        "scope-reviewer",
        "v1",
    )
    registrar, reader = AssertionIntakeV2.provision(authority, scope=authority.scope)
    registrar.register_reviewed(
        query,
        answer,
        obligation,
        review,
        graph=handle,
        evidence=evidence,
        reviewed_scope=scope,
    )
    verifier = CallTargetVerifierV2(
        authority=authority, reader=reader, scope=authority.scope
    )
    return SimpleNamespace(
        authority=authority,
        handle=handle,
        graph=graph,
        old=old,
        newer=newer,
        query=query,
        answer=answer,
        obligation=obligation,
        binding=binding,
        prop=prop,
        review=review,
        scope=scope,
        evidence=evidence,
        reader=reader,
        registrar=registrar,
        verifier=verifier,
        first=first,
        anchor=anchor,
        target_id=target_id,
        fid=fid,
        pin=pin,
    )


@pytest.fixture
def call_target_case(call_target_history):
    return _build_call_target_case(call_target_history)


# =====================================================================
# 1. ADVERSARIAL ADMISSION VERIFICATION
# =====================================================================


def test_admission_rejects_fabricated_handle(adv_history):
    """A fabricated ReplayedGraphEvidenceV2 must not establish admission."""
    _, _, _, authority, _, _ = adv_history
    fake = ReplayedGraphEvidenceV2()
    with pytest.raises(AdmissionError, match="Unknown or revoked"):
        authority.admitted_graph(fake, scope=SCOPE_ADV)


def test_admission_rejects_copied_handle(admitted_adv):
    """Copy.copy/deepcopy of an issued handle must be rejected."""
    authority, handle, graph = admitted_adv
    for copied in (copy.copy(handle), copy.deepcopy(handle)):
        assert copied is not handle
        with pytest.raises(AdmissionError, match="Unknown or revoked"):
            authority.admitted_graph(copied, scope=SCOPE_ADV)
    assert authority.admitted_graph(handle, scope=SCOPE_ADV) is graph


def test_admission_rejects_foreign_authority_handle(admitted_adv):
    """A handle from a different authority instance must be rejected."""
    authority, handle, graph = admitted_adv
    other_auth = replace(authority)
    with pytest.raises(AdmissionError, match="Unknown or revoked"):
        other_auth.admitted_graph(handle, scope=SCOPE_ADV)
    assert authority.admitted_graph(handle, scope=SCOPE_ADV) is graph


def test_admission_rejects_wrong_scope(admitted_adv):
    """Wrong orchestration scope must be rejected before any lookup."""
    authority, handle, _ = admitted_adv
    with pytest.raises(AdmissionError, match="process or scope"):
        authority.admitted_graph(handle, scope="wrong-scope")


def test_admission_rejects_expired_admission(adv_history):
    """Expired admission must be rejected."""
    _, old, _, authority, _, candidate = adv_history
    now = [10]
    authority = ReplayAuthorityV2(
        RevisionV1.from_shared(old),
        configuration(),
        authority.local_root,
        authority.allowed_root,
        SCOPE_ADV,
        ttl_ns=20,
        _clock=lambda: now[0],
    )
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    now[0] = 30
    with pytest.raises(AdmissionError, match="Expired"):
        authority.admitted_graph(handle, scope=SCOPE_ADV)


def test_admission_rejects_revoked_admission(adv_history):
    """Revoked admission must be rejected."""
    _, _, _, authority, _, candidate = adv_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    authority.revoke(handle, scope=SCOPE_ADV)
    with pytest.raises(AdmissionError, match="revoked"):
        authority.admitted_graph(handle, scope=SCOPE_ADV)


def test_admission_rejects_cross_artifact_substitution(adv_history):
    """A handle from one artifact cannot authorize a different artifact."""
    _, _, _, authority, original, candidate = adv_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    graph = authority.admitted_graph(handle, scope=SCOPE_ADV)
    assert graph is not original
    assert graph.fingerprint == original.fingerprint
    with pytest.raises(AdmissionError, match="Artifact is not the graph bound"):
        lookup_occurrence_v2(
            handle,
            graph.content.records[0].identity,
            authority=authority,
            scope=SCOPE_ADV,
            artifact=original,
        )


def test_admission_rejects_modified_content_with_recomputed_fingerprint(replay_history):
    _, old, _, authority, original, _ = replay_history
    wire = json.loads(canonical_graph_evidence_v1(original))
    record = next(
        item
        for item in wire["content"]["records"]
        if item["call"] and item["call"]["callee"]["text"] == "choice"
    )
    promote_singleton({"content": {"records": [record]}})
    forged = decode_graph_evidence_v1(seal(wire))
    assert forged.content.revision.to_shared() == old
    assert forged.content.producer_config == original.content.producer_config
    assert forged.fingerprint != original.fingerprint
    with pytest.raises(ValueError, match="canonical content"):
        admit_replayed_graph_v2(forged, authority=authority)


def test_admission_rejects_caller_selected_expected_fingerprint(adv_history):
    _, _, _, authority, _, candidate = adv_history
    with pytest.raises(
        TypeError, match="unexpected keyword argument 'expected_fingerprint'"
    ):
        admit_replayed_graph_v2(
            candidate, authority=authority, expected_fingerprint=candidate.fingerprint
        )
    with pytest.raises(ValueError, match="fingerprint/content mismatch"):
        admit_replayed_graph_v2(
            replace(candidate, fingerprint="0" * 64), authority=authority
        )


def test_admission_rejects_unauthorized_producer_config(adv_history):
    """Unauthorized producer configuration must be rejected."""
    _, _, _, authority, _, candidate = adv_history
    wrong_profile = replace(
        candidate.content.producer_config, implementation_commit="b" * 40
    )
    forged = replace(
        candidate, content=replace(candidate.content, producer_config=wrong_profile)
    )
    with pytest.raises(AdmissionError, match="authorized pin or profile"):
        admit_replayed_graph_v2(forged, authority=authority)


def test_independently_sealed_newer_and_foreign_graphs_fail_pinned_admission(
    adv_history, replay_history
):
    root, _, newer, authority, original, _ = adv_history
    newer_authority = ReplayAuthorityV2(
        RevisionV1.from_shared(newer), configuration(), root, root, SCOPE_ADV
    )
    newer_candidate = decode_graph_evidence_v1(
        canonical_graph_evidence_v1(newer_authority.rebuild())
    )
    other = replay_history[3]
    foreign_authority = replace(
        other, revision=replace(other.revision, repo_id="foreign-repo")
    )
    foreign_candidate = decode_graph_evidence_v1(
        canonical_graph_evidence_v1(foreign_authority.rebuild())
    )
    assert foreign_authority.local_root != root
    assert newer_candidate.content.revision.to_shared() == newer
    assert newer_candidate.content.revision != original.content.revision
    assert foreign_candidate.content.revision != original.content.revision
    assert (
        foreign_candidate.content.revision.repo_id != original.content.revision.repo_id
    )
    for other in (newer_candidate, foreign_candidate):
        with pytest.raises(AdmissionError, match="authorized pin or profile"):
            admit_replayed_graph_v2(other, authority=authority)


def test_admission_rejects_serialized_reconstructed_handle(admitted_adv):
    authority, handle, graph = admitted_adv
    reconstructed = pickle.loads(pickle.dumps(handle))
    assert type(reconstructed) is type(handle)
    assert reconstructed is not handle
    with pytest.raises(AdmissionError, match="Unknown or revoked"):
        authority.admitted_graph(reconstructed, scope=SCOPE_ADV)
    assert authority.admitted_graph(handle, scope=SCOPE_ADV) is graph


def _child_admission(connection, root, revision, handle, payload):
    """Windows spawn starts a fresh interpreter and transports the empty handle."""
    with connection:
        authority = ReplayAuthorityV2(revision, configuration(), root, root, SCOPE_ADV)
        try:
            authority.admitted_graph(handle, scope=SCOPE_ADV)
        except AdmissionError as error:
            candidate = decode_graph_evidence_v1(payload)
            fresh = admit_replayed_graph_v2(candidate, authority=authority)
            fingerprint = authority.admitted_graph(fresh, scope=SCOPE_ADV).fingerprint
            connection.send((os.getpid(), str(error), fingerprint))
        else:
            raise AssertionError("Foreign admission was accepted")


def test_admission_rejects_cross_process_admission_reuse(admitted_adv):
    authority, handle, graph = admitted_adv
    context = multiprocessing.get_context("spawn")
    recv, send = context.Pipe(duplex=False)
    process = context.Process(
        target=_child_admission,
        args=(
            send,
            authority.local_root,
            authority.revision,
            handle,
            canonical_graph_evidence_v1(graph),
        ),
    )
    with recv, send:
        process.start()
        send.close()
        try:
            assert recv.poll(45), "Spawned replay process did not report"
            child_pid, rejection, fingerprint = recv.recv()
            process.join(10)
            assert process.exitcode == 0
            assert child_pid != os.getpid()
            assert rejection == "Unknown or revoked replay admission"
            assert fingerprint == graph.fingerprint
        finally:
            if process.is_alive():
                process.terminate()
                process.join(10)
            process.close()
    assert authority.admitted_graph(handle, scope=SCOPE_ADV) is graph


def test_admission_rejects_invalid_combined_with_correct_evidence(admitted_adv):
    """Invalid admission combined with otherwise correct evidence must fail."""
    authority, _, graph = admitted_adv
    fake = ReplayedGraphEvidenceV2()
    identity = graph.content.records[0].identity
    with pytest.raises(AdmissionError, match="Unknown or revoked"):
        lookup_occurrence_v2(
            fake, identity, authority=authority, scope=SCOPE_ADV, artifact=graph
        )


def test_admission_distinguishes_integrity_from_authenticity(admitted_adv):
    authority, handle, graph = admitted_adv
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(graph))
    assert candidate.fingerprint == graph.fingerprint
    with pytest.raises(
        AdmissionError, match="Expected an issued replay admission handle"
    ):
        authority.admitted_graph(candidate, scope=SCOPE_ADV)
    assert authority.admitted_graph(handle, scope=SCOPE_ADV) is graph


# =====================================================================
# 2. ADVERSARIAL ASSERTION AND OBLIGATION VERIFICATION
# =====================================================================


def test_assertion_rejects_forged_reviewed_assertion(assertion_case):
    case = assertion_case
    forged = replace(case.review)
    _, unprovisioned_reader = AssertionIntakeV2.provision(
        case.authority, scope=SCOPE_ADV
    )
    assert forged == case.review
    with pytest.raises(AdmissionError, match="No live reviewed assertion"):
        unprovisioned_reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            forged.assertion,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_unregistered_assertion(assertion_case):
    """Unregistered reviewed assertions must not be verifiable."""
    case = assertion_case
    new_prop = replace(case.prop, expected_target_id="0" * 32)

    # The reader.require_reviewed checks for exact assertion match
    # A different assertion (even for same claim) is rejected
    with pytest.raises(ValueError, match="Substituted reviewed assertion"):
        case.reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            new_prop,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_wrong_query_identity(assertion_case):
    """Wrong query ID must be rejected at binding."""
    case = assertion_case
    wrong_query = case.query.model_copy(update={"query_id": uuid4()})
    with pytest.raises(ValueError, match="differs from query"):
        case.reader.bind_claim(
            wrong_query,
            case.answer,
            case.obligation,
            case.binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_wrong_query_content(assertion_case):
    """Wrong query text with same ID must be rejected."""
    case = assertion_case
    wrong_query = case.query.model_copy(update={"text": "Different question?"})
    with pytest.raises(ValueError, match="Reused query ID with changed content"):
        case.reader.bind_claim(
            wrong_query,
            case.answer,
            case.obligation,
            case.binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_wrong_answer_identity(assertion_case):
    """Wrong answer ID must be rejected."""
    case = assertion_case
    wrong_answer = case.answer.model_copy(update={"answer_id": uuid4()})
    with pytest.raises(ValueError, match="Claim binding differs"):
        case.reader.bind_claim(
            case.query,
            wrong_answer,
            case.obligation,
            case.binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_modified_answer_content(assertion_case):
    """Modified answer content with same ID must be rejected."""
    case = assertion_case
    wrong_answer = case.answer.model_copy(
        update={"claims": [AnswerClaim(text="Different.", evidence_ids=[])]}
    )
    # The error is about claim fragment mismatch when the answer claims change
    with pytest.raises(ValueError, match="Claim range or verbatim fragment differs"):
        case.reader.bind_claim(
            case.query,
            wrong_answer,
            case.obligation,
            case.binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_wrong_claim_index(assertion_case):
    """Wrong claim index must be rejected."""
    case = assertion_case
    wrong_binding = replace(case.binding, claim_index=5)
    with pytest.raises(ValueError, match="Claim index is out of bounds"):
        case.reader.bind_claim(
            case.query,
            case.answer,
            case.obligation,
            wrong_binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_incorrect_claim_fragment(assertion_case):
    """Incorrect claim fragment must be rejected."""
    case = assertion_case
    # The fragment must match the claim text range
    wrong_binding = replace(case.binding, fragment="wrong", claim_end=5)
    with pytest.raises(ValueError, match="Claim range or verbatim fragment differs"):
        case.reader.bind_claim(
            case.query,
            case.answer,
            case.obligation,
            wrong_binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_wrong_obligation_identity(assertion_case):
    """Wrong obligation ID must be rejected."""
    case = assertion_case
    wrong_obligation = case.obligation.model_copy(update={"obligation_id": uuid4()})
    with pytest.raises(ValueError, match="Claim binding differs"):
        case.reader.bind_claim(
            case.query,
            case.answer,
            wrong_obligation,
            case.binding,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_incorrect_obligation_scope(assertion_case):
    """Incorrect obligation scope must be rejected."""
    case = assertion_case
    wrong_scope = replace(
        case.scope,
        occurrence_id=(RelationKind.CALLS, case.fid, 99),
    )
    with pytest.raises(ValueError, match="not an admitted native call|absent|scope"):
        case.reader.bind_obligation(
            case.query,
            case.obligation,
            case.prop,
            graph=case.handle,
            reviewed_scope=wrong_scope,
        )


def test_assertion_rejects_conflicting_obligation_scopes(assertion_case):
    """Conflicting obligation scopes across answer revisions must be rejected."""
    case = assertion_case
    renewed = case.authority.admit_fresh()
    answer = case.answer.model_copy(update={"answer_id": uuid4()})
    revised = replace(
        case.prop, claim=replace(case.binding, answer_id=answer.answer_id)
    )
    conflicting_scope = replace(case.scope, target_qualified_name="different")
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        case.registrar.register_reviewed(
            case.query,
            answer,
            case.obligation,
            replace(case.review, assertion=revised),
            graph=renewed,
            evidence=case.evidence,
            reviewed_scope=conflicting_scope,
        )
    with pytest.raises(AdmissionError, match="No live reviewed assertion"):
        case.reader.require_reviewed(
            case.query,
            answer,
            case.obligation,
            revised,
            graph=renewed,
            evidence=case.evidence,
        )
    assert (
        case.reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=case.handle,
            evidence=case.evidence,
        ).assertion
        == case.prop
    )


def test_assertion_rejects_stale_reviewed_registration(assertion_case):
    """Stale reviewed registrations must be rejected after expiry."""
    case = assertion_case
    now = [0]
    case.authority = replace(case.authority, _clock=lambda: now[0], ttl_ns=10)
    case.handle = case.authority.admit_fresh()
    registrar, reader = AssertionIntakeV2.provision(case.authority, scope=SCOPE_ADV)
    registrar.register_reviewed(
        case.query,
        case.answer,
        case.obligation,
        case.review,
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=case.scope,
    )
    now[0] = 15
    with pytest.raises(AdmissionError, match="Expired"):
        reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_invalidated_registration(assertion_case):
    """Invalidated registrations must not regain authority."""
    case = assertion_case
    case.registrar.register_reviewed(
        case.query,
        case.answer,
        case.obligation,
        case.review,
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=case.scope,
    )
    case.registrar.invalidate(case.handle)
    with pytest.raises(AdmissionError, match="No live reviewed assertion"):
        case.reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_assertion_rejects_cross_admission_assertion_reuse(adv_history, assertion_case):
    """Assertions registered on one admission cannot be used on another."""
    case = assertion_case
    _, _, _, authority, _, candidate = adv_history
    twin = admit_replayed_graph_v2(candidate, authority=authority)
    with pytest.raises(AdmissionError, match="No live reviewed assertion"):
        case.reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=twin,
            evidence=case.evidence,
        )


def test_assertion_rejects_caller_controlled_semantic_inputs(call_target_case):
    case = call_target_case
    for field in ("expected_judgment", "required_spans", "reviewed_scope"):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{field}'"):
            case.verifier.verify_proposition_v2(
                case.query,
                case.answer,
                case.obligation,
                case.prop,
                graph=case.handle,
                evidence=case.evidence,
                **{field: None},
            )
    assert _target_judgment(case).reason_code is ReasonCodeV2.TARGET_CORROBORATED


def test_reader_has_no_registration_capability(assertion_case):
    case = assertion_case
    with pytest.raises(AdmissionError, match="registrar"):
        case.reader.register_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.review,
            graph=case.handle,
            evidence=case.evidence,
            reviewed_scope=case.scope,
        )


def test_assertion_rejects_cross_claim_citation_borrowing(assertion_case):
    case = assertion_case
    other_loc = SourceLocation(file_id=case.fid, start_line=5, end_line=5)
    other_citation = evidence_id_for(other_loc)
    other = SourceEvidence(evidence_id=other_citation, location=other_loc)
    answer = case.answer.model_copy(deep=True, update={"answer_id": uuid4()})
    answer.claims.append(
        AnswerClaim(text="Separate claim.", evidence_ids=[other_citation])
    )
    assert case.binding.claim_index == 0
    proposition = replace(
        case.prop, claim=replace(case.binding, answer_id=answer.answer_id)
    )
    evidence = case.evidence | {other_citation: other}
    case.registrar.register_reviewed(
        case.query,
        answer,
        case.obligation,
        replace(case.review, assertion=proposition),
        graph=case.handle,
        evidence=evidence,
        reviewed_scope=case.scope,
    )
    bound = case.reader.require_reviewed(
        case.query,
        answer,
        case.obligation,
        proposition,
        graph=case.handle,
        evidence=evidence,
    )
    assert tuple(item.evidence_id for item in bound.claim.citations) == tuple(
        case.evidence
    )
    assert other_citation not in {item.evidence_id for item in bound.claim.citations}


# =====================================================================
# 3. ADVERSARIAL CALL-TARGET VERIFICATION
# =====================================================================


def _target_judgment(case):
    return case.verifier.verify_proposition_v2(
        case.query,
        case.answer,
        case.obligation,
        case.prop,
        graph=case.handle,
        evidence=case.evidence,
    )


@pytest.mark.parametrize(
    ("ordinal", "selector", "columns", "module"),
    [
        (0, "notify", (0, 8), "notifications.py"),
        (1, "other_notify", (10, 24), "alternate.py"),
    ],
)
def test_call_target_parallel_aliases_same_line(
    semantic_target_history, ordinal, selector, columns, module
):
    old = semantic_target_history[3]
    target = target_fixtures.symbol(old, module, 1, "send_email")
    case = target_fixtures.target_case(
        semantic_target_history,
        ordinal=ordinal,
        source=f"{selector}()",
        selector=selector,
        coords=(3, columns[0], 3, columns[1]),
        target=target,
        name="send_email",
    )
    _, _, service = target_fixtures.registered(case)
    judgment = target_fixtures.verify(service, case)
    native = lookup_occurrence_v2(
        case.handle,
        case.identity,
        authority=case.auth,
        scope=case.auth.scope,
        artifact=case.artifact,
    )
    assert native.native_resolution.target_id == target
    assert native.native_resolution.bindings[0].import_identity == (
        RelationKind.IMPORTS,
        case.fid,
        ordinal,
    )
    assert native.consolidated_resolution.selected.symbol_id == target
    assert native.shared_value.target_id == target
    assert judgment.occurrence_id == (RelationKind.CALLS, case.fid, ordinal)
    assert (judgment.decision, judgment.reason_code) == (
        DecisionV2.SUPPORTED,
        ReasonCodeV2.TARGET_CORROBORATED,
    )


def test_call_target_identical_callee_different_native_identities(replay_history):
    _, old, _, authority, _, candidate = replay_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    graph = authority.admitted_graph(handle, scope=authority.scope)
    fid = old.file_id_for("app.py")
    first, second = (
        lookup_occurrence_v2(
            handle,
            (RelationKind.CALLS, fid, ordinal),
            authority=authority,
            scope=authority.scope,
            artifact=graph,
        )
        for ordinal in (0, 1)
    )
    assert first.call.callee.text == second.call.callee.text == "send"
    assert first.call.source.span == ByteSpanV1(fid, 5, 4, 5, 10)
    assert second.call.source.span == ByteSpanV1(fid, 5, 12, 5, 18)
    assert first.identity != second.identity


@pytest.mark.parametrize(
    (
        "ordinal",
        "selector",
        "coords",
        "definition",
        "candidate_count",
        "state",
        "decision",
        "reason",
    ),
    [
        (
            6,
            "maybe",
            (15, 0, 15, 7),
            (14, "maybe"),
            1,
            Resolution.UNCERTAIN,
            DecisionV2.AMBIGUOUS,
            ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
        ),
        (
            5,
            "choose",
            (12, 0, 12, 8),
            (11, "choose"),
            2,
            Resolution.UNCERTAIN,
            DecisionV2.AMBIGUOUS,
            ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
        ),
        (
            2,
            "missing",
            (4, 0, 4, 9),
            (16, "café"),
            0,
            Resolution.UNRESOLVED,
            DecisionV2.INSUFFICIENT,
            ReasonCodeV2.BINDING_UNRESOLVED,
        ),
        (
            3,
            "notify",
            (5, 18, 5, 26),
            (16, "café"),
            0,
            Resolution.UNRESOLVED,
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
        ),
    ],
    ids=["singleton", "multiple", "unresolved", "shared-projection-omitted"],
)
def test_call_target_resolution_distinctions_intact(
    semantic_target_history,
    ordinal,
    selector,
    coords,
    definition,
    candidate_count,
    state,
    decision,
    reason,
):
    target = target_fixtures.symbol(semantic_target_history[3], "app.py", *definition)
    case = target_fixtures.target_case(
        semantic_target_history,
        ordinal=ordinal,
        source=f"{selector}()",
        selector=selector,
        coords=coords,
        target=target,
        name=definition[1],
    )
    _, _, service = target_fixtures.registered(case)
    native = lookup_occurrence_v2(
        case.handle,
        case.identity,
        authority=case.auth,
        scope=case.auth.scope,
        artifact=case.artifact,
    )
    if ordinal == 3:
        assert native.shared_value is None
        assert native.identity in case.artifact.content.omitted_identities
    else:
        assert native.native_resolution.state is state
        assert native.native_resolution.target_id is None
        assert len(native.native_resolution.candidate_ids) == candidate_count
        if candidate_count:
            assert target in native.native_resolution.candidate_ids
    value = target_fixtures.verify(service, case)
    assert (value.decision, value.reason_code) == (decision, reason)
    assert value.supporting_ids == value.missing_spans == ()


def test_native_fileless_import_is_retained_without_call_promotion(replay_history):
    _, old, _, authority, _, candidate = replay_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    graph = authority.admitted_graph(handle, scope=authority.scope)
    ident = (RelationKind.IMPORTS, old.file_id_for("app.py"), 1)
    record = lookup_occurrence_v2(
        handle, ident, authority=authority, scope=authority.scope, artifact=graph
    )
    assert record.identity == ident
    assert record.call is None and record.shared_value is None
    (target,) = record.unrepresented_targets
    assert target.module.module_name == "ns"
    assert target.module.source_file_id is None


def test_call_target_incorrect_selected_target(call_target_case):
    case = call_target_case
    wrong_answer = case.answer.model_copy(
        update={
            "answer_id": uuid4(),
            "claims": [
                AnswerClaim(
                    text="It resolves to wrong.", evidence_ids=list(case.evidence)
                )
            ],
        }
    )
    wrong = "It resolves to wrong."
    binding = replace(
        case.binding,
        answer_id=wrong_answer.answer_id,
        fragment=wrong,
        claim_end=len(wrong),
    )
    wrong_prop = replace(
        case.prop,
        claim=binding,
        expected_target_id="0" * 32,
        expected_qualified_name="wrong",
    )
    # The independent scope asks which target the native call selects.
    scope = replace(case.scope, target_id=None, target_qualified_name=None)
    registrar, reader = AssertionIntakeV2.provision(case.authority, scope=SCOPE_ADV)
    registrar.register_reviewed(
        case.query,
        wrong_answer,
        case.obligation,
        replace(case.review, assertion=wrong_prop),
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=scope,
    )
    verifier = CallTargetVerifierV2(
        authority=case.authority, reader=reader, scope=SCOPE_ADV
    )
    judgment = verifier.verify_proposition_v2(
        case.query,
        wrong_answer,
        case.obligation,
        wrong_prop,
        graph=case.handle,
        evidence=case.evidence,
    )
    assert (judgment.decision, judgment.reason_code) == (
        DecisionV2.MISMATCH,
        ReasonCodeV2.TARGET_MISMATCH,
    )
    assert judgment.claim.fragment == wrong


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected_callee_ast": structural("other")}, "callee selector"),
        ({"expected_body_owner_id": None}, "ownership"),
    ],
)
def test_call_target_rejects_changed_callee_or_owner(call_target_case, change, message):
    case = call_target_case
    prop = replace(case.prop, occurrence=replace(case.prop.occurrence, **change))
    registrar, reader = AssertionIntakeV2.provision(case.authority, scope=SCOPE_ADV)
    registrar.register_reviewed(
        case.query,
        case.answer,
        case.obligation,
        replace(case.review, assertion=prop),
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=case.scope,
    )
    verifier = CallTargetVerifierV2(
        authority=case.authority, reader=reader, scope=SCOPE_ADV
    )
    with pytest.raises(ValueError, match=message):
        verifier.verify_proposition_v2(
            case.query,
            case.answer,
            case.obligation,
            prop,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_call_target_incomplete_required_citations(semantic_target_history):
    old = semantic_target_history[3]
    case = target_fixtures.target_case(
        semantic_target_history,
        ordinal=8,
        source="notify(\r\n)",
        selector="notify",
        coords=(18, 0, 19, 1),
        target=target_fixtures.symbol(old, "notifications.py", 1, "send_email"),
        name="send_email",
        citations=(citation(old.file_id_for("app.py"), 18),),
    )
    _, _, service = target_fixtures.registered(case)
    judgment = target_fixtures.verify(service, case)
    assert (judgment.decision, judgment.reason_code) == (
        DecisionV2.INSUFFICIENT,
        ReasonCodeV2.REQUIRED_CITATION_MISSING,
    )
    assert judgment.missing_spans == (ByteSpanV1(case.fid, 18, 0, 19, 1),)
    assert judgment.supporting_ids == ()


def _guard_result(case, decision, reason):
    _, _, service = guard_fixtures.registered(case)
    result = guard_fixtures.verify(service, case)
    assert (result.decision, result.reason_code) == (decision, reason)
    assert result.occurrence_id == case.prop.occurrence.identity
    return result


@pytest.mark.parametrize(
    ("variant", "ordinal", "label", "cited"),
    [
        ("condition", 0, "ready", (2, 3)),
        ("polarity", 0, "ready", (2, 3)),
        ("extra", 0, "ready", (2, 3)),
        ("missing_nested", 2, "nested", (2, 4, 5)),
        ("ordering", 2, "nested", (2, 4, 5)),
        ("elif", 4, "elif", (2, 8, 9)),
        ("preceding_false", 4, "elif", (2, 8, 9)),
        ("else", 5, "else", (2, 8, 10, 11)),
        ("boolean", 8, "multiline", (17, 18, 19, 20, 21)),
    ],
)
def test_independently_registered_guard_contradictions(
    semantic_guard_history, variant, ordinal, label, cited
):
    case = guard_fixtures.build_case(semantic_guard_history, ordinal, label, cited)
    observed = _guard_result(
        case, DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED
    )
    assert observed.supporting_ids == tuple(case.evidence)
    # Claim and reviewed proposition both express the contradiction rather
    # than substituting a DTO into a correct already-registered claim.
    mistaken = guard_fixtures.build_case(
        semantic_guard_history,
        ordinal,
        label,
        cited,
        text=f"My complete guard inventory makes the {variant} assertion.",
    )
    fid = mistaken.fid
    guards = mistaken.prop.expected_guards
    if variant == "condition":
        wrong = (guard_fixtures.guard(fid, 5, "ready"),)
        assert wrong[0].expected_test_ast == guards[0].expected_test_ast
    elif variant == "polarity":
        wrong = (replace(guards[0], branch=BranchKind.IF_FALSE),)
        assert wrong[0].condition == guards[0].condition
        assert wrong[0].expected_test_ast == guards[0].expected_test_ast
    elif variant == "extra":
        wrong = guards + (guard_fixtures.guard(fid, 5, "ready"),)
    elif variant == "missing_nested":
        wrong = guards[:1]
    elif variant == "ordering":
        wrong = guards[::-1]
    elif variant == "elif":
        alternative = guard_fixtures.guard(fid, 0, "ready", false=(10, "else:", None))
        wrong = (alternative, guards[1])
    elif variant == "preceding_false":
        wrong = guards[1:]
    elif variant == "else":
        alternate = guard_fixtures.guard(fid, 2, "approved", false=(24, "else:", None))
        wrong = (guards[0], alternate)
    else:
        wrong = (replace(guards[0], expected_test_ast=structural("approved and café")),)
    guard_fixtures.change(mistaken, expected_guards=wrong)
    value = _guard_result(
        mistaken, DecisionV2.MISMATCH, ReasonCodeV2.GUARD_SEQUENCE_MISMATCH
    )
    assert value.claim.fragment == mistaken.answer.claims[0].text
    assert value.supporting_ids == value.missing_spans == ()


def test_guard_missing_complete_condition_header(semantic_guard_history):
    fixture = guard_fixtures.build_case(
        semantic_guard_history, 8, "multiline", (18, 19, 21)
    )
    result = _guard_result(
        fixture, DecisionV2.INSUFFICIENT, ReasonCodeV2.REQUIRED_CITATION_MISSING
    )
    assert result.missing_spans == (ByteSpanV1(fixture.fid, 17, 0, 20, 2),)
    assert result.supporting_ids == ()


def test_guard_lexical_ancestry_cannot_replace_execution_inventory(
    semantic_guard_history,
):
    case = guard_fixtures.build_case(semantic_guard_history, 6, "empty", (12, 14))
    record = lookup_occurrence_v2(
        case.handle,
        case.identity,
        authority=case.authority,
        scope=case.authority.scope,
        artifact=case.artifact,
    )
    assert tuple(item.condition for item in record.context.lexical_guards) == (
        (case.fid, 3),
    )
    assert record.context.execution_guards == ()
    guard_fixtures.change(
        case, expected_guards=(guard_fixtures.guard(case.fid, 3, "ready"),)
    )
    _guard_result(case, DecisionV2.MISMATCH, ReasonCodeV2.GUARD_SEQUENCE_MISMATCH)


def test_guard_private_association_cannot_substitute_same_expression(
    semantic_guard_history, monkeypatch
):
    case = guard_fixtures.build_case(semantic_guard_history, 0, "ready", (2, 3))
    _, _, service = guard_fixtures.registered(case)
    assert (
        guard_fixtures.verify(service, case).reason_code
        is ReasonCodeV2.GUARDS_CORROBORATED
    )
    original = ReplayAuthorityV2._artifact_entry

    def substitute(authority, handle, scope, artifact):
        issued = original(authority, handle, scope, artifact)
        tests = dict(issued.replay.condition_tests)
        first, other = (case.fid, 0), (case.fid, 5)
        assert tests[first].structural_ast == tests[other].structural_ast
        assert tests[first].fragment.span != tests[other].fragment.span
        tests[first] = tests[other]
        return replace(
            issued,
            replay=replace(issued.replay, condition_tests=MappingProxyType(tests)),
        )

    monkeypatch.setattr(ReplayAuthorityV2, "_artifact_entry", substitute)
    with pytest.raises(ValueError, match="Private guard test association differs"):
        guard_fixtures.verify(service, case)


def test_guard_rejects_condition_from_other_revision_at_proposition_boundary(
    semantic_guard_history,
):
    case = guard_fixtures.build_case(semantic_guard_history, 0, "ready", (2, 3))
    foreign = case.newer.file_id_for("app.py")
    swapped = replace(case.prop.expected_guards[0], condition=(foreign, 0))
    with pytest.raises(ValueError, match="Guard assertion crosses occurrence files"):
        replace(case.prop, expected_guards=(swapped,))


def test_structural_support_does_not_authorize_a_wrong_guard_claim(
    semantic_guard_history,
):
    case = guard_fixtures.build_case(
        semantic_guard_history,
        0,
        "empty",
        (3,),
        text="first() has no execution guards.",
    )
    _, reader, service = guard_fixtures.registered(case)
    dto = JudgmentV2(
        "branch_condition",
        case.binding,
        case.identity,
        case.artifact.fingerprint,
        "codeveridra.k2-verifier/2",
        DecisionV2.SUPPORTED,
        ReasonCodeV2.GUARDS_CORROBORATED,
        tuple(case.evidence),
        (),
    )
    assert (
        reader.validate_judgment(
            dto,
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=case.handle,
            evidence=case.evidence,
            required_spans=(case.anchor.span,),
        )
        is None
    )
    assert (
        guard_fixtures.verify(service, case).reason_code
        is ReasonCodeV2.GUARD_SEQUENCE_MISMATCH
    )


@pytest.mark.parametrize(
    ("ordinal", "line", "state", "decision", "reason"),
    [
        (11, 26, (), DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED),
        (
            12,
            27,
            None,
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
        ),
        (
            13,
            28,
            (),
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
        ),
        (
            14,
            29,
            (),
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
        ),
    ],
)
def test_guard_empty_inventory_requires_known_supported_context(
    semantic_guard_history, ordinal, line, state, decision, reason
):
    case = guard_fixtures.build_case(semantic_guard_history, ordinal, "empty", (line,))
    record = lookup_occurrence_v2(
        case.handle,
        case.identity,
        authority=case.authority,
        scope=case.authority.scope,
        artifact=case.artifact,
    )
    assert record.context.execution_guards == state
    _guard_result(case, decision, reason)


def test_cross_module_same_artifact_all_stages(semantic_guard_history):
    case = guard_fixtures.build_case(semantic_guard_history, 0, "ready", (2, 3))
    writer, reader, guard_service = guard_fixtures.registered(case)
    obligation = case.obligation.model_copy(
        update={"obligation_id": uuid4(), "kind": ObligationKind.CALL_TARGET}
    )
    binding = replace(case.binding, obligation_id=obligation.obligation_id)
    prop = PropositionV2(binding, case.occurrence, "0" * 32, "first")
    scope = replace(
        case.scope, obligation_id=obligation.obligation_id, kind=obligation.kind
    )
    writer.register_reviewed(
        case.query,
        case.answer,
        obligation,
        replace(case.review, assertion=prop),
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=scope,
    )
    service = CallTargetVerifierV2(
        authority=case.authority, reader=reader, scope=case.authority.scope
    )
    target = service.verify_proposition_v2(
        case.query,
        case.answer,
        obligation,
        prop,
        graph=case.handle,
        evidence=case.evidence,
    )
    guard = guard_fixtures.verify(guard_service, case)
    assert (target.decision, target.reason_code) == (
        DecisionV2.INSUFFICIENT,
        ReasonCodeV2.BINDING_UNRESOLVED,
    )
    assert (guard.decision, guard.reason_code) == (
        DecisionV2.SUPPORTED,
        ReasonCodeV2.GUARDS_CORROBORATED,
    )
    assert target.occurrence_id == guard.occurrence_id == case.identity
    assert (
        target.graph_fingerprint == guard.graph_fingerprint == case.artifact.fingerprint
    )


def test_cross_module_no_mutation_trusted_evidence(adv_history):
    _, _, _, authority, _, candidate = adv_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    graph = authority.admitted_graph(handle, scope=SCOPE_ADV)
    with pytest.raises(FrozenInstanceError):
        graph.content.revision = "changed"


def test_cross_module_no_mutation_reviewed_assertions(assertion_case):
    case = assertion_case
    with pytest.raises(FrozenInstanceError):
        case.review.reviewer_id = "changed"


def test_cross_module_unsupported_propositions(
    call_target_case, semantic_guard_history
):
    case = call_target_case
    guard = guard_fixtures.build_case(semantic_guard_history, 0, "ready", (2, 3))
    _, _, service = guard_fixtures.registered(guard)
    with pytest.raises(TypeError, match="complete GuardPropositionV2"):
        guard_fixtures.verify(service, guard, proposition=case.prop)
    with pytest.raises(TypeError, match="call-target PropositionV2"):
        case.verifier.verify_proposition_v2(
            case.query,
            case.answer,
            case.obligation,
            guard.prop,
            graph=case.handle,
            evidence=case.evidence,
        )


# =====================================================================
# 7. ADDITIONAL TARGETED CROSS-MODULE CHECKS
# =====================================================================


def test_equal_fingerprints_not_transfer_authority(assertion_case):
    case = assertion_case
    twin = case.authority.admit_fresh()
    assert (
        case.authority.admitted_graph(twin, scope=SCOPE_ADV).fingerprint
        == case.graph.fingerprint
    )
    assert twin is not case.handle
    with pytest.raises(AdmissionError, match="No live reviewed assertion"):
        case.reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=twin,
            evidence=case.evidence,
        )


def test_invalidated_assertion_not_regain_authority(assertion_case):
    case = assertion_case
    case.registrar.invalidate(case.handle)
    verifier = CallTargetVerifierV2(
        authority=case.authority, reader=case.reader, scope=SCOPE_ADV
    )
    with pytest.raises(AdmissionError, match="No live reviewed assertion"):
        verifier.verify_proposition_v2(
            case.query,
            case.answer,
            case.obligation,
            case.prop,
            graph=case.handle,
            evidence=case.evidence,
        )


def test_repeated_verification_does_not_mutate_graph_or_registered_review(
    call_target_case,
):
    case = call_target_case
    before = canonical_graph_evidence_v1(case.graph)
    reviewed = copy.deepcopy(case.prop)
    first = _target_judgment(case)
    assert first.reason_code is ReasonCodeV2.TARGET_CORROBORATED
    assert (_target_judgment(case), _target_judgment(case)) == (first, first)
    assert canonical_graph_evidence_v1(case.graph) == before
    retrieved = case.reader.require_reviewed(
        case.query,
        case.answer,
        case.obligation,
        case.prop,
        graph=case.handle,
        evidence=case.evidence,
    )
    assert retrieved.assertion == reviewed


def test_runtime_obligations_not_satisfied_static(call_target_case):
    case = call_target_case
    runtime_obligation = case.obligation.model_copy(
        update={"kind": ObligationKind.RUNTIME_OBSERVATION}
    )
    with pytest.raises(ValueError, match="call-target obligation"):
        case.verifier.verify_proposition_v2(
            case.query,
            case.answer,
            runtime_obligation,
            case.prop,
            graph=case.handle,
            evidence=case.evidence,
        )


# Runtime and source-fidelity boundaries


def test_guard_runtime_obligation_rejected_even_for_known_empty_inventory(
    semantic_guard_history,
):
    case = guard_fixtures.build_case(semantic_guard_history, 11, "empty", (26,))
    _, _, service = guard_fixtures.registered(case)
    assert (
        guard_fixtures.verify(service, case).reason_code
        is ReasonCodeV2.GUARDS_CORROBORATED
    )
    runtime = case.obligation.model_copy(
        update={"kind": ObligationKind.RUNTIME_OBSERVATION}
    )
    with pytest.raises(ValueError, match="branch-condition obligation"):
        guard_fixtures.verify(service, case, obligation=runtime)


@pytest.mark.parametrize(
    ("kind", "ordinal", "error", "message"),
    [
        ("calls", 0, TypeError, "Expected exact RelationKind"),
        (RelationKind.CALLS, True, TypeError, "Expected exact int"),
        (RelationKind.CALLS, -1, ValueError, "Negative native occurrence ordinal"),
    ],
)
def test_malformed_lookup_is_distinct_from_absent_native_identity(
    admitted_adv, kind, ordinal, error, message
):
    authority, handle, artifact = admitted_adv
    fid = authority.revision.to_shared().file_id_for("app.py")
    kwargs = {"authority": authority, "scope": SCOPE_ADV, "artifact": artifact}
    with pytest.raises(error, match=message):
        lookup_occurrence_v2(handle, (kind, fid, ordinal), **kwargs)
    assert (
        lookup_occurrence_v2(handle, (RelationKind.CALLS, fid, 999), **kwargs) is None
    )


def test_unicode_pinned_guard_header_preserves_utf8_bytes_and_line_ends(replay_history):
    _, old, _, authority, _, candidate = replay_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    graph = authority.admitted_graph(handle, scope=authority.scope)
    fid = old.file_id_for("app.py")
    condition = next(
        syntax for syntax in graph.content.conditions if syntax.identity == (fid, 0)
    )
    assert condition.ast_expression.span == ByteSpanV1(fid, 3, 4, 3, 13)
    assert condition.ast_expression.text.encode("utf-8") == b"cafe\xcc\x810\xcc\x81"
    assert condition.header.span == ByteSpanV1(fid, 2, 0, 4, 2)
    assert (
        condition.header.text.encode("utf-8")
        == b"if (\r\n    cafe\xcc\x810\xcc\x81\r\n):"
    )
