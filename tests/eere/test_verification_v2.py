"""Independent intake fixtures on authorized Git source, never executing it."""

import ast
import copy
import gc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4
from weakref import ref

import pytest

from src.eere import verification_v2
from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    admit_replayed_graph_v2,
    lookup_occurrence_v2,
)
from src.eere.verification_v2 import (
    AssertionIntakeV2,
    ClaimBindingV2,
    DecisionV2,
    GuardAssertionV2,
    GuardPropositionV2,
    JudgmentV2,
    OccurrenceAssertionV2,
    PropositionV2,
    ReasonCodeV2,
    ReviewedAssertionV2,
    ReviewedObligationScopeV2,
    TransitionAssertionV2,
)
from src.knowledge_graph.call_evidence import encode_structural_ast_v1
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    RevisionV1,
    SourceFragmentV1,
)
from src.schemas.code import BranchKind, SymbolKind, symbol_id_for
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind, Resolution
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceLocation
from tests.eere.test_replay_v2 import history as replay_history
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration

singleton_history = replay_history

SCOPE = "trusted-payment-review"
SOURCE = (
    "def send_email(): pass\r\n"
    "def send_sms(): pass\r\n"
    "def process_payment():\r\n"
    "    if caf\u00e9:\r\n"
    "        send_email(); send_email()\r\n"
    "    elif cafe\u0301:\r\n"
    "        missing()\r\n"
    "    else:\r\n"
    "        send_email()\r\n"
    "    thunk = lambda: hidden()\r\n"
)


def structural(expression):
    return encode_structural_ast_v1(ast.parse(expression, mode="eval").body)


@pytest.fixture(scope="module")
def authorized(tmp_path_factory):
    root = tmp_path_factory.mktemp("k2-binding-history")
    old = commit_fixture(root, {"pay.py": SOURCE, "a.py": "a = 1\n", "z.py": "z = 1\r"})
    write_files(root, {"pay.py": "newer()\n"})
    git(root, "add", "pay.py")
    git(root, "commit", "-m", "newer")
    new = CommitRef(repo_id=old.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"pay.py": "dirty()\n"})
    auth = ReplayAuthorityV2(
        RevisionV1.from_shared(old), configuration(), root, root, SCOPE
    )
    handle, twin = auth.admit_fresh(), auth.admit_fresh()
    return auth, handle, twin, new


def citation(file_id, line):
    loc = SourceLocation(file_id=file_id, start_line=line, end_line=line)
    return SourceEvidence(evidence_id=evidence_id_for(loc), location=loc)


@pytest.fixture
def case(authorized):
    auth, handle, twin, new = authorized
    artifact = auth.admitted_graph(handle, scope=SCOPE)
    pin = artifact.content.revision
    fid = pin.to_shared().file_id_for("pay.py")
    calls = tuple(
        item
        for item in artifact.content.records
        if item.identity[0] is RelationKind.CALLS
    )
    first, second, _, last_guarded, hidden = calls
    assert first.identity == (RelationKind.CALLS, fid, 0)
    assert first.call.source == SourceFragmentV1(
        ByteSpanV1(fid, 5, 8, 5, 20), "send_email()"
    )
    first_evidence, second_evidence, other = [citation(fid, line) for line in (5, 4, 2)]
    evidence = {
        item.evidence_id: item for item in (first_evidence, second_evidence, other)
    }
    query = UserQuery(
        query_id=uuid4(),
        revision=pin.to_shared(),
        text="Which function does process_payment() call at the first call site?",
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.CALL_TARGET,
    )
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[
            AnswerClaim(
                text="\u00e9\U0001f4dd process_payment() calls send_sms().",
                evidence_ids=[first_evidence.evidence_id, second_evidence.evidence_id],
            ),
            AnswerClaim(
                text="An unrelated statement.", evidence_ids=[other.evidence_id]
            ),
        ],
    )
    fragment = "process_payment() calls send_sms()."
    binding = ClaimBindingV2(
        query.query_id,
        pin,
        answer.answer_id,
        0,
        3,
        3 + len(fragment),
        fragment,
        obligation.obligation_id,
    )
    occurrence = OccurrenceAssertionV2(
        first.identity,
        first.call.source.span,
        first.context.lexical_owner_id,
        first.context.body_owner_id,
        None,
        first.context.execution_context,
        structural("send_email"),
    )
    sms = next(
        symbol.symbol_id
        for symbol in artifact.content.symbols
        if symbol.qualified_name == "send_sms"
    )
    prop = PropositionV2(binding, occurrence, sms, "send_sms")
    review = ReviewedAssertionV2(
        prop, "claim-reviewer", "assertion/2", (first.call.source,)
    )
    scope = ReviewedObligationScopeV2(
        query.query_id,
        pin,
        obligation.obligation_id,
        obligation.requirement,
        obligation.kind,
        first.identity,
        None,
        None,
        (first.call.source,),
        "question-reviewer",
        "scope/2",
    )
    return SimpleNamespace(**locals())


def provision(case, **kwargs):
    return AssertionIntakeV2.provision(case.auth, scope=SCOPE, **kwargs)


def register(writer, case, **changes):
    data = {
        "query": case.query,
        "answer": case.answer,
        "obligation": case.obligation,
        "review": case.review,
        "graph": case.handle,
        "evidence": case.evidence,
        "reviewed_scope": case.scope,
    }
    writer.register_reviewed(**(data | changes))


def require(reader, case, **changes):
    data = {
        "query": case.query,
        "answer": case.answer,
        "obligation": case.obligation,
        "assertion": case.prop,
        "graph": case.handle,
        "evidence": case.evidence,
    }
    return reader.require_reviewed(**(data | changes))


def scope_of(reader, case, reviewed_scope, assertion=None):
    return reader.bind_obligation(
        case.query,
        case.obligation,
        assertion or case.prop,
        graph=case.handle,
        reviewed_scope=reviewed_scope,
    )


def test_pinned_wrong_answer_is_bound_verbatim_without_adjudication(case):
    writer, reader = provision(case)
    register(writer, case)
    bound = require(reader, case)
    assert bound.claim.binding.fragment == "process_payment() calls send_sms()."
    assert bound.assertion.expected_target_id != case.first.native_resolution.target_id
    assert bound.assertion.expected_qualified_name == "send_sms"
    assert bound.obligation.established
    assert bound.claim.admission() is case.handle
    assert bound.claim.artifact.fingerprint == case.artifact.fingerprint
    assert [item.evidence_id for item in bound.claim.citations] == case.answer.claims[
        0
    ].evidence_ids
    assert [item.text for item in bound.claim.citations] == [
        "        send_email(); send_email()\r\n",
        "    if caf\u00e9:\r\n",
    ]


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("claim_index", -1, ValueError),
        ("claim_index", True, TypeError),
        ("claim_start", False, TypeError),
        ("claim_end", True, TypeError),
        ("claim_start", -1, ValueError),
        ("claim_end", 1, ValueError),
    ],
)
def test_claim_dto_rejects_invalid_integer_and_range(case, field, value, error):
    with pytest.raises(error):
        replace(case.binding, **{field: value})


@pytest.mark.parametrize(
    "change",
    [
        "out_of_bounds",
        "index",
        "normalized",
        "query_id",
        "answer_id",
        "obligation_id",
        "byte_offset",
        "revision",
    ],
)
def test_claim_binding_rejects_substitution(case, change):
    _, reader = provision(case)
    binding = case.binding
    edits = {
        "out_of_bounds": {
            "claim_end": binding.claim_end + 1,
            "fragment": binding.fragment + ".",
        },
        "index": {"claim_index": 7},
        "normalized": {"fragment": binding.fragment.replace("sms", "fax")},
        "query_id": {"query_id": uuid4()},
        "answer_id": {"answer_id": uuid4()},
        "obligation_id": {"obligation_id": uuid4()},
        "byte_offset": {"claim_start": 7, "claim_end": binding.claim_end + 4},
        "revision": {"revision": RevisionV1.from_shared(case.new)},
    }
    changed = replace(binding, **edits[change])
    with pytest.raises(ValueError):
        reader.bind_claim(
            case.query,
            case.answer,
            case.obligation,
            changed,
            graph=case.handle,
            evidence=case.evidence,
        )


@pytest.mark.parametrize("changed", ["query", "claim", "obligation", "order"])
def test_reused_ids_and_changed_claim_citations_reject(case, changed):
    writer, reader = provision(case)
    register(writer, case)
    if changed == "query":
        edits = {
            "query": case.query.model_copy(update={"text": "Name the refund job."})
        }
    elif changed == "obligation":
        edits = {
            "obligation": case.obligation.model_copy(
                update={"requirement": "Name the refund job."}
            )
        }
    else:
        answer = case.answer.model_copy(deep=True)
        if changed == "order":
            answer.claims[0].evidence_ids.reverse()
        else:
            answer.claims[1] = AnswerClaim(text="Different claim.")
        edits = {"answer": answer}
    with pytest.raises(ValueError, match="Reused"):
        require(reader, case, **edits)


def test_previous_answer_lineage_is_exact(case):
    writer, reader = provision(case)
    previous = case.answer.model_copy(update={"answer_id": uuid4()}, deep=True)
    register(writer, case, previous_answer=previous)
    assert (
        require(reader, case, previous_answer=previous).claim.previous_answer.answer_id
        == previous.answer_id
    )
    with pytest.raises(ValueError, match="lineage"):
        require(reader, case)
    with pytest.raises(ValueError, match="previous answer"):
        require(
            reader,
            case,
            previous_answer=previous.model_copy(update={"query_id": uuid4()}),
        )
    with pytest.raises(ValueError, match="new answer_id"):
        require(reader, case, previous_answer=case.answer)
    previous.claims.append(AnswerClaim(text="Surreptitious change."))
    with pytest.raises(ValueError, match="lineage"):
        require(reader, case, previous_answer=previous)


def test_ambiguous_obligation_stays_unestablished_despite_resolution(case):
    writer, reader = provision(case)
    assert case.first.native_resolution.state is Resolution.RESOLVED
    register(writer, case, reviewed_scope=None)
    assert (
        require(reader, case).obligation.reason_code
        is ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED
    )
    assert scope_of(reader, case, None).scope is None


def test_scope_keeps_parallel_occurrences_and_explicit_target_constraints(case):
    _, reader = provision(case)
    remote = replace(
        case.scope,
        occurrence_id=case.second.identity,
        source_anchors=(case.second.call.source,),
    )
    named = replace(case.scope, target_qualified_name="send_email")
    for scope in (
        remote,
        named,
        replace(case.scope, target_id=case.first.native_resolution.target_id),
    ):
        assert (
            scope_of(reader, case, scope).reason_code
            is ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH
        )
    same_line = replace(case.prop.occurrence, identity=case.second.identity)
    with pytest.raises(ValueError, match="call span"):
        scope_of(reader, case, case.scope, replace(case.prop, occurrence=same_line))


def test_wrong_predicate_and_rewritten_reviewed_scope(case):
    _, reader = provision(case)
    guard = GuardPropositionV2(case.binding, case.occurrence, ())
    assert (
        scope_of(reader, case, case.scope, guard).reason_code
        is ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH
    )
    for scope in (
        replace(case.scope, requirement="Does it call send_sms()?"),
        replace(case.scope, kind=ObligationKind.BRANCH_CONDITION),
    ):
        with pytest.raises(ValueError, match="registered obligation"):
            scope_of(reader, case, scope)


@pytest.mark.parametrize(
    "operation",
    ["fragment", "another_occurrence", "split_utf8", "wrong_file", "legacy_anchor"],
)
def test_scope_anchors_must_be_exact_and_relevant(case, operation):
    _, reader = provision(case)
    obligation, scope = case.obligation, case.scope
    anchors = {
        "fragment": SourceFragmentV1(case.first.call.source.span, "send_faxes()"),
        "another_occurrence": case.second.call.source,
        "split_utf8": SourceFragmentV1(ByteSpanV1(case.fid, 4, 11, 4, 12), "?"),
        "wrong_file": SourceFragmentV1(
            ByteSpanV1(case.new.file_id_for("pay.py"), 1, 0, 1, 1), "?"
        ),
    }
    if operation == "legacy_anchor":
        obligation = obligation.model_copy(update={"anchor": case.other.location})
    else:
        scope = replace(scope, source_anchors=(anchors[operation],))
    with pytest.raises(ValueError):
        reader.bind_obligation(
            case.query, obligation, case.prop, graph=case.handle, reviewed_scope=scope
        )


@pytest.mark.parametrize(
    "attempt",
    ["reader", "copied_writer", "unregistered", "different_registry", "copied_bound"],
)
def test_registrar_authority_and_circular_assertion_rejection(case, attempt):
    writer, reader = provision(case)
    if attempt == "reader":
        with pytest.raises(AdmissionError, match="registrar"):
            register(
                reader,
                case,
                review=replace(case.review, reviewer_id=case.review.reviewer_id),
            )
    elif attempt == "copied_writer":
        with pytest.raises(AdmissionError, match="registrar"):
            register(copy.copy(writer), case)
    elif attempt in ("unregistered", "different_registry"):
        if attempt == "different_registry":
            fake, _ = provision(case)
            register(fake, case)
        circular = replace(
            case.prop,
            expected_target_id=case.first.native_resolution.target_id,
            expected_qualified_name="send_email",
        )
        with pytest.raises(AdmissionError, match="No live"):
            require(reader, case, assertion=circular)
    else:
        register(writer, case)
        with pytest.raises(TypeError):
            require(reader, case, assertion=copy.copy(require(reader, case)))


def test_proposition_substitution_and_other_admissions(case):
    writer, reader = provision(case)
    register(writer, case)
    with pytest.raises(ValueError, match="Substituted"):
        require(
            reader,
            case,
            assertion=replace(
                case.prop, expected_target_id=case.first.native_resolution.target_id
            ),
        )
    assert (
        case.auth.admitted_graph(case.twin, scope=SCOPE).fingerprint
        == case.artifact.fingerprint
    )
    with pytest.raises(AdmissionError, match="No live"):
        require(reader, case, graph=case.twin)
    outsider = replace(case.auth, scope="different")
    for other in (outsider, replace(case.auth)):
        with pytest.raises(AdmissionError):
            require(reader, case, graph=other.admit_fresh())
    with pytest.raises(AdmissionError, match="scope"):
        AssertionIntakeV2.provision(case.auth, scope="other")


def test_changed_profile_produces_different_artifact_and_cannot_borrow_registration(
    case, authorized
):
    writer, reader = provision(case)
    register(writer, case)
    other = replace(
        case.auth,
        producer_config=replace(
            case.auth.producer_config, implementation_commit="b" * 40
        ),
    )
    handle = other.admit_fresh()
    assert (
        other.admitted_graph(handle, scope=SCOPE).fingerprint
        != case.artifact.fingerprint
    )
    with pytest.raises(AdmissionError):
        require(reader, case, graph=handle)


def test_guard_assertion_order_and_substitution_are_preserved(case):
    writer, reader = provision(case)
    record = case.last_guarded
    occurrence = replace(
        case.occurrence, identity=record.identity, call_span=record.call.source.span
    )
    outer, inner = (case.fid, 0), (case.fid, 1)
    elif_header = SourceFragmentV1(
        ByteSpanV1(case.fid, 6, 4, 6, 16), "elif cafe\u0301:"
    )
    else_header = SourceFragmentV1(ByteSpanV1(case.fid, 8, 4, 8, 9), "else:")
    guards = (
        GuardAssertionV2(
            outer,
            structural("caf\u00e9"),
            BranchKind.IF_FALSE,
            (TransitionAssertionV2(outer, "elif", inner, elif_header),),
        ),
        GuardAssertionV2(
            inner,
            structural("cafe\u0301"),
            BranchKind.IF_FALSE,
            (TransitionAssertionV2(inner, "else", None, else_header),),
        ),
    )
    assert [g.transitions[0].keyword for g in guards] == ["elif", "else"]
    question = "Which guards enclose the call in the else branch?"
    query = case.query.model_copy(update={"text": question})
    answer = case.answer.model_copy(deep=True)
    fragment = "Both caf\u00e9 tests are false when the else call is reached."
    call_citation = citation(case.fid, 9)
    evidence = case.evidence | {call_citation.evidence_id: call_citation}
    answer.claims[0] = AnswerClaim(
        text=fragment, evidence_ids=[call_citation.evidence_id]
    )
    binding = replace(
        case.binding, claim_start=0, claim_end=len(fragment), fragment=fragment
    )
    assertion = GuardPropositionV2(binding, occurrence, guards)
    obligation = case.obligation.model_copy(
        update={"kind": ObligationKind.BRANCH_CONDITION, "requirement": question}
    )
    scope = replace(
        case.scope,
        kind=obligation.kind,
        requirement=question,
        occurrence_id=record.identity,
        source_anchors=(record.call.source,),
    )
    review = replace(
        case.review, assertion=assertion, source_anchors=(record.call.source,)
    )
    register(
        writer,
        case,
        query=query,
        answer=answer,
        obligation=obligation,
        reviewed_scope=scope,
        review=review,
        evidence=evidence,
    )
    assert (
        require(
            reader,
            case,
            query=query,
            answer=answer,
            obligation=obligation,
            assertion=assertion,
            evidence=evidence,
        ).assertion.expected_guards
        == guards
    )
    with pytest.raises(ValueError, match="Substituted"):
        require(
            reader,
            case,
            query=query,
            answer=answer,
            obligation=obligation,
            assertion=replace(assertion, expected_guards=guards[::-1]),
            evidence=evidence,
        )
    with pytest.raises(ValueError, match="most one"):
        replace(guards[0], transitions=guards[0].transitions * 2)
    with pytest.raises(ValueError):
        replace(guards[0], branch=BranchKind.IF_TRUE)

    call_only = (occurrence.call_span,)
    headers = (ByteSpanV1(case.fid, 4, 4, 4, 13), elif_header.span, else_header.span)
    dto = JudgmentV2(
        "branch_condition",
        binding,
        occurrence.identity,
        case.artifact.fingerprint,
        "codeveridra.k2-verifier/2",
        DecisionV2.SUPPORTED,
        ReasonCodeV2.GUARDS_CORROBORATED,
        (call_citation.evidence_id,),
        (),
    )
    parameters = {
        "query": query,
        "answer": answer,
        "obligation": obligation,
        "assertion": assertion,
        "graph": case.handle,
        "evidence": evidence,
    }
    # A caller can omit the headers and transitions from a shape check.
    assert reader.validate_judgment(dto, required_spans=call_only, **parameters) is None
    with pytest.raises(ValueError, match="do not cover"):
        reader.validate_judgment(
            dto, required_spans=(*call_only, *headers), **parameters
        )
    partial_missing = replace(
        dto,
        decision=DecisionV2.INSUFFICIENT,
        reason_code=ReasonCodeV2.REQUIRED_CITATION_MISSING,
        supporting_ids=(),
        missing_spans=(elif_header.span,),
    )
    assert (
        reader.validate_judgment(
            partial_missing,
            required_spans=(*call_only, elif_header.span),
            **parameters,
        )
        is None
    )
    with pytest.raises(ValueError, match="ordered uncovered"):
        reader.validate_judgment(
            partial_missing, required_spans=(*call_only, *headers), **parameters
        )


def test_review_anchors_preserve_composed_decomposed_and_physical_endings(case):
    writer, reader = provision(case)
    anchors = (
        case.first.call.source,
        SourceFragmentV1(ByteSpanV1(case.fid, 4, 0, 5, 0), "    if caf\u00e9:\r\n"),
        SourceFragmentV1(ByteSpanV1(case.fid, 6, 0, 7, 0), "    elif cafe\u0301:\r\n"),
        SourceFragmentV1(
            ByteSpanV1(case.query.revision.file_id_for("a.py"), 1, 0, 2, 0), "a = 1\n"
        ),
        SourceFragmentV1(
            ByteSpanV1(case.query.revision.file_id_for("z.py"), 1, 0, 2, 0), "z = 1\r"
        ),
    )
    register(writer, case, review=replace(case.review, source_anchors=anchors))
    assert require(reader, case).review.source_anchors == anchors


def test_omitted_call_can_be_bound_without_inventing_projection(case):
    writer, reader = provision(case)
    native = case.hidden
    assert (
        native.shared_value is None
        and native.native_resolution.state is Resolution.UNRESOLVED
    )
    occurrence = replace(
        case.occurrence,
        identity=native.identity,
        call_span=native.call.source.span,
        expected_callee_ast=structural("hidden"),
    )
    assertion = replace(case.prop, occurrence=occurrence)
    review = replace(
        case.review, assertion=assertion, source_anchors=(native.call.source,)
    )
    scope = replace(
        case.scope, occurrence_id=native.identity, source_anchors=(native.call.source,)
    )
    register(writer, case, review=review, reviewed_scope=scope)
    assert (
        require(reader, case, assertion=assertion).assertion.occurrence.identity
        == native.identity
    )


def test_duplicate_conflict_capacity_invalidation_and_expiry(case):
    now = [1]
    writer, reader = provision(case, capacity=1, ttl_ns=10, clock=lambda: now[0])
    register(writer, case)
    now[0] = 5
    register(writer, case)
    with pytest.raises(ValueError, match="Conflicting"):
        register(
            writer, case, review=replace(case.review, reviewer_id="changed reviewer")
        )
    with pytest.raises(AdmissionError, match="capacity"):
        register(writer, case, graph=case.twin)
    assert writer.invalidate(case.handle) == 1
    register(writer, case, graph=case.twin)
    now[0] = 10
    register(writer, case, graph=case.twin)
    now[0] = 15
    assert writer.cleanup() == 1
    with pytest.raises(AdmissionError, match="No live"):
        require(reader, case, graph=case.twin)
    with pytest.raises(AdmissionError):
        reader.invalidate(case.twin)


@pytest.mark.parametrize("expire", [True, False])
def test_replay_expiry_and_revocation_remove_reviews(case, expire):
    now = [0]
    auth = replace(case.auth, _clock=lambda: now[0], ttl_ns=10)
    handle = auth.admit_fresh()
    writer, reader = AssertionIntakeV2.provision(auth, scope=SCOPE)
    register(writer, case, graph=handle)
    if expire:
        now[0] = 10
    else:
        auth.revoke(handle, scope=SCOPE)
    with pytest.raises(AdmissionError):
        require(reader, case, graph=handle)
    assert writer.cleanup() == 1
    assert writer.cleanup() == 0


def test_registry_does_not_keep_admission_alive(case):
    writer, reader = provision(case, capacity=1)
    handle = case.auth.admit_fresh()
    weak_handle = ref(handle)
    register(writer, case, graph=handle)
    detached = require(reader, case, graph=handle)
    del handle
    gc.collect()
    assert weak_handle() is detached.claim.admission() is None
    register(writer, case)


def test_process_boundary(case, monkeypatch):
    writer, reader = provision(case)
    pid = verification_v2.getpid()
    monkeypatch.setattr(verification_v2, "getpid", lambda: pid + 1)
    with pytest.raises(AdmissionError, match="process"):
        register(writer, case)
    with pytest.raises(AdmissionError, match="process"):
        require(reader, case)


def test_models_and_nested_lists_are_detached(case):
    writer, reader = provision(case)
    register(writer, case)
    bound = require(reader, case)
    case.answer.claims[0].evidence_ids.clear()
    case.evidence.clear()
    assert bound.claim.answer.claims[0][1] == (
        case.first_evidence.evidence_id,
        case.second_evidence.evidence_id,
    )
    assert bound.claim.citations[0].location.start_line == 5
    with pytest.raises(FrozenInstanceError):
        bound.claim.query_text = "tampered"
    with pytest.raises(ValueError, match="Reused"):
        require(reader, case, evidence={case.other.evidence_id: case.other})


@pytest.mark.parametrize("change", ["missing", "wrong_id", "bypass", "cross_revision"])
def test_evidence_rejects_missing_or_substituted_records(case, change):
    writer, reader = provision(case)
    register(writer, case)
    evidence = dict(case.evidence)
    key = case.first_evidence.evidence_id
    if change == "missing":
        del evidence[key]
    elif change == "wrong_id":
        evidence[key] = case.other
    elif change == "bypass":
        evidence[key] = case.first_evidence.model_copy(
            update={"location": case.other.location}
        )
    else:
        foreign = citation(case.new.file_id_for("pay.py"), 5)
        evidence[foreign.evidence_id] = foreign
        answer = case.answer.model_copy(deep=True)
        answer.claims[0].evidence_ids[0] = foreign.evidence_id
        with pytest.raises(ValueError, match="unknown source file"):
            require(reader, case, evidence=evidence, answer=answer)
        return
    with pytest.raises(ValueError):
        require(reader, case, evidence=evidence)


def judgment(case, decision, reason, *, supporting=(), missing=()):
    return JudgmentV2(
        "call_target",
        case.binding,
        case.first.identity,
        case.artifact.fingerprint,
        "codeveridra.k2-verifier/2",
        decision,
        reason,
        supporting,
        missing,
    )


def validate(reader, case, value, required_spans=()):
    return reader.validate_judgment(
        value,
        case.query,
        case.answer,
        case.obligation,
        case.prop,
        graph=case.handle,
        evidence=case.evidence,
        required_spans=required_spans,
    )


@pytest.mark.parametrize(
    ("kind", "decision", "reason"),
    [
        ("call_target", DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED),
        ("branch_condition", DecisionV2.INSUFFICIENT, ReasonCodeV2.BINDING_UNRESOLVED),
        ("call_target", DecisionV2.INSUFFICIENT, ReasonCodeV2.EXECUTION_GUARDS_UNKNOWN),
        (
            "branch_condition",
            DecisionV2.AMBIGUOUS,
            ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
        ),
        ("call_target", DecisionV2.MISMATCH, ReasonCodeV2.BINDING_UNRESOLVED),
    ],
)
def test_judgment_kind_decision_reason_pair_is_closed(case, kind, decision, reason):
    with pytest.raises(ValueError, match="kind, decision or reason"):
        JudgmentV2(
            kind,
            case.binding,
            case.first.identity,
            case.artifact.fingerprint,
            "codeveridra.k2-verifier/2",
            decision,
            reason,
            (),
            (),
        )


def test_judgment_validates_claim_local_citation_order_without_issuing_support(case):
    writer, reader = provision(case)
    register(writer, case)
    ids = (case.first_evidence.evidence_id, case.second_evidence.evidence_id)
    required = (case.first.call.source.span, ByteSpanV1(case.fid, 4, 4, 4, 13))
    value = judgment(
        case, DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED, supporting=ids
    )
    assert validate(reader, case, value, required) is None
    assert case.prop.expected_target_id != case.first.native_resolution.target_id
    assert (
        validate(reader, case, replace(value, supporting_ids=(ids[0],)), (required[0],))
        is None
    )
    for changed in (ids[::-1], (ids[0], case.other.evidence_id)):
        with pytest.raises(ValueError, match="claim-local"):
            validate(reader, case, replace(value, supporting_ids=changed), required)
    with pytest.raises(ValueError, match="citation or missing-span"):
        replace(value, supporting_ids=(ids[0], ids[0]))
    with pytest.raises(ValueError, match="registered assertion"):
        validate(reader, case, replace(value, graph_fingerprint="0" * 64), required)
    with pytest.raises(ValueError, match="do not cover"):
        validate(reader, case, value, (required[0], ByteSpanV1(case.fid, 2, 0, 2, 3)))
    with pytest.raises(AdmissionError):
        validate(provision(case)[1], case, value, required)


def test_missing_span_order_uses_path_bytes_and_full_span(case):
    writer, reader = provision(case)
    register(writer, case)
    pin = case.query.revision
    missing = (
        ByteSpanV1(pin.file_id_for("a.py"), 1, 0, 1, 3),
        ByteSpanV1(case.fid, 2, 0, 4, 4),
        ByteSpanV1(pin.file_id_for("z.py"), 1, 0, 1, 3),
    )
    required = (case.first.call.source.span, *missing[::-1], missing[0])
    value = judgment(
        case,
        DecisionV2.INSUFFICIENT,
        ReasonCodeV2.REQUIRED_CITATION_MISSING,
        missing=missing,
    )
    validate(reader, case, value, required)
    for substitution in (missing[::-1], missing[1:]):
        with pytest.raises(ValueError, match="ordered uncovered"):
            validate(reader, case, replace(value, missing_spans=substitution), required)
    with pytest.raises(ValueError, match="missing-span"):
        replace(value, missing_spans=(missing[0], missing[0]))
    with pytest.raises(ValueError, match="include the exact call"):
        validate(reader, case, value, missing)


def test_unestablished_binding_requires_matching_outcome(case):
    writer, reader = provision(case)
    register(writer, case, reviewed_scope=None)
    valid = judgment(
        case, DecisionV2.INSUFFICIENT, ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED
    )
    validate(reader, case, valid)
    with pytest.raises(ValueError, match="contradicts"):
        validate(
            reader, case, replace(valid, reason_code=ReasonCodeV2.BINDING_UNRESOLVED)
        )


def additional_review(case):
    """Two distinct exact claim bindings in a single immutable answer version."""
    fragment = "That occurrence calls send_sms()."
    answer = case.answer.model_copy(deep=True)
    answer.claims[1] = AnswerClaim(
        text=fragment, evidence_ids=[case.first_evidence.evidence_id]
    )
    binding = replace(
        case.binding,
        claim_index=1,
        claim_start=0,
        claim_end=len(fragment),
        fragment=fragment,
    )
    return answer, replace(case.review, assertion=replace(case.prop, claim=binding))


@pytest.mark.parametrize(
    "change",
    [
        "same_line_subject",
        "target_id",
        "qualified_name",
        "unestablished",
        "established",
    ],
)
def test_live_scope_conflict_across_claims_is_atomic(case, change):
    writer, reader = provision(case, capacity=2)
    answer, review = additional_review(case)
    original, proposed = case.scope, case.scope
    if change == "same_line_subject":
        twin = case.second.call
        assert twin.source.span.start_line == case.occurrence.call_span.start_line
        assert twin.identity != case.first.call.identity
        occurrence = replace(
            case.occurrence, identity=twin.identity, call_span=twin.source.span
        )
        review = replace(
            review,
            assertion=replace(review.assertion, occurrence=occurrence),
            source_anchors=(twin.source,),
        )
        proposed = replace(
            case.scope, occurrence_id=twin.identity, source_anchors=(twin.source,)
        )
    elif change in ("target_id", "qualified_name"):
        email_id = symbol_id_for(
            SourceLocation(file_id=case.fid, start_line=1, end_line=1),
            SymbolKind.FUNCTION,
            "send_email",
        )
        review = replace(
            review,
            assertion=replace(
                review.assertion,
                expected_target_id=email_id,
                expected_qualified_name="send_email",
            ),
        )
        if change == "target_id":
            original = replace(original, target_id=case.prop.expected_target_id)
            proposed = replace(proposed, target_id=email_id)
        else:
            original = replace(original, target_qualified_name="send_sms")
            proposed = replace(proposed, target_qualified_name="send_email")
    elif change == "unestablished":
        proposed = None
    else:
        original = None

    register(writer, case, answer=answer, reviewed_scope=original)
    existing = require(reader, case, answer=answer)
    proposed_binding = scope_of(reader, case, proposed, review.assertion)
    assert proposed_binding.established is (proposed is not None)
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        register(writer, case, answer=answer, review=review, reviewed_scope=proposed)
    with pytest.raises(AdmissionError, match="No live"):
        require(reader, case, answer=answer, assertion=review.assertion)
    assert require(reader, case, answer=answer) is existing

    # Matching scope can still use the second slot, even when the assertion
    # mismatches that scope or identifies a different occurrence.
    register(writer, case, answer=answer, review=review, reviewed_scope=original)
    assert (
        require(
            reader, case, answer=answer, assertion=review.assertion
        ).obligation.scope
        == original
    )


@pytest.mark.parametrize(
    "renewed", [False, True], ids=["answer_revision", "renewed_admission"]
)
def test_live_scope_conflict_crosses_answer_and_admission_keys(case, renewed):
    writer, reader = provision(case)
    register(writer, case)
    proposed = replace(case.scope, target_qualified_name="send_sms")
    graph = case.twin if renewed else case.handle
    if renewed:
        answer, review, lineage = case.answer, case.review, {}
        assert (
            case.auth.admitted_graph(graph, scope=SCOPE).fingerprint
            == case.artifact.fingerprint
        )
    else:
        answer = case.answer.model_copy(update={"answer_id": uuid4()}, deep=True)
        review = replace(
            case.review,
            assertion=replace(
                case.prop, claim=replace(case.binding, answer_id=answer.answer_id)
            ),
        )
        lineage = {"previous_answer": case.answer}
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        register(
            writer,
            case,
            graph=graph,
            answer=answer,
            review=review,
            reviewed_scope=proposed,
            **lineage,
        )
    with pytest.raises(AdmissionError, match="No live"):
        require(
            reader,
            case,
            graph=graph,
            answer=answer,
            assertion=review.assertion,
            **lineage,
        )
    assert require(reader, case).obligation.scope == case.scope


def test_equivalent_scope_retains_metadata_anchors_and_per_assertion_outcome(case):
    writer, reader = provision(case)
    answer, review = additional_review(case)
    original = replace(case.scope, target_qualified_name="send_sms")
    # This whole physical line includes both occurrences, but the independent
    # subject identity remains the first occurrence. Identifier semantics use NFKC.
    whole_line = SourceFragmentV1(
        ByteSpanV1(case.fid, 5, 0, 6, 0), "        send_email(); send_email()\r\n"
    )
    equivalent = replace(
        original,
        target_qualified_name="send_\uff53ms",
        reviewer_id="second reviewer",
        policy_version="scope/2.1",
        source_anchors=(whole_line,),
    )
    review = replace(
        review,
        assertion=replace(review.assertion, expected_qualified_name="send_email"),
    )
    register(writer, case, answer=answer, reviewed_scope=original)
    register(writer, case, answer=answer, review=review, reviewed_scope=equivalent)
    accepted = require(reader, case, answer=answer)
    mismatch = require(reader, case, answer=answer, assertion=review.assertion)
    assert accepted.obligation.established
    assert mismatch.obligation.reason_code is ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH
    assert accepted.obligation.scope == original
    assert mismatch.obligation.scope == equivalent


def test_replacement_waits_for_all_conflicting_live_admissions(case):
    writer, reader = provision(case, capacity=2)
    register(writer, case)
    register(writer, case, graph=case.twin)
    retained = require(reader, case)
    replacement = replace(case.scope, target_qualified_name="send_sms")
    with pytest.raises(AdmissionError, match="registrar"):
        reader.invalidate(case.handle)
    assert writer.invalidate(case.handle) == 1
    with pytest.raises(AdmissionError, match="No live"):
        require(reader, case)
    assert require(reader, case, graph=case.twin).obligation.scope == case.scope
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        register(writer, case, reviewed_scope=replacement)
    assert writer.invalidate(case.twin) == 1
    with pytest.raises(AdmissionError, match="No live"):
        require(reader, case, graph=case.twin)
    register(writer, case, reviewed_scope=replacement)
    assert require(reader, case).obligation.scope == replacement
    assert retained.obligation.scope == case.scope


def test_expiry_releases_scope_and_capacity_without_renewing_duplicates(case):
    now = [0]
    writer, reader = provision(case, capacity=1, ttl_ns=10, clock=lambda: now[0])
    register(writer, case)
    now[0] = 9
    register(writer, case)
    replacement = replace(case.scope, target_qualified_name="send_sms")
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        register(writer, case, graph=case.twin, reviewed_scope=replacement)
    now[0] = 10
    with pytest.raises(AdmissionError, match="No live"):
        require(reader, case)
    register(writer, case, graph=case.twin, reviewed_scope=replacement)
    assert require(reader, case, graph=case.twin).obligation.scope == replacement
    assert writer.cleanup() == 0


@pytest.mark.parametrize(
    "separate_query", [False, True], ids=["distinct_obligation", "distinct_query"]
)
def test_independent_consistency_domains_are_isolated(case, separate_query):
    writer, reader = provision(case)
    register(writer, case)
    query = case.query
    answer = case.answer
    if separate_query:
        query = query.model_copy(
            update={
                "query_id": uuid4(),
                "text": "Which target is asserted at the second call?",
            }
        )
        answer = answer.model_copy(
            update={"answer_id": uuid4(), "query_id": query.query_id}
        )
    obligation = case.obligation.model_copy(
        update={
            "obligation_id": uuid4(),
            "query_id": query.query_id,
            "requirement": "Identify the target of the second call.",
        }
    )
    second = case.second.call
    occurrence = replace(
        case.occurrence, identity=second.identity, call_span=second.source.span
    )
    binding = replace(
        case.binding,
        query_id=query.query_id,
        answer_id=answer.answer_id,
        obligation_id=obligation.obligation_id,
    )
    assertion = replace(case.prop, claim=binding, occurrence=occurrence)
    review = replace(case.review, assertion=assertion, source_anchors=(second.source,))
    scope = replace(
        case.scope,
        query_id=query.query_id,
        obligation_id=obligation.obligation_id,
        requirement=obligation.requirement,
        occurrence_id=second.identity,
        source_anchors=(second.source,),
    )
    register(
        writer,
        case,
        query=query,
        answer=answer,
        obligation=obligation,
        review=review,
        reviewed_scope=scope,
    )
    assert (
        require(
            reader,
            case,
            query=query,
            answer=answer,
            obligation=obligation,
            assertion=assertion,
        ).obligation.scope
        == scope
    )
    assert require(reader, case).obligation.scope == case.scope


def test_concurrent_conflicting_registrations_publish_only_one(case):
    writer, reader = provision(case, capacity=2)
    answer, review = additional_review(case)
    barrier = Barrier(2)
    alternatives = (
        (case.review, case.scope),
        (review, replace(case.scope, target_qualified_name="send_sms")),
    )

    def publish(item):
        candidate, scope = item
        barrier.wait(timeout=10)
        try:
            register(
                writer, case, answer=answer, review=candidate, reviewed_scope=scope
            )
        except ValueError as error:
            assert "Conflicting independently reviewed obligation scope" in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = tuple(pool.map(publish, alternatives))
    assert sum(outcomes) == 1
    for (candidate, scope), accepted in zip(alternatives, outcomes, strict=True):
        if accepted:
            assert (
                require(
                    reader, case, answer=answer, assertion=candidate.assertion
                ).obligation.scope
                == scope
            )
        else:
            with pytest.raises(AdmissionError, match="No live"):
                require(reader, case, answer=answer, assertion=candidate.assertion)


def test_uncertain_singleton_intake_does_not_promote_target(singleton_history):
    _, old, _, authority, _, candidate = singleton_history
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    graph = authority.admitted_graph(handle, scope=authority.scope)
    writer, reader = AssertionIntakeV2.provision(authority, scope=authority.scope)
    file_id = old.file_id_for("app.py")
    identity = (RelationKind.CALLS, file_id, 5)
    anchor = SourceFragmentV1(ByteSpanV1(file_id, 12, 0, 12, 8), "choice()")
    target = symbol_id_for(
        SourceLocation(file_id=file_id, start_line=11, end_line=11),
        SymbolKind.FUNCTION,
        "choice",
    )
    snippet = citation(file_id, 12)
    evidence = {snippet.evidence_id: snippet}
    query = UserQuery(
        query_id=uuid4(), revision=old, text="Which target does choice() resolve to?"
    )
    text = "The call resolves to choice."
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[AnswerClaim(text=text, evidence_ids=[snippet.evidence_id])],
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.CALL_TARGET,
    )
    binding = ClaimBindingV2(
        query.query_id,
        RevisionV1.from_shared(old),
        answer.answer_id,
        0,
        0,
        len(text),
        text,
        obligation.obligation_id,
    )
    occurrence = OccurrenceAssertionV2(
        identity, anchor.span, None, None, None, "module", structural("choice")
    )
    assertion = PropositionV2(binding, occurrence, target, "choice")
    review = ReviewedAssertionV2(
        assertion, "assertion fixture", "assertion/2", (anchor,)
    )
    scope = ReviewedObligationScopeV2(
        query.query_id,
        binding.revision,
        obligation.obligation_id,
        obligation.requirement,
        obligation.kind,
        identity,
        None,
        None,
        (anchor,),
        "scope fixture",
        "scope/2",
    )
    writer.register_reviewed(
        query,
        answer,
        obligation,
        review,
        graph=handle,
        evidence=evidence,
        reviewed_scope=scope,
    )
    bound = reader.require_reviewed(
        query, answer, obligation, assertion, graph=handle, evidence=evidence
    )
    native = lookup_occurrence_v2(
        handle, identity, authority=authority, scope=authority.scope, artifact=graph
    )
    assert bound.obligation.established and bound.assertion == assertion
    assert native.native_resolution.state is Resolution.UNCERTAIN
    assert native.native_resolution.candidate_ids == (target,)
    assert native.native_resolution.target_id is None
