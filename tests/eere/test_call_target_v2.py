"""Call-target judgments against independently replayed historical S1–S5 evidence."""

from dataclasses import FrozenInstanceError, replace
from inspect import signature
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.eere import call_target_v2
from src.eere.call_target_v2 import CallTargetVerifierV2
from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    admit_replayed_graph_v2,
)
from src.eere.verification_v2 import (
    AssertionIntakeV2,
    ClaimBindingV2,
    DecisionV2,
    GuardPropositionV2,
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
from src.schemas.code import SymbolKind, symbol_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceLocation
from tests.eere import test_verification_v2 as intake_fixtures
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration

authorized = intake_fixtures.authorized
_payment_binding_case = intake_fixtures.case
citation = intake_fixtures.citation
structural = intake_fixtures.structural
SCOPE = "call-target-history"

APP = (
    "from notifications import send_email as notify\r\n"  # 1
    "from alternate import send_email as other_notify\n"  # 2
    "notify(); other_notify()\r"  # 3
    "missing()\n"  # 4
    "ignored = lambda: notify()\r\n"  # 5
    "if False:\n"  # 6
    "    notify()\r\n"  # 7
    "if flag:\r"  # 8
    "    def choose(): pass\n"  # 9
    "else:\r\n"  # 10
    "    def choose(): pass\r"  # 11
    "choose()\n"  # 12
    "if flag:\n"  # 13
    "    def maybe(): pass\r\n"  # 14
    "maybe()\r"  # 15
    "def caf\u00e9(): pass\r\n"  # 16
    "cafe\u0301()\n"  # 17
    "notify(\r\n"  # 18
    ")\r"  # 19
    "if notify():\n"  # 20
    "    pass\n"  # 21
    "assert notify()\n"  # 22
    "def delayed(x=notify()): pass\n"  # 23
)


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("k2-call-target-history")
    old = commit_fixture(
        root,
        {
            "app.py": APP,
            "notifications.py": "def send_email(): pass\r\n",
            "alternate.py": "def send_email(): pass\n",
        },
    )
    write_files(
        root,
        {"app.py": "other_notify()\n", "notifications.py": "def changed(): pass\n"},
    )
    git(root, "add", "app.py", "notifications.py")
    git(root, "commit", "-m", "newer")
    newer = CommitRef(repo_id=old.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty_worktree()\r\n"})
    authority = ReplayAuthorityV2(
        RevisionV1.from_shared(old), configuration(), root, root, SCOPE
    )
    original = authority.rebuild()
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    artifact = authority.admitted_graph(handle, scope=SCOPE)
    return authority, handle, artifact, old, newer


def symbol(revision, path, line, name):
    location = SourceLocation(
        file_id=revision.file_id_for(path), start_line=line, end_line=line
    )
    return symbol_id_for(location, SymbolKind.FUNCTION, name)


def provision(authority):
    registrar, reader = AssertionIntakeV2.provision(authority, scope=authority.scope)
    service = CallTargetVerifierV2(
        authority=authority, reader=reader, scope=authority.scope
    )
    return registrar, reader, service


def registered(case, *, reviewed_scope=True):
    writer, reader, verifier = provision(case.auth)
    writer.register_reviewed(
        case.query,
        case.answer,
        case.obligation,
        case.review,
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=case.scope if reviewed_scope else None,
    )
    return writer, reader, verifier


def verify(service, case, **changes):
    inputs = {
        "query": case.query,
        "answer": case.answer,
        "obligation": case.obligation,
        "proposition": case.prop,
        "graph": case.handle,
        "evidence": case.evidence,
    }
    return service.verify_proposition_v2(**(inputs | changes))


def change_assertion(case, **changes):
    case.prop = replace(case.prop, **changes)
    case.review = replace(case.review, assertion=case.prop)


@pytest.fixture
def payment_case(_payment_binding_case):
    case = _payment_binding_case
    # K2.V2.2 binds the asserted context without adjudicating it. The original
    # fixture leaves the definition field empty. This call is in the body.
    case.occurrence = replace(case.occurrence, expected_definition_field="body")
    change_assertion(case, occurrence=case.occurrence)
    return case


def payment_target(case):
    return symbol(case.query.revision, "pay.py", 1, "send_email")


def target_case(
    history,
    *,
    ordinal,
    source,
    selector,
    coords,
    target,
    name,
    citations=None,
    definition_line=None,
):
    auth, handle, artifact, old, _ = history
    fid = old.file_id_for("app.py")
    identity = (RelationKind.CALLS, fid, ordinal)
    span = ByteSpanV1(fid, *coords)
    anchor = SourceFragmentV1(span, source)
    lexical_owner = (
        symbol(old, "app.py", definition_line, "delayed")
        if definition_line is not None
        else None
    )
    occurrence = OccurrenceAssertionV2(
        identity,
        span,
        lexical_owner,
        None,
        "args" if definition_line is not None else None,
        "unsupported_anonymous_scope" if ordinal == 3 else "module",
        structural(selector),
    )
    text = f"The call resolves to {name}."
    query = UserQuery(
        query_id=uuid4(), revision=old, text=f"Which target does {source} resolve to?"
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.CALL_TARGET,
    )
    cited = citations if citations is not None else (citation(fid, coords[0]),)
    evidence = {item.evidence_id: item for item in cited}
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[
            AnswerClaim(text=text, evidence_ids=[item.evidence_id for item in cited])
        ],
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
    prop = PropositionV2(binding, occurrence, target, name)
    review = ReviewedAssertionV2(prop, "claim fixture", "assertion/2", (anchor,))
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
    return SimpleNamespace(**locals())


@pytest.mark.parametrize("correct", [True, False])
def test_resolved_call_preserves_reviewed_answer_and_uses_native_target(
    payment_case, correct
):
    case = payment_case
    if correct:
        answer = case.answer.model_copy(deep=True)
        fragment = "process_payment() calls send_email()."
        answer.claims[0] = AnswerClaim(
            text="\u00e9\U0001f4dd " + fragment,
            evidence_ids=answer.claims[0].evidence_ids,
        )
        binding = replace(case.binding, fragment=fragment, claim_end=3 + len(fragment))
        change_assertion(
            case,
            claim=binding,
            expected_target_id=payment_target(case),
            expected_qualified_name="send_email",
        )
        case.answer = answer
    _, reader, service = registered(case)
    judgment = verify(service, case)
    expected = (
        (DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED)
        if correct
        else (DecisionV2.MISMATCH, ReasonCodeV2.TARGET_MISMATCH)
    )
    assert (judgment.decision, judgment.reason_code) == expected
    assert judgment.supporting_ids == (
        (case.first_evidence.evidence_id,) if correct else ()
    )
    assert judgment.missing_spans == ()
    assert judgment.claim.fragment == case.prop.claim.fragment
    if not correct:
        structural_only = intake_fixtures.judgment(
            case,
            DecisionV2.SUPPORTED,
            ReasonCodeV2.TARGET_CORROBORATED,
            supporting=(case.first_evidence.evidence_id,),
        )
        assert (
            intake_fixtures.validate(
                reader, case, structural_only, (case.first.call.source.span,)
            )
            is None
        )
        assert judgment.decision is DecisionV2.MISMATCH


@pytest.mark.parametrize(
    "use_first", [True, False], ids=["correct_alias", "same_symbol_name_wrong_id"]
)
def test_alias_resolution_uses_original_import_and_target_identity(history, use_first):
    old = history[3]
    asserted_id = symbol(
        old, "notifications.py" if use_first else "alternate.py", 1, "send_email"
    )
    case = target_case(
        history,
        ordinal=0,
        source="notify()",
        selector="notify",
        coords=(3, 0, 3, 8),
        target=asserted_id,
        name="send_email",
    )
    _, _, service = registered(case)
    value = verify(service, case)
    assert value.decision is (
        DecisionV2.SUPPORTED if use_first else DecisionV2.MISMATCH
    )
    assert value.reason_code is (
        ReasonCodeV2.TARGET_CORROBORATED if use_first else ReasonCodeV2.TARGET_MISMATCH
    )


def test_parallel_calls_on_same_line_resolve_to_different_ids(history):
    old = history[3]
    for ordinal, source, coords, path in (
        (0, "notify()", (3, 0, 3, 8), "notifications.py"),
        (1, "other_notify()", (3, 10, 3, 24), "alternate.py"),
    ):
        case = target_case(
            history,
            ordinal=ordinal,
            source=source,
            selector=source[:-2],
            coords=coords,
            target=symbol(old, path, 1, "send_email"),
            name="send_email",
        )
        _, _, service = registered(case)
        judgment = verify(service, case)
        assert judgment.occurrence_id == (RelationKind.CALLS, case.fid, ordinal)
        assert judgment.decision is DecisionV2.SUPPORTED


@pytest.mark.parametrize(
    ("ordinal", "text", "coords", "definition", "decision", "reason"),
    [
        (
            6,
            "maybe()",
            (15, 0, 15, 7),
            (14, "maybe"),
            DecisionV2.AMBIGUOUS,
            ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
        ),
        (
            5,
            "choose()",
            (12, 0, 12, 8),
            (11, "choose"),
            DecisionV2.AMBIGUOUS,
            ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
        ),
        (
            5,
            "choose()",
            (12, 0, 12, 8),
            (16, "caf\u00e9"),
            DecisionV2.AMBIGUOUS,
            ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
        ),
        (
            2,
            "missing()",
            (4, 0, 4, 9),
            (16, "caf\u00e9"),
            DecisionV2.INSUFFICIENT,
            ReasonCodeV2.BINDING_UNRESOLVED,
        ),
        (
            3,
            "notify()",
            (5, 18, 5, 26),
            (16, "caf\u00e9"),
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
        ),
    ],
    ids=[
        "singleton",
        "multiple_member",
        "multiple_nonmember",
        "unresolved",
        "omitted_lambda",
    ],
)
def test_open_native_states_and_omission_remain_distinct(
    history, ordinal, text, coords, definition, decision, reason
):
    case = target_case(
        history,
        ordinal=ordinal,
        source=text,
        selector=text[:-2],
        coords=coords,
        target=symbol(history[3], "app.py", *definition),
        name=definition[1],
    )
    _, _, service = registered(case)
    record = next(
        item for item in case.artifact.content.records if item.identity == case.identity
    )
    if ordinal == 6:
        assert record.native_resolution.candidate_ids == (case.target,)
        assert record.native_resolution.target_id is None
    elif ordinal == 5:
        assert len(record.native_resolution.candidate_ids) == 2
    elif ordinal == 3:
        assert (
            record.shared_value is None
            and record.identity in case.artifact.content.omitted_identities
        )
    value = verify(service, case)
    assert (value.decision, value.reason_code) == (decision, reason)
    assert value.supporting_ids == value.missing_spans == ()


def test_multiline_coverage_uses_claim_local_lines_and_preserves_order(history):
    old = history[3]
    fid = old.file_id_for("app.py")
    first, last, all_lines = citation(fid, 18), citation(fid, 19), citation(fid, 17)
    case = target_case(
        history,
        ordinal=8,
        source="notify(\r\n)",
        selector="notify",
        coords=(18, 0, 19, 1),
        target=symbol(old, "notifications.py", 1, "send_email"),
        name="send_email",
        citations=(last, all_lines, first),
    )
    _, _, service = registered(case)
    value = verify(service, case)
    assert value.supporting_ids == (last.evidence_id, first.evidence_id)

    answer = case.answer.model_copy(update={"answer_id": uuid4()}, deep=True)
    answer.claims[0].evidence_ids.remove(last.evidence_id)
    answer.claims.append(
        AnswerClaim(text="Another claim.", evidence_ids=[last.evidence_id])
    )
    change_assertion(case, claim=replace(case.binding, answer_id=answer.answer_id))
    case.answer = answer
    _, _, service = registered(case)
    value = verify(service, case)
    assert value.decision is DecisionV2.INSUFFICIENT
    assert value.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING
    assert value.missing_spans == (case.span,) and value.supporting_ids == ()


def test_unicode_historical_dirty_checkout_and_deterministic_immutability(history):
    old, newer = history[3:]
    case = target_case(
        history,
        ordinal=7,
        source="cafe\u0301()",
        selector="caf\u00e9",
        coords=(17, 0, 17, 8),
        target=symbol(old, "app.py", 16, "caf\u00e9"),
        name="cafe\u0301",
    )
    assert old != newer
    assert (case.auth.local_root / "app.py").read_bytes() == b"dirty_worktree()\r\n"
    before = canonical_graph_evidence_v1(case.artifact)
    asserted = case.prop
    _, reader, service = registered(case)
    value = verify(service, case)
    assert value.decision is DecisionV2.SUPPORTED and verify(service, case) == value
    assert case.artifact.content.source_texts[case.fid] == APP
    assert canonical_graph_evidence_v1(case.artifact) == before
    assert (
        reader.require_reviewed(
            case.query,
            case.answer,
            case.obligation,
            asserted,
            graph=case.handle,
            evidence=case.evidence,
        ).assertion
        == asserted
    )
    with pytest.raises(FrozenInstanceError):
        value.decision = DecisionV2.MISMATCH


@pytest.mark.parametrize(
    ("ordinal", "coords", "decision", "reason", "definition_line"),
    [
        (
            4,
            (7, 4, 7, 12),
            DecisionV2.SUPPORTED,
            ReasonCodeV2.TARGET_CORROBORATED,
            None,
        ),
        (
            9,
            (20, 3, 20, 11),
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
            None,
        ),
        (
            10,
            (22, 7, 22, 15),
            DecisionV2.UNSUPPORTED,
            ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
            None,
        ),
        (
            11,
            (23, 14, 23, 22),
            DecisionV2.SUPPORTED,
            ReasonCodeV2.TARGET_CORROBORATED,
            23,
        ),
    ],
    ids=["if_false_static_only", "condition_test", "assert", "definition_time"],
)
def test_static_context_and_unsupported_observations(
    history, ordinal, coords, decision, reason, definition_line
):
    case = target_case(
        history,
        ordinal=ordinal,
        source="notify()",
        selector="notify",
        coords=coords,
        target=symbol(history[3], "notifications.py", 1, "send_email"),
        name="send_email",
        definition_line=definition_line,
    )
    _, _, service = registered(case)
    value = verify(service, case)
    assert (value.decision, value.reason_code) == (decision, reason)
    with pytest.raises(ValueError, match="call-target obligation"):
        verify(
            service,
            case,
            obligation=case.obligation.model_copy(
                update={"kind": ObligationKind.RUNTIME_OBSERVATION}
            ),
        )
    assert not hasattr(value, "executed")


@pytest.mark.parametrize("established", [False, True])
def test_independent_scope_precedes_semantic_target_and_coverage(
    payment_case, established
):
    case = payment_case
    if established:
        case.scope = replace(
            case.scope,
            occurrence_id=case.second.identity,
            source_anchors=(case.second.call.source,),
        )
    _, _, service = registered(case, reviewed_scope=established)
    value = verify(service, case)
    assert (value.decision, value.reason_code) == (
        (DecisionV2.MISMATCH, ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH)
        if established
        else (DecisionV2.INSUFFICIENT, ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED)
    )
    assert value.supporting_ids == value.missing_spans == ()


def test_substituted_occurrence_or_unregistered_proposition_never_reaches_adjudication(
    payment_case,
):
    case = payment_case
    _, _, service = registered(case)
    twin = replace(
        case.prop.occurrence,
        identity=case.second.identity,
        call_span=case.second.call.source.span,
    )
    for another in (
        replace(case.prop, occurrence=twin),
        replace(case.prop, expected_target_id=payment_target(case)),
    ):
        with pytest.raises(ValueError, match="Substituted reviewed assertion"):
            verify(service, case, proposition=another)
    _, _, unrelated = provision(case.auth)
    with pytest.raises(AdmissionError, match="No live"):
        verify(unrelated, case)
    with pytest.raises(TypeError, match="call-target PropositionV2"):
        verify(
            service,
            case,
            proposition=GuardPropositionV2(case.binding, case.occurrence, ()),
        )
    with pytest.raises(TypeError):
        verify(
            service,
            case,
            proposition=JudgmentV2(
                "call_target",
                case.binding,
                case.first.identity,
                case.artifact.fingerprint,
                "codeveridra.k2-verifier/2",
                DecisionV2.SUPPORTED,
                ReasonCodeV2.TARGET_CORROBORATED,
                (case.first_evidence.evidence_id,),
                (),
            ),
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("expected_callee_ast", structural("send_sms"), "callee selector"),
        ("expected_body_owner_id", None, "ownership"),
        ("expected_lexical_owner_id", None, "ownership"),
        ("expected_definition_field", "decorator_list", "ownership"),
        ("expected_execution_context", "module", "ownership"),
    ],
)
def test_registered_assertion_cannot_replace_native_selector_or_context(
    payment_case, field, value, message
):
    case = payment_case
    change_assertion(case, occurrence=replace(case.prop.occurrence, **{field: value}))
    _, _, service = registered(case)
    with pytest.raises(ValueError, match=message):
        verify(service, case)


@pytest.mark.parametrize(
    "missing", ["call", "definition", "import", "binding", "layer"]
)
def test_incomplete_replayed_references_cannot_produce_false_support(
    history, monkeypatch, missing
):
    case = target_case(
        history,
        ordinal=0,
        source="notify()",
        selector="notify",
        coords=(3, 0, 3, 8),
        target=symbol(history[3], "notifications.py", 1, "send_email"),
        name="send_email",
    )
    _, _, service = registered(case)
    real_lookup = call_target_v2.lookup_occurrence_v2
    kinds = {
        "call": RelationKind.CALLS,
        "definition": RelationKind.DEFINES,
        "import": RelationKind.IMPORTS,
    }

    def omit(handle, identity, **context):
        if identity[0] is kinds.get(missing):
            return None
        record = real_lookup(handle, identity, **context)
        if identity == case.identity and missing == "binding":
            return replace(
                record, native_resolution=replace(record.native_resolution, bindings=())
            )
        if identity == case.identity and missing == "layer":
            # Simulate a broken handoff without mutating admitted records.
            replacement = replace(record)
            object.__setattr__(replacement, "consolidated_resolution", None)
            return replacement
        return record

    # Fault injection only for rejection. Successful judgments use the real producer.
    monkeypatch.setattr(call_target_v2, "lookup_occurrence_v2", omit)
    message = {
        "binding": "native binding provenance",
        "layer": "Contradictory admitted native",
    }.get(missing, "Native occurrence is absent")
    with pytest.raises(ValueError, match=message):
        verify(service, case)


def test_absent_and_malformed_native_assertions_are_rejected_at_intake(payment_case):
    case = payment_case
    writer, _, _ = provision(case.auth)
    change_assertion(
        case,
        occurrence=replace(
            case.prop.occurrence, identity=(RelationKind.CALLS, case.fid, 100)
        ),
    )
    with pytest.raises(ValueError, match="Native call is absent"):
        writer.register_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.review,
            graph=case.handle,
            evidence=case.evidence,
            reviewed_scope=case.scope,
        )
    for ordinal in (-1, True):
        with pytest.raises((ValueError, TypeError)):
            replace(
                case.prop.occurrence, identity=(RelationKind.CALLS, case.fid, ordinal)
            )


def test_admission_artifact_and_revision_provenance(payment_case):
    case = payment_case
    _, _, service = registered(case)
    with pytest.raises(AdmissionError, match="No live"):
        verify(service, case, graph=case.twin)
    profile = replace(case.auth.producer_config, implementation_commit="b" * 40)
    foreign = replace(case.auth, producer_config=profile)
    other_handle = foreign.admit_fresh()
    assert (
        foreign.admitted_graph(other_handle, scope=foreign.scope).fingerprint
        != case.artifact.fingerprint
    )
    with pytest.raises(AdmissionError):
        verify(service, case, graph=other_handle)
    with pytest.raises(ValueError, match="differs"):
        verify(
            service, case, query=case.query.model_copy(update={"revision": case.new})
        )
    citation_other = citation(case.new.file_id_for("pay.py"), 5)
    answer = case.answer.model_copy(deep=True)
    answer.claims[0].evidence_ids[:] = [citation_other.evidence_id]
    with pytest.raises(ValueError, match="unknown source file"):
        verify(
            service,
            case,
            answer=answer,
            evidence=case.evidence | {citation_other.evidence_id: citation_other},
        )


@pytest.mark.parametrize("invalidate", ["expire", "replay", "review"])
def test_expired_and_invalidated_admission_or_review_reject(payment_case, invalidate):
    case = payment_case
    now = [0]
    case.auth = replace(case.auth, _clock=lambda: now[0], ttl_ns=10)
    case.handle = case.auth.admit_fresh()
    writer, _, service = registered(case)
    if invalidate == "expire":
        now[0] = 10
    elif invalidate == "replay":
        case.auth.revoke(case.handle, scope=case.auth.scope)
    else:
        assert writer.invalidate(case.handle) == 1
        assert case.auth.admitted_graph(case.handle, scope=case.auth.scope)
    with pytest.raises(AdmissionError):
        verify(service, case)


def test_request_signature_cannot_override_expected_judgment_spans_or_scope(
    payment_case,
):
    case = payment_case
    _, _, service = registered(case)
    assert tuple(signature(service.verify_proposition_v2).parameters) == (
        "query",
        "answer",
        "obligation",
        "proposition",
        "graph",
        "evidence",
        "previous_answer",
    )
    for argument in (
        "required_spans",
        "judgment",
        "reviewed_scope",
        "reader",
        "gold_target",
    ):
        with pytest.raises(TypeError):
            verify(service, case, **{argument: None})


def test_intake_keeps_live_semantic_scope_consistency_before_verification(payment_case):
    case = payment_case
    writer, _, service = registered(case)
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        writer.register_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.review,
            graph=case.twin,
            evidence=case.evidence,
            reviewed_scope=replace(case.scope, target_qualified_name="send_sms"),
        )
    assert verify(service, case).reason_code is ReasonCodeV2.TARGET_MISMATCH
