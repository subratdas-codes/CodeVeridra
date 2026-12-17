"""Guard verification against genuinely replayed Git history."""

from dataclasses import FrozenInstanceError, replace
from inspect import signature
from io import StringIO
from types import MappingProxyType, SimpleNamespace
from uuid import uuid4

import pytest

from src.eere import guard_verification_v2
from src.eere.call_target_v2 import CallTargetVerifierV2
from src.eere.guard_verification_v2 import GuardVerifierV2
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
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    RevisionV1,
    SourceFragmentV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.schemas.code import BranchKind, SymbolKind, symbol_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceLocation
from tests.eere.test_verification_v2 import citation, structural
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration

SCOPE = "guard-history"
APP = (
    "def send(): pass\n"
    "if ready:\r\n"
    "    first(); other()\r"
    "    if approved:\n"
    "        second()\r\n"
    "    else:\r"
    "        third()\n"
    "elif approved:\r\n"
    "    fourth()\n"
    "else:\r"
    "    fifth()\n"
    "if ready:\n"
    "    def delayed():\n"
    "        send()\r\n"
    "    def configured(arg=send()):\n"
    "        pass\n"
    "if (\r\n"
    "    cafe\u0301\r\n"
    "    and approved\r\n"
    "):\r\n"
    "    multiline()\n"
    "if ready:\n"
    "    separate()\n"
    "else:\n"
    "    alternate()\n"
    "idle()\n"
    "idle_lambda = lambda: send()\n"
    "assert send()\n"
    "if send():\n"
    "    pass\n"
    "if approved:\n"
    "    send()\n"
)
with StringIO(APP, newline="") as lines:
    PHYSICAL_LINES = tuple(lines)
CALLS = (
    (3, "first()"),
    (3, "other()"),
    (5, "second()"),
    (7, "third()"),
    (9, "fourth()"),
    (11, "fifth()"),
    (14, "send()"),
    (15, "send()"),
    (21, "multiline()"),
    (23, "separate()"),
    (25, "alternate()"),
    (26, "idle()"),
    (27, "send()"),
    (28, "send()"),
    (29, "send()"),
    (32, "send()"),
)


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("k2-guard-history")
    old = commit_fixture(root, {"app.py": APP})
    write_files(root, {"app.py": "newer()\n"})
    git(root, "add", "app.py")
    git(root, "commit", "-m", "newer guard fixture")
    newer = CommitRef(repo_id=old.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty_worktree()\r\n"})
    authority = ReplayAuthorityV2(
        RevisionV1.from_shared(old), configuration(), root, root, SCOPE
    )
    original = authority.rebuild()
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    twin = admit_replayed_graph_v2(candidate, authority=authority)
    artifact = authority.admitted_graph(handle, scope=SCOPE)
    return authority, handle, artifact, old, newer, twin


def part(fid, line, text):
    physical = PHYSICAL_LINES[line - 1]
    start = len(physical[: physical.index(text)].encode("utf-8"))
    return SourceFragmentV1(
        ByteSpanV1(fid, line, start, line, start + len(text.encode("utf-8"))), text
    )


def guard(fid, ordinal, expression, *, false=None):
    identity = (fid, ordinal)
    if false is None:
        return GuardAssertionV2(
            identity, structural(expression), BranchKind.IF_TRUE, ()
        )
    line, text, following = false
    next_condition = (fid, following) if following is not None else None
    transition = TransitionAssertionV2(
        identity,
        "elif" if following is not None else "else",
        next_condition,
        part(fid, line, text),
    )
    return GuardAssertionV2(
        identity, structural(expression), BranchKind.IF_FALSE, (transition,)
    )


def inventory(fid, label):
    ready = guard(fid, 0, "ready")
    approved = guard(fid, 1, "approved")
    earlier_false = guard(fid, 0, "ready", false=(8, "elif approved:", 2))
    return {
        "ready": (ready,),
        "nested": (ready, approved),
        "inner_else": (ready, guard(fid, 1, "approved", false=(6, "else:", None))),
        "elif": (earlier_false, guard(fid, 2, "approved")),
        "else": (earlier_false, guard(fid, 2, "approved", false=(10, "else:", None))),
        "configured": (guard(fid, 3, "ready"),),
        "multiline": (guard(fid, 4, "caf\u00e9 and approved"),),
        "separate": (guard(fid, 5, "ready"),),
        "alternate": (guard(fid, 5, "ready", false=(24, "else:", None)),),
        "approved": (guard(fid, 7, "approved"),),
        "empty": (),
    }[label]


def build_case(
    history,
    ordinal,
    label,
    cited_lines,
    *,
    text="The complete execution guards are as reviewed.",
):
    authority, handle, artifact, old, newer, twin = history
    fid = old.file_id_for("app.py")
    identity = (RelationKind.CALLS, fid, ordinal)
    line, name = CALLS[ordinal]
    anchor = part(fid, line, name)
    owner = None
    field = None
    if ordinal in (6, 7):
        owner_line, owner_name = (13, "delayed") if ordinal == 6 else (15, "configured")
        owner = symbol_id_for(
            SourceLocation(file_id=fid, start_line=owner_line, end_line=owner_line),
            SymbolKind.FUNCTION,
            owner_name,
        )
        field = "body" if ordinal == 6 else "args"
    context = {6: "function_body", 12: "unsupported_anonymous_scope"}.get(
        ordinal, "module"
    )
    occurrence = OccurrenceAssertionV2(
        identity,
        anchor.span,
        owner,
        owner if ordinal == 6 else None,
        field,
        context,
        structural(name[:-2]),
    )
    query = UserQuery(
        query_id=uuid4(),
        revision=old,
        text=f"What are all recorded execution guards for {name}?",
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.BRANCH_CONDITION,
    )
    citations = tuple(citation(fid, n) for n in cited_lines)
    evidence = {item.evidence_id: item for item in citations}
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[AnswerClaim(text=text, evidence_ids=list(evidence))],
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
    prop = GuardPropositionV2(binding, occurrence, inventory(fid, label))
    review = ReviewedAssertionV2(prop, "claim-review fixture", "assertion/2", (anchor,))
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
        "obligation fixture",
        "scope/2",
    )
    return SimpleNamespace(**locals())


def provision(case):
    registrar, reader = AssertionIntakeV2.provision(
        case.authority, scope=case.authority.scope
    )
    return (
        registrar,
        reader,
        GuardVerifierV2(
            authority=case.authority, reader=reader, scope=case.authority.scope
        ),
    )


def register(writer, case, **changes):
    args = {
        "query": case.query,
        "answer": case.answer,
        "obligation": case.obligation,
        "review": case.review,
        "graph": case.handle,
        "evidence": case.evidence,
        "reviewed_scope": case.scope,
    }
    writer.register_reviewed(**(args | changes))


def verify(service, case, **changes):
    args = {
        "query": case.query,
        "answer": case.answer,
        "obligation": case.obligation,
        "proposition": case.prop,
        "graph": case.handle,
        "evidence": case.evidence,
    }
    return service.verify_guard_v2(**(args | changes))


def registered(case, **changes):
    writer, reader, service = provision(case)
    register(writer, case, **changes)
    return writer, reader, service


def change(case, **changes):
    case.prop = replace(case.prop, **changes)
    case.review = replace(case.review, assertion=case.prop)


@pytest.mark.parametrize(
    ("ordinal", "label", "cited_lines"),
    [
        (0, "ready", (3, 2)),
        (1, "ready", (2, 3)),
        (2, "nested", (5, 4, 2)),
        (3, "inner_else", (7, 6, 4, 2)),
        (4, "elif", (9, 8, 2)),
        (5, "else", (11, 10, 8, 2)),
        (6, "empty", (14,)),
        (7, "configured", (12, 15)),
        (8, "multiline", (21, 20, 19, 18, 17)),
        (10, "alternate", (25, 24, 22)),
        (11, "empty", (26,)),
        (15, "approved", (31, 32)),
    ],
)
def test_exact_complete_inventory_supports_with_claim_local_citations(
    history, ordinal, label, cited_lines
):
    case = build_case(history, ordinal, label, cited_lines)
    _, reader, service = registered(case)
    value = verify(service, case)
    assert (value.decision, value.reason_code) == (
        DecisionV2.SUPPORTED,
        ReasonCodeV2.GUARDS_CORROBORATED,
    )
    assert value.occurrence_id == case.identity
    assert value.supporting_ids == tuple(case.evidence) and value.missing_spans == ()
    if ordinal == 6:
        native = lookup_occurrence_v2(
            case.handle,
            case.identity,
            authority=case.authority,
            scope=SCOPE,
            artifact=case.artifact,
        )
        assert native.context.lexical_guards and native.context.execution_guards == ()
    if ordinal == 8:
        assert case.artifact.content.source_texts[case.fid] == APP
        assert (
            case.old != case.newer
            and (case.authority.local_root / "app.py").read_bytes()
            == b"dirty_worktree()\r\n"
        )
        original = canonical_graph_evidence_v1(case.artifact)
        assert verify(service, case) == value
        assert canonical_graph_evidence_v1(case.artifact) == original
        assert (
            reader.require_reviewed(
                case.query,
                case.answer,
                case.obligation,
                case.prop,
                graph=case.handle,
                evidence=case.evidence,
            ).assertion
            == case.prop
        )
        with pytest.raises(FrozenInstanceError):
            value.decision = DecisionV2.MISMATCH


@pytest.mark.parametrize(
    "mistake",
    [
        "expression",
        "polarity",
        "incomplete_inventory",
        "missing_false",
        "reordered",
        "same_expression_other_id",
        "wrong_transition",
        "wrong_boolean_order",
        "normalized_expression_other_id",
    ],
)
def test_complete_inventory_mismatches_even_without_citations(history, mistake):
    ordinal, label = {
        "incomplete_inventory": (2, "nested"),
        "missing_false": (4, "elif"),
        "reordered": (5, "else"),
        "wrong_transition": (10, "alternate"),
        "wrong_boolean_order": (8, "multiline"),
        "normalized_expression_other_id": (15, "approved"),
    }.get(mistake, (0, "ready"))
    case = build_case(
        history,
        ordinal,
        label,
        (),
        text="I assert this exact, complete guard inventory.",
    )
    guards = case.prop.expected_guards
    if mistake == "expression":
        wrong = (replace(guards[0], expected_test_ast=structural("approved")),)
    elif mistake == "polarity":
        wrong = (replace(guards[0], branch=BranchKind.IF_FALSE),)
    elif mistake == "incomplete_inventory":
        wrong = guards[:1]
    elif mistake == "missing_false":
        wrong = guards[1:]
    elif mistake == "reordered":
        wrong = guards[::-1]
    elif mistake == "same_expression_other_id":
        wrong = (guard(case.fid, 5, "ready"),)
    elif mistake == "wrong_transition":
        wrong = (guard(case.fid, 5, "ready", false=(10, "else:", None)),)
    elif mistake == "normalized_expression_other_id":
        wrong = (guard(case.fid, 2, "\uff41pproved"),)
        assert wrong[0].expected_test_ast == guards[0].expected_test_ast
    else:
        wrong = (replace(guards[0], expected_test_ast=structural("approved and café")),)
    change(case, expected_guards=wrong)
    _, _, service = registered(case)
    value = verify(service, case)
    assert value.claim.fragment == case.prop.claim.fragment
    assert (value.decision, value.reason_code) == (
        DecisionV2.MISMATCH,
        ReasonCodeV2.GUARD_SEQUENCE_MISMATCH,
    )
    assert value.missing_spans == value.supporting_ids == ()


@pytest.mark.parametrize(
    ("ordinal", "label", "cited", "missing"),
    [
        (0, "ready", (3,), ((2, "if ready:"),)),
        (3, "inner_else", (2, 4, 7), ((6, "else:"),)),
        (5, "else", (2, 11), ((8, "elif approved:"), (10, "else:"))),
        (8, "multiline", (18, 19, 21), ()),
    ],
)
def test_complete_headers_and_transitions_are_required(
    history, ordinal, label, cited, missing
):
    case = build_case(history, ordinal, label, cited)
    _, _, service = registered(case)
    value = verify(service, case)
    expected = tuple(part(case.fid, line, text).span for line, text in missing)
    if ordinal == 8:
        expected = (ByteSpanV1(case.fid, 17, 0, 20, 2),)
    assert (value.decision, value.reason_code) == (
        DecisionV2.INSUFFICIENT,
        ReasonCodeV2.REQUIRED_CITATION_MISSING,
    )
    assert value.missing_spans == expected and value.supporting_ids == ()


def test_claim_cannot_borrow_transition_from_another_claim(history):
    case = build_case(history, 5, "else", (2, 8, 11))
    other = citation(case.fid, 10)
    case.evidence[other.evidence_id] = other
    case.answer.claims.append(
        AnswerClaim(text="The else header.", evidence_ids=[other.evidence_id])
    )
    _, _, service = registered(case)
    value = verify(service, case)
    assert value.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING
    assert value.missing_spans == (part(case.fid, 10, "else:").span,)
    assert value.supporting_ids == ()


@pytest.mark.parametrize(
    "ordinal", [12, 13, 14], ids=["unknown_lambda", "assert", "condition_test"]
)
def test_unsupported_contexts_cannot_support_empty_inventory(history, ordinal):
    case = build_case(history, ordinal, "empty", (CALLS[ordinal][0],))
    _, _, service = registered(case)
    native = lookup_occurrence_v2(
        case.handle,
        case.identity,
        authority=case.authority,
        scope=SCOPE,
        artifact=case.artifact,
    )
    if ordinal == 12:
        assert native.context.execution_guards is None
    else:
        assert native.context.execution_guards == ()
    value = verify(service, case)
    assert (value.decision, value.reason_code) == (
        DecisionV2.UNSUPPORTED,
        ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
    )
    assert value.supporting_ids == value.missing_spans == ()


@pytest.mark.parametrize("scope", ["absent", "twin"])
def test_independent_scope_precedes_guard_semantics(history, scope):
    case = build_case(history, 0, "empty", (3,))
    reviewed = None
    if scope == "twin":
        reviewed = replace(
            case.scope,
            occurrence_id=(RelationKind.CALLS, case.fid, 1),
            source_anchors=(part(case.fid, 3, "other()"),),
        )
    _, _, service = registered(case, reviewed_scope=reviewed)
    value = verify(service, case)
    assert (value.decision, value.reason_code) == (
        (DecisionV2.INSUFFICIENT, ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED)
        if scope == "absent"
        else (DecisionV2.MISMATCH, ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH)
    )


def test_same_line_and_condition_substitution_require_exact_registration(history):
    case = build_case(history, 0, "ready", (2, 3))
    writer, _, service = registered(case)
    other = build_case(history, 1, "ready", (2, 3))
    wrong_guard = replace(case.prop, expected_guards=(guard(case.fid, 5, "ready"),))
    twin = replace(case.prop, occurrence=other.occurrence)
    for alternative in (wrong_guard, twin):
        with pytest.raises(ValueError, match="Substituted reviewed assertion"):
            verify(service, case, proposition=alternative)
    bad_span = replace(case.occurrence, call_span=other.anchor.span)
    change(case, occurrence=bad_span)
    with pytest.raises(ValueError, match="call span"):
        register(writer, case)


def test_registered_missing_condition_and_malformed_condition_fail_closed(history):
    case = build_case(history, 0, "ready", (2, 3))
    valid = case.prop.expected_guards[0]
    for identity in ((case.fid, True), (case.fid, -1)):
        with pytest.raises((TypeError, ValueError)):
            replace(valid, condition=identity)
    change(case, expected_guards=(replace(valid, condition=(case.fid, 99)),))
    _, _, service = registered(case)
    with pytest.raises(ValueError, match="identity is absent"):
        verify(service, case)


@pytest.mark.parametrize(
    "fault",
    ["missing", "ordinal", "same_ast_other_condition", "ast", "byte_coordinates"],
)
def test_private_replay_association_corruption_is_rejected(history, monkeypatch, fault):
    case = build_case(history, 0, "ready", (2, 3))
    _, _, service = registered(case)
    lookup = ReplayAuthorityV2._artifact_entry

    def corrupted(authority, handle, scope, artifact):
        entry = lookup(authority, handle, scope, artifact)
        tests = dict(entry.replay.condition_tests)
        key = (case.fid, 0)
        value = tests[key]
        if fault == "missing":
            del tests[key]
        elif fault == "ordinal":
            tests[key] = replace(value, node_ordinal=value.node_ordinal + 1)
        elif fault == "same_ast_other_condition":
            tests[key] = tests[(case.fid, 5)]
            assert tests[key].structural_ast == value.structural_ast
        elif fault == "ast":
            tests[key] = replace(value, structural_ast=structural("approved"))
        else:
            span = value.fragment.span
            shifted = replace(
                span,
                start_byte_column=span.start_byte_column + 1,
                end_byte_column=span.end_byte_column + 1,
            )
            tests[key] = replace(
                value, fragment=SourceFragmentV1(shifted, value.fragment.text)
            )
        return replace(
            entry, replay=replace(entry.replay, condition_tests=MappingProxyType(tests))
        )

    monkeypatch.setattr(ReplayAuthorityV2, "_artifact_entry", corrupted)
    with pytest.raises(ValueError, match="Private guard"):
        verify(service, case)


@pytest.mark.parametrize(
    "fault", ["condition_text", "transition_text", "transition_chain"]
)
def test_contradictory_admitted_guard_evidence_is_invalid(history, monkeypatch, fault):
    case = build_case(history, 4, "elif", (2, 8, 9))
    _, _, service = registered(case)
    if fault == "condition_text":
        extract = guard_verification_v2._pinned_fragment

        def changed(artifact, files, span):
            physical = extract(artifact, files, span)
            return "other" if span.start_line == 2 and physical == "ready" else physical

        monkeypatch.setattr(guard_verification_v2, "_pinned_fragment", changed)
    else:
        native_lookup = guard_verification_v2.lookup_occurrence_v2

        def changed(handle, identity, **kwargs):
            call = native_lookup(handle, identity, **kwargs)
            context = call.context
            first, second = context.execution_guards
            transition = first.transition
            if fault == "transition_text":
                bad = replace(
                    transition, header=replace(transition.header, text="elif replaced:")
                )
            else:
                bad = replace(transition, next_condition=(case.fid, 5))
            first = replace(first, transition=bad)
            # Deliberately corrupt only a detached test double. The immutable
            # admitted data remains unchanged and is used by all positive tests.
            fake = replace(context)
            object.__setattr__(fake, "execution_guards", (first, second))
            output = replace(call)
            object.__setattr__(output, "context", fake)
            return output

        monkeypatch.setattr(guard_verification_v2, "lookup_occurrence_v2", changed)
    with pytest.raises(
        ValueError, match="fragment differs|transition differs|transition contradicts"
    ):
        verify(service, case)


def test_artifact_revision_and_unregistered_assertions_are_rejected(history):
    case = build_case(history, 0, "ready", (2, 3))
    _, _, service = registered(case)
    assert (
        case.authority.admitted_graph(case.twin, scope=SCOPE).fingerprint
        == case.artifact.fingerprint
    )
    with pytest.raises(AdmissionError, match="No live"):
        verify(service, case, graph=case.twin)
    foreign = replace(
        case.authority,
        producer_config=replace(
            case.authority.producer_config, implementation_commit="d" * 40
        ),
    )
    foreign_handle = foreign.admit_fresh()
    with pytest.raises(AdmissionError):
        verify(service, case, graph=foreign_handle)
    with pytest.raises(ValueError, match="differs"):
        verify(
            service, case, query=case.query.model_copy(update={"revision": case.newer})
        )
    new_citation = citation(case.newer.file_id_for("app.py"), 1)
    answer = case.answer.model_copy(deep=True)
    answer.claims[0].evidence_ids[:] = [new_citation.evidence_id]
    with pytest.raises(ValueError, match="unknown source file"):
        verify(
            service,
            case,
            answer=answer,
            evidence={new_citation.evidence_id: new_citation},
        )
    _, _, blank = provision(case)
    with pytest.raises(AdmissionError, match="No live"):
        verify(blank, case)


@pytest.mark.parametrize("invalidation", ["expire", "replay", "review"])
def test_issued_lifetimes_are_required(history, invalidation):
    case = build_case(history, 0, "ready", (2, 3))
    now = [0]
    case.authority = replace(case.authority, _clock=lambda: now[0], ttl_ns=10)
    case.handle = case.authority.admit_fresh()
    writer, _, service = registered(case)
    if invalidation == "expire":
        now[0] = 10
    elif invalidation == "replay":
        case.authority.revoke(case.handle, scope=SCOPE)
    else:
        assert writer.invalidate(case.handle) == 1
        assert case.authority.admitted_graph(case.handle, scope=SCOPE)
    with pytest.raises(AdmissionError):
        verify(service, case)


def test_unsupported_grammar_runtime_and_request_overrides(history):
    case = build_case(history, 11, "empty", (26,))
    _, _, service = registered(case)
    assert verify(service, case).decision is DecisionV2.SUPPORTED
    with pytest.raises(ValueError, match="branch-condition obligation"):
        verify(
            service,
            case,
            obligation=case.obligation.model_copy(
                update={"kind": ObligationKind.RUNTIME_OBSERVATION}
            ),
        )
    assert tuple(signature(service.verify_guard_v2).parameters) == (
        "query",
        "answer",
        "obligation",
        "proposition",
        "graph",
        "evidence",
        "previous_answer",
    )
    for override in (
        "required_spans",
        "expected_judgment",
        "reviewed_scope",
        "producer_ast",
        "branch",
    ):
        with pytest.raises(TypeError):
            verify(service, case, **{override: None})
    with pytest.raises(TypeError, match="complete GuardPropositionV2"):
        verify(service, case, proposition=SimpleNamespace(presence_only=True))


def test_structural_supported_dto_cannot_override_semantic_mismatch(history):
    case = build_case(
        history, 0, "empty", (3,), text="first() has no execution guards."
    )
    _, reader, service = registered(case)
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
    assert verify(service, case).reason_code is ReasonCodeV2.GUARD_SEQUENCE_MISMATCH
    with pytest.raises(TypeError, match="complete GuardPropositionV2"):
        verify(service, case, proposition=dto)


def test_guard_support_is_independent_of_unresolved_call_target(history):
    case = build_case(history, 0, "ready", (2, 3))
    writer, reader, service = registered(case)
    query = case.query.model_copy(
        update={"query_id": uuid4(), "text": "Which target does first() resolve to?"}
    )
    statement = "first() resolves to send."
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[AnswerClaim(text=statement, evidence_ids=list(case.evidence))],
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.CALL_TARGET,
    )
    binding = ClaimBindingV2(
        query.query_id,
        case.binding.revision,
        answer.answer_id,
        0,
        0,
        len(statement),
        statement,
        obligation.obligation_id,
    )
    target_id = symbol_id_for(
        SourceLocation(file_id=case.fid, start_line=1, end_line=1),
        SymbolKind.FUNCTION,
        "send",
    )
    proposition = PropositionV2(binding, case.occurrence, target_id, "send")
    review = replace(case.review, assertion=proposition)
    scope = replace(
        case.scope,
        query_id=query.query_id,
        obligation_id=obligation.obligation_id,
        requirement=obligation.requirement,
        kind=obligation.kind,
    )
    writer.register_reviewed(
        query,
        answer,
        obligation,
        review,
        graph=case.handle,
        evidence=case.evidence,
        reviewed_scope=scope,
    )
    target_verifier = CallTargetVerifierV2(
        authority=case.authority, reader=reader, scope=SCOPE
    )
    target = target_verifier.verify_proposition_v2(
        query,
        answer,
        obligation,
        proposition,
        graph=case.handle,
        evidence=case.evidence,
    )
    assert target.reason_code is ReasonCodeV2.BINDING_UNRESOLVED
    assert verify(service, case).reason_code is ReasonCodeV2.GUARDS_CORROBORATED
    with pytest.raises(TypeError, match="complete GuardPropositionV2"):
        verify(service, case, proposition=proposition)


def test_live_independent_scope_remains_consistent_across_replay_admissions(history):
    case = build_case(history, 0, "ready", (2, 3))
    writer, _, service = registered(case)
    twin_scope = replace(
        case.scope,
        occurrence_id=(RelationKind.CALLS, case.fid, 1),
        source_anchors=(part(case.fid, 3, "other()"),),
    )
    with pytest.raises(
        ValueError, match="Conflicting independently reviewed obligation scope"
    ):
        register(writer, case, graph=case.twin, reviewed_scope=twin_scope)
    assert verify(service, case).decision is DecisionV2.SUPPORTED
