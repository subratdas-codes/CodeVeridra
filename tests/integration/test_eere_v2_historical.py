"""K2.V2.5 Historical reproducibility verification using genuine Git repository fixtures.

These tests create temporary Git repositories outside the production repository
with multiple committed revisions and a dirty working tree to verify that
historical evidence remains bound to its original commit and cannot be
substituted by newer source.
"""

import ast
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.eere.call_target_v2 import CallTargetVerifierV2
from src.eere.guard_verification_v2 import GuardVerifierV2
from src.eere.replay_v2 import (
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
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.schemas.code import BranchKind, SymbolKind, symbol_id_for
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceLocation
from tests.integration.test_dependency_pipeline import git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration

# =====================================================================
# Historical Test Fixtures
# =====================================================================

SCOPE_HIST = "historical-verification"

# Revision A (initial commit)
SOURCE_REV_A = (
    "def send(): pass\n"
    "def process():\n"
    "    if flag:\n"
    "        send()\n"
    "    else:\n"
    "        missing()\n"
    "    if ready:\n"
    "        send()\n"
)

# Revision B (call target changes)
SOURCE_REV_B = (
    "def send(): pass\n"
    "def send_v2(): pass\n"
    "def process():\n"
    "    if flag:\n"
    "        send_v2()\n"
    "    else:\n"
    "        missing()\n"
    "    if ready:\n"
    "        send()\n"
)

# Revision C (guard expression changes)
SOURCE_REV_C = (
    "def send(): pass\n"
    "def process():\n"
    "    if active:\n"
    "        send()\n"
    "    elif approved:\n"
    "        send()\n"
    "    else:\n"
    "        missing()\n"
    "    if ready:\n"
    "        send()\n"
)

# Revision D (branch polarity/transition structure changes)
SOURCE_REV_D = (
    "def send(): pass\n"
    "def process():\n"
    "    if not flag:\n"
    "        missing()\n"
    "    else:\n"
    "        send()\n"
    "    if ready:\n"
    "        send()\n"
)

# Revision E (native occurrence moved/removed)
SOURCE_REV_E = (
    "def send(): pass\ndef process():\n    send()\n    if flag:\n        send()\n"
)

# Unicode source for fidelity tests
SOURCE_UNICODE = (
    "def caf\u00e9(): pass\r\n"
    "def process():\r"
    "    cafe\u0301()\n"
    "if (\r\n"
    "    cafe\u03010\u0301\r\n"
    "    and approved\r\n"
    "):\r\n"
    "    multiline()\n"
)

DIRTY_WORKTREE = "def process():\n    dirty()\n"


def _create_historical_repo(tmp_path, sources: dict[str, str]):
    """Create a Git repo with multiple commits from a sequence of sources."""
    repo_path = tmp_path / "historical_repo"
    repo_path.mkdir()

    # Initialize git
    git(repo_path, "init")
    git(repo_path, "config", "user.email", "test@example.com")
    git(repo_path, "config", "user.name", "Test User")
    git(repo_path, "config", "core.autocrlf", "false")

    # Commit each source in sequence
    commits = []
    for name, source in sources.items():
        write_files(repo_path, {"app.py": source})
        git(repo_path, "add", "app.py")
        git(repo_path, "commit", "-m", f"Revision {name}")
        commit_hash = git(repo_path, "rev-parse", "HEAD")
        commits.append(CommitRef(repo_id="test-repo", commit=commit_hash))

    # Create dirty working tree
    write_files(repo_path, {"app.py": DIRTY_WORKTREE})

    return repo_path, commits


def structural(expression):
    return encode_structural_ast_v1(ast.parse(expression, mode="eval").body)


def citation(file_id, line):
    loc = SourceLocation(file_id=file_id, start_line=line, end_line=line)
    return SourceEvidence(evidence_id=evidence_id_for(loc), location=loc)


def symbol(revision, path, line, name):
    location = SourceLocation(
        file_id=revision.file_id_for(path), start_line=line, end_line=line
    )
    return symbol_id_for(location, SymbolKind.FUNCTION, name)


def _build_authority(repo_path, revision):
    return ReplayAuthorityV2(
        RevisionV1.from_shared(revision),
        configuration(),
        repo_path,
        repo_path,
        SCOPE_HIST,
    )


def _build_call_target_case(
    authority,
    handle,
    graph,
    revision,
    call_ordinal,
    target_name,
    *,
    selector="send",
    target_line=1,
    owner_line=2,
    call_line=4,
    call_column=8,
):
    """Construct reviewed target data independently of native resolution."""
    pin = RevisionV1.from_shared(revision)
    fid = revision.file_id_for("app.py")
    spelling = f"{selector}()"
    identity = (RelationKind.CALLS, fid, call_ordinal)
    span = ByteSpanV1(
        fid,
        call_line,
        call_column,
        call_line,
        call_column + len(spelling.encode("utf-8")),
    )
    owner = symbol(revision, "app.py", owner_line, "process")
    occurrence = OccurrenceAssertionV2(
        identity, span, owner, owner, "body", "function_body", structural(selector)
    )
    anchor = SourceFragmentV1(span, spelling)
    target = symbol(revision, "app.py", target_line, target_name)
    return _review_case(
        authority,
        handle,
        graph,
        revision,
        pin,
        occurrence,
        anchor,
        ObligationKind.CALL_TARGET,
        (call_line,),
        target=(target, target_name),
    )


def _build_guard_case(
    authority,
    handle,
    graph,
    revision,
    call_ordinal,
    *,
    selector="send",
    owner_line=2,
    call_line=4,
    guards,
    citations,
    call_column=8,
):
    """Compare manually described, revision-specific guards with admitted data."""
    pin = RevisionV1.from_shared(revision)
    fid = revision.file_id_for("app.py")
    spelling = f"{selector}()"
    identity = (RelationKind.CALLS, fid, call_ordinal)
    span = ByteSpanV1(
        fid,
        call_line,
        call_column,
        call_line,
        call_column + len(spelling.encode("utf-8")),
    )
    owner = symbol(revision, "app.py", owner_line, "process") if owner_line else None
    context = "function_body" if owner else "module"
    occurrence = OccurrenceAssertionV2(
        identity,
        span,
        owner,
        owner,
        "body" if owner else None,
        context,
        structural(selector),
    )
    anchor = SourceFragmentV1(span, spelling)
    return _review_case(
        authority,
        handle,
        graph,
        revision,
        pin,
        occurrence,
        anchor,
        ObligationKind.BRANCH_CONDITION,
        citations,
        guards=guards,
    )


def _review_case(
    authority,
    handle,
    graph,
    revision,
    pin,
    occurrence,
    anchor,
    kind,
    cited_lines,
    *,
    target=None,
    guards=(),
):
    assert graph.content.revision == pin
    text = (
        f"The call resolves to {target[1]}." if target else "The listed guards apply."
    )
    query = UserQuery(query_id=uuid4(), revision=revision, text=f"Verify {kind.value}.")
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=kind,
    )
    evidence = {
        item.evidence_id: item
        for item in (citation(anchor.span.file_id, line) for line in cited_lines)
    }
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[AnswerClaim(text=text, evidence_ids=list(evidence))],
    )
    binding = ClaimBindingV2(
        query.query_id,
        pin,
        answer.answer_id,
        0,
        0,
        len(text),
        text,
        obligation.obligation_id,
    )
    if target:
        prop = PropositionV2(binding, occurrence, *target)
        verifier_class = CallTargetVerifierV2
    else:
        prop = GuardPropositionV2(binding, occurrence, tuple(guards))
        verifier_class = GuardVerifierV2
    review = ReviewedAssertionV2(prop, "reviewer", "v1", (anchor,))
    scope = ReviewedObligationScopeV2(
        query.query_id,
        pin,
        obligation.obligation_id,
        obligation.requirement,
        kind,
        occurrence.identity,
        None,
        None,
        (anchor,),
        "scope-reviewer",
        "v1",
    )
    registrar, reader = AssertionIntakeV2.provision(authority, scope=SCOPE_HIST)
    registrar.register_reviewed(
        query,
        answer,
        obligation,
        review,
        graph=handle,
        evidence=evidence,
        reviewed_scope=scope,
    )
    verifier = verifier_class(authority=authority, reader=reader, scope=SCOPE_HIST)
    return SimpleNamespace(
        authority=authority,
        handle=handle,
        graph=graph,
        revision=revision,
        query=query,
        answer=answer,
        obligation=obligation,
        prop=prop,
        evidence=evidence,
        verifier=verifier,
        review=review,
        scope=scope,
        registrar=registrar,
        anchor=anchor,
    )


def _guard(revision, ordinal, expression, *, transition=None):
    fid = revision.file_id_for("app.py")
    condition = (fid, ordinal)
    if transition is None:
        return GuardAssertionV2(
            condition, structural(expression), BranchKind.IF_TRUE, ()
        )
    line, header, following = transition
    fragment = SourceFragmentV1(ByteSpanV1(fid, line, 4, line, 4 + len(header)), header)
    edge = TransitionAssertionV2(
        condition,
        "elif" if following is not None else "else",
        (fid, following) if following is not None else None,
        fragment,
    )
    return GuardAssertionV2(
        condition, structural(expression), BranchKind.IF_FALSE, (edge,)
    )


def _admit(repo, revision):
    authority = _build_authority(repo, revision)
    rebuilt = authority.rebuild()
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(rebuilt))
    handle = admit_replayed_graph_v2(candidate, authority=authority)
    return authority, handle, authority.admitted_graph(handle, scope=SCOPE_HIST)


def _verify(case):
    verify = (
        case.verifier.verify_proposition_v2
        if type(case.prop) is PropositionV2
        else case.verifier.verify_guard_v2
    )
    return verify(
        case.query,
        case.answer,
        case.obligation,
        case.prop,
        graph=case.handle,
        evidence=case.evidence,
    )


def _assert_result(case, decision, reason):
    result = _verify(case)
    assert (result.decision, result.reason_code) == (decision, reason)
    assert result.occurrence_id == case.prop.occurrence.identity
    return result


# =====================================================================
# Historical Repository Fixtures
# =====================================================================


@pytest.fixture(scope="module")
def historical_repo(tmp_path_factory):
    """Create a Git repo with multiple revisions for historical testing."""
    tmp = tmp_path_factory.mktemp("historical")
    sources = {
        "A": SOURCE_REV_A,
        "B": SOURCE_REV_B,
        "C": SOURCE_REV_C,
        "D": SOURCE_REV_D,
        "E": SOURCE_REV_E,
    }
    repo_path, commits = _create_historical_repo(tmp, sources)
    return repo_path, commits


@pytest.fixture(scope="module")
def historical_repo_unicode(tmp_path_factory):
    """Create a Git repo with Unicode source for fidelity tests."""
    tmp = tmp_path_factory.mktemp("historical_unicode")
    sources = {
        "A": SOURCE_UNICODE,
        "B": SOURCE_UNICODE.replace("cafe\u0301()", "caf\u00e9()")
        .replace("cafe\u03010\u0301", "caf\u00e90\u0301")
        .replace("\r\n", "\n")
        .replace("\r", "\n"),
    }
    repo_path, commits = _create_historical_repo(tmp, sources)
    return repo_path, commits


# =====================================================================
# Scenario A: Call Target Changes Between Commits
# =====================================================================


def test_historical_call_target_changes(historical_repo):
    repo, (rev_a, rev_b, *_) = historical_repo
    admit_a, admit_b = _admit(repo, rev_a), _admit(repo, rev_b)
    assert (
        git(repo, "show", f"{rev_a.commit}:app.py").splitlines()[3] == "        send()"
    )
    source_b = git(repo, "show", f"{rev_b.commit}:app.py").splitlines()
    assert source_b[1] == "def send_v2(): pass"
    assert source_b[4] == "        send_v2()"
    case_a = _build_call_target_case(*admit_a, rev_a, 0, "send")
    case_b = _build_call_target_case(
        *admit_b,
        rev_b,
        0,
        "send_v2",
        selector="send_v2",
        target_line=2,
        owner_line=3,
        call_line=5,
    )
    stale = _build_call_target_case(
        *admit_b, rev_b, 0, "send", selector="send_v2", owner_line=3, call_line=5
    )
    for case in (case_a, case_b):
        result = _assert_result(
            case, DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED
        )
        assert result.supporting_ids == tuple(case.evidence)
    _assert_result(stale, DecisionV2.MISMATCH, ReasonCodeV2.TARGET_MISMATCH)
    assert case_a.prop.expected_target_id != case_b.prop.expected_target_id
    assert case_a.graph.fingerprint != case_b.graph.fingerprint


# =====================================================================
# Scenario B: Guard Expression Changes Between Commits
# =====================================================================


def test_historical_guard_expression_changes(historical_repo):
    repo, (rev_a, _, rev_c, *_) = historical_repo
    case_a = _build_guard_case(
        *_admit(repo, rev_a),
        rev_a,
        0,
        guards=(_guard(rev_a, 0, "flag"),),
        citations=(3, 4),
    )
    admit_c = _admit(repo, rev_c)
    guard_c = (
        _guard(rev_c, 0, "active", transition=(5, "elif approved:", 1)),
        _guard(rev_c, 1, "approved"),
    )
    case_c = _build_guard_case(
        *admit_c, rev_c, 1, call_line=6, guards=guard_c, citations=(3, 5, 6)
    )
    wrong_test = replace(guard_c[1], expected_test_ast=structural("ready"))
    stale = _build_guard_case(
        *admit_c,
        rev_c,
        1,
        call_line=6,
        guards=(guard_c[0], wrong_test),
        citations=(3, 5, 6),
    )
    for case in (case_a, case_c):
        _assert_result(case, DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED)
    _assert_result(stale, DecisionV2.MISMATCH, ReasonCodeV2.GUARD_SEQUENCE_MISMATCH)


def test_historical_transition_change_requires_its_own_header(historical_repo):
    repo, (_, _, rev_c, *_) = historical_repo
    guard_c = (
        _guard(rev_c, 0, "active", transition=(5, "elif approved:", 1)),
        _guard(rev_c, 1, "approved", transition=(7, "else:", None)),
    )
    case = _build_guard_case(
        *_admit(repo, rev_c),
        rev_c,
        2,
        selector="missing",
        call_line=8,
        guards=guard_c,
        citations=(3, 5, 8),
    )
    result = _assert_result(
        case, DecisionV2.INSUFFICIENT, ReasonCodeV2.REQUIRED_CITATION_MISSING
    )
    assert result.missing_spans == (
        ByteSpanV1(rev_c.file_id_for("app.py"), 7, 4, 7, 9),
    )


# =====================================================================
# Scenario C: Branch Polarity/Transition Structure Changes
# =====================================================================


def test_historical_branch_polarity_changes(historical_repo):
    repo, (rev_a, _, _, rev_d, _) = historical_repo
    case_a = _build_guard_case(
        *_admit(repo, rev_a),
        rev_a,
        0,
        guards=(_guard(rev_a, 0, "flag"),),
        citations=(3, 4),
    )
    admit_d = _admit(repo, rev_d)
    case_d = _build_guard_case(
        *admit_d,
        rev_d,
        1,
        call_line=6,
        guards=(_guard(rev_d, 0, "not flag", transition=(5, "else:", None)),),
        citations=(3, 5, 6),
    )
    wrong = _build_guard_case(
        *admit_d,
        rev_d,
        1,
        call_line=6,
        guards=(_guard(rev_d, 0, "not flag"),),
        citations=(3, 5, 6),
    )
    for case in (case_a, case_d):
        _assert_result(case, DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED)
    _assert_result(wrong, DecisionV2.MISMATCH, ReasonCodeV2.GUARD_SEQUENCE_MISMATCH)


# =====================================================================
# Scenario D: Native Occurrence Moved or Removed
# =====================================================================


def test_historical_native_occurrence_moved(historical_repo):
    repo, (rev_a, _, _, _, rev_e) = historical_repo
    auth_a, handle_a, graph_a = _admit(repo, rev_a)
    auth_e, handle_e, graph_e = _admit(repo, rev_e)
    file_a, file_e = (ref.file_id_for("app.py") for ref in (rev_a, rev_e))
    moved_a = lookup_occurrence_v2(
        handle_a,
        (RelationKind.CALLS, file_a, 0),
        authority=auth_a,
        scope=SCOPE_HIST,
        artifact=graph_a,
    )
    moved_e = lookup_occurrence_v2(
        handle_e,
        (RelationKind.CALLS, file_e, 0),
        authority=auth_e,
        scope=SCOPE_HIST,
        artifact=graph_e,
    )
    assert moved_a.call.source.span == ByteSpanV1(file_a, 4, 8, 4, 14)
    assert moved_e.call.source.span == ByteSpanV1(file_e, 3, 4, 3, 10)
    assert moved_a.identity != moved_e.identity
    assert moved_a.context.execution_guards[0].condition == (file_a, 0)
    assert moved_e.context.execution_guards == ()
    assert (
        lookup_occurrence_v2(
            handle_e,
            (RelationKind.CALLS, file_e, 2),
            authority=auth_e,
            scope=SCOPE_HIST,
            artifact=graph_e,
        )
        is None
    )
    assert (
        lookup_occurrence_v2(
            handle_a,
            (RelationKind.CALLS, file_a, 2),
            authority=auth_a,
            scope=SCOPE_HIST,
            artifact=graph_a,
        ).call.source.text
        == "send()"
    )


# =====================================================================
# Scenario E: Working Tree Modified After Historical Commit
# =====================================================================


def test_historical_dirty_worktree_no_influence(historical_repo):
    """Current working-tree source is modified after historical commit; dirty content must not influence historical verification."""
    repo_path, commits = historical_repo
    rev_a = commits[0]

    auth_a = _build_authority(repo_path, rev_a)
    original_a = auth_a.rebuild()
    candidate_a = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_a))
    handle_a = admit_replayed_graph_v2(candidate_a, authority=auth_a)
    graph_a = auth_a.admitted_graph(handle_a, scope=SCOPE_HIST)

    # The working tree has DIRTY_WORKTREE content
    # But the admitted graph must still have the original source
    rev_a_shared = rev_a
    assert (
        graph_a.content.source_texts[rev_a_shared.file_id_for("app.py")] == SOURCE_REV_A
    )
    assert (
        graph_a.content.source_texts[rev_a_shared.file_id_for("app.py")]
        != DIRTY_WORKTREE
    )

    # Verify the historical assertion still works
    case_a = _build_call_target_case(auth_a, handle_a, graph_a, rev_a, 0, "send")
    judgment_a = case_a.verifier.verify_proposition_v2(
        case_a.query,
        case_a.answer,
        case_a.obligation,
        case_a.prop,
        graph=case_a.handle,
        evidence=case_a.evidence,
    )
    assert judgment_a.decision is DecisionV2.SUPPORTED

    # The canonical graph evidence must be identical to the original rebuild
    assert canonical_graph_evidence_v1(graph_a) == canonical_graph_evidence_v1(
        original_a
    )
    print("Dirty worktree does not affect historical graph")
    print(
        f"Graph source: {graph_a.content.source_texts[rev_a.file_id_for('app.py')][:50]}..."
    )


# =====================================================================
# Scenario F: Unicode Spelling/Line Endings Differ Between Revisions
# =====================================================================


def test_historical_unicode_source_fidelity(historical_repo_unicode):
    repo, (revision, newer) = historical_repo_unicode
    admission = _admit(repo, revision)
    _, _, artifact = admission
    fid = revision.file_id_for("app.py")
    source = artifact.content.source_texts[fid]
    assert source.encode("utf-8") == SOURCE_UNICODE.encode("utf-8")
    (condition,) = artifact.content.conditions
    assert condition.identity == (fid, 0)
    assert condition.ast_expression.text == "cafe\u03010\u0301\r\n    and approved"
    assert condition.ast_expression.span == ByteSpanV1(fid, 5, 4, 6, 16)
    assert (
        condition.header.text
        == "if (\r\n    cafe\u03010\u0301\r\n    and approved\r\n):"
    )
    assert condition.header.span == ByteSpanV1(fid, 4, 0, 7, 2)
    target = _build_call_target_case(
        *admission,
        revision,
        0,
        "caf\u00e9",
        selector="cafe\u0301",
        owner_line=2,
        call_line=3,
        call_column=4,
    )
    assert target.anchor.span == ByteSpanV1(fid, 3, 4, 3, 12)
    _assert_result(target, DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED)
    guarded = _build_guard_case(
        *admission,
        revision,
        1,
        selector="multiline",
        call_line=8,
        owner_line=None,
        call_column=4,
        guards=(_guard(revision, 0, "caf\u00e90\u0301 and approved"),),
        citations=(4, 5, 6, 7, 8),
    )
    _assert_result(guarded, DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED)
    newer_admission = _admit(repo, newer)
    newer_fid = newer.file_id_for("app.py")
    (newer_condition,) = newer_admission[2].content.conditions
    assert newer_condition.identity == (newer_fid, 0) != condition.identity
    assert newer_condition.ast_expression.text == "caf\u00e90\u0301\n    and approved"
    assert (
        newer_condition.header.text
        == "if (\n    caf\u00e90\u0301\n    and approved\n):"
    )
    assert newer_condition.header.span == ByteSpanV1(newer_fid, 4, 0, 7, 2)
    newer_case = _build_guard_case(
        *newer_admission,
        newer,
        1,
        selector="multiline",
        call_line=8,
        owner_line=None,
        call_column=4,
        guards=(_guard(newer, 0, "cafe\u03010\u0301 and approved"),),
        citations=(4, 5, 6, 7, 8),
    )
    _assert_result(newer_case, DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED)


@pytest.mark.parametrize(
    (
        "target_name",
        "target_line",
        "guard_expression",
        "cited",
        "target_result",
        "guard_result",
    ),
    [
        (
            "send_v2",
            2,
            "flag",
            (4, 5),
            (DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED),
            (DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED),
        ),
        (
            "send_v2",
            2,
            "ready",
            (4, 5),
            (DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED),
            (DecisionV2.MISMATCH, ReasonCodeV2.GUARD_SEQUENCE_MISMATCH),
        ),
        (
            "send",
            1,
            "flag",
            (4, 5),
            (DecisionV2.MISMATCH, ReasonCodeV2.TARGET_MISMATCH),
            (DecisionV2.SUPPORTED, ReasonCodeV2.GUARDS_CORROBORATED),
        ),
        (
            "send_v2",
            2,
            "flag",
            (5,),
            (DecisionV2.SUPPORTED, ReasonCodeV2.TARGET_CORROBORATED),
            (DecisionV2.INSUFFICIENT, ReasonCodeV2.REQUIRED_CITATION_MISSING),
        ),
    ],
    ids=["both", "wrong-guard", "wrong-target", "missing-guard-header"],
)
def test_target_and_guard_cross_module_matrix(
    historical_repo,
    target_name,
    target_line,
    guard_expression,
    cited,
    target_result,
    guard_result,
):
    repo, (_, revision, *_) = historical_repo
    admission = _admit(repo, revision)
    target = _build_call_target_case(
        *admission,
        revision,
        0,
        target_name,
        selector="send_v2",
        target_line=target_line,
        owner_line=3,
        call_line=5,
    )
    guard = _build_guard_case(
        *admission,
        revision,
        0,
        selector="send_v2",
        owner_line=3,
        call_line=5,
        guards=(_guard(revision, 0, guard_expression),),
        citations=cited,
    )
    call_value = _assert_result(target, *target_result)
    guard_value = _assert_result(guard, *guard_result)
    assert target.handle is guard.handle
    assert call_value.occurrence_id == guard_value.occurrence_id
    assert call_value.graph_fingerprint == guard_value.graph_fingerprint
    if guard_result[1] is ReasonCodeV2.REQUIRED_CITATION_MISSING:
        assert guard_value.missing_spans == (
            ByteSpanV1(revision.file_id_for("app.py"), 4, 4, 4, 12),
        )


# =====================================================================
# Cross-Revision Independence
# =====================================================================


def test_historical_independent_admissions(historical_repo):
    """Historical and newer artifacts are independently admitted."""
    repo_path, commits = historical_repo
    rev_a, rev_b = commits[0], commits[1]

    auth_a = _build_authority(repo_path, rev_a)
    auth_b = _build_authority(repo_path, rev_b)

    original_a = auth_a.rebuild()
    candidate_a = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_a))
    handle_a = admit_replayed_graph_v2(candidate_a, authority=auth_a)
    graph_a = auth_a.admitted_graph(handle_a, scope=SCOPE_HIST)

    original_b = auth_b.rebuild()
    candidate_b = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_b))
    handle_b = admit_replayed_graph_v2(candidate_b, authority=auth_b)
    graph_b = auth_b.admitted_graph(handle_b, scope=SCOPE_HIST)

    # Each admission is independent
    assert handle_a is not handle_b
    assert graph_a is not graph_b
    assert graph_a.fingerprint != graph_b.fingerprint

    # Both can coexist
    assert auth_a.admitted_graph(handle_a, scope=SCOPE_HIST) is graph_a
    assert auth_b.admitted_graph(handle_b, scope=SCOPE_HIST) is graph_b


def test_historical_correct_assertions_remain_verifiable(historical_repo):
    """Correct historical assertions remain verifiable after newer commits."""
    repo_path, commits = historical_repo
    rev_a = commits[0]

    auth_a = _build_authority(repo_path, rev_a)
    original_a = auth_a.rebuild()
    candidate_a = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_a))
    handle_a = admit_replayed_graph_v2(candidate_a, authority=auth_a)
    graph_a = auth_a.admitted_graph(handle_a, scope=SCOPE_HIST)

    # Create and verify assertion
    case_a = _build_call_target_case(auth_a, handle_a, graph_a, rev_a, 0, "send")
    judgment_a = case_a.verifier.verify_proposition_v2(
        case_a.query,
        case_a.answer,
        case_a.obligation,
        case_a.prop,
        graph=case_a.handle,
        evidence=case_a.evidence,
    )
    assert judgment_a.decision is DecisionV2.SUPPORTED

    # Now create newer commits (already done in fixture)
    # The historical assertion must still be verifiable
    judgment_a_again = case_a.verifier.verify_proposition_v2(
        case_a.query,
        case_a.answer,
        case_a.obligation,
        case_a.prop,
        graph=case_a.handle,
        evidence=case_a.evidence,
    )
    assert judgment_a_again.decision is DecisionV2.SUPPORTED
    assert judgment_a == judgment_a_again  # Deterministic


def test_historical_wrong_revision_assertions_fail(historical_repo):
    repo, (rev_a, rev_b, *_) = historical_repo
    case = _build_call_target_case(*_admit(repo, rev_a), rev_a, 0, "send")
    auth_b, handle_b, _ = _admit(repo, rev_b)
    registrar, _ = AssertionIntakeV2.provision(auth_b, scope=SCOPE_HIST)
    with pytest.raises(
        ValueError,
        match="Claim binding differs from query, answer, obligation or admission",
    ):
        registrar.register_reviewed(
            case.query,
            case.answer,
            case.obligation,
            case.review,
            graph=handle_b,
            evidence=case.evidence,
            reviewed_scope=case.scope,
        )


def test_historical_native_identities_revision_bound(historical_repo):
    """Native occurrence and condition identities remain revision-bound."""
    repo_path, commits = historical_repo
    rev_a, rev_b = commits[0], commits[1]

    auth_a = _build_authority(repo_path, rev_a)
    auth_b = _build_authority(repo_path, rev_b)

    original_a = auth_a.rebuild()
    candidate_a = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_a))
    handle_a = admit_replayed_graph_v2(candidate_a, authority=auth_a)
    graph_a = auth_a.admitted_graph(handle_a, scope=SCOPE_HIST)

    original_b = auth_b.rebuild()
    candidate_b = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_b))
    handle_b = admit_replayed_graph_v2(candidate_b, authority=auth_b)
    graph_b = auth_b.admitted_graph(handle_b, scope=SCOPE_HIST)

    # Native identities are (RelationKind, file_id, ordinal)
    # file_id is revision-specific
    fid_a = rev_a.file_id_for("app.py")
    fid_b = rev_b.file_id_for("app.py")
    assert fid_a != fid_b  # Different file_ids for different revisions

    # Therefore identities cannot be confused across revisions
    calls_a = [
        r.identity
        for r in graph_a.content.records
        if r.identity[0] is RelationKind.CALLS
    ]
    calls_b = [
        r.identity
        for r in graph_b.content.records
        if r.identity[0] is RelationKind.CALLS
    ]

    for id_a in calls_a:
        for id_b in calls_b:
            assert id_a != id_b  # Different file_id component


def test_historical_canonical_replay_deterministic(historical_repo):
    """Complete canonical replay remains deterministic."""
    repo_path, commits = historical_repo
    rev_a = commits[0]

    auth_a = _build_authority(repo_path, rev_a)
    original_a = auth_a.rebuild()

    # Multiple rebuilds must produce identical canonical graphs
    for _ in range(5):
        rebuilt = auth_a.rebuild()
        canonical = canonical_graph_evidence_v1(rebuilt)
        assert canonical == canonical_graph_evidence_v1(original_a)

    # Multiple admissions must produce identical graphs
    handle1 = auth_a.admit_fresh()
    handle2 = auth_a.admit_fresh()
    graph1 = auth_a.admitted_graph(handle1, scope=SCOPE_HIST)
    graph2 = auth_a.admitted_graph(handle2, scope=SCOPE_HIST)
    assert graph1.fingerprint == graph2.fingerprint
    assert canonical_graph_evidence_v1(graph1) == canonical_graph_evidence_v1(graph2)


def test_historical_citations_use_original_pinned_source(historical_repo):
    """Citations use original pinned source, not current working tree."""
    repo_path, commits = historical_repo
    rev_a = commits[0]
    rev_a_shared = rev_a

    auth_a = _build_authority(repo_path, rev_a)
    original_a = auth_a.rebuild()
    candidate_a = decode_graph_evidence_v1(canonical_graph_evidence_v1(original_a))
    handle_a = admit_replayed_graph_v2(candidate_a, authority=auth_a)
    graph_a = auth_a.admitted_graph(handle_a, scope=SCOPE_HIST)

    # The working tree has DIRTY_WORKTREE
    # But citations read from graph_a.content.source_texts which has original
    calls = [r for r in graph_a.content.records if r.identity[0] is RelationKind.CALLS]
    first_call = calls[0]

    # Read pinned fragment
    from src.schemas.repository import read_source_span

    physical = read_source_span(
        first_call.call.source.span.to_location().to_shared(),
        rev_a_shared,
        files={file.file_id: file.to_shared() for file in graph_a.content.files},
        source_texts=graph_a.content.source_texts,
    )

    # Must match original source, not dirty worktree
    assert "send()" in physical
    assert "dirty()" not in physical


# =====================================================================
# Explanation: Why Historical Verification Must Use Pinned Git Evidence
# =====================================================================


def test_why_pinned_git_evidence_required(historical_repo):
    repo, (revision, *_) = historical_repo
    authority, _, original = _admit(repo, revision)
    assert (repo / "app.py").read_bytes() == DIRTY_WORKTREE.encode("utf-8")
    assert git(repo, "rev-parse", "HEAD") != revision.commit
    assert original.content.source_texts[revision.file_id_for("app.py")] == SOURCE_REV_A
    assert canonical_graph_evidence_v1(
        authority.rebuild()
    ) == canonical_graph_evidence_v1(original)
