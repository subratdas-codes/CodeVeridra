"""Exercise K2 replay admission using pinned Git source, never executed fixtures."""

import ast
import base64
import copy
import json
import pickle
import subprocess
import sys
import unicodedata
from dataclasses import FrozenInstanceError, replace

import pytest

from src.eere import replay_v2
from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    ReplayedGraphEvidenceV2,
    admit_replayed_graph_v2,
    lookup_occurrence_v2,
)
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    RevisionV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.consumer_serialization import decode_atom_v1
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration
from tests.knowledge_graph.test_graph_evidence_decoder import seal
from tests.knowledge_graph.test_graph_evidence_replay import promote_singleton

APP = (
    "from lib import send\r\n"
    "if (\r\n"
    "    cafe\u03010\u0301\r\n"
    "):\r\n"
    "    send(); send()\r\n"
    "elif fallback:\r\n"
    "    factory()()\r\n"
    "else:\r\n"
    "    missing()\r\n"
    "if flag:\r\n"
    "    def choice(): pass\r\n"
    "choice()\r\n"
    "wrapped = lambda: hidden()\r\n"
    "import ns\r\n"
)
SCOPE = "review-case"


def authority(root, revision, **kwargs):
    return ReplayAuthorityV2(
        RevisionV1.from_shared(revision),
        kwargs.pop("config", configuration()),
        root,
        kwargs.pop("allowed_root", root),
        kwargs.pop("scope", SCOPE),
        **kwargs,
    )


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("k2-replay-history")
    files = {
        "app.py": APP,
        "lib.py": "def send(): pass\n",
        "ns/leaf.py": "",
        "composed.py": "if (\n    caf\u00e9\n):\n    send()\n",
        "decomposed.py": "if (\r    cafe\u0301\r):\r    send()\r",
        "bad.py": "if :",
    }
    old = commit_fixture(root, files)
    write_files(root, {"app.py": "newer_only()\n"})
    git(root, "add", "app.py")
    git(root, "commit", "-m", "newer fixture")
    newer = CommitRef(repo_id=old.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty_only()\n"})
    verifier = authority(root, old)
    original = verifier.rebuild()
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
    return root, old, newer, verifier, original, candidate


@pytest.fixture(scope="module")
def admitted(history):
    _, _, _, verifier, _, candidate = history
    handle = admit_replayed_graph_v2(candidate, authority=verifier)
    return verifier, handle, verifier.admitted_graph(handle, scope=SCOPE)


def lookup(admitted, identity):
    verifier, handle, graph = admitted
    return lookup_occurrence_v2(
        handle, identity, authority=verifier, scope=SCOPE, artifact=graph
    )


def test_replay_admits_exact_rebuilt_artifact(history, admitted):
    _, old, _, _, original, candidate = history
    _, _, graph = admitted
    assert graph is not original
    assert graph.content is not candidate.content
    assert graph.content.revision.to_shared() == old
    assert canonical_graph_evidence_v1(graph) == canonical_graph_evidence_v1(original)
    assert graph.content.source_texts[old.file_id_for("app.py")] == APP


def test_authorized_fresh_admission_cannot_import_existing_graph(history):
    _, _, _, verifier, original, _ = history
    handle = verifier.admit_fresh()
    fresh = verifier.admitted_graph(handle, scope=SCOPE)
    assert fresh == original and fresh is not original
    with pytest.raises(TypeError, match="untrusted"):
        admit_replayed_graph_v2(fresh, authority=verifier)


def test_replay_rejects_foreign_repository_root(history, tmp_path):
    root, old, _, _, _, _ = history
    with pytest.raises(ValueError, match="not authorized"):
        authority(root, old, allowed_root=tmp_path).rebuild()


def test_replay_rejects_revision_and_unapproved_config(history):
    root, _, newer, verifier, _, candidate = history
    wrong_profile = replace(
        candidate.content.producer_config, implementation_commit="b" * 40
    )
    for received, issuer in (
        (candidate, authority(root, newer)),
        (
            replace(
                candidate,
                content=replace(candidate.content, producer_config=wrong_profile),
            ),
            verifier,
        ),
    ):
        with pytest.raises(AdmissionError, match="authorized pin or profile"):
            admit_replayed_graph_v2(received, authority=issuer)


def test_replay_rejects_fingerprint_mismatch(history):
    _, _, _, verifier, _, candidate = history
    with pytest.raises(ValueError, match="fingerprint/content mismatch"):
        admit_replayed_graph_v2(
            replace(candidate, fingerprint="0" * 64), authority=verifier
        )


def test_replay_rejects_rehashed_same_revision_resolution(history):
    _, old, _, verifier, original, _ = history
    wire = json.loads(canonical_graph_evidence_v1(original))
    # The shared producer helper mutates its first call. Give it the genuine
    # singleton record while retaining the canonical occurrence order here.
    singleton = next(
        item
        for item in wire["content"]["records"]
        if item["call"] and item["call"]["callee"]["text"] == "choice"
    )
    promote_singleton({"content": {"records": [singleton]}})
    forged = decode_graph_evidence_v1(seal(wire))
    assert forged.content.revision.to_shared() == old
    assert forged.fingerprint != original.fingerprint
    with pytest.raises(ValueError, match="canonical content"):
        admit_replayed_graph_v2(forged, authority=verifier)


def test_only_issued_identity_is_accepted(history, admitted):
    _, _, _, _, _, untrusted = history
    verifier, handle, graph = admitted
    identity = graph.content.records[0].identity
    for invalid in (
        ReplayedGraphEvidenceV2(),
        object.__new__(ReplayedGraphEvidenceV2),
        copy.copy(handle),
        copy.deepcopy(handle),
        pickle.loads(pickle.dumps(handle)),
        untrusted,
    ):
        with pytest.raises(AdmissionError):
            lookup_occurrence_v2(
                invalid, identity, authority=verifier, scope=SCOPE, artifact=graph
            )


def test_authority_scope_process_and_artifact_are_independent(
    history, admitted, monkeypatch
):
    root, old, _, _, original, _ = history
    verifier, handle, graph = admitted
    for other in (authority(root, old), copy.copy(verifier)):
        with pytest.raises(AdmissionError, match="Unknown"):
            other.admitted_graph(handle, scope=SCOPE)
    with pytest.raises(AdmissionError, match="process or scope"):
        verifier.admitted_graph(handle, scope="other-scope")
    with pytest.raises(AdmissionError, match="Artifact"):
        lookup((verifier, handle, original), graph.content.records[0].identity)
    pid = replay_v2.getpid()
    with monkeypatch.context() as patch:
        patch.setattr(replay_v2, "getpid", lambda: pid + 1)
        with pytest.raises(AdmissionError, match="process or scope"):
            verifier.admitted_graph(handle, scope=SCOPE)
        with pytest.raises(AdmissionError, match="process or scope"):
            verifier.admit_fresh()
    assert verifier.admitted_graph(handle, scope=SCOPE) is graph


def test_expiration_boundary_and_revocation(history):
    root, old, _, _, _, candidate = history
    now = [10]
    verifier = authority(root, old, ttl_ns=20, _clock=lambda: now[0])
    revoked = admit_replayed_graph_v2(candidate, authority=verifier)
    expiring = admit_replayed_graph_v2(candidate, authority=verifier)
    verifier.revoke(revoked, scope=SCOPE)
    with pytest.raises(AdmissionError, match="revoked"):
        verifier.admitted_graph(revoked, scope=SCOPE)
    now[0] = 29
    verifier.admitted_graph(expiring, scope=SCOPE)
    now[0] = 30
    with pytest.raises(AdmissionError, match="Expired"):
        verifier.admitted_graph(expiring, scope=SCOPE)


def test_receiver_requires_fresh_admission(history, admitted):
    root, old, _, _, _, _ = history
    _, handle, graph = admitted
    child = """\
import base64
import pickle
import sys
from src.eere.replay_v2 import AdmissionError, ReplayAuthorityV2, admit_replayed_graph_v2
from src.knowledge_graph.consumer_contract import RevisionV1, decode_graph_evidence_v1
from tests.knowledge_graph.test_graph_evidence_builder import configuration

root, repo_id, commit, scope, encoded_handle = sys.argv[1:]
authority = ReplayAuthorityV2(RevisionV1(repo_id, commit), configuration(), root, root, scope)
handle = pickle.loads(base64.b64decode(encoded_handle))
try:
    authority.admitted_graph(handle, scope=scope)
except AdmissionError:
    print("Foreign handle rejected")
else:
    raise AssertionError("Foreign handle was admitted")
candidate = decode_graph_evidence_v1(sys.stdin.buffer.read())
fresh = admit_replayed_graph_v2(candidate, authority=authority)
print(authority.admitted_graph(fresh, scope=scope).fingerprint)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child,
            str(root),
            old.repo_id,
            old.commit,
            SCOPE,
            base64.b64encode(pickle.dumps(handle)).decode("ascii"),
        ],
        input=canonical_graph_evidence_v1(graph),
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert result.stdout.decode().splitlines() == [
        "Foreign handle rejected",
        graph.fingerprint,
    ]


def test_lookup_keeps_parallel_nested_native_and_omitted_records(history, admitted):
    _, old, _, _, _, _ = history
    fid = old.file_id_for("app.py")
    ids = [(RelationKind.CALLS, fid, index) for index in range(7)]
    records = [lookup(admitted, identity) for identity in ids]
    assert all(record.identity == identity for record, identity in zip(records, ids))
    assert [record.call.source.text for record in records] == [
        "send()",
        "send()",
        "factory()()",
        "factory()",
        "missing()",
        "choice()",
        "hidden()",
    ]
    first, second, outer, inner, missing, choice, hidden = records
    assert first.call.source.span.start_line == second.call.source.span.start_line
    assert (
        first.call.source.span.start_byte_column
        != second.call.source.span.start_byte_column
    )
    assert (
        inner.call.source.span.end_byte_column < outer.call.source.span.end_byte_column
    )
    assert first.native_resolution.state is Resolution.RESOLVED
    assert first.native_resolution.target_id == first.shared_value.target_id
    assert (
        first.consolidated_resolution.selected.symbol_id == first.shared_value.target_id
    )
    assert missing.native_resolution.state is Resolution.UNRESOLVED
    assert choice.native_resolution.state is Resolution.UNCERTAIN
    assert len(choice.native_resolution.candidate_ids) == 1
    assert choice.native_resolution.target_id is None
    assert hidden.shared_value is None and hidden.context.execution_guards is None
    assert hidden.identity in admitted[2].content.omitted_identities
    assert lookup(admitted, (RelationKind.CALLS, fid, 700)) is None
    fileless = lookup(admitted, (RelationKind.IMPORTS, fid, 1))
    assert fileless.call is None and fileless.shared_value is None
    assert fileless.unrepresented_targets[0].module.source_file_id is None
    with pytest.raises((TypeError, ValueError)):
        lookup(admitted, (RelationKind.DEFINES, fid, 0))
    with pytest.raises((TypeError, ValueError)):
        lookup(admitted, ("calls", fid, 0))
    with pytest.raises((TypeError, ValueError)):
        lookup(admitted, (RelationKind.CALLS, fid, True))


@pytest.mark.parametrize(
    ("path", "physical", "ending", "end_column"),
    [
        ("app.py", "cafe\u03010\u0301", "\r\n", 13),
        ("composed.py", "caf\u00e9", "\n", 9),
        ("decomposed.py", "cafe\u0301", "\r", 10),
    ],
)
def test_condition_ast_preserves_exact_unicode_source(
    history, admitted, path, physical, ending, end_column
):
    _, old, _, _, _, _ = history
    verifier, handle, graph = admitted
    fid = old.file_id_for(path)
    identity = (fid, 0)
    syntax = next(
        condition
        for condition in graph.content.conditions
        if condition.identity == identity
    )
    test = verifier._condition_ast(handle, identity, scope=SCOPE, artifact=graph)
    line = 3 if path == "app.py" else 2
    assert syntax.ast_expression.span == ByteSpanV1(fid, line, 4, line, end_column)
    assert syntax.ast_expression.text == physical
    assert syntax.header.text == f"if ({ending}    {physical}{ending}):"
    assert test.node == "Name"
    assert decode_atom_v1(test.fields["id"]) == unicodedata.normalize("NFKC", physical)
    with pytest.raises(FrozenInstanceError):
        test.node = "Constant"
    with pytest.raises(TypeError):
        test.fields["id"] = "changed"


def test_condition_inventory_excludes_absent_observations(history, admitted):
    _, old, _, _, original, _ = history
    verifier, handle, graph = admitted
    for path in ("bad.py", "lib.py", "ns/leaf.py"):
        assert (
            verifier._condition_ast(
                handle, (old.file_id_for(path), 0), scope=SCOPE, artifact=graph
            )
            is None
        )
    with pytest.raises(AdmissionError, match="Artifact"):
        verifier._condition_ast(
            handle, (old.file_id_for("app.py"), 0), scope=SCOPE, artifact=original
        )
    with pytest.raises(AdmissionError, match="Artifact"):
        verifier._condition_ast(
            handle, (old.file_id_for("app.py"), 0), scope=SCOPE, artifact=None
        )


@pytest.fixture
def replay_inputs(history, monkeypatch):
    _, _, _, verifier, _, _ = history
    captured = []
    associate = replay_v2._condition_tests

    def capture(*args):
        result = associate(*args)
        captured.append((*args, result))
        return result

    monkeypatch.setattr(replay_v2, "_condition_tests", capture)
    handle = verifier.admit_fresh()
    return verifier, handle, *captured[0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing_file", "condition files"),
        ("duplicate_file", "condition files"),
        ("missing_condition", "parser test absent"),
        ("wrong_id", "condition identity"),
        ("duplicate_condition", "condition identity"),
        ("wrong_node", "differs from native"),
        ("wrong_byte", "differs from native"),
        ("wrong_text", "differs from native"),
        ("ambiguous_ast", "Ambiguous parser"),
        ("missing_ast", "no unique retained"),
        ("wrong_revision", "source revision"),
    ],
)
def test_private_association_rejects_inconsistent_inventory(
    replay_inputs, change, message
):
    _, _, graph, parsed, conditions, source, _ = replay_inputs
    native = next(item for item in conditions if item.source_file.path == "app.py")
    cond = native.conditions[0]
    entry = next(
        item
        for item in parsed.files
        if getattr(item, "parsed", None) and item.parsed.source_file.path == "app.py"
    )
    pending = conditions
    if change == "wrong_revision":
        source = replace(
            source, revision=CommitRef(repo_id=source.revision.repo_id, commit="f" * 40)
        )
    elif change == "missing_file":
        pending = tuple(item for item in conditions if item is not native)
    elif change == "duplicate_file":
        pending = (*conditions, native)
    elif change in ("ambiguous_ast", "missing_ast"):
        (first, *_) = [
            node for node in entry.parsed.outcome.body if type(node) is ast.If
        ]
        if change == "ambiguous_ast":
            entry.parsed.outcome.body.append(copy.deepcopy(first))
        else:
            entry.parsed.outcome.body.remove(first)
    else:
        changed = {
            "wrong_id": (replace(cond, ordinal=999),),
            "duplicate_condition": (cond, cond),
            "wrong_node": (replace(cond, node_ordinal=cond.node_ordinal + 1),),
            "wrong_byte": (replace(cond, end_column=cond.end_column - 1),),
            "wrong_text": (
                replace(
                    cond,
                    if_true=cond.if_true.model_copy(update={"expression": "tampered"}),
                ),
            ),
            "missing_condition": (),
        }[change]
        updated = replace(native, conditions=(*changed, *native.conditions[1:]))
        pending = tuple(updated if item is native else item for item in conditions)
    with pytest.raises(AdmissionError, match=message):
        replay_v2._condition_tests(graph, parsed, pending, source)


def test_retained_ast_mutation_after_admission_cannot_change_sidecar(
    history, replay_inputs
):
    _, old, _, _, _, _ = history
    verifier, handle, graph, parsed, _, _, tests = replay_inputs
    identity = (old.file_id_for("app.py"), 0)
    condition = next(
        node
        for entry in parsed.files
        if getattr(entry, "parsed", None) and entry.parsed.source_file.path == "app.py"
        for node in entry.parsed.outcome.body
        if type(node) is ast.If
    )
    condition.test.id = "substituted"
    test = verifier._condition_ast(handle, identity, scope=SCOPE, artifact=graph)
    assert test is tests[identity].structural_ast
    assert decode_atom_v1(test.fields["id"]) == "caf\u00e90\u0301"
    with pytest.raises(TypeError):
        tests[identity] = None


def test_rebuild_rejects_unrelated_structural_ast_with_identical_coordinates(
    history, monkeypatch
):
    _, _, _, verifier, _, candidate = history
    parse = replay_v2.parse_snapshot

    def substitute(source, policy):
        retained = parse(source, policy)
        entry = next(
            item
            for item in retained.files
            if getattr(item, "parsed", None)
            and item.parsed.source_file.path == "app.py"
        )
        condition = next(
            node for node in entry.parsed.outcome.body if type(node) is ast.If
        )
        unrelated = ast.parse("unrelated", mode="eval").body
        condition.test = ast.copy_location(unrelated, condition.test)
        return retained

    monkeypatch.setattr(replay_v2, "parse_snapshot", substitute)
    with pytest.raises(ValueError, match="Retained AST structure disagrees"):
        admit_replayed_graph_v2(candidate, authority=verifier)
