"""Real historical Git snapshots through S1-S5; fixture source is never executed."""

import hashlib
import json

import pytest

from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import extract_file_conditions
from src.knowledge_graph.graph_snapshot import build_graph_snapshot
from src.knowledge_graph.nodes import build_graph_nodes
from src.knowledge_graph.relationships import (
    NonrepresentableRelationship,
    build_graph_relationships,
)
from src.parsing.python_ast import ObservationResult
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef, SourceLocation, read_source_span
from tests.integration.test_dependency_pipeline import (
    commit_fixture,
    git,
    pipeline,
    write_files,
)

APP = (
    "from lib import send\r\n"  # 1
    "if café:\n"  # 2
    "    def run(value=send()):\r\n"  # 3
    "        if check():\n"  # 4
    "            if ready:\r\n"  # 5
    "                send(); send()\n"  # 6
    "            elif fallback():\r\n"  # 7
    "                send()\n"  # 8
    "            else:\r\n"  # 9
    "                missing()\n"  # 10
    "        send()\r\n"  # 11
    "if flag:\n"  # 12
    "    def choice(): pass\r\n"  # 13
    "else:\n"  # 14
    "    def choice(): pass\r\n"  # 15
    "choice()\n"  # 16
    "value = lambda: hidden()"  # 17, no final terminator
)


def digest(*parts):
    """Independent implementation of the documented identity encoding."""
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def graph_pipeline(root, revision, *, roots=("",)):
    # Existing harness calls pinned ingestion, parsing and every S3/S4 producer.
    p = pipeline(root, revision, source_roots=roots)
    conditions = tuple(
        extract_file_conditions(entry, p["source"])
        for entry in p["parsed"].files
        if isinstance(entry, ObservationResult)
    )
    associations = associate_dependency_conditions(
        p["parsed"], p["source"], p["index"], p["dependencies"], conditions
    )
    nodes = build_graph_nodes(p["symbols"], associations)
    relationships = build_graph_relationships(nodes, p["source"])
    return build_graph_snapshot(relationships, p["source"]), p


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("graph-history")
    files = {
        "App.py": APP,
        "lib.py": "def send(): pass\r\ndef check(): pass\n",
        "broken.py": "if :",
        "binary.py": b"x\x00y",
        "notes.txt": "excluded",
        "empty.py": "",
    }
    a = commit_fixture(root, files)
    newer = APP.replace("send", "refund").replace("café", "révisé")
    write_files(root, {"App.py": newer, "lib.py": "def refund(): pass\n"})
    git(root, "add", ".")
    git(root, "commit", "-m", "second historical graph")
    b = CommitRef(repo_id=a.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"App.py": "dirty_only()\n", "lib.py": "def dirty(): pass"})
    git(root, "add", "App.py")
    write_files(root, {"App.py": "unstaged_only()\n", "untracked.py": "intruder()"})
    return root, a, b, newer


@pytest.fixture(scope="module")
def graphs(history):
    root, a, b, _ = history
    return graph_pipeline(root, a), graph_pipeline(root, b)


@pytest.mark.parametrize("version", [0, 1])
def test_historical_identity_source_and_complete_accounting(history, graphs, version):
    root, a, b, newer = history
    revision = (a, b)[version]
    graph, p = graphs[version]
    target = ("send", "refund")[version]
    fid = digest("file", revision.repo_id, revision.commit, "App.py")
    assert graph.revision == revision
    assert graph.source_texts[fid] == (APP, newer)[version]
    assert {f.path for f in graph.files.values()} == {
        "App.py",
        "lib.py",
        "broken.py",
        "empty.py",
    }
    expected = {
        ("App.py", "run", 3, 11),
        ("App.py", "choice", 13, 13),
        ("App.py", "choice", 15, 15),
        ("lib.py", target, 1, 1),
    }
    if version == 0:
        expected.add(("lib.py", "check", 2, 2))
    assert {
        (
            graph.files[s.location.file_id].path,
            s.qualified_name,
            s.location.start_line,
            s.location.end_line,
        )
        for s in graph.symbols.values()
    } == expected
    for path, name, start, end in expected:
        file_id = digest("file", revision.repo_id, revision.commit, path)
        symbol_id = digest("symbol", file_id, "function", name, start)
        symbol = graph.symbols[symbol_id]
        assert symbol.location == SourceLocation(
            file_id=file_id, start_line=start, end_line=end
        )
    for file in graph.files.values():
        assert file.file_id == digest(
            "file", revision.repo_id, revision.commit, file.path
        )
    span = SourceLocation(file_id=fid, start_line=5, end_line=7)
    assert read_source_span(
        span, revision, files=graph.files, source_texts=graph.source_texts
    ) == (
        "            if ready:\r\n"
        f"                {target}(); {target}()\n"
        "            elif fallback():\r\n"
    )
    inventory = graph.inventory.node_inventory
    assert [r.source_file.path for r in inventory.rejected_files] == ["broken.py"]
    assert len(inventory.content_skips) == 1
    assert inventory.content_skips[0].entry.path == "binary.py"
    assert any(s.path_bytes == b"notes.txt" for s in inventory.discovery_skips)
    definitions = [r for r in graph.records if r.definition is not None]
    dependencies = [r for r in graph.records if r.association is not None]
    assert len(definitions) == len(expected)
    assert len(dependencies) == len(p["dependencies"].dependencies) == 11
    assert {r.definition.symbol_id for r in definitions} == set(graph.symbols)
    assert {r.association.occurrence_identity for r in dependencies} == {
        d.occurrence_identity for d in p["dependencies"].dependencies
    }
    assert len(graph.by_identity) == len(graph.records) == len(expected) + 11
    assert set(graph.nodes) == set(graph.files) | set(graph.symbols)
    assert graph_pipeline(root, revision)[0] == graph


def test_independent_endpoints_states_and_parallel_occurrences(graphs):
    graph, _ = graphs[0]
    revision = graph.revision
    app = digest("file", revision.repo_id, revision.commit, "App.py")
    lib = digest("file", revision.repo_id, revision.commit, "lib.py")
    send = digest("symbol", lib, "function", "send", 1)
    run = digest("symbol", app, "function", "run", 3)
    check = digest("symbol", lib, "function", "check", 2)
    choices = tuple(digest("symbol", app, "function", "choice", n) for n in (13, 15))
    definitions = [r for r in graph.records if r.definition is not None]
    assert {(r.value.source_id, r.value.target_id) for r in definitions} == {
        (app, run),
        (app, choices[0]),
        (app, choices[1]),
        (lib, send),
        (lib, check),
    }
    assert all(r.value.kind is RelationKind.DEFINES for r in definitions)
    represented = [r.value for r in graph.inventory.represented if r.association]
    assert [
        (v.site.start_line, v.kind, v.source_id, v.target_id, v.resolution)
        for v in represented
    ] == [
        (1, RelationKind.IMPORTS, app, send, Resolution.RESOLVED),
        (3, RelationKind.CALLS, app, send, Resolution.RESOLVED),
        (4, RelationKind.CALLS, run, None, Resolution.UNRESOLVED),
        (6, RelationKind.CALLS, run, send, Resolution.RESOLVED),
        (6, RelationKind.CALLS, run, send, Resolution.RESOLVED),
        (7, RelationKind.CALLS, run, None, Resolution.UNRESOLVED),
        (8, RelationKind.CALLS, run, send, Resolution.RESOLVED),
        (10, RelationKind.CALLS, run, None, Resolution.UNRESOLVED),
        (11, RelationKind.CALLS, run, send, Resolution.RESOLVED),
        (16, RelationKind.CALLS, app, None, Resolution.UNCERTAIN),
    ]
    assert set(represented[-1].candidate_ids) == set(choices)
    parallel = [r for r in graph.inventory.represented if r.value.site.start_line == 6]
    assert len(parallel) == 2 and parallel[0].value == parallel[1].value
    assert parallel[0].identity != parallel[1].identity
    assert parallel[0].context.start_column < parallel[1].context.start_column


def test_nested_polarity_test_calls_and_definition_body_separation(graphs):
    graph, _ = graphs[0]
    records = [r for r in graph.inventory.represented if r.association]
    pairs = lambda gs: [(g.condition.expression, g.condition.branch.value) for g in gs]
    assert [
        (r.value.site.start_line, pairs(r.context.execution_guards)) for r in records
    ] == [
        (1, []),
        (3, [("café", "if_true")]),
        (4, []),
        (6, [("check()", "if_true"), ("ready", "if_true")]),
        (6, [("check()", "if_true"), ("ready", "if_true")]),
        (7, [("check()", "if_true"), ("ready", "if_false")]),
        (8, [("check()", "if_true"), ("ready", "if_false"), ("fallback()", "if_true")]),
        (
            10,
            [("check()", "if_true"), ("ready", "if_false"), ("fallback()", "if_false")],
        ),
        (11, []),
        (16, []),
    ]
    definition = next(
        r
        for r in graph.records
        if r.definition and r.definition.qualified_name == "run"
    )
    assert pairs(definition.context.execution_guards) == [("café", "if_true")]
    body_call = next(r for r in records if r.value.site.start_line == 11)
    assert pairs(body_call.context.lexical_guards) == [("café", "if_true")]
    assert [
        (g.expression, g.location.start_line, g.location.end_line)
        for g in records[3].value.conditions
    ] == [("check()", 4, 4), ("ready", 5, 5)]


def test_unknown_guards_projection_omissions_and_mutation_isolation(graphs):
    graph, _ = graphs[0]
    (unknown,) = graph.inventory.nonrepresentable
    assert unknown.site.start_line == 17 and unknown.target_text == "hidden()"
    assert unknown.context.execution_guards is None
    assert unknown.resolution is Resolution.UNRESOLVED
    assert unknown.reasons
    projection = graph.project_shared()
    assert not projection.complete
    assert projection.omitted_identities == (unknown.identity,)
    assert len(projection.relationships) == len(graph.records) - 1
    conditioned = next(v for v in projection.relationships if v.site.start_line == 6)
    conditioned.conditions.clear()
    uncertain = next(v for v in projection.relationships if v.site.start_line == 16)
    uncertain.candidate_ids.clear()
    fresh = graph.project_shared()
    assert (
        len(next(v for v in fresh.relationships if v.site.start_line == 6).conditions)
        == 2
    )
    assert (
        len(
            next(
                v for v in fresh.relationships if v.site.start_line == 16
            ).candidate_ids
        )
        == 2
    )
    with pytest.raises(TypeError):
        graph.source_texts[unknown.site.file_id] = "changed"


def test_historical_revision_separation_and_cross_revision_rejection(graphs):
    (a, pa), (b, pb) = graphs
    assert set(a.nodes).isdisjoint(b.nodes)
    assert all(
        "dirty" not in t and "intruder" not in t for t in b.source_texts.values()
    )
    assert a.revision != b.revision
    with pytest.raises(ValueError, match="revision|inventories|snapshot"):
        build_graph_snapshot(a.inventory, pb["source"])
    with pytest.raises(ValueError, match="revision|inventories|snapshot"):
        build_graph_relationships(b.inventory.node_inventory, pa["source"])


def test_real_fileless_namespace_alternatives(tmp_path):
    revision = commit_fixture(
        tmp_path, {"app.py": "import pkg\n", "one/pkg.py": "", "two/pkg/leaf.py": ""}
    )
    graph, p = graph_pipeline(tmp_path, revision, roots=("one", "two"))
    (record,) = graph.records
    assert isinstance(record, NonrepresentableRelationship)
    assert (
        record.kind is RelationKind.IMPORTS
        and record.resolution is Resolution.UNCERTAIN
    )
    assert record.representable_candidate_ids == (
        digest("file", revision.repo_id, revision.commit, "one/pkg.py"),
    )
    assert len(record.unrepresented_targets) == 1
    assert (
        record.reasons
        and record.association.dependency is p["dependencies"].dependencies[0]
    )
    assert graph.project_shared().relationships == ()
    assert graph.project_shared().omitted_identities == (record.identity,)


def test_real_empty_commit(tmp_path):
    git(tmp_path, "init", "--template=")
    git(tmp_path, "commit", "--allow-empty", "-m", "empty repository")
    revision = CommitRef(
        repo_id="empty-graph", commit=git(tmp_path, "rev-parse", "HEAD")
    )
    graph, _ = graph_pipeline(tmp_path, revision)
    assert graph.revision == revision
    assert graph.files == graph.symbols == graph.nodes == graph.source_texts == {}
    assert graph.records == () and graph.project_shared().complete
