"""Complete immutable snapshots and explicitly incomplete graph projections."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.ingestion.snapshot import IngestionStats
from src.knowledge_graph.graph_snapshot import GraphSnapshot, build_graph_snapshot
from src.knowledge_graph.relationships import (
    NonrepresentableRelationship,
    build_graph_relationships,
)
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef
from tests.knowledge_graph.test_relationships import prepare


def prepared(entries, **kwargs):
    nodes, source = prepare(entries, **kwargs)
    return build_graph_relationships(nodes, source), source


def test_complete_inventory_and_exact_original_occurrences():
    inventory, source = prepared(
        [("app.py", "from pkg import send\nsend()"), ("pkg.py", "def send(): pass")]
    )
    result = build_graph_snapshot(inventory, source)
    assert result.revision == source.revision
    assert len(result.nodes) == 3
    assert len(result.symbols) == 1
    assert [r.value.kind for r in result.records] == [
        RelationKind.DEFINES,
        RelationKind.IMPORTS,
        RelationKind.CALLS,
    ]
    assert len(result.records) == len(result.symbols) + 2
    assert (
        result.inventory.node_inventory.associations
        is inventory.node_inventory.associations
    )
    assert all(result.by_identity[r.identity] is r for r in result.records)
    assert result.source_texts == source.source_texts
    assert result.project_shared().complete


@pytest.mark.parametrize("entries", [[], [("empty.py", "")], [("app.py", "x = 1")]])
def test_empty_graphs_and_files(entries):
    inventory, source = prepared(entries)
    result = build_graph_snapshot(inventory, source)
    assert len(result.nodes) == len(entries)
    assert result.records == ()
    assert result.symbols == {}
    assert result.project_shared().relationships == ()


def test_parallel_same_line_edges_keep_native_identities():
    inventory, source = prepared([("app.py", "def f(): pass\nf(); f()")])
    result = build_graph_snapshot(inventory, source)
    calls = [r for r in result.records if r.association is not None]
    assert len(calls) == 2
    assert calls[0].value == calls[1].value
    assert calls[0].identity != calls[1].identity
    assert [r.identity[2] for r in calls] == [0, 1]
    assert len(result.project_shared().relationships) == 3


def test_unknown_and_empty_guards_and_incomplete_projection():
    inventory, source = prepared([("app.py", "ordinary()\nvalue = lambda: hidden()")])
    result = build_graph_snapshot(inventory, source)
    first, second = result.records
    assert first.context.execution_guards == ()
    assert second.context.execution_guards is None
    assert isinstance(second, NonrepresentableRelationship)
    projection = result.project_shared()
    assert not projection.complete
    assert len(projection.relationships) == 1
    assert projection.omitted_identities == (second.identity,)
    assert second.association.dependency.state is Resolution.UNRESOLVED


@pytest.mark.parametrize("mixed", [False, True])
def test_fileless_candidates_fully_accounted(mixed):
    entries = [("app.py", "import pkg"), ("two/pkg/leaf.py", "")]
    if mixed:
        entries.append(("one/pkg.py", ""))
    inventory, source = prepared(entries, roots=("one", "two"))
    result = build_graph_snapshot(inventory, source)
    (record,) = result.records
    assert isinstance(record, NonrepresentableRelationship)
    assert record.resolution is Resolution.UNCERTAIN
    assert record.unrepresented_targets
    assert len(record.representable_candidate_ids) == int(mixed)
    assert result.project_shared().relationships == ()
    assert result.project_shared().omitted_identities == (record.identity,)


def test_exact_unicode_multiline_source_and_polarity():
    text = "if (café\r\n    and ready):\r\n    first()\relse:\n    second()\n"
    inventory, source = prepared([("app.py", text)])
    result = build_graph_snapshot(inventory, source)
    first, second = result.records
    assert first.value.conditions[0].expression == "café\r\n    and ready"
    assert [r.value.conditions[0].branch.value for r in result.records] == [
        "if_true",
        "if_false",
    ]
    assert first.value.conditions[0].location.start_line == 1
    assert first.value.conditions[0].location.end_line == 2
    assert second.value.site.start_line == 5
    assert tuple(result.source_texts.values()) == (text,)


def test_definition_time_and_function_execution_are_distinct():
    inventory, source = prepared([("app.py", "if enabled:\n def f():\n  work()")])
    result = build_graph_snapshot(inventory, source)
    definition, call = result.records
    assert [g.condition.expression for g in definition.context.execution_guards] == [
        "enabled"
    ]
    assert call.context.execution_guards == ()
    assert [g.condition.expression for g in call.context.lexical_guards] == ["enabled"]


def test_rejected_files_retained_without_symbols():
    inventory, source = prepared([("bad.py", "if :"), ("good.py", "def f(): pass")])
    result = build_graph_snapshot(inventory, source)
    assert len(result.files) == 2
    assert len(result.inventory.node_inventory.rejected_files) == 1
    assert len(result.symbols) == len(result.records) == 1
    bad = next(f for f in result.files.values() if f.path == "bad.py")
    assert bad.file_id in result.nodes
    assert all(s.location.file_id != bad.file_id for s in result.symbols.values())


def test_skips_preserved():
    from src.ingestion.snapshot import SkippedEntry

    inventory, source = prepared(
        [], discovery=(SkippedEntry(b"ignored.txt", "unsupported_extension"),)
    )
    # S1 counts discovery skips separately from eligible regular Python files.
    source = replace(source, stats=replace(source.stats, eligible_files=0))
    result = build_graph_snapshot(inventory, source)
    assert result.inventory.node_inventory.discovery_skips == source.discovery_skips
    assert result.nodes == {}


def test_exposed_containers_and_nested_models_are_immutable():
    inventory, source = prepared([("app.py", "if gate:\n def f(): pass\n f()")])
    result = build_graph_snapshot(inventory, source)
    with pytest.raises(FrozenInstanceError):
        result.inventory = inventory
    for mapping in (
        result.nodes,
        result.files,
        result.symbols,
        result.by_identity,
        result.source_texts,
    ):
        with pytest.raises(TypeError):
            mapping["new"] = None
    with pytest.raises(FrozenInstanceError):
        result.records[0].value.target_id = None
    with pytest.raises(ValueError):
        result.records[0].value.conditions[0].expression = "changed"
    with pytest.raises(ValueError):
        result.records[
            -1
        ].association.dependency.resolution.occurrence.location.start_line = 99


def test_shared_list_mutations_never_reach_snapshot_or_next_projection():
    inventory, source = prepared(
        [("app.py", "if flag:\n def f(): pass\nelse:\n def f(): pass\nif gate: f()")]
    )
    result = build_graph_snapshot(inventory, source)
    projection = result.project_shared()
    call = projection.relationships[-1]
    assert len(call.candidate_ids) == 2
    call.candidate_ids.clear()
    call.conditions.clear()
    fresh = result.project_shared().relationships[-1]
    assert len(fresh.candidate_ids) == 2
    assert [g.expression for g in fresh.conditions] == ["gate"]
    assert len(result.records[-1].value.candidate_ids) == 2


def test_input_mapping_aliases_are_detached_and_inputs_preserved():
    inventory, source = prepared([("app.py", "def f(): pass\nf()")])
    nodes = dict(inventory.node_inventory.nodes)
    files = dict(inventory.node_inventory.files)
    texts = dict(source.source_texts)
    supplied = replace(
        inventory,
        node_inventory=replace(inventory.node_inventory, nodes=nodes, files=files),
    )
    source = replace(source, source_texts=texts)
    result = build_graph_snapshot(supplied, source)
    assert nodes == result.nodes and files == result.files
    assert inventory.records == result.records
    nodes.clear()
    files.clear()
    texts.clear()
    assert len(result.nodes) == 2
    assert len(result.files) == len(result.source_texts) == 1


def test_deterministic_canonical_order_and_repeated_construction():
    inventory, source = prepared([("app.py", "def f(): pass\nf(); f()")])
    expected = build_graph_snapshot(inventory, source)
    reversed_input = replace(inventory, records=tuple(reversed(inventory.records)))
    assert build_graph_snapshot(reversed_input, source) == expected
    assert build_graph_snapshot(inventory, source) == expected
    assert inventory.records == expected.records


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "extra",
        "selection",
        "kind",
        "source",
        "span",
        "guard",
        "identity",
        "context",
        "definition",
    ],
)
def test_contradictory_records_rejected_atomically(problem):
    inventory, source = prepared([("app.py", "if gate:\n def f(): pass\n f()")])
    records = list(inventory.records)
    record = records[-1]
    if problem == "missing":
        records.pop()
    elif problem == "duplicate":
        records.append(record)
    elif problem == "extra":
        records.append(
            replace(record, identity=(RelationKind.CALLS, record.identity[1], 999))
        )
    elif problem == "identity":
        records[-1] = replace(
            record, identity=(RelationKind.IMPORTS, record.identity[1], 0)
        )
    elif problem == "context":
        records[-1] = replace(
            record, context=replace(record.context, execution_guards=None)
        )
    elif problem == "definition":
        records[0] = replace(records[0], definition=None)
    else:
        value = record.value
        if problem == "selection":
            value = replace(value, target_id="fabricated-selection")
        elif problem == "kind":
            value = replace(value, kind=RelationKind.IMPORTS)
        elif problem == "source":
            value = replace(value, source_id="missing")
        elif problem == "span":
            value = replace(value, site=value.site.model_copy(update={"end_line": 99}))
        elif problem == "guard":
            value = replace(value, conditions=())
        records[-1] = replace(record, value=value)
    with pytest.raises(ValueError):
        build_graph_snapshot(replace(inventory, records=tuple(records)), source)
    assert inventory.records[-1] is record


@pytest.mark.parametrize(
    "problem", ["node", "file", "revision", "source", "nonrepresentable"]
)
def test_inventory_and_source_mismatches(problem):
    inventory, source = prepared([("app.py", "value = lambda: missing()")])
    nodes = inventory.node_inventory
    if problem == "node":
        inventory = replace(inventory, node_inventory=replace(nodes, nodes={}))
    elif problem == "file":
        inventory = replace(inventory, node_inventory=replace(nodes, files={}))
    elif problem == "revision":
        inventory = replace(
            inventory,
            node_inventory=replace(
                nodes,
                revision=CommitRef(repo_id=source.revision.repo_id, commit="b" * 40),
            ),
        )
    elif problem == "source":
        source = replace(
            source, source_texts={key: "wrong" for key in source.source_texts}
        )
    else:
        inventory = replace(
            inventory, records=(replace(inventory.records[0], reasons=()),)
        )
    with pytest.raises(ValueError):
        build_graph_snapshot(inventory, source)


@pytest.mark.parametrize("problem", ["type", "records", "record"])
def test_invalid_input_types(problem):
    inventory, source = prepared([])
    if problem == "type":
        inventory = None
    elif problem == "records":
        inventory = replace(inventory, records=[])
    else:
        inventory = replace(inventory, records=(None,))
    with pytest.raises(TypeError):
        build_graph_snapshot(inventory, source)


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [("empty.py", "")],
        [("bad.py", "if :")],
        [("app.py", "def send(): pass\nsend()")],
    ],
)
def test_original_ingestion_retains_exact_inventory_and_statistics(entries):
    inventory, source = prepared(entries)
    graph = build_graph_snapshot(inventory, source)
    first, second = graph.ingestion, graph.ingestion
    assert first == second == source
    assert first is not second and first is not source
    assert first.revision == graph.revision and first.revision is not source.revision
    assert first.stats == source.stats and first.stats is not source.stats
    assert first.files == graph.files
    assert first.source_texts == graph.source_texts
    for fid in first.files:
        assert first.files[fid] is not second.files[fid]
        assert first.files[fid] is not source.files[fid]
        assert first.files[fid].revision is not source.files[fid].revision
        assert first.source_texts[fid] is source.source_texts[fid]
    assert (
        graph.project_shared()
        == build_graph_snapshot(inventory, source).project_shared()
    )


def test_ingestion_input_and_accessor_mutations_are_isolated():
    inventory, source = prepared([("app.py", "def send(): pass\nsend()")])
    files, texts = dict(source.files), dict(source.source_texts)
    source = replace(source, files=files, source_texts=texts)
    graph = build_graph_snapshot(inventory, source)
    expected = graph.ingestion
    projection = graph.project_shared()
    files.clear()
    texts.clear()
    assert graph.ingestion == expected
    disposable = graph.ingestion
    fid = next(iter(disposable.files))
    with pytest.raises(TypeError):
        disposable.files[fid] = None
    with pytest.raises(TypeError):
        disposable.source_texts[fid] = "changed"
    with pytest.raises(FrozenInstanceError):
        disposable.stats.accepted_bytes = 0
    with pytest.raises(ValueError):
        disposable.files[fid].path = "changed.py"
    # Even deliberate bypasses affect only the fresh disposable reconstruction.
    object.__setattr__(disposable.files[fid], "path", "changed.py")
    object.__setattr__(disposable.files[fid].revision, "commit", "b" * 40)
    object.__setattr__(disposable.stats, "accepted_bytes", 0)
    assert graph.ingestion == expected and graph.project_shared() == projection


def test_legacy_three_argument_constructor_and_graph_equality_remain_compatible():
    inventory, source = prepared([("app.py", "send()")])
    graph = build_graph_snapshot(inventory, source)
    legacy = GraphSnapshot(graph.inventory, graph.source_texts, graph.by_identity)
    assert legacy == graph
    assert legacy.records == graph.records and legacy.files == graph.files
    assert legacy.project_shared() == graph.project_shared()
    with pytest.raises(ValueError, match="Original ingestion handoff unavailable"):
        _ = legacy.ingestion


@pytest.mark.parametrize(
    "field,value",
    [
        ("eligible_files", 2),
        ("accepted_files", 0),
        ("discovery_skips", 1),
        ("content_skips", 1),
        ("accepted_bytes", -1),
        ("accepted_bytes", True),
        ("accepted_bytes", 0),
    ],
)
def test_original_ingestion_statistics_reject_contradictions(field, value):
    inventory, source = prepared([("app.py", "x=1")])
    invalid = replace(source, stats=replace(source.stats, **{field: value}))
    with pytest.raises(ValueError, match="ingestion"):
        build_graph_snapshot(inventory, invalid)
    assert source.stats.accepted_files == 1


@pytest.mark.parametrize(
    "fault",
    [
        "type",
        "stats_type",
        "files_type",
        "file_type",
        "revision_type",
        "file_revision_type",
        "discovery_type",
        "discovery_entry",
        "discovery_bytes",
        "discovery_reason",
        "content_type",
        "content_entry",
        "content_reason",
        "tree_fields",
        "empty_bytes",
    ],
)
def test_ingestion_handoff_rejects_malformed_nested_values(fault):
    from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry

    inventory, source = prepared([])
    bad = source
    if fault == "type":
        bad = None
    elif fault == "stats_type":
        bad = replace(source, stats=None)
    elif fault == "files_type":
        bad = replace(source, files=[])
    elif fault == "file_type":
        bad = replace(source, files={"a": None})
    elif fault == "revision_type":
        bad = replace(source, revision=None)
    elif fault == "file_revision_type":
        _, populated = prepared([("app.py", "")])
        fid, file = next(iter(populated.files.items()))
        bad = replace(source, files={fid: file.model_copy(update={"revision": None})})
    elif fault == "discovery_type":
        bad = replace(source, discovery_skips=[])
    elif fault == "discovery_entry":
        bad = replace(source, discovery_skips=(None,))
    elif fault == "discovery_bytes":
        bad = replace(
            source, discovery_skips=(SkippedEntry(bytearray(b"a"), "extension"),)
        )
    elif fault == "discovery_reason":
        bad = replace(source, discovery_skips=(SkippedEntry(b"a", []),))
    elif fault == "content_type":
        bad = replace(source, content_skips=[])
    elif fault == "content_entry":
        bad = replace(source, content_skips=(ContentSkip(None, "binary_content"),))
    elif fault == "content_reason":
        bad = replace(
            source,
            content_skips=(ContentSkip(PythonEntry("a.py", "100644", "a" * 40), []),),
        )
    elif fault == "tree_fields":
        bad = replace(
            source,
            content_skips=(
                ContentSkip(PythonEntry("a.py", [], "a" * 40), "binary_content"),
            ),
        )
    else:
        bad = replace(source, stats=IngestionStats(0, 0, 0, 0, 1))
    with pytest.raises((TypeError, ValueError)):
        build_graph_snapshot(inventory, bad)


@pytest.mark.parametrize(
    "fault", ["revision", "files", "texts", "discovery", "content"]
)
def test_retained_ingestion_accessor_rejects_contradictory_graph_fields(fault):
    graph = build_graph_snapshot(*prepared([("app.py", "x=1")]))
    if fault == "texts":
        changed = replace(graph, source_texts={next(iter(graph.files)): "x=2"})
    else:
        nodes = graph.inventory.node_inventory
        if fault == "revision":
            nodes = replace(nodes, revision=CommitRef(repo_id="other", commit="b" * 40))
        elif fault == "files":
            nodes = replace(nodes, files={})
        elif fault == "discovery":
            nodes = replace(nodes, discovery_skips=(None,))
        else:
            nodes = replace(nodes, content_skips=(None,))
        changed = replace(
            graph, inventory=replace(graph.inventory, node_inventory=nodes)
        )
    with pytest.raises(ValueError, match="Retained ingestion disagrees"):
        _ = changed.ingestion


def test_original_ingestion_skips_order_and_raw_byte_statistic_are_preserved():
    from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry

    discovery = (
        SkippedEntry(b"z.txt", "extension"),
        SkippedEntry(b"a\xff.py", "invalid_utf8"),
    )
    content = (
        ContentSkip(PythonEntry("z.py", "100644", "a" * 40), "binary_content"),
        ContentSkip(PythonEntry("a.py", "100644", "b" * 40), "invalid_encoding"),
    )
    inventory, source = prepared([], discovery=discovery, content=content)
    source = replace(source, stats=IngestionStats(2, 0, 2, 2, 0))
    graph = build_graph_snapshot(inventory, source)
    returned = graph.ingestion
    assert returned.discovery_skips == discovery and returned.content_skips == content
    assert returned.stats == source.stats
    assert returned.discovery_skips[0] is not discovery[0]
    assert returned.content_skips[0].entry is not content[0].entry
    object.__setattr__(returned.content_skips[0].entry, "path", "corrupted.py")
    assert graph.ingestion.content_skips == content


def test_historical_latin1_original_bytes_and_existing_evidence_helpers(tmp_path):
    from src.knowledge_graph.call_evidence import build_call_evidence_v1
    from src.knowledge_graph.condition_evidence import (
        build_condition_evidence_v1,
        build_context_evidence_v1,
    )
    from src.knowledge_graph.conditions import ConditionPolicy
    from src.knowledge_graph.inventory_evidence import build_inventory_status_v1
    from src.parsing.python_ast import ObservationResult
    from tests.integration.test_dependency_pipeline import (
        commit_fixture,
        git,
        write_files,
    )
    from tests.integration.test_graph_pipeline import graph_pipeline

    raw = b"# coding: latin-1\r\ndef send(): pass\r\nif (\r\n    caf\xe9\r\n):\r\n    send()\r\n"
    revision = commit_fixture(
        tmp_path,
        {
            "app.py": raw,
            "bad.py": b"if :",
            "binary.py": b"x\x00y",
            "notes.txt": b"skip",
        },
    )
    write_files(tmp_path, {"app.py": "newer_only()\n"})
    git(tmp_path, "add", "app.py")
    git(tmp_path, "commit", "-m", "newer source")
    write_files(tmp_path, {"app.py": "dirty_only()\n"})
    graph, stages = graph_pipeline(tmp_path, revision)
    projection = graph.project_shared()
    source = graph.ingestion
    fid = revision.file_id_for("app.py")
    text = raw.decode("latin-1")
    assert source.revision == revision and source.source_texts[fid] == text
    assert source.stats == IngestionStats(3, 2, 1, 1, len(raw) + 4)
    assert len(text.encode("utf-8")) == len(raw) + 1
    assert source.stats.accepted_bytes != sum(
        len(t.encode("utf-8")) for t in source.source_texts.values()
    )
    assert source.stats == stages["source"].stats
    assert source.discovery_skips[0].path_bytes == b"notes.txt"
    assert source.content_skips[0].reason_code == "binary_content"
    observations = next(
        entry
        for entry in stages["parsed"].files
        if isinstance(entry, ObservationResult)
    )
    native = next(
        item
        for item in graph.inventory.node_inventory.associations.conditions
        if item.source_file.file_id == fid
    )
    call = next(
        record for record in graph.records if record.identity[0] is RelationKind.CALLS
    )
    evidence = build_call_evidence_v1(
        observations,
        source,
        call.association.dependency.resolution.occurrence,
        relationship=call,
    )
    assert evidence.source.text == "send()" and evidence.selector.text == "send"
    (condition,) = build_condition_evidence_v1(
        observations, source, native, policy=ConditionPolicy()
    )
    assert condition.ast_expression.text == "caf\u00e9"
    assert condition.header.text == "if (\r\n    caf\u00e9\r\n):"
    context = build_context_evidence_v1(
        observations, source, native, call.context, policy=ConditionPolicy()
    )
    assert context.execution_guards[0].branch.value == "if_true"
    status = build_inventory_status_v1(source, stages["parsed"])
    assert status.rejected_files[0].source_file_id == revision.file_id_for("bad.py")
    assert status.content_skips[0].reason_code == "binary_content"
    assert (
        graph.project_shared() == projection
        and graph.source_texts == stages["source"].source_texts
    )
