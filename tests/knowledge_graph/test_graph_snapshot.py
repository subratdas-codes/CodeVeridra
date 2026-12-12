"""Complete immutable snapshots and explicitly incomplete graph projections."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.knowledge_graph.graph_snapshot import build_graph_snapshot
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
