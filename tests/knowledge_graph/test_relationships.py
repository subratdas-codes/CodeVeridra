"""Faithful relationships and explicit nonrepresentability, without execution."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import extract_file_conditions
from src.knowledge_graph.nodes import build_graph_nodes
from src.knowledge_graph.relationships import (
    NonrepresentableRelationship,
    RepresentedRelationship,
    build_graph_relationships,
)
from src.parsing.call_resolution import resolve_calls
from src.parsing.calls import extract_snapshot_calls
from src.parsing.dependency_resolution import consolidate_dependency_resolutions
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    ModuleIndexPolicy,
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import ObservationResult, parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.graph import (
    GraphNode,
    NodeKind,
    RelationKind,
    Resolution,
    validate_relationship,
)
from src.schemas.repository import CommitRef
from tests.knowledge_graph.test_nodes import changed_context, changed_dependency
from tests.parsing.test_dependency_resolution import snapshot


def prepare(entries, *, roots=("",), discovery=(), content=()):
    source = snapshot(entries, discovery=discovery, content=content)
    parsed = parse_snapshot(source)
    symbols = extract_snapshot_symbols(parsed)
    calls = extract_snapshot_calls(parsed)
    imports = extract_snapshot_imports(parsed)
    index = build_module_index(imports, symbols, ModuleIndexPolicy(roots))
    imported = resolve_imports(imports, index)
    called = resolve_calls(parsed, calls, symbols, imports, index)
    dependencies = consolidate_dependency_resolutions(
        parsed, calls, symbols, imports, index, imported, called
    )
    conditions = tuple(
        extract_file_conditions(e, source)
        for e in parsed.files
        if isinstance(e, ObservationResult)
    )
    handoff = associate_dependency_conditions(
        parsed, source, index, dependencies, conditions
    )
    return build_graph_nodes(symbols, handoff), source


def pairs(conditions):
    return [(c.expression, c.branch.value) for c in conditions]


def dependencies(result):
    return [r for r in result.records if r.association is not None]


def test_defines_imports_calls_and_resolved_singleton_conversion():
    nodes, source = prepare(
        [("app.py", "from pkg import send\nsend()"), ("pkg.py", "def send(): pass")]
    )
    result = build_graph_relationships(nodes, source)
    assert [r.value.kind for r in result.records] == [
        RelationKind.DEFINES,
        RelationKind.IMPORTS,
        RelationKind.CALLS,
    ]
    (symbol,) = nodes.symbols.values()
    assert result.records[0].value.source_id == symbol.location.file_id
    assert result.records[0].value.target_id == symbol.symbol_id
    assert result.records[0].value.site == symbol.location
    assert [r.value.target_text for r in dependencies(result)] == [
        "from pkg import send",
        "send()",
    ]
    original = nodes.associations.dependencies.dependencies[0].resolution.member
    assert original.selected is not None and len(original.candidates) == 1
    for record in result.represented:
        assert record.value.resolution is Resolution.RESOLVED
        assert record.value.target_id == symbol.symbol_id
        assert record.value.candidate_ids == ()
        shared = record.value.to_shared()
        assert shared.candidate_ids == []
        validate_relationship(
            shared, nodes=nodes.nodes, files=nodes.files, symbols=nodes.symbols
        )
    assert result.node_inventory is nodes
    for record, original in zip(dependencies(result), nodes.associations.associations):
        assert record.association is original


def test_nested_definition_time_guards_follow_file_to_symbol_contract():
    nodes, source = prepare(
        [
            (
                "app.py",
                "if enabled:\n class C:\n  if ready:\n   def method(self):\n    if local:\n     def inner(): pass",
            )
        ]
    )
    result = build_graph_relationships(nodes, source)
    assert [r.definition.qualified_name for r in result.records] == [
        "C",
        "C.method",
        "C.method.inner",
    ]
    assert [pairs(r.value.conditions) for r in result.records] == [
        [("enabled", "if_true")],
        [("enabled", "if_true"), ("ready", "if_true")],
        [("local", "if_true")],
    ]
    assert all(
        r.value.source_id == source.revision.file_id_for("app.py")
        for r in result.records
    )
    assert len(result.records[-1].context.lexical_guards) == 3


def test_uncertain_call_keeps_all_symbol_candidates_without_selection():
    nodes, source = prepare(
        [("app.py", "if flag:\n def work(): pass\nelse:\n def work(): pass\nwork()")]
    )
    result = build_graph_relationships(nodes, source)
    (call,) = dependencies(result)
    assert call.value.resolution is Resolution.UNCERTAIN
    assert call.value.target_id is None
    assert set(call.value.candidate_ids) == set(nodes.symbols)
    assert len(call.value.candidate_ids) == 2
    assert [pairs(r.value.conditions) for r in result.records[:2]] == [
        [("flag", "if_true")],
        [("flag", "if_false")],
    ]


def test_parallel_same_line_calls_and_import_aliases_remain_distinct():
    nodes, source = prepare(
        [
            ("app.py", "def f(): pass\nif a: import x, y; f(); f()"),
            ("x.py", ""),
            ("y.py", ""),
        ]
    )
    result = build_graph_relationships(nodes, source)
    imported = [r for r in dependencies(result) if r.value.kind is RelationKind.IMPORTS]
    called = [r for r in dependencies(result) if r.value.kind is RelationKind.CALLS]
    assert len(imported) == len(called) == 2
    assert (
        imported[0].value.target_text == imported[1].value.target_text == "import x, y"
    )
    assert called[0].value == called[1].value
    assert called[0].identity != called[1].identity
    assert [r.identity[2] for r in called] == [0, 1]
    assert len({r.identity for r in result.records}) == 5


def test_test_expression_calls_elif_false_guards_and_full_accounting():
    nodes, source = prepare(
        [("app.py", "if a(): first()\nelif b(): second()\nelse: third()")]
    )
    result = build_graph_relationships(nodes, source)
    assert [pairs(r.value.conditions) for r in result.records] == [
        [],
        [("a()", "if_true")],
        [("a()", "if_false")],
        [("a()", "if_false"), ("b()", "if_true")],
        [("a()", "if_false"), ("b()", "if_false")],
    ]
    assert (
        len(dependencies(result))
        == len(nodes.associations.dependencies.dependencies)
        == 5
    )
    assert all(r.value.resolution is Resolution.UNRESOLVED for r in result.records)
    assert all(
        r.value.target_id is None and r.value.candidate_ids == ()
        for r in result.records
    )
    assert [r.value.target_text for r in result.records] == [
        "a()",
        "first()",
        "b()",
        "second()",
        "third()",
    ]
    assert all(r.association.dependency.resolution.reason for r in result.records)


def test_definition_headers_and_function_body_execution_are_separate():
    nodes, source = prepare(
        [
            (
                "app.py",
                "if enabled:\n @decorate()\n def run(value=prepare()):\n  if local: charge()",
            )
        ]
    )
    result = build_graph_relationships(nodes, source)
    calls = {r.value.target_text: r for r in dependencies(result)}
    for text in ("decorate()", "prepare()"):
        assert pairs(calls[text].value.conditions) == [("enabled", "if_true")]
        assert calls[text].value.source_id == source.revision.file_id_for("app.py")
    assert pairs(calls["charge()"].value.conditions) == [("local", "if_true")]
    assert len(calls["charge()"].context.lexical_guards) == 2
    assert (
        calls["charge()"].value.source_id
        == calls["charge()"].context.body_owner.symbol_id
    )


def test_class_body_dependency_endpoints_use_existing_class_symbol():
    nodes, source = prepare(
        [("app.py", "def f(): pass\nclass C:\n import pkg\n f()"), ("pkg.py", "")]
    )
    result = build_graph_relationships(nodes, source)
    cls = next(s for s in nodes.symbols.values() if s.qualified_name == "C")
    assert all(r.value.source_id == cls.symbol_id for r in dependencies(result))
    imported, called = dependencies(result)
    assert nodes.nodes[imported.value.target_id].kind is NodeKind.FILE
    assert nodes.nodes[called.value.target_id].kind is NodeKind.SYMBOL


def test_unknown_guards_have_no_shared_edge_and_known_empty_remains_known():
    nodes, source = prepare(
        [("app.py", "ordinary()\nif outer:\n value = lambda: unknown()")]
    )
    result = build_graph_relationships(nodes, source)
    known, unknown = result.records
    assert isinstance(known, RepresentedRelationship) and known.value.conditions == ()
    assert isinstance(unknown, NonrepresentableRelationship)
    assert unknown.context.execution_guards is None
    assert unknown.reasons == ("unknown_execution_guards",)
    assert unknown.association is nodes.associations.associations[1]
    assert unknown.resolution is unknown.association.dependency.state
    assert not hasattr(unknown, "value")
    assert len(result.represented) == len(result.nonrepresentable) == 1


@pytest.mark.parametrize("mixed", [False, True])
def test_entirely_fileless_and_mixed_targets_never_get_lossy_edges(mixed):
    entries = [("app.py", "import pkg"), ("two/pkg/leaf.py", "")]
    if mixed:
        entries.append(("one/pkg.py", ""))
    nodes, source = prepare(entries, roots=("one", "two"))
    result = build_graph_relationships(nodes, source)
    (record,) = dependencies(result)
    assert isinstance(record, NonrepresentableRelationship)
    assert record.resolution is Resolution.UNCERTAIN
    assert record.representable_target_id is None
    assert len(record.unrepresented_targets) == 1
    assert record.reasons == ("fileless_targets",)
    assert len(record.representable_candidate_ids) == int(mixed)
    assert record.association.dependency.candidates[-1] in record.unrepresented_targets
    assert len(record.association.dependency.candidates) == 1 + int(mixed)
    assert result.represented == ()


def test_distinct_root_candidates_collapsing_to_one_node_are_explicit():
    nodes, source = prepare(
        [
            ("src/__init__.py", ""),
            ("src/pkg/__init__.py", ""),
            ("src/pkg/app.py", "from . import child"),
            ("src/pkg/child.py", ""),
        ],
        roots=("", "src"),
    )
    result = build_graph_relationships(nodes, source)
    (record,) = dependencies(result)
    assert isinstance(record, NonrepresentableRelationship)
    assert record.reasons == ("distinct_targets_share_node",)
    assert record.resolution is Resolution.UNCERTAIN
    assert len(record.association.dependency.candidates) == 2
    assert record.representable_candidate_ids == (
        source.revision.file_id_for("src/pkg/child.py"),
    )
    assert record.unrepresented_targets == ()


def test_unicode_and_multiline_condition_and_occurrence_text_are_exact():
    text = "def \u212aall(): pass\nif (a\r\n    and café):\r \u212aall()\nelse:\n \u212aall()"
    nodes, source = prepare([("app.py", text)])
    result = build_graph_relationships(nodes, source)
    one, two = dependencies(result)
    assert one.value.target_text == two.value.target_text == "\u212aall()"
    assert pairs(one.value.conditions) == [("a\r\n    and café", "if_true")]
    assert pairs(two.value.conditions) == [("a\r\n    and café", "if_false")]
    assert (one.value.site.start_line, two.value.site.start_line) == (4, 6)
    assert one.value.conditions[0].location.start_line == 2
    assert one.value.conditions[0].location.end_line == 3


def test_rejected_and_skipped_files_create_no_definitions_or_extra_occurrences():
    discovery = (SkippedEntry(b"link.py", "unsupported"),)
    content = (ContentSkip(PythonEntry("hidden.py", "100644", "b" * 40), "binary"),)
    nodes, source = prepare(
        [
            ("app.py", "import broken\nimport hidden"),
            ("broken.py", "def lost(): pass\nif"),
        ],
        discovery=discovery,
        content=content,
    )
    result = build_graph_relationships(nodes, source)
    assert len(result.records) == 2 and all(
        r.definition is None for r in result.records
    )
    assert len(result.represented) == len(result.nonrepresentable) == 1
    assert result.node_inventory.rejected_files == nodes.rejected_files
    assert result.node_inventory.discovery_skips == discovery
    assert result.node_inventory.content_skips == content


@pytest.mark.parametrize("entries", [[], [("empty.py", "")], [("plain.py", "x=1")]])
def test_empty_relationship_inventories(entries):
    nodes, source = prepare(entries)
    result = build_graph_relationships(nodes, source)
    assert result.records == ()


def test_immutable_output_fresh_shared_lists_determinism_and_inputs_preserved():
    nodes, source = prepare(
        [("app.py", "if flag:\n def f(): pass\nelse:\n def f(): pass\nif gate: f()")]
    )
    before = dict(source.files), dict(source.source_texts)
    result = build_graph_relationships(nodes, source)
    assert result == build_graph_relationships(nodes, source)
    reordered = replace(
        nodes,
        symbols=dict(reversed(list(nodes.symbols.items()))),
        nodes=dict(reversed(list(nodes.nodes.items()))),
    )
    assert result.records == build_graph_relationships(reordered, source).records
    (call,) = dependencies(result)
    shared = call.value.to_shared()
    shared.conditions.clear()
    shared.candidate_ids.clear()
    assert len(call.value.conditions) == 1 and len(call.value.candidate_ids) == 2
    assert len(call.value.to_shared().candidate_ids) == 2
    assert (source.files, source.source_texts) == before
    with pytest.raises(FrozenInstanceError):
        call.value.target_id = "invented"
    with pytest.raises(FrozenInstanceError):
        result.records = ()


@pytest.mark.parametrize("fault", ["missing", "kind", "extra", "revision", "unmapped"])
def test_invalid_node_inventories_are_rejected(fault):
    nodes, source = prepare([("app.py", "def f(): pass\nf()")])
    mapping = dict(nodes.nodes)
    (symbol,) = nodes.symbols
    if fault == "missing":
        del mapping[symbol]
        nodes = replace(nodes, nodes=mapping)
    elif fault == "kind":
        mapping[symbol] = GraphNode(node_id=symbol, kind=NodeKind.FILE)
        nodes = replace(nodes, nodes=mapping)
    elif fault == "extra":
        mapping["0" * 32] = GraphNode(node_id="0" * 32, kind=NodeKind.FILE)
        nodes = replace(nodes, nodes=mapping)
    elif fault == "revision":
        nodes = replace(nodes, revision=CommitRef(repo_id="other", commit="b" * 40))
    else:
        nodes = replace(nodes, unrepresented_targets=(None,))
    with pytest.raises(ValueError):
        build_graph_relationships(nodes, source)


@pytest.mark.parametrize(
    "fault", ["revision", "files", "text_keys", "text", "line_count", "mapping"]
)
def test_incompatible_pinned_source_is_rejected(fault):
    nodes, source = prepare([("app.py", "unknown()")])
    (key,) = source.files
    if fault == "revision":
        source = replace(source, revision=CommitRef(repo_id="other", commit="b" * 40))
    elif fault == "files":
        source = replace(source, files={})
    elif fault == "text_keys":
        source = replace(source, source_texts={})
    elif fault == "text":
        source = replace(source, source_texts={key: b"bytes"})
    elif fault == "line_count":
        source = replace(source, source_texts={key: "two\nlines"})
    else:
        source = replace(source, files=[])
    with pytest.raises((ValueError, TypeError)):
        build_graph_relationships(nodes, source)


@pytest.mark.parametrize("fault", ["expression", "ownership", "polarity", "duplicate"])
def test_bad_condition_evidence_fails_atomically(fault):
    nodes, source = prepare([("app.py", "if ready: call()"), ("other.py", "")])
    file = nodes.associations.conditions[0]
    (occurrence,) = file.conditions
    if fault == "expression":
        yes = occurrence.if_true.model_copy(update={"expression": "invented"})
        no = occurrence.if_false.model_copy(update={"expression": "invented"})
        replacement = replace(occurrence, if_true=yes, if_false=no)
    elif fault == "ownership":
        location = occurrence.if_true.location.model_copy(
            update={"file_id": source.revision.file_id_for("other.py")}
        )
        replacement = replace(
            occurrence,
            if_true=occurrence.if_true.model_copy(update={"location": location}),
            if_false=occurrence.if_false.model_copy(update={"location": location}),
        )
    elif fault == "polarity":
        replacement = replace(occurrence, if_false=occurrence.if_true)
    else:
        replacement = occurrence
    modified = replace(
        file,
        conditions=(replacement, replacement)
        if fault == "duplicate"
        else (replacement,),
    )
    handoff = replace(
        nodes.associations, conditions=(modified, *nodes.associations.conditions[1:])
    )
    with pytest.raises(ValueError):
        build_graph_relationships(replace(nodes, associations=handoff), source)


@pytest.mark.parametrize("fault", ["columns", "order", "owner"])
def test_context_contradictions_are_rejected(fault):
    nodes, source = prepare([("app.py", "def other(): pass\nif a:\n if b: call()")])
    old = nodes.associations.associations[0].context
    if fault == "columns":
        new = replace(old, start_column=0)
    elif fault == "order":
        new = replace(old, execution_guards=tuple(reversed(old.execution_guards)))
    else:
        owner = next(iter(nodes.symbols.values()))
        new = replace(old, body_owner=owner)
    handoff = changed_context(nodes.associations, old, new)
    with pytest.raises(ValueError):
        build_graph_relationships(replace(nodes, associations=handoff), source)


def test_existing_but_wrong_selected_symbol_does_not_replace_original_target():
    nodes, source = prepare([("app.py", "def f(): pass\ndef g(): pass\nf()")])
    original = nodes.associations.dependencies.dependencies[0]
    target = next(s for s in nodes.symbols.values() if s.qualified_name == "g")
    from src.parsing.dependency_resolution import DependencyTarget

    changed = replace(original, selected=DependencyTarget(symbol_id=target.symbol_id))
    handoff = changed_dependency(nodes.associations, 0, changed)
    with pytest.raises(ValueError, match="contradict"):
        build_graph_relationships(replace(nodes, associations=handoff), source)


@pytest.mark.parametrize("fault", ["missing", "extra", "ambiguous"])
def test_definition_context_coverage_is_exact(fault):
    nodes, source = prepare([("app.py", "def f(): pass")])
    (file,) = nodes.associations.conditions
    definition = next(s for s in file.sites if s.node_kind == "FunctionDef")
    if fault == "missing":
        file = replace(file, sites=tuple(s for s in file.sites if s is not definition))
    elif fault == "extra":
        nodes = replace(
            nodes,
            symbols={},
            nodes={k: v for k, v in nodes.nodes.items() if v.kind is NodeKind.FILE},
        )
    else:
        file = replace(file, sites=(*file.sites, replace(definition, node_ordinal=999)))
    handoff = replace(nodes.associations, conditions=(file,))
    with pytest.raises(ValueError):
        build_graph_relationships(replace(nodes, associations=handoff), source)


@pytest.mark.parametrize("position", [0, 1])
def test_wrong_input_types(position):
    args = list(prepare([]))
    args[position] = None
    with pytest.raises(TypeError):
        build_graph_relationships(*args)


def test_uncertain_import_retains_all_symbol_candidates_in_original_order():
    nodes, source = prepare(
        [
            ("app.py", "from pkg import f"),
            ("pkg.py", "if flag:\n def f(): pass\nelse:\n def f(): pass"),
        ]
    )
    result = build_graph_relationships(nodes, source)
    (imported,) = dependencies(result)
    assert imported.value.resolution is Resolution.UNCERTAIN
    assert imported.value.target_id is None
    assert imported.value.candidate_ids == tuple(
        t.symbol_id for t in imported.association.dependency.candidates
    )
    assert len(imported.value.candidate_ids) == 2


def test_existing_but_wrong_import_target_is_rejected():
    nodes, source = prepare(
        [("app.py", "import pkg"), ("pkg.py", ""), ("other.py", "")]
    )
    record = nodes.associations.dependencies.dependencies[0]
    foreign = next(f for f in nodes.files.values() if f.path == "other.py")
    from src.parsing.dependency_resolution import DependencyTarget

    replacement = DependencyTarget(
        module=replace(
            record.selected.module,
            path="other.py",
            module_name="other",
            source_file=foreign,
        )
    )
    handoff = changed_dependency(
        nodes.associations, 0, replace(record, selected=replacement)
    )
    with pytest.raises(ValueError, match="contradict"):
        build_graph_relationships(replace(nodes, associations=handoff), source)


def test_condition_byte_column_must_not_split_unicode():
    nodes, source = prepare([("app.py", "if café: call()")])
    (file,) = nodes.associations.conditions
    (occurrence,) = file.conditions
    changed = replace(file, conditions=(replace(occurrence, end_column=7),))
    handoff = replace(nodes.associations, conditions=(changed,))
    with pytest.raises(ValueError, match="UTF-8"):
        build_graph_relationships(replace(nodes, associations=handoff), source)


def test_multiline_call_target_text_preserves_original_newlines():
    nodes, source = prepare([("app.py", "def send(value): pass\nsend(\r\n 'é',\r)")])
    (call,) = dependencies(build_graph_relationships(nodes, source))
    assert call.value.target_text == "send(\r\n 'é',\r)"
    assert (call.value.site.start_line, call.value.site.end_line) == (2, 4)
    assert call.value.resolution is Resolution.RESOLVED


def test_unknown_definition_context_is_not_projected_as_empty_guards():
    nodes, source = prepare([("app.py", "def f(): pass")])
    (file,) = nodes.associations.conditions
    definition = next(s for s in file.sites if s.node_kind == "FunctionDef")
    file = replace(
        file,
        sites=tuple(
            replace(s, execution_guards=None) if s is definition else s
            for s in file.sites
        ),
    )
    handoff = replace(nodes.associations, conditions=(file,))
    result = build_graph_relationships(replace(nodes, associations=handoff), source)
    (record,) = result.records
    assert isinstance(record, NonrepresentableRelationship)
    assert record.kind is RelationKind.DEFINES and record.definition is not None
    assert record.context.execution_guards is None
    assert record.reasons == ("unknown_execution_guards",)
    assert result.represented == ()


def test_unknown_lexical_guards_are_malformed_not_execution_uncertainty():
    nodes, source = prepare([("app.py", "call()")])
    old = nodes.associations.associations[0].context
    handoff = changed_context(
        nodes.associations, old, replace(old, lexical_guards=None)
    )
    with pytest.raises(TypeError, match="Lexical"):
        build_graph_relationships(replace(nodes, associations=handoff), source)
