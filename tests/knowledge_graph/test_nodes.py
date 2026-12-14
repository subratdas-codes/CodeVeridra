"""Independent node inventory expectations; analyzed source is never executed."""

from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

import pytest

from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry
from src.knowledge_graph.condition_association import (
    SnapshotConditionAssociations,
    associate_dependency_conditions,
)
from src.knowledge_graph.conditions import FileConditions, extract_file_conditions
from src.knowledge_graph.nodes import build_graph_nodes
from src.parsing.dependency_resolution import (
    DependencyStatistics,
    DependencyTarget,
    ResolutionCounts,
    SnapshotDependencies,
    consolidate_dependency_resolutions,
)
from src.parsing.python_ast import (
    InputSizeExceeded,
    ObservationResult,
    SnapshotParsePolicy,
    TraversalLimitExceeded,
    parse_snapshot,
)
from src.parsing.symbols import SnapshotSymbols, extract_snapshot_symbols
from src.schemas.code import CodeSymbol, SymbolKind, symbol_id_for
from src.schemas.graph import NodeKind, Resolution, validate_node
from src.schemas.repository import CommitRef, SourceFile, SourceLocation
from tests.knowledge_graph.test_condition_association import assemble
from tests.parsing.test_dependency_resolution import inputs, snapshot


def prepare(entries, **kwargs):
    args = assemble(entries, **kwargs)
    return extract_snapshot_symbols(args[0]), associate_dependency_conditions(*args)


def changed_metadata(inventory, handoff, **changes):
    dependencies = replace(handoff.dependencies, **changes)
    return replace(inventory, **changes), replace(handoff, dependencies=dependencies)


def changed_dependency(handoff, index, record):
    records = list(handoff.dependencies.dependencies)
    associations = list(handoff.associations)
    records[index] = record
    associations[index] = replace(associations[index], dependency=record)
    return replace(
        handoff,
        dependencies=replace(handoff.dependencies, dependencies=tuple(records)),
        associations=tuple(associations),
    )


def changed_context(handoff, old, new):
    conditions = tuple(
        replace(file, sites=tuple(new if site is old else site for site in file.sites))
        for file in handoff.conditions
    )
    associations = tuple(
        replace(a, context=new) if a.context is old else a for a in handoff.associations
    )
    return replace(handoff, conditions=conditions, associations=associations)


def test_file_function_class_method_and_nested_nodes_reuse_exact_ids():
    args = prepare(
        [
            ("b.py", "def same(): pass"),
            (
                "a.py",
                "def same():\n def inner(): pass\nclass C:\n def method(self): pass",
            ),
        ]
    )
    result = build_graph_nodes(*args)
    assert [file.path for file in result.files.values()] == ["a.py", "b.py"]
    assert [s.qualified_name for s in result.symbols.values()] == [
        "same",
        "same.inner",
        "C",
        "C.method",
        "same",
    ]
    assert len(result.nodes) == 7
    assert [n.kind for n in result.nodes.values()] == [NodeKind.FILE] * 2 + [
        NodeKind.SYMBOL
    ] * 5
    assert set(result.nodes) == set(result.files) | set(result.symbols)
    assert {s.symbol_id for s in result.symbols.values()} == set(args[0].symbols)
    for node in result.nodes.values():
        file = validate_node(node, files=result.files, symbols=result.symbols)
        assert file.revision == result.revision == args[0].revision
    same = [s for s in result.symbols.values() if s.qualified_name == "same"]
    assert same[0].symbol_id != same[1].symbol_id


@pytest.mark.parametrize(
    "entries,expected_files",
    [([], 0), ([("empty.py", "")], 1), ([("plain.py", "x = 1")], 1)],
)
def test_empty_and_symbol_free_inventories(entries, expected_files):
    result = build_graph_nodes(*prepare(entries))
    assert len(result.files) == len(result.nodes) == expected_files
    assert not result.symbols
    assert all(node.kind is NodeKind.FILE for node in result.nodes.values())


def test_parser_rejected_admitted_file_has_file_node_status_and_no_symbols():
    inventory, handoff = prepare(
        [("app.py", "import broken"), ("broken.py", "def before(): pass\nif")]
    )
    result = build_graph_nodes(inventory, handoff)
    (rejection,) = result.rejected_files
    assert rejection.source_file.path == "broken.py"
    assert result.rejected_files is inventory.rejected_files
    assert len(result.nodes) == 2 and not result.symbols
    assert result.nodes[rejection.source_file.file_id].kind is NodeKind.FILE
    assert handoff.associations[0].dependency.state is Resolution.UNCERTAIN
    assert not result.unrepresented_targets  # Backing admitted rejected file exists.


def test_skips_are_retained_but_never_become_nodes():
    discovery = (SkippedEntry(b"link.py", "unsupported"),)
    content = (ContentSkip(PythonEntry("hidden.py", "100644", "b" * 40), "binary"),)
    inventory, handoff = prepare(
        [("app.py", "import hidden")], discovery=discovery, content=content
    )
    result = build_graph_nodes(inventory, handoff)
    assert [f.path for f in result.files.values()] == ["app.py"]
    assert len(result.nodes) == 1
    assert result.discovery_skips == discovery and result.content_skips == content
    assert len(result.unrepresented_targets) == 1
    assert (
        result.unrepresented_targets[0].target
        is handoff.associations[0].dependency.candidates[0]
    )


def test_external_missing_and_fileless_namespace_targets_do_not_fabricate_nodes():
    inventory, handoff = prepare(
        [
            ("app.py", "import external_missing\nimport implicit\nunknown()"),
            ("implicit/child.py", "def f(): pass"),
        ]
    )
    result = build_graph_nodes(inventory, handoff)
    assert [f.path for f in result.files.values()] == ["app.py", "implicit/child.py"]
    assert len(result.nodes) == 3
    (unmapped,) = result.unrepresented_targets
    assert unmapped.reason == "fileless_module_candidate"
    assert unmapped.target.module.source_file is None
    assert unmapped.target.module.module_name == "implicit"
    assert unmapped.occurrence_identity == handoff.associations[1].occurrence_identity
    assert result.associations is handoff
    assert handoff.associations[1].dependency.state is Resolution.UNCERTAIN
    assert handoff.associations[1].dependency.candidates[0] is unmapped.target


def test_association_handoff_and_unknown_guards_are_not_modified():
    inventory, handoff = prepare(
        [("app.py", "if enabled:\n def f(): later()\n value = lambda: unknown()")]
    )
    result = build_graph_nodes(inventory, handoff)
    assert result.associations is handoff
    ordinary, anonymous = handoff.associations
    assert ordinary.execution_guards == ()
    assert anonymous.execution_guards is None
    assert result.nodes[ordinary.source_owner_id].kind is NodeKind.SYMBOL
    assert anonymous.source_owner_id == inventory.successful_files[0].file_id
    assert all(
        a.dependency is b
        for a, b in zip(
            result.associations.associations, handoff.dependencies.dependencies
        )
    )


def test_order_mapping_immutability_and_input_preservation():
    inventory, handoff = prepare([("z.py", "def z(): pass"), ("a.py", "def a(): pass")])
    mutable_symbols = dict(inventory.symbols)
    inventory = replace(inventory, symbols=mutable_symbols)
    before = dict(mutable_symbols)
    result = build_graph_nodes(inventory, handoff)
    reversed_inventory = replace(
        inventory, symbols=dict(reversed(list(mutable_symbols.items())))
    )
    assert result == build_graph_nodes(reversed_inventory, handoff)
    assert mutable_symbols == before
    mutable_symbols.clear()
    assert len(result.symbols) == 2  # Output indexes own their copies.
    with pytest.raises(TypeError):
        result.nodes["invented"] = next(iter(result.nodes.values()))
    with pytest.raises(TypeError):
        result.files["invented"] = next(iter(result.files.values()))
    with pytest.raises(FrozenInstanceError):
        result.associations = None


def test_same_name_symbols_in_separate_revisions_have_distinct_existing_ids():
    def version(commit):
        original = snapshot([("app.py", "def same(): pass")])
        revision = CommitRef(repo_id=original.revision.repo_id, commit=commit)
        old = next(iter(original.files.values()))
        file = SourceFile(
            revision=revision,
            path=old.path,
            file_id=revision.file_id_for(old.path),
            line_count=old.line_count,
        )
        source = replace(
            original,
            revision=revision,
            files={file.file_id: file},
            source_texts={file.file_id: "def same(): pass"},
        )
        upstream = inputs(source)
        dependencies = consolidate_dependency_resolutions(*upstream)
        conditions = tuple(
            extract_file_conditions(e, source)
            for e in upstream[0].files
            if isinstance(e, ObservationResult)
        )
        associations = associate_dependency_conditions(
            upstream[0], source, upstream[4], dependencies, conditions
        )
        return build_graph_nodes(upstream[2], associations)

    one, two = version("a" * 40), version("b" * 40)
    assert next(iter(one.files)) != next(iter(two.files))
    assert next(iter(one.symbols)) != next(iter(two.symbols))
    assert (
        next(iter(one.symbols.values())).qualified_name
        == next(iter(two.symbols.values())).qualified_name
        == "same"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_success",
        "success_rejection_overlap",
        "duplicate_rejection",
        "skipped_admission",
        "duplicate_skip",
    ],
)
def test_duplicate_or_contradictory_file_inventories_fail(fault):
    inventory, handoff = prepare([("app.py", ""), ("broken.py", "if")])
    if fault == "duplicate_success":
        changes = {"successful_files": inventory.successful_files * 2}
    elif fault == "success_rejection_overlap":
        changes = {
            "successful_files": (
                *inventory.successful_files,
                inventory.rejected_files[0].source_file,
            )
        }
    elif fault == "duplicate_rejection":
        changes = {"rejected_files": inventory.rejected_files * 2}
    elif fault == "skipped_admission":
        changes = {"discovery_skips": (SkippedEntry(b"app.py", "unsupported"),)}
    else:
        changes = {"discovery_skips": (SkippedEntry(b"skip.py", "unsupported"),) * 2}
    with pytest.raises(ValueError):
        build_graph_nodes(*changed_metadata(inventory, handoff, **changes))


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_key",
        "duplicate_alias",
        "unknown_file",
        "rejected_owner",
        "bounds",
        "identity",
        "symbol_type",
    ],
)
def test_invalid_symbol_identity_ownership_and_bounds_fail(fault):
    inventory, handoff = prepare([("app.py", "def f(): pass"), ("broken.py", "if")])
    (symbol,) = inventory.symbols.values()
    records = dict(inventory.symbols)
    if fault == "wrong_key":
        records = {"wrong": symbol}
    elif fault == "duplicate_alias":
        records["wrong"] = symbol
    elif fault == "identity":
        records = {symbol.symbol_id: symbol.model_copy(update={"symbol_id": "0" * 32})}
    elif fault == "symbol_type":
        records = {symbol.symbol_id: None}
    else:
        location = symbol.location.model_copy(
            update={
                "file_id": "f" * 32
                if fault == "unknown_file"
                else inventory.rejected_files[0].source_file.file_id
                if fault == "rejected_owner"
                else symbol.location.file_id,
                "end_line": 99 if fault == "bounds" else 1,
            }
        )
        invalid = CodeSymbol(
            symbol_id=symbol_id_for(location, symbol.kind, symbol.qualified_name),
            qualified_name=symbol.qualified_name,
            kind=symbol.kind,
            location=location,
        )
        records = {invalid.symbol_id: invalid}
    with pytest.raises((ValueError, TypeError)):
        build_graph_nodes(replace(inventory, symbols=records), handoff)


def test_cross_revision_handoff_and_file_metadata_are_rejected():
    inventory, handoff = prepare([("app.py", "")])
    foreign = CommitRef(repo_id="other", commit="b" * 40)
    with pytest.raises(ValueError, match="revision"):
        build_graph_nodes(
            inventory,
            replace(
                handoff, dependencies=replace(handoff.dependencies, revision=foreign)
            ),
        )
    (old,) = inventory.successful_files
    file = SourceFile(
        revision=foreign,
        path=old.path,
        file_id=foreign.file_id_for(old.path),
        line_count=0,
    )
    with pytest.raises(ValueError, match="revision"):
        build_graph_nodes(
            *changed_metadata(inventory, handoff, successful_files=(file,))
        )


def test_file_symbol_id_collision_is_detected_before_node_index_overwrite(monkeypatch):
    # Inject a deterministic hash collision; both shared validators still run.
    identity = "1" * 32
    monkeypatch.setattr("src.schemas.repository.make_source_id", lambda *args: identity)
    monkeypatch.setattr("src.schemas.code.make_source_id", lambda *args: identity)
    revision = CommitRef(repo_id="collision", commit="a" * 40)
    file = SourceFile(revision=revision, path="app.py", file_id=identity, line_count=1)
    location = SourceLocation(file_id=identity, start_line=1, end_line=1)
    symbol = CodeSymbol(
        symbol_id=identity,
        qualified_name="f",
        kind=SymbolKind.FUNCTION,
        location=location,
    )
    inventory = SnapshotSymbols(
        revision, MappingProxyType({identity: symbol}), (file,), (), (), ()
    )
    counts = ResolutionCounts(0, 0, 0)
    dependencies = SnapshotDependencies(
        revision, (file,), (), (), (), (), DependencyStatistics(counts, counts)
    )
    handoff = SnapshotConditionAssociations(
        dependencies, (FileConditions(file, (), (), 1),), ()
    )
    with pytest.raises(ValueError, match="collision"):
        build_graph_nodes(inventory, handoff)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "record_copy",
        "context_missing",
        "owner_cross_file",
        "span",
    ],
)
def test_association_contradictions_are_rejected_atomically(fault):
    inventory, handoff = prepare(
        [("app.py", "def run(): unknown()"), ("other.py", "def foreign(): pass")]
    )
    (association,) = handoff.associations
    if fault == "missing":
        handoff = replace(handoff, associations=())
    elif fault == "duplicate":
        handoff = replace(handoff, associations=(association, association))
    elif fault == "record_copy":
        handoff = replace(
            handoff,
            associations=(
                replace(association, dependency=replace(association.dependency)),
            ),
        )
    elif fault == "context_missing":
        handoff = replace(
            handoff,
            associations=(replace(association, context=replace(association.context)),),
        )
    else:
        context = association.context
        if fault == "owner_cross_file":
            owner = next(
                s for s in inventory.symbols.values() if s.qualified_name == "foreign"
            )
            changed = replace(context, body_owner=owner)
        else:
            changed = replace(
                context, location=context.location.model_copy(update={"end_line": 2})
            )
        handoff = changed_context(handoff, context, changed)
    with pytest.raises(ValueError):
        build_graph_nodes(inventory, handoff)


def test_missing_extracted_target_symbol_is_an_inventory_error_not_a_new_node():
    inventory, handoff = prepare([("app.py", "def target(): pass\ntarget()")])
    with pytest.raises(ValueError, match="symbol absent"):
        build_graph_nodes(replace(inventory, symbols={}), handoff)


def test_module_target_cannot_supply_an_unadmitted_file_node():
    inventory, handoff = prepare([("app.py", "import pkg"), ("pkg.py", "")])
    foreign_inventory, _ = prepare([("foreign.py", "")])
    (foreign_file,) = foreign_inventory.successful_files
    record = handoff.dependencies.dependencies[0]
    target = DependencyTarget(
        module=replace(record.selected.module, source_file=foreign_file)
    )
    handoff = changed_dependency(handoff, 0, replace(record, selected=target))
    with pytest.raises(ValueError, match="Module target absent"):
        build_graph_nodes(inventory, handoff)


@pytest.mark.parametrize("position", [0, 1])
def test_invalid_top_level_types(position):
    args = list(prepare([]))
    args[position] = None
    with pytest.raises(TypeError):
        build_graph_nodes(*args)


@pytest.mark.parametrize(
    "fault",
    [
        "omission_mismatch",
        "mutable_files",
        "symbols_type",
        "rejection_type",
        "bad_rejection",
        "bad_skip",
    ],
)
def test_malformed_inventory_metadata(fault):
    inventory, handoff = prepare([("app.py", ""), ("broken.py", "if")])
    if fault == "omission_mismatch":
        inventory = replace(
            inventory, discovery_skips=(SkippedEntry(b"skip.py", "unsupported"),)
        )
    elif fault == "mutable_files":
        inventory = replace(
            inventory, successful_files=list(inventory.successful_files)
        )
    elif fault == "symbols_type":
        inventory = replace(inventory, symbols=[])
    else:
        if fault == "rejection_type":
            changes = {"rejected_files": (None,)}
        elif fault == "bad_rejection":
            changes = {
                "rejected_files": (
                    replace(inventory.rejected_files[0], reason="invalid"),
                )
            }
        else:
            changes = {"discovery_skips": (None,)}
        inventory, handoff = changed_metadata(inventory, handoff, **changes)
    with pytest.raises((TypeError, ValueError)):
        build_graph_nodes(inventory, handoff)


@pytest.mark.parametrize("rejection_kind", ["size", "traversal"])
def test_size_and_traversal_rejections_have_only_file_nodes(rejection_kind):
    source = snapshot([("app.py", "def f(): pass\nf()")])
    policy = (
        SnapshotParsePolicy(max_characters=0)
        if rejection_kind == "size"
        else SnapshotParsePolicy(max_nodes=1)
    )
    parsed = parse_snapshot(source, policy)
    inventory = extract_snapshot_symbols(parsed)
    zero = ResolutionCounts(0, 0, 0)
    dependencies = SnapshotDependencies(
        inventory.revision,
        (),
        (),
        inventory.rejected_files,
        inventory.discovery_skips,
        inventory.content_skips,
        DependencyStatistics(zero, zero),
    )
    handoff = SnapshotConditionAssociations(dependencies, (), ())
    result = build_graph_nodes(inventory, handoff)
    assert len(result.nodes) == 1 and not result.symbols
    assert next(iter(result.nodes.values())).kind is NodeKind.FILE
    assert isinstance(
        result.rejected_files[0].reason,
        InputSizeExceeded if rejection_kind == "size" else TraversalLimitExceeded,
    )


@pytest.mark.parametrize(
    "fault",
    [
        "state",
        "selected",
        "empty_candidates",
        "duplicate_candidates",
        "mutable_candidates",
    ],
)
def test_contradictory_dependency_state_and_targets_cannot_pass_through(fault):
    inventory, handoff = prepare([("app.py", "if flag:\n def maybe(): pass\nmaybe()")])
    (record,) = handoff.dependencies.dependencies
    assert record.state is Resolution.UNCERTAIN
    if fault == "state":
        changed = replace(record, state=Resolution.UNRESOLVED)
    elif fault == "selected":
        changed = replace(record, selected=record.candidates[0])
    elif fault == "empty_candidates":
        changed = replace(record, candidates=())
    elif fault == "duplicate_candidates":
        changed = replace(record, candidates=record.candidates * 2)
    else:
        changed = replace(record, candidates=list(record.candidates))
    handoff = changed_dependency(handoff, 0, changed)
    with pytest.raises((ValueError, TypeError)):
        build_graph_nodes(inventory, handoff)
