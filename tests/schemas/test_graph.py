import pytest
from pydantic import TypeAdapter, ValidationError

from src.schemas.code import CodeSymbol, ExecutionCondition, SymbolKind, symbol_id_for
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    NodeKind,
    validate_node,
    validate_relationship,
)
from src.schemas.repository import CommitRef, SourceFile, SourceLocation


def build_file(path="main.py", repo="demo", commit="1" * 40):
    revision = CommitRef(repo_id=repo, commit=commit)
    return SourceFile(
        file_id=revision.file_id_for(path), revision=revision, path=path, line_count=10
    )


def span(file, line):
    return SourceLocation(file_id=file.file_id, start_line=line, end_line=line)


def build_symbol(file, name="run", line=1, end_line=None):
    location = SourceLocation(
        file_id=file.file_id,
        start_line=line,
        end_line=line if end_line is None else end_line,
    )
    return CodeSymbol(
        symbol_id=symbol_id_for(location, SymbolKind.FUNCTION, name),
        qualified_name=name,
        kind="function",
        location=location,
    )


def indexes(files, symbols):
    nodes = [GraphNode(node_id=file.file_id, kind="file") for file in files]
    nodes.extend(
        GraphNode(node_id=symbol.symbol_id, kind="symbol") for symbol in symbols
    )
    return {
        "nodes": {node.node_id: node for node in nodes},
        "files": {file.file_id: file for file in files},
        "symbols": {symbol.symbol_id: symbol for symbol in symbols},
    }


def call(file, **fields):
    data = {
        "source_id": file.file_id,
        "kind": "calls",
        "site": span(file, 4),
        "target_text": "run",
        "resolution": "unresolved",
    }
    return GraphRelationship(**{**data, **fields})


@pytest.mark.parametrize(
    ("resolution", "target", "candidates"),
    [
        ("resolved", None, []),
        ("resolved", "1" * 32, ["2" * 32]),
        ("unresolved", "1" * 32, []),
        ("unresolved", None, ["2" * 32]),
        ("uncertain", None, []),
        ("uncertain", "1" * 32, ["2" * 32]),
        ("uncertain", None, ["2" * 32, "2" * 32]),
    ],
)
def test_invalid_resolution(resolution, target, candidates):
    with pytest.raises(ValidationError):
        call(
            build_file(),
            resolution=resolution,
            target_id=target,
            candidate_ids=candidates,
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "runs"},
        {"resolution": "maybe"},
        {"target_text": "\t"},
        {"unexpected": 1},
        {"source_id": "bad"},
        {"resolution": "uncertain", "candidate_ids": ["bad"]},
    ],
)
def test_invalid_relationship_fields(fields):
    with pytest.raises(ValidationError):
        call(build_file(), **fields)


def test_node_and_all_resolution_states_round_trip():
    file = build_file()
    run, other = build_symbol(file), build_symbol(file, "other", 2)
    records = indexes([file], [run, other])
    for node in records["nodes"].values():
        assert GraphNode.model_validate_json(node.model_dump_json()) == node
    for fields in [
        {},
        {"resolution": "resolved", "target_id": run.symbol_id},
        {"resolution": "uncertain", "candidate_ids": [run.symbol_id]},
        {"resolution": "uncertain", "candidate_ids": [other.symbol_id, run.symbol_id]},
    ]:
        edge = call(file, **fields)
        assert GraphRelationship.model_validate_json(edge.model_dump_json()) == edge
        validate_relationship(edge, **records)


@pytest.mark.parametrize(
    "fields", [{"kind": "class"}, {"unexpected": 1}, {"node_id": "bad"}]
)
def test_invalid_node_fields(fields):
    data = {"kind": "file", "node_id": "a" * 32}
    with pytest.raises(ValidationError):
        GraphNode(**{**data, **fields})


def test_nested_else_conditions_and_repeated_occurrences():
    file = build_file()
    symbol = build_symbol(file)
    guards = [
        ExecutionCondition(
            expression="ready", branch="if_true", location=span(file, 2)
        ),
        ExecutionCondition(
            expression="skip", branch="if_false", location=span(file, 3)
        ),
    ]
    fields = {
        "resolution": "resolved",
        "target_id": symbol.symbol_id,
        "conditions": guards,
    }
    # Models for run(); run() on line 4 have the same fields but occupy separate list entries.
    occurrences = [
        call(file, **fields),
        call(file, **fields),
        call(file, site=span(file, 5), **fields),
    ]
    adapter = TypeAdapter(list[GraphRelationship])
    restored = adapter.validate_json(adapter.dump_json(occurrences))
    assert [edge.site.start_line for edge in restored] == [4, 4, 5]
    assert restored[0] == restored[1]
    for edge in restored:
        assert edge.conditions == guards
        validate_relationship(edge, **indexes([file], [symbol]))


def test_list_defaults_are_empty_and_independent():
    file = build_file()
    first, second = call(file), call(file)
    assert second.candidate_ids == second.conditions == []
    assert first.candidate_ids is not second.candidate_ids
    assert first.conditions is not second.conditions
    first.candidate_ids.append("a" * 32)
    with pytest.raises(ValidationError, match="candidate_ids"):
        validate_relationship(first, **indexes([file], []))


@pytest.mark.parametrize("role", ["source", "target", "candidate"])
def test_unknown_node(role):
    file = build_file()
    unknown = "a" * 32
    fields = {
        "source": {"source_id": unknown},
        "target": {"resolution": "resolved", "target_id": unknown},
        "candidate": {"resolution": "uncertain", "candidate_ids": [unknown]},
    }[role]
    with pytest.raises(ValueError, match="missing or misindexed graph node"):
        validate_relationship(call(file, **fields), **indexes([file], []))


@pytest.mark.parametrize("kind", list(NodeKind))
def test_wrong_backing_kind(kind):
    file = build_file()
    symbol = build_symbol(file)
    wrong_id = file.file_id if kind == NodeKind.SYMBOL else symbol.symbol_id
    with pytest.raises(ValueError, match="matching"):
        validate_node(
            GraphNode(node_id=wrong_id, kind=kind),
            files={file.file_id: file},
            symbols={symbol.symbol_id: symbol},
        )


@pytest.mark.parametrize("role", ["selected", "candidate"])
@pytest.mark.parametrize("kind", ["defines", "calls"])
def test_invalid_endpoint_kind(kind, role):
    file = build_file()
    fields = (
        {"resolution": "resolved", "target_id": file.file_id}
        if role == "selected"
        else {"resolution": "uncertain", "candidate_ids": [file.file_id]}
    )
    with pytest.raises(ValueError, match="symbol target"):
        validate_relationship(call(file, kind=kind, **fields), **indexes([file], []))


@pytest.mark.parametrize(("repo", "commit"), [("other", "1" * 40), ("demo", "2" * 40)])
@pytest.mark.parametrize("role", ["selected", "candidate"])
def test_cross_snapshot(repo, commit, role):
    file, other = build_file(), build_file(repo=repo, commit=commit)
    fields = (
        {"resolution": "resolved", "target_id": other.file_id}
        if role == "selected"
        else {"resolution": "uncertain", "candidate_ids": [other.file_id]}
    )
    with pytest.raises(ValueError, match="snapshots"):
        validate_relationship(
            call(file, kind="imports", **fields), **indexes([file, other], [])
        )


def test_valid_endpoints_with_file_and_symbol_scopes():
    file, other = build_file(), build_file("other.py")
    symbol, nested, imported = (
        build_symbol(file, end_line=5),
        build_symbol(file, "run.inner", 2),
        build_symbol(other),
    )
    records = indexes([file, other], [symbol, nested, imported])
    for source in (file.file_id, symbol.symbol_id):
        for kind, target in [
            ("imports", other.file_id),
            ("imports", imported.symbol_id),
            ("calls", imported.symbol_id),
        ]:
            validate_relationship(
                call(
                    file,
                    source_id=source,
                    kind=kind,
                    resolution="resolved",
                    site=span(file, 1),
                    target_id=target,
                ),
                **records,
            )
    for source_id, defined in ((file.file_id, symbol), (symbol.symbol_id, nested)):
        validate_relationship(
            call(
                file,
                source_id=source_id,
                kind="defines",
                resolution="resolved",
                site=defined.location,
                target_id=defined.symbol_id,
            ),
            **records,
        )
    with pytest.raises(ValueError, match="defining file"):
        validate_relationship(
            call(
                file,
                kind="defines",
                resolution="resolved",
                target_id=imported.symbol_id,
            ),
            **records,
        )


@pytest.mark.parametrize("role", ["site", "condition"])
@pytest.mark.parametrize("unrelated", [False, True])
def test_occurrence_and_guard_locations(role, unrelated):
    file, other = build_file(), build_file("other.py")
    location = span(other, 1) if unrelated else span(file, 11)
    fields = (
        {"site": location}
        if role == "site"
        else {
            "conditions": [
                ExecutionCondition(
                    expression="ready", branch="if_true", location=location
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="different file_id|line_count"):
        validate_relationship(call(file, **fields), **indexes([file, other], []))


def test_validates_backing_symbol_location():
    file = build_file()
    symbol = build_symbol(file, line=11)
    with pytest.raises(ValueError, match="line_count"):
        validate_relationship(
            call(file, resolution="resolved", target_id=symbol.symbol_id),
            **indexes([file], [symbol]),
        )
