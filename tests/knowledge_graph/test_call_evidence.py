"""Exact pinned call evidence, structural AST values and native occurrence joins."""

import ast
import json
import struct
from dataclasses import FrozenInstanceError, replace

import pytest

from src.knowledge_graph.call_evidence import (
    build_call_evidence_v1,
    encode_structural_ast_v1,
    extract_source_fragment_v1,
)
from src.knowledge_graph.consumer_contract import (
    ASTNodeV1,
    ByteSpanV1,
    FrozenMap,
    RevisionV1,
    SourceFragmentV1,
    validate_relationship_identity_v1,
)
from src.knowledge_graph.consumer_serialization import (
    canonical_value_bytes,
    decode_atom_v1,
    encode_atom_v1,
)
from src.knowledge_graph.relationships import build_graph_relationships
from src.parsing.calls import CallTargetKind
from src.parsing.python_ast import ObservationResult, parse_snapshot
from src.schemas.graph import RelationKind, Resolution
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.integration.test_graph_pipeline import graph_pipeline
from tests.knowledge_graph.test_relationships import prepare
from tests.parsing.test_dependency_resolution import snapshot

TEXT = (
    "def send(value=None): pass\r\n"
    "def factory(): return send\n"
    "def run(arg=send()):\r\n"
    "    send(); send()\n"
    "    obj.send('é', key=2)\r\n"
    "    factory()()\n"
    "    registry[0](b'\\xff')\r\n"
    "    (send)(\n"
    "        1,\r\n"
    "    )\n"
    "    café = 1; Kelvin('é')\r\n"
    "value = lambda: send()"
)


@pytest.fixture(scope="module")
def calls():
    nodes, source = prepare([("App.py", TEXT)])
    inventory = build_graph_relationships(nodes, source)
    (result,) = parse_snapshot(source).files
    records = tuple(r for r in inventory.records if r.association is not None)
    evidence = tuple(
        build_call_evidence_v1(
            result,
            source,
            r.association.dependency.resolution.occurrence,
            relationship=r,
        )
        for r in records
    )
    return result, source, records, evidence


def test_original_p1_selector_is_separate_from_exact_call_and_native_projection(calls):
    _, _, records, evidence = calls
    first = evidence[0]
    assert first.source.text == "send()" and first.callee.text == "send"
    assert first.selector.text == "send" and first.selector.target_parts == ("send",)
    assert first.identity == records[0].identity
    assert records[0].value.target_text == "send()"
    assert records[0].value.to_shared().target_text == "send()"
    assert records[0].value.resolution is Resolution.RESOLVED
    assert records[0].context.lexical_owner.qualified_name == "run"
    assert records[0].context.body_owner is None
    assert records[1].context.body_owner.qualified_name == "run"


def test_same_line_nested_qualified_complex_and_parenthesized_calls(calls):
    _, _, records, values = calls
    assert len(values) == 10
    assert [v.identity[2] for v in values] == list(range(10))
    a, b = values[1:3]
    assert a.selector == b.selector and a.identity != b.identity
    assert (a.source.span.start_line, b.source.span.start_line) == (4, 4)
    assert (a.source.span.start_byte_column, b.source.span.start_byte_column) == (4, 12)
    assert values[3].source.text == "obj.send('é', key=2)"
    assert values[3].callee.text == "obj.send"
    assert values[3].selector.target_kind is CallTargetKind.ATTRIBUTE
    assert values[3].selector.target_parts == ("obj", "send")
    assert [v.source.text for v in values[4:6]] == ["factory()()", "factory()"]
    assert [v.selector.text for v in values[4:6]] == ["factory()", "factory"]
    assert values[4].selector.target_kind is CallTargetKind.COMPLEX
    assert values[6].selector.target_kind is CallTargetKind.COMPLEX
    assert values[6].callee.text == "registry[0]"
    assert values[6].selector.target_parts == ()
    assert values[7].source.text == "(send)(\n        1,\r\n    )"
    assert values[7].callee.text == "send"
    assert values[7].callee.span.start_byte_column == 5
    assert values[9].source.text == "send()"
    assert records[9].context.execution_guards is None
    assert records[9].reasons == ("unknown_execution_guards",)
    assert any(r.association.dependency.state is Resolution.UNRESOLVED for r in records)


def test_unicode_nfkc_byte_coordinates_and_mutation_isolation(calls):
    _, _, _, evidence = calls
    value = evidence[8]
    assert value.source.text == "Kelvin('é')"
    assert value.callee.text == "Kelvin"
    assert value.selector.text == "Kelvin"
    assert value.selector.target_parts == ("Kelvin",)
    assert (value.source.span.start_byte_column, value.source.span.end_byte_column) == (
        15,
        29,
    )
    assert value.callee.span.end_byte_column == 23
    with pytest.raises(FrozenInstanceError):
        value.source.text = "changed"
    with pytest.raises(TypeError):
        value.selector.structural_ast.fields["id"] = encode_atom_v1("changed")


@pytest.mark.parametrize("terminator", ["\n", "\r\n", "\r"])
def test_physical_lines_and_virtual_eof(terminator):
    source = snapshot([("café.py", "é" + terminator + "x" + terminator)])
    fid = next(iter(source.files))
    revision = RevisionV1.from_shared(source.revision)
    span = ByteSpanV1(fid, 1, 0, 2, 0)
    assert (
        extract_source_fragment_v1(source, span, revision=revision).text
        == "é" + terminator
    )
    assert (span.to_location().start_line, span.to_location().end_line) == (1, 1)
    whole = ByteSpanV1(fid, 1, 0, 3, 0)
    assert (
        extract_source_fragment_v1(source, whole, revision=revision).text
        == "é" + terminator + "x" + terminator
    )
    assert whole.to_location().end_line == 2


@pytest.mark.parametrize(
    "coords",
    [
        (1, 0, 1, 0),
        (2, 0, 1, 1),
        (0, 0, 1, 1),
        (1, -1, 1, 2),
        (True, 0, 2, 0),
        (1, 0, 1, True),
    ],
)
def test_invalid_span_shape(coords):
    with pytest.raises((TypeError, ValueError)):
        ByteSpanV1("f" * 32, *coords)


@pytest.mark.parametrize(
    "text,coords",
    [
        ("é\r\nx", (1, 1, 1, 2)),
        ("é\r\nx", (1, 0, 1, 1)),
        ("é\r\nx", (1, 0, 1, 3)),
        ("é\r\nx", (1, 0, 3, 0)),
        ("é\r\nx\n", (1, 0, 3, 1)),
        ("é\n", (2, 0, 3, 0)),
    ],
)
def test_invalid_source_boundaries(text, coords):
    source = snapshot([("app.py", text)])
    with pytest.raises(ValueError):
        extract_source_fragment_v1(
            source,
            ByteSpanV1(next(iter(source.files)), *coords),
            revision=RevisionV1.from_shared(source.revision),
        )


def test_fragment_identity_revision_metadata_and_extent_rejection():
    source = snapshot([("app.py", "send()")])
    fid = next(iter(source.files))
    span = ByteSpanV1(fid, 1, 0, 1, 6)
    revision = RevisionV1.from_shared(source.revision)
    with pytest.raises(ValueError, match="Cross-revision"):
        extract_source_fragment_v1(
            source, span, revision=RevisionV1("different", source.revision.commit)
        )
    with pytest.raises(ValueError, match="Unknown"):
        extract_source_fragment_v1(
            source, replace(span, file_id="0" * 32), revision=revision
        )
    changed = replace(source, source_texts={fid: "send()\nextra"})
    with pytest.raises(ValueError, match="line count"):
        extract_source_fragment_v1(changed, span, revision=revision)
    with pytest.raises(ValueError, match="extent"):
        SourceFragmentV1(span, "wrong")
    with pytest.raises(TypeError):
        extract_source_fragment_v1(source, span, revision=source.revision)


def test_structural_fields_exact_bytes_and_determinism():
    node = ast.parse("obj.send", mode="eval").body
    value = encode_structural_ast_v1(node)
    expected = b'{"fields":{"attr":{"str":"73656e64"},"ctx":{"fields":{},"node":"Load"},"value":{"fields":{"ctx":{"fields":{},"node":"Load"},"id":{"str":"6f626a"}},"node":"Name"}},"node":"Attribute"}'
    assert canonical_value_bytes(value.to_value()) == expected
    assert encode_structural_ast_v1(node) == value
    assert set(value.fields) == {"attr", "ctx", "value"}
    node.attr = "changed"
    assert decode_atom_v1(value.fields["attr"]) == "send"
    assert canonical_value_bytes(value.to_value()) == expected
    with pytest.raises(FrozenInstanceError):
        value.node = "changed"


@pytest.mark.parametrize(
    "constant",
    [
        None,
        True,
        2**200,
        b"\x00\xff",
        Ellipsis,
        "\ud800",
        float.fromhex("0x0.0000000000001p-1022"),
        float("inf"),
        complex(1.5, -0.0),
    ],
)
def test_structural_constant_atoms_are_lossless(constant):
    value = encode_structural_ast_v1(ast.Constant(value=constant, kind=None))
    assert value.fields["value"] == encode_atom_v1(constant)
    restored = decode_atom_v1(value.fields["value"])
    if type(constant) is float:
        assert struct.pack(">d", restored) == struct.pack(">d", constant)
    else:
        assert type(restored) is type(constant) and restored == constant


def test_optional_sequence_fields_and_structural_order():
    node = ast.parse("f(**{'a': 1}, key=[1, 2])", mode="eval").body
    value = encode_structural_ast_v1(node)
    assert len(value.fields["keywords"]) == 2
    assert value.fields["keywords"][0].fields["arg"] is None
    projected = json.loads(canonical_value_bytes(value.to_value()))
    assert projected["fields"]["keywords"][0]["fields"]["arg"] is None
    assert projected["fields"]["keywords"][1]["fields"]["arg"] == {"str": "6b6579"}
    assert encode_structural_ast_v1(ast.parse("{**mapping}", mode="eval").body).fields[
        "keys"
    ] == (None,)
    function = encode_structural_ast_v1(ast.parse("def f(*, x): pass").body[0])
    assert function.fields["args"].fields["kw_defaults"] == (None,)


@pytest.mark.parametrize(
    "fault",
    [
        "unknown",
        "missing",
        "wrong_child",
        "wrong_sequence",
        "constant_type",
        "extra",
        "layout",
        "cycle",
    ],
)
def test_malformed_native_ast_rejected(fault):
    node = ast.parse("f(1)", mode="eval").body
    if fault == "unknown":

        class Unknown(ast.expr):
            _fields = ()

        node = Unknown()
    elif fault == "missing":
        del node.func
    elif fault == "wrong_child":
        node.func = ast.Pass()
    elif fault == "wrong_sequence":
        node.args = ()
    elif fault == "constant_type":
        node.args[0].value = object()
    elif fault == "extra":
        node.extra = 1
    elif fault == "layout":
        node._fields = ("func",)
    else:
        node.func = node
    with pytest.raises((TypeError, ValueError)):
        encode_structural_ast_v1(node)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_nodes": 1}, {"max_depth": 1}, {"max_nodes": True}, {"max_depth": 0}],
)
def test_bounded_structural_encoding(kwargs):
    with pytest.raises(ValueError):
        encode_structural_ast_v1(ast.parse("f(1)", mode="eval").body, **kwargs)


@pytest.mark.parametrize(
    "name,values",
    [
        ("Unknown", {}),
        ("Name", {}),
        ("Load", {"extra": None}),
        ("Name", {"id": encode_atom_v1(1), "ctx": ASTNodeV1("Load", FrozenMap({}))}),
    ],
)
def test_immutable_ast_records_validate_profile(name, values):
    with pytest.raises((TypeError, ValueError)):
        ASTNodeV1(name, FrozenMap(values))


@pytest.mark.parametrize(
    "fault",
    [
        "ordinal",
        "columns",
        "owner",
        "category",
        "identity",
        "context",
        "source_text",
        "callee_columns",
        "revision",
        "file",
        "target_text",
        "resolution",
    ],
)
def test_native_handoff_contradictions_rejected(calls, fault):
    result, source, records, _ = calls
    record = records[1]
    occurrence = record.association.dependency.resolution.occurrence
    if fault == "ordinal":
        occurrence = replace(occurrence, ordinal=2)
    elif fault == "columns":
        occurrence = replace(occurrence, start_column=5)
    elif fault == "owner":
        occurrence = replace(occurrence, body_owner=None)
    elif fault == "category":
        occurrence = replace(
            occurrence, target_kind=CallTargetKind.COMPLEX, target_parts=()
        )
    elif fault == "identity":
        record = replace(
            record, identity=(RelationKind.CALLS, occurrence.source_file.file_id, 2)
        )
    elif fault == "context":
        record = replace(record, context=replace(record.context, body_owner=None))
    elif fault == "source_text":
        source = replace(
            source,
            source_texts={
                occurrence.source_file.file_id: TEXT.replace(
                    "send(); send()", "read(); send()"
                )
            },
        )
    elif fault == "callee_columns":
        # Copy the retained tree only for the deliberately malformed diagnostic.
        import copy

        result = copy.deepcopy(result)
        call = result.parsed.outcome.body[2].body[0].value
        call.func.col_offset += 1
    elif fault == "revision":
        source = replace(
            source, revision=source.revision.model_copy(update={"commit": "b" * 40})
        )
    elif fault == "file":
        other = occurrence.source_file.model_copy(
            update={
                "path": "other.py",
                "file_id": source.revision.file_id_for("other.py"),
            }
        )
        source = replace(source, files={occurrence.source_file.file_id: other})
    elif fault == "target_text":
        record = replace(record, value=replace(record.value, target_text="wrong()"))
    else:
        record = replace(
            record, value=replace(record.value, resolution=Resolution.UNRESOLVED)
        )
    with pytest.raises((TypeError, ValueError)):
        build_call_evidence_v1(result, source, occurrence, relationship=record)


def test_selector_identity_and_fragment_record_rejections(calls):
    _, _, _, values = calls
    first = values[1]
    for identity in (
        ("calls", first.identity[1], 1),
        (RelationKind.CALLS, first.identity[1], True),
        (RelationKind.CALLS, first.identity[1], -1),
    ):
        with pytest.raises((TypeError, ValueError)):
            validate_relationship_identity_v1(identity)
    with pytest.raises(ValueError):
        replace(first.selector, target_parts=("wrong",))
    with pytest.raises(ValueError):
        replace(first.selector, policy="future/2")
    with pytest.raises(ValueError):
        replace(first, callee=replace(first.callee, text="fake"))
    with pytest.raises(ValueError):
        replace(first, identity=(RelationKind.CALLS, "0" * 32, 1))
    with pytest.raises(ValueError):
        replace(first, identity=(RelationKind.DEFINES, first.identity[1], "f" * 32))


def test_uncertain_native_call_keeps_candidates_and_projection():
    nodes, source = prepare(
        [
            (
                "app.py",
                "if flag:\n def choose(): pass\nelse:\n def choose(): pass\nchoose()",
            )
        ]
    )
    records = build_graph_relationships(nodes, source)
    record = next(r for r in records.records if r.association)
    occurrence = record.association.dependency.resolution.occurrence
    (result,) = parse_snapshot(source).files
    before = record.value.to_shared()
    evidence = build_call_evidence_v1(result, source, occurrence, relationship=record)
    assert evidence.source.text == "choose()" and evidence.selector.text == "choose"
    assert record.value.resolution is Resolution.UNCERTAIN
    assert record.value.target_id is None and len(record.value.candidate_ids) == 2
    assert (
        record.value.candidate_ids
        == record.association.dependency.resolution.candidate_ids
    )
    assert record.value.to_shared() == before


def test_ast_field_container_input_is_detached():
    elements = []
    source = {"elts": elements, "ctx": ASTNodeV1("Load", FrozenMap({}))}
    value = ASTNodeV1("Tuple", source)
    elements.append(
        ASTNodeV1("Constant", FrozenMap({"value": encode_atom_v1(1), "kind": None}))
    )
    source.clear()
    assert value.fields["elts"] == ()


def test_actual_historical_git_to_call_evidence(tmp_path):
    original = "def send(): pass\r\nif café:\n    send(); send()\r\n"
    revision = commit_fixture(tmp_path, {"App.py": original})
    write_files(tmp_path, {"App.py": "def refund(): pass\nrefund()\n"})
    git(tmp_path, "add", "App.py")
    git(tmp_path, "commit", "-m", "second revision")
    write_files(tmp_path, {"App.py": "dirty_only()\n"})
    graph, p = graph_pipeline(tmp_path, revision)
    before = graph.project_shared()
    result = next(e for e in p["parsed"].files if isinstance(e, ObservationResult))
    records = [r for r in graph.records if r.association]
    evidence = [
        build_call_evidence_v1(
            result,
            p["source"],
            r.association.dependency.resolution.occurrence,
            relationship=r,
        )
        for r in records
    ]
    fid = revision.file_id_for("App.py")
    assert [e.identity for e in evidence] == [
        (RelationKind.CALLS, fid, 0),
        (RelationKind.CALLS, fid, 1),
    ]
    assert [e.source.text for e in evidence] == ["send()", "send()"]
    assert [e.selector.text for e in evidence] == ["send", "send"]
    assert [
        (e.source.span.start_byte_column, e.source.span.end_byte_column)
        for e in evidence
    ] == [(4, 10), (12, 18)]
    assert graph.source_texts[fid] == original
    assert graph.project_shared() == before
    assert [r.value.target_text for r in records] == ["send()", "send()"]
