"""Strict external bytes reconstruct claims, never trusted producer results."""

import ast
import hashlib
import json
from dataclasses import FrozenInstanceError, fields
from unittest.mock import patch

import pytest

from src.knowledge_graph.consumer_contract import (
    GraphEvidenceV1,
    UntrustedGraphEvidenceV1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.consumer_serialization import (
    canonical_graph_evidence_v1,
    canonical_value_bytes,
)
from tests.knowledge_graph.test_consumer_serialization import (
    EMPTY_CONTENT_BYTES,
    EMPTY_CONTENT_DIGEST,
)
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    producers,
)


def encode_wire(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def seal(wire):
    wire["fingerprint"] = hashlib.sha256(
        b"codeveridra.graph-evidence.sha256/1\0" + encode_wire(wire["content"])
    ).hexdigest()
    return encode_wire(wire)


@pytest.fixture(scope="module")
def artifact():
    return build(
        producers(
            [
                (
                    "app.py",
                    "from lib import send\r\nif (\r\n caf\u00e9\r\n):\r\n send(); send()\nelse:\r factory()()\nvalue=lambda: hidden()\n",
                ),
                ("lib.py", "def send(): pass\n"),
            ]
        )
    )


@pytest.fixture(scope="module")
def payload(artifact):
    return canonical_graph_evidence_v1(artifact)


def test_independent_empty_bytes_decode_as_untrusted():
    payload = (
        b'{"content":'
        + EMPTY_CONTENT_BYTES
        + b',"fingerprint":"'
        + EMPTY_CONTENT_DIGEST.encode()
        + b'","fingerprint_policy":"codeveridra.graph-evidence.sha256/1"}'
    )
    result = decode_graph_evidence_v1(payload)
    assert type(result) is UntrustedGraphEvidenceV1
    assert not isinstance(result, GraphEvidenceV1)
    assert result.content.records == ()
    assert not hasattr(result, "to_trusted") and not hasattr(result, "promote")
    with pytest.raises(TypeError):
        canonical_graph_evidence_v1(result)


def test_full_roundtrip_detachment_and_data_only(artifact, payload):
    with (
        patch("ast.parse", side_effect=AssertionError("no parsing")),
        patch(
            "src.parsing.call_resolution.resolve_calls",
            side_effect=AssertionError("no resolution"),
        ),
        patch(
            "src.parsing.module_resolution.resolve_imports",
            side_effect=AssertionError("no resolution"),
        ),
    ):
        result = decode_graph_evidence_v1(payload)
    assert result.content == artifact.content and result.content is not artifact.content
    assert result.fingerprint == artifact.fingerprint
    assert result.content.records[1] is not artifact.content.records[1]
    assert canonical_value_bytes(result.content) == canonical_value_bytes(
        artifact.content
    )

    def visit(value):
        from pydantic import BaseModel

        assert not isinstance(value, (ast.AST, BaseModel, list, dict, set))
        if isinstance(value, tuple):
            for item in value:
                visit(item)
        elif hasattr(type(value), "__dataclass_fields__"):
            for field in fields(value):
                visit(getattr(value, field.name))

    visit(result)
    with pytest.raises(FrozenInstanceError):
        result.fingerprint = "0" * 64


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [("bad.py", "if :")],
        [
            (
                "app.py",
                "import absent\nif gate:\n def f(): pass\nelse:\n def f(): pass\nf()",
            )
        ],
        [("app.py", "import ns"), ("ns/leaf.py", "")],
        [
            (
                "app.py",
                "factory(1e999,-0.0,2j,b'\\xff',...,'\\ud800',0xffffffffffffffffffffffffffffffffffff)()",
            )
        ],
    ],
)
def test_builder_records_and_atoms_roundtrip(entries):
    value = build(producers(entries))
    result = decode_graph_evidence_v1(canonical_graph_evidence_v1(value))
    assert result.content == value.content


@pytest.mark.parametrize("payload", [None, "", bytearray(b"{}"), memoryview(b"{}")])
def test_requires_exact_bytes(payload):
    with pytest.raises(TypeError):
        decode_graph_evidence_v1(payload)


@pytest.mark.parametrize(
    "bad",
    [
        b"\xff",
        b"\xef\xbb\xbf{}",
        b"",
        b"{",
        b"{}{}",
        b"null",
        b"[]",
        b'{"a":1,"a":2}',
        b'{"a":{"b":1,"b":2}}',
        b'{"a":1.0}',
        b'{"a":1e2}',
        b'{"a":NaN}',
        b'{"a":Infinity}',
        b'{"a":9007199254740992}',
        b'{"a":"\\ud800"}',
        b'{"\\udfff":0}',
    ],
)
def test_malformed_json_domain_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        decode_graph_evidence_v1(bad)


@pytest.mark.parametrize(
    "mode",
    [
        "leading",
        "trailing",
        "key_order",
        "escaped_ascii",
        "escaped_unicode",
        "negative_zero",
        "duplicate_root",
        "duplicate_nested",
    ],
)
def test_noncanonical_equivalent_bytes_rejected(payload, mode):
    if mode == "leading":
        bad = b" " + payload
    elif mode == "trailing":
        bad = payload + b"\n"
    elif mode == "key_order":
        wire = json.loads(payload)
        bad = json.dumps(
            dict(reversed(list(wire.items()))),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    elif mode == "escaped_ascii":
        bad = payload.replace(b'"content"', b'"\\u0063ontent"', 1)
    elif mode == "escaped_unicode":
        bad = payload.replace("caf\u00e9".encode(), b"caf\\u00e9")
    elif mode == "negative_zero":
        bad = payload.replace(b'"start_byte_column":0', b'"start_byte_column":-0', 1)
    elif mode == "duplicate_root":
        bad = b'{"fingerprint":null,' + payload[1:]
    else:
        bad = payload.replace(b'"start_line":1', b'"start_line":1,"start_line":1', 1)
    assert bad != payload
    with pytest.raises((TypeError, ValueError)):
        decode_graph_evidence_v1(bad)


@pytest.mark.parametrize(
    "mode",
    [
        "unknown_root",
        "missing_root",
        "contract",
        "policy",
        "digest",
        "enum",
        "missing_nullable",
        "duplicate_record",
        "dangling",
        "resolution",
        "span",
        "fragment",
        "partition",
        "atom",
        "config_atom",
        "ordinary_config",
        "unknown_tag",
    ],
)
def test_typed_and_graph_integrity_rejections(payload, mode):
    wire = json.loads(payload)
    content = wire["content"]
    call = next(r for r in content["records"] if r["call"] is not None)
    if mode == "unknown_root":
        wire["extra"] = None
    elif mode == "missing_root":
        del wire["fingerprint"]
    elif mode == "contract":
        content["contract"] = "codeveridra.graph-evidence/2"
    elif mode == "policy":
        wire["fingerprint_policy"] = "unknown/1"
    elif mode == "digest":
        wire["fingerprint"] = "0" * 64
    elif mode == "enum":
        call["identity"][0] = "CALLS"
    elif mode == "missing_nullable":
        del call["definition_symbol_id"]
    elif mode == "duplicate_record":
        content["records"].append(call)
    elif mode == "dangling":
        call["context"]["lexical_owner_id"] = "e" * 32
    elif mode == "resolution":
        call["native_resolution"]["state"] = "unresolved"
    elif mode == "span":
        call["call"]["source"]["span"]["end_byte_column"] = 999
    elif mode == "fragment":
        content["source_texts"][content["files"][0]["file_id"]] = "wrong"
    elif mode == "partition":
        content["projected_identities"] = []
    elif mode == "atom":
        call["call"]["selector"]["structural_ast"]["fields"]["id"] = {"str": "FF"}
    elif mode == "config_atom":
        content["producer_config"]["parsing"]["max_nodes"] = {"int": "0x01"}
    elif mode == "ordinary_config":
        content["producer_config"]["parsing"]["max_nodes"] = 100000
    else:
        content["inventory"]["discovery_skips"] = [
            {
                "tag": "unknown/1",
                "path_bytes": {"bytes": "ff"},
                "reason": "invalid_utf8",
            }
        ]
    bad = encode_wire(wire) if mode in ("digest", "missing_root") else seal(wire)
    with pytest.raises((TypeError, ValueError)):
        decode_graph_evidence_v1(bad)


def test_rehashed_semantic_tampering_remains_untrusted(payload):
    wire = json.loads(payload)
    # A new declared implementation commit is structurally valid but has no
    # authenticated relationship to the actual producer invocation.
    wire["content"]["producer_config"]["implementation_commit"] = "b" * 40
    result = decode_graph_evidence_v1(seal(wire))
    assert type(result) is UntrustedGraphEvidenceV1
    assert result.content.producer_config.implementation_commit == "b" * 40
    assert not hasattr(result, "replay_verified")


def test_rehashed_wrong_binding_target_is_only_an_untrusted_claim():
    evidence = build(
        producers([("app.py", "def send(): pass\ndef other(): pass\nsend()")])
    )
    wire = json.loads(canonical_graph_evidence_v1(evidence))
    other = next(
        s["symbol_id"]
        for s in wire["content"]["symbols"]
        if s["qualified_name"] == "other"
    )
    call = next(r for r in wire["content"]["records"] if r["call"] is not None)
    call["native_resolution"]["target_id"] = other
    call["consolidated_resolution"]["selected"]["symbol_id"] = other
    call["representable_target_id"] = other
    call["shared_value"]["target_id"] = other
    result = decode_graph_evidence_v1(seal(wire))
    assert type(result) is UntrustedGraphEvidenceV1
    decoded = next(r for r in result.content.records if r.call is not None)
    assert decoded.call.source.text == "send()"
    assert decoded.native_resolution.target_id == other
    # Source/AST/resolver semantic acceptance is deliberately deferred to 2G.2.


def test_recursion_failures_reject_without_partial_result():
    with pytest.raises(ValueError):
        decode_graph_evidence_v1(b"[" * 3000 + b"0" + b"]" * 3000)


def test_closed_inventory_records_include_raw_bytes_and_all_rejections():
    from src.knowledge_graph.consumer_contract import (
        ContentSkipV1,
        DiscoverySkipV1,
        InputSizeExceededV1,
        PythonEntryV1,
        RejectedFileV1,
        SyntaxDiagnosticV1,
        TraversalLimitExceededV1,
    )
    from src.knowledge_graph.graph_evidence_decoder import _record

    values = [
        SyntaxDiagnosticV1("TabError", None, -1, None, -2),
        InputSizeExceededV1(2, 1),
        TraversalLimitExceededV1("max_nodes", 1),
    ]
    values += [
        RejectedFileV1("f" * 32, values[0], 0),
        PythonEntryV1("a.py", "100644", "a" * 40),
        DiscoverySkipV1(b"a\xff.py", "invalid_utf8"),
    ]
    values += [ContentSkipV1(values[4], "binary_content")]
    for value in values:
        assert _record(type(value), json.loads(canonical_value_bytes(value))) == value


@pytest.mark.parametrize(
    "atom",
    [
        None,
        True,
        {"int": "-0x100000000000000000000"},
        {"bytes": "00ff"},
        {"ellipsis": None},
        {"str": "eda080"},
        {"float": {"hex": "-0x0.0p+0"}},
        {"float": {"bits": "fff0000000000000"}},
        {"float": {"bits": "fff8000000000042"}},
        {
            "complex": [
                {"float": {"hex": "0x0.0p+0"}},
                {"float": {"bits": "7ff8000000000042"}},
            ]
        },
    ],
)
def test_external_ast_atoms_remain_lossless_data(atom):
    from src.knowledge_graph.consumer_serialization import (
        decode_atom_v1,
        encode_atom_v1,
    )
    from src.knowledge_graph.graph_evidence_decoder import _ast

    retained = _ast(atom)
    assert encode_atom_v1(decode_atom_v1(retained)) == retained


@pytest.mark.parametrize(
    "mode",
    [
        "roots",
        "exclusions",
        "boolean_atom",
        "unknown_ast",
        "missing_ast",
        "unknown_reason",
        "wrong_tag",
    ],
)
def test_closed_schema_defenses(payload, mode):
    wire = json.loads(payload)
    content = wire["content"]
    if mode == "roots":
        content["producer_config"]["module_source_roots"] = ["z", ""]
    elif mode == "exclusions":
        content["producer_config"]["ingestion"]["excluded_directories"] = ["z", "a"]
    elif mode == "boolean_atom":
        content["producer_config"]["parsing"]["max_nodes"] = {"int": True}
    elif mode in ("unknown_ast", "missing_ast"):
        node = next(r for r in content["records"] if r["call"])["call"]["selector"][
            "structural_ast"
        ]
        if mode == "unknown_ast":
            node["node"] = "Execute"
        else:
            del node["fields"]["ctx"]
    else:
        content["inventory"]["discovery_skips"] = [
            {
                "tag": "s1.discovery-skip/1"
                if mode == "unknown_reason"
                else "s1.content-skip/1",
                "path_bytes": {"bytes": "ff"},
                "reason": "unknown",
            }
        ]
    with pytest.raises((TypeError, ValueError)):
        decode_graph_evidence_v1(seal(wire))
