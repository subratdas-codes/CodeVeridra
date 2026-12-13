"""Independent byte/digest fixtures for the foundational codec, not a graph codec."""

import ast
import hashlib
import json
import struct
import sys
from dataclasses import dataclass, replace
from enum import StrEnum

import pytest

from src.knowledge_graph.consumer_contract import (
    SUPPORTED_PRODUCER_VERSIONS,
    ConditionConfigV1,
    FrozenMap,
    GraphEvidenceContentV1,
    GraphEvidenceV1,
    IngestionConfigV1,
    InventoryStatusV1,
    LocationV1,
    NodeV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    RevisionV1,
)
from src.knowledge_graph.consumer_serialization import (
    canonical_value_bytes,
    decode_atom_v1,
    encode_atom_v1,
    fingerprint_content_bytes,
)
from src.schemas.code import BranchKind, SymbolKind
from src.schemas.graph import NodeKind
from tests.knowledge_graph.test_consumer_contract import config, shared_values


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, b"null"),
        (True, b"true"),
        (False, b"false"),
        (0, b"0"),
        (-1, b"-1"),
        (2**53 - 1, b"9007199254740991"),
        (-(2**53 - 1), b"-9007199254740991"),
        ((), b"[]"),
        ((None, True, 1, "one"), b'[null,true,1,"one"]'),
        (FrozenMap({}), b"{}"),
        (FrozenMap({"z": None, "a": (True, 1)}), b'{"a":[true,1],"z":null}'),
        (SymbolKind.FUNCTION, b'"function"'),
        (NodeKind.FILE, b'"file"'),
        (BranchKind.IF_FALSE, b'"if_false"'),
        (
            '"\\\b\t\n\f\r\x00\x01\x1f/',
            b'"\\"\\\\\\b\\t\\n\\f\\r\\u0000\\u0001\\u001f/"',
        ),
        ("a\r\nb\nc\rd", b'"a\\r\\nb\\nc\\rd"'),
        ("café\u2028\u2029", b'"caf\xc3\xa9\xe2\x80\xa8\xe2\x80\xa9"'),
    ],
)
def test_exact_canonical_bytes(value, expected):
    actual = canonical_value_bytes(value)
    assert actual == expected
    assert not actual.startswith(b"\xef\xbb\xbf") and not actual.endswith(b"\n")


def test_utf8_key_order_and_mapping_insertion_order_independence():
    expected = b'{"a":0,"\xc3\xa9":1,"\xee\x80\x80":2,"\xf0\x90\x80\x80":3}'
    items = [("\U00010000", 3), ("é", 1), ("\ue000", 2), ("a", 0)]
    assert canonical_value_bytes(FrozenMap(dict(items))) == expected
    assert canonical_value_bytes(FrozenMap(dict(reversed(items)))) == expected


def test_unicode_is_not_normalized_in_keys_strings_or_atoms():
    assert canonical_value_bytes("é") == b'"\xc3\xa9"'
    assert canonical_value_bytes("e\u0301") == b'"e\xcc\x81"'
    assert canonical_value_bytes("K") == b'"\xe2\x84\xaa"'
    assert canonical_value_bytes("K") == b'"K"'
    assert (
        canonical_value_bytes(FrozenMap({"K": 1, "K": 2}))
        == b'{"K":2,"\xe2\x84\xaa":1}'
    )
    assert canonical_value_bytes(encode_atom_v1("K")) == b'{"str":"e284aa"}'
    assert canonical_value_bytes(encode_atom_v1("K")) == b'{"str":"4b"}'


@pytest.mark.parametrize(
    "value",
    [
        2**53,
        -(2**53),
        1.0,
        -0.0,
        float("inf"),
        float("nan"),
        1j,
        b"x",
        Ellipsis,
        [],
        {},
        set(),
        object(),
        ast.Constant(value=1),
    ],
)
def test_reject_unsupported_or_mutable_ordinary_values(value):
    with pytest.raises((TypeError, ValueError)):
        canonical_value_bytes(value)


@pytest.mark.parametrize("value", [chr(0xD800), chr(0xDFFF), "x\ud800y"])
def test_unpaired_surrogates_are_not_ordinary_strings(value):
    with pytest.raises(UnicodeEncodeError):
        canonical_value_bytes(value)


@pytest.mark.parametrize("value", [{1: "bad"}, {"\ud800": "bad"}])
def test_bad_mapping_keys_rejected_at_immutable_boundary(value):
    with pytest.raises((TypeError, ValueError)):
        canonical_value_bytes(FrozenMap(value))


def test_exact_registered_values_and_no_shared_model_introspection():
    assert canonical_value_bytes(RevisionV1("r", "1" * 40)) == (
        b'{"commit":"' + b"1" * 40 + b'","repo_id":"r"}'
    )
    assert canonical_value_bytes(LocationV1("f" * 32, 1, 2)) == (
        b'{"end_line":2,"file_id":"' + b"f" * 32 + b'","start_line":1}'
    )
    assert canonical_value_bytes(NodeV1("f" * 32, NodeKind.FILE)) == (
        b'{"kind":"file","node_id":"' + b"f" * 32 + b'"}'
    )
    expected_fields = [
        {"repo_id", "commit"},
        {"file_id", "revision", "path", "line_count"},
        {"file_id", "start_line", "end_line"},
        {"symbol_id", "qualified_name", "kind", "location"},
        {"node_id", "kind"},
        {"expression", "branch", "location"},
    ]
    for (cls, shared), names in zip(shared_values(), expected_fields):
        value = cls.from_shared(shared)
        encoded = canonical_value_bytes(value)
        assert set(json.loads(encoded)) == names
        assert canonical_value_bytes(cls.from_shared(value.to_shared())) == encoded
        with pytest.raises(TypeError):
            canonical_value_bytes(shared)


def test_registry_revalidates_and_rejects_undeclared_record_classes():
    @dataclass(frozen=True)
    class Arbitrary:
        field: int

    class OtherEnum(StrEnum):
        VALUE = "file"

    class RevisionSubclass(RevisionV1):
        pass

    for value in (Arbitrary(1), OtherEnum.VALUE, RevisionSubclass("r", "1" * 40)):
        with pytest.raises(TypeError):
            canonical_value_bytes(value)
    value = NodeV1("f" * 32, NodeKind.FILE)
    object.__setattr__(value, "node_id", "invalid")
    with pytest.raises(ValueError):
        canonical_value_bytes(value)


def test_configuration_integer_tags_and_explicit_required_fields():
    assert canonical_value_bytes(ConditionConfigV1(1, 2, 3, 0)) == (
        b'{"max_characters":{"int":"0x0"},"max_depth":{"int":"0x2"},'
        b'"max_guard_entries":{"int":"0x3"},"max_nodes":{"int":"0x1"}}'
    )
    value = config()
    raw = canonical_value_bytes(value)
    decoded = json.loads(raw)
    assert set(decoded) == {
        "versions",
        "implementation_commit",
        "runtime",
        "ingestion",
        "parsing",
        "conditions",
        "module_source_roots",
    }
    assert decoded["runtime"] == {
        "implementation": "cpython",
        "version": [{"int": "0x3"}, {"int": "0xb"}, {"int": "0x9"}],
        "feature_version": [{"int": "0x3"}, {"int": "0xb"}],
        "worker_protocol": "CVA1",
    }
    assert decoded["ingestion"]["discovery_max_entries"] == {"int": "0x1b"}
    assert decoded["ingestion"]["skip_unsupported"] is True
    assert decoded["ingestion"]["excluded_directories"] == ["generated", "vendor"]
    assert decoded["parsing"]["max_retained_observations"] == {"int": "0xde"}
    assert decoded["conditions"]["max_guard_entries"] == {"int": "0x1bc"}
    assert decoded["module_source_roots"] == ["", "src"]
    assert (
        canonical_value_bytes(
            replace(value, versions=dict(reversed(list(value.versions.items()))))
        )
        == raw
    )
    huge = replace(value, ingestion=replace(value.ingestion, max_source_bytes=2**100))
    assert json.loads(canonical_value_bytes(huge))["ingestion"]["max_source_bytes"] == {
        "int": "0x10000000000000000000000000"
    }


def test_caller_mutation_isolation_before_and_after_serialization():
    source = {"z": [1, None], "a": {"name": "café"}}
    frozen = FrozenMap(source)
    before = canonical_value_bytes(frozen)
    source["z"].append(2)
    source["a"]["name"] = "changed"
    assert (
        canonical_value_bytes(frozen)
        == before
        == b'{"a":{"name":"caf\xc3\xa9"},"z":[1,null]}'
    )
    versions = dict(config().versions)
    value = replace(config(), versions=versions)
    before = canonical_value_bytes(value)
    versions.clear()
    assert canonical_value_bytes(value) == before


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, b"null"),
        (True, b"true"),
        (False, b"false"),
        (0, b'{"int":"0x0"}'),
        (-1, b'{"int":"-0x1"}'),
        (2**100, b'{"int":"0x10000000000000000000000000"}'),
        (-(2**100), b'{"int":"-0x10000000000000000000000000"}'),
        (b"", b'{"bytes":""}'),
        (b"\x00\xff", b'{"bytes":"00ff"}'),
        (Ellipsis, b'{"ellipsis":null}'),
        ("", b'{"str":""}'),
        ("café", b'{"str":"636166c3a9"}'),
        ("\ud800", b'{"str":"eda080"}'),
        ("\ud800\udc00", b'{"str":"eda080edb080"}'),
        ("\r\n\n\r\x00", b'{"str":"0d0a0a0d00"}'),
        (0.0, b'{"float":{"hex":"0x0.0p+0"}}'),
        (-0.0, b'{"float":{"hex":"-0x0.0p+0"}}'),
        (1.5, b'{"float":{"hex":"0x1.8000000000000p+0"}}'),
        (
            float.fromhex("0x0.0000000000001p-1022"),
            b'{"float":{"hex":"0x0.0000000000001p-1022"}}',
        ),
        (
            float.fromhex("0x1.fffffffffffffp+1023"),
            b'{"float":{"hex":"0x1.fffffffffffffp+1023"}}',
        ),
    ],
)
def test_exact_atom_bytes_and_decoding(value, expected):
    atom = encode_atom_v1(value)
    assert canonical_value_bytes(atom) == expected
    result = decode_atom_v1(atom)
    assert type(result) is type(value) and result == value
    if type(value) is float:
        assert struct.pack(">d", result) == struct.pack(">d", value)


@pytest.mark.parametrize(
    "bits",
    [
        "7ff0000000000000",
        "fff0000000000000",
        "7ff8000000000001",
        "fff800000000abcd",
        "7ff0000000000001",
    ],
)
def test_nonfinite_binary64_sign_payload_and_representation(bits):
    value = struct.unpack(">d", bytes.fromhex(bits))[0]
    atom = encode_atom_v1(value)
    assert canonical_value_bytes(atom) == ('{"float":{"bits":"' + bits + '"}}').encode()
    assert struct.pack(">d", decode_atom_v1(atom)).hex() == bits


def test_complex_exact_bytes_and_component_bits():
    value = complex(1.5, -0.0)
    assert canonical_value_bytes(encode_atom_v1(value)) == (
        b'{"complex":[{"float":{"hex":"0x1.8000000000000p+0"}},'
        b'{"float":{"hex":"-0x0.0p+0"}}]}'
    )
    for real_bits, imag_bits in (
        ("fff800000000abcd", "7ff8000000000001"),
        ("fff0000000000000", "8000000000000000"),
    ):
        real, imag = (
            struct.unpack(">d", bytes.fromhex(bits))[0]
            for bits in (real_bits, imag_bits)
        )
        restored = decode_atom_v1(encode_atom_v1(complex(real, imag)))
        assert struct.pack(">d", restored.real).hex() == real_bits
        assert struct.pack(">d", restored.imag).hex() == imag_bits


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"unknown": None},
        {"int": "0x1", "bytes": "00"},
        {"int": True},
        {"int": "0x00"},
        {"int": "-0x0"},
        {"int": "0X1"},
        {"int": "+0x1"},
        {"int": "0x1_0"},
        {"int": "0x 1"},
        {"int": "1"},
        {"bytes": "0"},
        {"bytes": "FF"},
        {"bytes": "00 ff"},
        {"bytes": "gg"},
        {"bytes": 1},
        {"ellipsis": False},
        {"str": "ff"},
        {"str": "c080"},
        {"str": "EDA080"},
        {"float": "0x1p+0"},
        {"float": {"hex": "0x1p+0"}},
        {"float": {"hex": " 0x1.0000000000000p+0"}},
        {"float": {"hex": "inf"}},
        {"float": {"hex": "nan"}},
        {"float": {"hex": "0x1p+999999"}},
        {"float": {"hex": 1}},
        {"float": {"bits": "0000000000000000"}},
        {"float": {"bits": "7ff0"}},
        {"float": {"bits": "7FF0000000000000"}},
        {"float": {"unknown": "x"}},
        {"float": {"hex": "x", "bits": "x"}},
        {"complex": ()},
        {"complex": (True, False)},
        {"complex": ({"int": "0x1"}, {"float": {"hex": "0x0.0p+0"}})},
    ],
)
def test_malformed_noncanonical_atoms_rejected(payload):
    with pytest.raises((TypeError, ValueError)):
        decode_atom_v1(FrozenMap(payload))


@pytest.mark.parametrize("value", [0, "x", b"x", (), [], {}, object()])
def test_atom_decode_requires_typed_immutable_boundary(value):
    with pytest.raises(TypeError):
        decode_atom_v1(value)


@pytest.mark.parametrize(
    "value", [(), [], {}, object(), ast.Constant(value=1), NodeKind.FILE]
)
def test_atom_encode_rejects_unsupported_types(value):
    with pytest.raises(TypeError):
        encode_atom_v1(value)


@pytest.mark.parametrize(
    "content,expected",
    [
        (b"null", "efff1824d50c2ce36961d040f509e9eaccc677270fb81981a536e6cb912729b1"),
        (b"{}", "c70e705e6a6a46b181d713fceeca9eb17462f7db0334e1d4a0723a656a89ff05"),
        (
            b'{"a":1}',
            "3a14ece1a5577d1a738859f30e76a2e67ea77034d37b6dc8702c83221e3a203e",
        ),
    ],
)
def test_independent_expected_fingerprints(content, expected):
    # Expected hashes independently calculated with .NET SHA256 over literal
    # UTF-8 domain + one zero byte + these literal content fixtures.
    assert fingerprint_content_bytes(content) == expected
    assert fingerprint_content_bytes(content) == fingerprint_content_bytes(content)


def test_domain_separator_and_content_changes():
    content = b'{"a":1}'
    domain = b"codeveridra.graph-evidence.sha256/1"
    actual = fingerprint_content_bytes(content)
    assert actual == hashlib.sha256(domain + bytes([0]) + content).hexdigest()
    assert actual != hashlib.sha256(content).hexdigest()
    assert actual != hashlib.sha256(domain + content).hexdigest()
    assert actual != hashlib.sha256(domain + b"\\0" + content).hexdigest()
    assert actual != fingerprint_content_bytes(b'{"a":2}')
    assert (
        fingerprint_content_bytes(canonical_value_bytes(FrozenMap({"a": 1}))) == actual
    )


@pytest.mark.parametrize(
    "value", ["null", bytearray(b"null"), memoryview(b"null"), None]
)
def test_fingerprint_requires_exact_bytes(value):
    with pytest.raises(TypeError):
        fingerprint_content_bytes(value)


# Independently specified complete empty content. No production encoder builds
# these expected bytes; all integers here are the approved configuration tags.
EMPTY_CONTENT_BYTES = (
    b'{"conditions":[],"contract":"codeveridra.graph-evidence/1","control_flow_complete":false,"files":[],"inventory":{"content_skips":[],"discovery_skips":[],"rejected_files":[],"successful_file_ids":[]},"nodes":[],"omitted_identities":[],"producer_config":{"conditions":{"max_characters":{"int":"0x0"},"max_depth":{"int":"0x1"},"max_guard_entries":{"int":"0x0"},"max_nodes":{"int":"0x1"}},"implementation_commit":"'
    + b"a" * 40
    + b'","ingestion":{"blob_max_bytes":{"int":"0x0"},"discovery_max_entries":{"int":"0x1"},"discovery_max_output_bytes":{"int":"0x1"},"excluded_directories":[],"max_eligible_files":{"int":"0x0"},"max_source_bytes":{"int":"0x0"},"skip_unsupported":false},"module_source_roots":[""],"parsing":{"max_characters":{"int":"0x0"},"max_depth":{"int":"0x1"},"max_files":{"int":"0x0"},"max_nodes":{"int":"0x1"},"max_retained_nodes":{"int":"0x0"},"max_retained_observations":{"int":"0x0"},"max_total_characters":{"int":"0x0"}},"runtime":{"feature_version":[{"int":"0x3"},{"int":"0xb"}],"implementation":"cpython","version":[{"int":"0x3"},{"int":"0xb"},{"int":"0x9"}],"worker_protocol":"CVA1"},"versions":{"callee_selector":"python311-callee-ast/1","condition_evidence":"python311-if-header-evidence/1","context_policy":"graph-evidence-initial-contexts/1","graph_producer":"codeveridra.graph-evidence/1","python_ast_profile":"cpython-3.11-ast/1"}},"projected_identities":[],"records":[],"revision":{"commit":"'
    + b"a" * 40
    + b'","repo_id":"dependencies"},"source_texts":{},"symbols":[]}'
)


EMPTY_CONTENT_DIGEST = (
    "2948200e5b34c68c98b566f17c3d0b2826b1ac410a702655c480e1d33498a07e"
)


def synthetic_empty_evidence(runtime_version):
    """Codec-only data fixture, not a historical producer/runtime invocation."""
    producer_config = ProducerConfigV1(
        SUPPORTED_PRODUCER_VERSIONS,
        "a" * 40,
        ParserRuntimeV1("cpython", runtime_version, (3, 11), "CVA1"),
        IngestionConfigV1((), 1, 1, 0, 0, 0, False),
        ParsingConfigV1(0, 1, 1, 0, 0, 0, 0),
        ConditionConfigV1(1, 1, 0, 0),
        ("",),
    )
    content = GraphEvidenceContentV1(
        contract="codeveridra.graph-evidence/1",
        revision=RevisionV1("dependencies", "a" * 40),
        producer_config=producer_config,
        files=(),
        source_texts=FrozenMap({}),
        symbols=(),
        nodes=(),
        inventory=InventoryStatusV1((), (), (), ()),
        conditions=(),
        records=(),
        projected_identities=(),
        omitted_identities=(),
        control_flow_complete=False,
    )
    return GraphEvidenceV1(
        content,
        "codeveridra.graph-evidence.sha256/1",
        fingerprint_content_bytes(canonical_value_bytes(content)),
    )


def test_independent_complete_empty_content_bytes_and_envelope():
    from src.knowledge_graph.consumer_serialization import canonical_graph_evidence_v1

    evidence = synthetic_empty_evidence((3, 11, 9))
    assert canonical_value_bytes(evidence.content) == EMPTY_CONTENT_BYTES
    expected_digest = hashlib.sha256(
        b"codeveridra.graph-evidence.sha256/1\0" + EMPTY_CONTENT_BYTES
    ).hexdigest()
    assert expected_digest == EMPTY_CONTENT_DIGEST
    assert evidence.fingerprint == expected_digest
    expected = (
        b'{"content":'
        + EMPTY_CONTENT_BYTES
        + b',"fingerprint":"'
        + expected_digest.encode()
        + b'","fingerprint_policy":"codeveridra.graph-evidence.sha256/1"}'
    )
    assert canonical_graph_evidence_v1(evidence) == expected


def test_live_builder_preserves_actual_runtime_through_codec_and_replay():
    from src.knowledge_graph.consumer_contract import (
        build_graph_evidence_v1,
        canonical_graph_evidence_v1,
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )
    from tests.knowledge_graph.test_graph_evidence_builder import small_empty

    graph, parsed, config = small_empty()
    evidence = build_graph_evidence_v1(graph, parsed, producer_config=config)
    assert config.runtime.version == tuple(sys.version_info[:3])
    assert evidence.content.producer_config.runtime.version == tuple(
        sys.version_info[:3]
    )
    content_bytes = canonical_value_bytes(evidence.content)
    assert json.loads(content_bytes)["producer_config"]["runtime"]["version"] == [
        {"int": hex(part)} for part in sys.version_info[:3]
    ]
    assert (
        evidence.fingerprint
        == hashlib.sha256(
            b"codeveridra.graph-evidence.sha256/1\0" + content_bytes
        ).hexdigest()
    )
    decoded = decode_graph_evidence_v1(canonical_graph_evidence_v1(evidence))
    assert decoded.content == evidence.content
    fresh_graph, fresh_parsed, fresh_config = small_empty()
    rebuilt = build_graph_evidence_v1(
        fresh_graph, fresh_parsed, producer_config=fresh_config
    )
    assert (
        validate_replayed_graph_evidence_v1(decoded, independently_rebuilt=rebuilt)
        is rebuilt
    )


@pytest.mark.parametrize("patch,tag", [(9, "0x9"), (18, "0x12")])
def test_synthetic_runtime_configuration_encoding_and_decoding(patch, tag):
    from src.knowledge_graph.consumer_contract import (
        canonical_graph_evidence_v1,
        decode_graph_evidence_v1,
    )

    # Both are synthetic records; this does not execute another Python runtime.
    evidence = synthetic_empty_evidence((3, 11, patch))
    content_bytes = canonical_value_bytes(evidence.content)
    assert json.loads(content_bytes)["producer_config"]["runtime"]["version"] == [
        {"int": "0x3"},
        {"int": "0xb"},
        {"int": tag},
    ]
    assert (
        evidence.fingerprint
        == hashlib.sha256(
            b"codeveridra.graph-evidence.sha256/1\0" + content_bytes
        ).hexdigest()
    )
    encoded = canonical_graph_evidence_v1(evidence)
    decoded = decode_graph_evidence_v1(encoded)
    assert decoded.content == evidence.content
    assert decoded.content.producer_config.runtime.version == (3, 11, patch)
    with pytest.raises(ValueError):
        decode_graph_evidence_v1(encoded + b"\n")


def test_synthetic_runtime_difference_changes_content_digest_and_rejects_replay():
    from src.knowledge_graph.consumer_contract import (
        canonical_graph_evidence_v1,
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )

    first, second = (synthetic_empty_evidence((3, 11, patch)) for patch in (9, 18))
    assert canonical_value_bytes(first.content) != canonical_value_bytes(second.content)
    assert first.fingerprint != second.fingerprint
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(second))
    # Tests comparison rejection only, not independent source provenance.
    with pytest.raises(ValueError, match="canonical content"):
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=first)


def test_explicit_codec_registry_covers_every_approved_record_field():
    from dataclasses import fields

    from src.knowledge_graph.consumer_contract import _RECORD_TYPES
    from src.knowledge_graph.consumer_serialization import _RECORD_FIELDS

    assert set(_RECORD_FIELDS) == set(_RECORD_TYPES)
    for cls, names in _RECORD_FIELDS.items():
        assert set(names) == {field.name for field in fields(cls)}
        assert len(names) == len(set(names))


def test_complete_codec_preserves_structural_callee_constant_atoms():
    from src.knowledge_graph.consumer_contract import build_graph_evidence_v1
    from src.knowledge_graph.consumer_serialization import canonical_graph_evidence_v1
    from tests.knowledge_graph.test_graph_evidence_builder import producers

    graph, parsed, config = producers(
        [("app.py", "factory(1e999, -0.0, 2j, b'\\xff', ..., '\\ud800')()")]
    )
    evidence = build_graph_evidence_v1(graph, parsed, producer_config=config)
    wire = json.loads(canonical_graph_evidence_v1(evidence))
    outer = wire["content"]["records"][0]["call"]
    assert outer["selector"]["target_kind"] == "complex"
    args = outer["selector"]["structural_ast"]["fields"]["args"]
    assert args[0]["fields"]["value"] == {"float": {"bits": "7ff0000000000000"}}
    assert args[3]["fields"]["value"] == {"bytes": "ff"}
    assert args[4]["fields"]["value"] == {"ellipsis": None}
    assert args[5]["fields"]["value"] == {"str": "eda080"}
    assert canonical_graph_evidence_v1(evidence) == canonical_graph_evidence_v1(
        evidence
    )
