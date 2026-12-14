"""Closed inventory registry, exact bytes and original processing limitations."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry
from src.knowledge_graph.consumer_contract import (
    ContentSkipV1,
    DiscoverySkipV1,
    FrozenMap,
    InputSizeExceededV1,
    InventoryStatusV1,
    PythonEntryV1,
    RejectedFileV1,
    RevisionV1,
    SyntaxDiagnosticV1,
    TraversalLimitExceededV1,
)
from src.knowledge_graph.consumer_serialization import canonical_value_bytes
from src.knowledge_graph.inventory_evidence import (
    INVENTORY_WIRE_TAGS,
    build_inventory_status_v1,
    convert_content_skip_v1,
    convert_discovery_skip_v1,
    convert_rejected_file_v1,
    inventory_record_from_value_v1,
)
from src.parsing.python_ast import (
    RejectedFile,
    SnapshotParsePolicy,
    SyntaxDiagnostic,
    parse_snapshot,
)
from tests.parsing.test_dependency_resolution import snapshot


def entry():
    return PythonEntryV1("bad.py", "100644", "a" * 40)


SYNTAX_BYTES = b'{"end_lineno":null,"end_offset":-2,"kind":"SyntaxError","lineno":null,"offset":-1,"tag":"s2.syntax-diagnostic/1"}'
ENTRY_BYTES = (
    b'{"blob_id":"'
    + b"a" * 40
    + b'","mode":"100644","path":"bad.py","tag":"s1.python-entry/1"}'
)


@pytest.mark.parametrize(
    "record,expected",
    [
        (SyntaxDiagnosticV1("SyntaxError", None, -1, None, -2), SYNTAX_BYTES),
        (
            InputSizeExceededV1(2, 1),
            b'{"characters":2,"max_characters":1,"tag":"s2.input-size-exceeded/1"}',
        ),
        (
            TraversalLimitExceededV1("max_nodes", 1),
            b'{"budget":"max_nodes","limit":1,"tag":"s2.traversal-limit-exceeded/1"}',
        ),
        (
            RejectedFileV1(
                "f" * 32, SyntaxDiagnosticV1("SyntaxError", None, -1, None, -2), 0
            ),
            b'{"reason":'
            + SYNTAX_BYTES
            + b',"source_file_id":"'
            + b"f" * 32
            + b'","tag":"s2.rejected-file/1","visited_nodes":0}',
        ),
        (entry(), ENTRY_BYTES),
        (
            DiscoverySkipV1(b"bad\xff.py", "invalid_utf8"),
            b'{"path_bytes":{"bytes":"626164ff2e7079"},"reason":"invalid_utf8","tag":"s1.discovery-skip/1"}',
        ),
        (
            ContentSkipV1(entry(), "binary_content"),
            b'{"entry":'
            + ENTRY_BYTES
            + b',"reason_code":"binary_content","tag":"s1.content-skip/1"}',
        ),
    ],
)
def test_every_exact_inventory_wire_tag_and_independent_bytes(record, expected):
    assert canonical_value_bytes(record) == expected
    assert inventory_record_from_value_v1(FrozenMap(json.loads(expected))) == record
    assert (
        canonical_value_bytes(
            inventory_record_from_value_v1(FrozenMap(json.loads(expected)))
        )
        == expected
    )


def test_registry_is_closed_and_has_exactly_seven_tags():
    assert set(INVENTORY_WIRE_TAGS.values()) == {
        "s2.syntax-diagnostic/1",
        "s2.input-size-exceeded/1",
        "s2.traversal-limit-exceeded/1",
        "s2.rejected-file/1",
        "s1.python-entry/1",
        "s1.discovery-skip/1",
        "s1.content-skip/1",
    }
    with pytest.raises(TypeError):
        INVENTORY_WIRE_TAGS[object] = "unknown"


@pytest.mark.parametrize("kind", ["SyntaxError", "IndentationError", "TabError"])
def test_native_syntax_kinds_nullable_signed_coordinates_and_detachment(kind):
    source = snapshot([("bad.py", "if :\n")])
    file = next(iter(source.files.values()))
    reason = SyntaxDiagnostic(kind, None, -1, None, -2)
    result = convert_rejected_file_v1(
        RejectedFile(file, reason, 0), revision=RevisionV1.from_shared(source.revision)
    )
    assert result.reason == SyntaxDiagnosticV1(kind, None, -1, None, -2)
    before = canonical_value_bytes(result)
    object.__setattr__(reason, "offset", 999)
    assert canonical_value_bytes(result) == before


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b"bad\xff.py", "invalid_utf8"),
        (b"bad\\name.py", "unsupported_path"),
        (b"link.py", "symlink"),
        (b"subrepo", "submodule"),
        (b"vendor/lib.py", "excluded_directory"),
        (b"notes.txt", "extension"),
    ],
)
def test_every_discovery_reason_preserves_raw_bytes(raw, reason):
    record = convert_discovery_skip_v1(SkippedEntry(raw, reason))
    assert record.path_bytes == raw and record.reason == reason
    encoded = json.loads(canonical_value_bytes(record))
    assert encoded["path_bytes"] == {"bytes": raw.hex()}
    assert inventory_record_from_value_v1(FrozenMap(encoded)) == record


@pytest.mark.parametrize(
    "reason",
    ["blob_too_large", "binary_content", "invalid_encoding", "unsupported_codec"],
)
def test_every_content_reason_and_blob_format(reason):
    native = ContentSkip(PythonEntry("bad.py", "100755", "a" * 40), reason)
    record = convert_content_skip_v1(native, revision=RevisionV1("repo", "1" * 40))
    assert record.entry.mode == "100755" and record.reason_code == reason
    with pytest.raises(ValueError, match="format"):
        convert_content_skip_v1(native, revision=RevisionV1("repo", "1" * 64))


@pytest.mark.parametrize(
    "policy,category",
    [
        (SnapshotParsePolicy(max_characters=1), InputSizeExceededV1),
        (SnapshotParsePolicy(max_nodes=1), TraversalLimitExceededV1),
        (SnapshotParsePolicy(max_depth=1), TraversalLimitExceededV1),
    ],
)
def test_actual_size_and_traversal_inventory_constraints(policy, category):
    source = snapshot([("bad.py", "x = 1\n")])
    parsed = parse_snapshot(source, policy)
    status = build_inventory_status_v1(source, parsed)
    assert status.successful_file_ids == () and len(status.rejected_files) == 1
    assert type(status.rejected_files[0].reason) is category
    assert status.rejected_files[0].source_file_id == source.revision.file_id_for(
        "bad.py"
    )


def test_inventory_order_detachment_and_exact_empty_status_bytes():
    source = snapshot([("b.py", "if :\n"), ("a.py", "x=1\n"), ("c.py", "if :\n")])
    parsed = parse_snapshot(source)
    status = build_inventory_status_v1(source, parsed)
    assert status.successful_file_ids == (source.revision.file_id_for("a.py"),)
    assert tuple(r.source_file_id for r in status.rejected_files) == tuple(
        source.revision.file_id_for(p) for p in ("b.py", "c.py")
    )
    before = canonical_value_bytes(status)
    source.files.clear()
    assert canonical_value_bytes(status) == before
    with pytest.raises(FrozenInstanceError):
        status.rejected_files[0].visited_nodes = 9
    assert (
        canonical_value_bytes(InventoryStatusV1((), (), (), ()))
        == b'{"content_skips":[],"discovery_skips":[],"rejected_files":[],"successful_file_ids":[]}'
    )
    empty = snapshot([])
    assert build_inventory_status_v1(empty, parse_snapshot(empty)) == InventoryStatusV1(
        (), (), (), ()
    )


def test_immutable_status_does_not_sort_original_inventory_order():
    status = InventoryStatusV1(
        ("b" * 32, "a" * 32),
        (),
        (
            DiscoverySkipV1(b"z.txt", "extension"),
            DiscoverySkipV1(b"a.txt", "extension"),
        ),
        (),
    )
    encoded = json.loads(canonical_value_bytes(status))
    assert encoded["successful_file_ids"] == ["b" * 32, "a" * 32]
    assert [s["path_bytes"]["bytes"] for s in encoded["discovery_skips"]] == [
        "7a2e747874",
        "612e747874",
    ]


@pytest.mark.parametrize(
    "cls,args",
    [
        (SyntaxDiagnosticV1, ("Unknown", None, None, None, None)),
        (SyntaxDiagnosticV1, ("SyntaxError", True, None, None, None)),
        (InputSizeExceededV1, (1, 1)),
        (InputSizeExceededV1, (1, -1)),
        (InputSizeExceededV1, (True, 0)),
        (TraversalLimitExceededV1, ("other", 1)),
        (TraversalLimitExceededV1, ("max_nodes", 0)),
        (
            RejectedFileV1,
            ("f" * 32, SyntaxDiagnosticV1("SyntaxError", None, None, None, None), 1),
        ),
        (RejectedFileV1, ("f" * 32, TraversalLimitExceededV1("max_nodes", 2), 1)),
        (RejectedFileV1, ("f" * 32, TraversalLimitExceededV1("max_depth", 1), 2)),
        (RejectedFileV1, ("f" * 32, object(), 0)),
        (PythonEntryV1, ("../bad.py", "100644", "a" * 40)),
        (PythonEntryV1, ("bad.txt", "100644", "a" * 40)),
        (PythonEntryV1, ("bad.py", "120000", "a" * 40)),
        (PythonEntryV1, ("bad.py", "100644", "0" * 40)),
        (DiscoverySkipV1, (b"bad.py", "unknown")),
        (DiscoverySkipV1, (b"bad.py", "invalid_utf8")),
        (DiscoverySkipV1, (b"bad\xff.py", "symlink")),
        (DiscoverySkipV1, (b"bad.py", "unsupported_path")),
        (DiscoverySkipV1, (b"bad\\name.py", "symlink")),
        (DiscoverySkipV1, (b"bad.py", "extension")),
        (DiscoverySkipV1, (b"../bad.py", "unsupported_path")),
        (DiscoverySkipV1, (b"bad\x00.py", "symlink")),
        (DiscoverySkipV1, (bytearray(b"bad.py"), "symlink")),
        (ContentSkipV1, (entry(), "unknown")),
    ],
)
def test_malformed_inventory_records_rejected(cls, args):
    with pytest.raises((TypeError, ValueError)):
        cls(*args)


@pytest.mark.parametrize(
    "payload",
    [
        {"tag": "unknown/1"},
        {"tag": "s1.python-entry/2"},
        {"tag": "s1.python-entry/1", "path": "a.py"},
        {
            "tag": "s2.input-size-exceeded/1",
            "characters": 2,
            "max_characters": 1,
            "extra": 0,
        },
        {
            "tag": "s1.discovery-skip/1",
            "path_bytes": {"bytes": "FF"},
            "reason": "invalid_utf8",
        },
        {
            "tag": "s1.discovery-skip/1",
            "path_bytes": {"str": "61"},
            "reason": "symlink",
        },
        {
            "tag": "s2.rejected-file/1",
            "source_file_id": "f" * 32,
            "reason": {"tag": "unknown"},
            "visited_nodes": 0,
        },
        {"tag": "s2.input-size-exceeded/1", "characters": 2**53, "max_characters": 0},
    ],
)
def test_wire_unknown_tags_fields_and_malformed_atoms_rejected(payload):
    with pytest.raises((TypeError, ValueError)):
        inventory_record_from_value_v1(FrozenMap(payload))


@pytest.mark.parametrize("mode", ["ids", "paths", "types"])
def test_contradictory_status_rejected(mode):
    with pytest.raises((TypeError, ValueError)):
        if mode == "ids":
            InventoryStatusV1(
                ("f" * 32,),
                (RejectedFileV1("f" * 32, InputSizeExceededV1(2, 1), 0),),
                (),
                (),
            )
        elif mode == "paths":
            InventoryStatusV1(
                (),
                (),
                (DiscoverySkipV1(b"bad.py", "symlink"),),
                (ContentSkipV1(entry(), "binary_content"),),
            )
        else:
            InventoryStatusV1([], (), (), ())


@pytest.mark.parametrize(
    "fault", ["revision", "count", "raw_bytes", "files", "skip_overlap"]
)
def test_native_inventory_contradictions_rejected(fault):
    source = snapshot([("good.py", "x=1\n")])
    parsed = parse_snapshot(source)
    if fault == "revision":
        parsed = replace(
            parsed, revision=parsed.revision.model_copy(update={"commit": "b" * 40})
        )
    elif fault == "count":
        source = replace(source, stats=replace(source.stats, eligible_files=2))
    elif fault == "raw_bytes":
        source = replace(source, stats=replace(source.stats, accepted_bytes=True))
    elif fault == "files":
        source = replace(source, files={})
    else:
        skips = (SkippedEntry(b"good.py", "symlink"),)
        source, parsed = (
            replace(source, discovery_skips=skips),
            replace(parsed, discovery_skips=skips),
        )
    with pytest.raises((TypeError, ValueError)):
        build_inventory_status_v1(source, parsed)
