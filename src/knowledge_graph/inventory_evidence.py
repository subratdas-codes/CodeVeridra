"""Exact closed inventory registry and trusted S1/S2 inventory conversions."""

from types import MappingProxyType

from src.ingestion.snapshot import (
    ContentSkip,
    IngestionResult,
    IngestionStats,
    PythonEntry,
    SkippedEntry,
)
from src.knowledge_graph.consumer_contract import (
    ContentSkipV1,
    DiscoverySkipV1,
    FileV1,
    FrozenMap,
    InputSizeExceededV1,
    InventoryStatusV1,
    PythonEntryV1,
    RejectedFileV1,
    RevisionV1,
    SyntaxDiagnosticV1,
    TraversalLimitExceededV1,
)
from src.parsing.python_ast import (
    InputSizeExceeded,
    RejectedFile,
    SnapshotParseResult,
    SyntaxDiagnostic,
    TraversalLimitExceeded,
    _validate_snapshot,
)
from src.parsing.symbols import _rejection_category, extract_snapshot_symbols

INVENTORY_RECORD_FIELDS = MappingProxyType(
    {
        SyntaxDiagnosticV1: ("kind", "lineno", "offset", "end_lineno", "end_offset"),
        InputSizeExceededV1: ("characters", "max_characters"),
        TraversalLimitExceededV1: ("budget", "limit"),
        RejectedFileV1: ("source_file_id", "reason", "visited_nodes"),
        PythonEntryV1: ("path", "mode", "blob_id"),
        DiscoverySkipV1: ("path_bytes", "reason"),
        ContentSkipV1: ("entry", "reason_code"),
    }
)
INVENTORY_WIRE_TAGS = MappingProxyType(
    {
        SyntaxDiagnosticV1: "s2.syntax-diagnostic/1",
        InputSizeExceededV1: "s2.input-size-exceeded/1",
        TraversalLimitExceededV1: "s2.traversal-limit-exceeded/1",
        RejectedFileV1: "s2.rejected-file/1",
        PythonEntryV1: "s1.python-entry/1",
        DiscoverySkipV1: "s1.discovery-skip/1",
        ContentSkipV1: "s1.content-skip/1",
    }
)
_REASON_TYPES = {
    SyntaxDiagnostic: SyntaxDiagnosticV1,
    InputSizeExceeded: InputSizeExceededV1,
    TraversalLimitExceeded: TraversalLimitExceededV1,
}


def convert_rejected_file_v1(
    value: RejectedFile, *, revision: RevisionV1
) -> RejectedFileV1:
    if type(value) is not RejectedFile or type(revision) is not RevisionV1:
        raise TypeError("Expected native rejection and explicit pinned revision")
    file = FileV1.from_shared(value.source_file)
    if file.revision != revision:
        raise ValueError("Cross-revision parser rejection")
    category = _rejection_category(value)
    if category is SyntaxDiagnostic and file.line_count == 0:
        raise ValueError("Syntax rejection requires nonempty source")
    if type(value.reason) not in _REASON_TYPES:
        raise TypeError("Unknown parser rejection record")
    cls = _REASON_TYPES[type(value.reason)]
    reason = cls(
        **{name: getattr(value.reason, name) for name in INVENTORY_RECORD_FIELDS[cls]}
    )
    return RejectedFileV1(file.file_id, reason, value.visited_nodes)


def convert_discovery_skip_v1(value: SkippedEntry) -> DiscoverySkipV1:
    if type(value) is not SkippedEntry:
        raise TypeError("Expected native discovery skip")
    return DiscoverySkipV1(value.path_bytes, value.reason)


def convert_content_skip_v1(
    value: ContentSkip, *, revision: RevisionV1
) -> ContentSkipV1:
    if (
        type(value) is not ContentSkip
        or type(value.entry) is not PythonEntry
        or type(revision) is not RevisionV1
    ):
        raise TypeError("Expected native content skip/tree entry and revision")
    entry = PythonEntryV1(value.entry.path, value.entry.mode, value.entry.blob_id)
    if len(entry.blob_id) != len(revision.commit):
        raise ValueError("Blob format disagrees with pinned repository revision")
    return ContentSkipV1(entry, value.reason_code)


def build_inventory_status_v1(
    source: IngestionResult, parsed: SnapshotParseResult
) -> InventoryStatusV1:
    """Validate actual admitted/skipped partition and parser rejection accounting.

    This does not verify Git again or authenticate external parser decisions.
    Producer order survives; decoded UTF-8 size is not substituted for raw bytes.
    """
    if type(source) is not IngestionResult or type(parsed) is not SnapshotParseResult:
        raise TypeError("Expected native pinned S1/S2 outputs")
    if type(source.stats) is not IngestionStats:
        raise TypeError("Expected native ingestion statistics")
    revision = RevisionV1.from_shared(source.revision)
    if RevisionV1.from_shared(parsed.revision) != revision:
        raise ValueError("Cross-revision inventory handoff")
    _validate_snapshot(source)
    symbols = extract_snapshot_symbols(parsed)  # Existing rejection/statistics rules.
    if (
        source.discovery_skips != parsed.discovery_skips
        or source.content_skips != parsed.content_skips
    ):
        raise ValueError("S1/S2 omission inventories disagree")
    files = {}
    for shared in (
        *symbols.successful_files,
        *(r.source_file for r in symbols.rejected_files),
    ):
        value = FileV1.from_shared(shared)
        if value.revision != revision or value.file_id in files:
            raise ValueError("Invalid or duplicate admitted file")
        files[value.file_id] = value
    supplied = {fid: FileV1.from_shared(file) for fid, file in source.files.items()}
    if supplied != files:
        raise ValueError("S1/S2 admitted file inventories disagree")
    result = InventoryStatusV1(
        tuple(f.file_id for f in symbols.successful_files),
        tuple(
            convert_rejected_file_v1(r, revision=revision)
            for r in symbols.rejected_files
        ),
        tuple(convert_discovery_skip_v1(s) for s in source.discovery_skips),
        tuple(
            convert_content_skip_v1(s, revision=revision) for s in source.content_skips
        ),
    )
    skipped = {s.path_bytes for s in result.discovery_skips} | {
        s.entry.path.encode("utf-8") for s in result.content_skips
    }
    paths = [f.path.encode("utf-8") for f in files.values()]
    if len(set(paths)) != len(paths) or any(path in skipped for path in paths):
        raise ValueError("Admitted/skipped path overlap or duplicate path")
    expected = {
        "eligible_files": len(files) + len(result.content_skips),
        "accepted_files": len(files),
        "discovery_skips": len(result.discovery_skips),
        "content_skips": len(result.content_skips),
    }
    for name in (*expected, "accepted_bytes"):
        actual = getattr(source.stats, name)
        if (
            type(actual) is not int
            or actual < 0
            or (name in expected and actual != expected[name])
        ):
            raise ValueError("Ingestion statistics contradict inventory")
    return result


def inventory_record_from_value_v1(value: FrozenMap):
    """Decode only the seven closed typed inventory records, not graph envelopes.

    Structural validity grants no semantic authenticity. Raw paths use the same
    approved byte atom decoder as AST bytes; they are never replacement-decoded.
    """
    from src.knowledge_graph.consumer_serialization import (
        canonical_value_bytes,
        decode_atom_v1,
    )

    if type(value) is not FrozenMap or type(value.get("tag")) is not str:
        raise TypeError("Expected immutable tagged inventory record")
    canonical_value_bytes(value)  # Enforce the ordinary canonical value domain.
    classes = {tag: cls for cls, tag in INVENTORY_WIRE_TAGS.items()}
    if value["tag"] not in classes:
        raise ValueError("Unknown inventory wire tag")
    cls = classes[value["tag"]]
    names = INVENTORY_RECORD_FIELDS[cls]
    if set(value) != {"tag", *names}:
        raise ValueError("Missing or unknown inventory wire fields")
    args = {name: value[name] for name in names}
    if cls is DiscoverySkipV1:
        args["path_bytes"] = decode_atom_v1(args["path_bytes"])
    elif cls is RejectedFileV1:
        args["reason"] = inventory_record_from_value_v1(args["reason"])
    elif cls is ContentSkipV1:
        args["entry"] = inventory_record_from_value_v1(args["entry"])
    return cls(**args)
