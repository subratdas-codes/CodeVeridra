"""Immutable S5 handoff; shared graph projections are detached and explicit."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from types import MappingProxyType

from pydantic import BaseModel

from src.ingestion.snapshot import (
    ContentSkip,
    IngestionResult,
    IngestionStats,
    PythonEntry,
    SkippedEntry,
)
from src.knowledge_graph.relationships import (
    GraphRelationshipInventory,
    NonrepresentableRelationship,
    RelationshipIdentity,
    RepresentedRelationship,
    build_graph_relationships,
)
from src.parsing.python_ast import _validate_snapshot
from src.schemas.graph import GraphRelationship
from src.schemas.repository import CommitRef, SourceFile, SourceID


@dataclass(frozen=True)
class SharedGraphProjection:
    """Disposable shared-model copies, never the authoritative snapshot.

    Even a complete projection does not model runtime execution. Inspect the
    snapshot records for lexical ancestry and original resolver provenance.
    """

    relationships: tuple[GraphRelationship, ...]
    omitted_identities: tuple[RelationshipIdentity, ...]

    @property
    def complete(self) -> bool:
        return not self.omitted_identities


@dataclass(frozen=True)
class GraphSnapshot:
    """Read-only handoff for S6, retrieval and evidence verification.

    Construct with build_graph_snapshot, not this unchecked record constructor.
    inventory carries files (including rejected files), symbols, nodes, original
    associations, guard contexts, omissions and all relationship records. Use
    records for complete accounting; project_shared explicitly reports omissions.
    None execution guards remain distinct from an empty guard tuple. Empty
    guards do not imply execution. No graph traversal or persistence is provided.
    Factory-built snapshots also retain detached original S1 information; the
    ingestion accessor returns a fresh validated producer record on each read.
    """

    inventory: GraphRelationshipInventory
    source_texts: Mapping[SourceID, str]
    by_identity: Mapping[
        RelationshipIdentity, RepresentedRelationship | NonrepresentableRelationship
    ]
    # Optional and keyword-only for existing three-argument constructors. Exclude
    # from equality to preserve the existing native graph comparison semantics.
    _ingestion: IngestionResult | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )

    @property
    def ingestion(self) -> IngestionResult:
        """Fresh original S1 values; no byte counts reconstructed from text.

        Internal maps are owned/read-only; shared models, skip records and stats
        are freshly reconstructed on access. Immutable strings/bytes are shared.
        Legacy unchecked snapshots lack this handoff and must be rebuilt through
        build_graph_snapshot. This does not authenticate externally supplied S1.
        """
        if self._ingestion is None:
            raise ValueError("Original ingestion handoff unavailable; rebuild snapshot")
        source = _copy_ingestion(self._ingestion)
        nodes = self.inventory.node_inventory
        if (
            source.revision != self.revision
            or source.files != self.files
            or source.source_texts != self.source_texts
            or source.discovery_skips != nodes.discovery_skips
            or source.content_skips != nodes.content_skips
        ):
            raise ValueError("Retained ingestion disagrees with graph snapshot")
        return source

    @property
    def revision(self):
        return self.inventory.node_inventory.revision

    @property
    def nodes(self):
        return self.inventory.node_inventory.nodes

    @property
    def files(self):
        return self.inventory.node_inventory.files

    @property
    def symbols(self):
        return self.inventory.node_inventory.symbols

    @property
    def records(self):
        return self.inventory.records

    def project_shared(self) -> SharedGraphProjection:
        """Return fresh mutable shared models; their mutation is isolated."""
        return SharedGraphProjection(
            tuple(record.value.to_shared() for record in self.inventory.represented),
            tuple(record.identity for record in self.inventory.nonrepresentable),
        )


def _isolate(value, memo):
    """Copy container boundaries once, retaining safe immutable producer values.

    This deliberately rejects mutable model fields rather than silently changing
    shared contracts. Direct S1-S5 producer models contain immutable fields;
    GraphRelationship list fields exist only in detached projections.
    """
    key = id(value)
    if key in memo:
        return memo[key]
    if value is None or isinstance(value, (str, bytes, int, float, bool, Enum)):
        return value
    if isinstance(value, Mapping):
        result = MappingProxyType(
            {_isolate(k, memo): _isolate(v, memo) for k, v in value.items()}
        )
    elif type(value) is tuple:
        copied = tuple(_isolate(item, memo) for item in value)
        result = value if all(a is b for a, b in zip(value, copied)) else copied
    elif isinstance(value, BaseModel):
        if not value.model_config.get("frozen"):
            raise TypeError("Snapshot requires frozen shared models")
        for name in type(value).model_fields:
            original = getattr(value, name)
            if _isolate(original, memo) is not original:
                raise TypeError("Mutable shared-model field in snapshot")
        result = value
    elif is_dataclass(value) and value.__dataclass_params__.frozen:
        updates = {
            field.name: _isolate(getattr(value, field.name), memo)
            for field in fields(value)
        }
        result = (
            value
            if all(getattr(value, name) is item for name, item in updates.items())
            else replace(value, **updates)
        )
    else:
        raise TypeError("Mutable or unsupported snapshot field")
    memo[key] = result
    return result


def _copy_ingestion(source: IngestionResult) -> IngestionResult:
    """Own only known S1 fields; validate retained facts, not encoded-byte history.

    Frozen S1 dataclasses can contain caller-owned mappings. SourceFile and
    CommitRef have frozen scalar/nested-frozen fields, but are reconstructed for
    detached ownership anyway. No mutable list/model/AST is retained here.
    Native skip reason strings are preserved, not migrated to a wire registry.
    """
    if type(source) is not IngestionResult or type(source.revision) is not CommitRef:
        raise TypeError("Expected original typed ingestion result and revision")
    if not isinstance(source.files, Mapping) or not isinstance(
        source.source_texts, Mapping
    ):
        raise TypeError("Expected ingestion file/text mappings")
    revision = CommitRef(repo_id=source.revision.repo_id, commit=source.revision.commit)
    files = {}
    for key, original in source.files.items():
        if type(key) is not str:
            raise TypeError("Expected exact source ID mapping keys")
        if type(original) is not SourceFile or type(original.revision) is not CommitRef:
            raise TypeError("Expected typed ingestion source file/revision")
        files[key] = SourceFile(
            file_id=original.file_id,
            revision=CommitRef(
                repo_id=original.revision.repo_id, commit=original.revision.commit
            ),
            path=original.path,
            line_count=original.line_count,
        )
    for skips in (source.discovery_skips, source.content_skips):
        if type(skips) is not tuple:
            raise TypeError("Expected immutable original skip sequences")
    discovery = []
    for skip in source.discovery_skips:
        if (
            type(skip) is not SkippedEntry
            or type(skip.path_bytes) is not bytes
            or type(skip.reason) is not str
            or not skip.reason
        ):
            raise TypeError("Invalid original discovery skip")
        discovery.append(SkippedEntry(skip.path_bytes, skip.reason))
    content = []
    for skip in source.content_skips:
        if (
            type(skip) is not ContentSkip
            or type(skip.entry) is not PythonEntry
            or type(skip.reason_code) is not str
            or not skip.reason_code
        ):
            raise TypeError("Invalid original content skip")
        entry = skip.entry
        if any(
            type(value) is not str for value in (entry.path, entry.mode, entry.blob_id)
        ):
            raise TypeError("Invalid original Python tree entry fields")
        content.append(
            ContentSkip(
                PythonEntry(entry.path, entry.mode, entry.blob_id), skip.reason_code
            )
        )
    if type(source.stats) is not IngestionStats:
        raise TypeError("Expected original ingestion statistics")
    stats_values = {
        f.name: getattr(source.stats, f.name) for f in fields(IngestionStats)
    }
    if any(type(value) is not int or value < 0 for value in stats_values.values()):
        raise ValueError("Invalid ingestion count or byte statistic")
    stats = IngestionStats(**stats_values)
    if (
        stats.eligible_files != len(files) + len(content)
        or stats.accepted_files != len(files)
        or stats.discovery_skips != len(discovery)
        or stats.content_skips != len(content)
        or (not files and stats.accepted_bytes != 0)
        or (stats.accepted_bytes == 0 and any(source.source_texts.values()))
    ):
        raise ValueError("Original ingestion statistics contradict inventory")
    result = IngestionResult(
        revision,
        MappingProxyType(files),
        MappingProxyType(dict(source.source_texts)),
        tuple(discovery),
        tuple(content),
        stats,
    )
    if any(type(key) is not str for key in result.source_texts):
        raise TypeError("Expected exact source text mapping keys")
    _validate_snapshot(result)  # Existing identity, revision, text and line rules.
    return result


def build_graph_snapshot(
    inventory: GraphRelationshipInventory, source: IngestionResult
) -> GraphSnapshot:
    """Validate, account and isolate one pinned S5.4 handoff atomically.

    Trust original pinned text, retained AST-derived contexts and direct S4
    resolver semantics. External/persisted decisions need independent semantic
    replay or equivalent authentication before entering this pipeline.

    Reuse one S5.4 structural validation pass (including its S5.3 validation),
    comparing every supplied record against its canonical construction. No
    separate endpoint/span/guard validation loops, parsing, resolver execution,
    mutable working-tree reads or predicate evaluation are performed here.
    This cannot independently authenticate arbitrary ASTs or resolver decisions.

    Time/memory: S5.4 validation costs plus O(V + R + H + T) for indexing,
    comparison and memoized isolation, where H includes retained contexts/guards
    and T target/provenance entries. Source strings are shared, mapping containers
    copied. S5.3 includes node sorting; there is no new hard resource guarantee.
    Original S1 ownership and ingestion reads additionally copy O(F + S) file/skip
    records and scan O(L) decoded source characters to validate line counts.
    Encoded-byte statistics are preserved, never derived from that decoded text.
    """
    if not isinstance(inventory, GraphRelationshipInventory):
        raise TypeError("Expected validated relationship inventory")
    if type(inventory.records) is not tuple:
        raise TypeError("Expected immutable relationship records")
    owned_source = _copy_ingestion(source)
    supplied = {}
    for record in inventory.records:
        if not isinstance(
            record, (RepresentedRelationship, NonrepresentableRelationship)
        ):
            raise TypeError("Invalid relationship record")
        if record.identity in supplied:
            raise ValueError("Duplicate relationship occurrence identity")
        supplied[record.identity] = record
    canonical = build_graph_relationships(inventory.node_inventory, owned_source)
    if len(canonical.records) != len(supplied) or any(
        supplied.get(record.identity) != record for record in canonical.records
    ):
        raise ValueError("Incomplete or inconsistent relationship accounting")
    # Use supplied records after validation, preserving original provenance and
    # occurrence objects; normalize only their order to the canonical producer.
    ordered = replace(
        inventory, records=tuple(supplied[r.identity] for r in canonical.records)
    )
    try:
        isolated = _isolate(ordered, {})
    except RecursionError as error:
        raise ValueError("Snapshot nesting exceeds isolation limits") from error
    return GraphSnapshot(
        isolated,
        owned_source.source_texts,
        MappingProxyType({record.identity: record for record in isolated.records}),
        _ingestion=owned_source,
    )
