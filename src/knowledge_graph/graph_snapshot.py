"""Immutable S5 handoff; shared graph projections are detached and explicit."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from types import MappingProxyType

from pydantic import BaseModel

from src.ingestion.snapshot import IngestionResult
from src.knowledge_graph.relationships import (
    GraphRelationshipInventory,
    NonrepresentableRelationship,
    RelationshipIdentity,
    RepresentedRelationship,
    build_graph_relationships,
)
from src.schemas.graph import GraphRelationship
from src.schemas.repository import SourceID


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
    """

    inventory: GraphRelationshipInventory
    source_texts: Mapping[SourceID, str]
    by_identity: Mapping[
        RelationshipIdentity, RepresentedRelationship | NonrepresentableRelationship
    ]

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
    """
    if not isinstance(inventory, GraphRelationshipInventory):
        raise TypeError("Expected validated relationship inventory")
    if type(inventory.records) is not tuple:
        raise TypeError("Expected immutable relationship records")
    supplied = {}
    for record in inventory.records:
        if not isinstance(
            record, (RepresentedRelationship, NonrepresentableRelationship)
        ):
            raise TypeError("Invalid relationship record")
        if record.identity in supplied:
            raise ValueError("Duplicate relationship occurrence identity")
        supplied[record.identity] = record
    canonical = build_graph_relationships(inventory.node_inventory, source)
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
        MappingProxyType(dict(source.source_texts)),
        MappingProxyType({record.identity: record for record in isolated.records}),
    )
