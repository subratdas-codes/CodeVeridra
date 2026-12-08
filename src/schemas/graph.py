"""Graph contracts for static source analysis within a single repository snapshot."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.code import CodeSymbol, ExecutionCondition
from src.schemas.repository import (
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)


class NodeKind(StrEnum):
    FILE = "file"
    SYMBOL = "symbol"


class GraphNode(BaseModel):
    """The node reuses its backing file or symbol ID."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    node_id: SourceID
    kind: NodeKind = Field(strict=False)


class RelationKind(StrEnum):
    DEFINES = "defines"
    CALLS = "calls"
    IMPORTS = "imports"


class Resolution(StrEnum):
    RESOLVED = "resolved"
    UNCERTAIN = "uncertain"
    UNRESOLVED = "unresolved"


class GraphRelationship(BaseModel):
    """One source occurrence. Keep occurrences in order, including identical records.

    Conditions are outermost first. An empty list means no guards were recorded.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, revalidate_instances="always"
    )

    source_id: SourceID
    kind: RelationKind = Field(strict=False)
    site: SourceLocation
    target_text: str = Field(pattern=r"\S")
    resolution: Resolution = Field(strict=False)
    target_id: SourceID | None = None
    candidate_ids: list[SourceID] = Field(default_factory=list)
    conditions: list[ExecutionCondition] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_resolution(self) -> Self:
        if (self.target_id is not None) != (self.resolution == Resolution.RESOLVED):
            raise ValueError(
                "only a resolved relationship requires and permits target_id"
            )
        if bool(self.candidate_ids) != (self.resolution == Resolution.UNCERTAIN):
            raise ValueError(
                "only an uncertain relationship requires and permits candidate_ids"
            )
        if len(self.candidate_ids) != len(set(self.candidate_ids)):
            raise ValueError("candidate_ids must be distinct")
        return self


def validate_node(
    node: GraphNode,
    *,
    files: Mapping[SourceID, SourceFile],
    symbols: Mapping[SourceID, CodeSymbol],
) -> SourceFile:
    """Validate a node against the ID-indexed records and return its containing file."""
    symbol = None
    if node.kind == NodeKind.SYMBOL:
        symbol = symbols.get(node.node_id)
        if symbol is None or symbol.symbol_id != node.node_id:
            raise ValueError("symbol node requires a matching symbol record")
        file_id = symbol.location.file_id
    else:
        file_id = node.node_id
    source_file = files.get(file_id)
    if source_file is None or source_file.file_id != file_id:
        raise ValueError("node requires a matching file record")
    if symbol is not None:
        validate_location(symbol.location, source_file)
    return source_file


def validate_relationship(
    relationship: GraphRelationship,
    *,
    nodes: Mapping[SourceID, GraphNode],
    files: Mapping[SourceID, SourceFile],
    symbols: Mapping[SourceID, CodeSymbol],
) -> None:
    """Check one occurrence against indexed nodes, backing records, and file bounds."""

    def find_node(node_id: SourceID) -> GraphNode:
        node = nodes.get(node_id)
        if node is None or node.node_id != node_id:
            raise ValueError(f"missing or misindexed graph node: {node_id}")
        return node

    # Pydantic's frozen models still contain mutable lists. Recheck them at handoff.
    relationship = GraphRelationship.model_validate(relationship)
    source_file = validate_node(
        find_node(relationship.source_id), files=files, symbols=symbols
    )
    validate_location(relationship.site, source_file)
    for condition in relationship.conditions:
        validate_location(condition.location, source_file)

    targets = (
        [relationship.target_id]
        if relationship.target_id is not None
        else relationship.candidate_ids
    )
    for target_id in targets:
        target = find_node(target_id)
        target_file = validate_node(target, files=files, symbols=symbols)
        if target_file.revision != source_file.revision:
            raise ValueError("relationship crosses repository snapshots")
        if (
            relationship.kind in (RelationKind.DEFINES, RelationKind.CALLS)
            and target.kind != NodeKind.SYMBOL
        ):
            raise ValueError("defines and calls require a symbol target")
        if (
            relationship.kind == RelationKind.DEFINES
            and target_file.file_id != source_file.file_id
        ):
            raise ValueError("a definition must belong to the defining file")
