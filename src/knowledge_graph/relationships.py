"""Faithful relationship records; no lossy shared-graph projection is emitted."""

from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO

from src.ingestion.snapshot import IngestionResult
from src.knowledge_graph.condition_association import ConditionAssociation
from src.knowledge_graph.conditions import (
    AstConditionContext,
    ConditionOccurrence,
    GuardReference,
)
from src.knowledge_graph.nodes import GraphNodeInventory, build_graph_nodes
from src.parsing.call_resolution import CallResolution
from src.parsing.dependency_resolution import DependencyCategory, DependencyTarget
from src.parsing.imports import ImportStatementKind
from src.parsing.module_resolution import (
    ImportResolution,
    MemberCandidate,
    ModuleCandidate,
)
from src.parsing.symbols import SnapshotSymbols
from src.schemas.code import BranchKind, CodeSymbol, ExecutionCondition, SymbolKind
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    NodeKind,
    RelationKind,
    Resolution,
    validate_relationship,
)
from src.schemas.repository import SourceID, SourceLocation, validate_location

RelationshipIdentity = tuple[RelationKind, SourceID, int | SourceID]


@dataclass(frozen=True)
class RelationshipValue:
    """Immutable adapter for GraphRelationship's otherwise mutable list fields.

    Every value is initially validated as a shared GraphRelationship. to_shared
    returns a fresh object/list pair; mutating it cannot alter this inventory.
    This adapter is local, not a new shared or persisted schema.
    """

    source_id: SourceID
    kind: RelationKind
    site: SourceLocation
    target_text: str
    resolution: Resolution
    target_id: SourceID | None
    candidate_ids: tuple[SourceID, ...]
    conditions: tuple[ExecutionCondition, ...]

    def to_shared(self) -> GraphRelationship:
        return GraphRelationship(
            source_id=self.source_id,
            kind=self.kind,
            site=self.site,
            target_text=self.target_text,
            resolution=self.resolution,
            target_id=self.target_id,
            candidate_ids=list(self.candidate_ids),
            conditions=list(self.conditions),
        )


@dataclass(frozen=True)
class RepresentedRelationship:
    identity: RelationshipIdentity
    value: RelationshipValue
    context: AstConditionContext
    association: ConditionAssociation | None = None
    definition: CodeSymbol | None = None


@dataclass(frozen=True)
class NonrepresentableRelationship:
    """Complete original semantics, with no partial GraphRelationship available."""

    identity: RelationshipIdentity
    source_id: SourceID
    kind: RelationKind
    site: SourceLocation
    target_text: str
    resolution: Resolution
    context: AstConditionContext
    representable_target_id: SourceID | None
    representable_candidate_ids: tuple[SourceID, ...]
    unrepresented_targets: tuple[DependencyTarget, ...]
    reasons: tuple[str, ...]
    association: ConditionAssociation | None = None
    definition: CodeSymbol | None = None


@dataclass(frozen=True)
class GraphRelationshipInventory:
    node_inventory: GraphNodeInventory
    records: tuple[RepresentedRelationship | NonrepresentableRelationship, ...]

    @property
    def represented(self) -> tuple[RepresentedRelationship, ...]:
        return tuple(r for r in self.records if isinstance(r, RepresentedRelationship))

    @property
    def nonrepresentable(self) -> tuple[NonrepresentableRelationship, ...]:
        return tuple(
            r for r in self.records if isinstance(r, NonrepresentableRelationship)
        )


class _Source:
    def __init__(self, snapshot, inventory):
        if not isinstance(snapshot, IngestionResult):
            raise TypeError("Expected original pinned source snapshot")
        if (
            snapshot.revision != inventory.revision
            or snapshot.discovery_skips != inventory.discovery_skips
            or snapshot.content_skips != inventory.content_skips
        ):
            raise ValueError("Source revision or omissions disagree")
        if not isinstance(snapshot.files, Mapping) or not isinstance(
            snapshot.source_texts, Mapping
        ):
            raise TypeError("Expected pinned source mappings")
        if (
            snapshot.files != inventory.files
            or snapshot.source_texts.keys() != inventory.files.keys()
        ):
            raise ValueError("Source file inventories disagree")
        self.files, self.lines, self.lengths = inventory.files, {}, {}
        for key, file in inventory.files.items():
            text = snapshot.source_texts[key]
            if (
                type(text) is not str
                or "\x00" in text
                or any(0xD800 <= ord(c) <= 0xDFFF for c in text)
            ):
                raise ValueError("Invalid pinned source text")
            with StringIO(text, newline="") as stream:
                lines = tuple(line.encode("utf-8") for line in stream.readlines())
            if len(lines) != file.line_count:
                raise ValueError("Pinned physical line count mismatch")
            self.lines[key] = lines
            self.lengths[key] = tuple(len(line.rstrip(b"\r\n")) for line in lines)

    def fragment(self, location, start, end, *, materialize=True):
        if not isinstance(location, SourceLocation):
            raise TypeError("Expected source location")
        location = SourceLocation.model_validate(location.model_dump())
        file = self.files.get(location.file_id)
        if file is None:
            raise ValueError("Unknown source file")
        validate_location(location, file)
        lines, lengths = self.lines[file.file_id], self.lengths[file.file_id]
        first, last = location.start_line - 1, location.end_line - 1
        for line, column in ((first, start), (last, end)):
            if type(column) is not int or not 0 <= column <= lengths[line]:
                raise ValueError("Invalid source byte column")
            if column < lengths[line] and lines[line][column] & 0xC0 == 0x80:
                raise ValueError("Source byte column splits UTF-8")
        if (last, end) <= (first, start):
            raise ValueError("Empty or reversed source fragment")
        if not materialize:
            return None
        data = (
            lines[first][start:end]
            if first == last
            else b"".join(
                (lines[first][start:], *lines[first + 1 : last], lines[last][:end])
            )
        )
        return data.decode("utf-8")


def _validated_nodes(inventory):
    if not isinstance(inventory, GraphNodeInventory):
        raise TypeError("Expected S5.3 node inventory")
    rebuilt = build_graph_nodes(
        SnapshotSymbols(
            inventory.revision,
            inventory.symbols,
            inventory.successful_files,
            inventory.rejected_files,
            inventory.discovery_skips,
            inventory.content_skips,
        ),
        inventory.associations,
    )
    for name in ("files", "symbols", "nodes", "unrepresented_targets"):
        if getattr(rebuilt, name) != getattr(inventory, name):
            raise ValueError("Node inventory disagrees with validated backing records")
    for key, node in inventory.nodes.items():
        if (
            not isinstance(node, GraphNode)
            or not isinstance(node.kind, NodeKind)
            or key != node.node_id
        ):
            raise ValueError("Invalid node identity or kind")
    return rebuilt


def _context_owners(context, inventory):
    for owner in (context.lexical_owner, context.body_owner):
        if owner is not None and (
            inventory.symbols.get(owner.symbol_id) != owner
            or owner.location.file_id != context.location.file_id
        ):
            raise ValueError("Context owner absent from source symbols")
    if context.body_owner is not None and not (
        context.body_owner.location.start_line
        <= context.location.start_line
        <= context.location.end_line
        <= context.body_owner.location.end_line
    ):
        raise ValueError("Source site exceeds evaluation body")


def _guards(inventory, source):
    indexed = {}
    for file in inventory.associations.conditions:
        if type(file.conditions) is not tuple:
            raise TypeError("Expected immutable condition occurrences")
        for occurrence in file.conditions:
            if (
                not isinstance(occurrence, ConditionOccurrence)
                or type(occurrence.ordinal) is not int
                or occurrence.ordinal < 0
            ):
                raise ValueError("Invalid condition occurrence identity")
            yes, no = occurrence.if_true, occurrence.if_false
            if not isinstance(yes, ExecutionCondition) or not isinstance(
                no, ExecutionCondition
            ):
                raise TypeError("Expected shared condition contracts")
            if (
                yes.branch is not BranchKind.IF_TRUE
                or no.branch is not BranchKind.IF_FALSE
                or yes.location != no.location
                or yes.expression != no.expression
                or yes.location.file_id != file.source_file.file_id
            ):
                raise ValueError(
                    "Condition polarity, expression or source ownership disagrees"
                )
            exact = source.fragment(
                yes.location, occurrence.start_column, occurrence.end_column
            )
            if exact != yes.expression:
                raise ValueError("Condition text differs from pinned source")
            for condition in (yes, no):
                key = file.source_file.file_id, occurrence.ordinal, condition.branch
                if key in indexed:
                    raise ValueError("Duplicate condition occurrence")
                indexed[key] = condition
    return indexed


def _guard_values(guards, file_id, indexed):
    if guards is None:
        return None
    if type(guards) is not tuple:
        raise TypeError("Expected immutable guard tuple")
    values, previous = [], -1
    for guard in guards:
        if (
            not isinstance(guard, GuardReference)
            or type(guard.condition_ordinal) is not int
            or guard.condition_ordinal <= previous
        ):
            raise ValueError("Invalid guard identity or outer-to-inner order")
        condition = guard.condition
        if not isinstance(condition, ExecutionCondition) or not isinstance(
            condition.branch, BranchKind
        ):
            raise TypeError("Expected typed shared condition")
        if (
            indexed.get((file_id, guard.condition_ordinal, condition.branch))
            != condition
        ):
            raise ValueError("Guard absent from pinned condition inventory")
        previous = guard.condition_ordinal
        values.append(condition)
    return tuple(values)


def _corresponds(target, candidate):
    if isinstance(candidate, ModuleCandidate):
        return target.symbol_id is None and target.module == candidate
    if not isinstance(candidate, MemberCandidate):
        return False
    if candidate.symbol_id is not None:
        return target.symbol_id == candidate.symbol_id and target.module is None
    module = target.module
    return (
        module is not None
        and target.symbol_id is None
        and (
            module.module_name,
            module.kind.value,
            module.source_root,
            module.path,
            module.source_file,
            module.state,
        )
        == (
            candidate.module_name,
            candidate.kind.value,
            candidate.source_root,
            candidate.path,
            candidate.source_file,
            candidate.state,
        )
    )


def _dependency_targets(record, context):
    resolution = record.resolution
    if record.category is DependencyCategory.CALL:
        if not isinstance(resolution, CallResolution):
            raise TypeError("Expected call decision")
        resolution.__post_init__()
        occurrence = resolution.occurrence
        occurrence.__post_init__()
        if (
            context.start_column,
            context.end_column,
            context.lexical_owner,
            context.body_owner,
            context.definition_field,
        ) != (
            occurrence.start_column,
            occurrence.end_column,
            occurrence.lexical_owner,
            occurrence.body_owner,
            occurrence.definition_field,
        ):
            raise ValueError("Call site coordinates or ownership disagree")
        expected = (
            DependencyTarget(symbol_id=resolution.target_id)
            if resolution.target_id
            else None
        )
        if record.selected != expected or record.candidates != tuple(
            DependencyTarget(symbol_id=c) for c in resolution.candidate_ids
        ):
            raise ValueError("Call targets contradict original decision")
    else:
        if not isinstance(resolution, ImportResolution):
            raise TypeError("Expected import decision")
        resolution.occurrence.__post_init__()
        resolution.module.__post_init__()
        decision = (
            resolution.member if resolution.member is not None else resolution.module
        )
        decision.__post_init__()
        expected_kind = (
            "Import"
            if resolution.occurrence.statement_kind is ImportStatementKind.IMPORT
            else "ImportFrom"
        )
        if context.node_kind != expected_kind:
            raise ValueError("Import statement kind disagrees with context")
        selected = decision.selected
        if selected is not None:
            if (
                record.selected is None
                or not _corresponds(record.selected, selected)
                or record.candidates
            ):
                raise ValueError("Selected import target contradicts original decision")
        elif (
            record.selected is not None
            or len(record.candidates) != len(decision.candidates)
            or any(
                not _corresponds(target, candidate)
                for target, candidate in zip(record.candidates, decision.candidates)
            )
        ):
            raise ValueError("Import candidates contradict original decision")
    return (record.selected,) if record.selected is not None else record.candidates


def _node_id(target, inventory, kind):
    if target.symbol_id is not None:
        node_id = target.symbol_id
        expected_kind = NodeKind.SYMBOL
    elif target.module.source_file is None:
        return None
    else:
        node_id = target.module.source_file.file_id
        expected_kind = NodeKind.FILE
    node = inventory.nodes.get(node_id)
    if node is None or node.kind is not expected_kind:
        raise ValueError("Missing target endpoint or invalid endpoint kind")
    if kind is RelationKind.CALLS and node.kind is not NodeKind.SYMBOL:
        raise ValueError("Calls require symbol targets")
    return node_id


def _record(
    inventory,
    indexed,
    identity,
    kind,
    source_id,
    text,
    context,
    state,
    target_id,
    candidates,
    unmapped,
    *,
    association=None,
    definition=None,
    collapsed=False,
):
    _context_owners(context, inventory)
    if context.lexical_guards is None:
        raise TypeError("Lexical guards cannot be unknown")
    _guard_values(context.lexical_guards, context.location.file_id, indexed)
    guards = _guard_values(context.execution_guards, context.location.file_id, indexed)
    reasons = []
    if guards is None:
        reasons.append("unknown_execution_guards")
    if unmapped:
        reasons.append("fileless_targets")
    if collapsed:
        reasons.append("distinct_targets_share_node")
    if reasons:
        return NonrepresentableRelationship(
            identity,
            source_id,
            kind,
            context.location,
            text,
            state,
            context,
            target_id,
            candidates,
            unmapped,
            tuple(reasons),
            association,
            definition,
        )
    value = RelationshipValue(
        source_id, kind, context.location, text, state, target_id, candidates, guards
    )
    validate_relationship(
        value.to_shared(),
        nodes=inventory.nodes,
        files=inventory.files,
        symbols=inventory.symbols,
    )
    return RepresentedRelationship(identity, value, context, association, definition)


def build_graph_relationships(
    inventory: GraphNodeInventory,
    snapshot: IngestionResult,
) -> GraphRelationshipInventory:
    """Definitions first in node-symbol order, then native S4 dependency order.

    All nested definitions use the shared file-to-symbol contract. Definition
    sites are joined by pinned file, full inclusive span and definition kind,
    with ambiguity/coverage rejection; no line-only join is used. Their contexts
    provide definition-time execution guards, not deferred lexical ancestry.
    Calls/imports use exact pinned full occurrence fragments as target_text;
    normalized binding details remain in the exact original dependency object.

    Unknown guards, fileless alternatives or distinct targets collapsing to one
    node yield typed nonrepresentable records, never a partial shared edge.
    Original handoffs/inventories remain unchanged. This is structural validation
    of trusted direct upstream records, not independent resolver/AST semantics
    authentication. Static relationships do not prove runtime execution.

    Beyond S5.3 revalidation costs, expected time/space is linear in source bytes,
    contexts, symbols, dependencies, targets, guard entries and emitted text.
    Source lines are encoded once per file; no parsing, predicate evaluation or
    traversal algorithm is performed. No new hard aggregate resource guarantee.
    """
    canonical = _validated_nodes(inventory)
    source = _Source(snapshot, inventory)
    guards = _guards(inventory, source)
    definitions = {}
    for file in inventory.associations.conditions:
        for context in file.sites:
            if context.node_kind in {"FunctionDef", "AsyncFunctionDef", "ClassDef"}:
                key = (
                    context.location.file_id,
                    context.location.start_line,
                    context.location.end_line,
                    context.node_kind == "ClassDef",
                )
                if key in definitions:
                    raise ValueError("Ambiguous definition context")
                definitions[key] = context
    records = []
    for symbol in canonical.symbols.values():
        location = symbol.location
        key = (
            location.file_id,
            location.start_line,
            location.end_line,
            symbol.kind is SymbolKind.CLASS,
        )
        context = definitions.pop(key, None)
        if context is None:
            raise ValueError("Missing definition context")
        source.fragment(
            context.location,
            context.start_column,
            context.end_column,
            materialize=False,
        )
        identity = RelationKind.DEFINES, location.file_id, symbol.symbol_id
        records.append(
            _record(
                inventory,
                guards,
                identity,
                RelationKind.DEFINES,
                location.file_id,
                symbol.qualified_name,
                context,
                Resolution.RESOLVED,
                symbol.symbol_id,
                (),
                (),
                definition=symbol,
            )
        )
    if definitions:
        raise ValueError("Extra definition context without extracted symbol")
    for association in inventory.associations.associations:
        dependency, context = association.dependency, association.context
        kind = (
            RelationKind.CALLS
            if dependency.category is DependencyCategory.CALL
            else RelationKind.IMPORTS
        )
        text = source.fragment(
            context.location, context.start_column, context.end_column
        )
        targets = _dependency_targets(dependency, context)
        represented, unmapped = [], []
        for target in targets:
            node_id = _node_id(target, inventory, kind)
            if node_id is None:
                unmapped.append(target)
            else:
                represented.append(node_id)
        unique = tuple(dict.fromkeys(represented))
        target_id = (
            unique[0] if dependency.state is Resolution.RESOLVED and unique else None
        )
        candidates = unique if dependency.state is Resolution.UNCERTAIN else ()
        identity = (
            kind,
            dependency.source_file.file_id,
            dependency.resolution.occurrence.ordinal,
        )
        records.append(
            _record(
                inventory,
                guards,
                identity,
                kind,
                association.source_owner_id,
                text,
                context,
                dependency.state,
                target_id,
                candidates,
                tuple(unmapped),
                association=association,
                collapsed=len(unique) != len(represented),
            )
        )
    if len({record.identity for record in records}) != len(records):
        raise ValueError("Duplicate relationship occurrence identity")
    expected = len(inventory.symbols) + len(
        inventory.associations.dependencies.dependencies
    )
    if len(records) != expected:
        raise ValueError("Incomplete definition/dependency accounting")
    return GraphRelationshipInventory(inventory, tuple(records))
