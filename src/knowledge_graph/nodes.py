"""Validated node inventories from trusted S3 and S5.2 producer records only."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry
from src.knowledge_graph.condition_association import (
    ConditionAssociation,
    SnapshotConditionAssociations,
)
from src.knowledge_graph.conditions import AstConditionContext, FileConditions
from src.parsing.dependency_resolution import (
    DependencyCategory,
    DependencyRecord,
    DependencyTarget,
    SnapshotDependencies,
)
from src.parsing.python_ast import RejectedFile, SyntaxDiagnostic
from src.parsing.symbols import SnapshotSymbols, _rejection_category
from src.schemas.code import CodeSymbol
from src.schemas.graph import GraphNode, NodeKind, Resolution, validate_node
from src.schemas.repository import CommitRef, SourceFile, SourceID, validate_location

OccurrenceIdentity = tuple[DependencyCategory, SourceID, int]


@dataclass(frozen=True)
class UnrepresentedTarget:
    """An original fileless candidate, retained for conservative S5.4 handling."""

    occurrence_identity: OccurrenceIdentity
    target: DependencyTarget
    reason: str = "fileless_module_candidate"


@dataclass(frozen=True)
class GraphNodeInventory:
    revision: CommitRef
    nodes: Mapping[SourceID, GraphNode]
    files: Mapping[SourceID, SourceFile]
    symbols: Mapping[SourceID, CodeSymbol]
    successful_files: tuple[SourceFile, ...]
    rejected_files: tuple[RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]
    associations: SnapshotConditionAssociations
    unrepresented_targets: tuple[UnrepresentedTarget, ...]


def _file(file, revision):
    if not isinstance(file, SourceFile):
        raise TypeError("Expected SourceFile")
    validated = SourceFile.model_validate(file.model_dump(warnings=False))
    if validated.revision != revision:
        raise ValueError("Cross-revision admitted file")
    return validated


def _skip_paths(inventory):
    paths = set()
    for skip in inventory.discovery_skips:
        if not isinstance(skip, SkippedEntry) or type(skip.path_bytes) is not bytes:
            raise TypeError("Invalid discovery skip")
        path = skip.path_bytes
        if path in paths:
            raise ValueError("Duplicate skipped path")
        paths.add(path)
    for skip in inventory.content_skips:
        if not isinstance(skip, ContentSkip) or not isinstance(skip.entry, PythonEntry):
            raise TypeError("Invalid content skip")
        path = skip.entry.path.encode("utf-8")
        if path in paths:
            raise ValueError("Duplicate skipped path")
        paths.add(path)
    return paths


def _contexts(handoff, successful):
    if type(handoff.conditions) is not tuple:
        raise TypeError("Expected immutable condition inventory")
    files, sites = set(), {}
    for result in handoff.conditions:
        if not isinstance(result, FileConditions):
            raise TypeError("Expected FileConditions")
        file = result.source_file
        if not isinstance(file, SourceFile) or successful.get(file.file_id) != file:
            raise ValueError("Condition file absent from successful inventory")
        if file.file_id in files or type(result.sites) is not tuple:
            raise ValueError("Duplicate condition file or mutable contexts")
        files.add(file.file_id)
        for site in result.sites:
            if (
                not isinstance(site, AstConditionContext)
                or type(site.node_ordinal) is not int
            ):
                raise TypeError("Expected typed AST context and ordinal")
            key = file.file_id, site.node_ordinal
            if key in sites or site.node_ordinal < 0:
                raise ValueError("Duplicate or invalid AST context identity")
            validate_location(site.location, file)
            sites[key] = site
    if files != successful.keys():
        raise ValueError("Missing condition file")
    return sites


def _target_node_id(target, files, symbols):
    if not isinstance(target, DependencyTarget):
        raise TypeError("Expected dependency target")
    target.__post_init__()
    if target.symbol_id is not None:
        if target.symbol_id not in symbols:
            raise ValueError("Dependency symbol absent from extracted inventory")
        return target.symbol_id
    file = target.module.source_file
    if file is None:
        return None
    if files.get(file.file_id) != file:
        raise ValueError("Module target absent from admitted file inventory")
    return file.file_id


def _targets(record):
    if not isinstance(record.state, Resolution) or type(record.candidates) is not tuple:
        raise TypeError("Expected typed resolution state and immutable candidates")
    decision = record.resolution
    if record.category is DependencyCategory.IMPORT:
        decision = decision.member if decision.member is not None else decision.module
    if record.state != decision.state:
        raise ValueError("Dependency state contradicts original resolver decision")
    if record.state is Resolution.RESOLVED:
        valid = record.selected is not None and not record.candidates
    elif record.state is Resolution.UNCERTAIN:
        valid = record.selected is None and bool(record.candidates)
    else:
        valid = record.selected is None and not record.candidates
    if not valid or len(set(record.candidates)) != len(record.candidates):
        raise ValueError("Dependency state and targets contradict one another")
    return (record.selected,) if record.selected is not None else record.candidates


def _validate_associations(handoff, files, successful, symbols, nodes):
    dependencies = handoff.dependencies
    if (
        type(handoff.associations) is not tuple
        or type(dependencies.dependencies) is not tuple
    ):
        raise TypeError("Expected immutable dependency/association records")
    if len(handoff.associations) != len(dependencies.dependencies):
        raise ValueError("Missing or extra association")
    contexts = _contexts(handoff, successful)
    seen, unmapped = set(), []
    for association, record in zip(handoff.associations, dependencies.dependencies):
        if not isinstance(association, ConditionAssociation) or not isinstance(
            record, DependencyRecord
        ):
            raise TypeError("Expected original association/dependency records")
        if association.dependency is not record:
            raise ValueError("Association does not retain original dependency record")
        occurrence = record.resolution.occurrence
        if (
            record.category not in (DependencyCategory.CALL, DependencyCategory.IMPORT)
            or type(occurrence.ordinal) is not int
            or occurrence.ordinal < 0
            or successful.get(record.source_file.file_id) != record.source_file
        ):
            raise ValueError("Invalid dependency source or occurrence identity")
        key = record.occurrence_identity
        if key in seen:
            raise ValueError("Duplicate dependency occurrence")
        seen.add(key)
        context = association.context
        if (
            not isinstance(context, AstConditionContext)
            or contexts.get((record.source_file.file_id, context.node_ordinal))
            is not context
        ):
            raise ValueError("Association context absent from condition inventory")
        if context.location != record.location:
            raise ValueError("Association source span mismatch")
        if record.category is DependencyCategory.CALL:
            if (
                context.node_kind != "Call"
                or context.call_ordinal != occurrence.ordinal
            ):
                raise ValueError("Call association identity mismatch")
        elif (
            context.node_kind not in {"Import", "ImportFrom"}
            or occurrence.ordinal not in context.import_ordinals
        ):
            raise ValueError("Import association identity mismatch")
        for owner in (context.lexical_owner, context.body_owner):
            if owner is not None and (
                symbols.get(owner.symbol_id) != owner
                or owner.location.file_id != record.source_file.file_id
            ):
                raise ValueError("Association owner absent from pinned symbols")
        if context.body_owner is not None and not (
            context.body_owner.location.start_line
            <= context.location.start_line
            <= context.location.end_line
            <= context.body_owner.location.end_line
        ):
            raise ValueError("Association exceeds its evaluation body")
        if association.source_owner_id not in nodes:
            raise ValueError("Association source owner has no node")
        for target in _targets(record):
            if _target_node_id(target, files, symbols) is None:
                unmapped.append(UnrepresentedTarget(key, target))
    return tuple(unmapped)


def build_graph_nodes(
    inventory: SnapshotSymbols,
    associations: SnapshotConditionAssociations,
) -> GraphNodeInventory:
    """Build atomically; reuse shared NodeKind (there is no GraphNodeKind).

    FILE nodes cover all admitted files, including parser rejections. Rejected
    status/reason remains explicit and rejected files never own SYMBOL nodes.
    Skips, missing/external targets and fileless candidates do not create nodes.
    S5.4 must retain unmapped alternatives and original uncertainty; it must not
    silently filter them into a resolved edge or invent a node identity.

    Inputs are trusted, validated direct S3/S5.2 producer outputs. This checks
    metadata, membership and handoff consistency without reparsing, rerunning
    resolvers or independently authenticating extraction/guard semantics. Mapping
    copies prevent caller dictionary mutation from changing the node indexes.

    Ordering: exact-path FILE nodes first, then SYMBOL nodes by owning path,
    inclusive span, kind, qualified name and ID. For F files, S symbols, C contexts,
    A associations and T targets, time is O(F log F + S log S + C + A + T), with
    O(F+S+C+A+T) extra space, plus record validation/string comparison costs.
    No graph relationships, runtime execution claims or hard resource bound.
    """
    if not isinstance(inventory, SnapshotSymbols) or not isinstance(
        associations, SnapshotConditionAssociations
    ):
        raise TypeError("Expected S3 symbols and S5.2 association handoff")
    if not isinstance(inventory.revision, CommitRef):
        raise TypeError("Expected pinned revision")
    revision = CommitRef.model_validate(inventory.revision.model_dump())
    dependencies = associations.dependencies
    if (
        not isinstance(dependencies, SnapshotDependencies)
        or dependencies.revision != revision
    ):
        raise ValueError("Cross-revision dependency handoff")
    for name in (
        "successful_files",
        "rejected_files",
        "discovery_skips",
        "content_skips",
    ):
        if type(getattr(inventory, name)) is not tuple:
            raise TypeError("Expected immutable file/omission inventories")
        if getattr(inventory, name) != getattr(dependencies, name):
            raise ValueError("Symbol and dependency inventories disagree")
    if not isinstance(inventory.symbols, Mapping):
        raise TypeError("Expected indexed symbols")
    skipped = _skip_paths(inventory)
    files, successful, paths = {}, {}, set()
    for original in inventory.successful_files:
        file = _file(original, revision)
        if (
            file.file_id in files
            or file.path in paths
            or file.path.encode("utf-8") in skipped
        ):
            raise ValueError("Duplicate or skipped admitted file")
        files[file.file_id] = successful[file.file_id] = file
        paths.add(file.path)
    for rejection in inventory.rejected_files:
        if not isinstance(rejection, RejectedFile):
            raise TypeError("Expected parser rejection")
        file = _file(rejection.source_file, revision)
        category = _rejection_category(rejection)
        if category is SyntaxDiagnostic and file.line_count == 0:
            raise ValueError("Syntax rejection requires a nonempty file")
        if (
            file.file_id in files
            or file.path in paths
            or file.path.encode("utf-8") in skipped
        ):
            raise ValueError("Duplicate, successful or skipped rejection file")
        files[file.file_id] = file
        paths.add(file.path)
    symbols = {}
    for key, original in inventory.symbols.items():
        if not isinstance(original, CodeSymbol):
            raise TypeError("Expected extracted CodeSymbol")
        symbol = CodeSymbol.model_validate(original.model_dump(warnings=False))
        if key != symbol.symbol_id or symbol.symbol_id in symbols:
            raise ValueError("Duplicate or misindexed symbol ID")
        if symbol.symbol_id in files:
            raise ValueError("File/symbol identity collision")
        owner = successful.get(symbol.location.file_id)
        if owner is None:
            raise ValueError("Symbol must belong to a successfully parsed file")
        validate_location(symbol.location, owner)
        symbols[symbol.symbol_id] = symbol
    ordered_files = dict(sorted(files.items(), key=lambda item: item[1].path))
    ordered_symbols = dict(
        sorted(
            symbols.items(),
            key=lambda item: (
                files[item[1].location.file_id].path,
                item[1].location.start_line,
                item[1].location.end_line,
                item[1].kind.value,
                item[1].qualified_name,
                item[0],
            ),
        )
    )
    nodes = {key: GraphNode(node_id=key, kind=NodeKind.FILE) for key in ordered_files}
    nodes.update(
        {key: GraphNode(node_id=key, kind=NodeKind.SYMBOL) for key in ordered_symbols}
    )
    for node in nodes.values():
        validate_node(node, files=ordered_files, symbols=ordered_symbols)
    unmapped = _validate_associations(associations, files, successful, symbols, nodes)
    return GraphNodeInventory(
        revision,
        MappingProxyType(nodes),
        MappingProxyType(ordered_files),
        MappingProxyType(ordered_symbols),
        inventory.successful_files,
        inventory.rejected_files,
        inventory.discovery_skips,
        inventory.content_skips,
        associations,
        unmapped,
    )
