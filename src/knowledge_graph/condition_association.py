"""Associate trusted S4 decisions with pinned S5.1 contexts, without graph creation."""

from collections.abc import Mapping
from dataclasses import dataclass

from src.ingestion.snapshot import IngestionResult
from src.knowledge_graph.conditions import (
    AstConditionContext,
    ConditionOccurrence,
    ConditionPolicy,
    FileConditions,
    GuardReference,
    extract_file_conditions,
)
from src.parsing.call_resolution import CallResolution
from src.parsing.calls import extract_snapshot_calls
from src.parsing.dependency_resolution import (
    DependencyCategory,
    DependencyRecord,
    SnapshotDependencies,
    consolidate_dependency_resolutions,
)
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import ImportResolution, ModuleIndex
from src.parsing.python_ast import ObservationResult, SnapshotParseResult
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.repository import SourceFile, SourceID

_DEFAULT_POLICY = ConditionPolicy()


@dataclass(frozen=True)
class ConditionAssociation:
    """Retain the exact S4 record and a verified AST context.

    Execution guards are partial supported lexical constraints, not runtime
    execution evidence. None remains unknown; an empty tuple is never a promise
    of execution. Source ownership follows the evaluation body's existing symbol
    (including class bodies), or the file for module/header evaluation.
    """

    dependency: DependencyRecord
    context: AstConditionContext

    @property
    def occurrence_identity(self) -> tuple[DependencyCategory, SourceID, int]:
        return self.dependency.occurrence_identity

    @property
    def execution_guards(self) -> tuple[GuardReference, ...] | None:
        return self.context.execution_guards

    @property
    def lexical_guards(self) -> tuple[GuardReference, ...]:
        return self.context.lexical_guards

    @property
    def source_owner_id(self) -> SourceID:
        owner = self.context.body_owner
        return owner.symbol_id if owner else self.dependency.source_file.file_id


@dataclass(frozen=True)
class SnapshotConditionAssociations:
    """Original S4 inventory/omissions/statistics plus ordered association records.

    Consumers access revision, successful/rejected files and both skip inventories
    through dependencies; no copies or newly inferred omissions are introduced.
    """

    dependencies: SnapshotDependencies
    conditions: tuple[FileConditions, ...]
    associations: tuple[ConditionAssociation, ...]


def _condition_files(conditions):
    if type(conditions) is not tuple:
        raise TypeError("Expected immutable condition file tuple")
    indexed = {}
    for file in conditions:
        if not isinstance(file, FileConditions):
            raise TypeError("Expected FileConditions")
        if not isinstance(file.source_file, SourceFile):
            raise TypeError("Expected pinned condition file metadata")
        if type(file.visited_nodes) is not int or file.visited_nodes < 1:
            raise ValueError("Invalid condition visit count")
        if file.source_file.file_id in indexed:
            raise ValueError("Duplicate condition file")
        if type(file.sites) is not tuple or type(file.conditions) is not tuple:
            raise TypeError("Expected immutable condition inventories")
        for condition in file.conditions:
            if not isinstance(condition, ConditionOccurrence):
                raise TypeError("Expected condition occurrence")
            if any(
                type(n) is not int or n < 0
                for n in (
                    condition.ordinal,
                    condition.node_ordinal,
                    condition.start_column,
                    condition.end_column,
                )
            ):
                raise ValueError("Invalid condition identity or columns")
        for site in file.sites:
            if not isinstance(site, AstConditionContext):
                raise TypeError("Expected AST condition context")
            if type(site.import_ordinals) is not tuple:
                raise TypeError("Expected immutable import ordinals")
            ordinals = (
                site.node_ordinal,
                site.start_column,
                site.end_column,
                *site.import_ordinals,
            )
            if site.call_ordinal is not None:
                ordinals += (site.call_ordinal,)
            if any(type(n) is not int or n < 0 for n in ordinals):
                raise ValueError("Invalid condition occurrence ordinal")
        indexed[file.source_file.file_id] = file
    return indexed


def _site_index(files):
    indexed = {}
    for file in files:
        for site in file.sites:
            keys = [
                (DependencyCategory.IMPORT, file.source_file.file_id, ordinal)
                for ordinal in site.import_ordinals
            ]
            if site.call_ordinal is not None:
                keys.append(
                    (
                        DependencyCategory.CALL,
                        file.source_file.file_id,
                        site.call_ordinal,
                    )
                )
            for key in keys:
                if key in indexed:
                    raise ValueError("Duplicate condition occurrence association")
                indexed[key] = site
    return indexed


def _match(record, site):
    if site.location != record.location:
        raise ValueError("Dependency and condition source spans disagree")
    occurrence = record.resolution.occurrence
    if type(occurrence.ordinal) is not int or occurrence.ordinal < 0:
        raise ValueError("Invalid dependency occurrence ordinal")
    if record.category is DependencyCategory.CALL:
        if site.node_kind != "Call" or (
            site.start_column,
            site.end_column,
            site.lexical_owner,
            site.body_owner,
            site.definition_field,
        ) != (
            occurrence.start_column,
            occurrence.end_column,
            occurrence.lexical_owner,
            occurrence.body_owner,
            occurrence.definition_field,
        ):
            raise ValueError("Call coordinates or ownership disagree")
    elif site.node_kind not in {"Import", "ImportFrom"}:
        raise ValueError("Import occurrence requires an import AST context")


def associate_dependency_conditions(
    parsed: SnapshotParseResult,
    snapshot: IngestionResult,
    module_index: ModuleIndex,
    dependencies: SnapshotDependencies,
    conditions: tuple[FileConditions, ...],
    *,
    policy: ConditionPolicy = _DEFAULT_POLICY,
) -> SnapshotConditionAssociations:
    """Validate all inputs, then associate in canonical S4 inventory order.

    Reuse S4 structural consolidation validation without rerunning either resolver.
    Re-extract S5.1 contexts from the retained AST/pinned source and compare supplied
    condition records, rejecting missing/extra/altered sites, guards and owners.
    Keep original trusted direct S4 records, including selected/candidate identity
    and provenance. This is NOT semantic authentication of external/persisted
    resolver decisions: those require independent replay/equivalent validation.
    Original S1 source and unmodified S2 AST remain a trusted pair.

    Beyond existing S4 validation and S5.1 extraction/comparison costs, matching
    uses O(S+D) expected time/space for S sites and D dependency occurrences.
    Output carries references rather than duplicated targets/guard tuples. S5.1
    resource limits apply per file; there is no new hard aggregate CPU/memory bound.
    """
    if (
        not isinstance(parsed, SnapshotParseResult)
        or not isinstance(snapshot, IngestionResult)
        or not isinstance(dependencies, SnapshotDependencies)
    ):
        raise TypeError("Expected pinned parser, source and dependency inventories")
    if not isinstance(policy, ConditionPolicy):
        raise TypeError("Expected condition extraction policy")
    policy.__post_init__()
    if (
        parsed.revision != snapshot.revision
        or dependencies.revision != parsed.revision
        or parsed.discovery_skips != snapshot.discovery_skips
        or parsed.content_skips != snapshot.content_skips
    ):
        raise ValueError("Cross-revision or contradictory snapshot inventories")
    if not isinstance(snapshot.files, Mapping) or not isinstance(
        snapshot.source_texts, Mapping
    ):
        raise TypeError("Expected pinned file/text mappings")
    symbols = extract_snapshot_symbols(parsed)
    expected_files = {
        f.file_id: f
        for f in (
            *symbols.successful_files,
            *(r.source_file for r in symbols.rejected_files),
        )
    }
    if (
        snapshot.files != expected_files
        or snapshot.source_texts.keys() != snapshot.files.keys()
    ):
        raise ValueError("Source inventories disagree with parser files")
    if type(dependencies.dependencies) is not tuple:
        raise TypeError("Expected immutable dependency records")
    imported, called = [], []
    for record in dependencies.dependencies:
        if not isinstance(record, DependencyRecord):
            raise TypeError("Expected dependency record")
        if record.category is DependencyCategory.IMPORT and isinstance(
            record.resolution, ImportResolution
        ):
            imported.append(record.resolution)
        elif record.category is DependencyCategory.CALL and isinstance(
            record.resolution, CallResolution
        ):
            called.append(record.resolution)
        else:
            raise ValueError("Dependency category and resolution type disagree")
    validated = consolidate_dependency_resolutions(
        parsed,
        extract_snapshot_calls(parsed),
        symbols,
        extract_snapshot_imports(parsed),
        module_index,
        tuple(imported),
        tuple(called),
    )
    if validated != dependencies:
        raise ValueError("Dependency inventory or decisions contradict consolidation")
    supplied = _condition_files(conditions)
    if supplied.keys() != {file.file_id for file in symbols.successful_files}:
        raise ValueError("Missing or extra condition file")
    verified = []
    for entry in parsed.files:
        if isinstance(entry, ObservationResult):
            replayed = extract_file_conditions(entry, snapshot, policy=policy)
            if supplied[replayed.source_file.file_id] != replayed:
                raise ValueError(
                    "Condition inventory disagrees with pinned AST contexts"
                )
            verified.append(replayed)
    sites = _site_index(verified)
    if sites.keys() != {
        record.occurrence_identity for record in dependencies.dependencies
    }:
        raise ValueError("Missing or extra dependency condition association")
    associations = []
    for record in dependencies.dependencies:
        site = sites[record.occurrence_identity]
        _match(record, site)
        associations.append(ConditionAssociation(record, site))
    return SnapshotConditionAssociations(
        dependencies, tuple(verified), tuple(associations)
    )
