"""Validate and consolidate static dependencies for a later graph handoff."""

from dataclasses import dataclass
from enum import StrEnum

from src.ingestion.snapshot import ContentSkip, SkippedEntry
from src.parsing.call_resolution import BindingEvidence, CallResolution
from src.parsing.calls import SnapshotCalls, extract_snapshot_calls
from src.parsing.imports import (
    ImportStatementKind,
    SnapshotImportResult,
    extract_snapshot_imports,
)
from src.parsing.module_resolution import (
    ImportResolution,
    MemberCandidate,
    ModuleCandidate,
    ModuleIndex,
    ModuleIndexPolicy,
    ResolutionDecision,
    SourceState,
    build_module_index,
)
from src.parsing.python_ast import RejectedFile, SnapshotParseResult
from src.parsing.symbols import SnapshotSymbols, extract_snapshot_symbols
from src.schemas.code import SymbolKind
from src.schemas.graph import Resolution
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)


class DependencyCategory(StrEnum):
    IMPORT = "import"
    CALL = "call"


@dataclass(frozen=True)
class DependencyTarget:
    """A symbol ID or the existing complete module candidate identity.

    Module candidates preserve root, path and namespace distinctions, including
    candidates without SourceFiles. No module is assigned a synthetic symbol ID.
    """

    symbol_id: SourceID | None = None
    module: ModuleCandidate | None = None

    def __post_init__(self):
        if (self.symbol_id is None) == (self.module is None):
            raise ValueError("Expected exactly one symbol or module target")


@dataclass(frozen=True)
class DependencyRecord:
    source_file: SourceFile
    category: DependencyCategory
    resolution: ImportResolution | CallResolution
    state: Resolution
    selected: DependencyTarget | None
    candidates: tuple[DependencyTarget, ...]

    @property
    def occurrence_identity(self) -> tuple[DependencyCategory, SourceID, int]:
        occurrence = self.resolution.occurrence
        return self.category, self.source_file.file_id, occurrence.ordinal

    @property
    def location(self) -> SourceLocation:
        return self.resolution.occurrence.location


@dataclass(frozen=True)
class ResolutionCounts:
    resolved: int
    uncertain: int
    unresolved: int

    @property
    def total(self) -> int:
        return self.resolved + self.uncertain + self.unresolved


@dataclass(frozen=True)
class DependencyStatistics:
    imports: ResolutionCounts
    calls: ResolutionCounts

    @property
    def total_import_occurrences(self) -> int:
        return self.imports.total

    @property
    def total_call_occurrences(self) -> int:
        return self.calls.total

    @property
    def total_dependency_occurrences(self) -> int:
        return self.imports.total + self.calls.total

    @property
    def resolved(self) -> int:
        return self.imports.resolved + self.calls.resolved

    @property
    def uncertain(self) -> int:
        return self.imports.uncertain + self.calls.uncertain

    @property
    def unresolved(self) -> int:
        return self.imports.unresolved + self.calls.unresolved


@dataclass(frozen=True)
class SnapshotDependencies:
    revision: CommitRef
    successful_files: tuple[SourceFile, ...]
    dependencies: tuple[DependencyRecord, ...]
    rejected_files: tuple[RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]
    statistics: DependencyStatistics


def _key(occurrence):
    return occurrence.location.file_id, occurrence.ordinal


def _resolution_map(records, occurrences, expected_type):
    if type(records) is not tuple:
        raise TypeError("Resolution records must be an immutable tuple")
    expected = {_key(occurrence): occurrence for occurrence in occurrences}
    found = {}
    for record in records:
        if not isinstance(record, expected_type):
            raise TypeError("Wrong resolution record type")
        key = _key(record.occurrence)
        if key in found or key not in expected or record.occurrence != expected[key]:
            raise ValueError("Duplicate, extra or mismatched resolution occurrence")
        found[key] = record
    if found.keys() != expected.keys():
        raise ValueError("Missing resolution occurrence")
    return found


def _decision(decision):
    if not isinstance(decision, ResolutionDecision):
        raise TypeError("Expected typed import resolution decision")
    # Reapply the existing invariants even to records modified after creation.
    decision.__post_init__()
    if len(set(decision.candidates)) != len(decision.candidates):
        raise ValueError("Duplicate import resolution candidates")


def _module_target(candidate, index):
    if not isinstance(
        candidate, ModuleCandidate
    ) or candidate not in index.candidates.get(candidate.module_name, ()):
        raise ValueError("Module target absent from pinned module index")
    return DependencyTarget(module=candidate)


def _member_target(candidate, bases, occurrence, index, symbols):
    if (
        not isinstance(candidate, MemberCandidate)
        or candidate.name != occurrence.member
    ):
        raise ValueError("Invalid imported member candidate")
    if candidate.symbol_id is not None:
        symbol = symbols.symbols.get(candidate.symbol_id)
        if symbol is None or candidate.source_file is None:
            raise ValueError("Imported symbol absent from pinned inventory")
        if (
            not any(
                base.source_file == candidate.source_file
                and base.module_name == candidate.module_name
                and base.source_root == candidate.source_root
                for base in bases
            )
            or symbol.location.file_id != candidate.source_file.file_id
            or symbol.qualified_name != occurrence.member
        ):
            raise ValueError("Imported symbol provenance disagrees with base module")
        if (
            candidate.path != candidate.source_file.path
            or candidate.kind.value != "symbol"
            or candidate.state.value != "parsed"
        ):
            raise ValueError("Imported symbol metadata is contradictory")
        return DependencyTarget(symbol_id=candidate.symbol_id)
    for module in index.candidates.get(candidate.module_name, ()):
        if (
            module.path == candidate.path
            and module.source_root == candidate.source_root
            and module.source_file == candidate.source_file
            and module.state == candidate.state
            and module.kind.value == candidate.kind.value
            and any(
                module.module_name == f"{base.module_name}.{occurrence.member}"
                for base in bases
            )
        ):
            return DependencyTarget(module=module)
    raise ValueError("Imported submodule absent from indexed base module children")


def _import_record(record, file, index, symbols):
    _decision(record.module)
    if type(record.relative_contexts) is not tuple:
        raise ValueError("Invalid relative contexts")
    modules = tuple(_module_target(c, index) for c in record.module.candidates)
    allowed_names = (
        (record.target_module,) if record.target_module else record.relative_contexts
    )
    if any(target.module.module_name not in allowed_names for target in modules):
        raise ValueError("Import candidate disagrees with target module context")
    occurrence = record.occurrence
    if occurrence.level == 0 and record.target_module != occurrence.module:
        raise ValueError("Absolute import target disagrees with occurrence")
    if occurrence.statement_kind is ImportStatementKind.IMPORT:
        if record.member is not None:
            raise ValueError("Ordinary import cannot contain a member decision")
        decision, targets = record.module, modules
    else:
        _decision(record.member)
        decision = record.member
        if (
            record.module.state is Resolution.UNRESOLVED
            and decision.state is not Resolution.UNRESOLVED
        ):
            raise ValueError("Missing base module cannot supply member targets")
        if occurrence.wildcard and decision.state is not Resolution.UNRESOLVED:
            raise ValueError("Wildcard export target cannot be selected")
        targets = tuple(
            _member_target(c, record.module.candidates, occurrence, index, symbols)
            for c in decision.candidates
        )
        if (
            decision.state is Resolution.RESOLVED
            and record.module.state is not Resolution.RESOLVED
        ):
            raise ValueError("Uncertain base module cannot establish a selected member")
    selected = targets[0] if decision.state is Resolution.RESOLVED else None
    if (
        selected is not None
        and selected.module is not None
        and (
            selected.module.state is not SourceState.PARSED
            or not selected.module.package_chain_complete
        )
    ):
        raise ValueError("Selected module must be a parsed supported target")
    candidates = targets if decision.state is Resolution.UNCERTAIN else ()
    if len(set(candidates)) != len(candidates):
        raise ValueError("Duplicate consolidated member identities")
    return DependencyRecord(
        file, DependencyCategory.IMPORT, record, decision.state, selected, candidates
    )


def _evidence(binding, files, symbols, import_records):
    if (
        not isinstance(binding, BindingEvidence)
        or binding.kind
        not in {
            "definition",
            "import",
            "parameter",
            "assignment_or_deletion",
            "exception_binding",
            "pattern_binding",
        }
        or type(binding.name) is not str
        or not binding.name.isidentifier()
    ):
        raise ValueError("Invalid binding provenance")
    file = files.get(binding.location.file_id)
    if file is None:
        raise ValueError("Binding references an unknown successful source")
    SourceLocation.model_validate(binding.location.model_dump())
    validate_location(binding.location, file)
    if binding.scope_symbol_id is not None:
        scope = symbols.symbols.get(binding.scope_symbol_id)
        if scope is None or scope.location.file_id != file.file_id:
            raise ValueError("Binding scope absent from source symbol inventory")
        if not (
            scope.location.start_line
            <= binding.location.start_line
            <= binding.location.end_line
            <= scope.location.end_line
        ):
            raise ValueError("Binding location exceeds its declared scope")
    if binding.import_resolution is not None:
        imported = binding.import_resolution
        if (
            binding.kind != "import"
            or import_records.get(_key(imported.occurrence)) != imported
        ):
            raise ValueError(
                "Binding import provenance disagrees with supplied import decisions"
            )
        if (
            binding.name != imported.occurrence.bound_name
            or binding.location != imported.occurrence.location
        ):
            raise ValueError("Import binding metadata disagrees with occurrence")
    elif binding.kind == "import":
        raise ValueError("Import binding lacks import provenance")


def _justified(symbol, bindings, symbols):
    for binding in bindings:
        if binding.kind == "definition":
            if (
                binding.location == symbol.location
                and binding.name == symbol.qualified_name.rsplit(".", 1)[-1]
            ):
                return True
            # Class-qualified method decisions retain their class binding.
            if symbol.kind is SymbolKind.METHOD:
                for parent in symbols.symbols.values():
                    if (
                        parent.kind is SymbolKind.CLASS
                        and parent.location == binding.location
                        and symbol.qualified_name.rsplit(".", 1)[0]
                        == parent.qualified_name
                    ):
                        return True
        imported = binding.import_resolution
        if (
            imported is not None
            and imported.member is not None
            and any(
                candidate.symbol_id == symbol.symbol_id
                for candidate in imported.member.candidates
            )
        ):
            return True
    return False


def _call_record(record, file, files, symbols, import_records):
    record.__post_init__()
    if type(record.reason) is not str or not record.reason:
        raise ValueError("Invalid call resolution reason")
    for binding in record.bindings:
        _evidence(binding, files, symbols, import_records)
    ids = (record.target_id,) if record.target_id else record.candidate_ids
    for target in ids:
        symbol = symbols.symbols.get(target)
        if symbol is None or not _justified(symbol, record.bindings, symbols):
            raise ValueError(
                "Call target lacks pinned symbol membership or binding provenance"
            )
    return DependencyRecord(
        file,
        DependencyCategory.CALL,
        record,
        record.state,
        DependencyTarget(symbol_id=record.target_id) if record.target_id else None,
        tuple(DependencyTarget(symbol_id=target) for target in record.candidate_ids),
    )


def consolidate_dependency_resolutions(
    parsed: SnapshotParseResult,
    calls: SnapshotCalls,
    symbols: SnapshotSymbols,
    imports: SnapshotImportResult,
    module_index: ModuleIndex,
    import_resolutions: tuple[ImportResolution, ...],
    call_resolutions: tuple[CallResolution, ...],
) -> SnapshotDependencies:
    """Validate structure and membership, preserving supplied resolution claims.

    The original S1 maps and unmodified S2 AST remain a trusted pair. Extraction
    and indexing are rebuilt to validate the handoff; neither resolver is rerun.
    This does not independently verify resolver semantics. S4.4's deferred global
    lookup assumptions and dynamic/anonymous/global-nonlocal limitations persist.
    Import members use their member decision; the retained ImportResolution also
    exposes the independent base-module decision for S5 and diagnostics.
    """
    if (
        not isinstance(calls, SnapshotCalls)
        or not isinstance(symbols, SnapshotSymbols)
        or not isinstance(imports, SnapshotImportResult)
        or not isinstance(module_index, ModuleIndex)
    ):
        raise TypeError("Expected typed pinned extraction and module inventories")
    if (
        calls != extract_snapshot_calls(parsed)
        or symbols != extract_snapshot_symbols(parsed)
        or imports != extract_snapshot_imports(parsed)
    ):
        raise ValueError("Extraction inventories disagree with retained S2 results")
    rebuilt = build_module_index(
        imports, symbols, ModuleIndexPolicy(module_index.source_roots)
    )
    if rebuilt != module_index:
        raise ValueError("Module index disagrees with pinned inventories")
    import_records = _resolution_map(
        import_resolutions, imports.occurrences, ImportResolution
    )
    call_records = _resolution_map(call_resolutions, calls.occurrences, CallResolution)
    files = {file.file_id: file for file in symbols.successful_files}
    records = []
    # Keep each category's native preorder, grouped in validated S2 file order.
    by_file = {file_id: ([], []) for file_id in files}
    for occurrence in imports.occurrences:
        record = import_records[_key(occurrence)]
        by_file[occurrence.location.file_id][0].append(
            _import_record(
                record, files[occurrence.location.file_id], module_index, symbols
            )
        )
    for occurrence in calls.occurrences:
        record = call_records[_key(occurrence)]
        by_file[occurrence.location.file_id][1].append(
            _call_record(
                record,
                files[occurrence.location.file_id],
                files,
                symbols,
                import_records,
            )
        )
    for imports_in_file, calls_in_file in by_file.values():
        records.extend(imports_in_file)
        records.extend(calls_in_file)
    counts = {
        category: {state: 0 for state in Resolution} for category in DependencyCategory
    }
    for record in records:
        counts[record.category][record.state] += 1
    stats = DependencyStatistics(
        *(
            ResolutionCounts(*(counts[category][state] for state in Resolution))
            for category in DependencyCategory
        )
    )
    if (
        stats.total_dependency_occurrences != len(records)
        or stats.total_import_occurrences != len(imports.occurrences)
        or stats.total_call_occurrences != len(calls.occurrences)
    ):
        raise ValueError("Dependency totals do not reconcile")
    return SnapshotDependencies(
        symbols.revision,
        symbols.successful_files,
        tuple(records),
        symbols.rejected_files,
        symbols.discovery_skips,
        symbols.content_skips,
        stats,
    )
