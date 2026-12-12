"""Conservative static module indexing and import resolution for one snapshot."""

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Generic, TypeVar

from src.ingestion.snapshot import ContentSkip, SkippedEntry
from src.parsing.imports import (
    FileExportBindings,
    ImportOccurrence,
    ImportStatementKind,
    ModuleExportBinding,
    SnapshotImportResult,
)
from src.parsing.python_ast import RejectedFile
from src.parsing.symbols import SnapshotSymbols
from src.schemas.code import CodeSymbol
from src.schemas.graph import Resolution
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    validate_location,
)


class ModuleKind(StrEnum):
    MODULE = "module"
    PACKAGE = "package"
    NAMESPACE_PACKAGE = "namespace_package"


class SourceState(StrEnum):
    PARSED = "parsed"
    REJECTED = "rejected"
    SKIPPED = "skipped"
    NAMESPACE_UNSUPPORTED = "namespace_unsupported"


class ResolutionReason(StrEnum):
    RESOLVED_MODULE = "resolved_module"
    RESOLVED_MEMBER_SYMBOL = "resolved_member_symbol"
    RESOLVED_MEMBER_SUBMODULE = "resolved_member_submodule"
    AMBIGUOUS_LOCAL_CANDIDATES = "ambiguous_local_candidates"
    MODULE_PACKAGE_COLLISION = "module_package_collision"
    REJECTED_SOURCE = "rejected_source"
    SKIPPED_SOURCE = "skipped_source"
    NAMESPACE_PACKAGE_UNSUPPORTED = "namespace_package_unsupported"
    MISSING_REPOSITORY_MODULE = "missing_repository_module"
    INCOMPLETE_INVENTORY = "incomplete_inventory"
    UNSUPPORTED_PACKAGE_CONTEXT = "unsupported_package_context"
    RELATIVE_IMPORT_BEYOND_ROOT = "relative_import_beyond_root"
    RELATIVE_CONTEXT_AMBIGUOUS = "relative_context_ambiguous"
    BASE_MODULE_NOT_RESOLVED = "base_module_not_resolved"
    AMBIGUOUS_IMPORTED_MEMBER = "ambiguous_imported_member"
    UNKNOWN_IMPORTED_MEMBER = "unknown_imported_member_or_dynamic_export"
    WILDCARD_EXPORTS_UNSUPPORTED = "wildcard_exports_unsupported"
    EXPORT_BINDING_UNVERIFIED = "export_binding_unverified"
    EXPORT_BINDING_UNCERTAIN = "export_binding_uncertain"
    EXPORT_BINDING_OVERWRITTEN = "export_binding_overwritten"
    EXPORT_BINDING_DELETED = "export_binding_deleted"
    EXPORT_BINDING_UNSUPPORTED = "export_binding_unsupported"


class MemberTargetKind(StrEnum):
    SYMBOL = "symbol"
    MODULE = "module"
    PACKAGE = "package"
    NAMESPACE_PACKAGE = "namespace_package"


@dataclass(frozen=True)
class ModuleIndexPolicy:
    """Explicit repository-relative roots; empty string means repository root.

    Root ordering does not affect results. Overlapping roots remain separate
    candidates so a caller never silently chooses a runtime import root.
    Implicit namespace packages are recorded but unsupported for selection.
    """

    source_roots: tuple[str, ...] = ("",)

    def __post_init__(self) -> None:
        if type(self.source_roots) is not tuple or not self.source_roots:
            raise TypeError("source_roots must be a nonempty tuple")
        for root in self.source_roots:
            if type(root) is not str:
                raise TypeError("source roots must be strings")
            if root and (
                root.startswith("/")
                or "\\" in root
                or re.match(r"^[A-Za-z]:", root)
                or any(part in ("", ".", "..") for part in root.split("/"))
            ):
                raise ValueError("source roots must be relative canonical POSIX paths")
        if len(set(self.source_roots)) != len(self.source_roots):
            raise ValueError("source roots must be distinct")


@dataclass(frozen=True)
class ModuleCandidate:
    module_name: str
    kind: ModuleKind
    source_root: str
    path: str
    source_file: SourceFile | None
    state: SourceState
    reason_code: str | None
    package_chain_complete: bool


@dataclass(frozen=True)
class ModuleContext:
    source_root: str
    module_name: str
    package_name: str
    supported: bool
    reason: ResolutionReason | None


@dataclass(frozen=True)
class IndexDiagnostic:
    reason: str
    path: str | None
    source_root: str | None


@dataclass(frozen=True)
class ModuleIndex:
    revision: CommitRef
    source_roots: tuple[str, ...]
    candidates: Mapping[str, tuple[ModuleCandidate, ...]]
    file_contexts: Mapping[SourceID, tuple[ModuleContext, ...]]
    symbols_by_file: Mapping[SourceID, tuple[CodeSymbol, ...]]
    successful_files: tuple[SourceFile, ...]
    rejected_files: tuple[RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]
    inventory_complete: bool
    diagnostics: tuple[IndexDiagnostic, ...]
    export_bindings: tuple[FileExportBindings, ...] = ()


@dataclass(frozen=True)
class MemberCandidate:
    name: str
    kind: MemberTargetKind
    module_name: str
    source_root: str
    path: str
    source_file: SourceFile | None
    symbol_id: SourceID | None
    state: SourceState


T = TypeVar("T")


@dataclass(frozen=True)
class ResolutionDecision(Generic[T]):
    state: Resolution
    selected: T | None
    candidates: tuple[T, ...]
    reason: ResolutionReason
    external_possible: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.state, Resolution) or not isinstance(
            self.reason, ResolutionReason
        ):
            raise TypeError("Expected shared resolution state and parser reason")
        if type(self.external_possible) is not bool:
            raise TypeError("external_possible must be a bool")
        if type(self.candidates) is not tuple:
            raise TypeError("resolution candidates must be an immutable tuple")
        if self.state is Resolution.RESOLVED:
            if self.selected is None or len(self.candidates) != 1:
                raise ValueError(
                    "Resolved decisions require exactly one selected target"
                )
            if self.selected != self.candidates[0]:
                raise ValueError("Selected target must be the sole candidate")
        elif self.state is Resolution.UNCERTAIN:
            if self.selected is not None or not self.candidates:
                raise ValueError(
                    "Uncertain decisions require candidates and no selection"
                )
        elif self.selected is not None or self.candidates:
            raise ValueError("Unresolved decisions cannot contain targets")


@dataclass(frozen=True)
class ImportResolution:
    occurrence: ImportOccurrence
    target_module: str | None
    module: ResolutionDecision[ModuleCandidate]
    member: ResolutionDecision[MemberCandidate] | None
    relative_contexts: tuple[str, ...]


@dataclass(frozen=True)
class _Source:
    path: str
    source_file: SourceFile | None
    state: SourceState
    reason_code: str | None


def _valid_file(file: SourceFile, revision: CommitRef) -> SourceFile:
    if not isinstance(file, SourceFile):
        raise TypeError("Expected a source file record")
    validated = SourceFile.model_validate(file.model_dump(warnings=False))
    if validated != file or validated.revision != revision:
        raise ValueError("Invalid or cross-revision source file")
    return validated


def _validate_inputs(
    imports: SnapshotImportResult, symbols: SnapshotSymbols
) -> tuple[dict[SourceID, SourceFile], dict[SourceID, tuple[CodeSymbol, ...]]]:
    if not isinstance(imports, SnapshotImportResult) or not isinstance(
        symbols, SnapshotSymbols
    ):
        raise TypeError("Expected S4.1 imports and S3 symbols")
    revision = CommitRef.model_validate(imports.revision.model_dump(warnings=False))
    if revision != symbols.revision:
        raise ValueError("Import and symbol results belong to different revisions")
    if (
        imports.successful_files != symbols.successful_files
        or imports.rejected_files != symbols.rejected_files
        or imports.discovery_skips != symbols.discovery_skips
        or imports.content_skips != symbols.content_skips
    ):
        raise ValueError("S3 and S4.1 inventories disagree")
    if not all(
        type(items) is tuple
        for items in (
            imports.occurrences,
            imports.successful_files,
            imports.rejected_files,
            imports.discovery_skips,
            imports.content_skips,
        )
    ):
        raise TypeError("Expected immutable S4.1 inventories")

    files: dict[SourceID, SourceFile] = {}
    paths: set[str] = set()
    for file in (
        *imports.successful_files,
        *(r.source_file for r in imports.rejected_files),
    ):
        valid = _valid_file(file, revision)
        if valid.file_id in files or valid.path in paths:
            raise ValueError("Duplicate source file in S4.1 inventory")
        files[valid.file_id] = valid
        paths.add(valid.path)

    ordinals: dict[SourceID, int] = defaultdict(int)
    for occurrence in imports.occurrences:
        if not isinstance(occurrence, ImportOccurrence):
            raise TypeError("Invalid S4.1 import occurrence")
        file = files.get(occurrence.location.file_id)
        if file is None or file not in imports.successful_files:
            raise ValueError("Import occurrence has no successful source file")
        validate_location(occurrence.location, file)
        if occurrence.ordinal != ordinals[file.file_id]:
            raise ValueError("Import occurrence ordinals are inconsistent")
        ordinals[file.file_id] += 1

    if not isinstance(symbols.symbols, Mapping):
        raise TypeError("Expected an S3 symbol mapping")
    by_file: dict[SourceID, list[CodeSymbol]] = defaultdict(list)
    for symbol_id, symbol in symbols.symbols.items():
        validated = CodeSymbol.model_validate(symbol.model_dump(warnings=False))
        if symbol_id != validated.symbol_id:
            raise ValueError("S3 symbol index key disagrees with symbol identity")
        file = files.get(validated.location.file_id)
        if file is None or file not in imports.successful_files:
            raise ValueError("S3 symbol has no successful source file")
        validate_location(validated.location, file)
        by_file[file.file_id].append(validated)
    _validate_export_bindings(imports, symbols.symbols, files)
    return files, {key: tuple(value) for key, value in by_file.items()}


def _validate_export_bindings(imports, symbols, files):
    proofs = imports.export_bindings
    if type(proofs) is not tuple:
        raise TypeError("Export evidence must be an immutable tuple")
    if not proofs:
        return  # Legacy records lack proof; their member targets stay unverified.
    if len(proofs) != len(imports.successful_files):
        raise ValueError("Export evidence does not cover successful files")
    for proof, expected in zip(proofs, imports.successful_files, strict=True):
        if not isinstance(proof, FileExportBindings) or proof.source_file != expected:
            raise ValueError("Export evidence source inventory differs")
        if (
            files.get(expected.file_id) != expected
            or type(proof.operations) is not tuple
        ):
            raise ValueError("Invalid export evidence metadata")
        for operation in proof.operations:
            if not isinstance(operation, ModuleExportBinding) or operation.kind not in {
                "definition",
                "write",
                "overwrite",
                "delete",
                "dynamic",
            }:
                raise ValueError("Invalid export binding operation")
            if type(operation.conditional) is not bool:
                raise ValueError("Invalid export condition flag")
            if operation.name is None:
                if operation.kind != "dynamic":
                    raise ValueError("Only dynamic effects may omit a name")
            elif type(operation.name) is not str or not operation.name.isidentifier():
                raise ValueError("Invalid export binding name")
            if operation.kind == "definition":
                symbol = symbols.get(operation.symbol_id)
                if (
                    symbol is None
                    or symbol.location.file_id != expected.file_id
                    or symbol.qualified_name != operation.name
                ):
                    raise ValueError("Export definition lacks a matching pinned symbol")
            elif operation.symbol_id is not None:
                raise ValueError("Non-definition export operation has a symbol ID")


@dataclass(frozen=True)
class _ExportStatus:
    symbol_ids: frozenset[SourceID] | None
    uncertain: bool
    blocks_submodule: bool
    reason: ResolutionReason


def _export_status(index, file_id, name):
    proof = next(
        (p for p in index.export_bindings if p.source_file.file_id == file_id), None
    )
    if proof is None:
        return _ExportStatus(
            None, True, False, ResolutionReason.EXPORT_BINDING_UNVERIFIED
        )
    candidates = set()
    uncertain = dynamic = blocked = False
    reason = ResolutionReason.UNKNOWN_IMPORTED_MEMBER
    for operation in proof.operations:
        if operation.kind == "dynamic" and operation.name in (None, name):
            dynamic = True
        elif operation.name == name:
            if operation.kind == "definition":
                candidates.add(operation.symbol_id)
                uncertain |= operation.conditional
                if not operation.conditional:
                    blocked = False
                reason = ResolutionReason.EXPORT_BINDING_UNCERTAIN
            elif operation.conditional:
                uncertain = True
            else:
                candidates.clear()
                uncertain = False
                blocked = operation.kind != "delete"
                reason = {
                    "write": ResolutionReason.EXPORT_BINDING_UNSUPPORTED,
                    "overwrite": ResolutionReason.EXPORT_BINDING_OVERWRITTEN,
                    "delete": ResolutionReason.EXPORT_BINDING_DELETED,
                }[operation.kind]
    # Missing attributes may be supplied by module __getattr__ before package
    # submodule fallback. Its unknown return value is never a symbol candidate.
    hook = False
    if not candidates:
        for operation in proof.operations:
            if operation.kind == "dynamic" and operation.name in (None, "__getattr__"):
                hook = True
            elif operation.name == "__getattr__":
                if operation.kind == "delete" and not operation.conditional:
                    hook = False
                elif operation.kind != "delete":
                    # A noncallable overwrite may fail instead of importing a
                    # child, so it cannot justify a resolved submodule either.
                    hook = True
    return _ExportStatus(
        frozenset(candidates), uncertain or dynamic or hook, blocked, reason
    )


def _under_root(path: str, root: str) -> str | None:
    if not root:
        return path
    prefix = root + "/"
    return path[len(prefix) :] if path.startswith(prefix) else None


def _module_parts(
    path: str, root: str
) -> tuple[tuple[str, ...], tuple[str, ...], ModuleKind] | None:
    relative = _under_root(path, root)
    if relative is None or not relative.endswith(".py"):
        return None
    original = relative[:-3].split("/")
    kind = ModuleKind.MODULE
    if original[-1] == "__init__":
        original = original[:-1]
        kind = ModuleKind.PACKAGE
    if not original:
        return None
    if any(not part.isidentifier() for part in original):
        return None
    # AST import identifiers are normalized by Python; physical path components
    # are literal lookup names, including the parent of a relative import.
    return tuple(original), tuple(original), kind


def _candidate_key(candidate: ModuleCandidate) -> tuple[str, str, str, str, str]:
    return (
        candidate.source_root,
        candidate.path,
        candidate.kind.value,
        candidate.state.value,
        candidate.source_file.file_id if candidate.source_file else "",
    )


def _module_candidate(
    source: _Source,
    root: str,
    parts: tuple[str, ...],
    kind: ModuleKind,
) -> ModuleCandidate:
    return ModuleCandidate(
        ".".join(parts),
        kind,
        root,
        source.path,
        source.source_file,
        source.state,
        source.reason_code,
        False,
    )


def build_module_index(
    imports: SnapshotImportResult,
    symbols: SnapshotSymbols,
    policy: ModuleIndexPolicy = ModuleIndexPolicy(),
) -> ModuleIndex:
    """Index parsed modules and retain rejected/skipped paths as incomplete candidates.

    Only explicitly configured repository-relative roots are considered. Physical
    module keys retain literal path spelling; Python normalizes AST identifiers.
    Relative parents retain their physical package spelling. Namespace directories are
    represented as unsupported candidates and are never selected as resolved.
    """
    if not isinstance(policy, ModuleIndexPolicy):
        raise TypeError("Expected a ModuleIndexPolicy")
    _files, symbols_by_file = _validate_inputs(imports, symbols)
    revision = CommitRef.model_validate(imports.revision.model_dump(warnings=False))
    sources: list[_Source] = []
    for file in imports.successful_files:
        sources.append(_Source(file.path, file, SourceState.PARSED, None))
    for rejected in imports.rejected_files:
        sources.append(
            _Source(
                rejected.source_file.path,
                rejected.source_file,
                SourceState.REJECTED,
                type(rejected.reason).__name__,
            )
        )

    complete = True
    diagnostics: list[IndexDiagnostic] = []
    for skip in imports.content_skips:
        if not isinstance(skip, ContentSkip):
            raise TypeError("Invalid S1 content skip")
        path = skip.entry.path
        if path.endswith(".py"):
            sources.append(_Source(path, None, SourceState.SKIPPED, skip.reason_code))
            complete = False
    for skip in imports.discovery_skips:
        if not isinstance(skip, SkippedEntry) or type(skip.path_bytes) is not bytes:
            raise TypeError("Invalid S1 discovery skip")
        try:
            path = skip.path_bytes.decode("utf-8")
        except UnicodeDecodeError:
            if skip.path_bytes.endswith(b".py"):
                complete = False
                diagnostics.append(
                    IndexDiagnostic("undecodable_python_path", None, None)
                )
            continue
        if path.endswith(".py"):
            sources.append(_Source(path, None, SourceState.SKIPPED, skip.reason))
            complete = False

    source_paths: set[str] = set()
    for source in sources:
        if source.path in source_paths:
            raise ValueError("A source path has multiple S1 inventory states")
        source_paths.add(source.path)
        if source.state is SourceState.REJECTED:
            complete = False

    by_name_root: dict[tuple[str, str], list[ModuleCandidate]] = defaultdict(list)
    candidate_parts: dict[tuple[str, str, str], tuple[str, ...]] = {}
    source_candidates: dict[SourceID, list[ModuleCandidate]] = defaultdict(list)
    for source in sources:
        matched_roots = []
        for root in sorted(policy.source_roots):
            relative = _under_root(source.path, root)
            if relative is not None:
                matched_roots.append((root, relative))
        if source.path.endswith(".py") and not matched_roots:
            complete = False
            diagnostics.append(
                IndexDiagnostic("outside_configured_roots", source.path, None)
            )
        for root, relative in matched_roots:
            module = _module_parts(source.path, root)
            if module is None:
                if relative.endswith(".py"):
                    diagnostics.append(
                        IndexDiagnostic("unsupported_module_path", source.path, root)
                    )
                continue
            parts, original_parts, kind = module
            candidate = _module_candidate(source, root, parts, kind)
            by_name_root[(root, candidate.module_name)].append(candidate)
            candidate_parts[(root, candidate.module_name, candidate.path)] = (
                original_parts
            )
            if source.source_file is not None:
                source_candidates[source.source_file.file_id].append(candidate)

    # Record implicit namespace directories, but never treat them as inspected
    # regular packages. A module/package name collision remains a conflict.
    namespaces: list[ModuleCandidate] = []
    for (root, module_name), candidates in tuple(by_name_root.items()):
        parts = tuple(module_name.split("."))
        original_parts = candidate_parts[(root, module_name, candidates[0].path)]
        for depth in range(1, len(parts)):
            prefix = ".".join(parts[:depth])
            existing = by_name_root.get((root, prefix), ())
            if any(
                candidate.kind in (ModuleKind.PACKAGE, ModuleKind.MODULE)
                for candidate in existing
            ):
                continue
            directory = "/".join(original_parts[:depth])
            path = f"{root}/{directory}" if root else directory
            namespace = ModuleCandidate(
                prefix,
                ModuleKind.NAMESPACE_PACKAGE,
                root,
                path,
                None,
                SourceState.NAMESPACE_UNSUPPORTED,
                "implicit_namespace_package",
                False,
            )
            if namespace not in namespaces:
                namespaces.append(namespace)
    for candidate in namespaces:
        by_name_root[(candidate.source_root, candidate.module_name)].append(candidate)

    def parent_chain_complete(candidate: ModuleCandidate) -> bool:
        parts = candidate.module_name.split(".")
        for depth in range(1, len(parts)):
            parents = by_name_root.get(
                (candidate.source_root, ".".join(parts[:depth])), ()
            )
            if (
                len(parents) != 1
                or parents[0].kind is not ModuleKind.PACKAGE
                or parents[0].state is not SourceState.PARSED
            ):
                return False
        return True

    candidates_by_name: dict[str, list[ModuleCandidate]] = defaultdict(list)
    candidates_by_root_name: dict[tuple[str, str], list[ModuleCandidate]] = defaultdict(
        list
    )
    for (root, name), items in by_name_root.items():
        for item in items:
            if item.kind is ModuleKind.NAMESPACE_PACKAGE:
                candidate = item
            else:
                candidate = ModuleCandidate(
                    item.module_name,
                    item.kind,
                    item.source_root,
                    item.path,
                    item.source_file,
                    item.state,
                    item.reason_code,
                    parent_chain_complete(item),
                )
            candidates_by_name[name].append(candidate)
            candidates_by_root_name[(root, name)].append(candidate)
            if candidate.source_file is not None:
                source_candidates[candidate.source_file.file_id] = [
                    candidate
                    if old.path == candidate.path
                    and old.source_root == candidate.source_root
                    else old
                    for old in source_candidates[candidate.source_file.file_id]
                ]

    frozen_candidates = {
        name: tuple(sorted(items, key=_candidate_key))
        for name, items in sorted(candidates_by_name.items())
    }
    contexts: dict[SourceID, tuple[ModuleContext, ...]] = {}
    for file_id, items in source_candidates.items():
        contexts_for_file = []
        for candidate in sorted(items, key=_candidate_key):
            parts = candidate.module_name.split(".")
            if candidate.kind is ModuleKind.PACKAGE:
                package_name = candidate.module_name
            else:
                package_name = ".".join(parts[:-1])
            supported = candidate.package_chain_complete and bool(package_name)
            reason = None
            if not package_name:
                reason = ResolutionReason.UNSUPPORTED_PACKAGE_CONTEXT
            elif not candidate.package_chain_complete:
                reason = ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED
            contexts_for_file.append(
                ModuleContext(
                    candidate.source_root,
                    candidate.module_name,
                    package_name,
                    supported,
                    reason,
                )
            )
        contexts[file_id] = tuple(contexts_for_file)

    return ModuleIndex(
        revision,
        tuple(sorted(policy.source_roots)),
        MappingProxyType(frozen_candidates),
        MappingProxyType(contexts),
        MappingProxyType(dict(symbols_by_file)),
        imports.successful_files,
        imports.rejected_files,
        imports.discovery_skips,
        imports.content_skips,
        complete,
        tuple(
            sorted(
                diagnostics, key=lambda d: (d.path or "", d.source_root or "", d.reason)
            )
        ),
        imports.export_bindings,
    )


def _unique_candidates(candidates):
    found = {}
    for candidate in candidates:
        if isinstance(candidate, MemberCandidate) and candidate.symbol_id is not None:
            key = ("symbol", candidate.symbol_id)
        else:
            key = ("module", *_candidate_key(candidate))
        found[key] = candidate
    return tuple(found[key] for key in sorted(found))


def _unresolved(reason: ResolutionReason, external_possible: bool = False):
    return ResolutionDecision(
        Resolution.UNRESOLVED, None, (), reason, external_possible
    )


def _module_decision(
    index: ModuleIndex,
    name: str | None,
    *,
    external_possible: bool,
) -> ResolutionDecision[ModuleCandidate]:
    if not name:
        return _unresolved(ResolutionReason.UNSUPPORTED_PACKAGE_CONTEXT)
    candidates = index.candidates.get(name, ())
    if not candidates:
        reason = (
            ResolutionReason.INCOMPLETE_INVENTORY
            if not index.inventory_complete
            else ResolutionReason.MISSING_REPOSITORY_MODULE
        )
        return _unresolved(reason, external_possible)
    if len(candidates) > 1:
        kinds = {candidate.kind for candidate in candidates}
        reason = (
            ResolutionReason.MODULE_PACKAGE_COLLISION
            if ModuleKind.MODULE in kinds and ModuleKind.PACKAGE in kinds
            else ResolutionReason.AMBIGUOUS_LOCAL_CANDIDATES
        )
        return ResolutionDecision(Resolution.UNCERTAIN, None, candidates, reason)
    (candidate,) = candidates
    if candidate.state is SourceState.NAMESPACE_UNSUPPORTED:
        return ResolutionDecision(
            Resolution.UNCERTAIN,
            None,
            candidates,
            ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED,
        )
    if candidate.state is SourceState.REJECTED:
        return ResolutionDecision(
            Resolution.UNCERTAIN, None, candidates, ResolutionReason.REJECTED_SOURCE
        )
    if candidate.state is SourceState.SKIPPED:
        return ResolutionDecision(
            Resolution.UNCERTAIN, None, candidates, ResolutionReason.SKIPPED_SOURCE
        )
    if not candidate.package_chain_complete:
        return ResolutionDecision(
            Resolution.UNCERTAIN,
            None,
            candidates,
            ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED,
        )
    return ResolutionDecision(
        Resolution.RESOLVED,
        candidate,
        candidates,
        ResolutionReason.RESOLVED_MODULE,
    )


def _relative_target(
    occurrence: ImportOccurrence, context: ModuleContext
) -> tuple[str | None, ResolutionReason | None]:
    if not context.supported or not context.package_name:
        return None, context.reason or ResolutionReason.UNSUPPORTED_PACKAGE_CONTEXT
    package_parts = context.package_name.split(".")
    if occurrence.level > len(package_parts):
        return None, ResolutionReason.RELATIVE_IMPORT_BEYOND_ROOT
    keep = len(package_parts) - (occurrence.level - 1)
    if keep < 0:
        return None, ResolutionReason.RELATIVE_IMPORT_BEYOND_ROOT
    target_parts = package_parts[:keep]
    if occurrence.module:
        target_parts.extend(occurrence.module.split("."))
    if not target_parts:
        return None, ResolutionReason.RELATIVE_IMPORT_BEYOND_ROOT
    return ".".join(target_parts), None


def _member_candidate_key(candidate: MemberCandidate) -> tuple[str, str, str, str, str]:
    return (
        candidate.module_name,
        candidate.name,
        candidate.source_root,
        candidate.path,
        candidate.symbol_id or "",
    )


def _member_candidates(
    index: ModuleIndex,
    bases: tuple[ModuleCandidate, ...],
    member: str,
) -> tuple[MemberCandidate, ...]:
    candidates: list[MemberCandidate] = []
    for base in bases:
        if base.state is not SourceState.PARSED or base.source_file is None:
            continue
        status = _export_status(index, base.source_file.file_id, member)
        if base.kind is ModuleKind.PACKAGE and not status.blocks_submodule:
            child_name = f"{base.module_name}.{member}"
            for child in index.candidates.get(child_name, ()):
                candidates.append(
                    MemberCandidate(
                        member,
                        {
                            ModuleKind.MODULE: MemberTargetKind.MODULE,
                            ModuleKind.PACKAGE: MemberTargetKind.PACKAGE,
                            ModuleKind.NAMESPACE_PACKAGE: MemberTargetKind.NAMESPACE_PACKAGE,
                        }[child.kind],
                        child.module_name,
                        child.source_root,
                        child.path,
                        child.source_file,
                        None,
                        child.state,
                    )
                )
        for symbol in index.symbols_by_file.get(base.source_file.file_id, ()):
            if symbol.qualified_name == member and (
                status.symbol_ids is None or symbol.symbol_id in status.symbol_ids
            ):
                candidates.append(
                    MemberCandidate(
                        member,
                        MemberTargetKind.SYMBOL,
                        base.module_name,
                        base.source_root,
                        base.path,
                        base.source_file,
                        symbol.symbol_id,
                        SourceState.PARSED,
                    )
                )
    return tuple(sorted(_unique_candidates(candidates), key=_member_candidate_key))


def _member_decision(
    index: ModuleIndex,
    module: ResolutionDecision[ModuleCandidate],
    occurrence: ImportOccurrence,
) -> ResolutionDecision[MemberCandidate]:
    if occurrence.wildcard:
        return _unresolved(ResolutionReason.WILDCARD_EXPORTS_UNSUPPORTED)
    if module.state is Resolution.UNRESOLVED:
        return _unresolved(ResolutionReason.BASE_MODULE_NOT_RESOLVED)
    bases = module.candidates
    candidates = _member_candidates(index, bases, occurrence.member or "")
    if not candidates:
        for base in bases:
            if base.source_file is not None and base.state is SourceState.PARSED:
                status = _export_status(
                    index, base.source_file.file_id, occurrence.member
                )
                if (
                    status.blocks_submodule
                    or status.reason is ResolutionReason.EXPORT_BINDING_DELETED
                ):
                    return _unresolved(status.reason)
        reason = (
            ResolutionReason.INCOMPLETE_INVENTORY
            if not index.inventory_complete
            else ResolutionReason.UNKNOWN_IMPORTED_MEMBER
        )
        return _unresolved(reason)
    if len(candidates) > 1 or module.state is Resolution.UNCERTAIN:
        return ResolutionDecision(
            Resolution.UNCERTAIN,
            None,
            candidates,
            ResolutionReason.AMBIGUOUS_IMPORTED_MEMBER,
        )
    candidate = candidates[0]
    if candidate.state is not SourceState.PARSED:
        reason = {
            SourceState.REJECTED: ResolutionReason.REJECTED_SOURCE,
            SourceState.SKIPPED: ResolutionReason.SKIPPED_SOURCE,
            SourceState.NAMESPACE_UNSUPPORTED: ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED,
        }[candidate.state]
        return ResolutionDecision(Resolution.UNCERTAIN, None, candidates, reason)
    for base in bases:
        if base.source_file is not None:
            status = _export_status(index, base.source_file.file_id, occurrence.member)
            if status.uncertain:
                return ResolutionDecision(
                    Resolution.UNCERTAIN,
                    None,
                    candidates,
                    ResolutionReason.EXPORT_BINDING_UNVERIFIED
                    if status.symbol_ids is None
                    else ResolutionReason.EXPORT_BINDING_UNCERTAIN,
                )
    reason = (
        ResolutionReason.RESOLVED_MEMBER_SYMBOL
        if candidate.kind is MemberTargetKind.SYMBOL
        else ResolutionReason.RESOLVED_MEMBER_SUBMODULE
    )
    return ResolutionDecision(Resolution.RESOLVED, candidate, candidates, reason)


def resolve_imports(
    imports: SnapshotImportResult, index: ModuleIndex
) -> tuple[ImportResolution, ...]:
    """Resolve import module targets and known S3 members without loading code.

    A missing absolute module is unresolved and marked only as a possible
    external dependency. Imported names are checked against top-level S3 symbols
    and package submodule candidates; variables, re-exports, ``__all__``, dynamic
    exports and runtime hooks remain unknown.
    """
    if not isinstance(imports, SnapshotImportResult) or not isinstance(
        index, ModuleIndex
    ):
        raise TypeError("Expected S4.1 imports and a module index")
    revision = CommitRef.model_validate(imports.revision.model_dump(warnings=False))
    if revision != index.revision:
        raise ValueError("Import result and module index revisions differ")
    if (
        imports.successful_files != index.successful_files
        or imports.rejected_files != index.rejected_files
        or imports.discovery_skips != index.discovery_skips
        or imports.content_skips != index.content_skips
        or imports.export_bindings != index.export_bindings
    ):
        raise ValueError("Import and module index inventories disagree")
    if type(imports.occurrences) is not tuple:
        raise TypeError("Expected immutable import occurrences")
    files = {
        file.file_id: _valid_file(file, revision) for file in index.successful_files
    }
    for rejected in index.rejected_files:
        _valid_file(rejected.source_file, revision)
    _validate_export_bindings(
        imports,
        {s.symbol_id: s for group in index.symbols_by_file.values() for s in group},
        files,
    )
    ordinals: dict[SourceID, int] = defaultdict(int)
    for occurrence in imports.occurrences:
        if not isinstance(occurrence, ImportOccurrence):
            raise TypeError("Invalid S4.1 import occurrence")
        file = files.get(occurrence.location.file_id)
        if file is None:
            raise ValueError("Import occurrence has no successful source file")
        validate_location(occurrence.location, file)
        if occurrence.ordinal != ordinals[file.file_id]:
            raise ValueError("Import occurrence ordinals are inconsistent")
        ordinals[file.file_id] += 1
    results: list[ImportResolution] = []
    for occurrence in imports.occurrences:
        if occurrence.statement_kind is ImportStatementKind.IMPORT:
            target = occurrence.module
            decision = _module_decision(index, target, external_possible=True)
            results.append(ImportResolution(occurrence, target, decision, None, ()))
            continue

        contexts = index.file_contexts.get(occurrence.location.file_id, ())
        if occurrence.level == 0:
            target = occurrence.module
            decision = _module_decision(index, target, external_possible=True)
            context_names = ()
        else:
            computed: set[str] = set()
            context_errors: set[ResolutionReason] = set()
            for context in contexts:
                resolved, error = _relative_target(occurrence, context)
                if error is not None:
                    context_errors.add(error)
                elif resolved is not None:
                    computed.add(resolved)
            if not contexts:
                context_errors.add(ResolutionReason.UNSUPPORTED_PACKAGE_CONTEXT)
            context_names = tuple(sorted(computed))
            if len(computed) == 1 and not context_errors:
                target = next(iter(computed))
                decision = _module_decision(index, target, external_possible=False)
            elif computed:
                target = None
                possible = _unique_candidates(
                    candidate
                    for name in computed
                    for candidate in index.candidates.get(name, ())
                )
                if possible:
                    decision = ResolutionDecision(
                        Resolution.UNCERTAIN,
                        None,
                        possible,
                        ResolutionReason.RELATIVE_CONTEXT_AMBIGUOUS,
                    )
                else:
                    reason = min(
                        context_errors or {ResolutionReason.RELATIVE_CONTEXT_AMBIGUOUS},
                        key=lambda value: value.value,
                    )
                    decision = _unresolved(reason)
            else:
                target = None
                reason = min(
                    context_errors or {ResolutionReason.UNSUPPORTED_PACKAGE_CONTEXT},
                    key=lambda value: value.value,
                )
                decision = _unresolved(reason)

        member = _member_decision(index, decision, occurrence)
        results.append(
            ImportResolution(occurrence, target, decision, member, context_names)
        )
    return tuple(results)
