"""Extract ordered import occurrences from trusted, retained S2 ASTs."""

import ast
from dataclasses import dataclass
from enum import StrEnum

from src.ingestion.snapshot import ContentSkip, SkippedEntry
from src.parsing.python_ast import (
    _OBSERVED_TYPES,
    NodeObservation,
    ObservationResult,
    ParseResult,
    RejectedFile,
    SnapshotParseResult,
)
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)


class ImportStatementKind(StrEnum):
    IMPORT = "import"
    FROM_IMPORT = "from_import"


@dataclass(frozen=True)
class ImportOccurrence:
    """One imported name, in statement and alias order within its source file.

    ``(location.file_id, ordinal)`` identifies this occurrence in a file. Names
    are the AST's normalized values; use the paired S1 source maps for spelling.
    """

    ordinal: int
    statement_kind: ImportStatementKind
    module: str | None
    member: str | None
    alias: str | None
    level: int
    bound_name: str | None
    wildcard: bool
    location: SourceLocation

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("ordinal must be a nonnegative integer")
        if not isinstance(self.statement_kind, ImportStatementKind):
            raise TypeError("Expected an import statement kind")
        if type(self.level) is not int or self.level < 0:
            raise ValueError("Import level must be a nonnegative integer")
        if type(self.wildcard) is not bool:
            raise TypeError("Expected a wildcard flag")
        if self.alias is not None and (
            type(self.alias) is not str or not self.alias.isidentifier()
        ):
            raise ValueError("Invalid import alias")
        if not isinstance(self.location, SourceLocation):
            raise TypeError("Expected a pinned source location")
        if SourceLocation.model_validate(self.location.model_dump()) != self.location:
            raise ValueError("Invalid source location")

        if self.statement_kind is ImportStatementKind.IMPORT:
            if (
                type(self.module) is not str
                or not self.module
                or any(not part.isidentifier() for part in self.module.split("."))
                or self.member is not None
                or self.level != 0
                or self.wildcard
            ):
                raise ValueError("Invalid ordinary import occurrence")
            expected_bound = self.alias or self.module.split(".", 1)[0]
        else:
            if self.module not in (None, "") and (
                type(self.module) is not str
                or any(not part.isidentifier() for part in self.module.split("."))
            ):
                raise ValueError("Invalid from-import module")
            if self.level == 0 and not self.module:
                raise ValueError("Absolute from-import requires a module")
            if type(self.member) is not str or not self.member:
                raise ValueError("Invalid imported member")
            expected_wildcard = self.member == "*"
            if self.wildcard != expected_wildcard:
                raise ValueError("Wildcard flag disagrees with imported member")
            if not expected_wildcard and not self.member.isidentifier():
                raise ValueError("Invalid imported member")
            if expected_wildcard and self.alias is not None:
                raise ValueError("Wildcard import cannot have an alias")
            expected_bound = None if expected_wildcard else (self.alias or self.member)

        if self.bound_name != expected_bound:
            raise ValueError("Bound name disagrees with import binding semantics")


@dataclass(frozen=True)
class ModuleExportBinding:
    """One static module binding operation, or a possible dynamic mutation.

    Symbol identities come from S3. Operations carry no runtime execution claim.
    """

    name: str | None
    kind: str
    conditional: bool
    symbol_id: SourceID | None = None


@dataclass(frozen=True)
class FileExportBindings:
    source_file: SourceFile
    operations: tuple[ModuleExportBinding, ...]


@dataclass(frozen=True)
class SnapshotImportResult:
    revision: CommitRef
    occurrences: tuple[ImportOccurrence, ...]
    successful_files: tuple[SourceFile, ...]
    rejected_files: tuple[RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]
    export_bindings: tuple[FileExportBindings, ...] = ()


def _children(node: ast.AST):
    """Yield AST field/list children in the same deterministic order as S2."""
    yield from ast.iter_child_nodes(node)


def _validated_source_file(result: ObservationResult) -> SourceFile:
    file = result.parsed.source_file
    if not isinstance(file, SourceFile):
        raise TypeError("Expected S2 source file metadata")
    validated = SourceFile.model_validate(file.model_dump(warnings=False))
    if validated != file:
        raise ValueError("Invalid S2 source file metadata")
    return validated


def _location(node: ast.AST, file: SourceFile) -> SourceLocation:
    coordinates = tuple(
        getattr(node, name, None)
        for name in ("lineno", "col_offset", "end_lineno", "end_col_offset")
    )
    if any(type(value) is not int for value in coordinates):
        raise ValueError("Import has missing or invalid source coordinates")
    start_line, start_column, end_line, end_column = coordinates
    if (
        start_column < 0
        or end_column < 0
        or (end_line, end_column) < (start_line, start_column)
    ):
        raise ValueError("Import has reversed source coordinates")
    location = SourceLocation(
        file_id=file.file_id,
        start_line=start_line,
        end_line=end_line,
    )
    validate_location(location, file)
    return location


def _alias_fields(alias: ast.alias) -> tuple[str, str | None]:
    if not isinstance(alias, ast.alias):
        raise TypeError("Import names must be AST aliases")
    name, asname = alias.name, alias.asname
    if (
        type(name) is not str
        or not name
        or (
            asname is not None
            and (type(asname) is not str or not asname.isidentifier())
        )
    ):
        raise ValueError("Malformed AST import alias")
    return name, asname


def _occurrences_for(
    node: ast.Import | ast.ImportFrom,
    file: SourceFile,
    start_ordinal: int,
) -> tuple[ImportOccurrence, ...]:
    location = _location(node, file)
    occurrences: list[ImportOccurrence] = []
    if isinstance(node, ast.Import):
        if not node.names:
            raise ValueError("Import statement has no imported names")
        for alias in node.names:
            name, asname = _alias_fields(alias)
            if any(not part.isidentifier() for part in name.split(".")):
                raise ValueError("Malformed imported module name")
            occurrences.append(
                ImportOccurrence(
                    ordinal=start_ordinal + len(occurrences),
                    statement_kind=ImportStatementKind.IMPORT,
                    module=name,
                    member=None,
                    alias=asname,
                    level=0,
                    bound_name=asname or name.split(".", 1)[0],
                    wildcard=False,
                    location=location,
                )
            )
        return tuple(occurrences)

    module, level = node.module, node.level
    if module not in (None, "") and (
        type(module) is not str
        or any(not part.isidentifier() for part in module.split("."))
    ):
        raise ValueError("Malformed from-import module")
    if type(level) is not int or level < 0 or (level == 0 and not module):
        raise ValueError("Malformed from-import level or module")
    for alias in node.names:
        member, asname = _alias_fields(alias)
        wildcard = member == "*"
        if not wildcard and not member.isidentifier():
            raise ValueError("Malformed imported member")
        if wildcard and asname is not None:
            raise ValueError("Wildcard import cannot have an alias")
        occurrences.append(
            ImportOccurrence(
                ordinal=start_ordinal + len(occurrences),
                statement_kind=ImportStatementKind.FROM_IMPORT,
                module=module,
                member=member,
                alias=asname,
                level=level,
                bound_name=None if wildcard else (asname or member),
                wildcard=wildcard,
                location=location,
            )
        )
    if not occurrences:
        raise ValueError("Import statement has no imported names")
    return tuple(occurrences)


def extract_file_imports(result: ObservationResult) -> tuple[ImportOccurrence, ...]:
    """Extract imports from one successful S2 result without reading source again.

    This assumes the original S1 maps remain paired with an unmodified S2 AST.
    S2 observations do not authenticate name-only AST mutations. Import names
    are AST-normalized; exact original spelling comes from the pinned S1 text.
    The output records static syntax and does not prove that an import executes.
    """
    if not isinstance(result, ObservationResult) or not isinstance(
        result.outcome, tuple
    ):
        raise TypeError("Expected a successful S2 observation")
    if not isinstance(result.parsed, ParseResult) or not isinstance(
        result.parsed.outcome, ast.Module
    ):
        raise TypeError("Expected a retained S2 AST module")
    if type(result.visited_nodes) is not int or result.visited_nodes < 1:
        raise ValueError("Invalid S2 visit count")
    file = _validated_source_file(result)

    stack = [iter((result.parsed.outcome,))]
    imports: list[ImportOccurrence] = []
    visited = observed = 0
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        if visited >= result.visited_nodes:
            raise ValueError("AST traversal exceeds the S2 visit count")
        visited += 1
        if isinstance(node, _OBSERVED_TYPES):
            if observed >= len(result.outcome):
                raise ValueError("AST has more observed nodes than S2")
            actual = NodeObservation(
                type(node).__name__,
                getattr(node, "lineno", None),
                getattr(node, "col_offset", None),
                getattr(node, "end_lineno", None),
                getattr(node, "end_col_offset", None),
            )
            if result.outcome[observed] != actual:
                raise ValueError("AST observations disagree with S2")
            observed += 1
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.extend(_occurrences_for(node, file, len(imports)))
        stack.append(iter(_children(node)))

    if visited != result.visited_nodes or observed != len(result.outcome):
        raise ValueError("S2 traversal or observation totals disagree with AST")
    return tuple(imports)


def extract_snapshot_imports(parsed: SnapshotParseResult) -> SnapshotImportResult:
    """Extract imports in validated S2 path order and preserve its full inventory."""
    inventory = extract_snapshot_symbols(parsed)
    occurrences: list[ImportOccurrence] = []
    bindings = []
    symbols_by_file = {}
    for symbol in inventory.symbols.values():
        if "." not in symbol.qualified_name:
            symbols_by_file[
                (
                    symbol.location.file_id,
                    symbol.location.start_line,
                    symbol.qualified_name,
                )
            ] = symbol.symbol_id
    for entry in parsed.files:
        if isinstance(entry, ObservationResult):
            occurrences.extend(extract_file_imports(entry))
            bindings.append(_module_export_bindings(entry, symbols_by_file))
    return SnapshotImportResult(
        inventory.revision,
        tuple(occurrences),
        inventory.successful_files,
        inventory.rejected_files,
        inventory.discovery_skips,
        inventory.content_skips,
        tuple(bindings),
    )


def _module_export_bindings(result, symbols):
    """Summarize binding operations without treating unrelated locals as exports.

    Scope entry/exit uses iterators. Guarded writes remain possible writes.
    Definitions accumulate candidates until an unconditional non-symbol write
    kills them. Function-body global declarations and dynamic namespace effects
    are sticky uncertainty markers, independent of their source order.
    """
    file = result.parsed.source_file
    operations = []
    stack = [iter(((result.parsed.outcome, "module", False, "write"),))]
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    special = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    control = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.TryStar,
        ast.With,
        ast.AsyncWith,
        ast.Match,
        ast.BoolOp,
        ast.IfExp,
    )
    visited = 0
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        visited += 1
        if visited > result.visited_nodes:
            raise ValueError("Export binding traversal exceeds S2 ceiling")
        node, scope, conditional, write_kind = item
        if scope == "module":
            if isinstance(node, definitions):
                symbol_id = symbols.get((file.file_id, node.lineno, node.name))
                if symbol_id is None:
                    raise ValueError("Module definition lacks an S3 symbol")
                decorated = (
                    bool(node.decorator_list)
                    or isinstance(node, ast.ClassDef)
                    and bool(node.bases or node.keywords)
                )
                operations.append(
                    ModuleExportBinding(
                        node.name, "definition", conditional or decorated, symbol_id
                    )
                )
            elif (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and write_kind is not None
            ):
                operations.append(
                    ModuleExportBinding(
                        node.id,
                        "delete" if isinstance(node.ctx, ast.Del) else write_kind,
                        conditional,
                    )
                )
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    if alias.name == "*":
                        operations.append(ModuleExportBinding(None, "dynamic", True))
                    else:
                        name = alias.asname or (
                            alias.name.split(".")[0]
                            if isinstance(node, ast.Import)
                            else alias.name
                        )
                        operations.append(
                            ModuleExportBinding(name, "write", conditional)
                        )
            elif (
                isinstance(node, ast.ExceptHandler)
                and node.name
                or isinstance(node, (ast.MatchAs, ast.MatchStar))
                and node.name
            ):
                operations.append(ModuleExportBinding(node.name, "write", True))
            elif isinstance(node, ast.MatchMapping) and node.rest:
                operations.append(ModuleExportBinding(node.rest, "write", True))
        if isinstance(node, ast.Global) and scope != "module":
            operations.extend(
                ModuleExportBinding(name, "dynamic", True) for name in node.names
            )
        if isinstance(node, ast.Nonlocal):
            operations.append(ModuleExportBinding(None, "dynamic", True))
        if isinstance(node, ast.NamedExpr) and scope in {"header", "module_special"}:
            operations.append(ModuleExportBinding(None, "dynamic", True))
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            operations.append(ModuleExportBinding(None, "dynamic", True))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id
            in {"exec", "eval", "globals", "locals", "setattr", "delattr", "__import__"}
        ):
            operations.append(ModuleExportBinding(None, "dynamic", True))

        def children(node=node, scope=scope, conditional=conditional):
            for field, value in ast.iter_fields(node):
                child_scope = scope
                if isinstance(node, definitions):
                    child_scope = (
                        "class"
                        if isinstance(node, ast.ClassDef)
                        else "function"
                        if field == "body"
                        else scope
                    )
                    if field != "body":
                        child_scope = "header" if scope == "module" else scope
                elif isinstance(node, ast.Lambda):
                    child_scope = "function" if field == "body" else scope
                elif isinstance(node, special):
                    child_scope = (
                        "module_special"
                        if scope in {"module", "header", "module_special"}
                        else "local_special"
                    )
                child_conditional = conditional or isinstance(node, control)
                values = value if isinstance(value, list) else (value,)
                for child in values:
                    if isinstance(child, ast.AST):
                        child_write = "write"
                        if (
                            isinstance(node, ast.AnnAssign)
                            and node.value is None
                            and field == "target"
                        ):
                            child_write = None
                        elif (
                            isinstance(child, ast.Name)
                            and field in {"target", "targets"}
                            and isinstance(
                                node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)
                            )
                            and isinstance(
                                node.value,
                                (
                                    ast.Constant,
                                    ast.Lambda,
                                    ast.List,
                                    ast.Tuple,
                                    ast.Set,
                                    ast.Dict,
                                ),
                            )
                        ):
                            child_write = "overwrite"
                        yield child, child_scope, child_conditional, child_write

        stack.append(children())
    if visited != result.visited_nodes:
        raise ValueError("Export binding traversal totals disagree with S2")
    return FileExportBindings(file, tuple(operations))
