"""Build static symbol records from definitions in a pinned Python AST."""

import ast
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry
from src.parsing.python_ast import (
    _OBSERVED_TYPES,
    InputSizeExceeded,
    NodeObservation,
    ObservationResult,
    ParseResult,
    RejectedFile,
    SnapshotParseResult,
    SnapshotParseStats,
    SyntaxDiagnostic,
    TraversalLimitExceeded,
)
from src.schemas.code import CodeSymbol, SymbolKind, symbol_id_for
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)


def _make_symbol(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    file: SourceFile,
    kind: SymbolKind,
    qualified_name: str,
) -> CodeSymbol:
    """Use the definition's own lines and the caller's lexical classification."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        raise TypeError("Expected a function or class definition")
    if not isinstance(file, SourceFile) or not isinstance(kind, SymbolKind):
        raise TypeError("Expected a SourceFile and SymbolKind")
    if isinstance(node, ast.ClassDef):
        if kind != SymbolKind.CLASS:
            raise ValueError("A class definition requires the class kind")
    elif kind not in (SymbolKind.FUNCTION, SymbolKind.METHOD):
        raise ValueError("A function definition requires the function or method kind")

    location = SourceLocation(
        file_id=file.file_id,
        start_line=getattr(node, "lineno", None),
        end_line=getattr(node, "end_lineno", None),
    )
    validate_location(location, file)
    return CodeSymbol(
        symbol_id=symbol_id_for(location, kind, qualified_name),
        qualified_name=qualified_name,
        kind=kind,
        location=location,
    )


def _scoped_children(
    node: ast.AST, parent: CodeSymbol | None, definition: CodeSymbol | None
) -> Iterator[tuple[ast.AST, CodeSymbol | None]]:
    if definition is None:
        for child in ast.iter_child_nodes(node):
            yield child, parent
        return
    # Keep AST field order, including decorators that occur after the body.
    for field, value in ast.iter_fields(node):
        scope = definition if field == "body" else parent
        if isinstance(value, ast.AST):
            yield value, scope
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    yield item, scope


def extract_file_symbols(result: ObservationResult) -> tuple[CodeSymbol, ...]:
    """Extract static definitions from the original, unmodified S2 AST.

    Keep the source maps from the same S1 ingestion paired with this result.
    Structural observations omit names and cannot detect every name-only AST
    mutation. Independently transported ASTs need additional content binding.
    Extracted definitions do not establish runtime execution.
    """
    if not isinstance(result, ObservationResult) or not isinstance(
        result.outcome, tuple
    ):
        raise TypeError("Expected a completed S2 observation")
    if not isinstance(result.parsed, ParseResult) or not isinstance(
        result.parsed.outcome, ast.Module
    ):
        raise TypeError("Expected a retained S2 module")
    if type(result.visited_nodes) is not int or result.visited_nodes < 1:
        raise ValueError("Invalid S2 visit count")
    file = result.parsed.source_file
    if not isinstance(file, SourceFile):
        raise TypeError("Expected S2 source file metadata")
    file = SourceFile.model_validate(file.model_dump(warnings=False))
    stack = [iter(((result.parsed.outcome, None),))]
    symbols: dict[str, CodeSymbol] = {}
    visited = observed = 0
    while stack:
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
            continue
        if visited == result.visited_nodes:
            raise ValueError("Traversal exceeds S2 visit count")
        visited += 1
        node, parent = entry
        if isinstance(node, _OBSERVED_TYPES):
            actual = NodeObservation(
                type(node).__name__,
                getattr(node, "lineno", None),
                getattr(node, "col_offset", None),
                getattr(node, "end_lineno", None),
                getattr(node, "end_col_offset", None),
            )
            if observed >= len(result.outcome) or result.outcome[observed] != actual:
                raise ValueError("AST occurrence differs from S2 observations")
            observed += 1
        definition = None
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, ast.ClassDef):
                kind = SymbolKind.CLASS
            elif parent is not None and parent.kind == SymbolKind.CLASS:
                kind = SymbolKind.METHOD
            else:
                kind = SymbolKind.FUNCTION
            name = (
                node.name if parent is None else f"{parent.qualified_name}.{node.name}"
            )
            definition = _make_symbol(node, file, kind, name)
            if definition.symbol_id in symbols:
                raise ValueError("Duplicate symbol ID in retained AST")
            symbols[definition.symbol_id] = definition
        stack.append(_scoped_children(node, parent, definition))
    if visited != result.visited_nodes or observed != len(result.outcome):
        raise ValueError("Traversal ended before all S2 visits or observations matched")
    return tuple(symbols.values())


@dataclass(frozen=True)
class SnapshotSymbols:
    revision: CommitRef
    symbols: Mapping[SourceID, CodeSymbol]
    successful_files: tuple[SourceFile, ...]
    rejected_files: tuple[RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]


def _skipped_paths(parsed: SnapshotParseResult) -> set[bytes]:
    paths: set[bytes] = set()
    for skip in parsed.discovery_skips:
        if not isinstance(skip, SkippedEntry) or type(skip.path_bytes) is not bytes:
            raise TypeError("Invalid discovery skip")
        paths.add(skip.path_bytes)
    for skip in parsed.content_skips:
        if not isinstance(skip, ContentSkip) or not isinstance(skip.entry, PythonEntry):
            raise TypeError("Invalid content skip")
        paths.add(skip.entry.path.encode("utf-8"))
    if len(paths) != len(parsed.discovery_skips) + len(parsed.content_skips):
        raise ValueError("Duplicate skipped path")
    return paths


def _rejection_category(entry: RejectedFile) -> type:
    """Validate the fields S2 retains and return its statistics category."""
    reason, visited = entry.reason, entry.visited_nodes
    if type(visited) is not int or visited < 0:
        raise ValueError("Invalid rejected visit count")
    if isinstance(reason, TraversalLimitExceeded):
        if type(reason.limit) is not int or reason.limit < 1:
            raise ValueError("Invalid S2 traversal limit")
        if reason.budget == "max_nodes":
            valid = visited == reason.limit
        elif reason.budget == "max_depth":
            # Ancestors have been visited, possibly after earlier sibling subtrees.
            # At depth one the module is the only possible visited ancestor/node.
            valid = visited >= reason.limit and (reason.limit != 1 or visited == 1)
        else:
            raise ValueError("Unknown S2 traversal budget")
        if not valid or entry.source_file.line_count == 0:
            raise ValueError("Invalid S2 traversal rejection")
        return TraversalLimitExceeded
    if visited != 0:
        raise ValueError("Invalid rejected visit count")
    if isinstance(reason, InputSizeExceeded):
        if (
            type(reason.characters) is not int
            or type(reason.max_characters) is not int
            or not 0 <= reason.max_characters < reason.characters
            or not 1 <= entry.source_file.line_count <= reason.characters
        ):
            raise ValueError("Invalid S2 size rejection")
        return InputSizeExceeded
    if isinstance(reason, SyntaxDiagnostic):
        positions = (reason.lineno, reason.offset, reason.end_lineno, reason.end_offset)
        if (
            type(reason.kind) is not str
            or not reason.kind
            or any(value is not None and type(value) is not int for value in positions)
        ):
            raise ValueError("Invalid S2 syntax diagnostic")
        return SyntaxDiagnostic
    raise TypeError("Unknown S2 rejection reason")


def extract_snapshot_symbols(parsed: SnapshotParseResult) -> SnapshotSymbols:
    """Index an S2 batch of trusted, unmodified trees in its original traversal order."""
    if not isinstance(parsed, SnapshotParseResult) or not isinstance(
        parsed.revision, CommitRef
    ):
        raise TypeError("Expected a pinned S2 snapshot result")
    revision = CommitRef.model_validate(parsed.revision.model_dump(warnings=False))
    if not all(
        isinstance(items, tuple)
        for items in (parsed.files, parsed.discovery_skips, parsed.content_skips)
    ):
        raise TypeError("Expected immutable S2 file and skip inventories")
    stats = parsed.stats
    if (
        not isinstance(stats, SnapshotParseStats)
        or type(stats.admitted_characters) is not int
        or stats.admitted_characters < 0
    ):
        raise ValueError("Invalid S2 admitted character total")
    if not isinstance(stats, SnapshotParseStats) or any(
        type(n) is not int or n < 0 for n in vars(stats).values()
    ):
        raise ValueError("Invalid S2 batch statistics")
    skips = _skipped_paths(parsed)
    symbols: dict[SourceID, CodeSymbol] = {}
    successful: list[SourceFile] = []
    rejected: list[RejectedFile] = []
    file_ids: set[SourceID] = set()
    previous_path = ""
    reasons: Counter[type] = Counter()
    nodes = observations = rejected_visits = 0
    minimum_admitted = 0
    for entry in parsed.files:
        if isinstance(entry, RejectedFile):
            file = entry.source_file
        elif isinstance(entry, ObservationResult) and isinstance(
            entry.parsed, ParseResult
        ):
            file = entry.parsed.source_file
        else:
            raise TypeError("Invalid S2 file entry")
        if not isinstance(file, SourceFile):
            raise TypeError("Expected S2 source file metadata")
        file = SourceFile.model_validate(file.model_dump(warnings=False))
        if file.revision != revision:
            raise ValueError("Cross-revision S2 file")
        if (
            file.path <= previous_path
            or file.file_id in file_ids
            or file.path.encode("utf-8") in skips
        ):
            raise ValueError("Duplicate, skipped or unordered S2 file")
        previous_path = file.path
        file_ids.add(file.file_id)
        if isinstance(entry, RejectedFile):
            category = _rejection_category(entry)
            if category is SyntaxDiagnostic and file.line_count == 0:
                raise ValueError("Syntax rejection requires a nonempty file")
            if category in (SyntaxDiagnostic, TraversalLimitExceeded):
                minimum_admitted += file.line_count
            reasons[category] += 1
            rejected_visits += entry.visited_nodes
            rejected.append(entry)
            continue
        if not isinstance(entry.outcome, tuple) or type(entry.visited_nodes) is not int:
            raise ValueError("Invalid successful S2 entry")
        nodes += entry.visited_nodes
        observations += len(entry.outcome)
        if nodes > stats.retained_nodes or observations > stats.retained_observations:
            raise ValueError("S2 retained totals exceeded")
        for symbol in extract_file_symbols(entry):
            if symbol.symbol_id in symbols:
                raise ValueError("Duplicate repository symbol ID")
            symbols[symbol.symbol_id] = symbol
        successful.append(file)
        minimum_admitted += file.line_count
    expected = SnapshotParseStats(
        len(successful),
        reasons[SyntaxDiagnostic],
        reasons[InputSizeExceeded],
        reasons[TraversalLimitExceeded],
        stats.admitted_characters,
        nodes,
        observations,
        rejected_visits,
    )
    if stats != expected:
        raise ValueError("S2 statistics disagree with file inventory")
    if stats.admitted_characters < minimum_admitted or (
        minimum_admitted == 0 and stats.admitted_characters != 0
    ):
        raise ValueError("S2 admitted character total is inconsistent")
    return SnapshotSymbols(
        revision,
        MappingProxyType(symbols),
        tuple(successful),
        tuple(rejected),
        parsed.discovery_skips,
        parsed.content_skips,
    )
