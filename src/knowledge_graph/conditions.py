"""Lexical if guards from trusted pinned source and retained, unmodified S2 ASTs.

This is a file-level foundation, not graph construction or runtime path analysis.
Definition headers retain their enclosing evaluation context; function bodies
start a new execution context. Class bodies retain the enclosing context.
Anonymous scopes have no supported execution-guard interpretation. Loop,
exception, match and implicit-protocol contexts are marked, never simulated.
"""

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from io import StringIO

from src.ingestion.snapshot import IngestionResult
from src.parsing.python_ast import ObservationResult
from src.parsing.symbols import extract_file_symbols
from src.schemas.code import BranchKind, CodeSymbol, ExecutionCondition, SymbolKind
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    validate_location,
)

_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_ANONYMOUS = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class ConditionLimitExceeded(ValueError):
    """The file is rejected atomically; no partial result is returned."""


@dataclass(frozen=True)
class ConditionPolicy:
    max_nodes: int = 100_000
    max_depth: int = 256
    max_guard_entries: int = 1_000_000
    max_characters: int = 1_048_576

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            minimum = 1 if name in {"max_nodes", "max_depth"} else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class ConditionOccurrence:
    """Identity is (file_id, ordinal); node_ordinal counts every AST visit.

    Columns delimit the test expression in UTF-8 bytes, exclusive at the end.
    The existing contracts carry inclusive whole-line evidence locations.
    """

    ordinal: int
    node_ordinal: int
    start_column: int
    end_column: int
    if_true: ExecutionCondition
    if_false: ExecutionCondition


@dataclass(frozen=True)
class GuardReference:
    condition_ordinal: int
    condition: ExecutionCondition


@dataclass(frozen=True)
class AstConditionContext:
    """A statement/expression occurrence, never keyed by source lines alone.

    call_ordinal and import_ordinals reuse S4's native per-file preorders.
    lexical_guards describe syntax across definitions. execution_guards describe
    only supported if branches in this evaluation context, not complete paths.
    None means an anonymous scope prevents that interpretation. An empty tuple
    means no supported guards were recorded, never guaranteed execution.
    """

    node_ordinal: int
    node_kind: str
    location: SourceLocation
    start_column: int
    end_column: int
    lexical_owner: CodeSymbol | None
    body_owner: CodeSymbol | None
    definition_field: str | None
    lexical_guards: tuple[GuardReference, ...]
    execution_guards: tuple[GuardReference, ...] | None
    limitations: tuple[str, ...]
    call_ordinal: int | None
    import_ordinals: tuple[int, ...]

    @property
    def execution_context(self) -> str:
        if self.execution_guards is None:
            return "unsupported_anonymous_scope"
        if self.body_owner is None:
            return "module"
        return (
            "class_body"
            if self.body_owner.kind is SymbolKind.CLASS
            else "function_body"
        )


@dataclass(frozen=True)
class FileConditions:
    source_file: SourceFile
    conditions: tuple[ConditionOccurrence, ...]
    sites: tuple[AstConditionContext, ...]
    visited_nodes: int


@dataclass(frozen=True)
class _Context:
    lexical: tuple[GuardReference, ...] = ()
    execution: tuple[GuardReference, ...] | None = ()
    lexical_owner: CodeSymbol | None = None
    body_owner: CodeSymbol | None = None
    definition_field: str | None = None
    limitations: tuple[str, ...] = ()


class _PinnedText:
    """Split and encode physical lines once, retaining original terminators."""

    def __init__(self, result, snapshot, policy):
        if not isinstance(snapshot, IngestionResult):
            raise TypeError("Expected original S1 snapshot")
        if not isinstance(snapshot.revision, CommitRef):
            raise TypeError("Expected pinned snapshot revision")
        if not isinstance(snapshot.files, Mapping) or not isinstance(
            snapshot.source_texts, Mapping
        ):
            raise TypeError("Expected source mappings")
        revision = CommitRef.model_validate(snapshot.revision.model_dump())
        self.file = SourceFile.model_validate(result.parsed.source_file.model_dump())
        if (
            self.file.revision != revision
            or snapshot.files.get(self.file.file_id) != self.file
        ):
            raise ValueError("Pinned source file or revision mismatch")
        text = snapshot.source_texts.get(self.file.file_id)
        if type(text) is not str:
            raise ValueError("Pinned source text unavailable")
        if len(text) > policy.max_characters:
            raise ConditionLimitExceeded("max_characters exceeded")
        if "\x00" in text or any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            raise ValueError("Invalid decoded source character")
        with StringIO(text, newline="") as stream:
            self.lines = tuple(line.encode("utf-8") for line in stream.readlines())
        self.content_lengths = tuple(len(line.rstrip(b"\r\n")) for line in self.lines)
        if len(self.lines) != self.file.line_count:
            raise ValueError("Pinned source physical line count mismatch")

    def span(self, node):
        coords = tuple(
            getattr(node, name, None)
            for name in ("lineno", "col_offset", "end_lineno", "end_col_offset")
        )
        if any(type(value) is not int for value in coords):
            raise ValueError("Missing or malformed AST coordinates")
        start, column, end, end_column = coords
        location = SourceLocation(
            file_id=self.file.file_id, start_line=start, end_line=end
        )
        validate_location(location, self.file)
        for line, offset in ((start, column), (end, end_column)):
            content = self.lines[line - 1]
            length = self.content_lengths[line - 1]
            if offset < 0 or offset > length:
                raise ValueError("Byte column exceeds physical source content")
            if offset < length and content[offset] & 0xC0 == 0x80:
                raise ValueError("Byte column splits UTF-8 character")
        if (end, end_column) <= (start, column):
            raise ValueError("Empty or reversed AST span")
        return location, column, end_column

    def fragment(self, location, start, end):
        first, last = location.start_line - 1, location.end_line - 1
        if first == last:
            data = self.lines[first][start:end]
        else:
            data = b"".join(
                (
                    self.lines[first][start:],
                    *self.lines[first + 1 : last],
                    self.lines[last][:end],
                )
            )
        return data.decode("utf-8")


def _marked_context(node, context):
    marker = None
    if isinstance(node, _ANONYMOUS):
        context = replace(context, execution=None)
        marker = "anonymous_scope"
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        marker = "loop"
    elif isinstance(node, (ast.Try, ast.TryStar, ast.ExceptHandler)):
        marker = "exception"
    elif isinstance(node, ast.Match):
        marker = "match"
    elif isinstance(node, ast.BoolOp):
        marker = "short_circuit"
    elif isinstance(node, ast.IfExp):
        marker = "conditional_expression"
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        marker = "implicit_protocol"
    if marker is not None and marker not in context.limitations:
        context = replace(context, limitations=(*context.limitations, marker))
    return context


def _children(
    node, context, definition, branches
) -> Iterator[tuple[ast.AST, _Context]]:
    for field, value in ast.iter_fields(node):
        child_context = context
        if definition is not None:
            child_context = replace(
                context, lexical_owner=definition, definition_field=field
            )
            if field == "body":
                child_context = replace(child_context, body_owner=definition)
                if not isinstance(node, ast.ClassDef):
                    child_context = replace(child_context, execution=())
        if branches is not None and field in {"body", "orelse"}:
            guard = branches[0 if field == "body" else 1]
            child_context = replace(
                child_context,
                lexical=(*context.lexical, guard),
                execution=(
                    None if context.execution is None else (*context.execution, guard)
                ),
            )
        values = value if isinstance(value, list) else (value,)
        for child in values:
            if isinstance(child, ast.AST):
                yield child, child_context


def extract_file_conditions(
    result: ObservationResult,
    snapshot: IngestionResult,
    *,
    policy: ConditionPolicy = ConditionPolicy(),
) -> FileConditions:
    """Extract atomically in S2 AST field/list preorder; never reparse source.

    S3 revalidates the retained structural inventory and symbol owners. Only the
    affected file/text pair is checked in the S1 mappings. Original pinned text
    and the unmodified AST remain trusted upstream inputs; same-shaped source
    substitutions or semantic AST mutations are not independently authenticated.

    For T source bytes, N AST visits, B ifs, depth D, G stored guard references
    and X total expression-fragment bytes, time is O(T+N+B*D+G+X), space
    O(T+N+B*D+G+X). Explicit node/depth/guard-entry/source limits reject a whole
    file, but do not provide hard CPU/memory containment for validation or AST
    allocation. S2's original visit count is an additional traversal ceiling.
    """
    if not isinstance(result, ObservationResult) or not isinstance(
        policy, ConditionPolicy
    ):
        raise TypeError("Expected S2 observation and condition policy")
    policy.__post_init__()
    if type(result.visited_nodes) is not int or result.visited_nodes < 1:
        raise ValueError("Invalid S2 visit count")
    if result.visited_nodes > policy.max_nodes:
        raise ConditionLimitExceeded("max_nodes exceeded")
    definitions = iter(extract_file_symbols(result))
    source = _PinnedText(result, snapshot, policy)
    stack = [iter(((result.parsed.outcome, _Context()),))]
    conditions = []
    sites = []
    visited = guard_entries = call_count = import_count = 0
    while stack:
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
            continue
        if visited >= result.visited_nodes:
            raise ValueError("Traversal exceeds S2 visit count")
        if len(stack) > policy.max_depth:
            raise ConditionLimitExceeded("max_depth exceeded")
        node, context = entry
        ordinal = visited
        visited += 1
        context = _marked_context(node, context)
        definition = next(definitions) if isinstance(node, _DEFINITIONS) else None
        branches = None
        if isinstance(node, ast.If):
            if (
                not isinstance(getattr(node, "test", None), ast.expr)
                or type(getattr(node, "body", None)) is not list
                or not node.body
                or type(getattr(node, "orelse", None)) is not list
                or any(not isinstance(n, ast.stmt) for n in (*node.body, *node.orelse))
            ):
                raise ValueError("Malformed If fields")
            location, start, end = source.span(node.test)
            expression = source.fragment(location, start, end)
            yes = ExecutionCondition(
                expression=expression, branch=BranchKind.IF_TRUE, location=location
            )
            no = ExecutionCondition(
                expression=expression, branch=BranchKind.IF_FALSE, location=location
            )
            condition_ordinal = len(conditions)
            conditions.append(
                ConditionOccurrence(condition_ordinal, ordinal, start, end, yes, no)
            )
            branches = (
                GuardReference(condition_ordinal, yes),
                GuardReference(condition_ordinal, no),
            )
        if isinstance(node, (ast.stmt, ast.expr)):
            location, start, end = source.span(node)
            guard_entries += len(context.lexical) + len(context.execution or ())
            if guard_entries > policy.max_guard_entries:
                raise ConditionLimitExceeded("max_guard_entries exceeded")
            imports = ()
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports = tuple(range(import_count, import_count + len(node.names)))
                import_count += len(imports)
            call_ordinal = call_count if isinstance(node, ast.Call) else None
            call_count += isinstance(node, ast.Call)
            sites.append(
                AstConditionContext(
                    ordinal,
                    type(node).__name__,
                    location,
                    start,
                    end,
                    context.lexical_owner,
                    context.body_owner,
                    context.definition_field,
                    context.lexical,
                    context.execution,
                    context.limitations,
                    call_ordinal,
                    imports,
                )
            )
        stack.append(_children(node, context, definition, branches))
    if visited != result.visited_nodes:
        raise ValueError("Traversal ended before S2 visit count")
    return FileConditions(source.file, tuple(conditions), tuple(sites), visited)
