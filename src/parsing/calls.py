"""Extract static call sites from trusted, retained S2 ASTs."""

import ast
from dataclasses import dataclass
from enum import StrEnum

from src.ingestion.snapshot import ContentSkip, SkippedEntry
from src.parsing.python_ast import ObservationResult, RejectedFile, SnapshotParseResult
from src.parsing.symbols import extract_file_symbols, extract_snapshot_symbols
from src.schemas.code import CodeSymbol
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    validate_location,
)

_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_SPECIAL_SCOPES = (
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


class CallTargetKind(StrEnum):
    NAME = "name"
    ATTRIBUTE = "attribute"
    COMPLEX = "complex"


@dataclass(frozen=True)
class CallOccurrence:
    """Identity is (source_file.file_id, ordinal), local to this extraction.

    lexical_owner includes definition headers. body_owner identifies the
    enclosing definition body, or module context when None. special_scopes
    marks anonymous scopes whose evaluation/binding rules require later analysis.
    Header fields are structural roles, never a statement execution order.
    """

    source_file: SourceFile
    location: SourceLocation
    start_column: int
    end_column: int
    ordinal: int
    target_kind: CallTargetKind
    target_parts: tuple[str, ...]
    target_node_kind: str
    lexical_owner: CodeSymbol | None
    body_owner: CodeSymbol | None
    special_scopes: tuple[str, ...]
    definition_field: str | None

    def __post_init__(self):
        if not isinstance(self.source_file, SourceFile):
            raise TypeError("Expected pinned source metadata")
        file = SourceFile.model_validate(self.source_file.model_dump(warnings=False))
        if file != self.source_file:
            raise ValueError("Invalid source metadata")
        if not isinstance(self.location, SourceLocation):
            raise TypeError("Expected pinned location")
        SourceLocation.model_validate(self.location.model_dump())
        validate_location(self.location, file)
        if any(
            type(v) is not int or v < 0
            for v in (self.ordinal, self.start_column, self.end_column)
        ):
            raise ValueError("Invalid call ordinal or byte columns")
        if (self.location.end_line, self.end_column) <= (
            self.location.start_line,
            self.start_column,
        ):
            raise ValueError("Empty or reversed call coordinates")
        if not isinstance(self.target_kind, CallTargetKind):
            raise TypeError("Invalid call target kind")
        if type(self.target_parts) is not tuple or any(
            type(part) is not str or not part.isidentifier()
            for part in self.target_parts
        ):
            raise ValueError("Invalid normalized call target")
        count = len(self.target_parts)
        if (
            (self.target_kind is CallTargetKind.NAME and count != 1)
            or (self.target_kind is CallTargetKind.ATTRIBUTE and count < 2)
            or (self.target_kind is CallTargetKind.COMPLEX and count != 0)
        ):
            raise ValueError("Target category disagrees with target parts")
        for owner in (self.lexical_owner, self.body_owner):
            if owner is not None:
                if not isinstance(owner, CodeSymbol):
                    raise TypeError("Expected an S3 symbol owner")
                CodeSymbol.model_validate(owner.model_dump())
                validate_location(owner.location, file)
        if type(self.special_scopes) is not tuple or any(
            scope not in {cls.__name__ for cls in _SPECIAL_SCOPES}
            for scope in self.special_scopes
        ):
            raise ValueError("Invalid anonymous scope markers")


@dataclass(frozen=True)
class SnapshotCalls:
    revision: CommitRef
    occurrences: tuple[CallOccurrence, ...]
    successful_files: tuple[SourceFile, ...]
    rejected_files: tuple[RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]


def _target(node, ceiling):
    parts = []
    while isinstance(node, ast.Attribute):
        if len(parts) >= ceiling:
            raise ValueError("Call target exceeds S2 traversal ceiling")
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        kind = CallTargetKind.ATTRIBUTE if len(parts) > 1 else CallTargetKind.NAME
        return kind, tuple(reversed(parts))
    return CallTargetKind.COMPLEX, ()


def _children(node, lexical, body, special, role, definition):
    for field, value in ast.iter_fields(node):
        child_lexical, child_body, child_special, child_role = (
            lexical,
            body,
            special,
            role,
        )
        if definition is not None:
            child_lexical = definition
            child_role = field
            if field == "body":
                child_body, child_special = definition, ()
        if isinstance(node, _SPECIAL_SCOPES):
            child_special = (*special, type(node).__name__)
        values = value if isinstance(value, list) else (value,)
        for child in values:
            if isinstance(child, ast.AST):
                yield child, child_lexical, child_body, child_special, child_role


def extract_file_calls(result: ObservationResult) -> tuple[CallOccurrence, ...]:
    """Return static sites in AST field/list preorder, atomically.

    Original S1 maps must remain paired with unmodified S2 ASTs. Structural
    observations cannot authenticate name-only mutations or source substitution.
    Names are AST-normalized. Exact evidence requires the paired pinned text.
    Columns are UTF-8 byte offsets with an exclusive end. Special scope markers
    conservatively cover whole lambdas/comprehensions, including outer-evaluated
    defaults and first iterables. body_owner alone is insufficient for LEGB or
    runtime execution claims within those expressions.
    """
    # S3 verifies every observed kind/coordinate and the complete S2 node count.
    symbols = extract_file_symbols(result)
    definitions = iter(symbols)
    file = result.parsed.source_file
    stack = [iter(((result.parsed.outcome, None, None, (), None),))]
    occurrences = []
    visited = 0
    while stack:
        entry = next(stack[-1], None)
        if entry is None:
            stack.pop()
            continue
        visited += 1
        if visited > result.visited_nodes:
            raise ValueError("Traversal exceeds S2 visit count")
        node, lexical, body, special, role = entry
        definition = next(definitions) if isinstance(node, _DEFINITIONS) else None
        if isinstance(node, ast.Call):
            coords = tuple(
                getattr(node, key, None)
                for key in ("lineno", "col_offset", "end_lineno", "end_col_offset")
            )
            if any(type(value) is not int for value in coords):
                raise ValueError("Call has missing or invalid coordinates")
            start, column, end, end_column = coords
            kind, parts = _target(node.func, result.visited_nodes)
            occurrences.append(
                CallOccurrence(
                    file,
                    SourceLocation(
                        file_id=file.file_id, start_line=start, end_line=end
                    ),
                    column,
                    end_column,
                    len(occurrences),
                    kind,
                    parts,
                    type(node.func).__name__,
                    lexical,
                    body,
                    special,
                    role,
                )
            )
        stack.append(_children(node, lexical, body, special, role, definition))
    expected = sum(observation.kind == "Call" for observation in result.outcome)
    if visited != result.visited_nodes or len(occurrences) != expected:
        raise ValueError("Call extraction disagrees with S2 totals")
    return tuple(occurrences)


def extract_snapshot_calls(parsed: SnapshotParseResult) -> SnapshotCalls:
    """Validate the S2 inventory through S3 and retain successes and omissions."""
    inventory = extract_snapshot_symbols(parsed)
    calls = []
    for entry in parsed.files:
        if isinstance(entry, ObservationResult):
            calls.extend(extract_file_calls(entry))
    return SnapshotCalls(
        inventory.revision,
        tuple(calls),
        inventory.successful_files,
        inventory.rejected_files,
        inventory.discovery_skips,
        inventory.content_skips,
    )
