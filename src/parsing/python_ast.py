"""Parse decoded Python from a trusted S1 snapshot without opening its path."""

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO

from src.ingestion.snapshot import ContentSkip, IngestionResult, SkippedEntry
from src.parsing._ast_worker import ParserWorker
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    read_source_span,
    validate_location,
)


@dataclass(frozen=True)
class SyntaxDiagnostic:
    """Parser-reported coordinates, including optional end positions, verbatim."""

    kind: str
    lineno: int | None
    offset: int | None
    end_lineno: int | None
    end_offset: int | None


@dataclass(frozen=True)
class InputSizeExceeded:
    characters: int
    max_characters: int


@dataclass(frozen=True)
class ParseResult:
    source_file: SourceFile
    outcome: ast.Module | SyntaxDiagnostic | InputSizeExceeded


def _validate_source_pair(source_file: SourceFile, text: str) -> SourceFile:
    if not isinstance(source_file, SourceFile) or type(text) is not str:
        raise TypeError("Expected a SourceFile and decoded source string")
    # Revalidate nested fields too, including instances built with model_copy.
    validated = SourceFile.model_validate(source_file.model_dump(warnings=False))
    if validated != source_file:
        raise ValueError("Invalid source file metadata")
    # Count CRLF once, lone CR/LF once, and an unterminated last line once.
    lines = text.count("\r") + text.count("\n") - text.count("\r\n")
    if text and not text.endswith(("\r", "\n")):
        lines += 1
    if lines != source_file.line_count:
        raise ValueError("Decoded physical line count differs from SourceFile")
    return validated


def parse_source_file(
    source_file: SourceFile, text: str, *, max_characters: int = 1_048_576
) -> ParseResult:
    """Parse text from the trusted S1 snapshot using Python 3.11 grammar.

    Keep the original S1 file/text maps with this unmodified result. Matching
    metadata and line counts cannot detect same-length or same-line-count source
    substitution. The worker isolates parser warnings but is not a security
    sandbox and does not impose a hard memory ceiling.
    """
    with ParserWorker() as worker:
        return _parse_file(worker, source_file, text, max_characters)


def _parse_file(
    worker: ParserWorker, source_file: SourceFile, text: str, max_characters: int
) -> ParseResult:
    if type(max_characters) is not int or max_characters < 0:
        raise ValueError("max_characters must be a nonnegative integer")
    source_file = _validate_source_pair(source_file, text)
    if len(text) > max_characters:
        return ParseResult(source_file, InputSizeExceeded(len(text), max_characters))
    if re.search(r"[\x00\ud800-\udfff]", text):
        raise ValueError("Unexpected NUL or surrogate in decoded S1 source")

    outcome = worker.parse(text)
    if isinstance(outcome, tuple):
        return ParseResult(source_file, SyntaxDiagnostic(*outcome))
    return ParseResult(source_file, outcome)


@dataclass(frozen=True)
class NodeObservation:
    """One occurrence within the enclosing result's file. Columns are UTF-8 bytes."""

    kind: str
    lineno: int | None
    col_offset: int | None
    end_lineno: int | None
    end_col_offset: int | None


@dataclass(frozen=True)
class TraversalLimitExceeded:
    budget: str
    limit: int


@dataclass(frozen=True)
class ObservationResult:
    parsed: ParseResult
    outcome: (
        tuple[NodeObservation, ...]
        | TraversalLimitExceeded
        | SyntaxDiagnostic
        | InputSizeExceeded
    )
    visited_nodes: int = 0


_OBSERVED_TYPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
    ast.Call,
)


def observe_structure(
    parsed: ParseResult, *, max_nodes: int = 100_000, max_depth: int = 256
) -> ObservationResult:
    """Visit the module (depth 1) and its descendants in AST field/list preorder.

    Count occurrences, including contexts/operators, even when objects are shared.
    Inspect one candidate to distinguish exact exhaustion from a budget overflow.
    The node budget takes precedence when both limits would be exceeded.
    On the parsed tree, iteration is linear in nodes and field/list entries examined.
    Extra space is O(depth + selected occurrences). Parsing has already allocated
    the AST; these limits do not bound parser resources or execution time.
    """
    for name, limit in (("max_nodes", max_nodes), ("max_depth", max_depth)):
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{name} must be a positive integer")

    root = parsed.outcome
    if isinstance(root, (SyntaxDiagnostic, InputSizeExceeded)):
        return ObservationResult(parsed, root)
    if not isinstance(root, ast.Module):
        raise TypeError("Expected a parsed module or an S2.1 rejection")

    observations: list[NodeObservation] = []
    stack = [iter((root,))]
    visited = 0
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        if visited == max_nodes:
            return ObservationResult(
                parsed, TraversalLimitExceeded("max_nodes", max_nodes), visited
            )
        if len(stack) > max_depth:
            return ObservationResult(
                parsed, TraversalLimitExceeded("max_depth", max_depth), visited
            )
        visited += 1
        if isinstance(node, _OBSERVED_TYPES):
            observations.append(
                NodeObservation(
                    type(node).__name__,
                    getattr(node, "lineno", None),
                    getattr(node, "col_offset", None),
                    getattr(node, "end_lineno", None),
                    getattr(node, "end_col_offset", None),
                )
            )
        stack.append(ast.iter_child_nodes(node))
    return ObservationResult(parsed, tuple(observations), visited)


@dataclass(frozen=True)
class ExtractedSourceEvidence:
    """Evidence for one selected occurrence; None denotes unavailable coordinates."""

    source_file: SourceFile
    observation: NodeObservation
    location: SourceLocation | None
    whole_lines: str | None
    fragment: str | None


def _character_index(
    lines: list[str], lineno: int | None, column: int | None
) -> int | None:
    """Check each available endpoint component; convert a known byte boundary."""
    if lineno is not None and (
        type(lineno) is not int or not 1 <= lineno <= len(lines)
    ):
        raise ValueError("Invalid physical source line")
    if column is not None and (type(column) is not int or column < 0):
        raise ValueError("Invalid UTF-8 byte column")
    if lineno is None or column is None:
        return None
    content = lines[lineno - 1].rstrip("\r\n").encode("utf-8")
    if column > len(content):
        raise ValueError("Byte column exceeds physical line content")
    if column < len(content) and content[column] & 0xC0 == 0x80:
        raise ValueError("Byte column splits a UTF-8 character")
    return len(content[:column].decode("utf-8"))


def extract_source_evidence(
    result: ObservationResult, index: int, snapshot: IngestionResult
) -> ExtractedSourceEvidence:
    """Read one occurrence from the original S1 maps paired with the S2 result.

    Missing coordinates stay missing. Reversed and empty ranges are invalid for
    the six observed syntax kinds. Consistent metadata and coordinates alone
    cannot authenticate substituted text or independently transported records.
    Preserve the original maps and unmodified S2 AST together. S2 observations
    omit names and can miss name-only AST mutations. A definition is static
    evidence and does not establish runtime execution.
    """
    if not isinstance(result.outcome, tuple):
        raise TypeError("Source evidence requires a completed observation result")
    if type(index) is not int or not 0 <= index < len(result.outcome):
        raise IndexError("Invalid observation index")
    obs = result.outcome[index]
    file = result.parsed.source_file
    if snapshot.revision != file.revision or snapshot.files.get(file.file_id) != file:
        raise ValueError("Snapshot revision or source file mismatch")
    text = snapshot.source_texts.get(file.file_id)
    if type(text) is not str:
        raise ValueError("Pinned decoded text unavailable")
    with StringIO(text, newline="") as stream:
        lines = stream.readlines()
    if len(lines) != file.line_count:
        raise ValueError("Physical line count differs from SourceFile")

    start = _character_index(lines, obs.lineno, obs.col_offset)
    end = _character_index(lines, obs.end_lineno, obs.end_col_offset)
    if obs.lineno is None or obs.end_lineno is None:
        return ExtractedSourceEvidence(file, obs, None, None, None)
    location = SourceLocation(
        file_id=file.file_id, start_line=obs.lineno, end_line=obs.end_lineno
    )
    validate_location(location, file)
    fragment = None
    if start is not None and end is not None:
        first, last = obs.lineno - 1, obs.end_lineno - 1
        if first == last:
            if end <= start:
                raise ValueError("Empty or reversed AST source fragment")
            fragment = lines[first][start:end]
        else:
            fragment = "".join(
                [lines[first][start:], *lines[first + 1 : last], lines[last][:end]]
            )
    whole_lines = read_source_span(
        location,
        snapshot.revision,
        files=snapshot.files,
        source_texts=snapshot.source_texts,
    )
    return ExtractedSourceEvidence(file, obs, location, whole_lines, fragment)


@dataclass(frozen=True)
class SnapshotParsePolicy:
    max_characters: int = 1_048_576
    max_nodes: int = 100_000
    max_depth: int = 256
    max_files: int = 5_000
    max_total_characters: int = 16_777_216
    max_retained_nodes: int = 1_000_000
    max_retained_observations: int = 100_000

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            minimum = 1 if name in ("max_depth", "max_nodes") else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


class SnapshotBudgetExceeded(ValueError):
    """An aggregate limit would be exceeded. No repository result is returned."""


@dataclass(frozen=True)
class RejectedFile:
    source_file: SourceFile
    reason: SyntaxDiagnostic | InputSizeExceeded | TraversalLimitExceeded
    visited_nodes: int = 0


@dataclass(frozen=True)
class SnapshotParseStats:
    successful_files: int
    syntax_errors: int
    size_rejections: int
    traversal_rejections: int
    admitted_characters: int
    retained_nodes: int
    retained_observations: int
    rejected_node_visits: int


@dataclass(frozen=True)
class SnapshotParseResult:
    revision: CommitRef
    files: tuple[ObservationResult | RejectedFile, ...]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]
    stats: SnapshotParseStats


def _validate_snapshot(snapshot: IngestionResult) -> None:
    """Check the trusted S1 records before exposing any text to the parser."""
    if not isinstance(snapshot.revision, CommitRef):
        raise TypeError("Expected a snapshot CommitRef")
    CommitRef.model_validate(snapshot.revision.model_dump(warnings=False))
    if not isinstance(snapshot.files, Mapping) or not isinstance(
        snapshot.source_texts, Mapping
    ):
        raise TypeError("Expected file and text mappings")
    if snapshot.files.keys() != snapshot.source_texts.keys():
        raise ValueError("Snapshot file and text keys differ")
    for key, file in snapshot.files.items():
        text = snapshot.source_texts[key]
        validated = _validate_source_pair(file, text)
        if validated.file_id != key or validated.revision != snapshot.revision:
            raise ValueError("Misindexed or cross-revision source file")
        if re.search(r"[\x00\ud800-\udfff]", text):
            raise ValueError("Unexpected NUL or surrogate in decoded S1 source")


def _observe_file(
    worker: ParserWorker, file: SourceFile, text: str, policy: SnapshotParsePolicy
) -> ObservationResult | RejectedFile:
    parsed = _parse_file(worker, file, text, policy.max_characters)
    if isinstance(parsed.outcome, (SyntaxDiagnostic, InputSizeExceeded)):
        return RejectedFile(file, parsed.outcome)
    result = observe_structure(
        parsed, max_nodes=policy.max_nodes, max_depth=policy.max_depth
    )
    if isinstance(result.outcome, TraversalLimitExceeded):
        return RejectedFile(file, result.outcome, result.visited_nodes)
    return result


def parse_snapshot(
    snapshot: IngestionResult, policy: SnapshotParsePolicy = SnapshotParsePolicy()
) -> SnapshotParseResult:
    """Parse S1 files in case-sensitive Unicode path order, without normalization.

    Aggregate limits are inclusive. File count includes per-file rejections;
    admitted characters include syntax and traversal failures. Retention budgets
    apply to completed files only, before adding them to the batch. Temporary
    work on the current file is governed by per-file policies. No source is read
    independently and no snippets are extracted until requested by the caller.
    """
    if not isinstance(snapshot, IngestionResult) or not isinstance(
        policy, SnapshotParsePolicy
    ):
        raise TypeError("Expected an IngestionResult and SnapshotParsePolicy")
    if len(snapshot.files) > policy.max_files:
        raise SnapshotBudgetExceeded("max_files")
    _validate_snapshot(snapshot)
    with ParserWorker() as worker:
        return _parse_batch(worker, snapshot, policy)


def _parse_batch(
    worker: ParserWorker, snapshot: IngestionResult, policy: SnapshotParsePolicy
) -> SnapshotParseResult:
    files: list[ObservationResult | RejectedFile] = []
    admitted = nodes = observations = rejected_visits = 0
    successful = syntax = size = traversal = 0
    for file in sorted(snapshot.files.values(), key=lambda item: item.path):
        text = snapshot.source_texts[file.file_id]
        if len(text) <= policy.max_characters:
            admitted += len(text)
            if admitted > policy.max_total_characters:
                raise SnapshotBudgetExceeded("max_total_characters")
        entry = _observe_file(worker, file, text, policy)
        if isinstance(entry, RejectedFile):
            if isinstance(entry.reason, SyntaxDiagnostic):
                syntax += 1
            elif isinstance(entry.reason, InputSizeExceeded):
                size += 1
            else:
                traversal += 1
                rejected_visits += entry.visited_nodes
        else:
            nodes += entry.visited_nodes
            observations += len(entry.outcome)
            if nodes > policy.max_retained_nodes:
                raise SnapshotBudgetExceeded("max_retained_nodes")
            if observations > policy.max_retained_observations:
                raise SnapshotBudgetExceeded("max_retained_observations")
            successful += 1
        files.append(entry)
    stats = SnapshotParseStats(
        successful,
        syntax,
        size,
        traversal,
        admitted,
        nodes,
        observations,
        rejected_visits,
    )
    return SnapshotParseResult(
        snapshot.revision,
        tuple(files),
        snapshot.discovery_skips,
        snapshot.content_skips,
        stats,
    )
