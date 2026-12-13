"""Pinned call/callee evidence from trusted direct S1-S5 handoffs.

No resolver replay, runtime execution inference or public graph codec. Structural
AST encoding uses the established worker ASDL layout and the approved atom codec.
"""

import ast
import sys
from io import StringIO

from src.ingestion.snapshot import IngestionResult
from src.knowledge_graph.consumer_contract import (
    ASTNodeV1,
    ByteSpanV1,
    CalleeSelectorV1,
    CallEvidenceV1,
    FileV1,
    FrozenMap,
    RevisionV1,
    SourceFragmentV1,
    structural_target_v1,
)
from src.knowledge_graph.consumer_serialization import encode_atom_v1
from src.knowledge_graph.relationships import (
    NonrepresentableRelationship,
    RepresentedRelationship,
)
from src.parsing._ast_worker import _TYPES, ParserWorker, _field_specs
from src.parsing.call_resolution import CallResolution
from src.parsing.calls import CallOccurrence, extract_file_calls
from src.parsing.dependency_resolution import DependencyCategory
from src.parsing.python_ast import ObservationResult
from src.schemas.graph import RelationKind
from src.schemas.repository import validate_location


def encode_structural_ast_v1(
    node: ast.AST, *, max_nodes: int = 100_000, max_depth: int = 128
) -> ASTNodeV1:
    """Encode declared fields in structural order, excluding coordinate attributes.

    Counts node occurrences, not distinct object addresses (worker operator
    singletons may be shared). Cycles and depth/work exhaustion reject atomically.
    Conservative recursive conversion/unparse limits are not process containment.
    """
    if sys.version_info[:2] != (3, 11):
        raise ValueError("Unsupported Python AST runtime profile")
    for limit in (max_nodes, max_depth):
        if type(limit) is not int or limit < 1:
            raise ValueError("AST limits require positive exact integers")
    active = set()
    visited = 0

    def visit(current, depth):
        nonlocal visited
        cls = type(current)
        if _TYPES.get(cls.__name__) is not cls:
            raise TypeError("Unknown or unsupported AST class")
        if id(current) in active or depth > max_depth or visited >= max_nodes:
            raise ValueError("Cyclic AST or structural AST resource limit")
        if current._fields != cls._fields:
            raise ValueError("Altered AST field layout")
        if set(vars(current)) - set(cls._fields) - set(cls._attributes):
            raise ValueError("Unknown native AST fields")
        visited += 1
        active.add(id(current))
        try:
            values = {}
            for spec, name in _field_specs(cls):
                if not hasattr(current, name):
                    raise ValueError("Missing declared AST field")
                value = getattr(current, name)
                if spec.endswith("*"):
                    if type(value) is not list:
                        raise TypeError("Native AST sequence field must be a list")
                    values[name] = tuple(convert(item, depth + 1) for item in value)
                else:
                    values[name] = convert(value, depth + 1)
            return ASTNodeV1(cls.__name__, FrozenMap(values))
        finally:
            active.remove(id(current))

    def convert(value, depth):
        return (
            visit(value, depth) if isinstance(value, ast.AST) else encode_atom_v1(value)
        )

    try:
        return visit(node, 1)
    except RecursionError as error:
        raise ValueError("Structural AST exceeds Python recursion limits") from error


def extract_source_fragment_v1(
    snapshot: IngestionResult, span: ByteSpanV1, *, revision: RevisionV1
) -> SourceFragmentV1:
    """Validate one pinned byte span, preserving all physical line terminators."""
    if (
        type(snapshot) is not IngestionResult
        or type(span) is not ByteSpanV1
        or type(revision) is not RevisionV1
    ):
        raise TypeError("Expected pinned source, byte span and revision")
    span = ByteSpanV1(
        span.file_id,
        span.start_line,
        span.start_byte_column,
        span.end_line,
        span.end_byte_column,
    )
    if RevisionV1.from_shared(snapshot.revision) != revision:
        raise ValueError("Cross-revision source fragment")
    if span.file_id not in snapshot.files or span.file_id not in snapshot.source_texts:
        raise ValueError("Unknown source file")
    file = FileV1.from_shared(snapshot.files[span.file_id])
    if file.file_id != span.file_id or file.revision != revision:
        raise ValueError("Misindexed or cross-revision source file")
    text = snapshot.source_texts[span.file_id]
    if type(text) is not str or "\x00" in text:
        raise ValueError("Invalid pinned source text")
    with StringIO(text, newline="") as stream:
        lines = tuple(line.encode("utf-8") for line in stream.readlines())
    if len(lines) != file.line_count:
        raise ValueError("Pinned source physical line count mismatch")
    validate_location(span.to_location().to_shared(), file.to_shared())

    def offset(line, column, *, end=False):
        if (
            end
            and line == len(lines) + 1
            and column == 0
            and text.endswith(("\r", "\n"))
        ):
            return sum(map(len, lines))
        if not 1 <= line <= len(lines):
            raise ValueError("Byte span exceeds physical source lines")
        content = lines[line - 1].rstrip(b"\r\n")
        if column > len(content) or (
            column < len(content) and content[column] & 0xC0 == 0x80
        ):
            raise ValueError("Byte column exceeds content or splits UTF-8")
        return sum(map(len, lines[: line - 1])) + column

    first = offset(span.start_line, span.start_byte_column)
    last = offset(span.end_line, span.end_byte_column, end=True)
    fragment = b"".join(lines)[first:last].decode("utf-8")
    return SourceFragmentV1(span, fragment)


def _span(file_id, node):
    return ByteSpanV1(
        file_id, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset
    )


def _corroborate_fragments(node, source, callee):
    # Parentheses restore implicit continuation for an analysis copy only;
    # original source evidence stays untouched. The worker never executes code.
    with ParserWorker() as worker:
        for expected, fragment in ((node, source), (node.func, callee)):
            parsed = worker.parse("(\n" + fragment.text + "\n)")
            if (
                not isinstance(parsed, ast.Module)
                or len(parsed.body) != 1
                or type(parsed.body[0]) is not ast.Expr
            ):
                raise ValueError("Pinned fragment is not the asserted AST expression")
            if encode_structural_ast_v1(
                parsed.body[0].value
            ) != encode_structural_ast_v1(expected):
                raise ValueError("Pinned fragment and retained AST structure disagree")


def build_call_evidence_v1(
    result: ObservationResult,
    snapshot: IngestionResult,
    occurrence: CallOccurrence,
    *,
    relationship: RepresentedRelationship | NonrepresentableRelationship,
) -> CallEvidenceV1:
    """Corroborate one native per-file ordinal, never a line/selector-only join.

    Original pinned source/unmodified AST and direct S4 resolver decisions remain
    trusted. Re-extraction corroborates structural/ownership consistency, not
    external semantic authenticity. Resolution is checked, never changed.
    """
    if type(result) is not ObservationResult or type(occurrence) is not CallOccurrence:
        raise TypeError("Expected retained observation and native call occurrence")
    if type(relationship) not in (
        RepresentedRelationship,
        NonrepresentableRelationship,
    ):
        raise TypeError("Expected original S5 relationship record")
    if type(result.visited_nodes) is not int or result.visited_nodes < 1:
        raise ValueError("Invalid retained AST visit count")
    # Validate shape/resources before upstream walkers; retain native S4 order.
    encode_structural_ast_v1(
        result.parsed.outcome, max_nodes=min(result.visited_nodes, 100_000)
    )
    calls = extract_file_calls(result)
    if (
        type(occurrence.ordinal) is not int
        or not 0 <= occurrence.ordinal < len(calls)
        or calls[occurrence.ordinal] != occurrence
    ):
        raise ValueError(
            "Native call ordinal/coordinates/ownership disagree with retained AST"
        )
    file = FileV1.from_shared(result.parsed.source_file)
    if FileV1.from_shared(occurrence.source_file) != file:
        raise ValueError("Native call belongs to a different file")
    identity = (RelationKind.CALLS, file.file_id, occurrence.ordinal)
    association = relationship.association
    if relationship.identity != identity or association is None:
        raise ValueError("S5 native occurrence identity disagrees")
    dependency, context = association.dependency, relationship.context
    if (
        context != association.context
        or dependency.category is not DependencyCategory.CALL
        or type(dependency.resolution) is not CallResolution
    ):
        raise ValueError("S5 call association/context disagrees")
    resolution = dependency.resolution
    resolution.__post_init__()
    if (
        resolution.occurrence != occurrence
        or dependency.source_file != occurrence.source_file
        or dependency.state is not resolution.state
    ):
        raise ValueError("Original S4 resolution/occurrence disagrees")
    if (
        context.node_kind,
        context.call_ordinal,
        context.location,
        context.start_column,
        context.end_column,
        context.lexical_owner,
        context.body_owner,
        context.definition_field,
    ) != (
        "Call",
        occurrence.ordinal,
        occurrence.location,
        occurrence.start_column,
        occurrence.end_column,
        occurrence.lexical_owner,
        occurrence.body_owner,
        occurrence.definition_field,
    ):
        raise ValueError("S5 context contradicts native call coordinates/ownership")
    value = (
        relationship.value
        if type(relationship) is RepresentedRelationship
        else relationship
    )
    owner = occurrence.body_owner.symbol_id if occurrence.body_owner else file.file_id
    if (
        value.source_id != owner
        or value.site != occurrence.location
        or value.resolution is not resolution.state
    ):
        raise ValueError("S5 source ownership/site/resolution disagrees")
    target = (
        value.target_id
        if type(relationship) is RepresentedRelationship
        else value.representable_target_id
    )
    candidates = (
        value.candidate_ids
        if type(relationship) is RepresentedRelationship
        else value.representable_candidate_ids
    )
    if target != resolution.target_id or candidates != resolution.candidate_ids:
        raise ValueError("S5 projected call targets contradict original resolution")

    stack, nodes = [result.parsed.outcome], []
    while stack:
        node = stack.pop()
        if type(node) is ast.Call:
            nodes.append(node)
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    node = nodes[occurrence.ordinal]
    source = extract_source_fragment_v1(
        snapshot, _span(file.file_id, node), revision=file.revision
    )
    callee = extract_source_fragment_v1(
        snapshot, _span(file.file_id, node.func), revision=file.revision
    )
    if (
        source.span.to_location().to_shared() != occurrence.location
        or (source.span.start_byte_column, source.span.end_byte_column)
        != (occurrence.start_column, occurrence.end_column)
        or source.text != value.target_text
    ):
        raise ValueError("Native call text/span differs from pinned source")
    _corroborate_fragments(node, source, callee)
    structural = encode_structural_ast_v1(node.func)
    kind, parts = structural_target_v1(structural)
    if (kind, parts, structural.node) != (
        occurrence.target_kind,
        occurrence.target_parts,
        occurrence.target_node_kind,
    ):
        raise ValueError("Native target category/parts disagree with callee AST")
    try:
        selector_text = ast.unparse(node.func)
    except RecursionError as error:
        raise ValueError("Callee exceeds selector recursion limits") from error
    return CallEvidenceV1(
        identity,
        source,
        callee,
        CalleeSelectorV1(
            "python311-callee-ast/1",
            selector_text,
            kind,
            parts,
            structural.node,
            structural,
        ),
    )
