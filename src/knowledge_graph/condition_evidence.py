"""Exact if-header/transition evidence over trusted pinned S2/S5 observations.

Policy: python311-if-header-evidence/1. Syntax/source corroboration is local;
external producer/semantic authentication and EERE judgments are not implemented.
"""

import ast
import tokenize
from bisect import bisect_left, bisect_right
from collections import deque
from io import StringIO

from src.ingestion.snapshot import IngestionResult
from src.knowledge_graph.call_evidence import (
    encode_structural_ast_v1,
    extract_source_fragment_v1,
)
from src.knowledge_graph.conditions import (
    AstConditionContext,
    ConditionOccurrence,
    ConditionPolicy,
    FileConditions,
    GuardReference,
    extract_file_conditions,
)
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    ConditionSyntaxV1,
    ContextEvidenceV1,
    ExecutionConditionV1,
    FileV1,
    GuardEvidenceV1,
    LocationV1,
    RevisionV1,
    SymbolV1,
    TransitionEvidenceV1,
)
from src.parsing._ast_worker import ParserWorker
from src.parsing.python_ast import ObservationResult
from src.schemas.code import BranchKind, SymbolKind


def _walk(root):
    rows, stack = [], [(root, None, None)]
    while stack:
        node, parent, field = stack.pop()
        index = len(rows)
        rows.append((node, parent, field))
        children = []
        for name, value in ast.iter_fields(node):
            values = value if type(value) is list else (value,)
            children.extend(
                (child, index, name) for child in values if isinstance(child, ast.AST)
            )
        stack.extend(reversed(children))
    return rows


def _native_context(context):
    if type(context) is not AstConditionContext:
        raise TypeError("Expected native S5 context")
    for value in (context.node_ordinal, context.start_column, context.end_column):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid native context ordinal/columns")
    if (
        type(context.node_kind) is not str
        or type(context.limitations) is not tuple
        or any(type(code) is not str for code in context.limitations)
    ):
        raise TypeError("Invalid native context kind/limitations")
    LocationV1.from_shared(context.location)
    for owner in (context.lexical_owner, context.body_owner):
        if owner is not None:
            SymbolV1.from_shared(owner)
    if (
        context.definition_field is not None
        and type(context.definition_field) is not str
    ):
        raise TypeError("Invalid native definition field")
    if context.call_ordinal is not None and (
        type(context.call_ordinal) is not int or context.call_ordinal < 0
    ):
        raise ValueError("Invalid native call ordinal")
    if type(context.import_ordinals) is not tuple or any(
        type(n) is not int or n < 0 for n in context.import_ordinals
    ):
        raise ValueError("Invalid native import ordinals")
    for name, guards in (
        ("lexical", context.lexical_guards),
        ("execution", context.execution_guards),
    ):
        if guards is None and name == "execution":
            continue
        if type(guards) is not tuple:
            raise TypeError("Expected native guard tuples")
        for guard in guards:
            if (
                type(guard) is not GuardReference
                or type(guard.condition_ordinal) is not int
                or guard.condition_ordinal < 0
            ):
                raise ValueError("Invalid native guard reference")
            ExecutionConditionV1.from_shared(guard.condition)


def _identifier_run(first, take, pending, lines):
    """Consume one complete physical identifier, irrespective of fragment types."""
    row, start = first.start
    line = lines[row - 1]
    end = start + 1
    # Prefixing one character with an ASCII start tests Python's XID_Continue
    # rule without maintaining a second Unicode table or growing-prefix scans.
    while end < len(line) and ("a" + line[end]).isidentifier():
        end += 1
    spelling = line[start:end]
    if not spelling.isidentifier():
        raise ValueError("Ambiguous or invalid source tokens")
    position, token = first.start, first
    while position < (row, end):
        if (
            token is None
            or token.start != position
            or token.end[0] != row
            or token.end <= token.start
            or token.type in (tokenize.STRING, tokenize.COMMENT)
        ):
            raise ValueError("Ambiguous or invalid source tokens")
        if token.string != line[token.start[1] : token.end[1]]:
            raise ValueError("Identifier token disagrees with pinned source")
        if token.end[1] > end:
            # tokenize may swallow punctuation in a NUMBER, e.g. the '0.' in
            # a\u03010.real, or '1e+2' in a\u03011e+2. Preserve the suffix using
            # the standard tokenizer, never by reclassifying numeric grammar.
            suffix = line[end : token.end[1]]
            pieces = []
            for piece in tokenize.generate_tokens(StringIO(suffix).readline):
                if piece.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
                    continue
                if piece.start[0] != 1 or piece.end[0] != 1:
                    raise ValueError("Ambiguous or invalid source tokens")
                pieces.append(
                    tokenize.TokenInfo(
                        piece.type,
                        piece.string,
                        (row, end + piece.start[1]),
                        (row, end + piece.end[1]),
                        first.line,
                    )
                )
            pending.extendleft(reversed(pieces))
            break
        position = token.end
        if position < (row, end):
            token = take()
    return tokenize.TokenInfo(
        tokenize.NAME, spelling, first.start, (row, end), first.line
    )


def _identifier_tokens(tokens, lines):
    """Index identifiers from source boundaries after whole-source AST validation.

    Each identifier is scanned once, with constant-length character-rule checks.
    Only an overlapping token suffix is retokenized; no full-source rewrite,
    repeated source scan or parser subprocess is introduced here. Existing byte
    conversion and whole-file producer corroboration have separate costs.
    """
    stream, pending, spacing_end = iter(tokens), deque(), None

    def take():
        return pending.popleft() if pending else next(stream, None)

    while (token := take()) is not None:
        opaque = token.type in (tokenize.STRING, tokenize.COMMENT)
        identifier_start = (
            not opaque and bool(token.string) and token.string[0].isidentifier()
        )
        # On a regex mismatch tokenize also emits preceding ASCII horizontal
        # whitespace as ERRORTOKEN. It separates identifiers; it is not part of
        # their spelling. Accept it only before an adjacent identifier run that
        # must itself pass the complete identifier validation below.
        if token.type == tokenize.ERRORTOKEN and token.string in (" ", "\t", "\f"):
            if spacing_end is not None and spacing_end != token.start:
                raise ValueError("Ambiguous or invalid source tokens")
            spacing_end = token.end
            continue
        if spacing_end is not None:
            if not identifier_start or spacing_end != token.start:
                raise ValueError("Ambiguous or invalid source tokens")
            spacing_end = None
        if identifier_start:
            yield _identifier_run(token, take, pending, lines)
        else:
            if token.type == tokenize.ERRORTOKEN:
                raise ValueError("Ambiguous or invalid source tokens")
            yield token
    if spacing_end is not None:
        raise ValueError("Ambiguous or invalid source tokens")


class _Tokens:
    """Significant tokens plus statement heads, indexed by original byte positions."""

    def __init__(self, text):
        with StringIO(text, newline="") as stream:
            self.lines = stream.readlines()
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        self.entries, self.heads, self.by_start = [], {}, {}
        self.else_by_column = {}
        at_start, depth = True, 0
        try:
            for token in _identifier_tokens(
                tokenize.generate_tokens(StringIO(normalized).readline),
                tuple(line.rstrip("\r\n") for line in self.lines),
            ):
                if token.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                    at_start = True
                    continue
                if token.type in (tokenize.NL, tokenize.COMMENT, tokenize.ENDMARKER):
                    continue
                start, end = (
                    self.byte_position(token.start),
                    self.byte_position(token.end),
                )
                index = len(self.entries)
                if start in self.by_start or token.type == tokenize.ERRORTOKEN:
                    raise ValueError("Ambiguous or invalid source tokens")
                if token.type == tokenize.NAME and (
                    token.start[0] != token.end[0]
                    or self.lines[token.start[0] - 1][token.start[1] : token.end[1]]
                    != token.string
                ):
                    raise ValueError("Identifier token disagrees with pinned source")
                self.entries.append((token, depth, start, end))
                self.by_start[start] = index
                if (
                    at_start
                    and token.type == tokenize.NAME
                    and token.string in ("if", "elif", "else")
                ):
                    self.heads[start] = index
                    if token.string == "else":
                        self.else_by_column.setdefault(start[1], []).append(
                            (start, index)
                        )
                at_start = False
                if token.type == tokenize.OP:
                    if token.string in ("(", "[", "{"):
                        depth += 1
                    elif token.string in (")", "]", "}"):
                        depth -= 1
        except (tokenize.TokenError, IndentationError) as error:
            raise ValueError("Pinned source tokenization failed") from error
        self.positions = [entry[2] for entry in self.entries]
        self.else_positions = {
            column: tuple(position for position, _ in entries)
            for column, entries in self.else_by_column.items()
        }

    def byte_position(self, position):
        line, column = position
        if not 1 <= line <= len(self.lines) or column > len(
            self.lines[line - 1].rstrip("\r\n")
        ):
            raise ValueError("Tokenizer position exceeds physical source")
        return line, len(self.lines[line - 1][:column].encode("utf-8"))

    def if_header(self, node):
        start = node.lineno, node.col_offset
        if start not in self.heads:
            raise ValueError("If AST does not begin at a clause keyword")
        index = self.heads[start]
        token, depth, _, _ = self.entries[index]
        if token.string not in ("if", "elif") or depth != 0:
            raise ValueError("AST if/elif clause ownership disagrees")
        test_end = node.test.end_lineno, node.test.end_col_offset
        suite_start = node.body[0].lineno, node.body[0].col_offset
        # AST-bounded header: the first top-level colon after the complete test,
        # before its suite. Inner dict/slice/lambda colons cannot terminate it.
        for index in range(bisect_left(self.positions, test_end), len(self.entries)):
            candidate, level, position, end = self.entries[index]
            if position >= suite_start:
                break
            if candidate.type == tokenize.OP and candidate.string == ":" and level == 0:
                return token.string, start, end
        raise ValueError("Missing AST-owned condition header colon")

    def else_header(self, node):
        column = node.col_offset
        options = self.else_by_column.get(column, [])
        positions = self.else_positions.get(column, ())
        body_end = node.body[-1].end_lineno, node.body[-1].end_col_offset
        suite_start = node.orelse[0].lineno, node.orelse[0].col_offset
        candidates = options[
            bisect_right(positions, body_end) : bisect_left(positions, suite_start)
        ]
        if len(candidates) != 1:
            raise ValueError("Missing or ambiguous AST-owned else clause")
        start, index = candidates[0]
        if index + 1 >= len(self.entries):
            raise ValueError("Missing else header colon")
        colon, depth, position, end = self.entries[index + 1]
        if (
            colon.type != tokenize.OP
            or colon.string != ":"
            or depth != 0
            or position >= suite_start
        ):
            raise ValueError("Else keyword/colon does not own the AST suite")
        return start, end


def _span(file_id, node):
    return ByteSpanV1(
        file_id, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset
    )


def _analyze(result, snapshot, native, policy):
    if (
        type(result) is not ObservationResult
        or type(snapshot) is not IngestionResult
        or type(native) is not FileConditions
        or type(policy) is not ConditionPolicy
    ):
        raise TypeError(
            "Expected retained S2, pinned S1, native S5 and explicit condition policy"
        )
    if (
        type(native.conditions) is not tuple
        or type(native.sites) is not tuple
        or type(native.visited_nodes) is not int
    ):
        raise TypeError("Expected immutable native inventories and exact visit count")
    file = FileV1.from_shared(native.source_file)
    if (
        FileV1.from_shared(result.parsed.source_file) != file
        or RevisionV1.from_shared(snapshot.revision) != file.revision
    ):
        raise ValueError("Wrong-file or cross-revision condition handoff")
    if (
        file.file_id not in snapshot.files
        or FileV1.from_shared(snapshot.files[file.file_id]) != file
    ):
        raise ValueError(
            "Pinned source file metadata disagrees with native condition file"
        )
    for index, condition in enumerate(native.conditions):
        if (
            type(condition) is not ConditionOccurrence
            or type(condition.ordinal) is not int
            or condition.ordinal != index
            or type(condition.node_ordinal) is not int
            or condition.node_ordinal < 0
        ):
            raise ValueError("Invalid native condition/node ordinal")
        if (
            type(condition.start_column) is not int
            or type(condition.end_column) is not int
        ):
            raise TypeError("Invalid native test byte columns")
        ExecutionConditionV1.from_shared(condition.if_true)
        ExecutionConditionV1.from_shared(condition.if_false)
    for context in native.sites:
        _native_context(context)
    replayed = extract_file_conditions(result, snapshot, policy=policy)
    if replayed != native:
        raise ValueError(
            "Native conditions/contexts disagree with pinned producer replay"
        )
    if type(result.visited_nodes) is not int or result.visited_nodes < 1:
        raise ValueError("Invalid S2 AST visit count")
    original = encode_structural_ast_v1(
        result.parsed.outcome, max_nodes=min(result.visited_nodes, 100_000)
    )
    text = snapshot.source_texts[file.file_id]
    with ParserWorker() as worker:
        fresh = worker.parse(text)
    if not isinstance(fresh, ast.Module) or encode_structural_ast_v1(fresh) != original:
        raise ValueError("Retained AST structure disagrees with pinned source syntax")
    rows, fresh_rows = _walk(result.parsed.outcome), _walk(fresh)
    for (node, _, _), (other, _, _) in zip(rows, fresh_rows, strict=True):
        coords = lambda n: tuple(
            (type(getattr(n, key, None)), getattr(n, key, None))
            for key in type(n)._attributes
        )
        if coords(node) != coords(other):
            raise ValueError("Retained AST byte coordinates disagree with source")
    tokens = _Tokens(text)
    syntax, by_node = [], {}
    for condition in native.conditions:
        node, parent, field = rows[condition.node_ordinal]
        if type(node) is not ast.If:
            raise ValueError("Native condition ordinal does not reference an If")
        keyword, start, end = tokens.if_header(node)
        if keyword == "elif" and (
            parent is None
            or type(rows[parent][0]) is not ast.If
            or field != "orelse"
            or rows[parent][0].orelse != [node]
            or rows[parent][0].col_offset != node.col_offset
        ):
            raise ValueError("Elif keyword contradicts AST clause ownership")
        expression = extract_source_fragment_v1(
            snapshot, _span(file.file_id, node.test), revision=file.revision
        )
        header = extract_source_fragment_v1(
            snapshot, ByteSpanV1(file.file_id, *start, *end), revision=file.revision
        )
        identity = file.file_id, condition.ordinal
        syntax.append(
            ConditionSyntaxV1(
                identity, condition.node_ordinal, expression, keyword, header
            )
        )
        by_node[id(node)] = syntax[-1]
    if len(syntax) != sum(type(node) is ast.If for node, _, _ in rows):
        raise ValueError("Incomplete native condition accounting")
    transitions = {}
    for condition in native.conditions:
        node = rows[condition.node_ordinal][0]
        if not node.orelse:
            continue
        identity = file.file_id, condition.ordinal
        child = node.orelse[0]
        following = by_node.get(id(child))
        if (
            type(child) is ast.If
            and following is not None
            and following.header_keyword == "elif"
        ):
            transition = TransitionEvidenceV1(
                identity, "elif", following.identity, following.header
            )
        else:
            start, end = tokens.else_header(node)
            header = extract_source_fragment_v1(
                snapshot, ByteSpanV1(file.file_id, *start, *end), revision=file.revision
            )
            transition = TransitionEvidenceV1(identity, "else", None, header)
        transitions[identity] = transition
    return file, rows, tuple(syntax), transitions


def build_condition_evidence_v1(
    result: ObservationResult,
    snapshot: IngestionResult,
    native: FileConditions,
    *,
    policy: ConditionPolicy,
) -> tuple[ConditionSyntaxV1, ...]:
    """Corroborate one file; preserve native condition/node ordinals and source."""
    return _analyze(result, snapshot, native, policy)[2]


def build_transition_evidence_v1(
    result: ObservationResult,
    snapshot: IngestionResult,
    native: FileConditions,
    *,
    policy: ConditionPolicy,
) -> tuple[TransitionEvidenceV1, ...]:
    """Return only actual owned false-branch transitions, in condition order."""
    return tuple(_analyze(result, snapshot, native, policy)[3].values())


def _verification_limits(rows, ordinal, context):
    codes = set()
    if context.execution_guards is None:
        codes.add("anonymous_scope")
    if context.body_owner is not None and context.body_owner.kind is SymbolKind.CLASS:
        codes.add("class_body")
    index = ordinal
    while index is not None:
        node, parent, field = rows[index]
        if isinstance(
            node,
            (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
        ):
            codes.add("anonymous_scope")
        elif isinstance(node, ast.Assert):
            codes.add("assert_expression")
        elif isinstance(node, ast.Compare) and len(node.ops) > 1:
            codes.add("chained_comparison")
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            codes.add("implicit_protocol")
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            codes.add("loop")
        elif isinstance(node, (ast.Try, ast.TryStar, ast.ExceptHandler)):
            codes.add("exception")
        elif isinstance(node, ast.Match):
            codes.add("match")
        elif isinstance(node, ast.BoolOp):
            codes.add("short_circuit")
        elif isinstance(node, ast.IfExp):
            codes.add("conditional_expression")
        if parent is not None:
            owner = rows[parent][0]
            if (
                isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef))
                and field == "body"
            ):
                break
            if isinstance(owner, ast.If) and field == "test":
                codes.add("condition_test")
        index = parent
    return tuple(sorted(codes))


def build_context_evidence_v1(
    result: ObservationResult,
    snapshot: IngestionResult,
    native: FileConditions,
    context: AstConditionContext,
    *,
    policy: ConditionPolicy,
) -> ContextEvidenceV1:
    """Detach one native context; supplementary limitations never rewrite S5."""
    _native_context(context)
    file, rows, syntax, transitions = _analyze(result, snapshot, native, policy)
    sites = {site.node_ordinal: site for site in native.sites}
    if sites.get(context.node_ordinal) != context:
        raise ValueError("Context is absent from the native file inventory")
    indexed = {condition.identity: condition for condition in syntax}

    def guards(values):
        if values is None:
            return None
        detached = []
        for guard in values:
            identity = file.file_id, guard.condition_ordinal
            if identity not in indexed:
                raise ValueError("Guard references a missing condition")
            original = native.conditions[guard.condition_ordinal]
            expected = (
                original.if_true
                if guard.condition.branch is BranchKind.IF_TRUE
                else original.if_false
            )
            if guard.condition != expected:
                raise ValueError(
                    "Guard expression/location/polarity contradicts condition"
                )
            transition = (
                transitions.get(identity)
                if guard.condition.branch is BranchKind.IF_FALSE
                else None
            )
            if guard.condition.branch is BranchKind.IF_FALSE and transition is None:
                raise ValueError("False guard has no applicable source transition")
            detached.append(
                GuardEvidenceV1(identity, guard.condition.branch, transition)
            )
        return tuple(detached)

    node = rows[context.node_ordinal][0]
    span = _span(file.file_id, node)
    fragment = extract_source_fragment_v1(snapshot, span, revision=file.revision)
    if fragment.span.to_location().to_shared() != context.location:
        raise ValueError("Context location disagrees with pinned source")
    return ContextEvidenceV1(
        context.node_ordinal,
        context.node_kind,
        span,
        context.lexical_owner.symbol_id if context.lexical_owner else None,
        context.body_owner.symbol_id if context.body_owner else None,
        context.definition_field,
        context.execution_context,
        guards(context.lexical_guards),
        guards(context.execution_guards),
        context.limitations,
        _verification_limits(rows, context.node_ordinal, context),
    )
