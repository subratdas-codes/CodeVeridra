"""Review human-associated lexical guard and runtime fragments in a K2.1 trace.

Provisional until confirmed with Subrat: expressions retain their source spelling
(including grouping), locations cover their inclusive lines, and conditions run
outermost first with if_true / if_false polarity. No execution-path analysis.
"""

import ast
import io
import tokenize
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from uuid import UUID

from src.eere import diagnostic_types as dt
from src.eere.diagnostic_types import DiagnosticReason as R
from src.eere.verification import (
    ClaimProvenance,
    Decision,
    _occurrence_gap,
    _owner_matches,
    _syntax,
    _validate_association,
    _validate_citations,
    _validate_graph,
    _validate_trace_identity,
)
from src.schemas.code import CodeSymbol, ExecutionCondition
from src.schemas.generation import UserQuery
from src.schemas.graph import GraphNode, GraphRelationship, RelationKind
from src.schemas.recovery import EvidenceObligation, ObligationKind, validate_obligation
from src.schemas.repository import SourceFile, SourceID, SourceLocation


@dataclass(frozen=True)
class GuardProposition:
    answer_id: UUID
    claim_index: int
    obligation_id: UUID
    fragment: str
    owner_id: SourceID
    site: SourceLocation
    call_spelling: str
    conditions: tuple[ExecutionCondition, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "conditions", tuple(self.conditions))


@dataclass(frozen=True)
class GuardJudgment:
    answer_id: UUID
    claim_index: int
    obligation_id: UUID
    associations: tuple[GuardProposition, ...]
    decision: Decision
    reason: str
    supporting_ids: tuple[SourceID, ...] = ()
    diagnostics: tuple[dt.DiagnosticFact, ...] = field(
        default=(), compare=False, kw_only=True
    )
    scope: dt.Scope | None = field(default=None, compare=False, kw_only=True)


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_UNSUPPORTED = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
    ast.IfExp,
    ast.BoolOp,
    ast.Compare,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.Assert,
)


class _Headers:
    """AST omits else tokens and redundant parentheses. Retain physical source offsets."""

    def __init__(self, text):
        self.lines = io.StringIO(text, newline="").readlines()
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        # A zero-width DEDENT can have the same start coordinate as the next if.
        self.tokens = [
            token
            for token in tokenize.generate_tokens(io.StringIO(normalized).readline)
            if token.type != tokenize.DEDENT
        ]
        self.starts = [token.start for token in self.tokens]

    def index(self, line, byte_column):
        column = len(self.lines[line - 1].encode("utf-8")[:byte_column].decode("utf-8"))
        return bisect_left(self.starts, (line, column))

    def condition(self, node, truth, file_id):
        keyword = self.index(node.lineno, node.col_offset)
        first = keyword + 1
        while self.tokens[first].type in (tokenize.NL, tokenize.COMMENT):
            first += 1
        # Skip colons inside the AST expression (slices, dictionaries, lambdas).
        colon = self.index(node.test.end_lineno, node.test.end_col_offset)
        while self.tokens[colon].string != ":":
            colon += 1
        last = colon - 1
        while self.tokens[last].type in (tokenize.NL, tokenize.COMMENT):
            last -= 1
        (start, left), (end, right) = self.tokens[first].start, self.tokens[last].end
        pieces = self.lines[start - 1 : end]
        pieces[-1] = pieces[-1][:right]
        pieces[0] = pieces[0][left:]
        condition = ExecutionCondition(
            expression="".join(pieces),
            branch="if_true" if truth else "if_false",
            location=SourceLocation(file_id=file_id, start_line=start, end_line=end),
        )
        required = set(range(node.lineno, self.tokens[colon].start[0] + 1))
        transition = None
        if not truth:
            index = bisect_left(self.starts, (node.body[-1].end_lineno + 1, 0))
            while self.tokens[index].string not in {"elif", "else"}:
                index += 1
            transition = self.tokens[index].start[0]
            required.add(transition)
        return condition, required, transition


def _context(call, parents, declarations):
    """Walk towards the owner. A declaration's header executes outside its body."""
    guards = []
    owner = None
    supported = True
    child = call
    while child in parents:
        parent = parents[child]
        if isinstance(parent, _SCOPES):
            if child in parent.body:
                owner = declarations.get(parent.lineno)
                owner = owner[1] if owner else None
                break
            supported = False
        if isinstance(parent, ast.If):
            if child is parent.test:
                supported = False
            else:
                guards.append((parent, child in parent.body))
        if isinstance(parent, _UNSUPPORTED):
            supported = False
        child = parent
    return owner, list(reversed(guards)), supported


def _position(index, size):
    if index == 0:
        return "outer"
    return "inner" if index == size - 1 else "middle"


def _difference(actual, asserted):
    if any(item not in actual for item in asserted):
        for item in asserted:
            if any(
                (item.expression, item.location) == (g.expression, g.location)
                and item.branch != g.branch
                for g in actual
            ):
                return "Incorrect guard polarity.", "polarity", ()
        return "Unrelated guard expression or location.", "expression_or_location", ()
    omitted = tuple(i for i, item in enumerate(actual) if item not in asserted)
    if omitted:
        positions = tuple(dt.GuardPosition(_position(i, len(actual))) for i in omitted)
        first_line = actual[omitted[0]].location.start_line
        return (
            f"Omitted {positions[0]} guard at line {first_line}.",
            "omission",
            positions,
        )
    return "Incorrect guard order or multiplicity.", "order_or_multiplicity", ()


def verify_guard(
    query: UserQuery,
    obligation: EvidenceObligation,
    trace: ClaimProvenance,
    *,
    associations: Sequence[GuardProposition],
    relationships: Sequence[GraphRelationship],
    nodes: Mapping[SourceID, GraphNode],
    symbols: Mapping[SourceID, CodeSymbol],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> GuardJudgment:
    """Check a lexical claim or leave a runtime fragment open under the source-only contract."""
    validate_obligation(obligation, query, files=files)
    _validate_trace_identity(query, trace)
    if obligation.kind not in (
        ObligationKind.BRANCH_CONDITION,
        ObligationKind.RUNTIME_OBSERVATION,
    ):
        raise ValueError("expected a guard or runtime obligation")
    _validate_graph(query.revision, relationships, nodes, symbols, files)
    _validate_citations(query, trace, files, source_texts)
    for prop in associations:
        _validate_association(prop, trace, obligation, query, files)
        if prop.owner_id not in nodes:
            raise ValueError("unknown lexical owner")
    judgment = GuardJudgment(
        trace.answer_id,
        trace.claim_index,
        obligation.obligation_id,
        tuple(associations),
        Decision.INSUFFICIENT,
        "No claim-obligation association.",
        scope=dt.Scope(
            query_id=query.query_id, revision=query.revision, answer_id=trace.answer_id
        ),
    )
    if not associations:
        return replace(
            judgment, diagnostics=(dt.AssociationGap(reason=R.MISSING_ASSOCIATION),)
        )
    if len(associations) != 1:
        return replace(
            judgment,
            decision=Decision.AMBIGUOUS,
            reason="Multiple candidate associations.",
            diagnostics=(dt.AssociationGap(reason=R.AMBIGUOUS_ASSOCIATION),),
        )
    if obligation.kind == ObligationKind.RUNTIME_OBSERVATION:
        return replace(
            judgment,
            reason="Runtime assertion open: no authentic execution record supplied.",
            diagnostics=(dt.MissingRuntime(site=associations[0].site),),
        )
    prop = associations[0]
    site = prop.site
    citations = [s.evidence for s in trace.citations if s.file.file_id == site.file_id]
    covered = {
        line
        for e in citations
        for line in range(e.location.start_line, e.location.end_line + 1)
    }
    required = set(range(site.start_line, site.end_line + 1))
    if not required <= covered:
        gaps = [
            dt.GuardGap(
                reason=R.GUARD_EVIDENCE_MISSING,
                site=site,
                position=dt.GuardPosition.CALL_SITE,
                missing_lines=tuple(sorted(required - covered)),
            )
        ]
        gaps.append(
            dt.CitationGap(
                reason=R.MISSING_CITATION
                if not trace.citations
                else R.INSUFFICIENT_SPAN
                if required & covered
                else R.IRRELEVANT_CITATION,
                site=site,
                required=site,
                evidence_ids=tuple(s.evidence.evidence_id for s in trace.citations),
            )
        )
        return replace(
            judgment, reason="Missing call-site evidence.", diagnostics=tuple(gaps)
        )
    source = files[site.file_id]
    if not source.path.endswith(".py"):
        return replace(
            judgment,
            reason="Unsupported source language.",
            diagnostics=(
                dt.SourceGap(
                    reason=R.UNSUPPORTED_LANGUAGE, site=site, construct_kind=source.path
                ),
            ),
        )
    # The claim's citation reread has already checked the snapshot and line count.
    text = source_texts[site.file_id]
    try:
        tree = ast.parse(text, filename=source.path)
        declarations, _ = _syntax(text, source.path, tree=tree)
        parents = {
            child: parent
            for parent in ast.walk(tree)
            for child in ast.iter_child_nodes(parent)
        }
        matches = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and (node.lineno, node.end_lineno) == (site.start_line, site.end_line)
                and ast.unparse(node.func) == prop.call_spelling
            ):
                owner, guards, supported = _context(node, parents, declarations)
                if _owner_matches(owner, prop.owner_id, site.file_id, symbols):
                    matches.append((guards, supported))
        edges = [
            edge
            for edge in relationships
            if edge.kind == RelationKind.CALLS
            and (edge.source_id, edge.site, edge.target_text)
            == (prop.owner_id, site, prop.call_spelling)
        ]
        if len(matches) > 1 or len(edges) > 1:
            return replace(
                judgment,
                decision=Decision.AMBIGUOUS,
                reason="Ambiguous call occurrence.",
                diagnostics=(
                    _occurrence_gap(
                        R.AMBIGUOUS_OCCURRENCE,
                        site,
                        [prop.call_spelling] * len(matches),
                        edges,
                    ),
                ),
            )
        if not matches or not edges:
            return replace(
                judgment,
                reason="Source call occurrence and graph disagree.",
                diagnostics=(
                    _occurrence_gap(
                        R.GRAPH_SOURCE_DISAGREEMENT,
                        site,
                        [prop.call_spelling] * len(matches),
                        edges,
                    ),
                ),
            )
        guards, supported = matches[0]
        if not supported:
            return replace(
                judgment,
                reason="Unsupported enclosing control flow or execution scope.",
                diagnostics=(
                    dt.SourceGap(
                        reason=R.UNSUPPORTED_SYNTAX,
                        site=site,
                        construct_kind="enclosing_control_flow",
                    ),
                ),
            )
        headers = _Headers(text)
        chain = [headers.condition(node, truth, site.file_id) for node, truth in guards]
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError) as exc:
        return replace(
            judgment,
            reason=f"Unsupported Python syntax: {exc}",
            diagnostics=(
                dt.SourceGap(
                    reason=R.UNSUPPORTED_SYNTAX, site=site, construct_kind=str(exc)
                ),
            ),
        )
    actual = tuple(condition for condition, _, _ in chain)
    if actual != tuple(edges[0].conditions):
        return replace(
            judgment,
            reason="Graph conditions disagree with source syntax.",
            diagnostics=(
                dt.AssertionGap(
                    reason=R.GRAPH_SOURCE_DISAGREEMENT,
                    site=site,
                    difference="graph_conditions",
                    asserted=tuple(edges[0].conditions),
                    observed=actual,
                ),
            ),
        )
    if actual != prop.conditions:
        reason, difference, omitted = _difference(actual, prop.conditions)
        fact = dt.AssertionGap(
            site=site,
            reason=R.GUARD_ASSERTION_INCOMPLETE
            if omitted
            else R.GUARD_ASSERTION_INCORRECT,
            difference=difference,
            asserted=prop.conditions,
            observed=actual,
            omitted_positions=omitted,
        )
        return replace(judgment, reason=reason, diagnostics=(fact,))
    if not actual:
        return replace(
            judgment,
            reason="No enclosing lexical guard established.",
            diagnostics=(
                dt.SourceGap(
                    reason=R.NO_ENCLOSING_GUARD, site=site, construct_kind="call"
                ),
            ),
        )
    missing = []
    facts = []
    for index, (condition, lines, transition) in enumerate(chain):
        required.update(lines)
        if absent := sorted(lines - covered):
            position = dt.GuardPosition(_position(index, len(chain)))
            header = tuple(line for line in absent if line != transition)
            if header:
                facts.append(
                    dt.GuardGap(
                        reason=R.GUARD_EVIDENCE_MISSING,
                        site=condition.location,
                        position=position,
                        missing_lines=header,
                    )
                )
            if transition in absent:
                facts.append(
                    dt.GuardGap(
                        reason=R.MISSING_BRANCH_TRANSITION,
                        site=condition.location,
                        position=position,
                        missing_lines=(transition,),
                    )
                )
            missing.append(f"{_position(index, len(chain))} guard lines {absent}")
    if missing:
        return replace(
            judgment,
            reason="Missing evidence for " + ", ".join(missing) + ".",
            diagnostics=tuple(facts),
        )
    ids = tuple(
        e.evidence_id
        for e in citations
        if any(
            e.location.start_line <= line <= e.location.end_line for line in required
        )
    )
    return replace(
        judgment,
        decision=Decision.SUPPORTED,
        reason="Enclosing lexical guards verified.",
        supporting_ids=ids,
    )
