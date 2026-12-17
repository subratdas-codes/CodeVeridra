"""Trace claim-local citations to exact text in a supplied repository snapshot."""

import ast
import tokenize
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from io import StringIO
from unicodedata import normalize
from uuid import UUID

from src.eere import diagnostic_types as dt
from src.eere.diagnostic_types import DiagnosticReason as R
from src.schemas.code import CodeSymbol, SymbolKind
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import GeneratedAnswer, UserQuery, validate_answer
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    RelationKind,
    Resolution,
    validate_node,
    validate_relationship,
)
from src.schemas.recovery import EvidenceObligation, ObligationKind, validate_obligation
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    read_source_span,
    validate_location,
)


@dataclass(frozen=True)
class CitedSpan:
    evidence: SourceEvidence
    file: SourceFile
    text: str


@dataclass(frozen=True)
class ClaimProvenance:
    query_id: UUID
    revision: CommitRef
    answer_id: UUID
    claim_index: int
    claim_text: str
    citations: tuple[CitedSpan, ...]


def trace_claim_provenance(
    query: UserQuery,
    answer: GeneratedAnswer,
    *,
    obligations: Iterable[EvidenceObligation],
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    previous_answer: GeneratedAnswer | None = None,
) -> list[ClaimProvenance]:
    """Return one trace per claim, in zero-based order. Invalid handoffs raise ValueError.

    Obligations are checked against the query independently of the answer's citations.
    Citation readability establishes provenance only. Semantic review is a later step.
    """
    for obligation in obligations:
        validate_obligation(obligation, query, files=files)
    validate_answer(
        answer,
        query,
        evidence=evidence,
        files=files,
        source_texts=source_texts,
        previous_answer=previous_answer,
    )

    spans: dict[SourceID, CitedSpan] = {}
    traces = []
    for index, claim in enumerate(answer.claims):
        citations = []
        for evidence_id in claim.evidence_ids:
            if evidence_id not in spans:
                record = evidence[evidence_id]
                source = files[record.location.file_id]
                # A model_copy(update=...) can bypass the original identity checks.
                SourceEvidence.model_validate(record.model_dump())
                SourceFile.model_validate(source.model_dump())
                text = read_source_span(
                    record.location,
                    query.revision,
                    files=files,
                    source_texts=source_texts,
                )
                spans[evidence_id] = CitedSpan(record, source, text)
            citations.append(spans[evidence_id])
        traces.append(
            ClaimProvenance(
                query.query_id,
                query.revision,
                answer.answer_id,
                index,
                claim.text,
                tuple(citations),
            )
        )
    return traces


@dataclass(frozen=True)
class Proposition:
    """Reviewed interpretation of one claim fragment. The selector describes source spelling."""

    answer_id: UUID
    claim_index: int
    obligation_id: UUID
    fragment: str
    owner_id: SourceID
    site: SourceLocation
    claimed_symbol_id: SourceID
    claimed_qualified_name: str
    call_spelling: str | None = None


class Decision(StrEnum):
    INSUFFICIENT = "insufficient"
    AMBIGUOUS = "ambiguous"
    MISMATCH = "target_mismatch"
    SUPPORTED = "supported"


@dataclass(frozen=True)
class Binding:
    owner_id: SourceID
    site: SourceLocation
    spelling: str
    resolution: Resolution
    target_id: SourceID | None
    candidate_ids: tuple[SourceID, ...]


@dataclass(frozen=True)
class PropositionJudgment:
    answer_id: UUID
    claim_index: int
    obligation_id: UUID
    associations: tuple[Proposition, ...]
    decision: Decision
    reason: str
    supporting_ids: tuple[SourceID, ...] = ()
    # Ordered graph alternatives, including identical same-line occurrences.
    occurrences: tuple[Binding, ...] = ()
    diagnostics: tuple[dt.DiagnosticFact, ...] = field(
        default=(), compare=False, kw_only=True
    )
    scope: dt.Scope | None = field(default=None, compare=False, kw_only=True)


@dataclass(frozen=True)
class _Declaration:
    name: str
    kind: SymbolKind
    start: int
    end: int
    name_on_first_line: bool

    def matches(self, symbol: CodeSymbol) -> bool:
        return (self.name, self.kind, self.start, self.end) == (
            symbol.qualified_name,
            symbol.kind,
            symbol.location.start_line,
            symbol.location.end_line,
        )


def _name_on_first_line(
    line: str, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
) -> bool:
    """Confirm the original physical header spells the AST's identifier."""
    if isinstance(node, ast.AsyncFunctionDef):
        keywords = ("async", "def")
    else:
        keywords = ("class",) if isinstance(node, ast.ClassDef) else ("def",)
    header = line.lstrip(" \t\f")
    tokens = tokenize.generate_tokens(StringIO(header).readline)
    end = 0
    for keyword in keywords:
        token = next(tokens, None)
        if token is None or token.type != tokenize.NAME or token.string != keyword:
            return False
        end = token.end[1]

    # Python 3.11's tokenize can split a valid Unicode identifier at a
    # combining mark. Take the complete spelling from the original line.
    tail = header[end:].lstrip(" \t\f")
    stop = next(
        (index for index, char in enumerate(tail) if char in " \t\f([:\\"),
        len(tail),
    )
    spelling = tail[:stop]
    return spelling.isidentifier() and normalize("NFKC", spelling) == node.name


def _syntax(text: str, path: str, *, tree=None):
    """Index lexical bodies only. Defaults, decorators and implicit scopes need separate rules."""
    declarations = {}
    calls = {}
    try:
        if tree is None:
            tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as exc:
        raise _SyntaxUnavailable(str(exc)) from exc
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    def visit(node, owner):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{owner.name}.{node.name}" if owner else node.name
            if isinstance(node, ast.ClassDef):
                kind = SymbolKind.CLASS
            elif owner and owner.kind == SymbolKind.CLASS:
                kind = SymbolKind.METHOD
            else:
                kind = SymbolKind.FUNCTION
            declaration = _Declaration(
                name,
                kind,
                node.lineno,
                node.end_lineno,
                _name_on_first_line(lines[node.lineno - 1], node),
            )
            declarations[node.lineno] = (owner, declaration)
            for child in node.body:
                visit(child, declaration)
            return
        if isinstance(
            node,
            (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
        ):
            return
        if isinstance(node, ast.Call):
            key = (node.lineno, node.end_lineno)
            calls.setdefault(key, []).append((owner, ast.unparse(node.func)))
        for child in ast.iter_child_nodes(node):
            visit(child, owner)

    visit(tree, None)
    return declarations, calls


def _owner_matches(owner, owner_id, file_id, symbols):
    if owner is None:
        return owner_id == file_id
    symbol = symbols.get(owner_id)
    return (
        symbol is not None
        and symbol.location.file_id == file_id
        and owner.matches(symbol)
    )


def _occurrence_gap(reason, site, spellings, edges):
    return dt.OccurrenceGap(
        reason=reason,
        site=site,
        source_spellings=tuple(spellings),
        graph_candidates=tuple(
            dt.OccurrenceCandidate(
                site=edge.site,
                spelling=edge.target_text,
                resolution=edge.resolution,
                target_id=edge.target_id,
                candidate_ids=tuple(edge.candidate_ids),
            )
            for edge in edges
        ),
    )


def _open_binding(edge):
    return dt.OpenBinding(
        site=edge.site,
        resolution=edge.resolution,
        candidate_ids=tuple(edge.candidate_ids),
    )


def _target_difference(prop, observed_id, observed_name, observed_site):
    return dt.TargetMismatch(
        site=prop.site,
        asserted_id=prop.claimed_symbol_id,
        asserted_name=prop.claimed_qualified_name,
        observed_id=observed_id,
        observed_name=observed_name,
        observed_site=observed_site,
    )


def _definition(judgment, prop, edges, declarations, symbols, supporting_ids):
    entry = declarations.get(prop.site.start_line)
    if entry is None:
        return replace(
            judgment,
            reason="Cited site has no Python declaration header.",
            diagnostics=(
                dt.SourceGap(
                    reason=R.MISSING_DEFINITION,
                    site=prop.site,
                    construct_kind="declaration_header",
                ),
            ),
        )
    owner, declaration = entry
    if not declaration.name_on_first_line:
        return replace(
            judgment,
            reason="Declaration name is outside the supported single-line header prefix.",
            diagnostics=(
                dt.SourceGap(
                    reason=R.UNSUPPORTED_SYNTAX,
                    site=prop.site,
                    construct_kind="continued_header",
                ),
            ),
        )
    if not _owner_matches(owner, prop.owner_id, prop.site.file_id, symbols):
        return replace(
            judgment,
            reason="Declaration has a different lexical owner.",
            diagnostics=(
                dt.SourceGap(
                    reason=R.GRAPH_SOURCE_DISAGREEMENT,
                    site=prop.site,
                    construct_kind="declaration_owner",
                ),
            ),
        )
    symbol = symbols[prop.claimed_symbol_id]
    same_definition = (
        symbol.location.file_id == prop.site.file_id and declaration.matches(symbol)
    )
    if not same_definition or declaration.name != prop.claimed_qualified_name:
        return replace(
            judgment,
            decision=Decision.MISMATCH,
            reason="Cited declaration differs from the claimed symbol.",
            diagnostics=(
                _target_difference(
                    prop,
                    symbol.symbol_id if same_definition else None,
                    declaration.name,
                    SourceLocation(
                        file_id=prop.site.file_id,
                        start_line=declaration.start,
                        end_line=declaration.end,
                    ),
                ),
            ),
        )
    if len(edges) != 1:
        return replace(
            judgment,
            decision=Decision.AMBIGUOUS if edges else Decision.INSUFFICIENT,
            reason="Expected one defines relationship at the declaration.",
            diagnostics=(
                _occurrence_gap(
                    R.AMBIGUOUS_OCCURRENCE, prop.site, (declaration.name,), edges
                )
                if edges
                else dt.SourceGap(
                    reason=R.MISSING_DEFINES_EDGE,
                    site=prop.site,
                    construct_kind="defines",
                ),
            ),
        )
    edge = edges[0]
    if edge.resolution != Resolution.RESOLVED:
        return replace(
            judgment,
            reason="Definition binding is open.",
            diagnostics=(_open_binding(edge),),
        )
    if edge.target_id != symbol.symbol_id:
        return replace(
            judgment,
            decision=Decision.MISMATCH,
            reason="Defines edge identifies another symbol.",
            diagnostics=(
                _target_difference(
                    prop,
                    edge.target_id,
                    symbols[edge.target_id].qualified_name,
                    symbols[edge.target_id].location,
                ),
            ),
        )
    return replace(
        judgment,
        decision=Decision.SUPPORTED,
        reason="Cited declaration, owner and defines edge agree.",
        supporting_ids=supporting_ids,
    )


def _call(judgment, prop, edges, calls, symbols, supporting_ids, syntax_for):
    # Select by source site, owner and independent expression spelling before examining target IDs.
    spellings = [
        spelling
        for owner, spelling in calls.get((prop.site.start_line, prop.site.end_line), ())
        if _owner_matches(owner, prop.owner_id, prop.site.file_id, symbols)
        and (prop.call_spelling is None or spelling == prop.call_spelling)
    ]
    if len(spellings) > 1 or len(edges) > 1:
        return replace(
            judgment,
            decision=Decision.AMBIGUOUS,
            reason="Line-level evidence cannot isolate one call occurrence.",
            diagnostics=(
                _occurrence_gap(R.AMBIGUOUS_OCCURRENCE, prop.site, spellings, edges),
            ),
        )
    if not spellings or not edges or spellings[0] != edges[0].target_text:
        return replace(
            judgment,
            reason="Cited call and graph occurrence do not uniquely agree.",
            diagnostics=(
                _occurrence_gap(
                    R.GRAPH_SOURCE_DISAGREEMENT, prop.site, spellings, edges
                ),
            ),
        )
    edge = edges[0]
    if edge.resolution != Resolution.RESOLVED:
        decision = (
            Decision.AMBIGUOUS
            if edge.resolution == Resolution.UNCERTAIN
            else Decision.INSUFFICIENT
        )
        return replace(
            judgment,
            decision=decision,
            reason=f"Call binding is {edge.resolution.value}.",
            diagnostics=(_open_binding(edge),),
        )
    symbol = symbols[edge.target_id]
    declarations, _ = syntax_for(symbol.location)
    entry = declarations.get(symbol.location.start_line)
    if entry is None or not entry[1].matches(symbol):
        return replace(
            judgment,
            reason="Resolved symbol declaration cannot be corroborated.",
            diagnostics=(
                dt.SourceGap(
                    reason=R.MISSING_DEFINITION,
                    site=symbol.location,
                    construct_kind="resolved_target",
                ),
            ),
        )
    if (
        symbol.symbol_id != prop.claimed_symbol_id
        or symbol.qualified_name != prop.claimed_qualified_name
    ):
        return replace(
            judgment,
            decision=Decision.MISMATCH,
            reason="Resolved call target differs from the claimed symbol.",
            diagnostics=(
                _target_difference(
                    prop, symbol.symbol_id, symbol.qualified_name, symbol.location
                ),
            ),
        )
    return replace(
        judgment,
        decision=Decision.SUPPORTED,
        reason="Cited call, lexical caller and resolved graph target agree.",
        supporting_ids=supporting_ids,
    )


def _validate_graph(revision, relationships, nodes, symbols, files):
    for key, source in files.items():
        SourceFile.model_validate(source.model_dump())
        if key != source.file_id:
            raise ValueError("misindexed source file")
    for key, symbol in symbols.items():
        CodeSymbol.model_validate(symbol.model_dump())
        if key != symbol.symbol_id or key not in nodes or nodes[key].kind != "symbol":
            raise ValueError("missing or misindexed symbol node")
    for key, node in nodes.items():
        if key != node.node_id:
            raise ValueError("misindexed graph node")
        if validate_node(node, files=files, symbols=symbols).revision != revision:
            raise ValueError("graph belongs to another repository snapshot")
    for edge in relationships:
        validate_relationship(edge, nodes=nodes, symbols=symbols, files=files)


def _validate_trace_identity(query, trace):
    if trace.query_id != query.query_id or trace.revision != query.revision:
        raise ValueError("claim trace belongs to another query or revision")


def _validate_citations(query, trace, files, source_texts):
    for span in trace.citations:
        SourceEvidence.model_validate(span.evidence.model_dump())
        loc = span.evidence.location
        if (
            files.get(loc.file_id) != span.file
            or read_source_span(
                loc, query.revision, files=files, source_texts=source_texts
            )
            != span.text
        ):
            raise ValueError("claim citation differs from the supplied snapshot")


def _validate_association(prop, trace, obligation, query, files):
    if (prop.answer_id, prop.claim_index, prop.obligation_id) != (
        trace.answer_id,
        trace.claim_index,
        obligation.obligation_id,
    ):
        raise ValueError("association belongs to another claim or obligation")
    if not prop.fragment.strip() or prop.fragment not in trace.claim_text:
        raise ValueError("associated fragment is absent from the claim")
    source = files.get(prop.site.file_id)
    if source is None or source.revision != query.revision:
        raise ValueError("association site outside query snapshot")
    validate_location(SourceLocation.model_validate(prop.site.model_dump()), source)


def verify_proposition(
    query: UserQuery,
    obligation: EvidenceObligation,
    trace: ClaimProvenance,
    *,
    associations: Sequence[Proposition],
    relationships: Sequence[GraphRelationship],
    nodes: Mapping[SourceID, GraphNode],
    symbols: Mapping[SourceID, CodeSymbol],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> PropositionJudgment:
    """Review one definition or call assertion against a query-scoped graph and K2.1 trace."""
    validate_obligation(obligation, query, files=files)
    _validate_trace_identity(query, trace)
    relations = {
        ObligationKind.SOURCE_DEFINITION: RelationKind.DEFINES,
        ObligationKind.CALL_TARGET: RelationKind.CALLS,
    }
    if obligation.kind not in relations:
        raise ValueError("expected a definition or call-target obligation")
    _validate_graph(query.revision, relationships, nodes, symbols, files)
    _validate_citations(query, trace, files, source_texts)
    for prop in associations:
        if prop.owner_id not in nodes or prop.claimed_symbol_id not in symbols:
            raise ValueError("association references an unknown owner or symbol")
        _validate_association(prop, trace, obligation, query, files)
    judgment = PropositionJudgment(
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
    prop = associations[0]
    site = prop.site
    relation = relations[obligation.kind]
    end = site.start_line if relation == RelationKind.DEFINES else site.end_line
    supporting_ids = tuple(
        span.evidence.evidence_id
        for span in trace.citations
        if span.file.file_id == site.file_id
        and span.evidence.location.start_line <= site.start_line
        and span.evidence.location.end_line >= end
    )
    if not supporting_ids:
        required = SourceLocation(
            file_id=site.file_id, start_line=site.start_line, end_line=end
        )
        code = R.MISSING_CITATION
        if trace.citations:
            overlaps = any(
                span.file.file_id == site.file_id
                and span.evidence.location.start_line <= end
                and span.evidence.location.end_line >= site.start_line
                for span in trace.citations
            )
            code = R.INSUFFICIENT_SPAN if overlaps else R.IRRELEVANT_CITATION
        return replace(
            judgment,
            reason="Claim lacks a citation covering the associated site.",
            diagnostics=(
                dt.CitationGap(
                    reason=code,
                    site=site,
                    required=required,
                    evidence_ids=tuple(
                        span.evidence.evidence_id for span in trace.citations
                    ),
                ),
            ),
        )
    edges = tuple(
        edge
        for edge in relationships
        if edge.kind == relation
        and edge.source_id == prop.owner_id
        and edge.site.file_id == site.file_id
        and edge.site.start_line == site.start_line
        and (
            relation == RelationKind.DEFINES
            or (
                edge.site.end_line == end
                and (
                    prop.call_spelling is None or prop.call_spelling == edge.target_text
                )
            )
        )
    )
    judgment = replace(
        judgment,
        occurrences=tuple(
            Binding(
                e.source_id,
                e.site,
                e.target_text,
                e.resolution,
                e.target_id,
                tuple(e.candidate_ids),
            )
            for e in edges
        ),
    )
    cache = {}

    inspected_site = site

    def syntax_for(location):
        nonlocal inspected_site
        inspected_site = location
        file_id = location.file_id
        if file_id not in cache:
            source = files[file_id]
            if not source.path.endswith(".py"):
                raise _LanguageUnavailable(
                    "Unsupported source language for Python syntax review."
                )
            text = source_texts.get(file_id)
            if text is None:
                raise _TextUnavailable("Source text unavailable for syntax review.")
            if source.line_count:
                full = SourceLocation(
                    file_id=file_id, start_line=1, end_line=source.line_count
                )
                text = read_source_span(
                    full, query.revision, files=files, source_texts=source_texts
                )
            cache[file_id] = _syntax(text, source.path)
        return cache[file_id]

    try:
        declarations, calls = syntax_for(site)
        if relation == RelationKind.DEFINES:
            return _definition(
                judgment, prop, edges, declarations, symbols, supporting_ids
            )
        return _call(judgment, prop, edges, calls, symbols, supporting_ids, syntax_for)
    except (_SyntaxUnavailable, RecursionError) as exc:
        return replace(
            judgment,
            reason=f"Cannot inspect source syntax: {exc}",
            diagnostics=(
                dt.SourceGap(
                    reason=getattr(exc, "code", R.UNSUPPORTED_SYNTAX),
                    site=inspected_site,
                    construct_kind=str(exc) or "python",
                ),
            ),
        )


class _SyntaxUnavailable(Exception):
    """Review lacks parseable Python context."""


class _LanguageUnavailable(_SyntaxUnavailable):
    code = R.UNSUPPORTED_LANGUAGE


class _TextUnavailable(_SyntaxUnavailable):
    code = R.SOURCE_TEXT_MISSING
