"""Compose K1–K2.3 for one answer version and human-reviewed proposition inventory.

All-reviewed-supported applies only to supplied associations. Their correctness and
completeness require independent review. A supplied batch declares its provenance.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from uuid import UUID

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from src.eere.guards import GuardJudgment, GuardProposition, verify_guard
from src.eere.obligations import generate_obligations
from src.eere.verification import (
    ClaimProvenance,
    Decision,
    Proposition,
    PropositionJudgment,
    _validate_graph,
    trace_claim_provenance,
    verify_proposition,
)
from src.schemas.code import CodeSymbol
from src.schemas.evidence import SourceEvidence, validate_evidence
from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.graph import GraphNode, GraphRelationship
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceFile, SourceID


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class ObligationBatch(_Record):
    query_id: UUID
    revision: CommitRef
    obligations: tuple[EvidenceObligation, ...]


class RowKey(_Record):
    """Local to the report's query, revision and answer version."""

    claim_index: NonNegativeInt
    ordinal: NonNegativeInt
    obligation_id: UUID


class Link(_Record):
    obligation_id: UUID
    candidates: tuple[Proposition | GuardProposition, ...] = ()
    # A named group within one slot means that its obligation assignments compete.
    alternative_group: NonNegativeInt | None = None
    incompatible_with: tuple[RowKey, ...] = ()


class ReviewedSlot(_Record):
    query_id: UUID
    revision: CommitRef
    answer_id: UUID
    claim_index: NonNegativeInt
    ordinal: NonNegativeInt
    start: NonNegativeInt
    end: NonNegativeInt
    fragment: str
    links: tuple[Link, ...] = ()


class ReviewState(StrEnum):
    CONFLICT = "conflict"
    AMBIGUOUS = "ambiguous"
    PARTIAL = "partial"
    OPEN = "open"
    SUPPORTED = "all_reviewed_supported"
    UNASSOCIATED = "unassociated"
    OMITTED = "omitted"
    EMPTY = "no_obligations_assessed"


@dataclass(frozen=True)
class ReviewRow:
    key: RowKey
    leaf: PropositionJudgment | GuardJudgment
    alternative_group: int | None

    @property
    def supported(self):
        return (
            self.alternative_group is None and self.leaf.decision == Decision.SUPPORTED
        )


@dataclass(frozen=True)
class Conflict:
    first: RowKey
    second: RowKey
    reason: str


@dataclass(frozen=True)
class Summary:
    state: ReviewState
    rows: tuple[ReviewRow, ...]
    supporting_ids: tuple[SourceID, ...]


@dataclass(frozen=True)
class ClaimReview:
    trace: ClaimProvenance
    slots: tuple[ReviewedSlot, ...]
    summary: Summary

    @property
    def uncited(self):
        return not self.trace.citations

    @property
    def unassociated(self):
        return not any(row.leaf.associations for row in self.summary.rows)


@dataclass(frozen=True)
class ObligationReview:
    obligation: EvidenceObligation
    summary: Summary


@dataclass(frozen=True)
class AnswerReview:
    query_id: UUID
    revision: CommitRef
    answer_id: UUID
    previous_answer_id: UUID | None
    inventory_origin: str
    claims: tuple[ClaimReview, ...]
    obligations: tuple[ObligationReview, ...]
    conflicts: tuple[Conflict, ...]
    summary: Summary


def _inventory(query, answer, obligations, files):
    if obligations is None:
        return "generated", generate_obligations(query, files=files, draft=answer)
    if isinstance(obligations, ObligationBatch):
        obligations = ObligationBatch.model_validate(obligations.model_dump())
        if (obligations.query_id, obligations.revision) != (
            query.query_id,
            query.revision,
        ):
            raise ValueError("obligation batch belongs to another query or revision")
        return "supplied", obligations.obligations
    if not isinstance(obligations, Sequence) or isinstance(
        obligations, (str, bytes, bytearray)
    ):
        raise TypeError("expected an obligation batch or an explicit empty sequence")
    if obligations:
        raise ValueError(
            "nonempty external obligations require a pinned ObligationBatch"
        )
    return "explicit_empty", ()


def _route(slot, link, obligation, trace, query, graph):
    symbolic = obligation.kind in (
        ObligationKind.SOURCE_DEFINITION,
        ObligationKind.CALL_TARGET,
    )
    candidate_type = Proposition if symbolic else GuardProposition
    for candidate in link.candidates:
        if (
            not isinstance(candidate, candidate_type)
            or candidate.fragment != slot.fragment
        ):
            raise ValueError(
                "candidate type or fragment differs from the reviewed link"
            )
    verifier = verify_proposition if symbolic else verify_guard
    leaf = verifier(query, obligation, trace, associations=link.candidates, **graph)
    key = RowKey(
        claim_index=slot.claim_index,
        ordinal=slot.ordinal,
        obligation_id=link.obligation_id,
    )
    return ReviewRow(key, leaf, link.alternative_group)


def _ordered_slots(propositions, query, answer, traces, ranks):
    indexed = {}
    for supplied in propositions:
        if not isinstance(supplied, ReviewedSlot):
            raise TypeError("expected a human-reviewed proposition slot")
        # Snapshot and validate nested records, including dataclass candidates and
        # objects created through model_copy. JSON mirrors the shared handoff.
        slot = ReviewedSlot.model_validate_json(
            supplied.model_dump_json(warnings="error")
        )
        if (slot.query_id, slot.revision, slot.answer_id) != (
            query.query_id,
            query.revision,
            answer.answer_id,
        ):
            raise ValueError(
                "slot belongs to another query, revision or answer version"
            )
        key = (slot.claim_index, slot.ordinal)
        if key in indexed or slot.claim_index >= len(traces):
            raise ValueError("duplicate proposition identity or invalid claim index")
        text = traces[slot.claim_index].claim_text
        if not (
            slot.start < slot.end <= len(text)
            and slot.fragment.strip()
            and text[slot.start : slot.end] == slot.fragment
        ):
            raise ValueError("invalid reviewed fragment range")
        indexed[key] = slot.model_copy(update={"links": _ordered_links(slot, ranks)})
    return tuple(indexed[key] for key in sorted(indexed))


def _ordered_links(slot, ranks):
    ids = [link.obligation_id for link in slot.links]
    if len(ids) != len(set(ids)) or any(oid not in ranks for oid in ids):
        raise ValueError("duplicate or unknown obligation link")
    groups = Counter(
        link.alternative_group
        for link in slot.links
        if link.alternative_group is not None
    )
    if 1 in groups.values():
        raise ValueError("a competing obligation group requires multiple links")
    return tuple(sorted(slot.links, key=lambda link: ranks[link.obligation_id]))


def _conflicts(rows, declarations, obligations):
    """Cross-row incompatibilities. Ambiguous occurrences cannot establish identity."""
    order = {row.key: i for i, row in enumerate(rows)}
    pairs = {}
    for key, references in declarations.items():
        for other in references:
            if other == key or other not in order:
                raise ValueError("invalid reviewed conflict reference")
            pair = tuple(sorted((key, other), key=order.__getitem__))
            pairs[pair] = "Explicitly reviewed incompatibility."
    by_call = defaultdict(list)
    for row in rows:
        if (
            obligations[row.key.obligation_id].kind == ObligationKind.CALL_TARGET
            and row.alternative_group is None
            and row.leaf.decision in (Decision.SUPPORTED, Decision.MISMATCH)
        ):
            # These K2.2 outcomes follow unique occurrence and resolved-target checks.
            (binding,) = row.leaf.occurrences
            by_call[(row.key.obligation_id, binding)].append(row)
    for group in by_call.values():
        for left, right in combinations(group, 2):
            if (
                left.leaf.associations[0].claimed_symbol_id
                != right.leaf.associations[0].claimed_symbol_id
            ):
                pairs.setdefault(
                    (left.key, right.key),
                    "Different asserted targets for one resolved call occurrence.",
                )
    return tuple(
        Conflict(a, b, pairs[a, b])
        for a, b in sorted(pairs, key=lambda p: (order[p[0]], order[p[1]]))
    )


def _summary(rows, conflicts, *, gaps=False, empty=ReviewState.OPEN):
    rows = tuple(rows)
    supported = [row for row in rows if row.supported]
    ids = tuple(
        dict.fromkeys(eid for row in supported for eid in row.leaf.supporting_ids)
    )
    if not rows:
        state = empty
    elif any(row.key in conflicts for row in rows):
        state = ReviewState.CONFLICT
    elif any(
        row.alternative_group is not None or row.leaf.decision == Decision.AMBIGUOUS
        for row in rows
    ):
        state = ReviewState.AMBIGUOUS
    elif len(supported) == len(rows) and not gaps:
        state = ReviewState.SUPPORTED
    elif supported:
        state = ReviewState.PARTIAL
    else:
        state = ReviewState.OPEN
    return Summary(state, rows, ids)


def review_answer(
    query: UserQuery,
    answer: GeneratedAnswer,
    *,
    obligations: ObligationBatch | Sequence[EvidenceObligation] | None = None,
    propositions: Iterable[ReviewedSlot],
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    nodes: Mapping[SourceID, GraphNode],
    symbols: Mapping[SourceID, CodeSymbol],
    relationships: Sequence[GraphRelationship],
    previous_answer: GeneratedAnswer | None = None,
) -> AnswerReview:
    """Review one pinned, versioned inventory; character ranges are zero-based, half-open."""
    query = UserQuery.model_validate(query.model_dump())
    answer = GeneratedAnswer.model_validate(answer)
    if previous_answer is not None:
        previous_answer = GeneratedAnswer.model_validate(previous_answer)
    origin, records = _inventory(query, answer, obligations, files)
    indexed = {item.obligation_id: item for item in records}
    if len(indexed) != len(records):
        raise ValueError("duplicate obligation identity")
    ranks = {oid: i for i, oid in enumerate(indexed)}
    edges = tuple(relationships)
    for node in nodes.values():
        GraphNode.model_validate(node.model_dump())
    _validate_graph(query.revision, edges, nodes, symbols, files)
    if (
        any(f.revision != query.revision for f in files.values())
        or source_texts.keys() - files.keys()
    ):
        raise ValueError("source maps outside pinned file inventory")
    graph = {
        "relationships": edges,
        "nodes": nodes,
        "symbols": symbols,
        "files": files,
        "source_texts": source_texts,
    }
    traces = trace_claim_provenance(
        query,
        answer,
        obligations=indexed.values(),
        evidence=evidence,
        files=files,
        source_texts=source_texts,
        previous_answer=previous_answer,
    )
    cited = {span.evidence.evidence_id for trace in traces for span in trace.citations}
    for eid, record in evidence.items():
        if eid != record.evidence_id:
            raise ValueError("misindexed evidence")
        if eid not in cited:
            SourceEvidence.model_validate(record.model_dump())
            validate_evidence(
                record, query.revision, files=files, source_texts=source_texts
            )

    slots = _ordered_slots(propositions, query, answer, traces, ranks)
    slots_by_claim = defaultdict(list)
    by_claim = defaultdict(list)
    by_obligation = defaultdict(list)
    rows = []
    declared = {}
    for slot in slots:
        slots_by_claim[slot.claim_index].append(slot)
        for link in slot.links:
            obligation = indexed[link.obligation_id]
            row = _route(slot, link, obligation, traces[slot.claim_index], query, graph)
            rows.append(row)
            by_claim[slot.claim_index].append(row)
            by_obligation[link.obligation_id].append(row)
            declared[row.key] = link.incompatible_with

    conflicts = _conflicts(rows, declared, indexed)
    affected = {
        key for conflict in conflicts for key in (conflict.first, conflict.second)
    }
    claims = []
    for trace in traces:
        members = tuple(slots_by_claim[trace.claim_index])
        summary = _summary(
            by_claim[trace.claim_index],
            affected,
            gaps=any(not s.links for s in members),
            empty=ReviewState.UNASSOCIATED,
        )
        claims.append(ClaimReview(trace, members, summary))
    requirements = tuple(
        ObligationReview(
            item, _summary(by_obligation[oid], affected, empty=ReviewState.OMITTED)
        )
        for oid, item in indexed.items()
    )
    gaps = (
        any(not s.links for s in slots)
        or any(c.unassociated for c in claims)
        or any(not req.summary.rows for req in requirements)
    )
    summary = _summary(
        rows,
        affected,
        gaps=gaps,
        empty=ReviewState.OPEN if indexed else ReviewState.EMPTY,
    )
    return AnswerReview(
        query.query_id,
        query.revision,
        answer.answer_id,
        previous_answer.answer_id if previous_answer else None,
        origin,
        tuple(claims),
        requirements,
        conflicts,
        summary,
    )
