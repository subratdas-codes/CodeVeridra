"""Independent K2 binding. Trusted orchestration retains the issued registrar.

Request code receives a separate reader. DTOs record provenance, and cannot
grant registration authority. This boundary assumes trusted code and process
administration, including independent reviewers and replay infrastructure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from io import StringIO
from os import getpid
from re import fullmatch
from threading import RLock
from time import monotonic_ns
from typing import Literal
from unicodedata import normalize
from uuid import UUID
from weakref import ReferenceType, WeakKeyDictionary, ref

from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    ReplayedGraphEvidenceV2,
    lookup_occurrence_v2,
)
from src.knowledge_graph.consumer_contract import (
    ASTNodeV1,
    ByteSpanV1,
    ConditionIdentity,
    GraphEvidenceV1,
    GuardEvidenceV1,
    LocationV1,
    RelationshipIdentity,
    RevisionV1,
    SourceFragmentV1,
    TransitionEvidenceV1,
    validate_relationship_identity_v1,
)
from src.schemas.code import BranchKind
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import GeneratedAnswer, UserQuery, validate_answer
from src.schemas.graph import RelationKind
from src.schemas.recovery import EvidenceObligation, ObligationKind, validate_obligation
from src.schemas.repository import SourceID, read_source_span


def _exact(value, expected: type) -> None:
    if type(value) is not expected:
        raise TypeError(f"Expected exact {expected.__name__}")


def _text(value: str) -> None:
    _exact(value, str)
    if not value.strip():
        raise ValueError("Expected nonempty text")


def _id(value: SourceID) -> None:
    _exact(value, str)
    if not fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Invalid source ID")


def _items(values: tuple, item_type: type) -> None:
    _exact(values, tuple)
    for value in values:
        _exact(value, item_type)


def _call_identity(identity: RelationshipIdentity) -> None:
    validate_relationship_identity_v1(identity)
    if identity[0] is not RelationKind.CALLS:
        raise ValueError("Expected native CALLS identity")


@dataclass(frozen=True, slots=True)
class ClaimBindingV2:
    query_id: UUID
    revision: RevisionV1
    answer_id: UUID
    claim_index: int
    claim_start: int
    claim_end: int
    fragment: str
    obligation_id: UUID

    def __post_init__(self) -> None:
        for value in (self.query_id, self.answer_id, self.obligation_id):
            _exact(value, UUID)
        _exact(self.revision, RevisionV1)
        for value in (self.claim_index, self.claim_start, self.claim_end):
            _exact(value, int)
        _exact(self.fragment, str)
        if (
            self.claim_index < 0
            or not 0 <= self.claim_start < self.claim_end
            or len(self.fragment) != self.claim_end - self.claim_start
        ):
            raise ValueError("Invalid claim index or half-open character range")


@dataclass(frozen=True, slots=True)
class OccurrenceAssertionV2:
    identity: RelationshipIdentity
    call_span: ByteSpanV1
    expected_lexical_owner_id: SourceID | None
    expected_body_owner_id: SourceID | None
    expected_definition_field: str | None
    expected_execution_context: str
    expected_callee_ast: ASTNodeV1

    def __post_init__(self) -> None:
        _call_identity(self.identity)
        _exact(self.call_span, ByteSpanV1)
        _exact(self.expected_callee_ast, ASTNodeV1)
        if self.call_span.file_id != self.identity[1]:
            raise ValueError("Occurrence and call span belong to different files")
        for owner in (self.expected_lexical_owner_id, self.expected_body_owner_id):
            if owner is not None:
                _id(owner)
        if self.expected_definition_field is not None:
            _text(self.expected_definition_field)
        _text(self.expected_execution_context)


@dataclass(frozen=True, slots=True)
class PropositionV2:
    claim: ClaimBindingV2
    occurrence: OccurrenceAssertionV2
    expected_target_id: SourceID
    expected_qualified_name: str

    def __post_init__(self) -> None:
        _exact(self.claim, ClaimBindingV2)
        _exact(self.occurrence, OccurrenceAssertionV2)
        _id(self.expected_target_id)
        _text(self.expected_qualified_name)


@dataclass(frozen=True, slots=True)
class TransitionAssertionV2:
    from_condition: ConditionIdentity
    keyword: Literal["elif", "else"]
    next_condition: ConditionIdentity | None
    header: SourceFragmentV1

    def __post_init__(self) -> None:
        self._as_evidence()

    def _as_evidence(self) -> TransitionEvidenceV1:
        _exact(self.header, SourceFragmentV1)
        return TransitionEvidenceV1(
            self.from_condition, self.keyword, self.next_condition, self.header
        )


@dataclass(frozen=True, slots=True)
class GuardAssertionV2:
    condition: ConditionIdentity
    expected_test_ast: ASTNodeV1
    branch: BranchKind
    transitions: tuple[TransitionAssertionV2, ...]

    def __post_init__(self) -> None:
        _exact(self.expected_test_ast, ASTNodeV1)
        _items(self.transitions, TransitionAssertionV2)
        if len(self.transitions) > 1:
            raise ValueError("A V1 guard has at most one transition")
        transition = self.transitions[0]._as_evidence() if self.transitions else None
        GuardEvidenceV1(self.condition, self.branch, transition)


@dataclass(frozen=True, slots=True)
class GuardPropositionV2:
    claim: ClaimBindingV2
    occurrence: OccurrenceAssertionV2
    expected_guards: tuple[GuardAssertionV2, ...]

    def __post_init__(self) -> None:
        _exact(self.claim, ClaimBindingV2)
        _exact(self.occurrence, OccurrenceAssertionV2)
        _items(self.expected_guards, GuardAssertionV2)
        if any(
            guard.condition[0] != self.occurrence.identity[1]
            for guard in self.expected_guards
        ):
            raise ValueError("Guard assertion crosses occurrence files")


AssertionV2 = PropositionV2 | GuardPropositionV2
JudgmentKindV2 = Literal["call_target", "branch_condition"]


def _kind(assertion: AssertionV2) -> JudgmentKindV2:
    if type(assertion) is PropositionV2:
        return "call_target"
    _exact(assertion, GuardPropositionV2)
    return "branch_condition"


def _review_fields(
    reviewer: str, policy: str, anchors: tuple[SourceFragmentV1, ...]
) -> None:
    _text(reviewer)
    _text(policy)
    _items(anchors, SourceFragmentV1)
    if not anchors or len(set(anchors)) != len(anchors):
        raise ValueError("Review requires distinct pinned source anchors")


@dataclass(frozen=True, slots=True)
class ReviewedObligationScopeV2:
    query_id: UUID
    revision: RevisionV1
    obligation_id: UUID
    requirement: str
    kind: ObligationKind
    occurrence_id: RelationshipIdentity
    target_id: SourceID | None
    target_qualified_name: str | None
    source_anchors: tuple[SourceFragmentV1, ...]
    reviewer_id: str
    policy_version: str

    def __post_init__(self) -> None:
        _exact(self.query_id, UUID)
        _exact(self.revision, RevisionV1)
        _exact(self.obligation_id, UUID)
        _text(self.requirement)
        _exact(self.kind, ObligationKind)
        _call_identity(self.occurrence_id)
        if self.kind not in (
            ObligationKind.CALL_TARGET,
            ObligationKind.BRANCH_CONDITION,
        ):
            raise ValueError("Unsupported obligation kind for reviewed scope")
        if self.target_id is not None:
            _id(self.target_id)
        if self.target_qualified_name is not None:
            _text(self.target_qualified_name)
        if self.kind is ObligationKind.BRANCH_CONDITION and (
            self.target_id is not None or self.target_qualified_name is not None
        ):
            raise ValueError("Target constraints require a call-target obligation")
        _review_fields(self.reviewer_id, self.policy_version, self.source_anchors)


def _semantic_scope(
    scope: ReviewedObligationScopeV2 | None,
) -> tuple[ObligationKind, RelationshipIdentity, SourceID | None, str | None] | None:
    """Compare reviewed meaning independently of provenance and claim outcomes."""
    if scope is None:
        return None
    name = scope.target_qualified_name
    return (
        scope.kind,
        scope.occurrence_id,
        scope.target_id,
        normalize("NFKC", name) if name is not None else None,
    )


@dataclass(frozen=True, slots=True)
class ReviewedAssertionV2:
    assertion: AssertionV2
    reviewer_id: str
    policy_version: str
    source_anchors: tuple[SourceFragmentV1, ...]

    def __post_init__(self) -> None:
        _kind(self.assertion)
        _review_fields(self.reviewer_id, self.policy_version, self.source_anchors)


class DecisionV2(StrEnum):
    SUPPORTED = "supported"
    INSUFFICIENT = "insufficient"
    AMBIGUOUS = "ambiguous"
    MISMATCH = "mismatch"
    UNSUPPORTED = "unsupported"


class ReasonCodeV2(StrEnum):
    TARGET_CORROBORATED = "target_corroborated"
    GUARDS_CORROBORATED = "guards_corroborated"
    OBLIGATION_BINDING_UNESTABLISHED = "obligation_binding_unestablished"
    BINDING_UNRESOLVED = "binding_unresolved"
    EXECUTION_GUARDS_UNKNOWN = "execution_guards_unknown"
    REQUIRED_CITATION_MISSING = "required_citation_missing"
    BINDING_ALTERNATIVES_UNRESOLVED = "binding_alternatives_unresolved"
    OBLIGATION_SCOPE_MISMATCH = "obligation_scope_mismatch"
    TARGET_MISMATCH = "target_mismatch"
    GUARD_SEQUENCE_MISMATCH = "guard_sequence_mismatch"
    EXECUTION_CONTEXT_UNSUPPORTED = "execution_context_unsupported"


@dataclass(frozen=True, slots=True)
class ObligationBindingV2:
    scope: ReviewedObligationScopeV2 | None
    reason_code: ReasonCodeV2 | None

    @property
    def established(self) -> bool:
        return self.reason_code is None

    def __post_init__(self) -> None:
        if self.scope is None:
            if self.reason_code is not ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED:
                raise ValueError(
                    "Missing reviewed scope requires unestablished outcome"
                )
        else:
            _exact(self.scope, ReviewedObligationScopeV2)
            if (
                self.reason_code is not None
                and self.reason_code is not ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH
            ):
                raise ValueError("Invalid reviewed scope outcome")


@dataclass(frozen=True, slots=True)
class ArtifactBindingV2:
    revision: RevisionV1
    graph_contract: str
    fingerprint_policy: str
    fingerprint: str

    @classmethod
    def from_graph(cls, graph: GraphEvidenceV1) -> ArtifactBindingV2:
        return cls(
            graph.content.revision,
            graph.content.contract,
            graph.fingerprint_policy,
            graph.fingerprint,
        )


@dataclass(frozen=True, slots=True)
class _AnswerSnapshot:
    answer_id: UUID
    query_id: UUID
    claims: tuple[tuple[str, tuple[SourceID, ...]], ...]

    @classmethod
    def capture(cls, answer: GeneratedAnswer) -> _AnswerSnapshot:
        return cls(
            answer.answer_id,
            answer.query_id,
            tuple((row.text, tuple(row.evidence_ids)) for row in answer.claims),
        )


@dataclass(frozen=True, slots=True)
class _Citation:
    evidence_id: SourceID
    location: LocationV1
    text: str


@dataclass(frozen=True, slots=True)
class BoundClaimV2:
    binding: ClaimBindingV2
    artifact: ArtifactBindingV2
    admission: ReferenceType[ReplayedGraphEvidenceV2]
    query_text: str
    answer: _AnswerSnapshot
    previous_answer: _AnswerSnapshot | None
    requirement: str
    obligation_kind: ObligationKind
    obligation_anchor: LocationV1 | None
    citations: tuple[_Citation, ...]

    def __post_init__(self) -> None:
        _exact(self.binding, ClaimBindingV2)
        _exact(self.artifact, ArtifactBindingV2)
        _exact(self.admission, ReferenceType)
        _exact(self.query_text, str)
        _exact(self.answer, _AnswerSnapshot)
        if self.previous_answer is not None:
            _exact(self.previous_answer, _AnswerSnapshot)
        _exact(self.requirement, str)
        _exact(self.obligation_kind, ObligationKind)
        if self.obligation_anchor is not None:
            _exact(self.obligation_anchor, LocationV1)
        _items(self.citations, _Citation)


@dataclass(frozen=True, slots=True)
class BoundAssertionV2:
    claim: BoundClaimV2
    obligation: ObligationBindingV2
    review: ReviewedAssertionV2

    def __post_init__(self) -> None:
        _exact(self.claim, BoundClaimV2)
        _exact(self.obligation, ObligationBindingV2)
        _exact(self.review, ReviewedAssertionV2)
        if self.review.assertion.claim != self.claim.binding:
            raise ValueError("Reviewed assertion differs from bound claim")

    @property
    def assertion(self) -> AssertionV2:
        return self.review.assertion


@dataclass(frozen=True, slots=True)
class JudgmentV2:
    """Structural value without semantic authority."""

    kind: JudgmentKindV2
    claim: ClaimBindingV2
    occurrence_id: RelationshipIdentity
    graph_fingerprint: str
    verifier_version: Literal["codeveridra.k2-verifier/2"]
    decision: DecisionV2
    reason_code: ReasonCodeV2
    supporting_ids: tuple[SourceID, ...]
    missing_spans: tuple[ByteSpanV1, ...]

    def __post_init__(self) -> None:
        _exact(self.claim, ClaimBindingV2)
        _call_identity(self.occurrence_id)
        _exact(self.graph_fingerprint, str)
        _exact(self.kind, str)
        _exact(self.verifier_version, str)
        _exact(self.decision, DecisionV2)
        _exact(self.reason_code, ReasonCodeV2)
        if (
            not fullmatch(r"[0-9a-f]{64}", self.graph_fingerprint)
            or self.verifier_version != "codeveridra.k2-verifier/2"
        ):
            raise ValueError("Invalid judgment artifact fingerprint or version")
        decision, kind = _OUTCOMES[self.reason_code]
        if (
            self.kind not in ("call_target", "branch_condition")
            or self.decision is not decision
            or (kind is not None and self.kind != kind)
        ):
            raise ValueError("Invalid judgment kind, decision or reason")
        _items(self.supporting_ids, str)
        _items(self.missing_spans, ByteSpanV1)
        for evidence_id in self.supporting_ids:
            _id(evidence_id)
        if (
            bool(self.supporting_ids) != (self.decision is DecisionV2.SUPPORTED)
            or bool(self.missing_spans)
            != (self.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING)
            or len(set(self.supporting_ids)) != len(self.supporting_ids)
            or len(set(self.missing_spans)) != len(self.missing_spans)
        ):
            raise ValueError("Invalid judgment citation or missing-span shape")


_OUTCOMES = {
    ReasonCodeV2.TARGET_CORROBORATED: (DecisionV2.SUPPORTED, "call_target"),
    ReasonCodeV2.GUARDS_CORROBORATED: (DecisionV2.SUPPORTED, "branch_condition"),
    ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED: (DecisionV2.INSUFFICIENT, None),
    ReasonCodeV2.BINDING_UNRESOLVED: (DecisionV2.INSUFFICIENT, "call_target"),
    ReasonCodeV2.EXECUTION_GUARDS_UNKNOWN: (
        DecisionV2.INSUFFICIENT,
        "branch_condition",
    ),
    ReasonCodeV2.REQUIRED_CITATION_MISSING: (DecisionV2.INSUFFICIENT, None),
    ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED: (DecisionV2.AMBIGUOUS, "call_target"),
    ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH: (DecisionV2.MISMATCH, None),
    ReasonCodeV2.TARGET_MISMATCH: (DecisionV2.MISMATCH, "call_target"),
    ReasonCodeV2.GUARD_SEQUENCE_MISMATCH: (DecisionV2.MISMATCH, "branch_condition"),
    ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED: (DecisionV2.UNSUPPORTED, None),
}


def _shared(value, model):
    _exact(value, model)
    return model.model_validate(value.model_dump(warnings="error"))


def _file_map(graph: GraphEvidenceV1):
    return {file.file_id: file.to_shared() for file in graph.content.files}


def _pinned_fragment(graph: GraphEvidenceV1, files, span: ByteSpanV1) -> str:
    """Read pinned physical lines, then slice exclusive UTF-8 columns."""
    physical = read_source_span(
        span.to_location().to_shared(),
        graph.content.revision.to_shared(),
        files=files,
        source_texts=graph.content.source_texts,
    )
    with StringIO(physical, newline="") as stream:
        lines = [line.encode("utf-8") for line in stream]
    start, end = span.start_byte_column, span.end_byte_column
    if start > len(lines[0].rstrip(b"\r\n")) or end > len(lines[-1].rstrip(b"\r\n")):
        raise ValueError("Byte column exceeds pinned source content")
    data = b"".join(lines)
    if span.end_line == span.start_line:
        stop = end
    elif end == 0:
        if not data.endswith((b"\r", b"\n")):
            raise ValueError("Exclusive line endpoint requires a physical terminator")
        stop = len(data)
    else:
        stop = len(data) - len(lines[-1]) + end
    return data[start:stop].decode("utf-8")


def _contains(outer: ByteSpanV1, inner: ByteSpanV1) -> bool:
    return (
        outer.file_id == inner.file_id
        and (outer.start_line, outer.start_byte_column)
        <= (inner.start_line, inner.start_byte_column)
        and (outer.end_line, outer.end_byte_column)
        >= (inner.end_line, inner.end_byte_column)
    )


def _check_anchors(graph, files, anchors, site) -> None:
    for fragment in anchors:
        if _pinned_fragment(graph, files, fragment.span) != fragment.text:
            raise ValueError("Reviewed anchor differs from exact pinned source")
    if not any(_contains(fragment.span, site) for fragment in anchors):
        raise ValueError("Reviewed anchors do not cover the native call site")


def _covers(span: ByteSpanV1, citations: tuple[_Citation, ...]) -> bool:
    required = span.to_location()
    cursor = required.start_line
    ranges = sorted(
        (item.location.start_line, item.location.end_line)
        for item in citations
        if item.location.file_id == span.file_id
    )
    for start, end in ranges:
        if start > cursor:
            break
        cursor = max(cursor, end + 1)
        if cursor > required.end_line:
            return True
    return False


@dataclass(frozen=True, slots=True)
class _Entry:
    bound: BoundAssertionV2
    expires_ns: int


@dataclass(slots=True)
class _Registry:
    authority: ReplayAuthorityV2
    scope: str
    capacity: int
    ttl_ns: int
    clock: Callable[[], int]
    pid: int = field(default_factory=getpid)
    lock: RLock = field(default_factory=RLock)
    entries: WeakKeyDictionary[
        ReplayedGraphEvidenceV2, dict[tuple[ClaimBindingV2, JudgmentKindV2], _Entry]
    ] = field(default_factory=WeakKeyDictionary)
    is_registrar: Callable[[AssertionIntakeV2], bool] | None = None


class AssertionIntakeV2:
    """Scoped reader/registrar pair. Duplicate entries keep the initial expiry.

    Live registrations for one pinned query and obligation share one reviewed
    semantic scope across answers and admissions. Trusted orchestration owns
    identity history beyond the lifetime of the live registrations.
    """

    def __init__(self, registry: _Registry) -> None:
        self._registry = registry

    @classmethod
    def provision(
        cls,
        authority: ReplayAuthorityV2,
        *,
        scope: str,
        capacity: int = 128,
        ttl_ns: int = 300_000_000_000,
        clock: Callable[[], int] = monotonic_ns,
    ) -> tuple[AssertionIntakeV2, AssertionIntakeV2]:
        """Trusted composition returns (registrar, reader). Give out only the reader."""
        _exact(authority, ReplayAuthorityV2)
        _exact(scope, str)
        if scope != authority.scope:
            raise AdmissionError("Wrong assertion intake scope")
        for value in (capacity, ttl_ns):
            _exact(value, int)
            if value <= 0:
                raise ValueError("Registry capacity and lifetime must be positive")
        state = _Registry(authority, scope, capacity, ttl_ns, clock)
        registrar = cls(state)
        issued = ref(registrar)
        state.is_registrar = lambda service: issued() is service
        return registrar, cls(state)

    def _check_process(self) -> None:
        if getpid() != self._registry.pid:
            raise AdmissionError("Wrong assertion intake process")

    def _check_registrar(self) -> None:
        self._check_process()
        is_registrar = self._registry.is_registrar
        if is_registrar is None or not is_registrar(self):
            raise AdmissionError("Issued assertion registrar required")

    def _graph(self, handle: ReplayedGraphEvidenceV2) -> GraphEvidenceV1:
        self._check_process()
        return self._registry.authority.admitted_graph(
            handle, scope=self._registry.scope
        )

    def _purge(self, now: int) -> int:
        removed = 0
        entries = self._registry.entries
        for handle, bucket in list(entries.items()):
            try:
                self._graph(handle)
            except AdmissionError:
                removed += len(entries.pop(handle))
                continue
            for key, entry in list(bucket.items()):
                if now >= entry.expires_ns:
                    del bucket[key]
                    removed += 1
            if not bucket:
                del entries[handle]
        return removed

    def cleanup(self) -> int:
        self._check_registrar()
        with self._registry.lock:
            return self._purge(self._registry.clock())

    def invalidate(self, graph: ReplayedGraphEvidenceV2) -> int:
        """Remove reviews for this exact admission without revoking replay.

        A scope replacement requires removal or expiry of every conflicting
        live registration, including registrations on other admissions.
        """
        self._check_registrar()
        _exact(graph, ReplayedGraphEvidenceV2)
        with self._registry.lock:
            return len(self._registry.entries.pop(graph, {}))

    def bind_claim(
        self,
        query: UserQuery,
        answer: GeneratedAnswer,
        obligation: EvidenceObligation,
        binding: ClaimBindingV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        evidence: Mapping[SourceID, SourceEvidence],
        previous_answer: GeneratedAnswer | None = None,
    ) -> BoundClaimV2:
        """Validate claim coordinates and copy exact shared input values."""
        artifact = self._graph(graph)
        _exact(binding, ClaimBindingV2)
        query = _shared(query, UserQuery)
        answer = _shared(answer, GeneratedAnswer)
        obligation = _shared(obligation, EvidenceObligation)
        previous = (
            _shared(previous_answer, GeneratedAnswer)
            if previous_answer is not None
            else None
        )
        if (
            binding.revision != artifact.content.revision
            or RevisionV1.from_shared(query.revision) != binding.revision
            or binding.query_id != query.query_id
            or binding.answer_id != answer.answer_id
            or binding.obligation_id != obligation.obligation_id
        ):
            raise ValueError(
                "Claim binding differs from query, answer, obligation or admission"
            )
        if binding.claim_index >= len(answer.claims):
            raise ValueError("Claim index is out of bounds")
        claim = answer.claims[binding.claim_index]
        if (
            binding.claim_end > len(claim.text)
            or claim.text[binding.claim_start : binding.claim_end] != binding.fragment
        ):
            raise ValueError("Claim range or verbatim fragment differs from the answer")
        files = _file_map(artifact)
        citations = {}
        for row in answer.claims:
            for evidence_id in row.evidence_ids:
                if evidence_id not in citations:
                    available = evidence.get(evidence_id)
                    if available is None:
                        raise ValueError("Missing cited source evidence")
                    citations[evidence_id] = _shared(available, SourceEvidence)
        validate_obligation(obligation, query, files=files)
        validate_answer(
            answer,
            query,
            evidence=citations,
            files=files,
            source_texts=artifact.content.source_texts,
            previous_answer=previous,
        )
        local = tuple(
            _Citation(
                evidence_id,
                LocationV1.from_shared(citations[evidence_id].location),
                read_source_span(
                    citations[evidence_id].location,
                    query.revision,
                    files=files,
                    source_texts=artifact.content.source_texts,
                ),
            )
            for evidence_id in claim.evidence_ids
        )
        bound = BoundClaimV2(
            binding,
            ArtifactBindingV2.from_graph(artifact),
            ref(graph),
            query.text,
            _AnswerSnapshot.capture(answer),
            _AnswerSnapshot.capture(previous) if previous is not None else None,
            obligation.requirement,
            obligation.kind,
            LocationV1.from_shared(obligation.anchor)
            if obligation.anchor is not None
            else None,
            local,
        )
        with self._registry.lock:
            self._purge(self._registry.clock())
            self._graph(graph)
            self._check_reused_ids(bound)
        return bound

    def _occurrence(self, handle, artifact, identity):
        record = lookup_occurrence_v2(
            handle,
            identity,
            authority=self._registry.authority,
            scope=self._registry.scope,
            artifact=artifact,
        )
        if record is None or record.call is None:
            raise ValueError("Native call is absent from the admitted artifact")
        return record.call.source.span

    def bind_obligation(
        self,
        query: UserQuery,
        obligation: EvidenceObligation,
        assertion: AssertionV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        reviewed_scope: ReviewedObligationScopeV2 | None,
    ) -> ObligationBindingV2:
        artifact = self._graph(graph)
        query = _shared(query, UserQuery)
        obligation = _shared(obligation, EvidenceObligation)
        kind = _kind(assertion)
        pin = RevisionV1.from_shared(query.revision)
        if (
            pin != artifact.content.revision
            or assertion.claim.revision != pin
            or assertion.claim.query_id != query.query_id
            or assertion.claim.obligation_id != obligation.obligation_id
        ):
            raise ValueError(
                "Obligation assertion identity differs from its admitted request"
            )
        files = _file_map(artifact)
        validate_obligation(obligation, query, files=files)
        site = self._occurrence(graph, artifact, assertion.occurrence.identity)
        if site != assertion.occurrence.call_span:
            raise ValueError("Asserted call span differs from the native occurrence")
        if reviewed_scope is None:
            return ObligationBindingV2(
                None, ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED
            )
        _exact(reviewed_scope, ReviewedObligationScopeV2)
        if (
            reviewed_scope.query_id != query.query_id
            or reviewed_scope.revision != pin
            or reviewed_scope.obligation_id != obligation.obligation_id
            or reviewed_scope.requirement != obligation.requirement
            or reviewed_scope.kind is not obligation.kind
        ):
            raise ValueError("Reviewed scope differs from the registered obligation")
        subject = self._occurrence(graph, artifact, reviewed_scope.occurrence_id)
        _check_anchors(artifact, files, reviewed_scope.source_anchors, subject)
        anchor = obligation.anchor
        location = subject.to_location()
        if anchor is not None and (
            anchor.file_id != location.file_id
            or not anchor.start_line
            <= location.start_line
            <= location.end_line
            <= anchor.end_line
        ):
            raise ValueError(
                "Reviewed subject contradicts the obligation's pinned anchor"
            )
        mismatch = (
            reviewed_scope.occurrence_id != assertion.occurrence.identity
            or kind != obligation.kind.value
        )
        if type(assertion) is PropositionV2:
            target_id, name = (
                reviewed_scope.target_id,
                reviewed_scope.target_qualified_name,
            )
            mismatch |= (
                target_id is not None and target_id != assertion.expected_target_id
            ) or (
                name is not None
                and normalize("NFKC", name)
                != normalize("NFKC", assertion.expected_qualified_name)
            )
        return ObligationBindingV2(
            reviewed_scope, ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH if mismatch else None
        )

    def _check_reused_ids(self, claim: BoundClaimV2) -> None:
        for bucket in self._registry.entries.values():
            for entry in bucket.values():
                existing = entry.bound.claim
                if claim.binding.query_id == existing.binding.query_id and (
                    claim.query_text,
                    claim.binding.revision,
                ) != (existing.query_text, existing.binding.revision):
                    raise ValueError("Reused query ID with changed content")
                if (
                    claim.answer.answer_id == existing.answer.answer_id
                    and claim.previous_answer != existing.previous_answer
                ):
                    raise ValueError(
                        "Reused answer ID with changed previous-answer lineage"
                    )
                for left in (claim.answer, claim.previous_answer):
                    for right in (existing.answer, existing.previous_answer):
                        if (
                            left is not None
                            and right is not None
                            and left.answer_id == right.answer_id
                            and left != right
                        ):
                            raise ValueError(
                                "Reused answer ID with changed content or lineage"
                            )
                if claim.binding.obligation_id == existing.binding.obligation_id and (
                    claim.binding.query_id,
                    claim.requirement,
                    claim.obligation_kind,
                    claim.obligation_anchor,
                ) != (
                    existing.binding.query_id,
                    existing.requirement,
                    existing.obligation_kind,
                    existing.obligation_anchor,
                ):
                    raise ValueError(
                        "Reused obligation ID with changed requirement or scope"
                    )

    def _check_live_scope(self, bound: BoundAssertionV2) -> None:
        """Check the live obligation domain under the registry lock."""
        claim = bound.claim
        binding = claim.binding
        proposed = _semantic_scope(bound.obligation.scope)
        for bucket in self._registry.entries.values():
            for entry in bucket.values():
                existing = entry.bound.claim
                previous = existing.binding
                if (
                    previous.obligation_id == binding.obligation_id
                    and previous.query_id == binding.query_id
                    and previous.revision == binding.revision
                    and existing.query_text == claim.query_text
                    and _semantic_scope(entry.bound.obligation.scope) != proposed
                ):
                    raise ValueError(
                        "Conflicting independently reviewed obligation scope"
                    )

    def register_reviewed(
        self,
        query: UserQuery,
        answer: GeneratedAnswer,
        obligation: EvidenceObligation,
        review: ReviewedAssertionV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        evidence: Mapping[SourceID, SourceEvidence],
        reviewed_scope: ReviewedObligationScopeV2 | None,
        previous_answer: GeneratedAnswer | None = None,
    ) -> None:
        self._check_registrar()
        _exact(review, ReviewedAssertionV2)
        assertion = review.assertion
        claim = self.bind_claim(
            query,
            answer,
            obligation,
            assertion.claim,
            graph=graph,
            evidence=evidence,
            previous_answer=previous_answer,
        )
        scope = self.bind_obligation(
            query, obligation, assertion, graph=graph, reviewed_scope=reviewed_scope
        )
        artifact = self._graph(graph)
        files = _file_map(artifact)
        _check_anchors(
            artifact, files, review.source_anchors, assertion.occurrence.call_span
        )
        if type(assertion) is GuardPropositionV2:
            for guard in assertion.expected_guards:
                for transition in guard.transitions:
                    header = transition.header
                    if _pinned_fragment(artifact, files, header.span) != header.text:
                        raise ValueError(
                            "Transition fragment differs from pinned source"
                        )
        bound = BoundAssertionV2(claim, scope, review)
        key = (claim.binding, _kind(assertion))
        with self._registry.lock:
            now = self._registry.clock()
            self._purge(now)
            self._graph(graph)
            self._check_reused_ids(claim)
            self._check_live_scope(bound)
            entries = self._registry.entries
            existing = entries.get(graph, {}).get(key)
            if existing is not None:
                if existing.bound != bound:
                    raise ValueError("Conflicting assertion registration")
                return
            if (
                sum(len(bucket) for bucket in entries.values())
                >= self._registry.capacity
            ):
                raise AdmissionError("Assertion registry capacity exhausted")
            entries.setdefault(graph, {})[key] = _Entry(
                bound, now + self._registry.ttl_ns
            )

    def require_reviewed(
        self,
        query: UserQuery,
        answer: GeneratedAnswer,
        obligation: EvidenceObligation,
        assertion: AssertionV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        evidence: Mapping[SourceID, SourceEvidence],
        previous_answer: GeneratedAnswer | None = None,
    ) -> BoundAssertionV2:
        kind = _kind(assertion)
        claim = self.bind_claim(
            query,
            answer,
            obligation,
            assertion.claim,
            graph=graph,
            evidence=evidence,
            previous_answer=previous_answer,
        )
        with self._registry.lock:
            self._purge(self._registry.clock())
            self._graph(graph)
            entry = self._registry.entries.get(graph, {}).get((claim.binding, kind))
            if entry is None:
                raise AdmissionError(
                    "No live reviewed assertion for this admission and claim"
                )
            if entry.bound.claim != claim or entry.bound.assertion != assertion:
                raise ValueError(
                    "Substituted reviewed assertion, provenance or lineage"
                )
            return entry.bound

    def validate_judgment(
        self,
        judgment: JudgmentV2,
        query: UserQuery,
        answer: GeneratedAnswer,
        obligation: EvidenceObligation,
        assertion: AssertionV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        evidence: Mapping[SourceID, SourceEvidence],
        required_spans: tuple[ByteSpanV1, ...] = (),
        previous_answer: GeneratedAnswer | None = None,
    ) -> None:
        """Check judgment shape and provenance for trusted verifier code.

        Coverage is relative to required_spans, whose semantic completeness is
        the verifier's responsibility. This helper derives neither applicable
        guards nor call-target propositions. Successful validation returns None
        and provides no authoritative semantic verdict.

        K2.V2.3 and K2.V2.4 must independently derive complete citation
        requirements from admitted native evidence. Their request-facing APIs
        must exclude caller-controlled expected judgments and span overrides.
        """
        _exact(judgment, JudgmentV2)
        _items(required_spans, ByteSpanV1)
        entry = self.require_reviewed(
            query,
            answer,
            obligation,
            assertion,
            graph=graph,
            evidence=evidence,
            previous_answer=previous_answer,
        )
        if (
            judgment.kind != _kind(assertion)
            or judgment.claim != entry.claim.binding
            or judgment.occurrence_id != assertion.occurrence.identity
            or judgment.graph_fingerprint != entry.claim.artifact.fingerprint
        ):
            raise ValueError(
                "Judgment differs from the registered assertion or artifact"
            )
        scope_reasons = (
            ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED,
            ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH,
        )
        if (
            not entry.obligation.established
            and judgment.reason_code is not entry.obligation.reason_code
        ) or (entry.obligation.established and judgment.reason_code in scope_reasons):
            raise ValueError("Judgment contradicts the registered obligation scope")
        if (
            judgment.decision is DecisionV2.SUPPORTED
            or judgment.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING
        ) and assertion.occurrence.call_span not in required_spans:
            raise ValueError("Citation requirements must include the exact call site")
        artifact = self._graph(graph)
        files = _file_map(artifact)
        for span in required_spans:
            _pinned_fragment(artifact, files, span)
        if judgment.reason_code is ReasonCodeV2.REQUIRED_CITATION_MISSING:
            missing = tuple(
                sorted(
                    (
                        span
                        for span in set(required_spans)
                        if not _covers(span, entry.claim.citations)
                    ),
                    key=lambda span: (
                        files[span.file_id].path.encode("utf-8"),
                        span.start_line,
                        span.start_byte_column,
                        span.end_line,
                        span.end_byte_column,
                    ),
                )
            )
            if judgment.missing_spans != missing:
                raise ValueError(
                    "Missing spans differ from ordered uncovered requirements"
                )
        elif judgment.decision is DecisionV2.SUPPORTED:
            self._check_support_shape(judgment, entry.claim.citations, required_spans)

    @staticmethod
    def _check_support_shape(
        judgment: JudgmentV2,
        citations: tuple[_Citation, ...],
        required_spans: tuple[ByteSpanV1, ...],
    ) -> None:
        if any(not _covers(span, citations) for span in required_spans):
            raise ValueError("Supporting citations do not cover the required spans")
        locations = tuple(span.to_location() for span in required_spans)
        contributing = tuple(
            item.evidence_id
            for item in citations
            if any(
                item.location.file_id == span.file_id
                and item.location.start_line <= span.end_line
                and span.start_line <= item.location.end_line
                for span in locations
            )
        )
        if judgment.supporting_ids != contributing:
            raise ValueError(
                "Supporting citations differ from claim-local citation order"
            )
