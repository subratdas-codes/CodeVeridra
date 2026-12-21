"""Private source-read eligibility over freshly replayed V2 judgments."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from src.eere.call_target_v2 import CallTargetVerifierV2
from src.eere.diagnostic_types import Scope
from src.eere.guard_verification_v2 import GuardVerifierV2
from src.eere.replay_v2 import ReplayedGraphEvidenceV2, lookup_occurrence_v2
from src.eere.verification_v2 import (
    ArtifactBindingV2,
    AssertionV2,
    DecisionV2,
    JudgmentV2,
    ReasonCodeV2,
)
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    LocationV1,
    NativeCallResolutionV1,
)
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import GeneratedAnswer, UserQuery, validate_answer
from src.schemas.recovery import (
    EvidenceObligation,
    ObligationKind,
    RecoveryAction,
    validate_obligation,
)
from src.schemas.repository import SourceID

_Stop = Literal[
    "source_read_eligible",
    "already_supported",
    "semantic_mismatch",
    "no_source_gap",
    "runtime_unavailable",
    "native_dispatch_unavailable",
    "budget_exhausted",
    "target_already_attempted",
]


@dataclass(frozen=True, slots=True)
class _ReadScope:
    answer: Scope
    artifact: ArtifactBindingV2
    obligation_id: UUID


@dataclass(frozen=True, slots=True)
class _SourceRead:
    scope: _ReadScope
    location: LocationV1
    required_spans: tuple[ByteSpanV1, ...]


@dataclass(frozen=True, slots=True)
class _Readiness:
    scope: _ReadScope
    reason: _Stop
    judgment: JudgmentV2 | None = None
    original_candidates: tuple[tuple[int, SourceID], ...] = ()
    source_read: _SourceRead | None = None


def _plan_offline_read(
    verifier: CallTargetVerifierV2 | GuardVerifierV2,
    query: UserQuery,
    answer: GeneratedAnswer,
    obligation: EvidenceObligation,
    assertion: AssertionV2 | None,
    *,
    graph: ReplayedGraphEvidenceV2,
    evidence: Mapping[SourceID, SourceEvidence],
    remaining_global_attempts: int,
    max_attempts_per_obligation: int,
    attempted: tuple[_SourceRead, ...] = (),
    requested_action: RecoveryAction = RecoveryAction.READ_SOURCE,
    previous_answer: GeneratedAnswer | None = None,
) -> _Readiness:
    """Propose one pinned read. A caller supplies budgets and prior requested targets."""
    if type(verifier) not in (CallTargetVerifierV2, GuardVerifierV2):
        raise TypeError("Expected a trusted V2 verifier")
    if type(requested_action) is not RecoveryAction:
        raise TypeError("Expected an existing recovery action")
    if any(
        type(value) is not int or value < 0
        for value in (remaining_global_attempts, max_attempts_per_obligation)
    ):
        raise ValueError("Recovery limits must be nonnegative integers")
    authority = verifier.authority
    artifact = authority.admitted_graph(graph, scope=verifier.scope)
    if artifact.content.revision.to_shared() != query.revision:
        raise ValueError("Query revision differs from the admitted artifact")
    scope = _ReadScope(
        Scope(
            query_id=query.query_id, revision=query.revision, answer_id=answer.answer_id
        ),
        ArtifactBindingV2.from_graph(artifact),
        obligation.obligation_id,
    )
    if type(attempted) is not tuple or any(
        type(target) is not _SourceRead or target.scope != scope for target in attempted
    ):
        raise ValueError("Prior source targets do not match the exact recovery scope")
    prior = {target.location for target in attempted}
    if len(prior) != len(attempted):
        raise ValueError("Prior source targets contain a duplicate request")

    if obligation.kind is ObligationKind.RUNTIME_OBSERVATION:
        if assertion is not None:
            raise ValueError("A static assertion cannot authorize a runtime lookup")
        files = {row.file_id: row.to_shared() for row in artifact.content.files}
        validate_obligation(obligation, query, files=files)
        validate_answer(
            answer,
            query,
            evidence=evidence,
            files=files,
            source_texts=artifact.content.source_texts,
            previous_answer=previous_answer,
        )
        return _Readiness(scope, "runtime_unavailable")

    verify = (
        verifier.verify_proposition_v2
        if type(verifier) is CallTargetVerifierV2
        else verifier.verify_guard_v2
    )
    judgment = verify(
        query,
        answer,
        obligation,
        assertion,
        graph=graph,
        evidence=evidence,
        previous_answer=previous_answer,
    )
    record = lookup_occurrence_v2(
        graph,
        judgment.occurrence_id,
        authority=authority,
        scope=verifier.scope,
        artifact=artifact,
    )
    if record is None:
        raise ValueError("Verified occurrence disappeared from admitted replay")
    resolution = record.native_resolution
    candidates = (
        tuple(enumerate(resolution.candidate_ids))
        if type(resolution) is NativeCallResolutionV1
        else ()
    )
    if judgment.decision is DecisionV2.SUPPORTED:
        return _Readiness(scope, "already_supported", judgment, candidates)
    if judgment.decision is DecisionV2.MISMATCH:
        return _Readiness(scope, "semantic_mismatch", judgment, candidates)
    if requested_action is not RecoveryAction.READ_SOURCE:
        return _Readiness(scope, "native_dispatch_unavailable", judgment, candidates)
    if judgment.reason_code is not ReasonCodeV2.REQUIRED_CITATION_MISSING:
        return _Readiness(scope, "no_source_gap", judgment, candidates)
    if remaining_global_attempts == 0 or len(attempted) >= max_attempts_per_obligation:
        return _Readiness(scope, "budget_exhausted", judgment, candidates)

    # A line read can cover several exact byte requirements. Retain each span
    # for later independent verification and never retry the same line target.
    by_location: dict[LocationV1, list[ByteSpanV1]] = {}
    for span in judgment.missing_spans:
        by_location.setdefault(span.to_location(), []).append(span)
    for location, spans in by_location.items():
        if location not in prior:
            return _Readiness(
                scope,
                "source_read_eligible",
                judgment,
                candidates,
                _SourceRead(scope, location, tuple(spans)),
            )
    return _Readiness(scope, "target_already_attempted", judgment, candidates)
