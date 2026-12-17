"""One trusted S6 expansion, two matched selections and a portable value record."""

import json
from dataclasses import fields
from uuid import UUID, uuid4

from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.admission import (
    AdmissionScopeLimitsV1,
    ArtifactBindingV1,
    AuthorizedProducerRunV1,
    TrustedAdmissionAuthorityV1,
)
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    FileV1,
    LocationV1,
    RevisionV1,
    SourceFragmentV1,
    TransitionEvidenceV1,
    UntrustedGraphEvidenceV1,
)
from src.knowledge_graph.traversal import (
    TraversalBudgetV1,
    TraversalCountersV1,
    TraversalPolicyV1,
)
from src.retrieval import native_contracts as records
from src.retrieval import native_traversal as traversal
from src.retrieval.native_b4 import project_b4_guards, select_matched_chunks
from src.retrieval.native_contracts import ModeRun, NativeD5Handoff, TraceSummary
from src.schemas.code import BranchKind
from src.schemas.generation import UserQuery
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import SourceID
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_retrieval_runs,
)


def shared_results(handoff: NativeD5Handoff) -> tuple[RetrievalResult, ...]:
    """Reconstruct both complete graph runs, B3 first. Empty runs retain ModeRun metadata."""
    if type(handoff) is not NativeD5Handoff:
        raise TypeError("Expected NativeD5Handoff")
    return tuple(
        RetrievalResult(
            query_id=handoff.query_id,
            run_id=mode.run_id,
            chunk_id=row.window.chunk_id,
            method=RetrievalMethod.GRAPH,
            scorer=mode.scorer,
            rank=row.rank,
            raw_score=None,
        )
        for mode, arm in ((handoff.b3_run, handoff.b3), (handoff.b4_run, handoff.b4))
        for row in arm.ranked
    )


def retrieve_native_pair(
    *,
    authority: TrustedAdmissionAuthorityV1,
    produced: AuthorizedProducerRunV1,
    expected_binding: ArtifactBindingV1,
    candidate: UntrustedGraphEvidenceV1 | None,
    query: UserQuery,
    seeds: tuple[SourceID, ...],
    chunks: tuple[CodeChunk, ...],
    scope_limits: AdmissionScopeLimitsV1,
    index_limits: IndexLimitsV1,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
    selection_budget: int,
) -> NativeD5Handoff:
    """Borrow authority and receipt. Publish only after validation and successful cleanup."""
    if type(selection_budget) is not int or selection_budget < 0:
        raise ValueError("Selection budget must be a nonnegative exact integer")
    projection, resources = traversal.execute_common_traversal_and_project(
        authority=authority,
        produced=produced,
        expected_binding=expected_binding,
        candidate=candidate,
        query=query,
        seeds=seeds,
        chunks=chunks,
        scope_limits=scope_limits,
        index_limits=index_limits,
        policy=policy,
        budget=budget,
    )
    try:
        corpus = resources._corpus
        if (
            corpus is None
            or projection.common_input.buckets is not corpus.windows_by_slot
        ):
            raise ValueError("Missing original validated window inventory")
        guards, evidence = project_b4_guards(
            projection, resources, produced=produced, expected_binding=expected_binding
        )
        b3, b4 = select_matched_chunks(
            projection.common_input, guards, selection_budget=selection_budget
        )
        result = resources.result
        trace = TraceSummary(
            result.algorithm,
            result.seeds,
            result.policy,
            result.budget,
            result.counters,
            result.termination,
            result.scope_exhausted,
            result.depth_boundary_reached,
            result.stopped_by,
        )
        handoff = NativeD5Handoff(
            version="d5.native-pair/2",
            query_id=query.query_id,
            binding=result.binding,
            trace=trace,
            selection_budget=selection_budget,
            events=projection.event_records,
            inventory=projection.inventory,
            evidence=evidence,
            files=corpus.files,
            chunks=corpus.chunks,
            b3_run=ModeRun(uuid4(), "d5.native-b3/2"),
            b3=b3,
            b4_run=ModeRun(uuid4(), "d5.native-b4/2"),
            b4=b4,
        )
        fresh = {row.chunk_id: row for row in resources.admission._fresh_chunks}
        if tuple(fresh) != tuple(corpus.validated_chunks_by_id):
            raise ValueError("Shared chunk inventory differs from the validated corpus")
        validate_retrieval_runs(shared_results(handoff), chunks=fresh)
    except BaseException as primary:
        # M3 records each secondary release failure on the active exception.
        traversal._release(
            authority, resources.admission, resources.index, resources.result, primary
        )
        raise
    traversal.cleanup_m3_resources(resources)
    return handoff


# A new live dataclass must never become portable just because it has fields.
_PORTABLE = frozenset(
    (
        NativeD5Handoff,
        ArtifactBindingV1,
        RevisionV1,
        FileV1,
        LocationV1,
        TraceSummary,
        TraversalBudgetV1,
        TraversalCountersV1,
        TraversalPolicyV1,
        ByteSpanV1,
        SourceFragmentV1,
        TransitionEvidenceV1,
        ModeRun,
        records.EventRecord,
        records.OccurrenceRecord,
        records.EvidenceDetail,
        records.GuardDetail,
        records.ChunkRecord,
        records.B3SelectionResult,
        records.B4SelectionResult,
        records.B3SelectionDiagnostics,
        records.B4SelectionDiagnostics,
        records.RankedChunk,
        records.Window,
        records.Link,
        records.BaseEvent,
        records.BaseRequest,
        records.GuardEvent,
        records.GuardRequest,
    )
)


def _value(obj):
    kind = type(obj)
    if obj is None or kind in (int, bool, str):
        return obj
    if kind is UUID:
        return str(obj)
    if kind in (BranchKind, RelationKind, Resolution):
        return obj.value
    if kind is tuple:
        return [_value(item) for item in obj]
    if kind in _PORTABLE:
        return {field.name: _value(getattr(obj, field.name)) for field in fields(obj)}
    raise TypeError("Unexpected nonportable handoff value")


def serialize_native_handoff(handoff: NativeD5Handoff) -> bytes:
    """Encode only declared value fields as deterministic UTF-8 JSON for review."""
    if type(handoff) is not NativeD5Handoff:
        raise TypeError("Expected NativeD5Handoff")
    return json.dumps(
        _value(handoff),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
