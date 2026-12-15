"""Process-local S6 issuance, not a sandbox or proof of honest rebuilding.

Trusted orchestration pins the authority, repository, revision, configuration and
runner. Request code must not supply replacements for them. A runner receives
only the approved plan; its actual independent provenance remains a trusted-root
obligation. Graphs are validated through S5, never promoted from candidate DTOs.

Registries own strong references and compare exact identity, not equality. They
are bounded, process-bound and explicitly closed; there is no global registry or
wall-clock TTL. Initial use is serialized, single-owner synchronous orchestration.
Private-member access, reflection and malicious same-process code are outside
this application boundary. No EERE-private AST is retained; scoped traces are owned.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from src.knowledge_graph.consumer_contract import (
    GraphEvidenceV1,
    LocationV1,
    NodeV1,
    OccurrenceEvidenceV1,
    ProducerConfigV1,
    RelationshipIdentity,
    RevisionV1,
    UntrustedGraphEvidenceV1,
    canonical_graph_evidence_v1,
    validate_relationship_identity_v1,
    validate_replayed_graph_evidence_v1,
)
from src.schemas.graph import NodeKind, RelationKind, Resolution
from src.schemas.repository import SourceID

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from src.knowledge_graph.adjacency import (
        AdjacencyIndexV1,
        IncidenceV1,
        TopologyRecordV1,
    )
    from src.knowledge_graph.traversal import TraversalPolicyV1, TraversalResultV1

_KEY = object()  # Constructor discipline only; not an unforgeable capability.
_CONTRACT = "codeveridra.graph-evidence/1"
_FINGERPRINT = "codeveridra.graph-evidence.sha256/1"

WalkDirection = Literal["forward", "reverse"]
StepOutcomeV1 = Literal[
    "discovered",
    "shallower_revisit",
    "already_discovered",
    "self_loop",
    "kind_excluded",
    "uncertain_excluded",
    "candidates_opened",
    "unresolved",
    "unavailable_endpoint",
    "node_budget_blocked",
]


class AdmissionError(ValueError):
    """Unissued, foreign, released, closed, process-foreign or full context."""


def _exact(value, cls):
    if type(value) is not cls:
        raise TypeError(f"Expected exact {cls.__name__}")


def _text(value: str) -> None:
    _exact(value, str)
    value.encode("utf-8")
    if not value.strip():
        raise ValueError("Expected nonempty Unicode scalar text")


def _limit(value: int) -> None:
    _exact(value, int)
    if value < 0:
        raise ValueError("Limit must be nonnegative")


def _source_id(value: SourceID) -> None:
    _exact(value, str)
    NodeV1(value, NodeKind.FILE)  # SourceID shape, not a claim about node kind.


def _identity(value: RelationshipIdentity) -> None:
    _exact(value, tuple)
    if len(value) != 3:
        raise ValueError("Expected three native identity fields")
    kind, fid, ordinal = value
    _exact(kind, RelationKind)
    _exact(fid, str)
    _exact(ordinal, str if kind is RelationKind.DEFINES else int)
    validate_relationship_identity_v1(value)


@dataclass(frozen=True, slots=True)
class AuthorizedProducerPlanV1:
    repository_path: str
    revision: RevisionV1
    producer_config: ProducerConfigV1

    def __post_init__(self):
        _text(self.repository_path)
        _exact(self.revision, RevisionV1)
        _exact(self.producer_config, ProducerConfigV1)
        object.__setattr__(
            self, "revision", RevisionV1(self.revision.repo_id, self.revision.commit)
        )
        c = self.producer_config
        object.__setattr__(
            self,
            "producer_config",
            ProducerConfigV1(
                c.versions,
                c.implementation_commit,
                c.runtime,
                c.ingestion,
                c.parsing,
                c.conditions,
                c.module_source_roots,
            ),
        )


@dataclass(frozen=True, slots=True)
class AuthorityLimitsV1:
    max_open_scopes: int = 8
    max_producer_runs: int = 8

    def __post_init__(self):
        _limit(self.max_open_scopes)
        _limit(self.max_producer_runs)


@dataclass(frozen=True, slots=True)
class AdmissionScopeLimitsV1:
    max_admissions: int = 8
    max_indexes: int = 8
    max_results: int = 32

    def __post_init__(self):
        for value in (self.max_admissions, self.max_indexes, self.max_results):
            _limit(value)


@dataclass(frozen=True, slots=True)
class ArtifactBindingV1:
    revision: RevisionV1
    graph_contract: Literal["codeveridra.graph-evidence/1"]
    fingerprint_policy: Literal["codeveridra.graph-evidence.sha256/1"]
    fingerprint: str

    def __post_init__(self):
        _exact(self.revision, RevisionV1)
        object.__setattr__(
            self, "revision", RevisionV1(self.revision.repo_id, self.revision.commit)
        )
        for value in (self.graph_contract, self.fingerprint_policy, self.fingerprint):
            _text(value)
        if self.graph_contract != _CONTRACT or self.fingerprint_policy != _FINGERPRINT:
            raise ValueError("Unsupported artifact binding policy")
        if len(self.fingerprint) != 64 or any(
            c not in "0123456789abcdef" for c in self.fingerprint
        ):
            raise ValueError("Expected lowercase SHA-256 fingerprint")


@dataclass(frozen=True, slots=True)
class AdmissionInfoV1:
    binding: ArtifactBindingV1
    basis: Literal["authorized_local_producer", "independent_replay"]

    def __post_init__(self):
        _exact(self.binding, ArtifactBindingV1)
        _exact(self.basis, str)
        if self.basis not in ("authorized_local_producer", "independent_replay"):
            raise ValueError("Unknown admission basis")


@dataclass(frozen=True, slots=True)
class TopologySiteV1:
    identity: RelationshipIdentity
    site: LocationV1
    source_owner_id: SourceID
    definition_symbol_id: SourceID | None

    def __post_init__(self):
        _identity(self.identity)
        _exact(self.site, LocationV1)
        object.__setattr__(
            self,
            "site",
            LocationV1(self.site.file_id, self.site.start_line, self.site.end_line),
        )
        if self.site.file_id != self.identity[1]:
            raise ValueError("Site and native identity files differ")
        _source_id(self.source_owner_id)
        if self.identity[0] is RelationKind.DEFINES:
            _source_id(self.definition_symbol_id)
            if self.definition_symbol_id != self.identity[2]:
                raise ValueError("Definition identity disagrees with symbol")
        elif self.definition_symbol_id is not None:
            raise ValueError("Dependency cannot have a definition symbol")


class AuthorizedProducerRunnerV1(Protocol):
    def __call__(self, *, plan: AuthorizedProducerPlanV1) -> GraphEvidenceV1: ...


class _Opaque:
    __slots__ = ("_pid",)

    def __new__(cls, key=None):
        if key is not _KEY:
            raise TypeError("Opaque objects require trusted issuance")
        return super().__new__(cls)

    def __init__(self, key):
        self._pid = os.getpid()

    def __copy__(self):
        # A distinct copy is deliberately unissued, even in the same process.
        clone = object.__new__(type(self))
        clone._pid = os.getpid()
        return clone

    def __deepcopy__(self, memo):
        return self.__copy__()

    def __reduce_ex__(self, protocol):
        raise TypeError("Process-local issuance cannot be serialized")


class AuthorizedProducerRunV1(_Opaque):
    __slots__ = ()


class AdmissionHandleV1(_Opaque):
    __slots__ = ()


class TrustedAdmissionAuthorityV1(_Opaque):
    __slots__ = (
        "_anchor",
        "_closed",
        "_limits",
        "_plan",
        "_producer",
        "_running",
        "_runs",
        "_scopes",
    )


class AdmissionScopeV1(_Opaque):
    __slots__ = (
        "_admissions",
        "_authority",
        "_closed",
        "_indexes",
        "_limits",
        "_pending_indexes",
        "_pending_results",
        "_results",
    )


@dataclass(frozen=True, slots=True)
class _ProducerRunEntry:
    receipt: AuthorizedProducerRunV1
    graph: GraphEvidenceV1
    binding: ArtifactBindingV1


@dataclass(frozen=True, slots=True)
class _AdmissionEntry:
    handle: AdmissionHandleV1
    graph: GraphEvidenceV1
    info: AdmissionInfoV1


@dataclass(frozen=True, slots=True)
class _IndexEntry:
    index: AdjacencyIndexV1
    admission: AdmissionHandleV1
    native_ranks: Mapping[RelationshipIdentity, int]
    incidences: Mapping[tuple[SourceID, RelationshipIdentity, str], IncidenceV1]


@dataclass(frozen=True, slots=True)
class _ResultEntry:
    result: TraversalResultV1
    admission: AdmissionHandleV1
    index: AdjacencyIndexV1


def _process(value) -> None:
    if getattr(value, "_pid", None) != os.getpid():
        raise AdmissionError("Issuance belongs to another or unknown process")


def _authority(authority, *, active=True) -> TrustedAdmissionAuthorityV1:
    _exact(authority, TrustedAdmissionAuthorityV1)
    _process(authority)
    if getattr(authority, "_anchor", None) is not authority:
        raise AdmissionError("Unissued authority")
    if active and authority._closed:
        raise AdmissionError("Authority is closed")
    return authority


def _scope(scope) -> AdmissionScopeV1:
    _exact(scope, AdmissionScopeV1)
    _process(scope)
    owner = getattr(scope, "_authority", None)
    if type(owner) is not TrustedAdmissionAuthorityV1:
        raise AdmissionError("Unissued scope")
    _authority(owner)
    if scope._closed or owner._scopes.get(id(scope)) is not scope:
        raise AdmissionError("Scope is closed, unissued or foreign")
    return scope


def _owned_scope(authority, scope) -> AdmissionScopeV1:
    _authority(authority)
    _scope(scope)
    if scope._authority is not authority:
        raise AdmissionError("Scope belongs to another authority")
    return scope


def _run(authority, produced) -> _ProducerRunEntry:
    _exact(produced, AuthorizedProducerRunV1)
    _authority(authority)
    _process(produced)
    entry = authority._runs.get(id(produced))
    if entry is None or entry.receipt is not produced:
        raise AdmissionError("Unissued, foreign or released producer receipt")
    return entry


def _admission(scope, admission) -> _AdmissionEntry:
    _exact(admission, AdmissionHandleV1)
    _scope(scope)
    _process(admission)
    entry = scope._admissions.get(id(admission))
    if entry is None or entry.handle is not admission:
        raise AdmissionError("Unissued, foreign or invalidated admission")
    return entry


def _binding(graph: GraphEvidenceV1) -> ArtifactBindingV1:
    return ArtifactBindingV1(
        graph.content.revision,
        graph.content.contract,
        graph.fingerprint_policy,
        graph.fingerprint,
    )


def create_admission_authority_v1(
    *,
    plan: AuthorizedProducerPlanV1,
    producer: AuthorizedProducerRunnerV1,
    limits: AuthorityLimitsV1,
) -> TrustedAdmissionAuthorityV1:
    """Trusted root only: never take plan/runner/authority from request data."""
    _exact(plan, AuthorizedProducerPlanV1)
    _exact(limits, AuthorityLimitsV1)
    if not callable(producer):
        raise TypeError("Expected an authorized producer runner")
    result = TrustedAdmissionAuthorityV1(_KEY)
    result._anchor = result
    result._plan = AuthorizedProducerPlanV1(
        plan.repository_path, plan.revision, plan.producer_config
    )
    result._producer = producer
    result._limits = AuthorityLimitsV1(limits.max_open_scopes, limits.max_producer_runs)
    result._runs = {}
    result._scopes = {}
    result._closed = result._running = False
    return result


def run_authorized_producer_v1(
    authority: TrustedAdmissionAuthorityV1,
) -> AuthorizedProducerRunV1:
    _authority(authority)
    if (
        authority._running
        or len(authority._runs) >= authority._limits.max_producer_runs
    ):
        raise AdmissionError("Producer-run capacity unavailable")
    authority._running = True
    try:
        graph = authority._producer(plan=authority._plan)
        _exact(graph, GraphEvidenceV1)
        canonical_graph_evidence_v1(graph)
        if (
            graph.content.revision != authority._plan.revision
            or graph.content.producer_config != authority._plan.producer_config
        ):
            raise ValueError(
                "Producer output contradicts authorized revision/configuration"
            )
        _authority(authority)
        receipt = AuthorizedProducerRunV1(_KEY)
        authority._runs[id(receipt)] = _ProducerRunEntry(
            receipt, graph, _binding(graph)
        )
        return receipt
    finally:
        authority._running = False


def get_producer_output_v1(
    authority: TrustedAdmissionAuthorityV1,
    produced: AuthorizedProducerRunV1,
) -> GraphEvidenceV1:
    """Trusted-root sharing only; a returned graph is not a consumer admission."""
    return _run(authority, produced).graph


def open_admission_scope_v1(
    authority: TrustedAdmissionAuthorityV1,
    *,
    limits: AdmissionScopeLimitsV1,
) -> AdmissionScopeV1:
    _exact(limits, AdmissionScopeLimitsV1)
    _authority(authority)
    if len(authority._scopes) >= authority._limits.max_open_scopes:
        raise AdmissionError("Open-scope capacity unavailable")
    scope = AdmissionScopeV1(_KEY)
    scope._authority = authority
    scope._limits = AdmissionScopeLimitsV1(
        limits.max_admissions, limits.max_indexes, limits.max_results
    )
    scope._admissions, scope._indexes = {}, {}
    scope._results = {}
    scope._pending_indexes = 0
    scope._pending_results = 0
    scope._closed = False
    authority._scopes[id(scope)] = scope
    return scope


def _admission_space(scope) -> None:
    _scope(scope)
    if len(scope._admissions) >= scope._limits.max_admissions:
        raise AdmissionError("Admission capacity unavailable")


def _issue(scope, entry: _ProducerRunEntry, basis) -> AdmissionHandleV1:
    _admission_space(scope)
    handle = AdmissionHandleV1(_KEY)
    scope._admissions[id(handle)] = _AdmissionEntry(
        handle, entry.graph, AdmissionInfoV1(entry.binding, basis)
    )
    return handle


def admit_local_graph_evidence_v1(
    authority: TrustedAdmissionAuthorityV1,
    scope: AdmissionScopeV1,
    *,
    produced: AuthorizedProducerRunV1,
) -> AdmissionHandleV1:
    _owned_scope(authority, scope)
    return _issue(scope, _run(authority, produced), "authorized_local_producer")


def admit_replayed_graph_evidence_v1(
    authority: TrustedAdmissionAuthorityV1,
    scope: AdmissionScopeV1,
    candidate: UntrustedGraphEvidenceV1,
    *,
    produced: AuthorizedProducerRunV1,
) -> AdmissionHandleV1:
    _exact(candidate, UntrustedGraphEvidenceV1)
    _owned_scope(authority, scope)
    entry = _run(authority, produced)
    _admission_space(scope)
    rebuilt = validate_replayed_graph_evidence_v1(
        candidate, independently_rebuilt=entry.graph
    )
    if rebuilt is not entry.graph:
        raise RuntimeError("S5 replay did not return the owned rebuilt object")
    _owned_scope(authority, scope)
    _run(authority, produced)
    return _issue(scope, entry, "independent_replay")


def release_producer_run_v1(
    authority: TrustedAdmissionAuthorityV1,
    produced: AuthorizedProducerRunV1,
) -> None:
    _run(authority, produced)
    del authority._runs[id(produced)]


def close_admission_scope_v1(
    authority: TrustedAdmissionAuthorityV1, scope: AdmissionScopeV1
) -> None:
    _owned_scope(authority, scope)
    scope._results.clear()
    scope._indexes.clear()
    scope._admissions.clear()
    scope._closed = True
    del authority._scopes[id(scope)]
    scope._authority = None


def close_admission_authority_v1(authority: TrustedAdmissionAuthorityV1) -> None:
    _authority(authority, active=False)
    if authority._closed:
        return
    for scope in tuple(authority._scopes.values()):
        close_admission_scope_v1(authority, scope)
    authority._runs.clear()
    authority._producer = None
    authority._closed = True


def lookup_issued_admission_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    *,
    expected_binding: ArtifactBindingV1 | None = None,
) -> AdmissionInfoV1:
    if expected_binding is not None:
        _exact(expected_binding, ArtifactBindingV1)
    info = _admission(scope, admission).info
    if expected_binding is not None and info.binding != expected_binding:
        raise ValueError("Artifact binding mismatch")
    return info


def invalidate_admission_v1(
    scope: AdmissionScopeV1, admission: AdmissionHandleV1
) -> None:
    _admission(scope, admission)
    for key in tuple(scope._results):
        if scope._results[key].admission is admission:
            del scope._results[key]
    for key in tuple(scope._indexes):
        if scope._indexes[key].admission is admission:
            del scope._indexes[key]
    del scope._admissions[id(admission)]


def get_occurrence_evidence_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    identity: RelationshipIdentity,
    *,
    expected_binding: ArtifactBindingV1,
) -> OccurrenceEvidenceV1 | None:
    """O(R) direct native lookup; shared omission is not a native miss."""
    _exact(identity, tuple)
    _exact(expected_binding, ArtifactBindingV1)
    lookup_issued_admission_v1(scope, admission, expected_binding=expected_binding)
    _identity(identity)
    for record in _admission(scope, admission).graph.content.records:
        if record.identity == identity:
            return record
    return None


def get_topology_site_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    identity: RelationshipIdentity,
    *,
    expected_binding: ArtifactBindingV1,
) -> TopologySiteV1 | None:
    record = get_occurrence_evidence_v1(
        scope, admission, identity, expected_binding=expected_binding
    )
    if record is None:
        return None
    return TopologySiteV1(
        record.identity,
        record.site,
        record.source_owner_id,
        record.definition_symbol_id,
    )


@contextmanager
def _index_build(
    scope: AdmissionScopeV1, admission: AdmissionHandleV1
) -> Iterator[_AdmissionEntry]:
    entry = _admission(scope, admission)
    if len(scope._indexes) + scope._pending_indexes >= scope._limits.max_indexes:
        raise AdmissionError("Index capacity unavailable")
    scope._pending_indexes += 1
    try:
        yield entry
    finally:
        scope._pending_indexes -= 1


def _publish_index(scope, admission, index, ranks, incidences) -> None:
    entry = _admission(scope, admission)
    if index.binding != entry.info.binding:
        raise ValueError("Index artifact binding mismatch")
    if len(scope._indexes) >= scope._limits.max_indexes:
        raise AdmissionError("Index capacity unavailable")
    scope._indexes[id(index)] = _IndexEntry(index, admission, ranks, incidences)


def _require_index(scope, admission, index) -> _IndexEntry:
    from src.knowledge_graph.adjacency import AdjacencyIndexV1

    _exact(index, AdjacencyIndexV1)
    _admission(scope, admission)
    entry = scope._indexes.get(id(index))
    if entry is None or entry.index is not index or entry.admission is not admission:
        raise AdmissionError("Unissued, foreign or released adjacency index")
    return entry


def _release_index(scope, admission, index) -> None:
    _require_index(scope, admission, index)
    for key in tuple(scope._results):
        if scope._results[key].index is index:
            del scope._results[key]
    del scope._indexes[id(index)]


@contextmanager
def _result_build(scope, admission, index) -> Iterator[_IndexEntry]:
    entry = _require_index(scope, admission, index)
    if index.binding != _admission(scope, admission).info.binding:
        raise ValueError("Traversal index artifact binding mismatch")
    if len(scope._results) + scope._pending_results >= scope._limits.max_results:
        raise AdmissionError("Traversal-result capacity unavailable")
    scope._pending_results += 1
    try:
        yield entry
    finally:
        scope._pending_results -= 1


def _publish_result(scope, admission, index, result) -> None:
    from src.knowledge_graph.traversal import TraversalResultV1, _validate_index_result

    _exact(result, TraversalResultV1)
    entry = _require_index(scope, admission, index)
    if (
        result.binding != index.binding
        or result.binding != _admission(scope, admission).info.binding
    ):
        raise ValueError("Traversal result artifact binding mismatch")
    # S6.3 extends the existing trace registry to DFS and queried BFS. The path
    # wrapper itself is ordinary data; the exact registered trace owns its slot.
    # TraversalResultV1 validates algorithm/query/termination combinations before
    # this index-aware validation and atomic publication.
    _validate_index_result(entry, result)
    # Validate lifecycle again immediately before publishing; no caller-result API.
    _require_index(scope, admission, index)
    if len(scope._results) >= scope._limits.max_results:
        raise AdmissionError("Traversal-result capacity unavailable")
    scope._results[id(result)] = _ResultEntry(result, admission, index)


def _require_result(scope, admission, result) -> _ResultEntry:
    from src.knowledge_graph.traversal import TraversalResultV1

    _exact(result, TraversalResultV1)
    _admission(scope, admission)
    entry = scope._results.get(id(result))
    if entry is None or entry.result is not result or entry.admission is not admission:
        raise AdmissionError("Unissued, foreign or released traversal result")
    _require_index(scope, admission, entry.index)
    if (
        result.binding != entry.index.binding
        or result.binding != _admission(scope, admission).info.binding
    ):
        raise ValueError("Traversal result artifact binding mismatch")
    return entry


def release_traversal_result_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    result: TraversalResultV1,
) -> None:
    _require_result(scope, admission, result)
    del scope._results[id(result)]


@dataclass(frozen=True, slots=True)
class TraversalChoiceV1:
    binding: ArtifactBindingV1
    identity: RelationshipIdentity
    candidate_ordinal: int | None
    native_source_id: SourceID
    native_target_id: SourceID | None
    walk_direction: WalkDirection
    walked_from_id: SourceID
    walked_destination_id: SourceID | None
    resolution: Resolution
    outcome: StepOutcomeV1

    def __post_init__(self):
        from src.knowledge_graph.traversal import TraversalStepV1

        _exact(self.binding, ArtifactBindingV1)
        _source_id(self.walked_from_id)
        # Reuse intrinsic event validation; this proves shape, not visited state.
        TraversalStepV1(
            0,
            0,
            self.identity,
            self.candidate_ordinal,
            self.native_source_id,
            self.native_target_id,
            self.walk_direction,
            self.walked_destination_id,
            1 if self.outcome in ("discovered", "shallower_revisit") else None,
            self.resolution,
            self.outcome,
        )


@dataclass(frozen=True, slots=True)
class TraversalEventRefV1:
    result: TraversalResultV1
    step_ordinal: int

    def __post_init__(self):
        from src.knowledge_graph.traversal import TraversalResultV1

        _exact(self.result, TraversalResultV1)
        _limit(self.step_ordinal)
        if self.step_ordinal >= len(self.result.steps):
            raise ValueError("Traversal event ordinal is outside the retained trace")


@dataclass(frozen=True, slots=True)
class TraversalEventSiteV1:
    event: TraversalEventRefV1
    choice: TraversalChoiceV1
    site: TopologySiteV1

    def __post_init__(self):
        _exact(self.event, TraversalEventRefV1)
        _exact(self.choice, TraversalChoiceV1)
        _exact(self.site, TopologySiteV1)
        if self.choice.identity != self.site.identity:
            raise ValueError("Traversal site and choice identities differ")


@dataclass(frozen=True, slots=True)
class TraversalEventEvidenceV1:
    event: TraversalEventRefV1
    choice: TraversalChoiceV1
    occurrence: OccurrenceEvidenceV1

    def __post_init__(self):
        _exact(self.event, TraversalEventRefV1)
        _exact(self.choice, TraversalChoiceV1)
        _exact(self.occurrence, OccurrenceEvidenceV1)
        if self.choice.identity != self.occurrence.identity:
            raise ValueError("Traversal evidence and choice identities differ")


def _choice_from_step(result, step) -> TraversalChoiceV1:
    return TraversalChoiceV1(
        result.binding,
        step.identity,
        step.candidate_ordinal,
        step.native_source_id,
        step.native_target_id,
        step.walk_direction,
        result.visits[step.from_visit].node_id,
        step.to_node_id,
        step.resolution,
        step.outcome,
    )


def _validate_choice(entry: _IndexEntry, choice: TraversalChoiceV1, policy):
    """O(1) structural choice check using preindexed matching incidences."""
    index = entry.index
    if choice.binding != index.binding:
        raise ValueError("Traversal choice artifact binding mismatch")
    record = index.record_by_identity.get(choice.identity)
    if (
        record is None
        or record.source_id != choice.native_source_id
        or record.resolution is not choice.resolution
    ):
        raise ValueError("Traversal choice does not match a native occurrence")
    incidence = entry.incidences.get(
        (choice.walked_from_id, choice.identity, choice.walk_direction)
    )
    if incidence is None:
        raise ValueError("Traversal choice has no matching visited-node incidence")
    if (
        policy.direction != "bidirectional"
        and choice.walk_direction != policy.direction
    ):
        raise ValueError("Traversal walk direction contradicts policy")
    if policy.direction == "bidirectional" and choice.walk_direction != (
        "forward" if choice.walked_from_id == record.source_id else "reverse"
    ):
        raise ValueError("Traversal violates bidirectional forward preference")
    if record.identity[0] not in policy.kinds:
        expected = "kind_excluded"
    elif record.resolution is Resolution.UNRESOLVED:
        expected = "unresolved"
    elif (
        record.resolution is Resolution.UNCERTAIN
        and policy.uncertainty == "resolved_only"
    ):
        expected = "uncertain_excluded"
    elif record.resolution is Resolution.UNCERTAIN and choice.candidate_ordinal is None:
        expected = "candidates_opened"
    else:
        if record.resolution is Resolution.RESOLVED:
            endpoint = record.selected
        else:
            ordinal = choice.candidate_ordinal
            if ordinal is None or ordinal >= len(record.candidates):
                raise ValueError("Native candidate ordinal does not exist")
            endpoint = record.candidates[ordinal]
        if choice.native_target_id != endpoint.node_id:
            raise ValueError("Native target disagrees with original candidate ordinal")
        if (
            choice.walk_direction == "reverse"
            and endpoint.node_id != choice.walked_from_id
        ):
            raise ValueError(
                "Reverse choice is not associated with this incoming incidence"
            )
        if endpoint.node_id is None:
            expected = "unavailable_endpoint"
        else:
            destination = (
                endpoint.node_id
                if choice.walk_direction == "forward"
                else record.source_id
            )
            if choice.walked_destination_id != destination:
                raise ValueError("Walked destination disagrees with native endpoints")
            if destination == choice.walked_from_id:
                expected = "self_loop"
            elif choice.outcome in (
                "discovered",
                "shallower_revisit",
                "already_discovered",
                "node_budget_blocked",
            ):
                return record  # Existence/compatibility does NOT prove visited history.
            else:
                raise ValueError("Invalid concrete endpoint outcome")
    if choice.outcome != expected:
        raise ValueError("Traversal outcome contradicts native choice/policy")
    return record


def validate_traversal_choice_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    index: AdjacencyIndexV1,
    choice: TraversalChoiceV1,
    *,
    policy: TraversalPolicyV1,
) -> TopologyRecordV1:
    from src.knowledge_graph.traversal import TraversalPolicyV1

    _exact(choice, TraversalChoiceV1)
    _exact(policy, TraversalPolicyV1)
    entry = _require_index(scope, admission, index)
    if choice.binding != _admission(scope, admission).info.binding:
        raise ValueError("Traversal choice artifact binding mismatch")
    return _validate_choice(entry, choice, policy)


def _joined_event(scope, admission, event, expected_binding, expected_choice):
    _exact(event, TraversalEventRefV1)
    _exact(expected_binding, ArtifactBindingV1)
    if expected_choice is not None:
        _exact(expected_choice, TraversalChoiceV1)
    lookup_issued_admission_v1(scope, admission, expected_binding=expected_binding)
    issued = _require_result(scope, admission, event.result)
    step = event.result.steps[event.step_ordinal]
    choice = _choice_from_step(event.result, step)
    if expected_choice is not None and choice != expected_choice:
        raise ValueError("Expected choice differs from the exact issued event")
    indexed = _require_index(scope, admission, issued.index)
    _validate_choice(indexed, choice, event.result.policy)
    rank = indexed.native_ranks.get(choice.identity)
    if rank is None:
        raise RuntimeError("Issued event references a missing native occurrence")
    record = _admission(scope, admission).graph.content.records[rank]
    if record.identity != choice.identity:
        raise RuntimeError("Issued event native occurrence rank is inconsistent")
    return choice, record


def get_traversal_event_site_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    event: TraversalEventRefV1,
    *,
    expected_binding: ArtifactBindingV1,
    expected_choice: TraversalChoiceV1 | None = None,
) -> TraversalEventSiteV1:
    choice, record = _joined_event(
        scope, admission, event, expected_binding, expected_choice
    )
    return TraversalEventSiteV1(
        event,
        choice,
        TopologySiteV1(
            record.identity,
            record.site,
            record.source_owner_id,
            record.definition_symbol_id,
        ),
    )


def get_traversal_event_evidence_v1(
    scope: AdmissionScopeV1,
    admission: AdmissionHandleV1,
    event: TraversalEventRefV1,
    *,
    expected_binding: ArtifactBindingV1,
    expected_choice: TraversalChoiceV1 | None = None,
) -> TraversalEventEvidenceV1:
    choice, record = _joined_event(
        scope, admission, event, expected_binding, expected_choice
    )
    return TraversalEventEvidenceV1(event, choice, record)
