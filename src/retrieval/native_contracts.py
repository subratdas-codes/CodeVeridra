"""M1 immutable native retrieval contracts. Validation checks supplied structure.

These records form an architectural boundary within cooperating Python code.
They do not provide OS isolation, admission authority or source authentication.
LiveTrace is process-local. All fields reachable from NativeD5Handoff are values.

Future public signatures (documentation only, HF2 section 3):

    def retrieve_native_pair(
        *, authority: TrustedAdmissionAuthorityV1, produced: AuthorizedProducerRunV1,
        expected_binding: ArtifactBindingV1, candidate: UntrustedGraphEvidenceV1 | None,
        query: UserQuery, seeds: tuple[SourceID, ...], chunks: tuple[CodeChunk, ...],
        scope_limits: AdmissionScopeLimitsV1, index_limits: IndexLimitsV1,
        policy: TraversalPolicyV1, budget: TraversalBudgetV1, selection_budget: int,
    ) -> NativeD5Handoff: ...

    def select_b3_chunks(
        common: CommonInput, *, selection_budget: int,
    ) -> B3SelectionResult: ...

    def select_b4_chunks(
        common: CommonInput, guards: GuardInput, *, selection_budget: int,
    ) -> B4SelectionResult: ...
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar, get_args
from uuid import UUID

from pydantic import TypeAdapter

from src.knowledge_graph.admission import (
    ArtifactBindingV1,
    StepOutcomeV1,
    TopologySiteV1,
    TraversalEventRefV1,
    WalkDirection,
)
from src.knowledge_graph.consumer_contract import (
    ConditionIdentity,
    FileV1,
    GuardEvidenceV1,
    LocationV1,
    RelationshipIdentity,
    SourceFragmentV1,
    TransitionEvidenceV1,
    validate_condition_identity_v1,
    validate_relationship_identity_v1,
)
from src.knowledge_graph.traversal import (
    LimitCodeV1,
    TerminationV1,
    TraversalBudgetV1,
    TraversalCountersV1,
    TraversalPolicyV1,
    TraversalResultV1,
    TraversalStepV1,
)
from src.schemas.code import BranchKind
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import SourceID

_source_ids = TypeAdapter(SourceID)
BaseRole = Literal["site", "occurrence_definition", "destination_definition"]
GuardRole = Literal["condition_header", "transition_header"]
Disposition = Literal["eligible", "policy_excluded", "node_limit"]
DefinitionState = Literal[
    "requested", "file_endpoint", "no_walked_endpoint", "uncertain", "excluded"
]
ExecutionState = Literal["known", "known_empty", "unknown"]
GuardState = Literal["known", "known_empty", "unknown", "excluded"]
LinkStatus = Literal["selected", "missing_cover", "selection_budget_excluded"]
Projection = Literal["projected", "shared_omitted"]


def _exact(value, cls):
    if type(value) is not cls:
        raise TypeError(f"Expected exact {cls.__name__}")


def _items(values, cls):
    _exact(values, tuple)
    for value in values:
        _exact(value, cls)


def _integer(value, minimum=0):
    _exact(value, int)
    if value < minimum:
        raise ValueError(f"Expected integer >= {minimum}")


def _literal(value, allowed):
    _exact(value, str)
    if value not in allowed:
        raise ValueError(f"Unsupported literal {value!r}")


def _source_id(value):
    _exact(value, str)
    _source_ids.validate_python(value)


def _ordered_events(events, cls):
    _items(events, cls)
    if any(event.event != ordinal for ordinal, event in enumerate(events)):
        raise ValueError("Event ordinals must be contiguous from zero")


@dataclass(frozen=True, slots=True)
class LiveTrace:
    result: TraversalResultV1
    refs: tuple[TraversalEventRefV1, ...]

    def __post_init__(self):
        _exact(self.result, TraversalResultV1)
        _items(self.refs, TraversalEventRefV1)
        if len(self.refs) != len(self.result.steps) or any(
            ref.result is not self.result or ref.step_ordinal != i
            for i, ref in enumerate(self.refs)
        ):
            raise ValueError("Expected one reference per step of this result")


@dataclass(frozen=True, slots=True)
class Window:
    chunk_id: SourceID
    location: LocationV1

    def __post_init__(self):
        _source_id(self.chunk_id)
        _exact(self.location, LocationV1)


@dataclass(frozen=True, slots=True)
class BaseRequest:
    event: int
    role: BaseRole
    symbol_id: SourceID | None
    file_slot: int
    span: LocationV1

    def __post_init__(self):
        _integer(self.event)
        _integer(self.file_slot)
        _literal(self.role, get_args(BaseRole))
        _exact(self.span, LocationV1)
        if (self.role == "site") != (self.symbol_id is None):
            raise ValueError("Only a definition request identifies a symbol")
        if self.symbol_id is not None:
            _source_id(self.symbol_id)
            if self.span.start_line != self.span.end_line:
                raise ValueError("Expected a single definition anchor line")


@dataclass(frozen=True, slots=True)
class BaseEvent:
    event: int
    outcome: StepOutcomeV1
    disposition: Disposition
    definition_state: DefinitionState
    requests: tuple[BaseRequest, ...]

    def __post_init__(self):
        _integer(self.event)
        _literal(self.outcome, get_args(StepOutcomeV1))
        _literal(self.disposition, get_args(Disposition))
        _literal(self.definition_state, get_args(DefinitionState))
        _items(self.requests, BaseRequest)
        expected = {
            "kind_excluded": "policy_excluded",
            "uncertain_excluded": "policy_excluded",
            "node_budget_blocked": "node_limit",
        }.get(self.outcome, "eligible")
        if self.disposition != expected:
            raise ValueError("Disposition contradicts native outcome")
        if self.disposition != "eligible":
            if self.requests or self.definition_state != "excluded":
                raise ValueError("Excluded event offers no requests")
            return
        roles = tuple(q.role for q in self.requests)
        if (
            not roles
            or roles[0] != "site"
            or roles != tuple(r for r in get_args(BaseRole) if r in roles)
        ):
            raise ValueError("Expected one site followed by ordered definition roles")
        if any(q.event != self.event for q in self.requests):
            raise ValueError("Request belongs to a different event")
        no_endpoint = self.outcome in (
            "unresolved",
            "unavailable_endpoint",
            "candidates_opened",
        )
        if (
            self.definition_state == "excluded"
            or (self.definition_state == "no_walked_endpoint") != no_endpoint
            or (self.definition_state == "requested")
            != ("destination_definition" in roles)
        ):
            raise ValueError("Destination state contradicts event or requests")


@dataclass(frozen=True, slots=True)
class CommonInput:
    buckets: tuple[tuple[Window, ...], ...]
    events: tuple[BaseEvent, ...]

    def __post_init__(self):
        _items(self.buckets, tuple)
        _ordered_events(self.events, BaseEvent)
        file_slots = {}
        chunk_ids = set()
        for slot, bucket in enumerate(self.buckets):
            _items(bucket, Window)
            for window in bucket:
                if window.chunk_id in chunk_ids:
                    raise ValueError("Duplicate chunk window")
                chunk_ids.add(window.chunk_id)
                _bind_slot(file_slots, slot, window.location.file_id)
        for event in self.events:
            for q in event.requests:
                if q.file_slot >= len(self.buckets):
                    raise ValueError("Unknown file slot")
                _bind_slot(file_slots, q.file_slot, q.span.file_id)
        if len(set(file_slots.values())) != len(file_slots):
            raise ValueError("One file cannot occupy multiple slots")


def _bind_slot(slots, slot, file_id):
    if slots.setdefault(slot, file_id) != file_id:
        raise ValueError("File slot identifies different files")


@dataclass(frozen=True, slots=True)
class GuardRequest:
    event: int
    position: int
    condition: ConditionIdentity
    branch: BranchKind
    role: GuardRole
    file_slot: int
    span: LocationV1

    def __post_init__(self):
        for value in (self.event, self.position, self.file_slot):
            _integer(value)
        validate_condition_identity_v1(self.condition)
        _exact(self.branch, BranchKind)
        _literal(self.role, get_args(GuardRole))
        _exact(self.span, LocationV1)
        if self.span.file_id != self.condition[0]:
            raise ValueError("Guard and span belong to different files")
        if self.role == "transition_header" and self.branch is not BranchKind.IF_FALSE:
            raise ValueError("Transition requires a false branch")


@dataclass(frozen=True, slots=True)
class GuardEvent:
    event: int
    state: GuardState
    requests: tuple[GuardRequest, ...]

    def __post_init__(self):
        _integer(self.event)
        _literal(self.state, get_args(GuardState))
        _items(self.requests, GuardRequest)
        if (self.state == "known") != bool(self.requests):
            raise ValueError("Only a known nonempty guard chain offers requests")
        next_position = 0
        previous = None
        for q in self.requests:
            if q.event != self.event:
                raise ValueError("Guard request belongs to a different event")
            if q.role == "condition_header":
                if q.position != next_position:
                    raise ValueError("Guard positions must be contiguous from zero")
                if previous is not None and (
                    q.file_slot != previous.file_slot
                    or q.condition[0] != previous.condition[0]
                    or q.condition[1] <= previous.condition[1]
                ):
                    raise ValueError("Expected ordered conditions in one source file")
                next_position += 1
            elif (
                previous is None
                or previous.role != "condition_header"
                or (q.condition, q.position, q.branch, q.file_slot)
                != (
                    previous.condition,
                    previous.position,
                    previous.branch,
                    previous.file_slot,
                )
            ):
                raise ValueError("Transition must follow its guard header")
            previous = q


@dataclass(frozen=True, slots=True)
class GuardInput:
    events: tuple[GuardEvent, ...]

    def __post_init__(self):
        _ordered_events(self.events, GuardEvent)


Q = TypeVar("Q", bound=BaseRequest | GuardRequest)


@dataclass(frozen=True, slots=True)
class Link(Generic[Q]):
    request: Q
    status: LinkStatus
    best: Window | None
    rank: int | None

    def __post_init__(self):
        if type(self.request) not in (BaseRequest, GuardRequest):
            raise TypeError("Expected a native span request")
        _literal(self.status, get_args(LinkStatus))
        if (self.status == "missing_cover") != (self.best is None):
            raise ValueError("Only a missing cover has a null best window")
        if (self.status == "selected") != (self.rank is not None):
            raise ValueError("Only a selected link has a rank")
        if self.rank is not None:
            _integer(self.rank, 1)
        if self.best is not None:
            _exact(self.best, Window)
            loc, span = self.best.location, self.request.span
            if (
                loc.file_id != span.file_id
                or loc.start_line > span.start_line
                or loc.end_line < span.end_line
            ):
                raise ValueError("Best window must cover the whole request")


@dataclass(frozen=True, slots=True)
class RankedChunk:
    rank: int
    window: Window

    def __post_init__(self):
        _integer(self.rank, 1)
        _exact(self.window, Window)


def _check_links(links, requests):
    _items(links, Link)
    if tuple(link.request for link in links) != tuple(requests):
        raise ValueError("Expected one ordered link for every offered request")


@dataclass(frozen=True, slots=True)
class B3SelectionDiagnostics:
    events: tuple[BaseEvent, ...]
    links: tuple[Link[BaseRequest], ...]

    def __post_init__(self):
        _ordered_events(self.events, BaseEvent)
        _check_links(self.links, (q for event in self.events for q in event.requests))


@dataclass(frozen=True, slots=True)
class B4SelectionDiagnostics:
    events: tuple[BaseEvent, ...]
    guard_events: tuple[GuardEvent, ...]
    links: tuple[Link[BaseRequest | GuardRequest], ...]

    def __post_init__(self):
        _ordered_events(self.events, BaseEvent)
        _ordered_events(self.guard_events, GuardEvent)
        requests = []
        for base, guard in zip(self.events, self.guard_events, strict=True):
            if (guard.state == "excluded") != (base.disposition != "eligible"):
                raise ValueError("Guard eligibility differs from its base event")
            requests.extend(base.requests[:1])
            requests.extend(guard.requests)
            requests.extend(base.requests[1:])
        _check_links(self.links, requests)


def _check_ranked(ranked, links):
    _items(ranked, RankedChunk)
    by_id = {}
    for rank, row in enumerate(ranked, 1):
        if row.rank != rank or row.window.chunk_id in by_id:
            raise ValueError("Expected unique chunk IDs and contiguous one-based ranks")
        by_id[row.window.chunk_id] = row
    linked = set()
    for link in links:
        if link.best is None:
            continue
        row = by_id.get(link.best.chunk_id)
        if link.status == "selected":
            if row is None or row.rank != link.rank or row.window != link.best:
                raise ValueError("Selected link disagrees with ranked window")
            linked.add(row.rank)
        elif row is not None:
            raise ValueError("A ranked chunk cannot be budget-excluded")
    if len(linked) != len(ranked):
        raise ValueError("Ranked window lacks a selected link")


@dataclass(frozen=True, slots=True)
class B3SelectionResult:
    ranked: tuple[RankedChunk, ...]
    diagnostics: B3SelectionDiagnostics

    def __post_init__(self):
        _exact(self.diagnostics, B3SelectionDiagnostics)
        _check_ranked(self.ranked, self.diagnostics.links)


@dataclass(frozen=True, slots=True)
class B4SelectionResult:
    ranked: tuple[RankedChunk, ...]
    diagnostics: B4SelectionDiagnostics

    def __post_init__(self):
        _exact(self.diagnostics, B4SelectionDiagnostics)
        _check_ranked(self.ranked, self.diagnostics.links)


@dataclass(frozen=True, slots=True)
class TraceSummary:
    algorithm: Literal["bfs"]
    seeds: tuple[SourceID, ...]
    policy: TraversalPolicyV1
    budget: TraversalBudgetV1
    counters: TraversalCountersV1
    termination: TerminationV1
    scope_exhausted: bool
    depth_boundary_reached: bool
    stopped_by: tuple[LimitCodeV1, ...]

    def __post_init__(self):
        _literal(self.algorithm, ("bfs",))
        _items(self.seeds, str)
        for seed in self.seeds:
            _source_id(seed)
        _exact(self.policy, TraversalPolicyV1)
        _exact(self.budget, TraversalBudgetV1)
        _exact(self.counters, TraversalCountersV1)
        _exact(self.scope_exhausted, bool)
        _exact(self.depth_boundary_reached, bool)
        _items(self.stopped_by, str)
        _literal(self.termination, get_args(TerminationV1))
        if (
            len(set(self.seeds)) != len(self.seeds)
            or len(self.seeds) != self.counters.effective_seeds
        ):
            raise ValueError("Seed inventory disagrees with effective seed count")
        if (
            self.counters.input_seeds > self.budget.max_seeds
            or self.counters.discovered_nodes > self.budget.max_discovered_nodes
            or self.counters.retained_steps
            > min(self.budget.max_retained_steps, self.budget.max_edge_examinations)
        ):
            raise ValueError("Reported traversal counters exceed their budget")
        if self.stopped_by not in (
            (),
            ("max_discovered_nodes",),
            ("max_edge_examinations",),
            ("max_retained_steps",),
            ("max_edge_examinations", "max_retained_steps"),
        ):
            raise ValueError("Invalid resource limit reasons")
        if self.stopped_by:
            expected = "resource_limit"
        else:
            expected = (
                "depth_scope_exhausted"
                if self.depth_boundary_reached
                else "frontier_exhausted"
            )
        if self.termination != expected or self.scope_exhausted != (
            not self.stopped_by
        ):
            raise ValueError("Inconsistent neighborhood termination")


@dataclass(frozen=True, slots=True)
class EventRecord:
    event: int
    identity: RelationshipIdentity
    candidate_ordinal: int | None
    native_source_id: SourceID
    native_target_id: SourceID | None
    walk_direction: WalkDirection
    walked_from_id: SourceID
    walked_destination_id: SourceID | None
    resolution: Resolution
    outcome: StepOutcomeV1
    from_visit: int
    to_visit: int | None
    seed_id: SourceID
    from_depth: int
    physical_site: LocationV1
    definition_symbol_id: SourceID | None

    def __post_init__(self):
        # Reuse S6's intrinsic shape checks without joining or executing a trace.
        TraversalStepV1(
            self.event,
            self.from_visit,
            self.identity,
            self.candidate_ordinal,
            self.native_source_id,
            self.native_target_id,
            self.walk_direction,
            self.walked_destination_id,
            self.to_visit,
            self.resolution,
            self.outcome,
        )
        TopologySiteV1(
            self.identity,
            self.physical_site,
            self.native_source_id,
            self.definition_symbol_id,
        )
        _source_id(self.seed_id)
        _source_id(self.walked_from_id)
        _integer(self.from_depth)
        if self.walk_direction == "forward":
            if (self.walked_from_id, self.walked_destination_id) != (
                self.native_source_id,
                self.native_target_id,
            ):
                raise ValueError("Forward walk disagrees with native endpoints")
        elif self.native_target_id is not None and (
            self.walked_from_id,
            self.walked_destination_id,
        ) != (self.native_target_id, self.native_source_id):
            raise ValueError("Reverse walk disagrees with native endpoints")
        if (self.walked_destination_id == self.walked_from_id) != (
            self.outcome == "self_loop"
        ):
            raise ValueError("Self-loop outcome disagrees with walked endpoints")


@dataclass(frozen=True, slots=True)
class OccurrenceRecord:
    identity: RelationshipIdentity
    projection: Projection
    nonrepresentable_reasons: tuple[str, ...]
    seen_events: tuple[int, ...]

    def __post_init__(self):
        validate_relationship_identity_v1(self.identity)
        _literal(self.projection, get_args(Projection))
        _items(self.nonrepresentable_reasons, str)
        if (self.projection == "shared_omitted") != bool(self.nonrepresentable_reasons):
            raise ValueError("Only shared omissions require reasons")
        _items(self.seen_events, int)
        previous = -1
        for ordinal in self.seen_events:
            if ordinal <= previous:
                raise ValueError(
                    "Seen event ordinals must be nonnegative and increasing"
                )
            previous = ordinal


@dataclass(frozen=True, slots=True)
class GuardDetail:
    event: int
    position: int
    condition: ConditionIdentity
    branch: BranchKind
    keyword: str
    header: SourceFragmentV1
    transition: TransitionEvidenceV1 | None

    def __post_init__(self):
        _integer(self.event)
        _integer(self.position)
        GuardEvidenceV1(self.condition, self.branch, self.transition)
        _literal(self.keyword, ("if", "elif"))
        _exact(self.header, SourceFragmentV1)
        if self.header.span.file_id != self.condition[0]:
            raise ValueError("Guard header belongs to a different file")


@dataclass(frozen=True, slots=True)
class EvidenceDetail:
    event: int
    execution_context: str
    execution_state: ExecutionState
    producer_limitations: tuple[str, ...]
    verification_limitations: tuple[str, ...]
    native_target_text: str
    call_source: SourceFragmentV1 | None
    callee: SourceFragmentV1 | None
    selector_text: str | None
    guards: tuple[GuardDetail, ...]

    def __post_init__(self):
        _integer(self.event)
        _literal(
            self.execution_context,
            ("module", "function_body", "class_body", "unsupported_anonymous_scope"),
        )
        _literal(self.execution_state, get_args(ExecutionState))
        _items(self.producer_limitations, str)
        _items(self.verification_limitations, str)
        _exact(self.native_target_text, str)
        _items(self.guards, GuardDetail)
        if (self.execution_state == "known") != bool(self.guards):
            raise ValueError("Guard details contradict execution state")
        if (self.execution_context == "unsupported_anonymous_scope") != (
            self.execution_state == "unknown"
        ):
            raise ValueError("Execution context disagrees with unknown guard state")
        if any(
            g.event != self.event or g.position != i for i, g in enumerate(self.guards)
        ):
            raise ValueError("Misindexed guard details")
        if self.call_source is None:
            if self.callee is not None or self.selector_text is not None:
                raise ValueError("Call provenance must be supplied together")
        else:
            _exact(self.call_source, SourceFragmentV1)
            _exact(self.callee, SourceFragmentV1)
            _exact(self.selector_text, str)
            call, callee = self.call_source.span, self.callee.span
            if call.file_id != callee.file_id or not (
                (call.start_line, call.start_byte_column)
                <= (callee.start_line, callee.start_byte_column)
                < (callee.end_line, callee.end_byte_column)
                <= (call.end_line, call.end_byte_column)
            ):
                raise ValueError("Callee must be inside the physical call fragment")


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: SourceID
    location: LocationV1
    chunker_version: str

    def __post_init__(self):
        _source_id(self.chunk_id)
        _exact(self.location, LocationV1)
        _exact(self.chunker_version, str)
        if not self.chunker_version.strip():
            raise ValueError("Chunker version is required")


@dataclass(frozen=True, slots=True)
class ModeRun:
    run_id: UUID
    scorer: str

    def __post_init__(self):
        _exact(self.run_id, UUID)
        _literal(self.scorer, ("d5.native-b3/2", "d5.native-b4/2"))


def _check_guard_detail(detail, guards, event):
    if detail.execution_state != guards.state:
        raise ValueError("Guard state differs from evidence")
    if (event.identity[0] is RelationKind.CALLS) != (detail.call_source is not None):
        raise ValueError("Call provenance disagrees with relationship kind")
    if detail.call_source is not None and (
        detail.call_source.span.to_location() != event.physical_site
        or detail.callee.span.file_id != event.physical_site.file_id
    ):
        raise ValueError("Call fragments disagree with event site")
    components = []
    for guard in detail.guards:
        if guard.condition[0] != event.physical_site.file_id:
            raise ValueError("Guard belongs to another occurrence file")
        key = (guard.position, guard.condition, guard.branch)
        components.append((*key, "condition_header", guard.header.span.to_location()))
        if guard.transition is not None:
            components.append(
                (*key, "transition_header", guard.transition.header.span.to_location())
            )
    if components != [
        (q.position, q.condition, q.branch, q.role, q.span) for q in guards.requests
    ]:
        raise ValueError("Guard request projection differs from detached details")


@dataclass(frozen=True, slots=True)
class NativeD5Handoff:
    version: Literal["d5.native-pair/2"]
    query_id: UUID
    binding: ArtifactBindingV1
    trace: TraceSummary
    selection_budget: int
    events: tuple[EventRecord, ...]
    inventory: tuple[OccurrenceRecord, ...]
    evidence: tuple[EvidenceDetail, ...]
    files: tuple[FileV1, ...]
    chunks: tuple[ChunkRecord, ...]
    b3_run: ModeRun
    b3: B3SelectionResult
    b4_run: ModeRun
    b4: B4SelectionResult

    def __post_init__(self):
        _literal(self.version, ("d5.native-pair/2",))
        _exact(self.query_id, UUID)
        _exact(self.binding, ArtifactBindingV1)
        _exact(self.trace, TraceSummary)
        _integer(self.selection_budget)
        _ordered_events(self.events, EventRecord)
        _items(self.inventory, OccurrenceRecord)
        _items(self.evidence, EvidenceDetail)
        _items(self.files, FileV1)
        _items(self.chunks, ChunkRecord)
        _exact(self.b3_run, ModeRun)
        _exact(self.b4_run, ModeRun)
        _exact(self.b3, B3SelectionResult)
        _exact(self.b4, B4SelectionResult)
        if self.b3_run.run_id == self.b4_run.run_id or (
            self.b3_run.scorer,
            self.b4_run.scorer,
        ) != ("d5.native-b3/2", "d5.native-b4/2"):
            raise ValueError("Expected distinct runs with their respective scorers")
        if self.b3.diagnostics.events != self.b4.diagnostics.events:
            raise ValueError("Arms disagree on common events or requests")
        common_links = (
            link
            for link in self.b4.diagnostics.links
            if type(link.request) is BaseRequest
        )
        if any(
            left.best != right.best
            for left, right in zip(self.b3.diagnostics.links, common_links, strict=True)
        ):
            raise ValueError("Common requests disagree on covering windows")
        if len(self.events) != self.trace.counters.retained_steps:
            raise ValueError("Detached event count differs from trace summary")
        files = {f.file_id: f for f in self.files}
        if len(files) != len(self.files) or any(
            f.revision != self.binding.revision for f in self.files
        ):
            raise ValueError("Duplicate file or mismatched revision")
        self._check_events(files)
        self._check_windows(files)

    def _check_events(self, files):
        seen = defaultdict(list)
        seeds = set(self.trace.seeds)
        evidence = iter(self.evidence)
        for event, base, guards in zip(
            self.events,
            self.b3.diagnostics.events,
            self.b4.diagnostics.guard_events,
            strict=True,
        ):
            seen[event.identity].append(event.event)
            file = files.get(event.physical_site.file_id)
            if file is None or event.physical_site.end_line > file.line_count:
                raise ValueError("Event references unknown or out-of-bounds file")
            if (
                base.outcome != event.outcome
                or event.outcome == "shallower_revisit"
                or event.seed_id not in seeds
                or event.from_visit >= self.trace.counters.retained_visits
                or (
                    event.to_visit is not None
                    and event.to_visit >= self.trace.counters.retained_visits
                )
            ):
                raise ValueError("Event differs from paired BFS trace summary")
            for q in (*base.requests, *guards.requests):
                if (
                    q.file_slot >= len(self.files)
                    or self.files[q.file_slot].file_id != q.span.file_id
                    or q.span.end_line > self.files[q.file_slot].line_count
                ):
                    raise ValueError(
                        "Request references an inconsistent file slot or span"
                    )
            if base.disposition != "eligible":
                continue
            if base.requests[0].span != event.physical_site:
                raise ValueError("Base site differs from native physical site")
            defined = tuple(
                q.symbol_id for q in base.requests if q.role == "occurrence_definition"
            )
            if defined != (
                ()
                if event.definition_symbol_id is None
                else (event.definition_symbol_id,)
            ):
                raise ValueError("Definition request differs from occurrence symbol")
            if (
                base.definition_state == "requested"
                and base.requests[-1].symbol_id != event.walked_destination_id
            ):
                raise ValueError("Definition request differs from walked destination")
            if (base.definition_state == "uncertain") != (
                event.walked_destination_id is not None
                and event.resolution is Resolution.UNCERTAIN
            ):
                raise ValueError("Destination state differs from native resolution")
            detail = next(evidence, None)
            if detail is None or detail.event != event.event:
                raise ValueError("Missing or misindexed event evidence")
            _check_guard_detail(detail, guards, event)
        if next(evidence, None) is not None:
            raise ValueError("Extra event evidence")
        identities = set()
        for record in self.inventory:
            if record.identity in identities or record.identity[1] not in files:
                raise ValueError("Invalid occurrence inventory")
            identities.add(record.identity)
            if record.seen_events != tuple(seen.pop(record.identity, ())):
                raise ValueError("Occurrence event provenance mismatch")
        if seen:
            raise ValueError("Event absent from occurrence inventory")

    def _check_windows(self, files):
        locations = {}
        for chunk in self.chunks:
            file = files.get(chunk.location.file_id)
            if (
                chunk.chunk_id in locations
                or file is None
                or chunk.location.end_line > file.line_count
            ):
                raise ValueError("Duplicate chunk or invalid chunk location")
            locations[chunk.chunk_id] = chunk.location
        for arm in (self.b3, self.b4):
            if len(arm.ranked) > self.selection_budget:
                raise ValueError("Arm exceeds matched selection budget")
            for link in arm.diagnostics.links:
                if (
                    link.best is not None
                    and locations.get(link.best.chunk_id) != link.best.location
                ):
                    raise ValueError("Linked window differs from chunk inventory")
                if (
                    link.status == "selection_budget_excluded"
                    and len(arm.ranked) < self.selection_budget
                ):
                    raise ValueError("Budget exclusion requires a full arm")
