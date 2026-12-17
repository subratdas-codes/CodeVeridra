"""Trusted M3 orchestration, common topology projection and window primitives."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from src.knowledge_graph.adjacency import (
    AdjacencyIndexV1,
    IndexLimitsV1,
    build_adjacency_index_v1,
    release_adjacency_index_v1,
)
from src.knowledge_graph.admission import (
    AdmissionScopeLimitsV1,
    ArtifactBindingV1,
    AuthorizedProducerRunV1,
    TraversalEventRefV1,
    TrustedAdmissionAuthorityV1,
    get_producer_output_v1,
    get_traversal_event_site_v1,
    release_traversal_result_v1,
)
from src.knowledge_graph.consumer_contract import LocationV1, UntrustedGraphEvidenceV1
from src.knowledge_graph.traversal import (
    TraversalBudgetV1,
    TraversalPolicyV1,
    TraversalResultV1,
    expand_neighborhood_v1,
)
from src.retrieval.native_adapter import (
    AdmissionResources,
    ValidatedCorpus,
    cleanup_m2_resources,
    validate_admission_and_corpus,
)
from src.retrieval.native_contracts import (
    BaseEvent,
    BaseRequest,
    CommonInput,
    EventRecord,
    Link,
    LiveTrace,
    OccurrenceRecord,
    RankedChunk,
    Window,
)
from src.schemas.generation import UserQuery
from src.schemas.graph import NodeKind, Resolution
from src.schemas.repository import SourceID
from src.schemas.retrieval import CodeChunk


@dataclass(frozen=True, slots=True)
class M3Resources:
    """The owned admission, adjacency index and issued BFS result."""

    authority: TrustedAdmissionAuthorityV1
    admission: AdmissionResources
    index: AdjacencyIndexV1
    result: TraversalResultV1
    _corpus: ValidatedCorpus | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


@dataclass(frozen=True, slots=True)
class CommonProjection:
    """Trusted local trace and common topology. CommonInput is the selector boundary."""

    live_trace: LiveTrace
    common_input: CommonInput
    inventory: tuple[OccurrenceRecord, ...]
    event_records: tuple[EventRecord, ...]


def _base_event(event, nodes, symbols, slots):
    i = event.event
    if event.outcome in ("kind_excluded", "uncertain_excluded", "node_budget_blocked"):
        disposition = (
            "node_limit"
            if event.outcome == "node_budget_blocked"
            else "policy_excluded"
        )
        return BaseEvent(i, event.outcome, disposition, "excluded", ())

    site = event.physical_site
    requests = [BaseRequest(i, "site", None, slots[site.file_id], site)]

    def definition(role, symbol_id):
        loc = symbols[symbol_id].location
        anchor = LocationV1(loc.file_id, loc.start_line, loc.start_line)
        return BaseRequest(i, role, symbol_id, slots[loc.file_id], anchor)

    if event.definition_symbol_id is not None:
        requests.append(definition("occurrence_definition", event.definition_symbol_id))

    dest = event.walked_destination_id
    if dest is None:
        state = "no_walked_endpoint"
    elif event.resolution is Resolution.UNCERTAIN:
        state = "uncertain"
    elif nodes[dest].kind is NodeKind.FILE:
        state = "file_endpoint"
    else:
        # S6's other node kind is SYMBOL. Its node ID is its backing symbol ID.
        requests.append(definition("destination_definition", dest))
        state = "requested"
    return BaseEvent(i, event.outcome, "eligible", state, tuple(requests))


def _project(resources, graph, corpus, binding):
    result = resources.result
    refs = tuple(TraversalEventRefV1(result, step.ordinal) for step in result.steps)
    trace = LiveTrace(result, refs)
    symbols = {s.symbol_id: s for s in graph.content.symbols}
    seen = defaultdict(list)
    events = []
    base_events = []
    for ref, step in zip(refs, result.steps, strict=True):
        joined = get_traversal_event_site_v1(
            resources.admission.scope,
            resources.admission.handle,
            ref,
            expected_binding=binding,
        )
        choice = joined.choice
        visit = result.visits[step.from_visit]
        event = EventRecord(
            step.ordinal,
            choice.identity,
            choice.candidate_ordinal,
            choice.native_source_id,
            choice.native_target_id,
            choice.walk_direction,
            choice.walked_from_id,
            choice.walked_destination_id,
            choice.resolution,
            choice.outcome,
            step.from_visit,
            step.to_visit,
            visit.seed_id,
            visit.depth,
            joined.site.site,
            joined.site.definition_symbol_id,
        )
        events.append(event)
        base_events.append(
            _base_event(event, resources.index.node_by_id, symbols, corpus.file_slots)
        )
        seen[event.identity].append(event.event)

    inventory = []
    projected = set(graph.content.projected_identities)
    omitted = set(graph.content.omitted_identities)
    for record in graph.content.records:
        identity = record.identity
        shared = record.shared_value is not None
        if (identity in projected) != shared or (identity in omitted) == shared:
            raise ValueError("Inconsistent native occurrence partition")
        inventory.append(
            OccurrenceRecord(
                identity,
                "projected" if shared else "shared_omitted",
                record.nonrepresentable_reasons,
                tuple(seen[identity]),
            )
        )
    return CommonProjection(
        trace,
        CommonInput(corpus.windows_by_slot, tuple(base_events)),
        tuple(inventory),
        tuple(events),
    )


def _find_minimum_cover(
    request_span: LocationV1, windows: tuple[Window, ...]
) -> Window | None:
    """Select by complete same-file containment, inclusive length, start and ID."""
    return min(
        (
            w
            for w in windows
            if w.location.file_id == request_span.file_id
            and w.location.start_line <= request_span.start_line
            and w.location.end_line >= request_span.end_line
        ),
        key=lambda w: (
            w.location.end_line - w.location.start_line + 1,
            w.location.start_line,
            w.chunk_id,
        ),
        default=None,
    )


def _build_links_and_ranking(
    common: CommonInput, selection_budget: int
) -> tuple[tuple[Link, ...], tuple[RankedChunk, ...]]:
    """Account for every offered common request, even after the distinct-chunk cap."""
    requests = (q for event in common.events for q in event.requests)
    return _rank_ordered_requests(common.buckets, requests, selection_budget)


def _rank_ordered_requests(buckets, requests, selection_budget):
    """Apply one distinct-chunk cap to the supplied request order."""
    if type(selection_budget) is not int or selection_budget < 0:
        raise ValueError("Selection budget must be a nonnegative exact integer")
    ranks = {}
    ranked = []
    links = []
    for q in requests:
        best = _find_minimum_cover(q.span, buckets[q.file_slot])
        if best is None:
            links.append(Link(q, "missing_cover", None, None))
            continue
        rank = ranks.get(best.chunk_id)
        if rank is None:
            if len(ranked) == selection_budget:
                links.append(Link(q, "selection_budget_excluded", best, None))
                continue
            rank = len(ranked) + 1
            ranks[best.chunk_id] = rank
            ranked.append(RankedChunk(rank, best))
        links.append(Link(q, "selected", best, rank))
    return tuple(links), tuple(ranked)


def _release(authority, admission, index, result, primary=None):
    failures = []
    releases = []
    if result is not None:
        releases.append(
            (
                "result release",
                release_traversal_result_v1,
                (admission.scope, admission.handle, result),
            )
        )
    if index is not None:
        releases.append(
            (
                "index release",
                release_adjacency_index_v1,
                (admission.scope, admission.handle, index),
            )
        )
    releases.append(("scope close", cleanup_m2_resources, (admission, authority)))
    for name, release, args in releases:
        try:
            release(*args)
        except BaseException as exc:  # noqa: BLE001 - continue releasing dependencies through interruptions
            failures.append((name, exc))
    if failures:
        cleanup_only = primary is None
        if cleanup_only:
            _, primary = failures.pop(0)
        for name, exc in failures:
            primary.add_note(f"{name} also failed: {exc!r}")
        if cleanup_only:
            raise primary


def cleanup_m3_resources(resources: M3Resources) -> None:
    """Release an owned successful call once, in result/index/scope order."""
    _release(
        resources.authority, resources.admission, resources.index, resources.result
    )


def execute_common_traversal_and_project(
    *,
    authority: TrustedAdmissionAuthorityV1,
    produced: AuthorizedProducerRunV1,
    expected_binding: ArtifactBindingV1,
    candidate: UntrustedGraphEvidenceV1 | None,
    query: UserQuery,
    chunks: tuple[CodeChunk, ...],
    seeds: tuple[SourceID, ...],
    scope_limits: AdmissionScopeLimitsV1,
    index_limits: IndexLimitsV1,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
) -> tuple[CommonProjection, M3Resources]:
    """Validate the batch through M2, expand once, and transfer live resources to the caller."""
    index = result = None
    corpus, admission = validate_admission_and_corpus(
        authority=authority,
        produced=produced,
        expected_binding=expected_binding,
        candidate=candidate,
        query=query,
        chunks=chunks,
        scope_limits=scope_limits,
    )
    try:
        graph = get_producer_output_v1(authority, produced)
        index = build_adjacency_index_v1(
            admission.scope, admission.handle, limits=index_limits
        )
        if index.binding != expected_binding:
            raise ValueError("Index binding differs from the admitted artifact")
        result = expand_neighborhood_v1(
            admission.scope,
            admission.handle,
            index,
            seeds,
            policy=policy,
            budget=budget,
        )
        if result.binding != expected_binding:
            raise ValueError("Traversal binding differs from the admitted artifact")
        resources = M3Resources(authority, admission, index, result, _corpus=corpus)
        return _project(resources, graph, corpus, expected_binding), resources
    except BaseException as primary:
        _release(authority, admission, index, result, primary)
        raise
