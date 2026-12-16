"""Project issued execution evidence and select B4 chunks from detached inputs."""

from src.knowledge_graph import admission as s6
from src.retrieval.native_b3 import select_b3_chunks
from src.retrieval.native_contracts import (
    B3SelectionResult,
    B4SelectionDiagnostics,
    B4SelectionResult,
    CommonInput,
    EvidenceDetail,
    GuardDetail,
    GuardEvent,
    GuardInput,
    GuardRequest,
    LiveTrace,
)
from src.retrieval.native_traversal import (
    CommonProjection,
    M3Resources,
    _base_event,
    _rank_ordered_requests,
)


def _execution_detail(ordinal, occurrence, conditions, file_slots):
    context = occurrence.context
    chain = context.execution_guards
    if chain is None:
        state = "unknown"
    elif chain:
        state = "known"
    else:
        state = "known_empty"

    requests = []
    details = []
    for position, guard in enumerate(chain or ()):
        syntax = conditions.get(guard.condition)
        if syntax is None or syntax.identity[0] != occurrence.site.file_id:
            raise ValueError(
                "Execution guard has no matching condition at the occurrence file"
            )
        slot = file_slots[syntax.identity[0]]
        requests.append(
            GuardRequest(
                ordinal,
                position,
                syntax.identity,
                guard.branch,
                "condition_header",
                slot,
                syntax.header.span.to_location(),
            )
        )
        transition = guard.transition
        if transition is not None:
            if transition.next_condition is not None:
                following = conditions.get(transition.next_condition)
                if following is None or following.header != transition.header:
                    raise ValueError(
                        "Elif transition disagrees with the next condition"
                    )
            requests.append(
                GuardRequest(
                    ordinal,
                    position,
                    syntax.identity,
                    guard.branch,
                    "transition_header",
                    slot,
                    transition.header.span.to_location(),
                )
            )
        details.append(
            GuardDetail(
                ordinal,
                position,
                syntax.identity,
                guard.branch,
                syntax.header_keyword,
                syntax.header,
                transition,
            )
        )

    call = occurrence.call
    evidence = EvidenceDetail(
        ordinal,
        context.execution_context,
        state,
        context.producer_limitations,
        context.verification_limitations,
        occurrence.native_target_text,
        call.source if call else None,
        call.callee if call else None,
        call.selector.text if call else None,
        tuple(details),
    )
    return GuardEvent(ordinal, state, tuple(requests)), evidence


def project_b4_guards(
    projection: CommonProjection,
    resources: M3Resources,
    *,
    produced: s6.AuthorizedProducerRunV1,
    expected_binding: s6.ArtifactBindingV1,
) -> tuple[GuardInput, tuple[EvidenceDetail, ...]]:
    """Borrow the live M3 result and receipt. The caller retains all cleanup duties."""
    if type(projection) is not CommonProjection or type(resources) is not M3Resources:
        raise TypeError("Expected M3 projection and resources")
    result = resources.result
    trace = projection.live_trace
    if (
        type(trace) is not LiveTrace
        or type(projection.common_input) is not CommonInput
        or type(expected_binding) is not s6.ArtifactBindingV1
    ):
        raise TypeError(
            "Expected an exact live trace, common input and artifact binding"
        )
    if trace.result is not result:
        raise ValueError("Expected the original M3 traversal result")
    scope, handle = resources.admission.scope, resources.admission.handle
    s6._owned_scope(resources.authority, scope)
    s6.lookup_issued_admission_v1(scope, handle, expected_binding=expected_binding)
    # Event joins cannot validate issuance on an empty trace. Use S6's own
    # lifetime check, which also identifies the index that issued this result.
    if s6._require_result(scope, handle, result).index is not resources.index:
        raise ValueError("M3 index differs from the issued result index")
    graph = s6.get_producer_output_v1(resources.authority, produced)
    content = graph.content
    if (
        s6.ArtifactBindingV1(
            content.revision,
            content.contract,
            graph.fingerprint_policy,
            graph.fingerprint,
        )
        != expected_binding
    ):
        raise ValueError("Producer artifact binding differs from the expected binding")
    file_slots = {file.file_id: slot for slot, file in enumerate(content.files)}
    conditions = {syntax.identity: syntax for syntax in content.conditions}
    symbols = {symbol.symbol_id: symbol for symbol in content.symbols}
    occurrences = {row.identity: row for row in content.records}
    guards = []
    evidence = []
    for ref, step, record, base in zip(
        trace.refs,
        result.steps,
        projection.event_records,
        projection.common_input.events,
        strict=True,
    ):
        visit = result.visits[step.from_visit]
        if (
            record.event,
            record.from_visit,
            record.to_visit,
            record.seed_id,
            record.from_depth,
        ) != (
            ref.step_ordinal,
            step.from_visit,
            step.to_visit,
            visit.seed_id,
            visit.depth,
        ):
            raise ValueError("Event history differs from the issued trace")
        expected_choice = s6.TraversalChoiceV1(
            expected_binding,
            record.identity,
            record.candidate_ordinal,
            record.native_source_id,
            record.native_target_id,
            record.walk_direction,
            record.walked_from_id,
            record.walked_destination_id,
            record.resolution,
            record.outcome,
        )
        joined = s6.get_traversal_event_site_v1(
            scope,
            handle,
            ref,
            expected_binding=expected_binding,
            expected_choice=expected_choice,
        )
        if (
            joined.site.site != record.physical_site
            or joined.site.definition_symbol_id != record.definition_symbol_id
            or base
            != _base_event(record, resources.index.node_by_id, symbols, file_slots)
        ):
            raise ValueError(
                "Common projection differs from the authorized site or requests"
            )
        if base.disposition != "eligible":
            guards.append(GuardEvent(record.event, "excluded", ()))
            continue
        full = s6.get_traversal_event_evidence_v1(
            scope,
            handle,
            ref,
            expected_binding=expected_binding,
            expected_choice=joined.choice,
        )
        occurrence = full.occurrence
        if (
            full.event is not ref
            or full.choice != joined.choice
            or occurrence.identity != record.identity
            or occurrence.site != joined.site.site
        ):
            raise ValueError("Occurrence evidence differs from the joined event")
        guard_event, detail = _execution_detail(
            record.event, occurrence, conditions, file_slots
        )
        # A different guard from the same file can also resolve in the inventory.
        # Require the original occurrence's complete association before publishing.
        if occurrence != occurrences[record.identity]:
            raise ValueError("Joined occurrence differs from the authorized artifact")
        guards.append(guard_event)
        evidence.append(detail)
    return GuardInput(tuple(guards)), tuple(evidence)


def _ordered_requests(common, guards):
    for base, guard in zip(common.events, guards.events, strict=True):
        if base.event != guard.event or (base.disposition != "eligible") != (
            guard.state == "excluded"
        ):
            raise ValueError(
                "Guard event alignment or eligibility differs from the common event"
            )
        if base.disposition == "eligible":
            site, *definitions = base.requests
            yield site
            for request in guard.requests:
                if (
                    request.file_slot != site.file_slot
                    or request.span.file_id != site.span.file_id
                ):
                    raise ValueError("Guard file slot differs from the physical site")
                yield request
            yield from definitions


def select_b4_chunks(
    common: CommonInput, guards: GuardInput, *, selection_budget: int
) -> B4SelectionResult:
    """Rank common and execution-header requests in one ordered, budgeted pass."""
    if type(common) is not CommonInput or type(guards) is not GuardInput:
        raise TypeError("Expected exact CommonInput and GuardInput")
    links, ranked = _rank_ordered_requests(
        common.buckets, _ordered_requests(common, guards), selection_budget
    )
    return B4SelectionResult(
        ranked, B4SelectionDiagnostics(common.events, guards.events, links)
    )


def select_matched_chunks(
    common: CommonInput, guards: GuardInput, *, selection_budget: int
) -> tuple[B3SelectionResult, B4SelectionResult]:
    """Run both detached selectors on the same common projection and distinct-chunk cap."""
    return (
        select_b3_chunks(common, selection_budget=selection_budget),
        select_b4_chunks(common, guards, selection_budget=selection_budget),
    )
