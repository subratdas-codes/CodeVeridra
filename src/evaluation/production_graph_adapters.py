"""Matched offline B3 and B4 over issued native D5 topology and evidence joins."""

import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID, uuid4
from weakref import WeakValueDictionary

from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import Receipt, Stage
from src.evaluation.production_adapters import (
    ExactVectorIndex,
    OfflineDeadlineRunner,
    TextEncoder,
    TimedValue,
    chunker_binding_fingerprint,
    encoder_fingerprint,
    vector_index_fingerprint,
)
from src.evaluation.production_protocol import (
    GraphUsage,
    Invocation,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    PublicExecutionInput,
)
from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.admission import (
    AdmissionScopeLimitsV1,
    ArtifactBindingV1,
    AuthorizedProducerRunV1,
    TrustedAdmissionAuthorityV1,
    get_producer_output_v1,
)
from src.knowledge_graph.consumer_contract import UntrustedGraphEvidenceV1
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_b3, native_b4, native_traversal
from src.retrieval.native_contracts import (
    B3SelectionResult,
    B4SelectionResult,
    EventRecord,
    EvidenceDetail,
    ModeRun,
    OccurrenceRecord,
    TraceSummary,
)
from src.schemas.generation import UserQuery
from src.schemas.repository import SourceFile, SourceID
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_retrieval_runs,
)


@dataclass(frozen=True, slots=True)
class GraphAttempt:
    invocation: Invocation
    receipt: PhysicalReceipt | None
    elapsed_ns: int
    outcome: str


@dataclass(frozen=True, slots=True, weakref_slot=True)
class OfflineGraphRun:
    case_id: str
    arm: RagArm
    plan_fingerprint: str
    index_fingerprint: str
    chunker_fingerprint: str
    query_json: str
    binding: ArtifactBindingV1
    trace: TraceSummary | None
    events: tuple[EventRecord, ...]
    occurrences: tuple[OccurrenceRecord, ...]
    selection: B3SelectionResult | B4SelectionResult | None
    guard_evidence: tuple[EvidenceDetail, ...]
    run: ModeRun | None
    selected_chunk_json: tuple[str, ...]
    attempts: tuple[GraphAttempt, ...]
    failure: str | None

    @property
    def query(self) -> UserQuery:
        return UserQuery.model_validate_json(self.query_json)

    @property
    def hits(self) -> tuple[RetrievalResult, ...]:
        if self.selection is None or self.run is None:
            return ()
        return tuple(
            RetrievalResult(
                query_id=self.query.query_id,
                run_id=self.run.run_id,
                chunk_id=row.window.chunk_id,
                method=RetrievalMethod.GRAPH,
                scorer=self.run.scorer,
                rank=row.rank,
                raw_score=None,
            )
            for row in self.selection.ranked
        )


_ISSUED_RUNS: WeakValueDictionary[UUID, OfflineGraphRun] = WeakValueDictionary()


def require_issued_graph_run(run: OfflineGraphRun) -> None:
    """Only live offline outputs may back a scoped batch in this process."""
    if (
        type(run) is not OfflineGraphRun
        or run.run is None
        or _ISSUED_RUNS.get(run.run.run_id) is not run
    ):
        raise ValueError("expected an issued native graph run")


def validate_matched_graph_runs(b3: OfflineGraphRun, b4: OfflineGraphRun) -> None:
    """Compare independently issued topology without equating traversal capabilities."""
    require_issued_graph_run(b3)
    require_issued_graph_run(b4)
    if (
        b3.arm is not RagArm.GRAPH
        or b4.arm is not RagArm.GUARDED
        or b3.run.run_id == b4.run.run_id
        or b3.plan_fingerprint != b4.plan_fingerprint
        or (b3.case_id, b3.query, b3.binding, b3.trace, b3.events, b3.occurrences)
        != (b4.case_id, b4.query, b4.binding, b4.trace, b4.events, b4.occurrences)
        or b3.guard_evidence
    ):
        raise ValueError("B3 and B4 do not share the approved topology comparison")


def _seed_order(
    query_id: UUID,
    fused: tuple[RetrievalResult, ...],
    chunks: Mapping[SourceID, CodeChunk],
    cap: int,
    symbols,
) -> tuple[SourceID, ...]:
    if type(fused) is not tuple:
        raise ValueError("expected one immutable fused ranking")
    hits = tuple(RetrievalResult.model_validate(hit.model_dump()) for hit in fused)
    validate_retrieval_runs(hits, chunks=chunks)
    if any(
        hit.query_id != query_id
        or hit.method is not RetrievalMethod.RRF
        or hit.run_id != hits[0].run_id
        for hit in hits
    ):
        raise ValueError("expected a single fused run for the registered query")
    symbols_by_file = defaultdict(list)
    for symbol in symbols:
        symbols_by_file[symbol.location.file_id].append(symbol)
    seeds = {}
    for hit in sorted(hits, key=lambda row: row.rank):
        span = chunks[hit.chunk_id].location
        overlaps = [
            symbol
            for symbol in symbols_by_file[span.file_id]
            if symbol.location.start_line <= span.end_line
            and span.start_line <= symbol.location.end_line
        ]
        best = min(
            overlaps,
            key=lambda symbol: (
                abs(span.start_line - symbol.location.start_line),
                symbol.location.end_line - symbol.location.start_line,
                symbol.symbol_id,
            ),
            default=None,
        )
        seeds.setdefault(best.symbol_id if best is not None else span.file_id, None)
    return tuple(seeds)[:cap]


def retrieve_graph_offline(
    plan: ProductionExecutionPlan,
    case_id: str,
    arm: RagArm,
    *,
    authority: TrustedAdmissionAuthorityV1,
    produced: AuthorizedProducerRunV1,
    binding: ArtifactBindingV1,
    candidate: UntrustedGraphEvidenceV1 | None,
    fused: tuple[RetrievalResult, ...],
    chunks: Mapping[SourceID, CodeChunk],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    index: ExactVectorIndex,
    encoder: TextEncoder,
    chunker_descriptor: str,
    scope_limits: AdmissionScopeLimitsV1,
    index_limits: IndexLimitsV1,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
    runner: OfflineDeadlineRunner,
    case_started_ns: int,
) -> OfflineGraphRun:
    """Perform one traversal for the selected arm using the same rank-to-node seed policy."""
    if arm not in (RagArm.GRAPH, RagArm.GUARDED):
        raise ValueError("expected B3 or B4")
    if type(case_started_ns) is not int or not 0 <= case_started_ns <= runner.now_ns():
        raise ValueError("invalid case start")
    config = plan.arm_config(arm)
    public = json.loads(PublicExecutionInput(plan, case_id, arm).to_json())["initial"]
    query = UserQuery.model_validate(public["query"])
    pins = {row["component"]: row["version"] for row in public["corpus"]["pins"]}
    if (
        type(binding) is not ArtifactBindingV1
        or binding.revision.to_shared() != query.revision
        or binding.fingerprint != pins["graph"]
    ):
        raise ValueError("graph artifact does not match the approved revision and pin")
    if (
        chunker_binding_fingerprint(chunker_descriptor) != pins["chunker"]
        or encoder_fingerprint(encoder.spec) != pins["encoder"]
    ):
        raise ValueError("chunker or encoder binding differs from the approved pin")
    chunks = {
        key: CodeChunk.model_validate(row.model_dump()) for key, row in chunks.items()
    }
    files, source_texts = dict(files), dict(source_texts)
    if (
        vector_index_fingerprint(
            index,
            encoder.spec,
            query.revision,
            chunker_descriptor=chunker_descriptor,
            chunks=chunks,
            files=files,
            source_texts=source_texts,
        )
        != config.index_fingerprint
    ):
        raise ValueError("graph input corpus differs from the approved index binding")
    # Native traversal has a global examination cap, so constrain it by the
    # per-visit cap as well. This can be stricter than a native per-visit cap.
    if (
        type(budget) is not TraversalBudgetV1
        or type(policy) is not TraversalPolicyV1
        or budget.max_depth != config.max_graph_hops
        or budget.max_seeds != plan.graph.max_seeds
        or min(budget.max_edge_examinations, budget.max_retained_steps)
        > min(plan.graph.max_fanout, plan.graph.max_expansions)
    ):
        raise ValueError(
            "native traversal cannot enforce the supplied production bounds"
        )
    producer_graph = get_producer_output_v1(authority, produced)
    if producer_graph.fingerprint != binding.fingerprint:
        raise ValueError("producer graph differs from the approved artifact")
    seeds = _seed_order(
        query.query_id,
        fused,
        chunks,
        plan.graph.max_seeds,
        producer_graph.content.symbols,
    )
    attempts = []
    resources = projection = trace = selection = usage = None
    guards = ()

    def topology():
        nonlocal projection, resources, trace, selection, usage
        projection, resources = native_traversal.execute_common_traversal_and_project(
            authority=authority,
            produced=produced,
            expected_binding=binding,
            candidate=candidate,
            query=query,
            chunks=tuple(chunks[key] for key in sorted(chunks)),
            seeds=seeds,
            scope_limits=scope_limits,
            index_limits=index_limits,
            policy=policy,
            budget=budget,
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
        fanout = Counter(event.from_visit for event in projection.event_records)
        usage = GraphUsage(
            seeds=result.counters.effective_seeds,
            deepest_hop=max((visit.depth for visit in result.visits), default=0),
            widest_fanout=max(fanout.values(), default=0),
            expansions=result.counters.edge_examinations,
        )
        corpus = resources._corpus
        if (
            corpus is None
            or corpus.source_texts != source_texts
            or {item.file_id: item.to_shared() for item in corpus.files} != files
        ):
            raise ValueError(
                "native artifact source differs from the pinned index corpus"
            )
        if arm is RagArm.GRAPH:
            selection = native_b3.select_b3_chunks(
                projection.common_input, selection_budget=config.top_k
            )

    def guarded_selection():
        nonlocal guards, selection
        guard_input, guards = native_b4.project_b4_guards(
            projection, resources, produced=produced, expected_binding=binding
        )
        selection = native_b4.select_b4_chunks(
            projection.common_input, guard_input, selection_budget=config.top_k
        )

    def dispatch(operation, work):
        now = runner.now_ns()
        deadline = min(
            now + plan.budget.retrieval_deadline_ns,
            case_started_ns + plan.budget.case_deadline_ns,
        )
        if now >= deadline:
            return "deadline_exhausted"
        started = None
        completed = False
        duplicate = False

        def enter():
            nonlocal started, completed, duplicate
            if started is not None:
                duplicate = True
                raise ValueError("duplicate dispatch")
            start = runner.now_ns()
            if not case_started_ns <= start < deadline:
                raise TimeoutError("deadline exhausted before dispatch")
            started = start
            work()
            completed = True

        outcome = "success"
        try:
            reply = runner.run_before(deadline, enter)
            if runner.now_ns() > deadline:
                raise TimeoutError
            if (
                not completed
                or duplicate
                or type(reply) is not TimedValue
                or reply.value is not None
            ):
                raise ValueError("invalid offline dispatch response")
        except TimeoutError:
            outcome = "timeout"
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            outcome = f"execution_failure:{type(exc).__name__}"
        if started is not None:
            elapsed = runner.now_ns() - started
            if elapsed < 0:
                raise ValueError("offline clock moved backwards")
            call = Invocation(
                invocation_id=uuid4(),
                operation=operation,
                offset_ns=started - case_started_ns,
            )
            # A failed native call can terminate before it exposes any counters.
            row = None
            if operation is not Operation.GRAPH or usage is not None:
                row = PhysicalReceipt(
                    invocation_id=call.invocation_id,
                    receipt=Receipt(
                        stage=Stage.RETRIEVE,
                        accepted=outcome == "success",
                        latency_ns=elapsed,
                    ),
                    graph_usage=usage if operation is Operation.GRAPH else None,
                )
            attempts.append(GraphAttempt(call, row, elapsed, outcome))
        return None if outcome == "success" else outcome

    try:
        failure = dispatch(Operation.GRAPH, topology)
        if failure is None and arm is RagArm.GUARDED:
            failure = dispatch(Operation.GUARD_EXPANSION, guarded_selection)
    finally:
        if resources is not None:
            native_traversal.cleanup_m3_resources(resources)
    run = None
    if failure is None:
        run = ModeRun(
            uuid4(), "d5.native-b3/2" if arm is RagArm.GRAPH else "d5.native-b4/2"
        )
    report = OfflineGraphRun(
        case_id,
        arm,
        plan.fingerprint,
        config.index_fingerprint,
        pins["chunker"],
        query.model_dump_json(),
        binding,
        trace,
        projection.event_records if projection is not None else (),
        projection.inventory if projection is not None else (),
        selection if failure is None else None,
        guards if failure is None else (),
        run,
        tuple(
            chunks[item.window.chunk_id].model_dump_json() for item in selection.ranked
        )
        if run is not None
        else (),
        tuple(attempts),
        failure,
    )
    validate_retrieval_runs(report.hits, chunks=chunks)
    if run is not None:
        _ISSUED_RUNS[run.run_id] = report
    return report
