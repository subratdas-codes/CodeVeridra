"""Scoped offline recovery and frozen B4-to-B5 accounting."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from uuid import UUID, uuid4

from src.eere.diagnostic_types import Scope
from src.eere.recovery import (
    RecoveryContext,
    SearchChunksBatch,
    SearchChunksPlan,
    plan_read_source,
    plan_search_chunks,
    recover_follow_graph,
    recover_read_source,
    recover_search_chunks,
)
from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import Receipt, Stage
from src.evaluation.production_adapters import OfflineDeadlineRunner, TimedValue
from src.evaluation.production_graph_adapters import (
    OfflineGraphRun,
    require_issued_graph_run,
)
from src.evaluation.production_protocol import (
    InitialExecution,
    Invocation,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    PublicExecutionInput,
    RecoveryExecution,
    validate_b5_lineage,
)
from src.schemas.generation import UserQuery
from src.schemas.recovery import RecoveryAction, RecoveryAttempt
from src.schemas.repository import SourceFile, SourceID, read_source_span
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)


@dataclass(frozen=True, slots=True, init=False)
class ScopedChunkProvider:
    """Expose a single native run for exactly the pre-authorized search request."""

    _plan: SearchChunksPlan
    _case_id: str
    _graph_pin: str
    _index_pin: str
    _chunker_pin: str
    _results_json: tuple[str, ...]
    _chunks_json: tuple[tuple[SourceID, str], ...]

    def __init__(
        self,
        expected: SearchChunksPlan,
        run: OfflineGraphRun,
        *,
        case_id: str,
        chunks: Mapping[SourceID, CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
    ):
        if (
            type(expected) is not SearchChunksPlan
            or type(expected.max_hits) is not int
            or expected.max_hits < 1
            or expected.request.query_id != expected.scope.query_id
            or expected.request.revision != expected.scope.revision
        ):
            raise ValueError("invalid scoped search request")
        if (
            type(run) is not OfflineGraphRun
            or run.failure is not None
            or run.run is None
            or run.selection is None
            or run.case_id != case_id
            or run.query != expected.request
            or run.binding.revision.to_shared() != expected.scope.revision
            or run.arm not in (RagArm.GRAPH, RagArm.GUARDED)
        ):
            raise ValueError("selected native run is not bound to the scoped search")
        require_issued_graph_run(run)
        hits = run.hits
        if chunks.keys() != {hit.chunk_id for hit in hits}:
            raise ValueError("selected native run and chunk inventory differ")
        copied = {
            key: CodeChunk.model_validate(chunk.model_dump())
            for key, chunk in chunks.items()
        }
        if (
            tuple(copied[hit.chunk_id].model_dump_json() for hit in hits)
            != run.selected_chunk_json
        ):
            raise ValueError("chunk content differs from the issued native run")
        validate_retrieval_runs(hits, chunks=copied)
        for key, chunk in copied.items():
            if key != chunk.chunk_id:
                raise ValueError("chunk inventory key differs from its native identity")
            validate_chunk(
                chunk, expected.scope.revision, files=files, source_texts=source_texts
            )
        selected = hits[: expected.max_hits]
        object.__setattr__(self, "_plan", expected)
        object.__setattr__(self, "_case_id", case_id)
        object.__setattr__(self, "_graph_pin", run.binding.fingerprint)
        object.__setattr__(self, "_index_pin", run.index_fingerprint)
        object.__setattr__(self, "_chunker_pin", run.chunker_fingerprint)
        object.__setattr__(
            self, "_results_json", tuple(hit.model_dump_json() for hit in selected)
        )
        object.__setattr__(
            self,
            "_chunks_json",
            tuple(
                (hit.chunk_id, copied[hit.chunk_id].model_dump_json())
                for hit in selected
            ),
        )

    def __call__(self, request: SearchChunksPlan) -> SearchChunksBatch:
        if type(request) is not SearchChunksPlan or request != self._plan:
            raise ValueError("scoped search target differs from the approved request")
        return SearchChunksBatch(
            request.scope,
            request.request,
            tuple(
                RetrievalResult.model_validate_json(value)
                for value in self._results_json
            ),
            MappingProxyType(
                {
                    key: CodeChunk.model_validate_json(value)
                    for key, value in self._chunks_json
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class FrozenRecovery:
    case_id: str
    initial_json: str
    invocations: tuple[Invocation, ...] = ()
    receipts: tuple[PhysicalReceipt, ...] = ()
    attempts_json: tuple[str, ...] = ()
    outcomes: tuple[str, ...] = ()

    @property
    def initial(self) -> InitialExecution:
        return InitialExecution.model_validate_json(self.initial_json)

    @property
    def attempts(self) -> tuple[RecoveryExecution, ...]:
        return tuple(
            RecoveryExecution.model_validate_json(row) for row in self.attempts_json
        )

    @property
    def logical_receipts(self) -> tuple[PhysicalReceipt, ...]:
        return self.initial.receipts + self.receipts


class RecoveryLedgerError(ValueError):
    """Keep an observed dispatch when the published ledger rejects its timing."""

    def __init__(self, partial: FrozenRecovery):
        super().__init__("published B5 lineage rejected the observed recovery ledger")
        self.partial = partial


def validate_recovery_prefix(
    plan: ProductionExecutionPlan,
    frozen: FrozenRecovery,
    b4: InitialExecution,
    context: RecoveryContext,
) -> None:
    initial = frozen.initial
    public = json.loads(
        PublicExecutionInput(plan, frozen.case_id, RagArm.GUARDED_EERE).to_json()
    )
    if (
        initial.artifact.query != UserQuery.model_validate(public["initial"]["query"])
        or (context.query, context.answer)
        != (initial.artifact.query, initial.artifact.answer)
        or any(
            context.evidence.get(span.evidence.evidence_id) != span.evidence
            for span in initial.artifact.context
        )
    ):
        raise ValueError("recovery context differs from the frozen B4 artifact")
    validate_b5_lineage(
        plan,
        b4=b4,
        b5_initial=initial,
        invocations=frozen.invocations,
        physical_receipts=frozen.receipts,
        logical_receipts=frozen.logical_receipts,
        attempts=frozen.attempts,
        files=context.files,
        source_texts=context.source_texts,
    )


def freeze_b4(
    plan: ProductionExecutionPlan,
    case_id: str,
    b4: InitialExecution,
    context: RecoveryContext,
) -> FrozenRecovery:
    frozen = FrozenRecovery(case_id, b4.model_dump_json())
    validate_recovery_prefix(plan, frozen, b4, context)
    return frozen


def follow_legacy_compatibility(
    context: RecoveryContext, obligation_id: UUID, *, follower=None
):
    """Use the validated legacy edge API without claiming native traversal accounting."""
    return recover_follow_graph(
        context, obligation_id, max_recovery_attempts=1, follower=follower
    )


def recover_scoped(
    plan: ProductionExecutionPlan,
    frozen: FrozenRecovery,
    b4: InitialExecution,
    context: RecoveryContext,
    obligation_id: UUID,
    action: RecoveryAction,
    *,
    runner: OfflineDeadlineRunner,
    case_started_ns: int,
    source_sha256: str | None = None,
    provider: ScopedChunkProvider | None = None,
    max_hits: int = 8,
) -> FrozenRecovery:
    """Dispatch one legacy-compatible read or search against an immutable B4 prefix."""
    validate_recovery_prefix(plan, frozen, b4, context)
    public = json.loads(
        PublicExecutionInput(plan, frozen.case_id, RagArm.GUARDED_EERE).to_json()
    )
    recovery = public["recovery"]
    history = frozen.attempts
    prior = tuple(row for row in history if row.obligation_id == obligation_id)
    if (
        len(history) >= recovery["max_attempts"]
        or len(prior) >= recovery["max_attempts_per_obligation"]
        or sum(call.operation is not Operation.GENERATE for call in b4.invocations)
        + len(history)
        >= public["initial"]["budget"]["max_retrieval_calls"]
    ):
        raise ValueError("recovery attempt budget exhausted")
    if action is RecoveryAction.READ_SOURCE:
        target = plan_read_source(context, obligation_id)
        operation, stage = Operation.READ_SOURCE, Stage.RECOVER_READ
        if (
            type(source_sha256) is not str
            or len(source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in source_sha256)
        ):
            raise ValueError("read requires the authorized source byte fingerprint")
    elif action is RecoveryAction.SEARCH_CHUNKS:
        target = plan_search_chunks(context, obligation_id, max_hits=max_hits)
        operation, stage = Operation.SEARCH_CHUNKS, Stage.RECOVER_SEARCH
        corpus = public["initial"]["corpus"]
        pins = {pin["component"]: pin["version"] for pin in corpus["pins"]}
        if (
            type(provider) is not ScopedChunkProvider
            or provider._plan != target
            or provider._case_id != frozen.case_id
            or provider._graph_pin != pins["graph"]
            or provider._index_pin != corpus["index_fingerprint"]
            or provider._chunker_pin != pins["chunker"]
        ):
            raise ValueError(
                "search requires a provider bound to the exact scoped plan"
            )
    else:
        raise ValueError(
            "native FOLLOW_GRAPH is not represented by the legacy recovery plan"
        )
    if target is None or any(
        row.attempt.action is action and row.attempt.target == target.target
        for row in prior
    ):
        raise ValueError("missing or duplicate authorized recovery target")
    now = runner.now_ns()
    if type(case_started_ns) is not int or not 0 <= case_started_ns <= now:
        raise ValueError("invalid case start")
    previous_call = (b4.invocations + frozen.invocations)[-1]
    previous_receipt = frozen.logical_receipts[-1].receipt
    earliest = case_started_ns + previous_call.offset_ns + previous_receipt.latency_ns
    if now < earliest:
        raise ValueError("recovery would overlap the previous operation")
    deadline = min(
        now + recovery["deadline_ns"], case_started_ns + plan.budget.case_deadline_ns
    )
    if now >= deadline:
        return frozen
    started = None
    found = None
    duplicate = False

    def start_dispatch():
        nonlocal started, duplicate
        now = runner.now_ns()
        if started is not None:
            duplicate = True
            raise ValueError("duplicate recovery dispatch")
        if not earliest <= now < deadline:
            raise TimeoutError("recovery deadline exhausted")
        started = now

    def enter():
        nonlocal found
        if operation is Operation.READ_SOURCE:

            def reader(location, revision, *, files, source_texts):
                if location != target.location or revision != target.scope.revision:
                    raise ValueError("source request is outside the authorized target")
                start_dispatch()
                raw = source_texts[location.file_id].encode("utf-8")
                if hashlib.sha256(raw).hexdigest() != source_sha256:
                    raise ValueError("source bytes differ from the authorized snapshot")
                return read_source_span(
                    location, revision, files=files, source_texts=source_texts
                )

            outcome = recover_read_source(
                context, obligation_id, max_recovery_attempts=1, reader=reader
            )
            if outcome.candidate is not None:
                found = (outcome.candidate.evidence_id,)
        else:

            def retrieve(request):
                if request != target:
                    raise ValueError("search request is outside the authorized target")
                start_dispatch()
                return provider(request)

            outcome = recover_search_chunks(
                context,
                obligation_id,
                max_recovery_attempts=1,
                provider=retrieve,
                max_hits=max_hits,
            )
            if outcome.batch is not None:
                found = tuple(item.evidence_id for item in outcome.candidates)

    reason = "success"
    try:
        response = runner.run_before(deadline, enter)
        if runner.now_ns() > deadline:
            raise TimeoutError
        if (
            duplicate
            or type(response) is not TimedValue
            or response.value is not None
            or found is None
        ):
            reason = "invalid_or_unavailable_evidence"
    except TimeoutError:
        reason = "timeout"
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        reason = "failed_dispatch"
    if started is None:
        return frozen
    invocation = Invocation(
        invocation_id=uuid4(), operation=operation, offset_ns=started - case_started_ns
    )
    receipt = PhysicalReceipt(
        invocation_id=invocation.invocation_id,
        receipt=Receipt(
            stage=stage,
            accepted=reason == "success",
            latency_ns=runner.now_ns() - started,
        ),
    )
    attempt = RecoveryExecution(
        invocation_id=invocation.invocation_id,
        scope=Scope(
            query_id=context.query.query_id,
            revision=context.query.revision,
            answer_id=context.answer.answer_id,
        ),
        obligation_id=obligation_id,
        attempt=RecoveryAttempt(
            attempt_no=len(prior) + 1,
            action=action,
            target=target.target,
            found_evidence_ids=list(found) if reason == "success" else [],
        ),
    )
    updated = FrozenRecovery(
        frozen.case_id,
        frozen.initial_json,
        frozen.invocations + (invocation,),
        frozen.receipts + (receipt,),
        frozen.attempts_json + (attempt.model_dump_json(),),
        frozen.outcomes + (reason,),
    )
    try:
        validate_recovery_prefix(plan, updated, b4, context)
    except ValueError as exc:
        raise RecoveryLedgerError(updated) from exc
    return updated
