import hashlib
import json
from dataclasses import replace
from uuid import UUID

import pytest

from src.eere.diagnostic_types import Scope
from src.eere.recovery import (
    FollowGraphBatch,
    SearchChunksPlan,
    plan_read_source,
    plan_search_chunks,
)
from src.embeddings.encoder import FakeEncoder
from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import Artifact, ContextSpan, Stage
from src.evaluation.production_adapters import (
    chunker_binding_fingerprint,
    encoder_fingerprint,
    vector_index_fingerprint,
)
from src.evaluation.production_graph_adapters import retrieve_graph_offline
from src.evaluation.production_protocol import (
    InitialExecution,
    Invocation,
    Operation,
    ProductionProtocol,
)
from src.evaluation.production_recovery_adapters import (
    ScopedChunkProvider,
    follow_legacy_compatibility,
    freeze_b4,
    recover_scoped,
    validate_recovery_prefix,
)
from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval.hybrid import BM25Index
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.recovery import RecoveryAction
from src.schemas.repository import read_source_span
from tests.eere.test_recovery_actions import billing_context, follow_fixture
from tests.evaluation import test_production_graph_adapters as graph_fixtures
from tests.evaluation import test_production_protocol as protocol_fixtures
from tests.evaluation.test_production_adapters import (
    CHUNKER_DESCRIPTOR,
    SyntheticDeadlineRunner,
)
from tests.evaluation.test_production_protocol import _physical
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    producers,
    source_fixture,
)
from tests.retrieval.test_native_adapter import chunk, issued

graph_setup = graph_fixtures.graph_setup
plan = protocol_fixtures.plan
execution_args = protocol_fixtures.execution_args


@pytest.fixture
def frozen_read(execution_args):
    from src.evaluation.production_protocol import ProductionExecutionPlan

    context = billing_context()
    protocol = json.loads(execution_args["protocol"].to_json())
    first = protocol["benchmark"]["cases"][0]
    first["query"] = context.query.model_dump(mode="json")
    protocol["revision"] = context.query.revision.model_dump(mode="json")
    for other in protocol["benchmark"]["cases"][1:]:
        other["query"]["revision"] = protocol["revision"]
        other["query"]["query_id"] = str(UUID(int=412))
    args = execution_args | {
        "protocol": ProductionProtocol.from_json(json.dumps(protocol))
    }
    plan = ProductionExecutionPlan(**args)
    evidence = tuple(
        context.evidence[key] for key in context.answer.claims[0].evidence_ids
    )
    artifact = Artifact(
        query=context.query,
        answer=context.answer,
        context=tuple(
            ContextSpan(
                evidence=item,
                text=read_source_span(
                    item.location,
                    context.query.revision,
                    files=context.files,
                    source_texts=context.source_texts,
                ),
            )
            for item in evidence
        ),
    )
    ops = (
        Operation.VECTOR,
        Operation.LEXICAL,
        Operation.GRAPH,
        Operation.GUARD_EXPANSION,
        Operation.GENERATE,
    )
    calls = tuple(
        Invocation(invocation_id=UUID(int=i + 1), operation=op, offset_ns=i * 2)
        for i, op in enumerate(ops)
    )
    b4 = InitialExecution(
        plan_fingerprint=plan.fingerprint,
        config_fingerprint=plan.arm_config(RagArm.GUARDED).fingerprint,
        guard_metadata=True,
        artifact=artifact,
        invocations=calls,
        receipts=tuple(
            _physical(
                call,
                Stage.MODEL if call.operation is Operation.GENERATE else Stage.RETRIEVE,
            )
            for call in calls
        ),
    )
    obligation = context.review.obligations[0].obligation.obligation_id
    return plan, context, b4, first["case_id"], obligation


@pytest.mark.parametrize("matching", [True, False])
def test_scoped_read_appends_only_one_new_receipt(frozen_read, matching):
    plan, context, b4, case_id, obligation = frozen_read
    frozen = freeze_b4(plan, case_id, b4, context)
    runner = SyntheticDeadlineRunner()
    runner.now = 10
    target = plan_read_source(context, obligation)
    expected = hashlib.sha256(
        context.source_texts[target.location.file_id].encode()
    ).hexdigest()
    options = {
        "runner": runner,
        "case_started_ns": 0,
        "source_sha256": expected if matching else "0" * 64,
    }
    result = recover_scoped(
        plan, frozen, b4, context, obligation, RecoveryAction.READ_SOURCE, **options
    )
    assert frozen.receipts == () and result.initial == frozen.initial == b4
    assert result.logical_receipts[: len(b4.receipts)] == b4.receipts
    assert len(result.receipts) == 1
    assert result.receipts[0].receipt.accepted is matching
    assert bool(result.attempts[0].attempt.found_evidence_ids) is matching
    with pytest.raises(ValueError, match="duplicate|budget"):
        recover_scoped(
            plan, result, b4, context, obligation, RecoveryAction.READ_SOURCE, **options
        )
    changed = replace(
        result,
        initial_json=b4.model_copy(update={"guard_metadata": False}).model_dump_json(),
    )
    with pytest.raises(ValueError, match="exact B4"):
        validate_recovery_prefix(plan, changed, b4, context)


def test_follow_legacy_uses_independently_reviewed_occurrence():
    context, obligation, edge, _ = follow_fixture()
    outcome = follow_legacy_compatibility(
        context,
        obligation.obligation_id,
        follower=lambda plan: FollowGraphBatch(plan.scope, (edge,)),
    )
    assert outcome.result.attempts[0].action is RecoveryAction.FOLLOW_GRAPH
    assert outcome.plan.matches(edge)


def test_native_run_cannot_be_substituted_for_changed_search_text(graph_setup):
    plan, _, args = graph_setup
    run = retrieve_graph_offline(plan, "case-1", RagArm.GRAPH, **args)
    context = billing_context()
    obligation = context.review.obligations[0].obligation.obligation_id
    search = plan_search_chunks(context, obligation, max_hits=1)
    assert search is not None
    with pytest.raises(ValueError, match="scoped search"):
        ScopedChunkProvider(
            search, run, case_id="case-1", chunks={}, files={}, source_texts={}
        )


@pytest.mark.parametrize("arm", [RagArm.GRAPH, RagArm.GUARDED])
def test_search_batch_keeps_one_issued_run_and_exact_returned_chunks(graph_setup, arm):
    plan, query, args = graph_setup
    run = retrieve_graph_offline(plan, "case-1", arm, **args)
    assert run.failure is None and len(run.hits) > 1
    context = billing_context()
    obligation = context.review.obligations[0].obligation.obligation_id
    fixture = plan_search_chunks(context, obligation, max_hits=1)
    scoped = SearchChunksPlan(
        Scope(
            query_id=query.query_id, revision=query.revision, answer_id=UUID(int=311)
        ),
        fixture.row,
        query,
        1,
    )
    chunks = {hit.chunk_id: args["chunks"][hit.chunk_id] for hit in run.hits}
    kwargs = {
        "case_id": "case-1",
        "chunks": chunks,
        "files": args["files"],
        "source_texts": args["source_texts"],
    }
    provider = ScopedChunkProvider(scoped, run, **kwargs)
    batch = provider(scoped)
    assert batch.results == run.hits[:1]
    assert tuple(batch.chunks) == (run.hits[0].chunk_id,)
    assert batch.results[0].run_id == run.run.run_id
    with pytest.raises(ValueError, match="approved request"):
        provider(replace(scoped, max_hits=2))
    with pytest.raises(ValueError, match="issued"):
        ScopedChunkProvider(scoped, replace(run), **kwargs)
    with pytest.raises(ValueError, match="inventory"):
        ScopedChunkProvider(scoped, run, **(kwargs | {"chunks": {}}))
    key = next(iter(chunks))
    chunks[key] = chunks[key].model_copy(update={"text": "substituted"})
    with pytest.raises(ValueError, match="content"):
        ScopedChunkProvider(scoped, run, **kwargs)


def test_scoped_search_dispatch_appends_attempt_to_frozen_legacy_b4(frozen_read):
    plan, context, b4, case_id, obligation = frozen_read
    target = plan_search_chunks(context, obligation, max_hits=1)
    (file,) = context.files.values()
    text = context.source_texts[file.file_id]
    source = source_fixture([(file.path, text)])
    source = replace(
        source,
        revision=file.revision,
        files=context.files,
        source_texts=context.source_texts,
    )
    graph = build(producers(source=source))
    chunk_row = chunk(file.file_id, text, 1, file.line_count, CHUNKER_DESCRIPTOR)
    chunks = {chunk_row.chunk_id: chunk_row}
    encoder = FakeEncoder()
    options = {"files": context.files, "source_texts": context.source_texts}
    index = ExactVectorIndex(
        file.revision,
        encoder.spec,
        encoder.encode_chunks([chunk_row]),
        chunks=[chunk_row],
        **options,
    )
    lexical = BM25Index(file.revision, chunks=[chunk_row], **options)
    fused = lexical.fuse(
        target.request,
        lexical.search(target.request),
        index.search(target.request, encoder, top_k=1),
    )

    def pinned_graph_plan(pin, *, search=False):
        payload = json.loads(plan.protocol.to_json())
        for entry in payload["pins"] + [
            entry for arm in payload["arm_configs"] for entry in arm["components"]
        ]:
            if entry["component"] == "graph":
                entry["version"] = pin
            elif entry["component"] == "chunker":
                entry["version"] = chunker_binding_fingerprint(CHUNKER_DESCRIPTOR)
            elif entry["component"] == "encoder":
                entry["version"] = encoder_fingerprint(encoder.spec)
        fingerprint = vector_index_fingerprint(
            index,
            encoder.spec,
            file.revision,
            chunker_descriptor=CHUNKER_DESCRIPTOR,
            chunks=chunks,
            **options,
        )
        for arm in payload["arm_configs"]:
            arm["index_fingerprint"] = fingerprint
        if search:
            for case in payload["benchmark"]["cases"]:
                if case["case_id"] == case_id:
                    case["query"] = target.request.model_dump(mode="json")
        return replace(plan, protocol=ProductionProtocol.from_json(json.dumps(payload)))

    with issued(graph) as native:
        binding = native["expected_binding"]
        search_plan = pinned_graph_plan(binding.fingerprint, search=True)
        issued_run = retrieve_graph_offline(
            search_plan,
            case_id,
            RagArm.GRAPH,
            authority=native["authority"],
            produced=native["produced"],
            binding=binding,
            candidate=None,
            fused=tuple(fused),
            chunks=chunks,
            index=index,
            encoder=encoder,
            chunker_descriptor=CHUNKER_DESCRIPTOR,
            scope_limits=native["scope_limits"],
            index_limits=IndexLimitsV1(),
            policy=TraversalPolicyV1(uncertainty="explore_candidates"),
            budget=TraversalBudgetV1(2, 8, 2, 2, plan.graph.max_seeds),
            runner=SyntheticDeadlineRunner(),
            case_started_ns=0,
            **options,
        )
    assert issued_run.hits and len(issued_run.attempts) == 1
    provider = ScopedChunkProvider(
        target, issued_run, case_id=case_id, chunks=chunks, **options
    )
    b5_plan = pinned_graph_plan(binding.fingerprint)
    b4 = b4.model_copy(
        update={
            "plan_fingerprint": b5_plan.fingerprint,
            "config_fingerprint": b5_plan.arm_config(RagArm.GUARDED).fingerprint,
        }
    )
    frozen = freeze_b4(b5_plan, case_id, b4, context)
    runner = SyntheticDeadlineRunner()
    runner.now = 10
    recovered = recover_scoped(
        b5_plan,
        frozen,
        b4,
        context,
        obligation,
        RecoveryAction.SEARCH_CHUNKS,
        runner=runner,
        case_started_ns=0,
        provider=provider,
        max_hits=1,
    )
    assert recovered.initial == b4
    assert recovered.invocations[0].operation is Operation.SEARCH_CHUNKS
    assert recovered.receipts[0].receipt.accepted
    assert recovered.attempts[0].attempt.found_evidence_ids
    different = json.loads(b5_plan.protocol.to_json())
    for arm in different["arm_configs"]:
        arm["index_fingerprint"] = "d" * 64
    different_plan = replace(
        b5_plan, protocol=ProductionProtocol.from_json(json.dumps(different))
    )
    different_b4 = b4.model_copy(
        update={
            "plan_fingerprint": different_plan.fingerprint,
            "config_fingerprint": different_plan.arm_config(RagArm.GUARDED).fingerprint,
        }
    )
    different_frozen = freeze_b4(different_plan, case_id, different_b4, context)
    with pytest.raises(ValueError, match="exact scoped plan"):
        recover_scoped(
            different_plan,
            different_frozen,
            different_b4,
            context,
            obligation,
            RecoveryAction.SEARCH_CHUNKS,
            runner=runner,
            case_started_ns=0,
            provider=provider,
            max_hits=1,
        )
