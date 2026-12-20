"""Offline acceptance tests for the production B1 and B2 retrieval handoffs."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from src.embeddings.encoder import FakeEncoder
from src.evaluation.benchmark import (
    BenchmarkCase,
    BenchmarkManifest,
    BenchmarkSplit,
    ComponentPin,
    ExperimentConfig,
    MeasurementKind,
    QuestionCategory,
    RagArm,
)
from src.evaluation.experiments import Artifact, Receipt, RunnerLimits, Stage
from src.evaluation.production_adapters import (
    HybridRetrievalAdapter,
    HybridStage,
    TimedValue,
    VectorBudgetBlocked,
    VectorRetrievalAdapter,
    VectorStatus,
    _chunker_source_sha256,
    chunker_binding_fingerprint,
    encoder_fingerprint,
    hybrid_lexical_pin,
    vector_index_fingerprint,
)
from src.evaluation.production_protocol import (
    AdapterCapability,
    AdapterReadiness,
    AdapterRole,
    AdapterVerification,
    ArmIntervention,
    BlockerKind,
    GraphBudget,
    InitialExecution,
    Invocation,
    InvocationBudget,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    ProductionPins,
    ProductionProtocol,
    PublicExecutionInput,
    VerificationBasis,
    preflight_adapters,
    validate_initial_execution,
)
from src.retrieval import chunking
from src.retrieval.hybrid import BM25Index as ConcreteBM25Index
from src.retrieval.vector_search import ExactVectorIndex as ConcreteExactVectorIndex
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.repository import CommitRef, SourceFile, SourceLocation
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    chunk_id_for,
)

CHUNKER_DESCRIPTOR = "code-lines-v1/size=3/overlap=0"
PUBLISHED_DESCRIPTOR = "code-lines-v1/size=1/overlap=0"


def _make_fixture(
    revision, *, encoder_pin, index_pin, chunker_pin, top_k, max_calls, case_deadline
):
    """Create a synthetic fixture matching synthetic_pilot."""

    cases = tuple(
        BenchmarkCase(
            case_id=f"case-{i}",
            group_id=f"group-{i}",
            split=BenchmarkSplit.DEVELOPMENT,
            category=QuestionCategory.DEFINITION,
            query=UserQuery(
                query_id=UUID(int=i),
                revision=revision,
                text=f"Find fixture function {i}.",
            ),
        )
        for i in (2, 1)
    )

    benchmark = BenchmarkManifest(
        benchmark_id="fixture-plan",
        version="1",
        synthetic=False,
        protocol="fixture-review",
        protocol_version="1",
        label_set_id="fixture-review-labels",
        label_set_version="1",
        cases=cases,
    )

    dataset = "b" * 64
    pins = ProductionPins(
        tuple(
            ComponentPin(
                component=name,
                version={"encoder": encoder_pin, "chunker": chunker_pin}.get(
                    name, hex(index)[2:] * 64
                ),
            )
            for index, name in enumerate(
                (
                    "tokenizer",
                    "prompt",
                    "measurement",
                    "graph",
                    "generator",
                    "encoder",
                    "chunker",
                ),
                start=1,
            )
        )
    )

    roles = (
        (),
        ("lexical",),
        ("lexical", "graph"),
        ("lexical", "graph", "guard-context"),
        ("lexical", "graph", "guard-context", "recovery"),
    )

    global_pins = {pin.component: pin.version for pin in pins.components}
    arms = tuple(
        ExperimentConfig(
            arm=arm,
            dataset_fingerprint=dataset,
            split=BenchmarkSplit.DEVELOPMENT,
            measurement_kind=MeasurementKind.EXECUTED_BENCHMARK,
            components=(
                ComponentPin(component="retrieval", version="c" * 40),
                ComponentPin(component="context", version="d" * 64),
            )
            + tuple(
                ComponentPin(component=name, version=global_pins.get(name, "1" * 64))
                for name in selected
            ),
            index_fingerprint=index_pin,
            decoding_profile="f" * 64,
            seed=7,
            top_k=top_k,
            context_token_limit=40,
            max_graph_hops=0 if arm in (RagArm.VECTOR, RagArm.HYBRID) else 2,
            max_model_calls=2,
            max_recovery_attempts=2 if arm is RagArm.GUARDED_EERE else 0,
        )
        for arm, selected in zip(RagArm, roles, strict=True)
    )

    limits = RunnerLimits(
        max_retrieval_calls=max_calls,
        max_model_tokens=50,
        max_output_tokens=10,
        max_proposals=4,
        max_attempts_per_obligation=2,
    )

    protocol = ProductionProtocol(
        revision=revision,
        benchmark=benchmark,
        split=BenchmarkSplit.DEVELOPMENT,
        dataset_fingerprint=dataset,
        arm_configs=arms,
        limits=limits,
        pins=pins,
    )

    controls = tuple(
        ArmIntervention(
            arm=arm,
            lexical=bool(selected),
            graph=len(selected) >= 2,
            guard_expansion=len(selected) >= 3,
            guard_metadata=len(selected) >= 3,
            recovery=len(selected) == 4,
        )
        for arm, selected in zip(RagArm, roles, strict=True)
    )

    graph = GraphBudget(max_seeds=min(3, top_k), max_fanout=2, max_expansions=8)
    budget = InvocationBudget(
        case_deadline_ns=case_deadline,
        retrieval_deadline_ns=10,
        generation_deadline_ns=20,
        recovery_deadline_ns=10,
        retrieval_retries=1,
        generation_retries=1,
    )

    plan = ProductionExecutionPlan(
        protocol=protocol,
        controls=controls,
        graph=graph,
        budget=budget,
    )

    return plan


def _make_chunks_and_corpus(
    revision: CommitRef, chunker_version: str = CHUNKER_DESCRIPTOR
):
    """Create synthetic chunks and source corpus."""
    text = "def charge(ready):\n    if ready:\n        send()\n"
    path = "billing.py"
    file = SourceFile(
        file_id=revision.file_id_for(path),
        path=path,
        revision=revision,
        line_count=3,
    )
    files = {file.file_id: file}
    source_texts = {file.file_id: text}

    location1 = SourceLocation(file_id=file.file_id, start_line=1, end_line=3)
    location2 = SourceLocation(file_id=file.file_id, start_line=2, end_line=3)
    location3 = SourceLocation(file_id=file.file_id, start_line=3, end_line=3)

    chunk1 = CodeChunk(
        chunk_id=chunk_id_for(location1, chunker_version),
        location=location1,
        text=text,
        chunker_version=chunker_version,
    )
    chunk2 = CodeChunk(
        chunk_id=chunk_id_for(location2, chunker_version),
        location=location2,
        text="    if ready:\n        send()\n",
        chunker_version=chunker_version,
    )
    chunk3 = CodeChunk(
        chunk_id=chunk_id_for(location3, chunker_version),
        location=location3,
        text="        send()\n",
        chunker_version=chunker_version,
    )

    chunks = {chunk1.chunk_id: chunk1, chunk2.chunk_id: chunk2, chunk3.chunk_id: chunk3}

    return chunks, files, source_texts


@dataclass(frozen=True)
class SyntheticEncoderSpec:
    model: str = "fake"
    revision: str = "v1"
    dimension: int = 2
    normalization: str = "l2"


class SyntheticDeadlineRunner:
    """Run scheduled synthetic work only while its virtual clock has budget."""

    def __init__(self):
        self.now = 0
        self.deadlines = []
        self.active_deadlines = []
        self.encoder_tokens = None
        self.reject_dispatch = False

    def now_ns(self):
        return self.now

    def run_before(self, deadline_ns, work):
        self.deadlines.append(deadline_ns)
        if self.reject_dispatch or self.now >= deadline_ns:
            raise TimeoutError
        self.active_deadlines.append(deadline_ns)
        try:
            measured = self.encoder_tokens if len(self.active_deadlines) == 2 else None
            return TimedValue(work(), input_tokens=measured)
        finally:
            self.active_deadlines.pop()

    def consume(self, duration):
        deadline = self.active_deadlines[-1]
        if self.now + duration > deadline:
            self.now = deadline
            raise TimeoutError
        self.now += duration


class SyntheticEncoder:
    """Dinesh-compatible encode_text, with explicit scheduled work and failure."""

    def __init__(self, runner):
        self.spec = SyntheticEncoderSpec()
        self.runner = runner
        self.calls = []
        self.duration = 1
        self.direction = (1.0, 0.0)
        self.fail = False
        self.completed = 0

    def encode_text(self, text):
        self.calls.append(text)
        self.runner.consume(self.duration)
        if self.fail:
            raise RuntimeError("synthetic encoder failure")
        self.completed += 1
        return self.direction


class SyntheticVectorIndex:
    """Pinned search and to_json shapes, with controllable synthetic outcomes."""

    def __init__(self, revision, spec, chunks, runner):
        self.revision = revision
        self.spec = spec
        self._chunks = dict(chunks)
        vectors = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
        self.vectors = dict(zip(sorted(chunks), vectors))
        self.runner = runner
        self.calls = []
        self.completed = 0
        self.duration = 1
        self.snapshot_duration = 0
        self.finish_duration = 0
        self.fail = False
        self.last_results = []
        self.alter = lambda hits: hits
        self.encode_mode = "once"

    def to_json(self):
        if self.snapshot_duration:
            self.runner.consume(self.snapshot_duration)
        return json.dumps(
            {
                "format": "exact-cosine-v1",
                "revision": self.revision.model_dump(mode="json"),
                "encoder": asdict(self.spec),
                "rows": [
                    {"chunk_id": key, "vector": vector}
                    for key, vector in self.vectors.items()
                ],
            }
        )

    def search(self, query, encoder, *, top_k):
        self.calls.append((query, top_k))
        self.runner.consume(self.duration)
        if self.fail:
            raise RuntimeError("synthetic vector search failure")
        if not self.vectors:
            return []
        direction = (1.0, 0.0)
        if self.encode_mode != "skip":
            direction = encoder.encode_text(query.text)
        self.runner.consume(self.finish_duration)
        if self.encode_mode == "duplicate":
            with pytest.raises(ValueError, match="unexpected query encoding"):
                encoder.encode_text(query.text)
        run_id = uuid4()
        scorer = "exact-cosine-v1/" + json.dumps(
            asdict(self.spec), sort_keys=True, separators=(",", ":")
        )
        candidates = sorted(
            (-sum(a * b for a, b in zip(direction, vector, strict=True)), key)
            for key, vector in self.vectors.items()
        )
        self.last_results = [
            RetrievalResult(
                query_id=query.query_id,
                run_id=run_id,
                chunk_id=key,
                method=RetrievalMethod.COSINE,
                scorer=scorer,
                rank=rank,
                raw_score=-score,
            )
            for rank, (score, key) in enumerate(candidates[:top_k], 1)
        ]
        self.completed += 1
        return self.alter(self.last_results)


@dataclass
class Scenario:
    plan: ProductionExecutionPlan
    index: SyntheticVectorIndex
    encoder: SyntheticEncoder
    runner: SyntheticDeadlineRunner
    chunks: dict
    files: dict
    texts: dict
    chunker_descriptor: str = CHUNKER_DESCRIPTOR

    def adapter(self, public=None):
        if public is None:
            public = PublicExecutionInput(self.plan, "case-1", RagArm.VECTOR)
        return VectorRetrievalAdapter(
            self.plan,
            "case-1",
            public,
            vector_index=self.index,
            encoder=self.encoder,
            chunks=self.chunks,
            files=self.files,
            source_texts=self.texts,
            chunker_descriptor=self.chunker_descriptor,
            runner=self.runner,
        )


def scenario(*, top_k=3, max_calls=7, case_deadline=100, empty=False):
    revision = CommitRef(repo_id="synthetic/billing", commit="1" * 40)
    chunks, files, texts = _make_chunks_and_corpus(revision)
    if empty:
        chunks.clear()
    runner = SyntheticDeadlineRunner()
    encoder = SyntheticEncoder(runner)
    index = SyntheticVectorIndex(revision, encoder.spec, chunks, runner)
    fingerprint = vector_index_fingerprint(
        index,
        encoder.spec,
        revision,
        chunker_descriptor=CHUNKER_DESCRIPTOR,
        chunks=chunks,
        files=files,
        source_texts=texts,
    )
    plan = _make_fixture(
        revision,
        encoder_pin=encoder_fingerprint(encoder.spec),
        index_pin=fingerprint,
        chunker_pin=chunker_binding_fingerprint(CHUNKER_DESCRIPTOR),
        top_k=top_k,
        max_calls=max_calls,
        case_deadline=case_deadline,
    )
    return Scenario(plan, index, encoder, runner, chunks, files, texts)


@pytest.mark.parametrize(("top_k", "count"), [(1, 1), (3, 3), (5, 3)])
def test_vector_adapter_preserves_original_index_results(top_k, count):
    s = scenario(top_k=top_k)
    adapter = s.adapter()
    row = adapter.retrieve()

    assert row.status is VectorStatus.SUCCESS
    assert row.protocol_fingerprint == s.plan.protocol.fingerprint
    assert row.plan_fingerprint == s.plan.fingerprint
    assert row.config_fingerprint == s.plan.arm_config(RagArm.VECTOR).fingerprint
    assert s.index.calls == [
        (
            UserQuery(
                query_id=UUID(int=1),
                revision=s.index.revision,
                text="Find fixture function 1.",
            ),
            top_k,
        )
    ]
    assert len(row.results) == count
    assert all(
        actual is native
        for actual, native in zip(row.results, s.index.last_results, strict=True)
    )
    assert row.native_run_id == s.index.last_results[0].run_id
    assert row.native_run_id != row.invocation.invocation_id
    assert row.physical.invocation_id == row.invocation.invocation_id
    assert row.invocation.operation is Operation.VECTOR
    assert row.physical.receipt.accepted
    assert row.physical.receipt.latency_ns == 2
    assert row.encoding.latency_ns == 1
    assert row.encoding.offset_ns == 1
    assert row.encoding.parent_invocation_id == row.invocation.invocation_id
    assert s.runner.deadlines == [10, 10]
    for hit, span in zip(row.results, row.context, strict=True):
        chunk = s.chunks[hit.chunk_id]
        assert (span.evidence.location, span.text) == (chunk.location, chunk.text)


@pytest.mark.parametrize(
    "mutation", ["wrong_case", "wrong_arm", "query_text", "revision", "label"]
)
def test_rejects_non_pinned_public_query_or_revision(mutation):
    s = scenario()
    public = PublicExecutionInput(s.plan, "case-1", RagArm.VECTOR)
    if mutation == "wrong_case":
        public = PublicExecutionInput(s.plan, "case-2", RagArm.VECTOR)
    elif mutation == "wrong_arm":
        public = PublicExecutionInput(s.plan, "case-1", RagArm.GUARDED_EERE)
    else:
        payload = json.loads(public.to_json())
        query = payload["initial"]["query"]
        if mutation == "query_text":
            query["text"] = "Edited query"
        elif mutation == "revision":
            query["revision"]["commit"] = "2" * 40
        else:
            payload["initial"]["gold"] = "reviewer-only"
        object.__setattr__(public, "_canonical_json", json.dumps(payload))
    with pytest.raises(ValueError, match="approved public projection"):
        s.adapter(public)
    assert s.index.calls == s.encoder.calls == []


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("index_revision", "index revision"),
        ("encoder", "pinned encoder"),
        ("index_spec", "index encoder"),
        ("index_content", "index content"),
        ("source_content", "pinned source span"),
        ("different_newline", "pinned source span"),
        ("source_coverage", "differ in coverage"),
        ("source_revision", "source corpus metadata"),
        ("index_chunk", "chunk provenance"),
        ("chunker", "chunk provenance"),
        ("missing_row", "do not cover"),
        ("lost_chunk", "pinned corpus"),
    ],
)
def test_rejects_index_and_corpus_drift(mutation, message):
    s = scenario()
    key = next(iter(s.index.vectors))
    source_key = next(iter(s.files))
    if mutation == "index_revision":
        s.index.revision = CommitRef(repo_id=s.index.revision.repo_id, commit="2" * 40)
    elif mutation == "encoder":
        s.encoder.spec = replace(s.encoder.spec, model="different")
    elif mutation == "index_spec":
        s.index.spec = replace(s.index.spec, dimension=3)
    elif mutation == "index_content":
        s.index.vectors[key] = (0.0, -1.0)
    elif mutation == "source_content":
        s.texts[source_key] = s.texts[source_key].replace("send()", "stop()")
    elif mutation == "different_newline":
        s.texts[source_key] = s.texts[source_key].replace("\n", "\r\n")
    elif mutation == "source_coverage":
        s.texts.clear()
    elif mutation == "source_revision":
        source = s.files[source_key]
        revision = CommitRef(repo_id=source.revision.repo_id, commit="2" * 40)
        s.files[source_key] = SourceFile(
            revision=revision,
            file_id=revision.file_id_for(source.path),
            path=source.path,
            line_count=source.line_count,
        )
    elif mutation == "index_chunk":
        s.index._chunks[key] = s.chunks[key].model_copy(update={"text": "edited"})
    elif mutation == "chunker":
        chunk = s.chunks.pop(key)
        s.index._chunks.pop(key)
        vector = s.index.vectors.pop(key)
        other_descriptor = "code-lines-v1/size=4/overlap=0"
        other_key = chunk_id_for(chunk.location, other_descriptor)
        other = CodeChunk(
            chunk_id=other_key,
            location=chunk.location,
            text=chunk.text,
            chunker_version=other_descriptor,
        )
        s.index._chunks[other_key] = s.chunks[other_key] = other
        s.index.vectors[other_key] = vector
    elif mutation == "missing_row":
        s.index.vectors.pop(key)
    else:
        s.index._chunks.pop(key)
    with pytest.raises(ValueError, match=message):
        s.adapter()
    assert s.index.calls == s.encoder.calls == []


@pytest.mark.parametrize(
    "bad_vector",
    [
        (float("nan"), 0),
        (float("inf"), 0),
        (True, 0),
        (0.0, 0.0),
        (1.0,),
        (1.0, "0"),
        (10**400, 0),
    ],
)
def test_rejects_invalid_index_vectors(bad_vector):
    s = scenario()
    s.index.vectors[next(iter(s.index.vectors))] = bad_vector
    with pytest.raises(ValueError, match="vector"):
        s.adapter()
    assert s.index.calls == []


def test_revalidates_artifact_before_dispatch():
    s = scenario()
    adapter = s.adapter()
    s.index.vectors[next(iter(s.index.vectors))] = (0.0, -1.0)
    with pytest.raises(ValueError, match="protocol fingerprint"):
        adapter.retrieve()
    assert adapter.ledger == ()
    assert s.index.calls == []


def test_deadline_covers_revalidation_before_search_dispatch():
    s = scenario()
    adapter = s.adapter()
    s.index.snapshot_duration = 11
    with pytest.raises(VectorBudgetBlocked, match="not dispatched \\(timeout\\)"):
        adapter.retrieve()
    assert s.runner.now == 10
    assert adapter.ledger == ()
    assert s.index.calls == s.encoder.calls == []


def test_content_fingerprint_stable_and_sensitive_with_unique_invocations():
    s = scenario()
    adapter = s.adapter()
    first = adapter.retrieve()
    second = adapter.retrieve()
    s.index.vectors = dict(reversed(tuple(s.index.vectors.items())))
    third = s.adapter().retrieve()
    s.encoder.direction = (0.0, 1.0)
    changed = adapter.retrieve()

    assert (
        first.content_fingerprint
        == second.content_fingerprint
        == third.content_fingerprint
    )
    assert changed.content_fingerprint != first.content_fingerprint
    assert len({row.native_run_id for row in (first, second, third, changed)}) == 4
    ids = {
        invocation_id
        for row in (first, second, third, changed)
        for invocation_id in (row.invocation.invocation_id, row.encoding.invocation_id)
    }
    assert len(ids) == 8


def test_failed_attempt_has_one_logical_charge_and_retry_needs_authorization():
    s = scenario(max_calls=6)
    adapter = s.adapter()
    s.encoder.fail = True
    first = adapter.retrieve()

    assert first.status is first.encoding.status is VectorStatus.EXECUTION_FAILURE
    assert not first.physical.receipt.accepted
    assert first.results == first.context == ()
    assert first.content_fingerprint is first.native_run_id is None
    with pytest.raises(VectorBudgetBlocked, match="preceding failed invocation"):
        adapter.retrieve()
    with pytest.raises(VectorBudgetBlocked, match="preceding failed invocation"):
        adapter.retrieve(retry_of=uuid4())
    s.encoder.fail = False
    second = adapter.retrieve(retry_of=first.invocation.invocation_id)

    assert second.status is VectorStatus.SUCCESS
    assert second.invocation.retry_of == first.invocation.invocation_id
    assert second.invocation.invocation_id != first.invocation.invocation_id
    assert second.encoding.invocation_id != first.encoding.invocation_id
    with pytest.raises(VectorBudgetBlocked, match="there is no failed invocation"):
        adapter.retrieve(retry_of=first.invocation.invocation_id)
    for _ in range(4):
        assert adapter.retrieve().status is VectorStatus.SUCCESS
    with pytest.raises(VectorBudgetBlocked, match="call budget exhausted"):
        adapter.retrieve()
    assert len(adapter.ledger) == len(s.index.calls) == len(s.encoder.calls) == 6


def test_retry_budget_does_not_allow_an_additional_physical_invocation():
    s = scenario()
    adapter = s.adapter()
    s.index.fail = True
    failed = adapter.retrieve()
    retry = adapter.retrieve(retry_of=failed.invocation.invocation_id)
    with pytest.raises(VectorBudgetBlocked, match="remaining allowance"):
        adapter.retrieve(retry_of=retry.invocation.invocation_id)
    assert failed.status is retry.status is VectorStatus.EXECUTION_FAILURE
    assert failed.encoding is retry.encoding is None
    assert len(adapter.ledger) == len(s.index.calls) == 2
    assert s.encoder.calls == []


@pytest.mark.parametrize(
    "phase", ["vector", "encoding", "vector_after_encoding", "case"]
)
def test_deadline_stops_work_during_execution(phase):
    s = scenario(case_deadline=40)
    adapter = s.adapter()
    if phase == "vector":
        s.index.duration = 11
    elif phase == "encoding":
        s.encoder.duration = 10
    elif phase == "vector_after_encoding":
        s.index.finish_duration = 9
    else:
        s.runner.now = 39
    row = adapter.retrieve()

    assert row.status is VectorStatus.TIMEOUT
    assert not row.physical.receipt.accepted
    assert not s.index.completed
    assert s.encoder.completed == int(phase == "vector_after_encoding")
    assert s.runner.active_deadlines == []
    if phase == "encoding":
        assert row.encoding.status is VectorStatus.TIMEOUT
        assert s.runner.deadlines == [10, 10]
    elif phase == "vector_after_encoding":
        assert row.encoding.status is VectorStatus.SUCCESS
        assert s.runner.deadlines == [10, 10]
    else:
        assert row.encoding is None
        assert s.encoder.calls == []
    if phase == "case":
        assert s.runner.deadlines == [40, 40]
        with pytest.raises(VectorBudgetBlocked, match="case deadline exhausted"):
            adapter.retrieve(retry_of=row.invocation.invocation_id)
        assert len(s.index.calls) == 1


def test_dispatch_refusal_does_not_charge_for_unstarted_work():
    s = scenario()
    adapter = s.adapter()
    s.runner.reject_dispatch = True
    with pytest.raises(VectorBudgetBlocked, match="not dispatched"):
        adapter.retrieve()
    assert adapter.ledger == ()
    assert s.index.calls == s.encoder.calls == []
    s.runner.reject_dispatch = False
    assert adapter.retrieve().status is VectorStatus.SUCCESS


@pytest.mark.parametrize(
    "mutation",
    [
        "tuple",
        "over_limit",
        "under_limit",
        "query",
        "chunk",
        "mixed_runs",
        "method",
        "rank",
        "scorer",
        "nonfinite",
        "score_order",
        "duplicate",
        "bad_record",
    ],
)
def test_malformed_output_is_charged_and_preserves_failed_receipts(mutation):
    s = scenario(top_k=2)

    def alter(hits):
        first, second = hits
        if mutation == "tuple":
            return tuple(hits)
        if mutation == "over_limit":
            return [first, second, first]
        if mutation == "under_limit":
            return [first]
        if mutation == "bad_record":
            return [None, second]
        updates = {
            "query": {"query_id": uuid4()},
            "chunk": {"chunk_id": "0" * 32},
            "mixed_runs": {"run_id": uuid4()},
            "method": {"method": RetrievalMethod.BM25},
            "rank": {"rank": 2},
            "scorer": {"scorer": "unknown"},
            "nonfinite": {"raw_score": float("nan")},
            "score_order": {"raw_score": -0.5},
            "duplicate": {"chunk_id": second.chunk_id},
        }
        return [first.model_copy(update=updates[mutation]), second]

    s.index.alter = alter
    adapter = s.adapter()
    row = adapter.retrieve()
    assert row.status is VectorStatus.MALFORMED_OUTPUT
    assert row.encoding.status is VectorStatus.SUCCESS
    assert not row.physical.receipt.accepted
    assert row.results == ()
    assert adapter.ledger == (row,)


@pytest.mark.parametrize("mode", ["skip", "duplicate"])
def test_nested_operation_cannot_be_hidden_or_double_counted(mode):
    s = scenario()
    s.index.encode_mode = mode
    row = s.adapter().retrieve()
    assert row.status is VectorStatus.MALFORMED_OUTPUT
    assert len(s.index.calls) == 1
    assert len(s.encoder.calls) == int(mode == "duplicate")
    assert (row.encoding is not None) == (mode == "duplicate")


def test_empty_index_needs_no_encoding_and_yields_a_fingerprint():
    s = scenario(empty=True)
    row = s.adapter().retrieve()
    assert row.status is VectorStatus.SUCCESS
    assert row.native_run_id is row.encoding is None
    assert row.content_fingerprint
    assert row.context == row.results == ()
    assert s.encoder.calls == []


@pytest.mark.parametrize("usage", [None, 0, 3])
def test_preserves_missing_and_measured_encoder_usage(usage):
    s = scenario()
    s.runner.encoder_tokens = usage
    row = s.adapter().retrieve()
    assert row.status is VectorStatus.SUCCESS
    assert row.encoding.input_tokens == usage
    assert row.physical.receipt.input_tokens is None
    assert row.physical.receipt.output_tokens is None


def test_rejects_malformed_query_vector():
    s = scenario()
    s.encoder.direction = (float("nan"), 0.0)
    row = s.adapter().retrieve()
    assert row.status is row.encoding.status is VectorStatus.MALFORMED_OUTPUT
    assert row.results == ()


def test_vector_only_operations_and_public_input_isolation():
    s = scenario()
    public = PublicExecutionInput(s.plan, "case-1", RagArm.VECTOR)
    payload = json.loads(public.to_json())
    assert payload["recovery"] is payload["initial"]["graph"] is None
    controls = payload["initial"]["controls"]
    assert set(controls) == {
        "arm",
        "lexical",
        "graph",
        "guard_expansion",
        "guard_metadata",
        "recovery",
    }
    assert all(value is False for key, value in controls.items() if key != "arm")
    assert "fixture-review-labels" in s.plan.protocol.to_json()
    assert "fixture-review-labels" not in public.to_json()
    assert "group-1" not in public.to_json()
    adapter = s.adapter(public)
    assert adapter.retrieve().status is VectorStatus.SUCCESS
    assert [entry.invocation.operation for entry in adapter.ledger] == [
        Operation.VECTOR
    ]
    assert len(s.index.calls) == len(s.encoder.calls) == 1
    query, _ = s.index.calls[0]
    assert set(query.model_dump()) == {"query_id", "revision", "text"}
    assert s.encoder.calls == [query.text]


class SyntheticBM25Index:
    """Pinned BM25 state and calls. Fusion output is scripted for these fixtures."""

    def __init__(self, scenario):
        self._revision = scenario.index.revision
        self._chunks = dict(scenario.chunks)
        self._k1 = 1.2
        self._b = 0.75
        self._lengths = dict.fromkeys(self._chunks, 1)
        self._postings = {"send": dict(self._lengths)} if self._lengths else {}
        self._average_length = 1.0 if self._lengths else 0.0
        self.runner = scenario.runner
        self.calls = []
        self.lexical_results = []
        self.fused_results = []
        self.fail = None
        self.durations = {"lexical": 1, "fusion": 1}
        self.alter_lexical = lambda hits: hits
        self.alter_fused = lambda hits: hits
        self.no_overlap = False

    def _run(self, operation):
        self.runner.consume(self.durations[operation])
        if self.fail == operation:
            raise RuntimeError(f"synthetic {operation} failure")

    @staticmethod
    def _records(query, ordered, method, scorer):
        run_id = uuid4()
        return [
            RetrievalResult(
                query_id=query.query_id,
                run_id=run_id,
                chunk_id=key,
                method=method,
                scorer=scorer,
                rank=rank,
                raw_score=1.0 / rank,
            )
            for rank, key in enumerate(ordered, 1)
        ]

    def search(self, query, *, top_k):
        self.calls.append(("lexical", query, top_k))
        self._run("lexical")
        ordered = [] if self.no_overlap else sorted(self._chunks, reverse=True)[:top_k]
        self.lexical_results = self._records(
            query,
            ordered,
            RetrievalMethod.BM25,
            f"bm25-code-v1/k1={self._k1}/b={self._b}",
        )
        return self.alter_lexical(self.lexical_results)

    def fuse(self, query, bm25, cosine, *, top_k, rrf_k):
        self.calls.append(("fusion", query, bm25, cosine, top_k, rrf_k))
        self._run("fusion")
        candidates = {hit.chunk_id for hit in (*bm25, *cosine)}
        self.fused_results = self._records(
            query,
            sorted(candidates, reverse=True)[:top_k],
            RetrievalMethod.RRF,
            f"rrf-v1/k={rrf_k}",
        )
        return self.alter_fused(self.fused_results)


def hybrid_fixture(*, rrf_k=19, **opts):
    s = scenario(**opts)
    lexical = SyntheticBM25Index(s)
    _pin_lexical(s, lexical, rrf_k)
    return s, lexical


def _pin_lexical(s, lexical, rrf_k):
    payload = json.loads(s.plan.protocol.to_json())
    pin = hybrid_lexical_pin(lexical, lexical._revision, s.chunks, rrf_k=rrf_k)
    for arm in payload["arm_configs"]:
        for pin_record in arm["components"]:
            if pin_record["component"] == "lexical":
                pin_record["version"] = pin
    s.plan = replace(s.plan, protocol=ProductionProtocol.from_json(json.dumps(payload)))


def hybrid_adapter(s, lexical, *, rrf_k=19, public=None):
    if public is None:
        public = PublicExecutionInput(s.plan, "case-1", RagArm.HYBRID)
    return HybridRetrievalAdapter(
        s.plan,
        "case-1",
        public,
        vector_index=s.index,
        lexical_index=lexical,
        encoder=s.encoder,
        chunks=s.chunks,
        files=s.files,
        source_texts=s.texts,
        chunker_descriptor=s.chunker_descriptor,
        runner=s.runner,
        rrf_k=rrf_k,
    )


@pytest.mark.parametrize(("top_k", "rrf_k"), [(1, 0), (2, 19), (5, 27)])
def test_b2_uses_pinned_fusion_and_preserves_original_runs(top_k, rrf_k):
    s, lexical = hybrid_fixture(top_k=top_k, rrf_k=rrf_k)
    adapter = hybrid_adapter(s, lexical, rrf_k=rrf_k)
    row = adapter.retrieve()

    assert row.status is VectorStatus.SUCCESS
    assert row.failed_stage is None
    assert row.protocol_fingerprint == s.plan.protocol.fingerprint
    assert row.config_fingerprint == s.plan.arm_config(RagArm.HYBRID).fingerprint
    assert [call[0] for call in lexical.calls] == ["lexical", "fusion"]
    query, vector_k = s.index.calls[0]
    assert lexical.calls[0] == ("lexical", query, top_k)
    _, fuse_query, bm25, cosine, fuse_k, passed_rrf_k = lexical.calls[1]
    assert (fuse_query, vector_k, fuse_k, passed_rrf_k) == (query, top_k, top_k, rrf_k)
    assert bm25 is row.lexical.results and cosine is row.vector.results
    assert (
        len(
            {
                row.vector.native_run_id,
                row.lexical.native_run_id,
                row.fusion.native_run_id,
            }
        )
        == 3
    )
    for receipt, original in (
        (row.vector, s.index.last_results),
        (row.lexical, lexical.lexical_results),
        (row.fusion, lexical.fused_results),
    ):
        assert len(receipt.results) == min(top_k, 3)
        assert all(a is b for a, b in zip(receipt.results, original, strict=True))
        for hit, span in zip(receipt.results, receipt.context, strict=True):
            assert (span.evidence.location, span.text) == (
                s.chunks[hit.chunk_id].location,
                s.chunks[hit.chunk_id].text,
            )
    assert adapter.ledger == (row.vector, row.lexical, row.fusion)
    assert row.vector.invocation.operation is Operation.VECTOR
    assert row.lexical.invocation.operation is Operation.LEXICAL
    assert row.lexical.invocation.invocation_id == row.lexical.physical.invocation_id
    assert row.fusion.invocation is row.fusion.physical is None
    assert (
        row.vector.encoding.parent_invocation_id == row.vector.invocation.invocation_id
    )
    assert adapter.logical_retrieval_calls == 2
    assert s.runner.deadlines == [10, 10, 12, 12]
    assert (
        sum(
            receipt.latency_ns
            for receipt in (
                row.vector.physical.receipt,
                row.lexical.receipt,
                row.fusion.receipt,
            )
        )
        == 4
    )


def test_b2_content_fingerprints_stable_unique_and_sensitive():
    s, lexical = hybrid_fixture()
    adapter = hybrid_adapter(s, lexical)
    first, second = adapter.retrieve(), adapter.retrieve()
    s.encoder.direction = (0.0, 1.0)
    changed = adapter.retrieve()
    assert first.content_fingerprint == second.content_fingerprint
    assert first.content_fingerprint != changed.content_fingerprint
    assert first.vector.content_fingerprint == second.vector.content_fingerprint
    assert first.vector.content_fingerprint != changed.vector.content_fingerprint
    assert (
        first.lexical.content_fingerprint
        == second.lexical.content_fingerprint
        == changed.lexical.content_fingerprint
    )
    assert (
        first.fusion.content_fingerprint
        == second.fusion.content_fingerprint
        == changed.fusion.content_fingerprint
    )
    assert (
        len(
            {
                invocation_id
                for row in (first, second, changed)
                for invocation_id in (
                    row.vector.invocation.invocation_id,
                    row.vector.encoding.invocation_id,
                    row.lexical.invocation_id,
                    row.fusion.invocation_id,
                )
            }
        )
        == 12
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        "query",
        "query_revision",
        "public_arm",
        "vector_index",
        "lexical_revision",
        "lexical_chunk",
        "lexical_k1",
        "lexical_b",
        "postings",
        "posting_count",
        "average",
        "source",
        "encoder",
        "rrf",
        "rrf_bool",
    ],
)
def test_b2_rejects_pin_mismatches_before_dispatch(mismatch):
    s, lexical = hybrid_fixture()
    public = PublicExecutionInput(s.plan, "case-1", RagArm.HYBRID)
    k = 19
    if mismatch == "query":
        public = PublicExecutionInput(s.plan, "case-2", RagArm.HYBRID)
    elif mismatch == "query_revision":
        payload = json.loads(public.to_json())
        payload["initial"]["query"]["revision"]["commit"] = "2" * 40
        object.__setattr__(public, "_canonical_json", json.dumps(payload))
    elif mismatch == "public_arm":
        public = PublicExecutionInput(s.plan, "case-1", RagArm.VECTOR)
    elif mismatch == "vector_index":
        s.index.vectors[next(iter(s.chunks))] = (0.0, -1.0)
    elif mismatch == "lexical_revision":
        lexical._revision = CommitRef(
            repo_id=lexical._revision.repo_id, commit="2" * 40
        )
    elif mismatch == "lexical_chunk":
        lexical._chunks.pop(next(iter(s.chunks)))
    elif mismatch == "lexical_k1":
        lexical._k1 = 2.0
    elif mismatch == "lexical_b":
        lexical._b = float("nan")
    elif mismatch == "postings":
        lexical._postings["changed"] = lexical._postings.pop("send")
    elif mismatch == "posting_count":
        lexical._postings["send"][next(iter(s.chunks))] += 1
    elif mismatch == "average":
        lexical._average_length = 2.0
    elif mismatch == "source":
        key = next(iter(s.texts))
        s.texts[key] = s.texts[key].replace("send", "stop")
    elif mismatch == "encoder":
        s.encoder.spec = replace(s.encoder.spec, revision="different")
    elif mismatch == "rrf":
        k = 20
    else:
        k = True
    with pytest.raises(ValueError):
        hybrid_adapter(s, lexical, rrf_k=k, public=public)
    assert s.index.calls == lexical.calls == s.encoder.calls == []


@pytest.mark.parametrize(
    ("stage", "kind", "expected"),
    [
        (HybridStage.VECTOR, "bad_record", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.LEXICAL, "bad_record", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.FUSION, "bad_record", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.LEXICAL, "wrong_method", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.FUSION, "missing", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.FUSION, "invented", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.LEXICAL, "same_identity", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.FUSION, "same_identity", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.LEXICAL, "too_many", VectorStatus.MALFORMED_OUTPUT),
        (HybridStage.FUSION, "wrong_scorer", VectorStatus.MALFORMED_OUTPUT),
    ],
)
def test_b2_rejects_malformed_rankings_and_preserves_partial_receipts(
    stage, kind, expected
):
    s, lexical = hybrid_fixture(top_k=1)

    def alter(hits):
        if kind == "bad_record":
            return [None]
        if kind == "too_many":
            return hits + hits
        if kind == "missing":
            return []
        if kind == "invented":
            allowed = {
                hit.chunk_id
                for hit in (*lexical.lexical_results, *s.index.last_results)
            }
            change = {"chunk_id": next(iter(s.chunks.keys() - allowed))}
        elif kind == "same_identity":
            change = {"run_id": s.index.last_results[0].run_id}
        elif kind == "wrong_scorer":
            change = {"scorer": "rrf-v1/k=60"}
        else:
            change = {"method": RetrievalMethod.COSINE}
        return [hits[0].model_copy(update=change)]

    if stage is HybridStage.VECTOR:
        s.index.alter = alter
    elif stage is HybridStage.LEXICAL:
        lexical.alter_lexical = alter
    else:
        lexical.alter_fused = alter
    adapter = hybrid_adapter(s, lexical)
    row = adapter.retrieve()
    assert row.status is expected
    assert row.failed_stage is stage
    assert row.content_fingerprint is None
    assert len(adapter.ledger) == list(HybridStage).index(stage) + 1
    if stage is HybridStage.LEXICAL:
        assert row.vector.results and row.fusion is None
    if stage is HybridStage.FUSION:
        assert row.vector.results and row.lexical.results and row.fusion.results == ()


@pytest.mark.parametrize("stage", ["vector", "encoding", "lexical", "fusion"])
@pytest.mark.parametrize("timeout", [False, True])
def test_b2_execution_failures_and_timeouts_preserve_started_operations(stage, timeout):
    s, lexical = hybrid_fixture()
    if stage == "vector":
        s.index.duration = 11 if timeout else 1
        s.index.fail = not timeout
    elif stage == "encoding":
        s.encoder.duration = 11 if timeout else 1
        s.encoder.fail = not timeout
    elif timeout:
        lexical.durations[stage] = 11
    else:
        lexical.fail = stage
    adapter = hybrid_adapter(s, lexical)
    row = adapter.retrieve()
    expected = VectorStatus.TIMEOUT if timeout else VectorStatus.EXECUTION_FAILURE
    failed_stage = HybridStage.VECTOR if stage == "encoding" else HybridStage(stage)
    assert row.status is expected and row.failed_stage is failed_stage
    assert row.content_fingerprint is None
    assert s.runner.active_deadlines == []
    assert adapter.logical_retrieval_calls == (
        1 if failed_stage is HybridStage.VECTOR else 2
    )
    if stage == "encoding":
        assert row.vector.encoding.status is expected
    if failed_stage is not HybridStage.VECTOR:
        assert row.vector.status is VectorStatus.SUCCESS
        assert row.vector.encoding.input_tokens is None
    if failed_stage is HybridStage.FUSION:
        assert row.lexical.status is VectorStatus.SUCCESS
        assert row.fusion.status is expected
        with pytest.raises(VectorBudgetBlocked, match="no authorized retry"):
            adapter.retrieve(retry_of=row.fusion.invocation_id)
    else:
        assert row.fusion is None


@pytest.mark.parametrize("stage", [HybridStage.VECTOR, HybridStage.LEXICAL])
def test_b2_explicit_search_retry_resumes_failed_stage_and_charges_budget(stage):
    s, lexical = hybrid_fixture(max_calls=6)
    adapter = hybrid_adapter(s, lexical)
    if stage is HybridStage.VECTOR:
        s.index.fail = True
    else:
        lexical.fail = "lexical"

    failed = adapter.retrieve()
    failed_id = adapter.ledger[-1].invocation.invocation_id
    assert failed.failed_stage is stage
    count = adapter.logical_retrieval_calls
    with pytest.raises(VectorBudgetBlocked, match="preceding failed invocation"):
        adapter.retrieve()
    with pytest.raises(VectorBudgetBlocked, match="preceding failed invocation"):
        adapter.retrieve(retry_of=uuid4())
    assert adapter.logical_retrieval_calls == count

    s.index.fail = False
    lexical.fail = None
    success = adapter.retrieve(retry_of=failed_id)
    assert success.status is VectorStatus.SUCCESS
    retried = success.vector if stage is HybridStage.VECTOR else success.lexical
    assert retried.invocation.retry_of == failed_id
    assert retried.invocation.invocation_id != failed_id
    assert adapter.logical_retrieval_calls == 3
    assert len(s.index.calls) == (2 if stage is HybridStage.VECTOR else 1)
    if stage is HybridStage.LEXICAL:
        assert success.vector is failed.vector
    assert adapter.retrieve().status is VectorStatus.SUCCESS
    before = (len(s.index.calls), len(lexical.calls))
    with pytest.raises(VectorBudgetBlocked, match="call budget exhausted"):
        adapter.retrieve()
    assert (len(s.index.calls), len(lexical.calls)) == before


def test_b2_retry_allowance_and_shared_remaining_budget_are_enforced():
    s, lexical = hybrid_fixture(max_calls=6)
    adapter = hybrid_adapter(s, lexical)
    lexical.fail = "lexical"
    failed = adapter.retrieve()
    retry = adapter.retrieve(retry_of=failed.lexical.invocation_id)
    with pytest.raises(VectorBudgetBlocked, match="remaining allowance"):
        adapter.retrieve(retry_of=retry.lexical.invocation_id)
    assert adapter.logical_retrieval_calls == 3
    assert len(s.index.calls) == 1 and len(lexical.calls) == 2

    s, lexical = hybrid_fixture(max_calls=6)
    adapter = hybrid_adapter(s, lexical)
    adapter.retrieve()
    adapter.retrieve()
    s.index.fail = True
    failed = adapter.retrieve()
    assert adapter.logical_retrieval_calls == 5
    with pytest.raises(VectorBudgetBlocked, match="call budget exhausted"):
        adapter.retrieve(retry_of=failed.vector.invocation.invocation_id)
    assert len(s.index.calls) == 3 and len(lexical.calls) == 4


@pytest.mark.parametrize(
    ("remaining", "stage", "physical_count"),
    [
        (2, HybridStage.LEXICAL, 1),
        (3, HybridStage.FUSION, 2),
        (4, None, 3),
    ],
)
def test_b2_never_resets_the_case_clock(remaining, stage, physical_count):
    s, lexical = hybrid_fixture(case_deadline=40)
    adapter = hybrid_adapter(s, lexical)
    s.runner.now = 40 - remaining
    row = adapter.retrieve()
    assert row.failed_stage is stage
    assert row.status is (VectorStatus.TIMEOUT if stage else VectorStatus.SUCCESS)
    assert len(adapter.ledger) == physical_count
    assert all(deadline == 40 for deadline in s.runner.deadlines)
    assert row.vector.status is VectorStatus.SUCCESS
    if stage is HybridStage.FUSION:
        assert row.lexical.status is VectorStatus.SUCCESS and row.fusion is None


def test_b2_detects_lexical_index_drift_and_keeps_vector_receipt():
    s, lexical = hybrid_fixture()
    adapter = hybrid_adapter(s, lexical)

    def drift(hits):
        lexical._k1 = 2.0
        return hits

    s.index.alter = drift
    with pytest.raises(ValueError, match="lexical index or fusion"):
        adapter.retrieve()
    assert len(adapter.ledger) == 1 and adapter.ledger[0].status is VectorStatus.SUCCESS
    assert lexical.calls == []
    with pytest.raises(VectorBudgetBlocked, match="no authorized retry"):
        adapter.retrieve()


@pytest.mark.parametrize("empty", [False, True])
def test_b2_fuses_empty_lexical_ranking_using_the_same_approved_interface(empty):
    s, lexical = hybrid_fixture(empty=empty)
    lexical.no_overlap = True
    adapter = hybrid_adapter(s, lexical)
    row = adapter.retrieve()
    assert row.status is VectorStatus.SUCCESS
    assert not row.lexical.results and row.lexical.native_run_id is None
    assert len(row.fusion.results) == (0 if empty else 3)
    assert (row.vector.encoding is None) is empty
    assert adapter.logical_retrieval_calls == 2
    assert lexical.calls[1][0] == "fusion"


def test_b2_isolates_evaluation_labels_and_has_only_approved_operations():
    s, lexical = hybrid_fixture()
    public = PublicExecutionInput(s.plan, "case-1", RagArm.HYBRID)
    payload = json.loads(s.plan.protocol.to_json())
    payload["benchmark"]["label_set_id"] = "alternate-labels"
    new_plan = replace(
        s.plan, protocol=ProductionProtocol.from_json(json.dumps(payload))
    )
    new_public = PublicExecutionInput(new_plan, "case-1", RagArm.HYBRID)
    assert s.plan.protocol.fingerprint != new_plan.protocol.fingerprint
    assert public.to_json() == new_public.to_json()
    adapter = hybrid_adapter(s, lexical, public=new_public)
    s.runner.encoder_tokens = 0
    row = adapter.retrieve()
    assert row.vector.encoding.input_tokens == 0
    assert row.lexical.receipt.input_tokens is row.fusion.receipt.input_tokens is None
    assert [
        entry.invocation.operation
        for entry in adapter.ledger
        if entry.invocation is not None
    ] == [
        Operation.VECTOR,
        Operation.LEXICAL,
    ]
    for call in (*s.index.calls, *lexical.calls):
        query = call[0] if isinstance(call[0], UserQuery) else call[1]
        assert set(query.model_dump()) == {"query_id", "revision", "text"}
    assert "alternate-labels" not in new_public.to_json()
    initial = json.loads(new_public.to_json())["initial"]
    assert initial["graph"] is None
    assert initial["controls"]["lexical"] is True
    assert all(
        initial["controls"][name] is False
        for name in ("graph", "guard_expansion", "guard_metadata", "recovery")
    )


def test_b2_search_receipts_fit_unchanged_production_ledger_after_retry():
    s, lexical = hybrid_fixture()
    adapter = hybrid_adapter(s, lexical)
    lexical.fail = "lexical"
    failed = adapter.retrieve()
    lexical.fail = None
    row = adapter.retrieve(retry_of=failed.lexical.invocation_id)
    assert row.status is VectorStatus.SUCCESS
    assert adapter.logical_retrieval_calls == 3
    execution = _complete_execution(s, adapter, row, RagArm.HYBRID, s.runner.now)
    validate_initial_execution(
        s.plan, RagArm.HYBRID, execution, files=s.files, source_texts=s.texts
    )


def _complete_execution(s, adapter, row, arm, finish_offset):
    assert row.status is VectorStatus.SUCCESS
    query = s.index.calls[-1][0]
    context = row.context if arm is RagArm.VECTOR else row.fusion.context
    generation = Invocation(
        invocation_id=uuid4(),
        operation=Operation.GENERATE,
        offset_ns=finish_offset,
    )
    ledger = tuple(entry for entry in adapter.ledger if entry.invocation is not None)
    return InitialExecution(
        plan_fingerprint=row.plan_fingerprint,
        config_fingerprint=row.config_fingerprint,
        guard_metadata=False,
        artifact=Artifact(
            query=query,
            context=context,
            answer=GeneratedAnswer(
                query_id=query.query_id,
                answer_id=uuid4(),
                claims=[
                    AnswerClaim(
                        text="Fixture answer.",
                        evidence_ids=[context[0].evidence.evidence_id],
                    )
                ],
            ),
        ),
        invocations=tuple(entry.invocation for entry in ledger) + (generation,),
        receipts=tuple(entry.physical for entry in ledger)
        + (
            PhysicalReceipt(
                invocation_id=generation.invocation_id,
                receipt=Receipt(stage=Stage.MODEL, accepted=True, latency_ns=1),
            ),
        ),
    )


def _ranked_content(records):
    return [hit.model_dump(mode="json", exclude={"run_id"}) for hit in records]


@pytest.mark.parametrize("encoding_usage", [None, 0, 7])
def test_integrated_matched_b1_b2_runs_validate_against_production_ledger(
    encoding_usage,
):
    s, lexical = hybrid_fixture(top_k=2)
    b1_public = json.loads(
        PublicExecutionInput(s.plan, "case-1", RagArm.VECTOR).to_json()
    )
    b2_public = json.loads(
        PublicExecutionInput(s.plan, "case-1", RagArm.HYBRID).to_json()
    )
    common = b1_public["initial"]
    lexical_pin = ComponentPin(
        component="lexical",
        version=hybrid_lexical_pin(lexical, s.index.revision, s.chunks, rrf_k=19),
    )
    assert b2_public == {
        "initial": common
        | {
            "controls": common["controls"]
            | {"arm": RagArm.HYBRID.value, "lexical": True},
            "corpus": common["corpus"]
            | {
                "components": sorted(
                    [
                        *common["corpus"]["components"],
                        lexical_pin.model_dump(mode="json"),
                    ],
                    key=lambda pin: pin["component"],
                ),
            },
        },
        "recovery": None,
    }

    s.runner.encoder_tokens = encoding_usage
    b1 = s.adapter()
    first = b1.retrieve()
    first_native = tuple(s.index.last_results)
    assert lexical.calls == []
    b1_execution = _complete_execution(s, b1, first, RagArm.VECTOR, s.runner.now)
    start = s.runner.now
    b2 = hybrid_adapter(s, lexical)
    second = b2.retrieve()
    b2_execution = _complete_execution(
        s, b2, second, RagArm.HYBRID, s.runner.now - start
    )

    assert s.index.calls[0] == s.index.calls[1] == (s.index.calls[0][0], 2)
    assert s.encoder.calls == [s.index.calls[0][0].text] * 2
    assert [call[0] for call in lexical.calls] == ["lexical", "fusion"]
    assert lexical.calls[0][1:] == (s.index.calls[0][0], 2)
    assert lexical.calls[1][1:] == (
        s.index.calls[0][0],
        second.lexical.results,
        second.vector.results,
        2,
        19,
    )
    assert all(a is b for a, b in zip(first.results, first_native, strict=True))
    assert all(
        a is b for a, b in zip(second.vector.results, s.index.last_results, strict=True)
    )
    assert _ranked_content(first.results) == _ranked_content(second.vector.results)
    assert first.content_fingerprint == second.vector.content_fingerprint
    assert first.context == second.vector.context
    assert (
        len(
            {
                first.native_run_id,
                second.vector.native_run_id,
                second.lexical.native_run_id,
                second.fusion.native_run_id,
            }
        )
        == 4
    )

    vector_ids = (first.invocation.invocation_id, first.encoding.invocation_id)
    hybrid_ids = (
        second.vector.invocation.invocation_id,
        second.vector.encoding.invocation_id,
        second.lexical.invocation_id,
        second.fusion.invocation_id,
    )
    assert len(set(vector_ids + hybrid_ids)) == 6
    assert len(b1.ledger) == 1 and b2.logical_retrieval_calls == 2
    assert (
        first.encoding.input_tokens
        == second.vector.encoding.input_tokens
        == encoding_usage
    )
    for vector in (first, second.vector):
        assert vector.encoding.parent_invocation_id == vector.invocation.invocation_id
        assert (
            vector.physical.receipt.latency_ns == 2 and vector.encoding.latency_ns == 1
        )
        assert vector.physical.receipt.input_tokens is None
    assert (
        second.lexical.receipt.input_tokens
        is second.fusion.receipt.input_tokens
        is None
    )
    for arm, execution, operations, finish in (
        (RagArm.VECTOR, b1_execution, (Operation.VECTOR, Operation.GENERATE), 2),
        (
            RagArm.HYBRID,
            b2_execution,
            (Operation.VECTOR, Operation.LEXICAL, Operation.GENERATE),
            4,
        ),
    ):
        assert tuple(call.operation for call in execution.invocations) == operations
        assert execution.invocations[-1].offset_ns == finish
        assert execution.receipts[-1].receipt.input_tokens is None
        validate_initial_execution(
            s.plan, arm, execution, files=s.files, source_texts=s.texts
        )


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_integrated_label_only_edit_leaves_replayed_requests_and_rankings_unchanged(
    arm,
):
    s, lexical = hybrid_fixture()
    original = PublicExecutionInput(s.plan, "case-1", arm)
    original_protocol_fingerprint = s.plan.protocol.fingerprint
    adapter = (
        s.adapter(original)
        if arm is RagArm.VECTOR
        else hybrid_adapter(s, lexical, public=original)
    )
    first = adapter.retrieve()
    observed = (s.index.calls[-1], s.encoder.calls[-1], tuple(lexical.calls))
    payload = json.loads(s.plan.protocol.to_json())
    payload["benchmark"]["label_set_id"] = "review-label-revision"
    payload["benchmark"]["label_set_version"] = "2"
    dataset = "a" * 64
    payload["dataset_fingerprint"] = dataset
    for config in payload["arm_configs"]:
        config["dataset_fingerprint"] = dataset
    s.plan = replace(s.plan, protocol=ProductionProtocol.from_json(json.dumps(payload)))
    revised = PublicExecutionInput(s.plan, "case-1", arm)
    assert s.plan.protocol.fingerprint != original_protocol_fingerprint
    assert revised.to_json() == original.to_json()

    replay = (
        s.adapter(revised)
        if arm is RagArm.VECTOR
        else hybrid_adapter(s, lexical, public=revised)
    )
    second = replay.retrieve()
    assert first.status is second.status is VectorStatus.SUCCESS
    assert first.plan_fingerprint != second.plan_fingerprint
    assert first.config_fingerprint != second.config_fingerprint
    assert first.content_fingerprint == second.content_fingerprint
    assert (s.index.calls[-1], s.encoder.calls[-1]) == observed[:2]
    if arm is RagArm.HYBRID:
        for before, after in (
            (first.vector, second.vector),
            (first.lexical, second.lexical),
            (first.fusion, second.fusion),
        ):
            assert _ranked_content(before.results) == _ranked_content(after.results)
            assert before.content_fingerprint == after.content_fingerprint
            assert before.native_run_id != after.native_run_id
        assert lexical.calls[-2] == observed[2][0]
        _, query, bm25, cosine, top_k, rrf_k = lexical.calls[-1]
        _, prev_query, prev_bm25, prev_cosine, prev_k, prev_rrf = observed[2][1]
        assert (query, top_k, rrf_k) == (prev_query, prev_k, prev_rrf)
        assert _ranked_content(bm25) == _ranked_content(prev_bm25)
        assert _ranked_content(cosine) == _ranked_content(prev_cosine)
    else:
        assert _ranked_content(first.results) == _ranked_content(second.results)
        assert lexical.calls == []


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_integrated_source_and_native_list_mutation_isolation(arm):
    s, lexical = hybrid_fixture()
    public = PublicExecutionInput(s.plan, "case-1", arm)
    adapter = (
        s.adapter(public)
        if arm is RagArm.VECTOR
        else hybrid_adapter(s, lexical, public=public)
    )
    # Replacing caller containers after construction cannot change the pinned request.
    chunks = dict(s.chunks)
    s.chunks.clear()
    s.files.clear()
    s.texts.clear()
    object.__setattr__(public, "_canonical_json", "{}")
    first = adapter.retrieve()
    vector = first if arm is RagArm.VECTOR else first.vector
    original_hit = vector.results[0]
    assert first.status is VectorStatus.SUCCESS
    assert original_hit is s.index.last_results[0]
    with pytest.raises(ValidationError, match="frozen"):
        original_hit.rank = 7
    s.index.last_results.clear()
    lexical.lexical_results.clear()
    lexical.fused_results.clear()
    assert vector.results[0] is original_hit
    assert vector.context[0].text == chunks[original_hit.chunk_id].text
    if arm is RagArm.HYBRID:
        assert first.lexical.results and first.fusion.results
    second = adapter.retrieve()
    assert first.content_fingerprint == second.content_fingerprint


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_integrated_retry_receipt_lineage_and_validator_rejects_tampering(arm):
    s, lexical = hybrid_fixture()
    if arm is RagArm.VECTOR:
        adapter = s.adapter()
        s.encoder.fail = True
    else:
        adapter = hybrid_adapter(s, lexical)
        lexical.fail = "lexical"
    failed = adapter.retrieve()
    assert failed.status is VectorStatus.EXECUTION_FAILURE
    charged = adapter.ledger[-1]
    assert charged.physical.receipt.accepted is False
    assert failed.content_fingerprint is None
    with pytest.raises(VectorBudgetBlocked, match="preceding failed invocation"):
        adapter.retrieve()
    s.encoder.fail = False
    lexical.fail = None
    result = adapter.retrieve(retry_of=charged.invocation.invocation_id)
    execution = _complete_execution(s, adapter, result, arm, s.runner.now)
    assert len(execution.invocations) - 1 == (2 if arm is RagArm.VECTOR else 3)
    assert len(s.index.calls) == (2 if arm is RagArm.VECTOR else 1)
    source = {"files": s.files, "source_texts": s.texts}
    validate_initial_execution(s.plan, arm, execution, **source)

    calls = list(execution.invocations)
    retried = next(
        index for index, call in enumerate(calls) if call.retry_of is not None
    )
    calls[retried] = calls[retried].model_copy(update={"retry_of": uuid4()})
    tampered = execution.model_copy(update={"invocations": tuple(calls)})
    with pytest.raises(ValueError, match="unauthorized initial invocation retry"):
        validate_initial_execution(s.plan, arm, tampered, **source)
    receipts = list(execution.receipts)
    receipts[retried] = receipts[retried].model_copy(
        update={"invocation_id": charged.invocation.invocation_id},
    )
    tampered = execution.model_copy(update={"receipts": tuple(receipts)})
    with pytest.raises(ValueError, match="duplicate or mismatched invocation"):
        validate_initial_execution(s.plan, arm, tampered, **source)


def test_integrated_case_deadline_can_expire_between_b2_stages():
    s, _ = hybrid_fixture(case_deadline=40)
    b1 = s.adapter()
    s.runner.now = 37
    first = b1.retrieve()
    complete = _complete_execution(s, b1, first, RagArm.VECTOR, s.runner.now)
    validate_initial_execution(
        s.plan, RagArm.VECTOR, complete, files=s.files, source_texts=s.texts
    )

    h, lexical = hybrid_fixture(case_deadline=40)
    b2 = hybrid_adapter(h, lexical)
    h.runner.now = 37
    second = b2.retrieve()
    assert first.content_fingerprint == second.vector.content_fingerprint
    assert (
        second.status is VectorStatus.TIMEOUT
        and second.failed_stage is HybridStage.FUSION
    )
    assert second.lexical.status is VectorStatus.SUCCESS
    assert second.content_fingerprint is second.fusion is None
    assert b2.logical_retrieval_calls == 2
    assert h.runner.now == 40
    assert h.runner.deadlines == [40, 40, 40, 40]
    assert [call[0] for call in lexical.calls] == ["lexical"]
    assert b2.ledger == (second.vector, second.lexical)
    with pytest.raises(VectorBudgetBlocked, match="no authorized retry"):
        b2.retrieve(retry_of=second.lexical.invocation_id)

    # A vector artifact alone cannot complete the B2 ledger here.
    incomplete = complete.model_copy(
        update={
            "plan_fingerprint": second.plan_fingerprint,
            "config_fingerprint": second.config_fingerprint,
            "invocations": (second.vector.invocation, second.lexical.invocation),
            "receipts": (second.vector.physical, second.lexical.physical),
        }
    )
    with pytest.raises(ValueError, match="missing a successful required operation"):
        validate_initial_execution(
            h.plan, RagArm.HYBRID, incomplete, files=h.files, source_texts=h.texts
        )


def test_integrated_b2_does_not_spend_the_last_call_on_an_incomplete_hybrid_attempt():
    s, lexical = hybrid_fixture(max_calls=7)
    b1 = s.adapter()
    b2 = hybrid_adapter(s, lexical)
    for _ in range(6):
        assert b1.retrieve().status is VectorStatus.SUCCESS
    for _ in range(3):
        assert b2.retrieve().status is VectorStatus.SUCCESS
    assert len(b1.ledger) == b2.logical_retrieval_calls == 6
    before = (len(s.index.calls), len(s.encoder.calls), len(lexical.calls))
    with pytest.raises(VectorBudgetBlocked, match="call budget exhausted"):
        b2.retrieve()
    assert (len(s.index.calls), len(s.encoder.calls), len(lexical.calls)) == before
    assert b1.retrieve().status is VectorStatus.SUCCESS
    with pytest.raises(VectorBudgetBlocked, match="call budget exhausted"):
        b1.retrieve()


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_integrated_malformed_vector_run_cannot_produce_a_completed_outcome(arm):
    s, lexical = hybrid_fixture()

    def wrong_scorer(hits):
        hits[0] = hits[0].model_copy(update={"scorer": "wrong-offline-scorer"})
        return hits

    s.index.alter = wrong_scorer
    adapter = s.adapter() if arm is RagArm.VECTOR else hybrid_adapter(s, lexical)
    row = adapter.retrieve()
    vector = row if arm is RagArm.VECTOR else row.vector
    assert vector.status is VectorStatus.MALFORMED_OUTPUT
    assert vector.encoding.status is VectorStatus.SUCCESS
    assert vector.results == () and vector.content_fingerprint is None
    assert adapter.ledger == (vector,)
    assert lexical.calls == []
    if arm is RagArm.HYBRID:
        assert row.failed_stage is HybridStage.VECTOR
        assert row.lexical is row.fusion is None


def test_integrated_synthetic_proof_does_not_authorize_production_readiness():
    s, lexical = hybrid_fixture()
    b1 = s.adapter().retrieve()
    b2 = hybrid_adapter(s, lexical).retrieve()
    assert b1.status is b2.status is VectorStatus.SUCCESS
    cfg = s.plan.arm_config(RagArm.HYBRID)
    pins = {pin.component: pin.version for pin in cfg.components}
    declarations = []
    for role, pin, capability, report in (
        (AdapterRole.VECTOR, "retrieval", AdapterCapability.VECTOR_RANK, b1),
        (AdapterRole.LEXICAL, "lexical", AdapterCapability.LEXICAL_FUSION, b2),
    ):
        identity = ComponentPin(component=role.value, version=pins[pin])
        proof = AdapterVerification(
            role=role,
            identity=identity,
            revision=s.index.revision,
            capabilities=(capability,),
            basis=VerificationBasis.SYNTHETIC,
            report_sha256=report.content_fingerprint,
        )
        declarations.append(
            AdapterReadiness(
                role=role,
                identity=identity,
                available=True,
                capabilities=(capability,),
                verification=proof,
            )
        )
    preflight = preflight_adapters(
        s.plan,
        tuple(declarations),
        trusted_evidence=frozenset(
            item.verification.fingerprint for item in declarations
        ),
    )
    assert not preflight.ready
    blockers = {entry.role: entry.kind for entry in preflight.blockers}
    assert (
        blockers[AdapterRole.VECTOR]
        is blockers[AdapterRole.LEXICAL]
        is BlockerKind.UNVERIFIED
    )


def _published_scenario():
    revision = CommitRef(repo_id="fixture/published-chunker", commit="4" * 40)
    files, texts, chunks = {}, {}, {}
    for name, text in (
        ("Exact.txt", "Find fixture function 1."),
        ("Other.txt", "Find fixture function 1. Find fixture function 1."),
    ):
        fid = revision.file_id_for(name)
        file = SourceFile(file_id=fid, revision=revision, path=name, line_count=1)
        (chunk,) = chunking.chunk_file(file, text, chunk_size=1, overlap=0)
        chunks[chunk.chunk_id] = chunk
        files[fid], texts[fid] = file, text
    encoder = FakeEncoder()
    index = ConcreteExactVectorIndex(
        revision,
        encoder.spec,
        encoder.encode_chunks(tuple(chunks.values())),
        chunks=chunks.values(),
        files=files,
        source_texts=texts,
    )
    lexical = ConcreteBM25Index(
        revision, chunks=chunks.values(), files=files, source_texts=texts, b=0
    )
    plan = _make_fixture(
        revision,
        encoder_pin=encoder_fingerprint(encoder.spec),
        index_pin=vector_index_fingerprint(
            index,
            encoder.spec,
            revision,
            chunker_descriptor=PUBLISHED_DESCRIPTOR,
            chunks=chunks,
            files=files,
            source_texts=texts,
        ),
        chunker_pin=chunker_binding_fingerprint(PUBLISHED_DESCRIPTOR),
        top_k=2,
        max_calls=7,
        case_deadline=100,
    )
    s = Scenario(
        plan,
        index,
        encoder,
        SyntheticDeadlineRunner(),
        chunks,
        files,
        texts,
        PUBLISHED_DESCRIPTOR,
    )
    _pin_lexical(s, lexical, 19)
    return s, lexical


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_published_chunker_binding_dispatches_original_chunks(arm, monkeypatch):
    s, lexical = _published_scenario()
    original = {key: chunk.model_dump_json() for key, chunk in s.chunks.items()}
    search = s.index.search
    requests = []

    def observed_search(query, encoder, *, top_k):
        requests.append((query, top_k))
        return search(query, encoder, top_k=top_k)

    monkeypatch.setattr(s.index, "search", observed_search)
    monkeypatch.setattr(s.index, "calls", requests, raising=False)
    adapter = s.adapter() if arm is RagArm.VECTOR else hybrid_adapter(s, lexical)
    result = adapter.retrieve()
    assert result.status is VectorStatus.SUCCESS
    vector = result if arm is RagArm.VECTOR else result.vector
    exact = next(
        chunk for chunk in s.chunks.values() if chunk.text == requests[0][0].text
    )
    assert vector.results[0].chunk_id == exact.chunk_id
    assert vector.results[0].raw_score == pytest.approx(1)
    assert {row.run_id for row in vector.results} == {vector.native_run_id}
    if arm is RagArm.HYBRID:
        assert result.lexical.results[-1].chunk_id == exact.chunk_id
        assert [row.chunk_id for row in result.fusion.results] == sorted(original)
    execution = _complete_execution(s, adapter, result, arm, s.runner.now)
    validate_initial_execution(
        s.plan, arm, execution, files=s.files, source_texts=s.texts
    )
    assert original == {key: chunk.model_dump_json() for key, chunk in s.chunks.items()}
    for key, chunk in s.chunks.items():
        payload = ["chunk", chunk.location.file_id, 1, 1, PUBLISHED_DESCRIPTOR]
        expected = hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode()
        ).hexdigest()
        assert key == chunk.chunk_id == expected[:32]
        assert chunk.chunker_version == PUBLISHED_DESCRIPTOR


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
@pytest.mark.parametrize(
    "other_pin",
    [
        "a" * 40,
        "b" * 64,
        "8fd38ceac4405b9eb334d464252898f0982d1f9cff5b2509f473585dca9d2809",
        hashlib.sha256(CHUNKER_DESCRIPTOR.encode()).hexdigest(),
        hashlib.sha256(
            b'["eere-chunker-binding-v2",{"descriptor":"code-lines-v1/size=3/overlap=0",'
            b'"implementation_sha256":"8fd38ceac4405b9eb334d464252898f0982d1f9cff5b2509f473585dca9d2809"}]'
        ).hexdigest(),
        hashlib.sha256(
            b'["eere-chunker-binding-v1",{"descriptor":"code-lines-v1/size=3/overlap=0",'
            b'"implementation_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]'
        ).hexdigest(),
    ],
    ids=[
        "full-git-id",
        "unrelated-digest",
        "bare-implementation",
        "descriptor-only",
        "wrong-domain",
        "wrong-implementation",
    ],
)
def test_adapters_reject_wrong_binding_before_dispatch(arm, empty, other_pin):
    s, lexical = hybrid_fixture(empty=empty)
    payload = json.loads(s.plan.protocol.to_json())
    for pin in payload["pins"]:
        if pin["component"] == "chunker":
            pin["version"] = other_pin
    s.plan = replace(s.plan, protocol=ProductionProtocol.from_json(json.dumps(payload)))
    with pytest.raises(ValueError, match="chunker binding differs"):
        if arm is RagArm.VECTOR:
            s.adapter()
        else:
            hybrid_adapter(s, lexical)
    assert s.index.calls == s.encoder.calls == lexical.calls == []


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_empty_corpus_preserves_valid_verified_binding(arm):
    s, lexical = hybrid_fixture(empty=True)
    adapter = s.adapter() if arm is RagArm.VECTOR else hybrid_adapter(s, lexical)
    outcome = adapter.retrieve()
    assert outcome.status is VectorStatus.SUCCESS
    vector = outcome if arm is RagArm.VECTOR else outcome.vector
    assert not vector.results and vector.native_run_id is None
    assert vector.encoding is None and s.encoder.calls == []
    if arm is RagArm.HYBRID:
        assert not outcome.lexical.results and not outcome.fusion.results
        assert [call[0] for call in lexical.calls] == ["lexical", "fusion"]


@pytest.mark.parametrize("arm", [RagArm.VECTOR, RagArm.HYBRID])
def test_revalidates_binding_before_search_on_empty_corpus(arm):
    s, lexical = hybrid_fixture(empty=True)
    adapter = s.adapter() if arm is RagArm.VECTOR else hybrid_adapter(s, lexical)
    adapter._chunker_descriptor = "code-lines-v1/size=4/overlap=0"
    with pytest.raises(ValueError, match="chunker binding differs"):
        adapter.retrieve()
    assert adapter.ledger == ()
    assert s.index.calls == s.encoder.calls == lexical.calls == []


@pytest.mark.parametrize("stage", ["lexical", "fusion"])
def test_hybrid_rechecks_binding_after_previous_stage(stage, monkeypatch):
    s, lexical = hybrid_fixture()
    adapter = hybrid_adapter(s, lexical)
    if stage == "lexical":
        owner, method = s.index, "search"
        expected = []
    else:
        owner, method = lexical, "search"
        expected = ["lexical"]
    original = getattr(owner, method)

    def substitute(*args, **kwargs):
        result = original(*args, **kwargs)
        adapter._chunker_descriptor = "code-lines-v1/size=4/overlap=0"
        return result

    monkeypatch.setattr(owner, method, substitute)
    with pytest.raises(ValueError, match="chunker binding differs"):
        adapter.retrieve()
    assert [call[0] for call in lexical.calls] == expected


def test_chunker_identity_accepts_only_exact_lf_or_crlf():
    approved = Path(chunking.__file__).read_bytes().replace(b"\r\n", b"\n")
    expected = "8fd38ceac4405b9eb334d464252898f0982d1f9cff5b2509f473585dca9d2809"
    assert _chunker_source_sha256(approved) == expected
    assert _chunker_source_sha256(approved.replace(b"\n", b"\r\n")) == expected
    with pytest.raises(ValueError, match="line endings"):
        _chunker_source_sha256(approved.replace(b"\n", b"\r\n", 1))
    with pytest.raises(ValueError, match="approved source"):
        _chunker_source_sha256(approved.replace(b"return sorted", b"return list"))
    with pytest.raises(ValueError, match="approved source"):
        _chunker_source_sha256(b"\xef\xbb\xbf" + approved)


def test_chunker_binding_rejects_loaded_function_substitution(monkeypatch):
    s = scenario()
    adapter = s.adapter()
    monkeypatch.setattr(chunking, "_windows", lambda *_: iter(()))
    with pytest.raises(ValueError, match="loaded chunker functions differ"):
        chunker_binding_fingerprint(CHUNKER_DESCRIPTOR)
    with pytest.raises(ValueError, match="loaded chunker functions differ"):
        adapter.retrieve()
    assert adapter.ledger == () and s.index.calls == s.encoder.calls == []


def test_chunker_binding_rejects_other_source_root(monkeypatch, tmp_path):
    substitute = tmp_path / "chunking.py"
    substitute.write_bytes(Path(chunking.__file__).read_bytes())
    monkeypatch.setattr(chunking, "__file__", str(substitute))
    with pytest.raises(ValueError, match="evaluation source tree"):
        chunker_binding_fingerprint(CHUNKER_DESCRIPTOR)
