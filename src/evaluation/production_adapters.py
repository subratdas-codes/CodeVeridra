"""Production B1 and B2 handoffs for deadline-aware offline contract doubles."""

import hashlib
import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from io import StringIO
from pathlib import Path
from sys import float_info
from threading import Lock
from types import CodeType
from typing import Generic, Protocol, TypeVar
from uuid import UUID, uuid4

from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import ContextSpan, Receipt, Stage
from src.evaluation.production_protocol import (
    Invocation,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    PublicExecutionInput,
    _chunker_binding_fingerprint,
    _validate_chunker_descriptor,
    validate_public_execution_input,
)
from src.retrieval import chunking
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import UserQuery
from src.schemas.repository import CommitRef, SourceFile, SourceID
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)

_FORMAT = "exact-cosine-v1"
_APPROVED_CHUNKER_SHA256 = (
    "8fd38ceac4405b9eb334d464252898f0982d1f9cff5b2509f473585dca9d2809"
)
_T = TypeVar("_T")


class EncoderSpec(Protocol):
    """Fields of the pinned Dinesh encoder specification."""

    model: str
    revision: str
    dimension: int
    normalization: str


class TextEncoder(Protocol):
    spec: EncoderSpec

    def encode_text(self, text: str) -> tuple[float, ...]: ...


class ExactVectorIndex(Protocol):
    # Pinned index JSON serializes vectors and IDs, while the chunks live in this map.
    _chunks: Mapping[SourceID, CodeChunk]

    def to_json(self) -> str: ...

    def search(
        self, query: UserQuery, encoder: TextEncoder, *, top_k: int
    ) -> list[RetrievalResult]: ...


class BM25Index(Protocol):
    """Pinned search/fuse interfaces and index state (there is no serializer)."""

    _revision: CommitRef
    _chunks: Mapping[SourceID, CodeChunk]
    _k1: float
    _b: float
    _lengths: Mapping[SourceID, int]
    _postings: Mapping[str, Mapping[SourceID, int]]
    _average_length: float

    def search(self, query: UserQuery, *, top_k: int) -> list[RetrievalResult]: ...

    def fuse(
        self,
        query: UserQuery,
        bm25: Sequence[RetrievalResult],
        cosine: Sequence[RetrievalResult],
        *,
        top_k: int,
        rrf_k: int,
    ) -> list[RetrievalResult]: ...


@dataclass(frozen=True, slots=True)
class TimedValue(Generic[_T]):
    value: _T
    input_tokens: int | None = None


class OfflineDeadlineRunner(Protocol):
    """Trusted double boundary. Use one monotonic clock for all nested calls.

    Enter work at most once. Enforce the absolute deadline during execution,
    raise TimeoutError on expiry, and leave no work running upon return or
    failure. Supports nested calls with the same deadline and optional measured
    encoder input usage. A synchronous call bracketed by clock checks is
    insufficient. This interface has no production provider implementation.
    """

    def now_ns(self) -> int: ...

    def run_before(
        self, deadline_ns: int, work: Callable[[], _T]
    ) -> TimedValue[_T]: ...


class VectorBudgetBlocked(RuntimeError):
    """No new search attempt was authorized or dispatched."""


class VectorStatus(StrEnum):
    SUCCESS = "success"
    TIMEOUT = "timeout"
    MALFORMED_OUTPUT = "malformed_output"
    EXECUTION_FAILURE = "execution_failure"


class _MalformedOutput(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class QueryEncodingReceipt:
    invocation_id: UUID
    parent_invocation_id: UUID
    offset_ns: int
    latency_ns: int
    status: VectorStatus
    input_tokens: int | None


@dataclass(frozen=True, slots=True)
class VectorRetrievalReceipt:
    protocol_fingerprint: str
    plan_fingerprint: str
    config_fingerprint: str
    query_id: UUID
    invocation: Invocation
    physical: PhysicalReceipt
    encoding: QueryEncodingReceipt | None
    status: VectorStatus
    native_run_id: UUID | None = None
    content_fingerprint: str | None = None
    results: tuple[RetrievalResult, ...] = ()
    context: tuple[ContextSpan, ...] = ()


class HybridStage(StrEnum):
    VECTOR = "vector"
    LEXICAL = "lexical"
    FUSION = "fusion"


@dataclass(frozen=True, slots=True)
class HybridStageReceipt:
    stage: HybridStage
    invocation_id: UUID
    offset_ns: int
    receipt: Receipt
    status: VectorStatus
    invocation: Invocation | None
    physical: PhysicalReceipt | None
    native_run_id: UUID | None
    content_fingerprint: str | None
    results: tuple[RetrievalResult, ...]
    context: tuple[ContextSpan, ...]


@dataclass(frozen=True, slots=True)
class HybridRetrievalReceipt:
    protocol_fingerprint: str
    plan_fingerprint: str
    config_fingerprint: str
    query_id: UUID
    status: VectorStatus
    failed_stage: HybridStage | None
    vector: VectorRetrievalReceipt | None
    lexical: HybridStageReceipt | None
    fusion: HybridStageReceipt | None
    content_fingerprint: str | None


def _canonical(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _fingerprint(domain: str, payload: object) -> str:
    return hashlib.sha256(_canonical([domain, payload]).encode("utf-8")).hexdigest()


def _encoder_fields(spec: EncoderSpec) -> dict[str, str | int]:
    fields = {
        "model": spec.model,
        "revision": spec.revision,
        "dimension": spec.dimension,
        "normalization": spec.normalization,
    }
    if (
        type(spec.model) is not str
        or not spec.model.strip()
        or type(spec.revision) is not str
        or not spec.revision.strip()
        or type(spec.dimension) is not int
        or spec.dimension < 1
        or type(spec.normalization) is not str
        or spec.normalization != "l2"
    ):
        raise ValueError("invalid encoder specification")
    return fields


def encoder_fingerprint(spec: EncoderSpec) -> str:
    """Pin the full encoding space as a SHA-256 component version."""
    return _fingerprint("eere-encoder-space-v1", _encoder_fields(spec))


def _chunker_source_sha256(source: bytes) -> str:
    """Verify raw Git bytes or their exact Windows CRLF checkout representation."""
    canonical = source.replace(b"\r\n", b"\n")
    if b"\r" in canonical or source not in (
        canonical,
        canonical.replace(b"\n", b"\r\n"),
    ):
        raise ValueError("unexpected chunker source line endings")
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != _APPROVED_CHUNKER_SHA256:
        raise ValueError("chunker implementation differs from the approved source")
    return digest


def _verified_chunker_sha256() -> str:
    expected = Path(__file__).resolve().parents[1] / "retrieval" / "chunking.py"
    path = Path(chunking.__file__).resolve()
    if path != expected:
        raise ValueError(
            "chunker module must originate from the evaluation source tree"
        )
    source = path.read_bytes()
    digest = _chunker_source_sha256(source)
    module_code = compile(source, str(path), "exec", dont_inherit=True)
    # The source check alone would miss stale bytecode or replaced local functions.
    for code in module_code.co_consts:
        if isinstance(code, CodeType) and code != getattr(
            getattr(chunking, code.co_name, None), "__code__", None
        ):
            raise ValueError("loaded chunker functions differ from the approved source")
    return digest


def chunker_binding_fingerprint(descriptor: str) -> str:
    """Pin the approved in-tree chunker implementation and one emitted configuration."""
    return _chunker_binding_fingerprint(_verified_chunker_sha256(), descriptor)


def _unit_vector(values: Sequence[float], dimension: int) -> tuple[float, ...]:
    if type(values) not in (list, tuple) or len(values) != dimension:
        raise ValueError("invalid vector dimension")
    if any(
        type(value) not in (int, float)
        or not -1.000000000001 <= value <= 1.000000000001
        for value in values
    ):
        raise ValueError("invalid or non-finite vector component")
    vector = tuple(float(value) for value in values)
    if not math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-12):
        raise ValueError("expected an L2 unit vector")
    return vector


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field in vector index snapshot")
        result[key] = value
    return result


def vector_index_fingerprint(
    index: ExactVectorIndex,
    spec: EncoderSpec,
    revision: CommitRef,
    *,
    chunker_descriptor: str,
    chunks: Mapping[SourceID, CodeChunk],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> str:
    """Validate and hash actual index rows joined to their pinned source corpus."""
    _validate_chunker_descriptor(chunker_descriptor)
    snapshot = json.loads(index.to_json(), object_pairs_hook=_unique_object)
    if (
        type(snapshot) is not dict
        or snapshot.keys() != {"format", "revision", "encoder", "rows"}
        or snapshot["format"] != _FORMAT
        or type(snapshot["rows"]) is not list
    ):
        raise ValueError("invalid exact vector index snapshot")
    if CommitRef.model_validate(snapshot["revision"]) != revision:
        raise ValueError("vector index revision differs from protocol")
    fields = _encoder_fields(spec)
    if _canonical(snapshot["encoder"]) != _canonical(fields):
        raise ValueError(
            "vector index encoder specification differs from query encoder"
        )

    if files.keys() != source_texts.keys():
        raise ValueError("source files and text differ in coverage")
    if index._chunks.keys() != chunks.keys():
        raise ValueError("vector index chunks differ from pinned corpus")

    corpus = {}
    for key, source in files.items():
        if type(source) is not SourceFile or type(source_texts[key]) is not str:
            raise ValueError("invalid source corpus record")
        source = SourceFile.model_validate(source.model_dump())
        if (
            source.file_id != key
            or source.revision != revision
            or sum(1 for _ in StringIO(source_texts[key], newline=""))
            != source.line_count
        ):
            raise ValueError("source corpus metadata differs from pinned snapshot")
        corpus[key] = [source.model_dump(mode="json"), source_texts[key]]

    rows = {}
    for row in snapshot["rows"]:
        if type(row) is not dict or row.keys() != {"chunk_id", "vector"}:
            raise ValueError("invalid vector index row")
        key = row["chunk_id"]
        if type(key) is not str or key in rows or key not in chunks:
            raise ValueError("duplicate or unknown vector index chunk ID")
        chunk, indexed = chunks[key], index._chunks[key]
        if type(chunk) is not CodeChunk or type(indexed) is not CodeChunk:
            raise ValueError("expected concrete code chunks")
        chunk = CodeChunk.model_validate(chunk.model_dump())
        if (
            indexed.model_dump() != chunk.model_dump()
            or chunk.chunk_id != key
            or chunk.chunker_version != chunker_descriptor
        ):
            raise ValueError("chunk provenance differs from pinned corpus")
        validate_chunk(chunk, revision, files=files, source_texts=source_texts)
        rows[key] = [
            chunk.model_dump(mode="json"),
            _unit_vector(row["vector"], spec.dimension),
        ]
    if rows.keys() != chunks.keys():
        raise ValueError("vector index rows do not cover the pinned corpus")
    return _fingerprint(
        "eere-exact-vector-index-v1",
        [_FORMAT, revision.model_dump(mode="json"), fields, rows, corpus],
    )


class _MeteredEncoder:
    """Meter the one encode_text call nested in pinned ExactVectorIndex.search."""

    def __init__(
        self,
        encoder: TextEncoder,
        query: UserQuery,
        runner: OfflineDeadlineRunner,
        case_start: int,
        deadline: int,
        parent: UUID,
    ) -> None:
        self.spec = encoder.spec
        self._encoder = encoder
        self._query = query
        self._runner = runner
        self._case_start = case_start
        self._deadline = deadline
        self._parent = parent
        self._called = False
        self.invalid_call = False
        self.receipt: QueryEncodingReceipt | None = None

    def encode_text(self, text: str) -> tuple[float, ...]:
        if self._called or type(text) is not str or text != self._query.text:
            self.invalid_call = True
            raise _MalformedOutput("unexpected query encoding request")
        self._called = True
        started = None
        status = VectorStatus.EXECUTION_FAILURE
        usage = None

        def encode() -> tuple[float, ...]:
            nonlocal started
            if started is not None:
                self.invalid_call = True
                raise _MalformedOutput("duplicate encoder dispatch")
            now = self._runner.now_ns()
            if now >= self._deadline:
                raise TimeoutError
            started = now
            vector = self._encoder.encode_text(text)
            try:
                if type(vector) is not tuple:
                    raise ValueError("expected an encoder vector tuple")
                return _unit_vector(vector, self.spec.dimension)
            except ValueError as exc:
                raise _MalformedOutput from exc

        try:
            reply = self._runner.run_before(self._deadline, encode)
            if self._runner.now_ns() > self._deadline:
                raise TimeoutError
            if (
                started is None
                or type(reply) is not TimedValue
                or (
                    reply.input_tokens is not None
                    and (type(reply.input_tokens) is not int or reply.input_tokens < 0)
                )
            ):
                raise _MalformedOutput("invalid encoder measurement")
            usage = reply.input_tokens
            status = VectorStatus.SUCCESS
            return reply.value
        except TimeoutError:
            status = VectorStatus.TIMEOUT
            raise
        except _MalformedOutput:
            status = VectorStatus.MALFORMED_OUTPUT
            raise
        finally:
            if started is not None:
                self.receipt = QueryEncodingReceipt(
                    uuid4(),
                    self._parent,
                    started - self._case_start,
                    self._runner.now_ns() - started,
                    status,
                    usage,
                )


def hybrid_lexical_pin(
    index: BM25Index,
    revision: CommitRef,
    chunks: Mapping[SourceID, CodeChunk],
    *,
    rrf_k: int,
) -> str:
    """Bind actual BM25 state and the explicit fusion setting to the lexical pin."""
    if type(rrf_k) is not int or not 0 <= rrf_k <= float_info.max:
        raise ValueError(
            "rrf_k must be a nonnegative integer in the finite float range"
        )
    if type(index._revision) is not CommitRef or index._revision != revision:
        raise ValueError("lexical index revision differs from protocol")
    if index._chunks.keys() != chunks.keys() or any(
        type(index._chunks[key]) is not CodeChunk or index._chunks[key] != chunk
        for key, chunk in chunks.items()
    ):
        raise ValueError("lexical index chunks differ from the pinned corpus")
    if type(index._k1) is not float or not 0 <= index._k1 <= float_info.max:
        raise ValueError("invalid lexical index k1")
    if type(index._b) is not float or not 0 <= index._b <= 1:
        raise ValueError("invalid lexical index b")
    lengths = dict(index._lengths)
    if lengths.keys() != chunks.keys() or any(
        type(length) is not int or length < 0 for length in lengths.values()
    ):
        raise ValueError("invalid lexical index document lengths")
    postings = {}
    totals = dict.fromkeys(chunks, 0)
    for term, rows in index._postings.items():
        if type(term) is not str or not term or not rows:
            raise ValueError("invalid lexical index term")
        postings[term] = dict(rows)
        for key, frequency in rows.items():
            if key not in lengths or type(frequency) is not int or frequency <= 0:
                raise ValueError("invalid lexical index posting")
            totals[key] += frequency
    if totals != lengths or (
        type(index._average_length) is not float
        or index._average_length != sum(lengths.values()) / max(1, len(lengths))
    ):
        raise ValueError("lexical index statistics disagree")
    return _fingerprint(
        "eere-bm25-index-rrf-v1",
        [
            revision.model_dump(mode="json"),
            index._k1,
            index._b,
            lengths,
            postings,
            index._average_length,
            rrf_k,
            {key: chunk.model_dump(mode="json") for key, chunk in chunks.items()},
        ],
    )


class _Undispatched(VectorBudgetBlocked):
    def __init__(self, message: str, status: VectorStatus) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class _Ranking:
    hits: tuple[RetrievalResult, ...]
    context: tuple[ContextSpan, ...]
    content: str

    @property
    def native_run_id(self) -> UUID | None:
        return self.hits[0].run_id if self.hits else None


@dataclass(frozen=True, slots=True)
class _Dispatch:
    offset_ns: int
    receipt: Receipt
    status: VectorStatus
    ranking: _Ranking | None


def _authorize_retry(
    retry_of: UUID | None,
    failed_invocation: UUID | None,
    retries: int,
    allowance: int,
) -> None:
    if failed_invocation is None:
        if retry_of is not None:
            raise VectorBudgetBlocked("there is no failed invocation to retry")
    elif (
        type(retry_of) is not UUID
        or retry_of != failed_invocation
        or retries >= allowance
    ):
        raise VectorBudgetBlocked(
            "retry requires the preceding failed invocation and remaining allowance"
        )


class _RetrievalAdapter:
    """Shared public inputs, pins and dispatch machinery for B1 and B2."""

    def __init__(
        self,
        plan: ProductionExecutionPlan,
        case_id: str,
        public_input: PublicExecutionInput,
        *,
        vector_index: ExactVectorIndex,
        encoder: TextEncoder,
        chunks: Mapping[SourceID, CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
        chunker_descriptor: str,
        runner: OfflineDeadlineRunner,
        arm: RagArm,
    ) -> None:
        if type(public_input) is not PublicExecutionInput:
            raise ValueError("expected a public execution input")
        public = validate_public_execution_input(
            plan, case_id, arm, public_input.to_json()
        )
        initial = json.loads(public.to_json())["initial"]
        self._case = UserQuery.model_validate(initial["query"])
        self._config = plan.arm_config(arm)
        self._budget = plan.budget
        self._max_calls = initial["budget"]["max_retrieval_calls"]
        self._protocol_fingerprint = plan.protocol.fingerprint
        self._plan_fingerprint = plan.fingerprint
        pins = {pin["component"]: pin["version"] for pin in initial["corpus"]["pins"]}
        self._encoder_pin = pins["encoder"]
        self._chunker_pin = pins["chunker"]
        self._chunker_descriptor = chunker_descriptor
        self._index = vector_index
        self._encoder = encoder
        self._chunks = dict(chunks)
        self._files = dict(files)
        self._source_texts = dict(source_texts)
        self._runner = runner
        self._lock = Lock()
        self._validate_index()

    def _validate_index(self) -> None:
        self._validate_chunker_binding()
        if encoder_fingerprint(self._encoder.spec) != self._encoder_pin:
            raise ValueError("query encoder differs from pinned encoder specification")
        computed = vector_index_fingerprint(
            self._index,
            self._encoder.spec,
            self._case.revision,
            chunker_descriptor=self._chunker_descriptor,
            chunks=self._chunks,
            files=self._files,
            source_texts=self._source_texts,
        )
        if computed != self._config.index_fingerprint:
            raise ValueError("vector index content differs from protocol fingerprint")

    def _validate_chunker_binding(self) -> None:
        if chunker_binding_fingerprint(self._chunker_descriptor) != self._chunker_pin:
            raise ValueError("chunker binding differs from the approved protocol pin")

    def _deadline(self) -> int:
        now = self._runner.now_ns()
        case_deadline = self._case_start + self._budget.case_deadline_ns
        if now >= case_deadline:
            raise _Undispatched("case deadline exhausted", VectorStatus.TIMEOUT)
        return min(case_deadline, now + self._budget.retrieval_deadline_ns)

    def _dispatch(
        self,
        stage: HybridStage,
        deadline: int,
        work: Callable[[], _Ranking],
        *,
        validate: Callable[[], None],
    ) -> _Dispatch:
        started = None
        entered = False
        duplicate = False

        def call() -> _Ranking:
            nonlocal started, entered, duplicate
            if entered:
                duplicate = True
                raise _MalformedOutput("duplicate dispatch")
            entered = True
            validate()
            now = self._runner.now_ns()
            if now >= deadline:
                raise TimeoutError
            started = now
            return work()

        status = VectorStatus.SUCCESS
        ranking = None
        try:
            reply = self._runner.run_before(deadline, call)
            if self._runner.now_ns() > deadline:
                raise TimeoutError
            if (
                started is None
                or duplicate
                or type(reply) is not TimedValue
                or type(reply.value) is not _Ranking
            ):
                raise _MalformedOutput("invalid dispatch")
            ranking = reply.value
        except TimeoutError:
            status = VectorStatus.TIMEOUT
        except _MalformedOutput:
            status = VectorStatus.MALFORMED_OUTPUT
        except ValueError:
            if started is None:
                raise
            status = VectorStatus.EXECUTION_FAILURE
        except Exception:  # noqa: BLE001 - translate failures at the double boundary
            status = VectorStatus.EXECUTION_FAILURE
        if started is None:
            raise _Undispatched(
                f"{stage.value} search was not dispatched ({status.value})", status
            )
        return _Dispatch(
            offset_ns=started - self._case_start,
            receipt=Receipt(
                stage=Stage.RETRIEVE,
                accepted=status is VectorStatus.SUCCESS,
                latency_ns=self._runner.now_ns() - started,
            ),
            status=status,
            ranking=ranking,
        )

    def _validate_ranking(
        self,
        hits: list[RetrievalResult],
        *,
        method: RetrievalMethod,
        scorer: str,
        allowed: Collection[SourceID],
        min_count: int,
        max_count: int,
        domain: str,
        pins: list[object],
        earlier_run_ids: Sequence[UUID | None] = (),
    ) -> _Ranking:
        if type(hits) is not list or not min_count <= len(hits) <= max_count:
            raise _MalformedOutput("unexpected result count")
        try:
            previous_key = None
            for rank, result in enumerate(hits, 1):
                if type(result) is not RetrievalResult:
                    raise ValueError("expected a retrieval record")
                if (
                    type(result.run_id) is not UUID
                    or type(result.query_id) is not UUID
                    or result.method is not method
                    or result.query_id != self._case.query_id
                    or result.rank != rank
                    or result.run_id != hits[0].run_id
                    or result.run_id in earlier_run_ids
                    or result.scorer != scorer
                    or result.chunk_id not in allowed
                ):
                    raise ValueError("invalid ordered run")
                checked = RetrievalResult.model_validate(result.model_dump())
                if checked.raw_score is None or (
                    method is not RetrievalMethod.COSINE and checked.raw_score <= 0
                ):
                    raise ValueError("invalid retrieval score")
                key = (-checked.raw_score, checked.chunk_id)
                if previous_key is not None and key < previous_key:
                    raise ValueError("results are out of order")
                previous_key = key
            validate_retrieval_runs(hits, chunks=self._chunks)
            spans = tuple(
                ContextSpan(
                    evidence=SourceEvidence(
                        evidence_id=evidence_id_for(chunk.location),
                        location=chunk.location,
                    ),
                    text=chunk.text,
                )
                for hit in hits
                for chunk in (self._chunks[hit.chunk_id],)
            )
            content = _fingerprint(
                domain,
                [
                    self._case.model_dump(mode="json"),
                    *pins,
                    self._config.top_k,
                    [hit.model_dump(mode="json", exclude={"run_id"}) for hit in hits],
                    [span.model_dump(mode="json") for span in spans],
                ],
            )
        except (ValueError, TypeError) as exc:
            raise _MalformedOutput("invalid retrieval result or provenance") from exc
        return _Ranking(tuple(hits), spans, content)

    def _run_vector(
        self, deadline: int, retry_of: UUID | None, *, validate: Callable[[], None]
    ) -> VectorRetrievalReceipt:
        invocation_id = uuid4()
        encoder = _MeteredEncoder(
            self._encoder,
            self._case,
            self._runner,
            self._case_start,
            deadline,
            invocation_id,
        )

        def search() -> _Ranking:
            query = self._case.model_copy(deep=True)
            hits = self._index.search(query, encoder, top_k=self._config.top_k)
            if (
                encoder.receipt is not None
                and encoder.receipt.status is VectorStatus.TIMEOUT
            ):
                raise TimeoutError
            if encoder.invalid_call or (
                bool(self._chunks) != (encoder.receipt is not None)
                or encoder.receipt is not None
                and encoder.receipt.status is not VectorStatus.SUCCESS
            ):
                raise _MalformedOutput("unexpected nested query encoding")
            scorer = (
                _FORMAT
                + "/"
                + json.dumps(
                    _encoder_fields(self._encoder.spec),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            count = min(self._config.top_k, len(self._chunks))
            return self._validate_ranking(
                hits,
                method=RetrievalMethod.COSINE,
                scorer=scorer,
                allowed=self._chunks,
                min_count=count,
                max_count=count,
                domain="eere-vector-retrieval-content-v1",
                pins=[self._config.index_fingerprint],
            )

        dispatch = self._dispatch(
            HybridStage.VECTOR, deadline, search, validate=validate
        )
        ranking = dispatch.ranking
        return VectorRetrievalReceipt(
            protocol_fingerprint=self._protocol_fingerprint,
            plan_fingerprint=self._plan_fingerprint,
            config_fingerprint=self._config.fingerprint,
            query_id=self._case.query_id,
            invocation=Invocation(
                invocation_id=invocation_id,
                operation=Operation.VECTOR,
                offset_ns=dispatch.offset_ns,
                retry_of=retry_of,
            ),
            physical=PhysicalReceipt(
                invocation_id=invocation_id, receipt=dispatch.receipt
            ),
            encoding=encoder.receipt,
            status=dispatch.status,
            native_run_id=ranking.native_run_id if ranking else None,
            content_fingerprint=ranking.content if ranking else None,
            results=ranking.hits if ranking else (),
            context=ranking.context if ranking else (),
        )


class VectorRetrievalAdapter(_RetrievalAdapter):
    """Execute one pinned public B1 case with a case-scoped budget and ledger."""

    def __init__(
        self,
        plan: ProductionExecutionPlan,
        case_id: str,
        public_input: PublicExecutionInput,
        *,
        vector_index: ExactVectorIndex,
        encoder: TextEncoder,
        chunks: Mapping[SourceID, CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
        chunker_descriptor: str,
        runner: OfflineDeadlineRunner,
    ) -> None:
        super().__init__(
            plan,
            case_id,
            public_input,
            vector_index=vector_index,
            encoder=encoder,
            chunks=chunks,
            files=files,
            source_texts=source_texts,
            chunker_descriptor=chunker_descriptor,
            runner=runner,
            arm=RagArm.VECTOR,
        )
        self._ledger: list[VectorRetrievalReceipt] = []
        self._retries = 0
        self._case_start = runner.now_ns()

    @property
    def ledger(self) -> tuple[VectorRetrievalReceipt, ...]:
        """One row per logical call, with a search receipt and any nested receipt."""
        with self._lock:
            return tuple(self._ledger)

    def retrieve(self, *, retry_of: UUID | None = None) -> VectorRetrievalReceipt:
        """Charge one logical call for each dispatched search, including retries."""
        with self._lock:
            if len(self._ledger) >= self._max_calls:
                raise VectorBudgetBlocked("retrieval call budget exhausted")
            last = self._ledger[-1] if self._ledger else None
            failed = (
                last.invocation.invocation_id
                if last and last.status is not VectorStatus.SUCCESS
                else None
            )
            _authorize_retry(
                retry_of, failed, self._retries, self._budget.retrieval_retries
            )
            row = self._run_vector(
                self._deadline(), retry_of, validate=self._validate_index
            )
            self._ledger.append(row)
            self._retries = self._retries + 1 if retry_of is not None else 0
            return row


class HybridRetrievalAdapter(_RetrievalAdapter):
    """Execute B2 under one case budget using the pinned BM25 search and fuse."""

    def __init__(
        self,
        plan: ProductionExecutionPlan,
        case_id: str,
        public_input: PublicExecutionInput,
        *,
        vector_index: ExactVectorIndex,
        lexical_index: BM25Index,
        encoder: TextEncoder,
        chunks: Mapping[SourceID, CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
        chunker_descriptor: str,
        runner: OfflineDeadlineRunner,
        rrf_k: int,
    ) -> None:
        super().__init__(
            plan,
            case_id,
            public_input,
            vector_index=vector_index,
            encoder=encoder,
            chunks=chunks,
            files=files,
            source_texts=source_texts,
            chunker_descriptor=chunker_descriptor,
            runner=runner,
            arm=RagArm.HYBRID,
        )
        self._lexical_index = lexical_index
        self._lexical_pin = next(
            pin.version for pin in self._config.components if pin.component == "lexical"
        )
        self._rrf_k = rrf_k
        self._validate_lexical_index()
        self._case_start = runner.now_ns()
        self._ledger: list[VectorRetrievalReceipt | HybridStageReceipt] = []
        self._logical_calls = 0
        self._retries = 0
        self._previous: HybridRetrievalReceipt | None = None

    @property
    def ledger(self) -> tuple[VectorRetrievalReceipt | HybridStageReceipt, ...]:
        """Chronological physical stage receipts. Encoding is nested in its parent."""
        with self._lock:
            return tuple(self._ledger)

    @property
    def logical_retrieval_calls(self) -> int:
        with self._lock:
            return self._logical_calls

    def _validate_lexical_index(self) -> None:
        if (
            hybrid_lexical_pin(
                self._lexical_index,
                self._case.revision,
                self._chunks,
                rrf_k=self._rrf_k,
            )
            != self._lexical_pin
        ):
            raise ValueError(
                "lexical index or fusion settings differ from protocol pin"
            )

    def _validate_hybrid_indexes(self) -> None:
        self._validate_index()
        self._validate_lexical_index()

    def _validate_lexical_stage(self) -> None:
        self._validate_chunker_binding()
        self._validate_lexical_index()

    def _lexical_search(self, vector: VectorRetrievalReceipt) -> _Ranking:
        hits = self._lexical_index.search(
            self._case.model_copy(deep=True), top_k=self._config.top_k
        )
        scorer = f"bm25-code-v1/k1={self._lexical_index._k1}/b={self._lexical_index._b}"
        return self._validate_ranking(
            hits,
            method=RetrievalMethod.BM25,
            scorer=scorer,
            allowed=self._chunks,
            min_count=0,
            max_count=min(self._config.top_k, len(self._chunks)),
            domain="eere-bm25-retrieval-content-v1",
            pins=[self._lexical_pin],
            earlier_run_ids=(vector.native_run_id,),
        )

    def _fuse(
        self, vector: VectorRetrievalReceipt, lexical: HybridStageReceipt
    ) -> _Ranking:
        hits = self._lexical_index.fuse(
            self._case.model_copy(deep=True),
            lexical.results,
            vector.results,
            top_k=self._config.top_k,
            rrf_k=self._rrf_k,
        )
        candidates = {hit.chunk_id for hit in (*lexical.results, *vector.results)}
        count = min(len(candidates), self._config.top_k)
        return self._validate_ranking(
            hits,
            method=RetrievalMethod.RRF,
            scorer=f"rrf-v1/k={self._rrf_k}",
            allowed=candidates,
            min_count=count,
            max_count=count,
            domain="eere-rrf-retrieval-content-v1",
            pins=[self._lexical_pin, self._config.index_fingerprint],
            earlier_run_ids=(vector.native_run_id, lexical.native_run_id),
        )

    def _record_stage(
        self,
        stage: HybridStage,
        deadline: int,
        work: Callable[[], _Ranking],
        *,
        retry_of: UUID | None = None,
    ) -> HybridStageReceipt:
        invocation_id = uuid4()
        dispatch = self._dispatch(
            stage, deadline, work, validate=self._validate_lexical_stage
        )
        ranking = dispatch.ranking
        invocation = None
        physical = None
        if stage is HybridStage.LEXICAL:
            invocation = Invocation(
                invocation_id=invocation_id,
                operation=Operation.LEXICAL,
                offset_ns=dispatch.offset_ns,
                retry_of=retry_of,
            )
            physical = PhysicalReceipt(
                invocation_id=invocation_id, receipt=dispatch.receipt
            )
            self._logical_calls += 1
        row = HybridStageReceipt(
            stage=stage,
            invocation_id=invocation_id,
            offset_ns=dispatch.offset_ns,
            receipt=dispatch.receipt,
            status=dispatch.status,
            invocation=invocation,
            physical=physical,
            native_run_id=ranking.native_run_id if ranking else None,
            content_fingerprint=ranking.content if ranking else None,
            results=ranking.hits if ranking else (),
            context=ranking.context if ranking else (),
        )
        self._ledger.append(row)
        return row

    def _report(
        self,
        status: VectorStatus,
        stage: HybridStage | None,
        vector: VectorRetrievalReceipt | None,
        lexical: HybridStageReceipt | None,
        fusion: HybridStageReceipt | None = None,
    ) -> HybridRetrievalReceipt:
        content = None
        if status is VectorStatus.SUCCESS:
            assert vector is not None and lexical is not None and fusion is not None
            content = _fingerprint(
                "eere-hybrid-retrieval-content-v1",
                [
                    vector.content_fingerprint,
                    lexical.content_fingerprint,
                    fusion.content_fingerprint,
                ],
            )
        self._previous = HybridRetrievalReceipt(
            protocol_fingerprint=self._protocol_fingerprint,
            plan_fingerprint=self._plan_fingerprint,
            config_fingerprint=self._config.fingerprint,
            query_id=self._case.query_id,
            status=status,
            failed_stage=stage,
            vector=vector,
            lexical=lexical,
            fusion=fusion,
            content_fingerprint=content,
        )
        return self._previous

    def retrieve(self, *, retry_of: UUID | None = None) -> HybridRetrievalReceipt:
        """Resume only the explicitly authorized failed search; fusion is terminal."""
        with self._lock:
            previous = self._previous
            vector = lexical = None
            failed = None
            if previous is not None and previous.failed_stage is not None:
                if (
                    previous.failed_stage is HybridStage.VECTOR
                    and previous.vector is not None
                ):
                    failed = previous.vector.invocation.invocation_id
                elif (
                    previous.failed_stage is HybridStage.LEXICAL
                    and previous.lexical is not None
                ):
                    failed = previous.lexical.invocation_id
                    vector = previous.vector
                else:
                    raise VectorBudgetBlocked(
                        "failed hybrid stage has no authorized retry"
                    )
            _authorize_retry(
                retry_of, failed, self._retries, self._budget.retrieval_retries
            )
            needed = 2 if vector is None else 1
            if self._logical_calls + needed > self._max_calls:
                raise VectorBudgetBlocked("retrieval call budget exhausted")

            stage = HybridStage.VECTOR if vector is None else HybridStage.LEXICAL
            try:
                if vector is None:
                    vector = self._run_vector(
                        self._deadline(),
                        retry_of,
                        validate=self._validate_hybrid_indexes,
                    )
                    self._ledger.append(vector)
                    self._logical_calls += 1
                    if vector.status is not VectorStatus.SUCCESS:
                        self._retries = self._retries + 1 if retry_of is not None else 0
                        return self._report(vector.status, stage, vector, None)
                    self._retries = 0
                    retry_of = None
                stage = HybridStage.LEXICAL
                # Fusion shares the lexical invocation cutoff and the original case clock.
                deadline = self._deadline()
                lexical = self._record_stage(
                    stage,
                    deadline,
                    lambda: self._lexical_search(vector),
                    retry_of=retry_of,
                )
                if lexical.status is not VectorStatus.SUCCESS:
                    self._retries = self._retries + 1 if retry_of is not None else 0
                    return self._report(lexical.status, stage, vector, lexical)
                self._retries = 0
                stage = HybridStage.FUSION
                fusion = self._record_stage(
                    stage, deadline, lambda: self._fuse(vector, lexical)
                )
            except _Undispatched as exc:
                return self._report(exc.status, stage, vector, lexical)
            except ValueError:
                # Pin drift before dispatch is terminal for this execution.
                self._report(VectorStatus.EXECUTION_FAILURE, stage, vector, lexical)
                raise
            if fusion.status is VectorStatus.SUCCESS:
                return self._report(fusion.status, None, vector, lexical, fusion)
            return self._report(fusion.status, stage, vector, lexical, fusion)
