"""Immutable, replayable specifications for planned production experiments."""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Annotated, Literal, TypeVar
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field

from src.eere.diagnostic_types import Scope
from src.evaluation.benchmark import (
    BenchmarkCase,
    BenchmarkManifest,
    BenchmarkSplit,
    ComponentPin,
    ExperimentConfig,
    QuestionCategory,
    RagArm,
)
from src.evaluation.experiments import (
    Artifact,
    ContextSpan,
    Disposition,
    Receipt,
    RunnerLimits,
    Stage,
)
from src.evaluation.metrics import (
    EvaluationAggregate,
    EvaluationRunInput,
    EvaluationRunReport,
    MeasurementKind,
    MetricComparison,
    build_evaluation_report,
    compare_evaluation_runs,
)
from src.schemas.evaluation import EvaluationResult
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import (
    AnswerClaim,
    GeneratedAnswer,
    UserQuery,
    validate_answer,
)
from src.schemas.recovery import RecoveryAction, RecoveryAttempt
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    read_source_span,
)

_VERSION = "eere-production-protocol-v1"
_REQUIRED_PINS = {
    "chunker",
    "encoder",
    "generator",
    "graph",
    "measurement",
    "prompt",
    "tokenizer",
}
_SHARED_RECORDS = {
    BenchmarkCase,
    BenchmarkManifest,
    CommitRef,
    ComponentPin,
    ExperimentConfig,
    RunnerLimits,
    UserQuery,
}
_ENUMS = {BenchmarkSplit, MeasurementKind, QuestionCategory, RagArm}
_T = TypeVar("_T", bound=BaseModel)


def _record_data(value: object):
    """Detach shared records without dispatching on an untrusted serializer."""
    kind = type(value)
    if kind in _SHARED_RECORDS:
        if (kind is UserQuery and type(value.query_id) is not UUID) or (
            kind is GeneratedAnswer
            and (type(value.answer_id) is not UUID or type(value.query_id) is not UUID)
        ):
            raise ValueError("expected a UUID in the supplied query or answer record")
        if kind is RecoveryAttempt and type(value.action) is not RecoveryAction:
            raise ValueError("expected a concrete recovery action")
        return {name: _record_data(field) for name, field in vars(value).items()}
    if kind is tuple:
        return tuple(_record_data(item) for item in value)
    if kind is list:
        return [_record_data(item) for item in value]
    if kind is str:
        value.encode("utf-8", errors="strict")
        return value
    if kind in (bool, int, UUID, type(None)):
        return value
    if kind in _ENUMS and any(value is member for member in kind):
        return value
    raise ValueError("unexpected value in a supplied protocol record")


def _checked(model: type[_T], supplied: _T) -> _T:
    if type(supplied) is not model:
        raise ValueError(f"expected a concrete {model.__name__} record")
    return model.model_validate(_record_data(supplied))


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate protocol JSON field: {key}")
        result[key] = value
    return result


def _decode(model: type[_T], value: object) -> _T:
    return model.model_validate_json(_json(value))


def _immutable_version(value: str, field: str) -> None:
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value):
        raise ValueError(f"{field} requires a full Git object ID or SHA-256 digest")


def _validate_chunker_descriptor(descriptor: str) -> None:
    match = (
        re.fullmatch(
            r"code-lines-v1/size=([1-9][0-9]*)/overlap=(0|[1-9][0-9]*)", descriptor
        )
        if type(descriptor) is str
        else None
    )
    if match is None:
        raise ValueError("expected a canonical code-lines-v1 chunker descriptor")
    size, overlap = match.groups()
    if (len(overlap), overlap) >= (len(size), size):
        raise ValueError("chunker overlap must be smaller than chunk size")


def _chunker_binding_fingerprint(implementation_sha256: str, descriptor: str) -> str:
    """Encode the binding after the adapter verifies the implementation identity."""
    if not re.fullmatch(r"[0-9a-f]{64}", implementation_sha256):
        raise ValueError("expected a chunker implementation SHA-256 digest")
    _validate_chunker_descriptor(descriptor)
    payload = [
        "eere-chunker-binding-v1",
        {"implementation_sha256": implementation_sha256, "descriptor": descriptor},
    ]
    return hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()


def _ordered_pins(components: tuple[ComponentPin, ...]) -> tuple[ComponentPin, ...]:
    if type(components) is not tuple:
        raise ValueError("component pins must be an immutable tuple")
    pins = tuple(_checked(ComponentPin, component) for component in components)
    if len({pin.component for pin in pins}) != len(pins):
        raise ValueError("duplicate component identity")
    for pin in pins:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", pin.component):
            raise ValueError(f"invalid component identity: {pin.component}")
        _immutable_version(pin.version, pin.component)
    return tuple(sorted(pins, key=lambda pin: pin.component))


@dataclass(frozen=True, slots=True, init=False)
class ProductionPins:
    """Named artifact/configuration pins for the common protocol."""

    _identities: tuple[tuple[str, str], ...]

    def __init__(self, components: tuple[ComponentPin, ...]) -> None:
        pins = _ordered_pins(components)
        missing = _REQUIRED_PINS.difference(pin.component for pin in pins)
        if missing:
            raise ValueError(f"missing production pins: {', '.join(sorted(missing))}")
        object.__setattr__(
            self, "_identities", tuple((pin.component, pin.version) for pin in pins)
        )

    @property
    def components(self) -> tuple[ComponentPin, ...]:
        return tuple(
            ComponentPin(component=name, version=version)
            for name, version in self._identities
        )


def _check_cases(
    benchmark: BenchmarkManifest, revision: CommitRef, split: BenchmarkSplit
) -> None:
    case_ids = set()
    query_ids = set()
    questions = set()
    groups = {}
    selected = False
    for case in benchmark.cases:
        question = (case.query.revision, case.query.text)
        if (
            case.case_id in case_ids
            or case.query.query_id in query_ids
            or question in questions
        ):
            raise ValueError("duplicate benchmark case or query identity")
        case_ids.add(case.case_id)
        query_ids.add(case.query.query_id)
        questions.add(question)
        if groups.setdefault(case.group_id, case.split) is not case.split:
            raise ValueError("benchmark group crosses splits")
        if case.split is split:
            if case.query.revision != revision:
                raise ValueError("selected case does not match the protocol revision")
            selected = True
    if not selected:
        raise ValueError("protocol split has no registered cases")


@dataclass(frozen=True, slots=True, init=False)
class ProductionProtocol:
    """Canonical audit specification. Construction performs no readiness check."""

    _canonical_json: str

    def __init__(
        self,
        *,
        revision: CommitRef,
        benchmark: BenchmarkManifest,
        split: BenchmarkSplit,
        dataset_fingerprint: str,
        arm_configs: tuple[ExperimentConfig, ...],
        limits: RunnerLimits,
        pins: ProductionPins,
        version: str = _VERSION,
    ) -> None:
        if type(version) is not str or version != _VERSION:
            raise ValueError("unsupported production protocol version")
        if type(split) is not BenchmarkSplit or not any(
            split is item for item in BenchmarkSplit
        ):
            raise ValueError("expected a concrete benchmark split")
        if type(dataset_fingerprint) is not str or not re.fullmatch(
            r"[0-9a-f]{64}", dataset_fingerprint
        ):
            raise ValueError("dataset fingerprint requires a lowercase SHA-256 digest")
        if type(pins) is not ProductionPins or type(arm_configs) is not tuple:
            raise ValueError("expected production pins and an immutable arm tuple")

        pins = ProductionPins(pins.components)
        revision = _checked(CommitRef, revision)
        benchmark = _checked(BenchmarkManifest, benchmark)
        limits = _checked(RunnerLimits, limits)
        if benchmark.synthetic:
            raise ValueError(
                "production protocol requires a production benchmark manifest"
            )
        _check_cases(benchmark, revision, split)

        by_arm = {}
        for supplied in arm_configs:
            config = _checked(ExperimentConfig, supplied)
            if config.arm in by_arm:
                raise ValueError("duplicate production arm")
            if (
                config.dataset_fingerprint != dataset_fingerprint
                or config.split is not split
            ):
                raise ValueError("arm does not match the protocol dataset and split")
            if config.measurement_kind is not MeasurementKind.EXECUTED_BENCHMARK:
                raise ValueError("arm must declare executed benchmark measurement")
            if config.index_fingerprint is None:
                raise ValueError("production arm requires an index fingerprint")
            _immutable_version(config.decoding_profile, "decoding profile")
            components = _ordered_pins(config.components)
            by_arm[config.arm] = config.model_dump(mode="json") | {
                "components": [pin.model_dump(mode="json") for pin in components]
            }
        if by_arm.keys() != set(RagArm):
            raise ValueError("production protocol requires exactly one B1–B5 arm")

        object.__setattr__(
            self,
            "_canonical_json",
            _json(
                {
                    "version": version,
                    "revision": revision.model_dump(mode="json"),
                    "benchmark": benchmark.model_dump(mode="json"),
                    "split": split.value,
                    "dataset_fingerprint": dataset_fingerprint,
                    "arm_configs": [by_arm[arm] for arm in RagArm],
                    "limits": limits.model_dump(mode="json"),
                    "pins": [pin.model_dump(mode="json") for pin in pins.components],
                }
            ),
        )

    @classmethod
    def from_json(cls, data: str | bytes) -> "ProductionProtocol":
        """Import a JSON specification through the same structural checks."""
        if type(data) not in (str, bytes):
            raise ValueError("expected a protocol JSON string or bytes")
        payload = json.loads(data, object_pairs_hook=_unique_object)
        fields = {
            "version",
            "revision",
            "benchmark",
            "split",
            "dataset_fingerprint",
            "arm_configs",
            "limits",
            "pins",
        }
        if type(payload) is not dict or payload.keys() != fields:
            raise ValueError("unexpected production protocol JSON fields")
        if (
            type(payload["arm_configs"]) is not list
            or type(payload["pins"]) is not list
        ):
            raise ValueError("expected JSON arrays for production arms and pins")
        return cls(
            version=payload["version"],
            revision=_decode(CommitRef, payload["revision"]),
            benchmark=_decode(BenchmarkManifest, payload["benchmark"]),
            split=BenchmarkSplit(payload["split"]),
            dataset_fingerprint=payload["dataset_fingerprint"],
            arm_configs=tuple(
                _decode(ExperimentConfig, arm) for arm in payload["arm_configs"]
            ),
            limits=_decode(RunnerLimits, payload["limits"]),
            pins=ProductionPins(
                tuple(_decode(ComponentPin, pin) for pin in payload["pins"])
            ),
        )

    def to_json(self) -> str:
        """Return the canonical audit payload, including the opaque dataset digest."""
        return self._canonical_json

    @property
    def fingerprint(self) -> str:
        """Identify this specification for audits, without seeding execution."""
        return hashlib.sha256(
            _VERSION.encode("ascii") + b"\0" + self._canonical_json.encode("ascii")
        ).hexdigest()


_Positive = Annotated[int, Field(gt=0)]
_Count = Annotated[int, Field(ge=0)]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _ExecutionRecord(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class ArmIntervention(_ExecutionRecord):
    arm: RagArm
    lexical: bool
    graph: bool
    guard_expansion: bool
    guard_metadata: bool
    recovery: bool


class GraphBudget(_ExecutionRecord):
    max_seeds: _Positive
    max_fanout: _Positive
    max_expansions: _Positive


class GraphUsage(_ExecutionRecord):
    seeds: _Count
    deepest_hop: _Count
    widest_fanout: _Count
    expansions: _Count


class InvocationBudget(_ExecutionRecord):
    case_deadline_ns: _Positive
    retrieval_deadline_ns: _Positive
    generation_deadline_ns: _Positive
    recovery_deadline_ns: _Positive
    retrieval_retries: _Count
    generation_retries: _Count


class Operation(StrEnum):
    VECTOR = "vector"
    LEXICAL = "lexical"
    GRAPH = "graph"
    GUARD_EXPANSION = "guard_expansion"
    GENERATE = "generate"
    READ_SOURCE = "read_source"
    FOLLOW_GRAPH = "follow_graph"
    SEARCH_CHUNKS = "search_chunks"


class Invocation(_ExecutionRecord):
    invocation_id: UUID
    operation: Operation
    offset_ns: _Count
    retry_of: UUID | None = None


class PhysicalReceipt(_ExecutionRecord):
    invocation_id: UUID
    receipt: Receipt
    graph_usage: GraphUsage | None = None


class RecoveryExecution(_ExecutionRecord):
    """Use the B4 pairing scope for accounting, with a new attempt per invocation."""

    invocation_id: UUID
    scope: Scope
    obligation_id: UUID
    attempt: RecoveryAttempt


class InitialExecution(_ExecutionRecord):
    plan_fingerprint: _Digest
    config_fingerprint: _Digest
    guard_metadata: bool
    artifact: Artifact
    invocations: tuple[Invocation, ...]
    receipts: tuple[PhysicalReceipt, ...]


_SHARED_RECORDS.update(
    {
        AnswerClaim,
        ArmIntervention,
        Artifact,
        ContextSpan,
        GeneratedAnswer,
        GraphBudget,
        GraphUsage,
        InitialExecution,
        Invocation,
        InvocationBudget,
        PhysicalReceipt,
        Receipt,
        RecoveryAttempt,
        RecoveryExecution,
        Scope,
        SourceEvidence,
        SourceLocation,
    }
)
_ENUMS.update({Operation, RecoveryAction, Stage})

# These are the only arm-specific component pins. Other pins must be common.
_INTERVENTIONS = {
    RagArm.VECTOR: (),
    RagArm.HYBRID: ("lexical",),
    RagArm.GRAPH: ("lexical", "graph"),
    RagArm.GUARDED: ("lexical", "graph", "guard-context"),
    RagArm.GUARDED_EERE: ("lexical", "graph", "guard-context", "recovery"),
}
_INTERVENTION_PINS = set(_INTERVENTIONS[RagArm.GUARDED_EERE])

_RECOVERY_OPERATIONS = {
    Operation.READ_SOURCE: (RecoveryAction.READ_SOURCE, Stage.RECOVER_READ),
    Operation.FOLLOW_GRAPH: (RecoveryAction.FOLLOW_GRAPH, Stage.RECOVER_GRAPH),
    Operation.SEARCH_CHUNKS: (RecoveryAction.SEARCH_CHUNKS, Stage.RECOVER_SEARCH),
}


def _check_controls(control: ArmIntervention) -> None:
    roles = _INTERVENTIONS[control.arm]
    if (
        control.lexical != ("lexical" in roles)
        or control.graph != ("graph" in roles)
        or control.guard_expansion != ("guard-context" in roles)
        or control.guard_metadata != ("guard-context" in roles)
        or control.recovery != ("recovery" in roles)
    ):
        raise ValueError("invalid arm intervention controls")


@dataclass(frozen=True, slots=True)
class ProductionExecutionPlan:
    """Validated execution rules, separate from the B.1 audit specification."""

    protocol: ProductionProtocol
    controls: tuple[ArmIntervention, ...]
    graph: GraphBudget
    budget: InvocationBudget

    def __post_init__(self) -> None:
        if (
            type(self.protocol) is not ProductionProtocol
            or type(self.controls) is not tuple
        ):
            raise ValueError("expected a production protocol and immutable controls")
        protocol = ProductionProtocol.from_json(self.protocol.to_json())
        controls = tuple(_checked(ArmIntervention, item) for item in self.controls)
        by_arm = {item.arm: item for item in controls}
        if len(controls) != len(RagArm) or by_arm.keys() != set(RagArm):
            raise ValueError("expected exactly one intervention control per arm")
        for control in controls:
            _check_controls(control)
        graph = _checked(GraphBudget, self.graph)
        budget = _checked(InvocationBudget, self.budget)
        _check_fairness(json.loads(protocol.to_json()), graph, budget)
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "controls", tuple(by_arm[arm] for arm in RagArm))
        object.__setattr__(self, "graph", graph)
        object.__setattr__(self, "budget", budget)

    def arm_config(self, arm: RagArm) -> ExperimentConfig:
        """Return a detached config in the canonical protocol pin order."""
        if type(arm) is not RagArm or not any(arm is item for item in RagArm):
            raise ValueError("expected a concrete production arm")
        return _decode(
            ExperimentConfig,
            json.loads(self.protocol.to_json())["arm_configs"][list(RagArm).index(arm)],
        )

    @property
    def fingerprint(self) -> str:
        """Bind recorded runs to both the protocol and the execution rules."""
        payload = [
            "eere-production-execution-v1",
            self.protocol.fingerprint,
            [item.model_dump(mode="json") for item in self.controls],
            self.graph.model_dump(mode="json"),
            self.budget.model_dump(mode="json"),
        ]
        return hashlib.sha256(_json(payload).encode("ascii")).hexdigest()


def _check_fairness(
    payload: dict, graph: GraphBudget, budget: InvocationBudget
) -> None:
    vector = payload["arm_configs"][0]
    limits = _decode(RunnerLimits, payload["limits"])
    common_fields = (
        "index_fingerprint",
        "decoding_profile",
        "seed",
        "top_k",
        "context_token_limit",
        "max_model_calls",
    )
    shared_pins = {pin["component"]: pin["version"] for pin in vector["components"]}
    global_pins = {pin["component"]: pin["version"] for pin in payload["pins"]}
    role_pins = {"graph": global_pins["graph"]}
    depth = payload["arm_configs"][list(RagArm).index(RagArm.GRAPH)]["max_graph_hops"]
    if not 0 < depth <= graph.max_expansions or graph.max_seeds > vector["top_k"]:
        raise ValueError("graph depth, expansion, or seed budget is inconsistent")

    for entry in payload["arm_configs"]:
        arm = RagArm(entry["arm"])
        roles = set(_INTERVENTIONS[arm])
        if any(entry[field] != vector[field] for field in common_fields):
            raise ValueError("shared arm configuration drift")
        if entry["max_graph_hops"] != (depth if "graph" in roles else 0):
            raise ValueError("graph traversal depth drift")
        pins = {pin["component"]: pin["version"] for pin in entry["components"]}
        if pins.keys() & _INTERVENTION_PINS != roles:
            raise ValueError("missing or unexpected intervention component pins")
        if {
            name: value for name, value in pins.items() if name not in roles
        } != shared_pins:
            raise ValueError("shared component pin drift")
        if any(role_pins.setdefault(role, pins[role]) != pins[role] for role in roles):
            raise ValueError("intervention component pin drift")

    recovery = payload["arm_configs"][-1]["max_recovery_attempts"]
    if (
        not 0 < limits.max_attempts_per_obligation <= recovery
        or recovery > limits.max_proposals
        or recovery + 4 > limits.max_retrieval_calls
    ):
        raise ValueError(
            "inconsistent production retrieval or recovery invocation budget"
        )
    if (
        not 0 < limits.max_output_tokens
        or vector["context_token_limit"] + limits.max_output_tokens
        > limits.max_model_tokens
        or budget.generation_retries >= vector["max_model_calls"]
        or budget.retrieval_retries > limits.max_retrieval_calls - 4
    ):
        raise ValueError("inconsistent production token, invocation, or retry budget")
    if (
        max(
            budget.retrieval_deadline_ns * (budget.retrieval_retries + 1),
            budget.generation_deadline_ns * (budget.generation_retries + 1),
            budget.recovery_deadline_ns,
        )
        > budget.case_deadline_ns
    ):
        raise ValueError("invocation deadlines and retries exceed the case deadline")


def _ledger(
    invocations: tuple[Invocation, ...],
    receipts: tuple[PhysicalReceipt, ...],
    plan: ProductionExecutionPlan,
    *,
    max_graph_hops: int,
    prior_end: int = 0,
) -> int:
    if type(invocations) is not tuple or type(receipts) is not tuple:
        raise ValueError("execution ledgers must be immutable tuples")
    if len(invocations) != len(receipts):
        raise ValueError("each invocation requires one physical receipt")
    seen = set()
    end = prior_end
    budget = plan.budget
    for supplied_call, supplied_row in zip(invocations, receipts, strict=True):
        call = _checked(Invocation, supplied_call)
        row = _checked(PhysicalReceipt, supplied_row)
        if call.invocation_id in seen or row.invocation_id != call.invocation_id:
            raise ValueError("duplicate or mismatched invocation and receipt identity")
        seen.add(call.invocation_id)
        graph_call = call.operation in (Operation.GRAPH, Operation.FOLLOW_GRAPH)
        usage = row.graph_usage
        if graph_call != (usage is not None):
            raise ValueError("graph usage must be recorded only for graph invocations")
        if usage is not None and (
            usage.seeds > plan.graph.max_seeds
            or usage.deepest_hop > max_graph_hops
            or usage.widest_fanout > plan.graph.max_fanout
            or usage.expansions > plan.graph.max_expansions
            or usage.deepest_hop > usage.expansions
        ):
            raise ValueError(
                "recorded graph traversal exceeded its budget or disagrees with its expansion count"
            )
        if call.operation in _RECOVERY_OPERATIONS:
            stage = _RECOVERY_OPERATIONS[call.operation][1]
            deadline = budget.recovery_deadline_ns
        elif call.operation is Operation.GENERATE:
            stage = Stage.MODEL
            deadline = budget.generation_deadline_ns
        else:
            stage = Stage.RETRIEVE
            deadline = budget.retrieval_deadline_ns
        if row.receipt.stage is not stage:
            raise ValueError("physical receipt stage does not match invocation")
        latency = row.receipt.latency_ns
        if latency is None or latency > deadline or call.offset_ns < end:
            raise ValueError(
                "missing latency, overlap, or exceeded invocation deadline"
            )
        end = call.offset_ns + latency
        if end > budget.case_deadline_ns:
            raise ValueError("execution exceeded the case deadline")
    return end


def _validate_initial(
    plan: ProductionExecutionPlan,
    arm: RagArm,
    execution: InitialExecution,
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> int:
    config = plan.arm_config(arm)
    control = plan.controls[list(RagArm).index(arm)]
    if arm is RagArm.GUARDED_EERE:
        raise ValueError("B5 must consume the B4 execution")
    if (
        execution.plan_fingerprint != plan.fingerprint
        or execution.config_fingerprint != config.fingerprint
    ):
        raise ValueError("initial execution configuration drift")
    if execution.guard_metadata != control.guard_metadata:
        raise ValueError("incorrect guard metadata exposure")
    operations = (Operation.VECTOR,)
    if control.lexical:
        operations += (Operation.LEXICAL,)
    if control.graph:
        operations += (Operation.GRAPH,)
    if control.guard_expansion:
        operations += (Operation.GUARD_EXPANSION,)
    operations += (Operation.GENERATE,)
    end = _ledger(
        execution.invocations,
        execution.receipts,
        plan,
        max_graph_hops=config.max_graph_hops,
    )
    payload = json.loads(plan.protocol.to_json())
    limits = _decode(RunnerLimits, payload["limits"])

    position = retries = retrieval_calls = model_calls = model_tokens = 0
    previous = None
    for invocation, row in zip(execution.invocations, execution.receipts, strict=True):
        if (
            position == len(operations)
            or invocation.operation is not operations[position]
        ):
            raise ValueError("initial retrieval or generation intervention differs")
        receipt = row.receipt
        if invocation.retry_of != previous:
            raise ValueError("unauthorized initial invocation retry")
        if invocation.operation is Operation.GENERATE:
            model_calls += 1
            retries_allowed = plan.budget.generation_retries
            if (receipt.input_tokens is None) != (receipt.output_tokens is None):
                raise ValueError("model receipt has incomplete token accounting")
            if receipt.input_tokens is not None and receipt.output_tokens is not None:
                if receipt.output_tokens > limits.max_output_tokens:
                    raise ValueError("model output token allowance exceeded")
                model_tokens += receipt.input_tokens + receipt.output_tokens
        else:
            retrieval_calls += 1
            retries_allowed = plan.budget.retrieval_retries
        if receipt.accepted:
            position += 1
            previous = None
            retries = 0
        else:
            retries += 1
            if retries > retries_allowed:
                raise ValueError("unauthorized initial invocation retry")
            previous = invocation.invocation_id
    if position != len(operations):
        raise ValueError("initial execution is missing a successful required operation")
    if (
        retrieval_calls > limits.max_retrieval_calls
        or model_calls > config.max_model_calls
        or model_tokens > limits.max_model_tokens
    ):
        raise ValueError("initial execution exceeds its invocation or token budget")

    artifact = execution.artifact
    manifest = _decode(BenchmarkManifest, payload["benchmark"])
    if not any(
        case.split is config.split and case.query == artifact.query
        for case in manifest.cases
    ):
        raise ValueError("artifact query is not registered in the selected split")
    evidence = {span.evidence.evidence_id: span.evidence for span in artifact.context}
    if not artifact.context or len(evidence) != len(artifact.context):
        raise ValueError("initial artifact requires distinct source evidence")
    for span in artifact.context:
        if span.text != read_source_span(
            span.evidence.location,
            artifact.query.revision,
            files=files,
            source_texts=source_texts,
        ):
            raise ValueError("artifact context differs from the pinned source text")
    validate_answer(
        artifact.answer,
        artifact.query,
        evidence=evidence,
        files=files,
        source_texts=source_texts,
    )
    return end


def validate_initial_execution(
    plan: ProductionExecutionPlan,
    arm: RagArm,
    execution: InitialExecution,
    *,
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> None:
    """Check a completed B1–B4 artifact against pinned inputs and measured work."""
    if type(plan) is not ProductionExecutionPlan:
        raise ValueError("expected a production execution plan")
    _validate_initial(
        replace(plan), arm, _checked(InitialExecution, execution), files, source_texts
    )


def validate_b5_lineage(
    plan: ProductionExecutionPlan,
    *,
    b4: InitialExecution,
    b5_initial: InitialExecution,
    invocations: tuple[Invocation, ...],
    physical_receipts: tuple[PhysicalReceipt, ...],
    logical_receipts: tuple[PhysicalReceipt, ...],
    attempts: tuple[RecoveryExecution, ...],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> None:
    """Validate one reused B4 prefix and a one-to-one B5 recovery ledger."""
    if type(plan) is not ProductionExecutionPlan:
        raise ValueError("expected a production execution plan")
    plan = replace(plan)
    b4 = _checked(InitialExecution, b4)
    b5_initial = _checked(InitialExecution, b5_initial)
    end = _validate_initial(plan, RagArm.GUARDED, b4, files, source_texts)
    if b4 != b5_initial:
        raise ValueError(
            "B5 must reuse the exact B4 draft, context, and prefix receipts"
        )
    config = plan.arm_config(RagArm.GUARDED_EERE)
    _ledger(
        invocations,
        physical_receipts,
        plan,
        max_graph_hops=config.max_graph_hops,
        prior_end=end,
    )
    if (
        type(logical_receipts) is not tuple
        or tuple(_checked(PhysicalReceipt, receipt) for receipt in logical_receipts)
        != b4.receipts + physical_receipts
    ):
        raise ValueError(
            "B5 logical receipts must contain the prefix and increment exactly once"
        )
    if type(attempts) is not tuple or len(attempts) != len(invocations):
        raise ValueError("each recovery invocation requires one recorded attempt")

    limits = _decode(RunnerLimits, json.loads(plan.protocol.to_json())["limits"])
    prefix_retrieval = sum(
        call.operation is not Operation.GENERATE for call in b4.invocations
    )
    if (
        len(invocations) > config.max_recovery_attempts
        or prefix_retrieval + len(invocations) > limits.max_retrieval_calls
    ):
        raise ValueError("B5 recovery invocation budget exceeded")
    prefix_ids = {call.invocation_id for call in b4.invocations}
    scope = Scope(
        query_id=b4.artifact.query.query_id,
        revision=b4.artifact.query.revision,
        answer_id=b4.artifact.answer.answer_id,
    )
    counts: dict[UUID, int] = {}
    targets = set()
    for invocation, physical, supplied in zip(
        invocations, physical_receipts, attempts, strict=True
    ):
        row = _checked(RecoveryExecution, supplied)
        attempt = row.attempt
        if invocation.invocation_id in prefix_ids:
            raise ValueError("B5 physical ledger duplicates a B4 invocation")
        if invocation.retry_of is not None:
            raise ValueError("unauthorized recovery retry")
        if not physical.receipt.accepted and attempt.found_evidence_ids:
            raise ValueError("failed recovery receipt cannot claim found evidence")
        if (
            row.invocation_id != invocation.invocation_id
            or row.scope != scope
            or invocation.operation not in _RECOVERY_OPERATIONS
            or attempt.action is not _RECOVERY_OPERATIONS[invocation.operation][0]
        ):
            raise ValueError(
                "recovery invocation, scope, or action does not match attempt"
            )
        expected_no = counts.get(row.obligation_id, 0) + 1
        if (
            attempt.attempt_no != expected_no
            or expected_no > limits.max_attempts_per_obligation
        ):
            raise ValueError("invalid or duplicate recovery attempt number")
        counts[row.obligation_id] = expected_no
        target = (row.obligation_id, attempt.action, attempt.target)
        if target in targets:
            raise ValueError("unauthorized recovery retry of an equivalent target")
        targets.add(target)


class AdapterRole(StrEnum):
    CORPUS = "corpus"
    CHUNKER = "chunker"
    ENCODER = "encoder"
    VECTOR = "vector"
    LEXICAL = "lexical"
    GRAPH = "graph"
    GUARD_CONTEXT = "guard-context"
    GENERATOR = "generator"
    TOKENIZER = "tokenizer"
    RECOVERY = "recovery"


class AdapterCapability(StrEnum):
    PINNED_SOURCE = "pinned_source"
    EXACT_CHUNKS = "exact_chunks"
    ENCODE = "encode"
    VECTOR_RANK = "vector_rank"
    LEXICAL_FUSION = "lexical_fusion"
    BOUNDED_GRAPH = "bounded_graph"
    GUARD_FREE_EXPANSION = "guard_free_expansion"
    GUARD_EXPANSION = "guard_expansion"
    GROUNDED_GENERATION = "grounded_generation"
    PROVIDER_USAGE = "provider_usage"
    TOKEN_COUNT = "token_count"
    SCOPED_RECOVERY = "scoped_recovery"


_REQUIRED_CAPABILITIES = {
    AdapterRole.CORPUS: {AdapterCapability.PINNED_SOURCE},
    AdapterRole.CHUNKER: {AdapterCapability.EXACT_CHUNKS},
    AdapterRole.ENCODER: {AdapterCapability.ENCODE},
    AdapterRole.VECTOR: {AdapterCapability.VECTOR_RANK},
    AdapterRole.LEXICAL: {AdapterCapability.LEXICAL_FUSION},
    AdapterRole.GRAPH: {
        AdapterCapability.BOUNDED_GRAPH,
        AdapterCapability.GUARD_FREE_EXPANSION,
    },
    AdapterRole.GUARD_CONTEXT: {AdapterCapability.GUARD_EXPANSION},
    AdapterRole.GENERATOR: {
        AdapterCapability.GROUNDED_GENERATION,
        AdapterCapability.PROVIDER_USAGE,
    },
    AdapterRole.TOKENIZER: {AdapterCapability.TOKEN_COUNT},
    AdapterRole.RECOVERY: {AdapterCapability.SCOPED_RECOVERY},
}


class VerificationBasis(StrEnum):
    INDEPENDENT_HANDOFF = "independent_handoff"
    SYNTHETIC = "synthetic"


class AdapterVerification(_ExecutionRecord):
    """Evidence to be authenticated against an external trust decision."""

    role: AdapterRole
    identity: ComponentPin
    revision: CommitRef
    capabilities: tuple[AdapterCapability, ...]
    basis: VerificationBasis
    report_sha256: _Digest

    @property
    def fingerprint(self) -> str:
        evidence = _checked(AdapterVerification, self)
        _immutable_version(evidence.identity.version, "adapter evidence identity")
        capabilities = _capability_set(evidence.capabilities)
        body = evidence.model_dump(mode="json") | {
            "capabilities": sorted(item.value for item in capabilities)
        }
        return hashlib.sha256(
            _json(["eere-adapter-verification-v1", body]).encode()
        ).hexdigest()


class AdapterReadiness(_ExecutionRecord):
    role: AdapterRole
    identity: ComponentPin
    available: bool
    capabilities: tuple[AdapterCapability, ...]
    verification: AdapterVerification | None = None


class BlockerKind(StrEnum):
    MISSING = "missing"
    UNAVAILABLE = "unavailable"
    INCOMPATIBLE = "incompatible"
    UNVERIFIED = "unverified"


class AdapterBlocker(_ExecutionRecord):
    role: AdapterRole
    kind: BlockerKind
    reason: str


class PreflightReport(_ExecutionRecord):
    execution_plan_fingerprint: _Digest
    blockers: tuple[AdapterBlocker, ...]

    @property
    def ready(self) -> bool:
        return not self.blockers


_SHARED_RECORDS.update({AdapterVerification, AdapterReadiness})
_ENUMS.update({AdapterRole, AdapterCapability, VerificationBasis})


def _capability_set(values: tuple[AdapterCapability, ...]) -> set[AdapterCapability]:
    result = set(values)
    if len(result) != len(values):
        raise ValueError("duplicate adapter capability")
    return result


def _adapter_pins(payload: dict) -> dict[AdapterRole, ComponentPin]:
    named = {
        pin["component"]: pin["version"]
        for pin in payload["arm_configs"][-1]["components"]
        if pin["component"]
        in {"retrieval", "lexical", "graph", "guard-context", "recovery"}
    }
    named.update(
        {
            pin["component"]: pin["version"]
            for pin in payload["pins"]
            if pin["component"] in {"chunker", "encoder", "generator", "tokenizer"}
        }
    )
    named["corpus"] = payload["revision"]["commit"]
    return {
        role: ComponentPin(component=role.value, version=named[key])
        for role in AdapterRole
        if (key := "retrieval" if role is AdapterRole.VECTOR else role.value) in named
    }


def _adapter_blocker(
    role: AdapterRole,
    expected: ComponentPin | None,
    supplied: AdapterReadiness | None,
    revision: CommitRef,
    trusted: frozenset[str],
) -> tuple[BlockerKind, str] | None:
    if expected is None:
        return BlockerKind.MISSING, "Required adapter pin is absent."
    if supplied is None:
        return BlockerKind.MISSING, "Required adapter declaration is absent."
    if not supplied.available:
        return BlockerKind.UNAVAILABLE, "Adapter is reported unavailable."
    required = _REQUIRED_CAPABILITIES[role]
    if supplied.identity != expected or not required <= _capability_set(
        supplied.capabilities
    ):
        return BlockerKind.INCOMPATIBLE, "Declared pin or capability contract differs."
    proof = supplied.verification
    if proof is None:
        return BlockerKind.UNVERIFIED, "Independent verification evidence is missing."
    if (
        proof.role is not role
        or proof.identity != expected
        or proof.revision != revision
        or not required <= _capability_set(proof.capabilities)
    ):
        return (
            BlockerKind.INCOMPATIBLE,
            "Verification evidence has the wrong scope, pin, or capabilities.",
        )
    if (
        proof.basis is not VerificationBasis.INDEPENDENT_HANDOFF
        or proof.fingerprint not in trusted
    ):
        return (
            BlockerKind.UNVERIFIED,
            "Verification evidence is not independently trusted.",
        )
    return None


def preflight_adapters(
    plan: ProductionExecutionPlan,
    adapters: tuple[AdapterReadiness, ...],
    *,
    trusted_evidence: frozenset[str] = frozenset(),
) -> PreflightReport:
    """Check declarations against independently provisioned evidence digests.

    The coordinator supplies the trust store out of band. A declaration cannot
    enroll its own evidence. An empty trust store cannot verify any adapter.
    """
    if type(plan) is not ProductionExecutionPlan or type(adapters) is not tuple:
        raise ValueError(
            "expected an execution plan and immutable adapter declarations"
        )
    if type(trusted_evidence) is not frozenset or any(
        type(item) is not str or not re.fullmatch(r"[0-9a-f]{64}", item)
        for item in trusted_evidence
    ):
        raise ValueError(
            "expected an immutable set of trusted evidence SHA-256 digests"
        )
    plan = replace(plan)
    payload = json.loads(plan.protocol.to_json())
    expected = _adapter_pins(payload)
    revision = _decode(CommitRef, payload["revision"])
    declarations = {}
    for item in adapters:
        item = _checked(AdapterReadiness, item)
        if item.role in declarations:
            raise ValueError("duplicate adapter declaration")
        _immutable_version(item.identity.version, "declared adapter identity")
        _capability_set(item.capabilities)
        declarations[item.role] = item

    blockers = []
    for role in AdapterRole:
        result = _adapter_blocker(
            role, expected.get(role), declarations.get(role), revision, trusted_evidence
        )
        if result is not None:
            kind, reason = result
            blockers.append(AdapterBlocker(role=role, kind=kind, reason=reason))
    return PreflightReport(
        execution_plan_fingerprint=plan.fingerprint, blockers=tuple(blockers)
    )


@dataclass(frozen=True, slots=True, init=False)
class PublicExecutionInput:
    """Allowlisted query and execution inputs with no evaluator records."""

    _canonical_json: str

    def __init__(
        self, plan: ProductionExecutionPlan, case_id: str, arm: RagArm
    ) -> None:
        if type(plan) is not ProductionExecutionPlan or type(case_id) is not str:
            raise ValueError("expected a production plan and registered case ID")
        plan = replace(plan)
        arm_config = plan.arm_config(arm)
        payload = json.loads(plan.protocol.to_json())
        case = next(
            (
                item
                for item in payload["benchmark"]["cases"]
                if item["case_id"] == case_id
                and item["split"] == arm_config.split.value
            ),
            None,
        )
        if case is None:
            raise ValueError("case is not in the selected execution population")
        prefix_arm = RagArm.GUARDED if arm is RagArm.GUARDED_EERE else arm
        config = plan.arm_config(prefix_arm)
        controls = plan.controls[list(RagArm).index(prefix_arm)]
        public_pins = {"chunker", "encoder", "generator", "prompt", "tokenizer"}
        if controls.graph:
            public_pins.add("graph")
        limits = _decode(RunnerLimits, payload["limits"])
        initial = {
            "query": case["query"],
            "corpus": {
                "index_fingerprint": config.index_fingerprint,
                "pins": [
                    pin for pin in payload["pins"] if pin["component"] in public_pins
                ],
                "components": [
                    item.model_dump(mode="json")
                    for item in config.components
                    if item.component
                    in {"retrieval", "context", "lexical", "graph", "guard-context"}
                ],
            },
            "controls": controls.model_dump(mode="json"),
            "graph": (
                plan.graph.model_dump(mode="json") | {"max_hops": config.max_graph_hops}
                if controls.graph
                else None
            ),
            "budget": {
                "top_k": config.top_k,
                "context_token_limit": config.context_token_limit,
                "max_model_calls": config.max_model_calls,
                "max_model_tokens": limits.max_model_tokens,
                "max_output_tokens": limits.max_output_tokens,
                "max_retrieval_calls": limits.max_retrieval_calls,
                **plan.budget.model_dump(mode="json", exclude={"recovery_deadline_ns"}),
            },
            "decoding_profile": config.decoding_profile,
            "seed": config.seed,
        }
        recovery = None
        if arm is RagArm.GUARDED_EERE:
            recovery = {
                "component": next(
                    pin.version
                    for pin in arm_config.components
                    if pin.component == "recovery"
                ),
                "max_attempts": arm_config.max_recovery_attempts,
                "max_attempts_per_obligation": limits.max_attempts_per_obligation,
                "max_proposals": limits.max_proposals,
                "deadline_ns": plan.budget.recovery_deadline_ns,
            }
        object.__setattr__(
            self, "_canonical_json", _json({"initial": initial, "recovery": recovery})
        )

    def to_json(self) -> str:
        return self._canonical_json

    def draft_id(self, context: tuple[ContextSpan, ...]) -> UUID:
        """Bind the public initial request and ordered source spans only."""
        if type(context) is not tuple:
            raise ValueError("expected immutable draft context")
        spans = [
            _checked(ContextSpan, span).model_dump(mode="json") for span in context
        ]
        initial = json.loads(self._canonical_json)["initial"]
        return uuid5(NAMESPACE_URL, _json(["eere-production-draft-v1", initial, spans]))


def validate_public_execution_input(
    plan: ProductionExecutionPlan, case_id: str, arm: RagArm, supplied: str | bytes
) -> PublicExecutionInput:
    """Replay the exact public projection at the untrusted JSON boundary."""
    if type(supplied) not in (str, bytes):
        raise ValueError("expected public execution JSON")
    payload = json.loads(supplied, object_pairs_hook=_unique_object)
    expected = PublicExecutionInput(plan, case_id, arm)
    if _json(payload) != expected.to_json():
        raise ValueError(
            "execution payload differs from the approved public projection"
        )
    return expected


class MeasurementSpec(_ExecutionRecord):
    """Definitions bound by the protocol's measurement component pin."""

    version: Literal["eere-production-measurement-v1"] = (
        "eere-production-measurement-v1"
    )
    latency: Literal["case_wall_clock_ns"] = "case_wall_clock_ns"
    tokens: Literal["provider_input_and_output"] = "provider_input_and_output"
    calls: Literal["physical_invocations"] = "physical_invocations"
    populations: Literal["registered_matched_cases"] = "registered_matched_cases"
    quality: tuple[Literal["csr"], Literal["orr"]] = ("csr", "orr")

    @property
    def fingerprint(self) -> str:
        spec = _checked(MeasurementSpec, self)
        return hashlib.sha256(_json(spec.model_dump(mode="json")).encode()).hexdigest()


class MeasurementState(StrEnum):
    MEASURED = "measured"
    UNDEFINED = "undefined"
    MISSING = "missing"
    INCOMPLETE = "incomplete"


class CaseMeasurements(_ExecutionRecord):
    case_id: Annotated[str, Field(pattern=r"\S")]
    disposition: Disposition
    answer_id: UUID | None = None
    latency_ns: _Count | None = None
    input_tokens: _Count | None = None
    output_tokens: _Count | None = None
    retrieval_calls: _Count | None = None
    model_calls: _Count | None = None
    recovery_attempts: _Count | None = None


class CaseMeasurementAudit(_ExecutionRecord):
    case_id: str
    observation: CaseMeasurements | None
    latency: MeasurementState
    provider_usage: MeasurementState
    invocation_counts: MeasurementState
    csr: MeasurementState
    orr: MeasurementState
    csr_result: EvaluationResult | None
    orr_result: EvaluationResult | None


class ProductionComparison(_ExecutionRecord):
    measurement_fingerprint: _Digest
    baseline: tuple[CaseMeasurementAudit, ...]
    candidate: tuple[CaseMeasurementAudit, ...]
    headline_blockers: tuple[str, ...]
    csr: MetricComparison | None = None
    orr: MetricComparison | None = None


_SHARED_RECORDS.update({CaseMeasurements, MeasurementSpec})
_ENUMS.add(Disposition)


def _measurement_states(
    observed: CaseMeasurements | None,
) -> tuple[MeasurementState, MeasurementState, MeasurementState]:
    if observed is None:
        return (MeasurementState.MISSING,) * 3
    usage = (observed.input_tokens, observed.output_tokens)
    counts = (
        observed.retrieval_calls,
        observed.model_calls,
        observed.recovery_attempts,
    )
    if observed.disposition in (Disposition.SKIPPED, Disposition.UNAVAILABLE):
        if observed.answer_id is not None or any(
            value is not None for value in (observed.latency_ns, *usage, *counts)
        ):
            raise ValueError("unexecuted cases cannot claim measured work")
        return (MeasurementState.UNDEFINED,) * 3
    if observed.disposition is Disposition.SUCCEEDED and observed.answer_id is None:
        raise ValueError("completed measurement requires an answer ID")
    if observed.model_calls == 0 and any(value not in (None, 0) for value in usage):
        raise ValueError("nonzero provider usage requires a model call")
    if (
        observed.retrieval_calls is not None
        and observed.recovery_attempts is not None
        and observed.recovery_attempts > observed.retrieval_calls
    ):
        raise ValueError("recovery attempts exceed retrieval calls")

    def state(values):
        known = sum(value is not None for value in values)
        if not known:
            return MeasurementState.MISSING
        if known != len(values) or observed.disposition is Disposition.INCOMPLETE:
            return MeasurementState.INCOMPLETE
        return MeasurementState.MEASURED

    provider = state(usage)
    if observed.model_calls == 0 and provider is MeasurementState.MISSING:
        provider = MeasurementState.UNDEFINED
    return state((observed.latency_ns,)), provider, state(counts)


def _quality_state(result: EvaluationResult | None) -> MeasurementState:
    if result is None:
        return MeasurementState.MISSING
    if result.total is None:
        return MeasurementState.INCOMPLETE
    return MeasurementState.MEASURED if result.total else MeasurementState.UNDEFINED


def _check_review_population(
    aggregate: EvaluationAggregate,
    manifest: BenchmarkManifest,
    cases: dict[str, UserQuery],
) -> None:
    review = aggregate.manifest
    if (
        review.benchmark_id != manifest.benchmark_id
        or review.protocol != manifest.protocol
        or review.protocol_version != manifest.protocol_version
        or review.label_set_id != manifest.label_set_id
        or review.label_set_version != manifest.label_set_version
    ):
        raise ValueError(
            "K6 review does not match the approved benchmark or review pins"
        )
    for expected in review.cases:
        query = cases.get(expected.case_id)
        binding = expected.review_manifest
        if query is None or (query.query_id, query.text, query.revision) != (
            binding.query_id,
            binding.query_text,
            binding.revision,
        ):
            raise ValueError("K6 review contains an unregistered or mismatched query")


def _audit_measurements(
    observed: tuple[CaseMeasurements, ...],
    report: EvaluationRunReport,
    manifest: BenchmarkManifest,
    cases: dict[str, UserQuery],
) -> tuple[CaseMeasurementAudit, ...]:
    if type(observed) is not tuple:
        raise ValueError("expected immutable case measurements")
    _check_review_population(report.csr, manifest, cases)
    _check_review_population(report.orr, manifest, cases)
    by_case = {}
    for item in observed:
        item = _checked(CaseMeasurements, item)
        if item.case_id not in cases or item.case_id in by_case:
            raise ValueError("duplicate or unregistered case measurement")
        by_case[item.case_id] = item
    csr = {item.case_id: item.result for item in report.csr.cases}
    orr = {item.case_id: item.result for item in report.orr.cases}
    review_answers = {
        row.case_id: row.review_manifest.answer_id for row in report.csr.manifest.cases
    }
    result = []
    for case_id in cases:
        item = by_case.get(case_id)
        latency, usage, calls = _measurement_states(item)
        if (
            item is not None
            and item.answer_id is not None
            and case_id in review_answers
            and item.answer_id != review_answers[case_id]
        ):
            raise ValueError(
                "measurement and K6 review refer to different answer versions"
            )
        result.append(
            CaseMeasurementAudit(
                case_id=case_id,
                observation=item,
                latency=latency,
                provider_usage=usage,
                invocation_counts=calls,
                csr=_quality_state(csr.get(case_id)),
                orr=_quality_state(orr.get(case_id)),
                csr_result=csr.get(case_id),
                orr_result=orr.get(case_id),
            )
        )
    return tuple(result)


def _incomplete_cases(label: str, cases: tuple[CaseMeasurementAudit, ...]) -> list[str]:
    blockers = []
    incomplete = {MeasurementState.MISSING, MeasurementState.INCOMPLETE}
    for case in cases:
        if (
            case.observation is None
            or case.observation.disposition is not Disposition.SUCCEEDED
        ):
            blockers.append(f"{label}/{case.case_id}: execution not complete")
        for field in ("latency", "provider_usage", "invocation_counts", "csr", "orr"):
            if getattr(case, field) in incomplete:
                blockers.append(
                    f"{label}/{case.case_id}: {field} {getattr(case, field).value}"
                )
    return blockers


def compare_production_measurements(
    plan: ProductionExecutionPlan,
    spec: MeasurementSpec,
    *,
    baseline: tuple[CaseMeasurements, ...],
    candidate: tuple[CaseMeasurements, ...],
    baseline_review: EvaluationRunInput,
    candidate_review: EvaluationRunInput,
) -> ProductionComparison:
    """Replay evaluator-only K6 inputs and gate headline comparisons."""
    if type(plan) is not ProductionExecutionPlan:
        raise ValueError("expected a production execution plan")
    plan = replace(plan)
    spec = _checked(MeasurementSpec, spec)
    payload = json.loads(plan.protocol.to_json())
    pins = {pin["component"]: pin["version"] for pin in payload["pins"]}
    if pins["measurement"] != spec.fingerprint:
        raise ValueError("measurement specification does not match the protocol pin")
    if any(
        type(review) is not EvaluationRunInput
        or review.measurement_kind is not MeasurementKind.EXECUTED_BENCHMARK
        for review in (baseline_review, candidate_review)
    ):
        raise ValueError("expected executed benchmark K6 review inputs")
    manifest = _decode(BenchmarkManifest, payload["benchmark"])
    cases = {
        case.case_id: case.query
        for case in manifest.cases
        if case.split.value == payload["split"]
    }
    left = _audit_measurements(
        baseline, build_evaluation_report(baseline_review), manifest, cases
    )
    right = _audit_measurements(
        candidate, build_evaluation_report(candidate_review), manifest, cases
    )
    blockers = _incomplete_cases("baseline", left) + _incomplete_cases(
        "candidate", right
    )
    csr = orr = None
    if not blockers:
        try:
            comparison = compare_evaluation_runs(baseline_review, candidate_review)
        except ValueError as error:
            blockers.append(f"K6 populations do not match: {error}")
        else:
            # K6 already withholds undefined or unmatched metric denominators.
            csr, orr = comparison.csr, comparison.orr
    return ProductionComparison(
        measurement_fingerprint=spec.fingerprint,
        baseline=left,
        candidate=right,
        headline_blockers=tuple(blockers),
        csr=csr,
        orr=orr,
    )
