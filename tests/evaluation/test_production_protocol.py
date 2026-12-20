import hashlib
import json
from copy import copy
from dataclasses import FrozenInstanceError, replace
from uuid import UUID

import pytest
from pydantic import ValidationError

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
    AggregationManifest,
    CaseSubmission,
    ClaimAssessment,
    ClaimVerdict,
    EvaluationRunInput,
    ExpectedCase,
    MeasurementKind,
    ObligationAssessment,
    ObligationVerdict,
    ReviewManifest,
    answer_fingerprint,
)
from src.evaluation.production_protocol import (
    AdapterCapability,
    AdapterReadiness,
    AdapterRole,
    AdapterVerification,
    ArmIntervention,
    BlockerKind,
    CaseMeasurements,
    GraphBudget,
    GraphUsage,
    InitialExecution,
    Invocation,
    InvocationBudget,
    MeasurementSpec,
    MeasurementState,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    ProductionPins,
    ProductionProtocol,
    PublicExecutionInput,
    RecoveryExecution,
    VerificationBasis,
    _chunker_binding_fingerprint,
    compare_production_measurements,
    preflight_adapters,
    validate_b5_lineage,
    validate_initial_execution,
    validate_public_execution_input,
)
from src.schemas.evaluation import MetricKind
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.recovery import (
    EvidenceObligation,
    ObligationKind,
    RecoveryAction,
    RecoveryAttempt,
)
from src.schemas.repository import CommitRef, SourceFile, SourceLocation

_CHUNKER_SOURCE = "8fd38ceac4405b9eb334d464252898f0982d1f9cff5b2509f473585dca9d2809"
_CHUNKER_DESCRIPTOR = "code-lines-v1/size=1/overlap=0"
_CHUNKER_BINDING = "0067d8bbb57ec48a762a5ef8404c1ac9aa31653c62a60fdbd72354200003a32a"


def test_chunker_binding_canonical_golden_and_domain():
    canonical = (
        b'["eere-chunker-binding-v1",{"descriptor":"code-lines-v1/size=1/overlap=0",'
        b'"implementation_sha256":"8fd38ceac4405b9eb334d464252898f0982d1f9cff5b2509f473585dca9d2809"}]'
    )
    assert hashlib.sha256(canonical).hexdigest() == _CHUNKER_BINDING
    assert (
        _chunker_binding_fingerprint(_CHUNKER_SOURCE, _CHUNKER_DESCRIPTOR)
        == _CHUNKER_BINDING
    )
    domain = canonical.replace(b"binding-v1", b"binding-v2")
    assert hashlib.sha256(domain).hexdigest() != _CHUNKER_BINDING
    assert hashlib.sha256(_CHUNKER_DESCRIPTOR.encode()).hexdigest() != _CHUNKER_BINDING
    assert (
        _chunker_binding_fingerprint("f" * 64, _CHUNKER_DESCRIPTOR) != _CHUNKER_BINDING
    )


def test_chunker_binding_changes_for_size_and_overlap():
    small = _chunker_binding_fingerprint(_CHUNKER_SOURCE, _CHUNKER_DESCRIPTOR)
    large = _chunker_binding_fingerprint(
        _CHUNKER_SOURCE, "code-lines-v1/size=2/overlap=0"
    )
    overlap = _chunker_binding_fingerprint(
        _CHUNKER_SOURCE, "code-lines-v1/size=2/overlap=1"
    )
    assert len({small, large, overlap}) == 3
    assert small == _chunker_binding_fingerprint(_CHUNKER_SOURCE, _CHUNKER_DESCRIPTOR)


@pytest.mark.parametrize(
    "descriptor",
    [
        {"size": 1, "overlap": 0},
        True,
        "code-lines-v1/size=True/overlap=0",
        "code-lines-v1/size=1/overlap=False",
        "code-lines-v1/size=0/overlap=0",
        "code-lines-v1/size=-1/overlap=0",
        "code-lines-v1/size=1/overlap=-1",
        "code-lines-v1/size=1/overlap=1",
        "code-lines-v1/size=2/overlap=10",
        "code-lines-v2/size=1/overlap=0",
        "code-lines-v1/overlap=0/size=1",
        " code-lines-v1/size=1/overlap=0",
        "code-lines-v1/size=1/overlap=0\n",
        "code-lines-v1/size=01/overlap=0",
        "code-lines-v1/size=1/overlap=00",
        "code-lines-v1/size=1.0/overlap=0",
        "code-lines-v1/size=١/overlap=0",
        "code-lines-v1/size=+1/overlap=0",
        "code-lines-v1/size=1",
        "code-lines-v1/size=1/overlap=0/other=0",
    ],
)
def test_chunker_binding_rejects_noncanonical_configuration(descriptor):
    with pytest.raises(ValueError, match="chunker (descriptor|overlap)"):
        _chunker_binding_fingerprint(_CHUNKER_SOURCE, descriptor)


def test_protocol_preserves_generic_chunker_pin_syntax_and_replay(plan):
    original = ProductionProtocol(**plan)
    assert (
        ProductionProtocol.from_json(original.to_json()).to_json() == original.to_json()
    )
    assert (
        original.fingerprint
        == hashlib.sha256(
            b"eere-production-protocol-v1\0" + original.to_json().encode("ascii")
        ).hexdigest()
    )
    components = tuple(
        ComponentPin(component=p.component, version="a" * 40)
        if p.component == "graph"
        else p
        for p in plan["pins"].components
    )
    assert any(p.version == "a" * 40 for p in ProductionPins(components).components)
    other = tuple(p for p in components if p.component != "chunker")
    with pytest.raises(ValueError, match="chunker requires a full Git object ID"):
        ProductionPins(
            (*other, ComponentPin(component="chunker", version=_CHUNKER_DESCRIPTOR))
        )
    binding = ComponentPin(component="chunker", version=_CHUNKER_BINDING)
    assert binding in ProductionPins((*other, binding)).components


@pytest.fixture
def plan():
    revision = CommitRef(repo_id="fixture/repo", commit="a" * 40)
    cases = tuple(
        BenchmarkCase(
            case_id=f"case-{index}",
            group_id=f"group-{index}",
            split=BenchmarkSplit.DEVELOPMENT,
            category=QuestionCategory.DEFINITION,
            query=UserQuery(
                query_id=UUID(int=index),
                revision=revision,
                text=f"Find fixture function {index}.",
            ),
        )
        for index in (2, 1)
    )
    benchmark = BenchmarkManifest(
        benchmark_id="fixture-plan",
        version="1",
        synthetic=False,  # Inert metadata exercising a production specification.
        protocol="fixture-review",
        protocol_version="1",
        label_set_id="fixture-review-labels",
        label_set_version="1",
        cases=cases,
    )
    dataset = "b" * 64
    pins = ProductionPins(
        tuple(
            ComponentPin(component=name, version=hex(index)[2:] * 64)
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
    arms = tuple(
        ExperimentConfig(
            arm=arm,
            dataset_fingerprint=dataset,
            split=BenchmarkSplit.DEVELOPMENT,
            measurement_kind=MeasurementKind.EXECUTED_BENCHMARK,
            components=(
                ComponentPin(component="retrieval", version="c" * 40),
                ComponentPin(component="context", version="d" * 64),
            ),
            index_fingerprint="e" * 64,
            decoding_profile="f" * 64,
            seed=7,
            top_k=3,
            context_token_limit=40,
            max_graph_hops=0 if arm in (RagArm.VECTOR, RagArm.HYBRID) else 2,
            max_model_calls=1,
            max_recovery_attempts=2 if arm is RagArm.GUARDED_EERE else 0,
        )
        for arm in RagArm
    )
    return {
        "revision": revision,
        "benchmark": benchmark,
        "split": BenchmarkSplit.DEVELOPMENT,
        "dataset_fingerprint": dataset,
        "arm_configs": arms,
        "limits": RunnerLimits(
            max_retrieval_calls=3,
            max_model_tokens=50,
            max_output_tokens=10,
            max_proposals=4,
            max_attempts_per_obligation=2,
        ),
        "pins": pins,
    }


def _with_first_arm(plan, **changes):
    first, *others = plan["arm_configs"]
    return plan | {"arm_configs": (first.model_copy(update=changes), *others)}


def test_protocol_replays_and_canonicalizes_only_unordered_collections(plan):
    original = ProductionProtocol(**plan)
    reordered = ProductionProtocol(
        **(
            plan
            | {
                "arm_configs": tuple(
                    arm.model_copy(update={"components": arm.components[::-1]})
                    for arm in reversed(plan["arm_configs"])
                ),
                "pins": ProductionPins(plan["pins"].components[::-1]),
            }
        )
    )
    assert original == reordered == ProductionProtocol.from_json(original.to_json())
    assert original.fingerprint == reordered.fingerprint
    payload = json.loads(original.to_json())
    assert [item["arm"] for item in payload["arm_configs"]] == list(RagArm)
    assert [item["case_id"] for item in payload["benchmark"]["cases"]] == [
        "case-2",
        "case-1",
    ]
    assert [pin["component"] for pin in payload["pins"]] == sorted(
        pin["component"] for pin in payload["pins"]
    )
    assert set(payload) == {
        "version",
        "revision",
        "benchmark",
        "split",
        "dataset_fingerprint",
        "arm_configs",
        "limits",
        "pins",
    }


def test_fingerprint_binds_order_pins_and_opaque_digest_without_reseeding(plan):
    original = ProductionProtocol(**plan)
    altered = plan | {
        "benchmark": plan["benchmark"].model_copy(
            update={"cases": plan["benchmark"].cases[::-1]}
        )
    }
    different_index = ProductionProtocol(
        **_with_first_arm(plan, index_fingerprint="1" * 64)
    )
    digest = "2" * 64
    different_labels = ProductionProtocol(
        **(
            plan
            | {
                "dataset_fingerprint": digest,
                "arm_configs": tuple(
                    arm.model_copy(update={"dataset_fingerprint": digest})
                    for arm in plan["arm_configs"]
                ),
            }
        )
    )
    assert (
        len(
            {
                original.fingerprint,
                ProductionProtocol(**altered).fingerprint,
                different_index.fingerprint,
                different_labels.fingerprint,
            }
        )
        == 4
    )
    assert {
        arm["seed"] for arm in json.loads(different_labels.to_json())["arm_configs"]
    } == {7}


def test_protocol_detaches_inputs_and_returned_pins(plan):
    original = ProductionProtocol(**plan)
    before = original.to_json()
    with pytest.raises(FrozenInstanceError):
        original._canonical_json = "{}"
    with pytest.raises(FrozenInstanceError):
        plan["pins"]._identities = ()
    # Existing Pydantic objects expose their internal dictionary. A deliberate
    # mutation of a supplied record still cannot change the detached audit value.
    vars(plan["benchmark"].cases[0].query)["text"] = "Changed after validation."
    returned = plan["pins"].components[0]
    vars(returned)["version"] = "latest"
    assert plan["pins"].components[0].version != "latest"
    assert copy(original).to_json() == before


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing", "missing production pins"),
        ("duplicate", "duplicate component identity"),
        ("alias", "full Git object ID or SHA-256 digest"),
        ("spelling", "invalid component identity"),
        ("mutable", "immutable tuple"),
    ],
)
def test_rejects_missing_duplicate_or_unpinned_components(plan, damage, message):
    first, *rest = plan["pins"].components
    replacement = {
        "missing": tuple(rest),
        "duplicate": (first, first, *rest),
        "alias": (first.model_copy(update={"version": "vendor/model:latest"}), *rest),
        "spelling": (first.model_copy(update={"component": " chunker"}), *rest),
        "mutable": [first, *rest],
    }[damage]
    with pytest.raises(ValueError, match=message):
        ProductionPins(replacement)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"index_fingerprint": None}, "requires an index fingerprint"),
        ({"decoding_profile": "latest"}, "decoding profile requires a full"),
        ({"dataset_fingerprint": "a" * 64}, "protocol dataset and split"),
        ({"split": BenchmarkSplit.SMOKE}, "protocol dataset and split"),
        ({"measurement_kind": MeasurementKind.SYNTHETIC_FIXTURE}, "executed benchmark"),
        ({"arm": RagArm.HYBRID}, "duplicate production arm"),
        ({"top_k": True}, "int_type"),
        ({"max_graph_hops": 1}, "non-graph arms cannot expand"),
        ({"components": ()}, "too_short"),
        ({"seed": {"forged": 1}}, "unexpected value"),
    ],
)
def test_revalidates_copied_arm_records(plan, changes, message):
    with pytest.raises(ValueError, match=message):
        ProductionProtocol(**_with_first_arm(plan, **changes))


def test_rejects_subclasses_and_rechecks_copied_limits(plan):
    class ForeignConfig(ExperimentConfig):
        def model_dump(self, **kwargs):
            pytest.fail("foreign serializer must not be called")

    first, *others = plan["arm_configs"]
    foreign = ForeignConfig.model_validate(first.model_dump())
    with pytest.raises(ValueError, match="concrete ExperimentConfig"):
        ProductionProtocol(**(plan | {"arm_configs": (foreign, *others)}))
    invalid_limits = plan["limits"].model_copy(update={"max_proposals": -1})
    with pytest.raises(ValidationError, match="greater_than_equal"):
        ProductionProtocol(**(plan | {"limits": invalid_limits}))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("case_id", "duplicate benchmark case or query"),
        ("query_id", "duplicate benchmark case or query"),
        ("text", "duplicate benchmark case or query"),
        ("group", "benchmark group crosses splits"),
        ("revision", "selected case does not match"),
        ("query_type", "expected a UUID"),
        ("no_selection", "split has no registered cases"),
    ],
)
def test_rejects_inconsistent_case_bindings(plan, damage, message):
    first, second = plan["benchmark"].cases
    if damage == "case_id":
        second = second.model_copy(update={"case_id": first.case_id})
    elif damage in ("query_id", "text", "revision", "query_type"):
        updates = {
            "query_id": {"query_id": first.query.query_id},
            "text": {"text": first.query.text},
            "revision": {
                "revision": CommitRef(repo_id="fixture/repo", commit="3" * 40)
            },
            "query_type": {"query_id": str(first.query.query_id)},
        }
        second = second.model_copy(
            update={"query": second.query.model_copy(update=updates[damage])}
        )
    elif damage == "group":
        second = second.model_copy(
            update={"split": BenchmarkSplit.SMOKE, "group_id": first.group_id}
        )
    else:
        first = first.model_copy(update={"split": BenchmarkSplit.SMOKE})
        second = second.model_copy(update={"split": BenchmarkSplit.SMOKE})
    manifest = plan["benchmark"].model_copy(update={"cases": (first, second)})
    with pytest.raises(ValueError, match=message):
        ProductionProtocol(**(plan | {"benchmark": manifest}))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": "future"}, "unsupported production protocol version"),
        ({"split": "development"}, "concrete benchmark split"),
        ({"dataset_fingerprint": "latest"}, "lowercase SHA-256"),
        ({"pins": {}}, "production pins and an immutable arm tuple"),
    ],
)
def test_rejects_invalid_top_level_values(plan, change, message):
    with pytest.raises(ValueError, match=message):
        ProductionProtocol(**(plan | change))


def test_rejects_missing_arm_and_synthetic_measurement_manifest(plan):
    with pytest.raises(ValueError, match="exactly one B1"):
        ProductionProtocol(**(plan | {"arm_configs": plan["arm_configs"][:-1]}))
    synthetic = plan["benchmark"].model_copy(update={"synthetic": True})
    with pytest.raises(ValueError, match="production benchmark manifest"):
        ProductionProtocol(**(plan | {"benchmark": synthetic}))


def test_import_rejects_duplicate_fields_extra_payloads_and_invalid_types(plan):
    encoded = ProductionProtocol(**plan).to_json()
    duplicate = encoded.replace('"top_k":3', '"top_k":3,"top_k":4', 1)
    with pytest.raises(ValueError, match="duplicate protocol JSON field: top_k"):
        ProductionProtocol.from_json(duplicate)
    with pytest.raises(ValueError, match="expected a protocol JSON"):
        ProductionProtocol.from_json(bytearray(encoded, "utf-8"))

    payload = json.loads(encoded)
    with pytest.raises(ValueError, match="unexpected production protocol JSON fields"):
        ProductionProtocol.from_json(json.dumps(payload | {"ready": True}))
    with pytest.raises(ValueError, match="JSON arrays"):
        ProductionProtocol.from_json(json.dumps(payload | {"pins": "latest"}))
    payload["arm_configs"][0]["top_k"] = True
    with pytest.raises(ValidationError, match="int_type"):
        ProductionProtocol.from_json(json.dumps(payload))


def test_import_rejects_reviewer_labels_inside_public_case(plan):
    payload = json.loads(ProductionProtocol(**plan).to_json())
    payload["benchmark"]["cases"][0]["gold"] = ["private reviewer label"]
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ProductionProtocol.from_json(json.dumps(payload))


@pytest.fixture
def execution_args(plan):
    roles = (
        (),
        ("lexical",),
        ("lexical", "graph"),
        ("lexical", "graph", "guard-context"),
        ("lexical", "graph", "guard-context", "recovery"),
    )
    global_pins = {pin.component: pin.version for pin in plan["pins"].components}
    arms = tuple(
        config.model_copy(
            update={
                "components": config.components
                + tuple(
                    ComponentPin(
                        component=name, version=global_pins.get(name, "1" * 64)
                    )
                    for name in selected
                ),
                "max_model_calls": 2,
            }
        )
        for config, selected in zip(plan["arm_configs"], roles, strict=True)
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
    return {
        "protocol": ProductionProtocol(
            **(
                plan
                | {
                    "arm_configs": arms,
                    "limits": plan["limits"].model_copy(
                        update={"max_retrieval_calls": 7}
                    ),
                }
            )
        ),
        "controls": controls,
        "graph": GraphBudget(max_seeds=3, max_fanout=2, max_expansions=8),
        "budget": InvocationBudget(
            case_deadline_ns=100,
            retrieval_deadline_ns=10,
            generation_deadline_ns=20,
            recovery_deadline_ns=10,
            retrieval_retries=1,
            generation_retries=1,
        ),
    }


def _change_spec(args, change):
    payload = json.loads(args["protocol"].to_json())
    change(payload)
    return args | {"protocol": ProductionProtocol.from_json(json.dumps(payload))}


def test_fair_plan_replays_without_changing_b1_serialization(execution_args):
    args = execution_args
    execution = ProductionExecutionPlan(**args)
    assert execution == ProductionExecutionPlan(
        **(args | {"controls": args["controls"][::-1]})
    )
    assert execution.protocol == args["protocol"]
    assert execution.arm_config(RagArm.GUARDED).max_graph_hops == 2
    with pytest.raises(ValueError, match="concrete production arm"):
        execution.arm_config("guarded")


@pytest.mark.parametrize(
    ("arm_index", "switch"),
    [
        (0, "lexical"),
        (1, "graph"),
        (2, "guard_expansion"),
        (2, "guard_metadata"),
        (3, "guard_expansion"),
        (3, "guard_metadata"),
        (3, "recovery"),
        (4, "recovery"),
    ],
)
def test_rejects_wrong_intervention_switch(execution_args, arm_index, switch):
    controls = list(execution_args["controls"])
    controls[arm_index] = controls[arm_index].model_copy(
        update={switch: not getattr(controls[arm_index], switch)}
    )
    with pytest.raises(ValueError, match="intervention controls"):
        ProductionExecutionPlan(**(execution_args | {"controls": tuple(controls)}))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"seed": 8}, "shared arm configuration drift"),
        ({"index_fingerprint": "b" * 64}, "shared arm configuration drift"),
        ({"context_token_limit": 41}, "shared arm configuration drift"),
        ({"max_graph_hops": 3}, "graph traversal depth drift"),
        (
            {"max_recovery_attempts": 0},
            "production retrieval or recovery invocation budget",
        ),
        (
            {"max_recovery_attempts": 4},
            "production retrieval or recovery invocation budget",
        ),
    ],
)
def test_rejects_b5_configuration_drift(execution_args, change, reason):
    args = _change_spec(
        execution_args, lambda payload: payload["arm_configs"][-1].update(change)
    )
    with pytest.raises(ValueError, match=reason):
        ProductionExecutionPlan(**args)


@pytest.mark.parametrize(
    ("role", "damage", "reason"),
    [
        ("graph", "drop", "intervention component pins"),
        ("guard-context", "drift", "intervention component pin drift"),
        ("retrieval", "drift", "shared component pin drift"),
    ],
)
def test_rejects_missing_or_drifting_component(execution_args, role, damage, reason):
    def change(payload):
        pins = payload["arm_configs"][-1]["components"]
        selected = next(pin for pin in pins if pin["component"] == role)
        if damage == "drop":
            pins.remove(selected)
        else:
            selected["version"] = "9" * 64

    with pytest.raises(ValueError, match=reason):
        ProductionExecutionPlan(**_change_spec(execution_args, change))


@pytest.mark.parametrize(
    ("field", "change", "reason"),
    [
        ("graph", {"max_seeds": 4}, "graph depth, expansion, or seed"),
        ("graph", {"max_expansions": 1}, "graph depth, expansion, or seed"),
        ("graph", {"max_fanout": 0}, "greater_than"),
        ("budget", {"retrieval_retries": True}, "int_type"),
        ("budget", {"retrieval_retries": 4}, "token, invocation, or retry"),
        ("budget", {"generation_retries": 2}, "token, invocation, or retry"),
        ("budget", {"retrieval_deadline_ns": 60}, "deadlines and retries"),
        ("budget", {"recovery_deadline_ns": 0}, "greater_than"),
        ("budget", {"case_deadline_ns": 30}, "deadlines and retries"),
    ],
)
def test_rejects_inconsistent_or_malformed_execution_limits(
    execution_args, field, change, reason
):
    bad = execution_args[field].model_copy(update=change)
    with pytest.raises(ValueError, match=reason):
        ProductionExecutionPlan(**(execution_args | {field: bad}))


def _physical(call, stage, *, accepted=True, latency=2, token_counts=(None, None)):
    return PhysicalReceipt(
        invocation_id=call.invocation_id,
        graph_usage=(
            GraphUsage(seeds=1, deepest_hop=1, widest_fanout=1, expansions=1)
            if call.operation in (Operation.GRAPH, Operation.FOLLOW_GRAPH)
            else None
        ),
        receipt=Receipt(
            stage=stage,
            accepted=accepted,
            latency_ns=latency,
            input_tokens=token_counts[0],
            output_tokens=token_counts[1],
        ),
    )


@pytest.fixture
def trace(execution_args):
    plan = ProductionExecutionPlan(**execution_args)
    case = json.loads(plan.protocol.to_json())["benchmark"]["cases"][0]
    query = UserQuery.model_validate_json(json.dumps(case["query"]))
    text = "if ready:\n    send()\n"
    path = "billing.py"
    file = SourceFile(
        file_id=query.revision.file_id_for(path),
        path=path,
        revision=query.revision,
        line_count=2,
    )
    location = SourceLocation(file_id=file.file_id, start_line=1, end_line=2)
    evidence = SourceEvidence(evidence_id=evidence_id_for(location), location=location)
    artifact = Artifact(
        query=query,
        context=(ContextSpan(evidence=evidence, text=text),),
        answer=GeneratedAnswer(
            answer_id=UUID(int=90),
            query_id=query.query_id,
            claims=[
                AnswerClaim(
                    text="Ready guards the call.", evidence_ids=[evidence.evidence_id]
                )
            ],
        ),
    )

    def initial(arm):
        count = list(RagArm).index(arm) + 1
        operations = (
            Operation.VECTOR,
            Operation.LEXICAL,
            Operation.GRAPH,
            Operation.GUARD_EXPANSION,
        )
        calls = tuple(
            Invocation(
                invocation_id=UUID(int=index), operation=op, offset_ns=2 * (index - 1)
            )
            for index, op in enumerate(
                (*operations[:count], Operation.GENERATE), start=1
            )
        )
        return InitialExecution(
            plan_fingerprint=plan.fingerprint,
            config_fingerprint=plan.arm_config(arm).fingerprint,
            guard_metadata=arm is RagArm.GUARDED,
            artifact=artifact,
            invocations=calls,
            receipts=tuple(
                _physical(
                    call,
                    Stage.MODEL
                    if call.operation is Operation.GENERATE
                    else Stage.RETRIEVE,
                )
                for call in calls
            ),
        )

    return (
        plan,
        initial,
        {"files": {file.file_id: file}, "source_texts": {file.file_id: text}},
    )


@pytest.mark.parametrize(
    "arm", [RagArm.VECTOR, RagArm.HYBRID, RagArm.GRAPH, RagArm.GUARDED]
)
def test_valid_initial_execution(trace, arm):
    plan, initial, source = trace
    validate_initial_execution(plan, arm, initial(arm), **source)


def test_b3_disallows_b4_expansion_and_metadata_independently(trace):
    plan, initial, source = trace
    b3, b4 = initial(RagArm.GRAPH), initial(RagArm.GUARDED)
    expanded_b3 = b3.model_copy(
        update={"invocations": b4.invocations, "receipts": b4.receipts}
    )
    with pytest.raises(ValueError, match="intervention differs"):
        validate_initial_execution(plan, RagArm.GRAPH, expanded_b3, **source)
    with pytest.raises(ValueError, match="guard metadata exposure"):
        validate_initial_execution(
            plan, RagArm.GRAPH, b3.model_copy(update={"guard_metadata": True}), **source
        )
    with pytest.raises(ValueError, match="must consume the B4 execution"):
        validate_initial_execution(plan, RagArm.GUARDED_EERE, b3, **source)


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("config", "configuration drift"),
        ("missing_receipt", "one physical receipt"),
        ("id", "duplicate or mismatched"),
        ("stage", "receipt stage"),
        ("latency", "missing latency"),
        ("overlap", "overlap"),
        ("deadline", "case deadline"),
        ("operation_missing", "missing a successful"),
        ("source_text", "pinned source text"),
        ("duplicate_evidence", "distinct source evidence"),
        ("query", "not registered"),
        ("wrong_citation", "unknown or misindexed evidence"),
        ("partial_usage", "incomplete token"),
        ("output_usage", "output token allowance"),
        ("input_usage", "invocation or token budget"),
    ],
)
def test_rejects_malformed_or_unfair_initial_artifacts(trace, damage, reason):
    plan, initial, source = trace
    run = initial(RagArm.VECTOR)
    first, last = run.invocations
    artifact = run.artifact
    missing = None
    if damage == "config":
        change = {"config_fingerprint": "2" * 64}
    elif damage == "missing_receipt":
        change = {"receipts": run.receipts[:-1]}
    elif damage == "id":
        change = {"receipts": (run.receipts[1], run.receipts[0])}
    elif damage == "stage":
        change = {"receipts": (_physical(first, Stage.MODEL), run.receipts[1])}
    elif damage == "latency":
        change = {
            "receipts": (run.receipts[0], _physical(last, Stage.MODEL, latency=missing))
        }
    elif damage in ("overlap", "deadline"):
        change = {
            "invocations": (
                first,
                last.model_copy(update={"offset_ns": 1 if damage == "overlap" else 99}),
            )
        }
    elif damage == "operation_missing":
        change = {"invocations": (first,), "receipts": run.receipts[:1]}
    elif damage == "source_text":
        change = {
            "artifact": artifact.model_copy(
                update={
                    "context": (
                        artifact.context[0].model_copy(update={"text": "forged"}),
                    )
                }
            )
        }
    elif damage == "duplicate_evidence":
        change = {
            "artifact": artifact.model_copy(update={"context": artifact.context * 2})
        }
    elif damage == "query":
        change = {
            "artifact": artifact.model_copy(
                update={
                    "query": artifact.query.model_copy(
                        update={"text": "Different question"}
                    )
                }
            )
        }
    elif damage == "wrong_citation":
        answer = artifact.answer.model_copy(
            update={"claims": [AnswerClaim(text="Claim.", evidence_ids=["0" * 32])]}
        )
        change = {"artifact": artifact.model_copy(update={"answer": answer})}
    else:
        counts = {
            "partial_usage": (10, None),
            "output_usage": (10, 11),
            "input_usage": (50, 1),
        }[damage]
        change = {
            "receipts": (
                run.receipts[0],
                _physical(last, Stage.MODEL, token_counts=counts),
            )
        }
    with pytest.raises(ValueError, match=reason):
        validate_initial_execution(
            plan, RagArm.VECTOR, run.model_copy(update=change), **source
        )


def test_only_failed_prefix_invocations_can_be_retried(trace):
    plan, initial, source = trace
    run = initial(RagArm.VECTOR)
    first, last = run.invocations
    retry = Invocation(
        invocation_id=UUID(int=50),
        operation=Operation.VECTOR,
        retry_of=first.invocation_id,
        offset_ns=2,
    )
    last = last.model_copy(update={"offset_ns": 4})
    complete = run.model_copy(
        update={
            "invocations": (first, retry, last),
            "receipts": (
                _physical(first, Stage.RETRIEVE, accepted=False),
                _physical(retry, Stage.RETRIEVE),
                _physical(last, Stage.MODEL),
            ),
        }
    )
    validate_initial_execution(plan, RagArm.VECTOR, complete, **source)
    with pytest.raises(ValueError, match="unauthorized initial invocation retry"):
        validate_initial_execution(
            plan,
            RagArm.VECTOR,
            complete.model_copy(
                update={
                    "invocations": (
                        first,
                        retry.model_copy(update={"retry_of": UUID(int=99)}),
                        last,
                    ),
                }
            ),
            **source,
        )
    no_retries = replace(
        plan, budget=plan.budget.model_copy(update={"retrieval_retries": 0})
    )
    with pytest.raises(ValueError, match="unauthorized initial invocation retry"):
        validate_initial_execution(
            no_retries,
            RagArm.VECTOR,
            complete.model_copy(update={"plan_fingerprint": no_retries.fingerprint}),
            **source,
        )


def test_rejects_execution_from_a_different_budget_plan(trace):
    plan, initial, source = trace
    changed = replace(
        plan, budget=plan.budget.model_copy(update={"case_deadline_ns": 101})
    )
    with pytest.raises(ValueError, match="configuration drift"):
        validate_initial_execution(
            changed, RagArm.VECTOR, initial(RagArm.VECTOR), **source
        )


@pytest.mark.parametrize(
    "updates",
    [
        {"seeds": 4},
        {"deepest_hop": 3},
        {"widest_fanout": 3},
        {"expansions": 9},
        {"deepest_hop": 2, "expansions": 1},
    ],
)
def test_rejects_graph_usage_beyond_the_pinned_limits(trace, updates):
    plan, initial, source = trace
    run = initial(RagArm.GRAPH)
    receipts = list(run.receipts)
    graph_row = receipts[2]
    receipts[2] = graph_row.model_copy(
        update={"graph_usage": graph_row.graph_usage.model_copy(update=updates)}
    )
    with pytest.raises(ValueError, match="recorded graph traversal"):
        validate_initial_execution(
            plan,
            RagArm.GRAPH,
            run.model_copy(update={"receipts": tuple(receipts)}),
            **source,
        )


@pytest.mark.parametrize("index", [0, 2])
def test_graph_usage_cannot_be_missing_or_attached_to_other_operations(trace, index):
    plan, initial, source = trace
    run = initial(RagArm.GRAPH)
    receipts = list(run.receipts)
    receipts[index] = receipts[index].model_copy(
        update={"graph_usage": None if index == 2 else receipts[2].graph_usage}
    )
    with pytest.raises(ValueError, match="graph usage must be recorded only"):
        validate_initial_execution(
            plan,
            RagArm.GRAPH,
            run.model_copy(update={"receipts": tuple(receipts)}),
            **source,
        )


@pytest.fixture
def recovery_trace(trace):
    plan, initial, source = trace
    b4 = initial(RagArm.GUARDED)
    call = Invocation(
        invocation_id=UUID(int=60), operation=Operation.READ_SOURCE, offset_ns=10
    )
    receipt = _physical(call, Stage.RECOVER_READ)
    row = RecoveryExecution(
        invocation_id=call.invocation_id,
        obligation_id=UUID(int=61),
        scope=Scope(
            query_id=b4.artifact.query.query_id,
            revision=b4.artifact.query.revision,
            answer_id=b4.artifact.answer.answer_id,
        ),
        attempt=RecoveryAttempt(
            attempt_no=1, action=RecoveryAction.READ_SOURCE, target="billing.py:1-2"
        ),
    )
    return plan, {
        "b4": b4,
        "b5_initial": b4.model_copy(deep=True),
        "invocations": (call,),
        "physical_receipts": (receipt,),
        "logical_receipts": b4.receipts + (receipt,),
        "attempts": (row,),
        **source,
    }


def test_reuses_exact_prefix_and_charges_recovery_once(recovery_trace):
    plan, run = recovery_trace
    validate_b5_lineage(plan, **run)
    # A run with no eligible recovery action can reuse the prefix with no extra cost.
    validate_b5_lineage(
        plan,
        **(
            run
            | {
                "invocations": (),
                "physical_receipts": (),
                "attempts": (),
                "logical_receipts": run["b4"].receipts,
            }
        ),
    )


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("draft", "exact B4"),
        ("prefix", "exact B4"),
        ("double_prefix", "prefix and increment exactly once"),
        ("missing_attempt", "one recorded attempt"),
        ("scope", "scope, or action"),
        ("operation", "scope, or action"),
        ("ordinal", "duplicate recovery attempt number"),
        ("retry", "unauthorized recovery retry"),
        ("duplicate_id", "duplicates a B4 invocation"),
        ("claimed_evidence", "failed recovery receipt"),
        ("duplicate_target", "equivalent target"),
        ("duplicate_recovery_id", "duplicate or mismatched"),
        ("over_budget", "recovery invocation budget"),
    ],
)
def test_rejects_drift_duplicate_accounting_and_unauthorized_recovery(
    recovery_trace, damage, reason
):
    plan, run = recovery_trace
    b4 = run["b4"]
    (call,) = run["invocations"]
    (row,) = run["attempts"]
    (receipt,) = run["physical_receipts"]
    if damage == "draft":
        answer = b4.artifact.answer.model_copy(update={"answer_id": UUID(int=99)})
        run["b5_initial"] = b4.model_copy(
            update={"artifact": b4.artifact.model_copy(update={"answer": answer})}
        )
    elif damage == "prefix":
        run["b5_initial"] = b4.model_copy(update={"receipts": b4.receipts[::-1]})
    elif damage == "double_prefix":
        run["logical_receipts"] = b4.receipts + run["logical_receipts"]
    elif damage == "missing_attempt":
        run["attempts"] = ()
    elif damage == "scope":
        run["attempts"] = (
            row.model_copy(
                update={
                    "scope": row.scope.model_copy(update={"answer_id": UUID(int=99)})
                }
            ),
        )
    elif damage == "operation":
        run["attempts"] = (
            row.model_copy(
                update={
                    "attempt": row.attempt.model_copy(
                        update={"action": RecoveryAction.SEARCH_CHUNKS}
                    )
                }
            ),
        )
    elif damage == "ordinal":
        run["attempts"] = (
            row.model_copy(
                update={"attempt": row.attempt.model_copy(update={"attempt_no": 2})}
            ),
        )
    elif damage == "retry":
        run["invocations"] = (call.model_copy(update={"retry_of": UUID(int=80)}),)
    elif damage == "duplicate_id":
        previous = b4.invocations[0].invocation_id
        run["invocations"] = (call.model_copy(update={"invocation_id": previous}),)
        run["physical_receipts"] = (
            receipt.model_copy(update={"invocation_id": previous}),
        )
        run["logical_receipts"] = b4.receipts + run["physical_receipts"]
    elif damage == "claimed_evidence":
        run["physical_receipts"] = (
            _physical(call, Stage.RECOVER_READ, accepted=False),
        )
        run["logical_receipts"] = b4.receipts + run["physical_receipts"]
        run["attempts"] = (
            row.model_copy(
                update={
                    "attempt": row.attempt.model_copy(
                        update={"found_evidence_ids": ["0" * 32]}
                    ),
                }
            ),
        )
    else:
        count = 3 if damage == "over_budget" else 2
        calls = tuple(
            call.model_copy(
                update={
                    "invocation_id": call.invocation_id
                    if damage == "duplicate_recovery_id"
                    else UUID(int=60 + index),
                    "offset_ns": 10 + 2 * index,
                }
            )
            for index in range(count)
        )
        run["invocations"] = calls
        run["physical_receipts"] = tuple(
            _physical(item, Stage.RECOVER_READ) for item in calls
        )
        run["logical_receipts"] = b4.receipts + run["physical_receipts"]
        run["attempts"] = tuple(
            row.model_copy(
                update={
                    "invocation_id": item.invocation_id,
                    "attempt": row.attempt.model_copy(update={"attempt_no": index + 1}),
                }
            )
            for index, item in enumerate(calls)
        )
    with pytest.raises(ValueError, match=reason):
        validate_b5_lineage(plan, **run)


@pytest.fixture
def review_preflight(execution_args):
    plan = ProductionExecutionPlan(**execution_args)
    payload = json.loads(plan.protocol.to_json())
    revision = CommitRef.model_validate(payload["revision"])
    pins = {
        row["component"]: row["version"]
        for row in (*payload["pins"], *payload["arm_configs"][-1]["components"])
    }
    definitions = (
        (AdapterRole.CORPUS, revision.commit, (AdapterCapability.PINNED_SOURCE,)),
        (AdapterRole.CHUNKER, pins["chunker"], (AdapterCapability.EXACT_CHUNKS,)),
        (AdapterRole.ENCODER, pins["encoder"], (AdapterCapability.ENCODE,)),
        (AdapterRole.VECTOR, pins["retrieval"], (AdapterCapability.VECTOR_RANK,)),
        (AdapterRole.LEXICAL, pins["lexical"], (AdapterCapability.LEXICAL_FUSION,)),
        (
            AdapterRole.GRAPH,
            pins["graph"],
            (AdapterCapability.BOUNDED_GRAPH, AdapterCapability.GUARD_FREE_EXPANSION),
        ),
        (
            AdapterRole.GUARD_CONTEXT,
            pins["guard-context"],
            (AdapterCapability.GUARD_EXPANSION,),
        ),
        (
            AdapterRole.GENERATOR,
            pins["generator"],
            (AdapterCapability.GROUNDED_GENERATION, AdapterCapability.PROVIDER_USAGE),
        ),
        (AdapterRole.TOKENIZER, pins["tokenizer"], (AdapterCapability.TOKEN_COUNT,)),
        (AdapterRole.RECOVERY, pins["recovery"], (AdapterCapability.SCOPED_RECOVERY,)),
    )
    items = []
    for role, version, capabilities in definitions:
        identity = ComponentPin(component=role.value, version=version)
        proof = AdapterVerification(
            role=role,
            identity=identity,
            revision=revision,
            capabilities=capabilities,
            basis=VerificationBasis.INDEPENDENT_HANDOFF,
            report_sha256="8" * 64,
        )
        items.append(
            AdapterReadiness(
                role=role,
                identity=identity,
                capabilities=capabilities,
                available=True,
                verification=proof,
            )
        )
    return (
        plan,
        tuple(items),
        frozenset(item.verification.fingerprint for item in items),
    )


def test_preflight_requires_independent_trust_and_is_order_stable(review_preflight):
    plan, declarations, trusted = review_preflight
    ready = preflight_adapters(plan, declarations, trusted_evidence=trusted)
    assert ready.ready and ready.blockers == ()
    assert ready == preflight_adapters(
        plan, declarations[::-1], trusted_evidence=trusted
    )
    blocked = preflight_adapters(plan, declarations)
    assert not blocked.ready
    assert [row.role for row in blocked.blockers] == list(AdapterRole)
    assert {row.kind for row in blocked.blockers} == {BlockerKind.UNVERIFIED}
    assert not preflight_adapters(plan, ()).ready


def test_preflight_reports_all_blocker_kinds_in_role_order(review_preflight):
    plan, declarations, trusted = review_preflight
    _, chunker, encoder, vector, lexical, *others = declarations
    report = preflight_adapters(
        plan,
        (
            lexical.model_copy(update={"verification": None}),
            encoder.model_copy(update={"available": False}),
            chunker,
            vector.model_copy(
                update={"identity": ComponentPin(component="vector", version="5" * 64)}
            ),
            *others,
        ),
        trusted_evidence=trusted,
    )
    assert [(row.role, row.kind) for row in report.blockers] == [
        (AdapterRole.CORPUS, BlockerKind.MISSING),
        (AdapterRole.ENCODER, BlockerKind.UNAVAILABLE),
        (AdapterRole.VECTOR, BlockerKind.INCOMPATIBLE),
        (AdapterRole.LEXICAL, BlockerKind.UNVERIFIED),
    ]


@pytest.mark.parametrize(
    "damage", ["synthetic", "revision", "capability", "role", "identity"]
)
def test_preflight_rejects_unfit_proof_even_when_digest_is_present(
    review_preflight, damage
):
    plan, declarations, trusted = review_preflight
    item, *rest = declarations
    changes = {
        "synthetic": {"basis": VerificationBasis.SYNTHETIC},
        "revision": {"revision": CommitRef(repo_id="other/repo", commit="a" * 40)},
        "capability": {"capabilities": ()},
        "role": {"role": AdapterRole.ENCODER},
        "identity": {"identity": ComponentPin(component="corpus", version="d" * 40)},
    }[damage]
    proof = item.verification.model_copy(update=changes)
    report = preflight_adapters(
        plan,
        (item.model_copy(update={"verification": proof}), *rest),
        trusted_evidence=trusted | {proof.fingerprint},
    )
    assert [row.kind for row in report.blockers] == [
        BlockerKind.UNVERIFIED if damage == "synthetic" else BlockerKind.INCOMPATIBLE
    ]


def test_preflight_rechecks_copied_declarations_and_trust_types(review_preflight):
    plan, declarations, _ = review_preflight
    with pytest.raises(ValueError, match="trusted evidence SHA-256"):
        preflight_adapters(plan, declarations, trusted_evidence={"latest"})
    with pytest.raises(ValueError, match="duplicate adapter declaration"):
        preflight_adapters(plan, declarations + declarations[:1])
    first, *rest = declarations
    with pytest.raises(ValueError, match="duplicate adapter capability"):
        preflight_adapters(
            plan,
            (first.model_copy(update={"capabilities": first.capabilities * 2}), *rest),
        )
    with pytest.raises(ValidationError, match="bool_type"):
        preflight_adapters(plan, (first.model_copy(update={"available": 1}), *rest))


def test_missing_vector_pin_is_a_preflight_blocker(execution_args):
    def remove_vector(payload):
        for arm in payload["arm_configs"]:
            arm["components"] = [
                pin for pin in arm["components"] if pin["component"] != "retrieval"
            ]

    plan = ProductionExecutionPlan(**_change_spec(execution_args, remove_vector))
    report = preflight_adapters(plan, ())
    blockers = {item.role: item for item in report.blockers}
    assert "pin is absent" in blockers[AdapterRole.VECTOR].reason


def test_relabeling_does_not_change_public_requests_or_drafts(trace):
    plan, initial, _ = trace
    payload = json.loads(plan.protocol.to_json())
    payload["dataset_fingerprint"] = "9" * 64
    payload["benchmark"]["label_set_id"] = "other-registration"
    payload["benchmark"]["label_set_version"] = "2"
    for arm in payload["arm_configs"]:
        arm["dataset_fingerprint"] = payload["dataset_fingerprint"]
    relabeled = replace(
        plan, protocol=ProductionProtocol.from_json(json.dumps(payload))
    )
    assert plan.protocol.fingerprint != relabeled.protocol.fingerprint
    context = initial(RagArm.GUARDED).artifact.context
    assert PublicExecutionInput(plan, "case-2", RagArm.GUARDED).draft_id(context) == (
        PublicExecutionInput(plan, "case-2", RagArm.GUARDED_EERE).draft_id(context)
    )
    for arm in RagArm:
        before = PublicExecutionInput(plan, "case-2", arm)
        after = PublicExecutionInput(relabeled, "case-2", arm)
        assert before.to_json() == after.to_json()
        assert before.draft_id(context) == after.draft_id(context)
        public = json.loads(before.to_json())
        assert public["initial"]["seed"] == 7
        assert {
            "dataset_fingerprint",
            "label_set_id",
            "reviewer_reference",
            "gold",
        }.isdisjoint(before.to_json().replace('"', " ").split())
        assert (public["recovery"] is not None) == (arm is RagArm.GUARDED_EERE)


def test_public_replay_rejects_nested_reviewer_inputs_and_wrong_case(trace):
    plan, initial, _ = trace
    public = PublicExecutionInput(plan, "case-2", RagArm.GUARDED_EERE)
    assert (
        validate_public_execution_input(
            plan, "case-2", RagArm.GUARDED_EERE, public.to_json()
        )
        == public
    )
    with pytest.raises(
        ValueError, match="registered execution|selected execution population"
    ):
        PublicExecutionInput(plan, "missing", RagArm.VECTOR)
    with pytest.raises(ValueError, match="expected public execution JSON"):
        validate_public_execution_input(plan, "case-2", RagArm.GUARDED_EERE, public)
    context = initial(RagArm.GUARDED).artifact.context
    poisoned = context[0].model_copy(update={"assessment": ("reviewer result",)})
    with pytest.raises(ValidationError, match="extra_forbidden"):
        public.draft_id((poisoned,))
    with pytest.raises(ValueError, match="immutable draft context"):
        public.draft_id(list(context))
    for field in ("gold", "label_set_version", "expected_evidence", "assessment"):
        payload = json.loads(public.to_json())
        payload["initial"]["query"][field] = ["private reviewer material"]
        with pytest.raises(ValueError, match="approved public projection"):
            validate_public_execution_input(
                plan, "case-2", RagArm.GUARDED_EERE, json.dumps(payload)
            )


@pytest.fixture
def measured_runs(execution_args):
    spec = MeasurementSpec()

    def pin_spec(payload):
        for pin in payload["pins"]:
            if pin["component"] == "measurement":
                pin["version"] = spec.fingerprint

    plan = ProductionExecutionPlan(**_change_spec(execution_args, pin_spec))
    payload = json.loads(plan.protocol.to_json())["benchmark"]
    cases = [case["case_id"] for case in payload["cases"]]
    observations = tuple(
        CaseMeasurements(
            case_id=case,
            disposition=Disposition.SUCCEEDED,
            answer_id=UUID(int=20 + index),
            latency_ns=0,
            input_tokens=0,
            output_tokens=0,
            retrieval_calls=1,
            model_calls=1,
            recovery_attempts=0,
        )
        for index, case in enumerate(cases, start=1)
    )

    def review(
        candidate=False,
        *,
        selected=None,
        reviewed=True,
        requirement="Find fixture declaration.",
        query_text=None,
    ):
        rows = []
        for index, case in enumerate(payload["cases"], start=1):
            if selected is not None and case["case_id"] not in selected:
                continue
            query = UserQuery.model_validate_json(json.dumps(case["query"]))
            if query_text is not None:
                query = query.model_copy(update={"text": query_text})
            path = "definition.py"
            file = SourceFile(
                file_id=query.revision.file_id_for(path),
                path=path,
                revision=query.revision,
                line_count=1,
            )
            loc = SourceLocation(file_id=file.file_id, start_line=1, end_line=1)
            evidence = SourceEvidence(evidence_id=evidence_id_for(loc), location=loc)
            answer = GeneratedAnswer(
                answer_id=UUID(int=20 + index),
                query_id=query.query_id,
                claims=[
                    AnswerClaim(
                        text="Fixture declaration.",
                        evidence_ids=[evidence.evidence_id] if index == 1 else [],
                    )
                ],
            )
            obligation = EvidenceObligation(
                obligation_id=UUID(int=40 + index),
                query_id=query.query_id,
                kind=ObligationKind.SOURCE_DEFINITION,
                requirement=requirement,
                anchor=loc,
            )
            binding = ReviewManifest(
                manifest_id=UUID(int=50 + index + int(candidate) * 10),
                **{
                    key: payload[key]
                    for key in (
                        "protocol",
                        "protocol_version",
                        "label_set_id",
                        "label_set_version",
                    )
                },
                reviewer_reference="fixture independent review",
                query_id=query.query_id,
                query_text=query.text,
                revision=query.revision,
                answer_id=answer.answer_id,
                answer_fingerprint=answer_fingerprint(answer),
                obligations=(obligation,) if index == 1 else (),
            )
            rows.append(
                CaseSubmission(
                    case_id=case["case_id"],
                    query=query,
                    answer=answer,
                    review_manifest=binding,
                    evidence={evidence.evidence_id: evidence},
                    files={file.file_id: file},
                    source_texts={file.file_id: "def fixture(): pass\n"},
                    claim_assessments=(
                        ClaimAssessment(
                            binding=binding.binding,
                            claim_index=0,
                            rationale="Fixture verdict.",
                            verdict=ClaimVerdict.SUPPORTED
                            if candidate
                            else ClaimVerdict.UNSUPPORTED,
                        ),
                    )
                    if index == 1 and reviewed
                    else (),
                    obligation_assessments=(
                        ObligationAssessment(
                            binding=binding.binding,
                            obligation_id=obligation.obligation_id,
                            rationale="Fixture verdict.",
                            verdict=ObligationVerdict.SATISFIED
                            if candidate
                            else ObligationVerdict.MISSING,
                        ),
                    )
                    if index == 1 and reviewed
                    else (),
                )
            )
        expected = tuple(
            ExpectedCase(case_id=row.case_id, review_manifest=row.review_manifest)
            for row in rows
        )
        versions = {
            key: payload[key]
            for key in (
                "protocol",
                "protocol_version",
                "label_set_id",
                "label_set_version",
            )
        }

        def population(metric):
            return AggregationManifest(
                benchmark_id=payload["benchmark_id"],
                system_id="b" if candidate else "a",
                run_id="test",
                metric=metric,
                cases=expected,
                **versions,
            )

        return EvaluationRunInput(
            measurement_kind=MeasurementKind.EXECUTED_BENCHMARK,
            csr_manifest=population(MetricKind.CITATION_SUPPORT_RATE),
            orr_manifest=population(MetricKind.OBLIGATION_RESOLUTION_RATE),
            csr_submissions=tuple(
                row.model_copy(update={"obligation_assessments": ()}) for row in rows
            ),
            orr_submissions=tuple(
                row.model_copy(update={"claim_assessments": ()}) for row in rows
            ),
        )

    return plan, spec, observations, review


def test_measurement_gate_preserves_measured_zero_and_known_empty_denominators(
    measured_runs,
):
    plan, spec, observed, review = measured_runs
    comparison = compare_production_measurements(
        plan,
        spec,
        baseline=observed[::-1],
        candidate=observed,
        baseline_review=review(),
        candidate_review=review(True),
    )
    assert comparison.headline_blockers == ()
    case, empty = comparison.baseline
    assert case.case_id == "case-2"
    assert case.latency is case.provider_usage is MeasurementState.MEASURED
    assert case.observation.latency_ns == case.observation.output_tokens == 0
    assert (case.csr_result.passed, case.csr_result.total) == (0, 1)
    assert (empty.csr_result.passed, empty.csr_result.total) == (0, 0)
    assert empty.csr is empty.orr is MeasurementState.UNDEFINED
    assert (
        comparison.csr.micro_percentage_points
        == comparison.orr.micro_percentage_points
        == 100
    )


@pytest.mark.parametrize(
    ("damage", "status", "field", "state"),
    [
        (
            {"latency_ns": None},
            Disposition.SUCCEEDED,
            "latency",
            MeasurementState.MISSING,
        ),
        (
            {"input_tokens": None, "output_tokens": None},
            Disposition.SUCCEEDED,
            "provider_usage",
            MeasurementState.MISSING,
        ),
        (
            {"input_tokens": None},
            Disposition.SUCCEEDED,
            "provider_usage",
            MeasurementState.INCOMPLETE,
        ),
        (
            {"recovery_attempts": None},
            Disposition.SUCCEEDED,
            "invocation_counts",
            MeasurementState.INCOMPLETE,
        ),
        ({}, Disposition.FAILED, "latency", MeasurementState.MEASURED),
        ({}, Disposition.INCOMPLETE, "latency", MeasurementState.INCOMPLETE),
    ],
)
def test_measurement_gate_blocks_incomplete_required_case_data(
    measured_runs, damage, status, field, state
):
    plan, spec, observed, review = measured_runs
    first, *others = observed
    altered = first.model_copy(update=damage | {"disposition": status})
    result = compare_production_measurements(
        plan,
        spec,
        baseline=(altered, *others),
        candidate=observed,
        baseline_review=review(),
        candidate_review=review(True),
    )
    assert result.headline_blockers
    assert result.csr is result.orr is None
    assert getattr(result.baseline[0], field) is state
    assert result.baseline[0].observation.disposition is status


def test_measurement_gate_retains_skipped_missing_unavailable_and_unreviewed_cases(
    measured_runs,
):
    plan, spec, observed, review = measured_runs
    one, two = observed
    result = compare_production_measurements(
        plan,
        spec,
        baseline=(
            CaseMeasurements(case_id=one.case_id, disposition=Disposition.SKIPPED),
        ),
        candidate=(
            CaseMeasurements(case_id=two.case_id, disposition=Disposition.UNAVAILABLE),
        ),
        baseline_review=review(selected={two.case_id}),
        candidate_review=review(True, reviewed=False),
    )
    assert result.csr is result.orr is None
    assert result.baseline[0].latency is MeasurementState.UNDEFINED
    assert result.baseline[0].csr is MeasurementState.MISSING
    assert result.baseline[1].observation is None
    assert result.baseline[1].latency is MeasurementState.MISSING
    assert result.candidate[0].csr is MeasurementState.INCOMPLETE
    assert result.candidate[1].observation.disposition is Disposition.UNAVAILABLE
    assert result.candidate[1].provider_usage is MeasurementState.UNDEFINED


@pytest.mark.parametrize(
    ("update", "error"),
    [
        ({"disposition": Disposition.SKIPPED}, "unexecuted cases"),
        ({"input_tokens": 1, "model_calls": 0}, "requires a model call"),
        ({"recovery_attempts": 2}, "exceed retrieval calls"),
        ({"latency_ns": True}, "int_type"),
        ({"case_id": "unregistered"}, "duplicate or unregistered"),
        ({"answer_id": None}, "requires an answer ID"),
        ({"answer_id": UUID(int=99)}, "different answer versions"),
    ],
)
def test_rejects_bad_measurements_even_if_reports_are_complete(
    measured_runs, update, error
):
    plan, spec, observed, review = measured_runs
    bad = observed[0].model_copy(update=update)
    with pytest.raises(ValueError, match=error):
        compare_production_measurements(
            plan,
            spec,
            baseline=(bad, *observed[1:]),
            candidate=observed,
            baseline_review=review(),
            candidate_review=review(True),
        )


def test_rejects_incompatible_measurement_and_k6_pins(measured_runs, execution_args):
    plan, spec, observed, review = measured_runs
    options = {
        "baseline": observed,
        "candidate": observed,
        "baseline_review": review(),
        "candidate_review": review(True),
    }
    with pytest.raises(ValueError, match="measurement specification does not match"):
        compare_production_measurements(
            ProductionExecutionPlan(**execution_args), spec, **options
        )
    other = review().model_copy(
        update={"measurement_kind": MeasurementKind.SYNTHETIC_FIXTURE}
    )
    with pytest.raises(ValueError, match="executed benchmark K6 review"):
        compare_production_measurements(
            plan, spec, **(options | {"baseline_review": other})
        )
    altered = review()
    altered = altered.model_copy(
        update={
            "csr_manifest": altered.csr_manifest.model_copy(
                update={"benchmark_id": "other"}
            ),
            "orr_manifest": altered.orr_manifest.model_copy(
                update={"benchmark_id": "other"}
            ),
        }
    )
    with pytest.raises(ValueError, match="approved benchmark or review pins"):
        compare_production_measurements(
            plan, spec, **(options | {"baseline_review": altered})
        )


def test_measurement_gate_withholds_incompatible_eligible_obligations(measured_runs):
    plan, spec, observed, review = measured_runs
    comparison = compare_production_measurements(
        plan,
        spec,
        baseline=observed,
        candidate=observed,
        baseline_review=review(),
        candidate_review=review(True, requirement="Different registered obligation."),
    )
    assert comparison.csr is comparison.orr is None
    assert "K6 populations do not match" in comparison.headline_blockers[0]
    assert (
        comparison.baseline[0].orr
        is comparison.candidate[0].orr
        is MeasurementState.MEASURED
    )


def test_rejects_scored_query_bound_to_a_different_question(measured_runs):
    plan, spec, observed, review = measured_runs
    with pytest.raises(ValueError, match="unregistered or mismatched query"):
        compare_production_measurements(
            plan,
            spec,
            baseline=observed,
            candidate=observed,
            baseline_review=review(query_text="Different fixture question."),
            candidate_review=review(True),
        )


def test_no_model_call_preserves_absent_token_usage_without_imputing_zero(
    measured_runs,
):
    plan, spec, observed, review = measured_runs
    row = observed[0].model_copy(
        update={"model_calls": 0, "input_tokens": None, "output_tokens": None}
    )
    comparison = compare_production_measurements(
        plan,
        spec,
        baseline=(row, *observed[1:]),
        candidate=observed,
        baseline_review=review(),
        candidate_review=review(True),
    )
    assert comparison.baseline[0].provider_usage is MeasurementState.UNDEFINED
    assert comparison.baseline[0].observation.input_tokens is None
    assert comparison.baseline[0].observation.output_tokens is None
