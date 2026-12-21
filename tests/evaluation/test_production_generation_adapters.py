import json
from dataclasses import replace

import pytest

from src.evaluation.benchmark import RagArm
from src.evaluation.production_generation_adapters import (
    ScriptedAnswerProvider,
    generate_offline,
    synthetic_token_count,
)
from src.evaluation.production_protocol import ProductionProtocol
from src.generation.answers import MockAnswerProvider
from src.retrieval.hybrid import HybridResults
from src.schemas.retrieval import RetrievalMethod
from tests.evaluation.test_production_adapters import hybrid_adapter, hybrid_fixture


@pytest.fixture
def generation_inputs():
    state, lexical = hybrid_fixture()
    payload = json.loads(state.plan.protocol.to_json())
    for arm in payload["arm_configs"]:
        arm["context_token_limit"] = 3000
    payload["limits"]["max_output_tokens"] = 1000
    payload["limits"]["max_model_tokens"] = 4000
    state.plan = replace(
        state.plan, protocol=ProductionProtocol.from_json(json.dumps(payload))
    )
    result = hybrid_adapter(state, lexical).retrieve()
    return state, HybridResults(
        list(result.lexical.results),
        list(result.vector.results),
        list(result.fusion.results),
    )


def run_generation(state, ranking, provider, **opts):
    return generate_offline(
        state.plan,
        "case-1",
        RagArm.HYBRID,
        ranking,
        **(
            {
                "provider": provider,
                "chunks": state.chunks,
                "files": state.files,
                "source_texts": state.texts,
                "runner": state.runner,
                "case_started_ns": 0,
                "max_chars": 20000,
            }
            | opts
        ),
    )


def test_scripted_citations_and_unknown_provider_usage(generation_inputs):
    state, ranking = generation_inputs
    output = run_generation(
        state, ranking, ScriptedAnswerProvider((("Fixture claim.", (0,)),))
    )
    assert output.disposition == "success"
    artifact = output.artifact
    request = json.loads(output.request_json)
    assert str(artifact.answer.answer_id) == request["answer_id"]
    assert str(artifact.query.query_id) == request["query"]["query_id"]
    assert "labels" not in request and "obligations" not in request
    assert all(
        row["hit"]["method"] == RetrievalMethod.RERANKER.value
        for row in request["sources"]
    )
    assert artifact.answer.claims[0].evidence_ids == [
        artifact.context[0].evidence.evidence_id
    ]
    artifact.answer.claims.clear()
    assert len(output.artifact.answer.claims) == 1
    (attempt,) = output.attempts
    assert attempt.physical_receipt.receipt.input_tokens is None
    assert attempt.physical_receipt.receipt.output_tokens is None
    assert attempt.synthetic_tokens[0] > 0
    assert synthetic_token_count("") == 0


def test_mock_provider_and_malformed_claim_fixture(generation_inputs):
    state, ranking = generation_inputs
    assert run_generation(state, ranking, MockAnswerProvider()).disposition == "success"
    rejected = run_generation(
        state, ranking, ScriptedAnswerProvider((("Invalid citation", (99,)),))
    )
    assert rejected.artifact is None
    assert [attempt.outcome for attempt in rejected.attempts] == ["invalid_output"] * 2
    assert (
        rejected.attempts[1].invocation.retry_of
        == rejected.attempts[0].invocation.invocation_id
    )
    assert not any(a.physical_receipt.receipt.accepted for a in rejected.attempts)


def test_deadline_refusal_and_native_boundary(generation_inputs):
    state, ranking = generation_inputs
    state.runner.now = state.plan.budget.case_deadline_ns
    refused = run_generation(state, ranking, MockAnswerProvider())
    assert refused.disposition == "timeout" and refused.attempts == ()
    graph = ranking.fused[0].model_copy(
        update={"method": RetrievalMethod.GRAPH, "raw_score": None}
    )
    with pytest.raises(ValueError):
        run_generation(state, HybridResults([], [], [graph]), MockAnswerProvider())


@pytest.mark.parametrize("mode", ["timeout", "provider_failure", "foreign_answer"])
def test_started_generation_preserves_failure_attempts(
    generation_inputs, monkeypatch, mode
):
    state, ranking = generation_inputs
    original = MockAnswerProvider.generate

    def fail(provider, request):
        if mode == "timeout":
            state.runner.consume(state.plan.budget.generation_deadline_ns + 1)
        if mode == "provider_failure":
            raise OSError("fixture failure")
        return original(provider, request).replace(
            str(request.answer_id), "00000000-0000-0000-0000-000000000000"
        )

    monkeypatch.setattr(MockAnswerProvider, "generate", fail)
    report = run_generation(state, ranking, MockAnswerProvider())
    expected = "invalid_output" if mode == "foreign_answer" else mode
    assert report.disposition == expected
    assert len(report.attempts) == 2 and report.artifact is None
    assert all(attempt.outcome == expected for attempt in report.attempts)
    assert all(
        not attempt.physical_receipt.receipt.accepted for attempt in report.attempts
    )
