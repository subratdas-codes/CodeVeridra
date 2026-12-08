from uuid import UUID

import pytest
from pydantic import ValidationError

from src.schemas.evaluation import EvaluationResult, MetricKind


def evaluation(**fields):
    return EvaluationResult(
        **{
            "answer_id": UUID(int=3),
            "metric": "citation_support_rate",
            "protocol": "manual-source-check-v1",
            **fields,
        }
    )


@pytest.mark.parametrize("metric", list(MetricKind))
@pytest.mark.parametrize(
    ("passed", "total", "rate"), [(0, 3, 0.0), (1, 4, 0.25), (3, 3, 1.0)]
)
def test_measured_rate_and_round_trip(metric, passed, total, rate):
    record = evaluation(metric=metric.value, passed=passed, total=total)
    assert record.metric is metric
    assert record.protocol == "manual-source-check-v1"
    assert record.rate == rate
    assert isinstance(record.rate, float)
    assert "rate" not in record.model_dump()
    restored = EvaluationResult.model_validate_json(record.model_dump_json())
    assert restored == record
    assert restored.rate == rate


@pytest.mark.parametrize(
    "counts", [{}, {"passed": None, "total": None}, {"passed": 0, "total": 0}]
)
def test_no_rate_without_denominator(counts):
    record = evaluation(reason="No cited claims were assessed.", **counts)
    assert record.rate is None
    assert EvaluationResult.model_validate_json(record.model_dump_json()).rate is None


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"passed": 0, "total": 0},
        {"reason": " \n"},
        {"passed": 0, "reason": "Unmeasured"},
        {"total": 3, "reason": "Unmeasured"},
        {"passed": 1, "total": 0, "reason": "No items"},
        {"passed": 4, "total": 3},
        {"passed": -1, "total": 3},
        {"passed": 0, "total": -1},
        {"passed": False, "total": 3},
        {"passed": 0, "total": True},
        {"passed": "1", "total": 3},
        {"passed": 1, "total": 3.0},
        {"passed": 1, "total": 3, "reason": "   "},
    ],
)
def test_invalid_measurement(fields):
    with pytest.raises(ValidationError):
        evaluation(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"rate": 0.5},
        {"score": 1},
        {"extra": 1},
        {"metric": "accuracy"},
        {"protocol": "\t"},
        {"answer_id": "bad"},
    ],
)
def test_invalid_evaluation_fields(fields):
    with pytest.raises(ValidationError):
        evaluation(passed=1, total=3, **fields)
