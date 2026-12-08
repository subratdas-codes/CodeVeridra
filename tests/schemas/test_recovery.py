from uuid import UUID

import pytest
from pydantic import ValidationError

from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import UserQuery
from src.schemas.recovery import (
    EvidenceObligation,
    EvidenceStatus,
    ObligationKind,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryResult,
    validate_obligation,
    validate_recovery_result,
)
from src.schemas.repository import CommitRef, SourceLocation


def obligation(**fields):
    return EvidenceObligation(
        **{
            "obligation_id": UUID(int=4),
            "query_id": UUID(int=1),
            "requirement": "Identify the guard.",
            "kind": "branch_condition",
            **fields,
        }
    )


def attempt(number=1, **fields):
    return RecoveryAttempt(
        **{
            "attempt_no": number,
            "action": "read_source",
            "target": "guard lines",
            **fields,
        }
    )


def outcome(**fields):
    return RecoveryResult(
        **{
            "obligation_id": UUID(int=4),
            "status": "missing",
            "reason": "Still searching.",
            **fields,
        }
    )


@pytest.fixture
def query(source_file):
    return UserQuery(
        query_id=UUID(int=1), revision=source_file.revision, text="What guards send()?"
    )


@pytest.fixture
def citation(full_span):
    return SourceEvidence(evidence_id=evidence_id_for(full_span), location=full_span)


@pytest.mark.parametrize("kind", list(ObligationKind))
def test_obligation_kinds(kind):
    record = obligation(kind=kind.value)
    assert record.kind is kind
    assert record.anchor is None
    assert EvidenceObligation.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "other"},
        {"requirement": " \n"},
        {"obligation_id": "bad"},
        {"query_id": "bad"},
        {"extra": 1},
    ],
)
def test_invalid_obligation(fields):
    with pytest.raises(ValidationError):
        obligation(**fields)


@pytest.mark.parametrize("action", list(RecoveryAction))
def test_attempt_actions(action):
    record = attempt(action=action.value)
    assert record.action is action
    assert RecoveryAttempt.model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize(
    "fields",
    [
        {"action": "retry"},
        {"target": "\t"},
        {"attempt_no": True},
        {"attempt_no": False},
        {"attempt_no": 0},
        {"attempt_no": -1},
        {"attempt_no": 1.0},
        {"attempt_no": "1"},
        {"found_evidence_ids": ["invalid"]},
        {"found_evidence_ids": ["a" * 32, "a" * 32]},
        {"extra": 0},
    ],
)
def test_invalid_attempt(fields):
    with pytest.raises(ValidationError):
        attempt(**fields)


@pytest.mark.parametrize("numbers", [[2], [1, 3], [1, 1], [2, 1]])
def test_nonconsecutive_attempts(numbers):
    with pytest.raises(ValidationError, match="consecutive from 1"):
        outcome(attempts=[attempt(n) for n in numbers])


@pytest.mark.parametrize("status", [EvidenceStatus.MISSING, EvidenceStatus.UNAVAILABLE])
@pytest.mark.parametrize(
    "fields",
    [
        {"reason": None},
        {"reason": "  "},
        {"supporting_evidence_ids": ["a" * 32]},
    ],
)
def test_invalid_open_outcome(status, fields):
    with pytest.raises(ValidationError):
        outcome(status=status, **fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "satisfied"},
        {"status": "partial"},
        {"extra": 1},
        {"obligation_id": "bad"},
        {"status": "satisfied", "supporting_evidence_ids": ["a" * 32, "a" * 32]},
        {"status": "satisfied", "supporting_evidence_ids": ["bad"]},
    ],
)
def test_invalid_result(fields):
    with pytest.raises(ValidationError):
        outcome(**fields)


@pytest.mark.parametrize("status", ["missing", "unavailable"])
def test_open_outcome_retains_partial_finds(query, citation, source_data, status):
    history = [
        attempt(1, found_evidence_ids=[citation.evidence_id]),
        attempt(2, action="check_run_record"),
    ]
    result = outcome(
        status=status, attempts=history, reason="No run record is available."
    )
    assert result.status == EvidenceStatus(status)
    assert result.supporting_evidence_ids == []
    assert RecoveryResult.model_validate_json(result.model_dump_json()) == result
    validate_recovery_result(
        result,
        obligation(kind="runtime_observation"),
        query,
        max_recovery_attempts=2,
        evidence={citation.evidence_id: citation},
        **source_data,
    )


def test_zero_budget_allows_direct_support_or_open_result(query, citation, source_data):
    result = outcome(
        status="satisfied", supporting_evidence_ids=[citation.evidence_id], reason=None
    )
    assert result.attempts == []
    assert result.status is EvidenceStatus.SATISFIED
    for record in [result, outcome()]:
        validate_recovery_result(
            record,
            obligation(anchor=citation.location),
            query,
            max_recovery_attempts=0,
            evidence={citation.evidence_id: citation},
            **source_data,
        )


@pytest.mark.parametrize("budget", [0, 1])
def test_attempts_over_budget(query, source_data, budget):
    with pytest.raises(ValueError, match="budget"):
        validate_recovery_result(
            outcome(attempts=[attempt(), attempt(2)]),
            obligation(),
            query,
            max_recovery_attempts=budget,
            evidence={},
            **source_data,
        )


@pytest.mark.parametrize("budget", [-1, True, 1.5, "1"])
def test_invalid_budget(query, source_data, budget):
    with pytest.raises(ValueError, match="nonnegative integer"):
        validate_recovery_result(
            outcome(),
            obligation(),
            query,
            max_recovery_attempts=budget,
            evidence={},
            **source_data,
        )


def test_satisfied_runtime_observation_rejected(query, citation, source_data):
    result = outcome(
        status="satisfied",
        supporting_evidence_ids=[citation.evidence_id],
        attempts=[
            attempt(
                action="check_run_record", found_evidence_ids=[citation.evidence_id]
            )
        ],
    )
    with pytest.raises(ValueError, match="runtime observation"):
        validate_recovery_result(
            result,
            obligation(kind="runtime_observation"),
            query,
            max_recovery_attempts=1,
            evidence={citation.evidence_id: citation},
            **source_data,
        )


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"obligation_id": UUID(int=9)}, "result and obligation"),
        ({"query_id": UUID(int=9)}, "obligation and query"),
    ],
)
def test_mismatched_ids(query, source_data, fields, message):
    with pytest.raises(ValueError, match=message):
        validate_recovery_result(
            outcome(),
            obligation(**fields),
            query,
            max_recovery_attempts=0,
            evidence={},
            **source_data,
        )


def test_anchor_valid_without_source_text(query, full_span, source_data):
    record = obligation(anchor=full_span)
    assert EvidenceObligation.model_validate_json(record.model_dump_json()) == record
    validate_obligation(record, query, files=source_data["files"])


@pytest.mark.parametrize("issue", ["unknown", "bounds", "commit", "repo"])
def test_invalid_anchor(query, source_file, source_data, issue):
    if issue in {"commit", "repo"}:
        revision = CommitRef(
            commit="2" * 40 if issue == "commit" else query.revision.commit,
            repo_id="other" if issue == "repo" else query.revision.repo_id,
        )
        query = UserQuery(query_id=query.query_id, revision=revision, text=query.text)
    anchor = SourceLocation(
        file_id="a" * 32 if issue == "unknown" else source_file.file_id,
        start_line=1,
        end_line=5 if issue == "bounds" else 1,
    )
    with pytest.raises(ValueError, match="unknown anchor|line_count|snapshot"):
        validate_obligation(
            obligation(anchor=anchor), query, files=source_data["files"]
        )


@pytest.mark.parametrize("role", ["found", "supporting"])
@pytest.mark.parametrize(
    "issue", ["unknown", "misindexed", "bounds", "text", "commit", "repo"]
)
def test_invalid_evidence_handoff(query, source_data, full_span, issue, role):
    if issue == "bounds":
        full_span = SourceLocation(file_id=full_span.file_id, start_line=1, end_line=5)
    citation = SourceEvidence(
        evidence_id=evidence_id_for(full_span), location=full_span
    )
    key = "a" * 32 if issue == "misindexed" else citation.evidence_id
    evidence = {} if issue == "unknown" else {key: citation}
    if issue == "text":
        source_data["source_texts"].clear()
    if issue in {"commit", "repo"}:
        revision = CommitRef(
            commit="2" * 40 if issue == "commit" else query.revision.commit,
            repo_id="other" if issue == "repo" else query.revision.repo_id,
        )
        query = UserQuery(query_id=query.query_id, revision=revision, text=query.text)
    result = (
        outcome(attempts=[attempt(found_evidence_ids=[key])])
        if role == "found"
        else outcome(status="satisfied", supporting_evidence_ids=[key])
    )
    with pytest.raises(
        ValueError, match="unknown or misindexed|snapshot|line_count|unavailable"
    ):
        validate_recovery_result(
            result,
            obligation(),
            query,
            max_recovery_attempts=1,
            evidence=evidence,
            **source_data,
        )


def test_independent_lists_and_handoff_revalidation(query, citation, source_data):
    first, second = outcome(), outcome()
    assert first.attempts is not second.attempts
    assert first.supporting_evidence_ids is not second.supporting_evidence_ids
    first.attempts.extend([attempt(), attempt(2)])
    assert (
        first.attempts[0].found_evidence_ids is not first.attempts[1].found_evidence_ids
    )
    first.attempts[0].found_evidence_ids.extend(
        [citation.evidence_id, citation.evidence_id]
    )
    with pytest.raises(ValidationError, match="duplicate evidence"):
        validate_recovery_result(
            first,
            obligation(),
            query,
            max_recovery_attempts=2,
            evidence={citation.evidence_id: citation},
            **source_data,
        )
