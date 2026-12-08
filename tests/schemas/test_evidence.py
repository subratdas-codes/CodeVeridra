import pytest
from pydantic import ValidationError

from src.schemas.evidence import SourceEvidence, evidence_id_for, validate_evidence
from src.schemas.repository import CommitRef, SourceLocation


def test_evidence_identity_and_json(source_file, source_data):
    span = SourceLocation(file_id=source_file.file_id, start_line=2, end_line=4)
    record = SourceEvidence(evidence_id=evidence_id_for(span), location=span)
    assert record.evidence_id == "cbbf43c14ad8e815213bc64791ea3bb7"
    restored = SourceEvidence.model_validate_json(record.model_dump_json())
    assert restored == record
    validate_evidence(restored, source_file.revision, **source_data)


@pytest.mark.parametrize(
    "changes", [{"evidence_id": "bad"}, {"evidence_id": "f" * 32}, {"unexpected": 1}]
)
def test_invalid_evidence_fields(full_span, changes):
    data = {"evidence_id": evidence_id_for(full_span), "location": full_span}
    with pytest.raises(ValidationError):
        SourceEvidence(**{**data, **changes})


@pytest.mark.parametrize(
    ("field", "value"), [("start_line", 0), ("start_line", 5), ("end_line", False)]
)
def test_invalid_span(full_span, field, value):
    with pytest.raises(ValidationError):
        SourceEvidence(
            evidence_id=evidence_id_for(full_span),
            location={**full_span.model_dump(), field: value},
        )


@pytest.mark.parametrize(
    ("repo", "commit"), [("other", "1" * 40), ("demo/payments", "2" * 40)]
)
def test_snapshot_mismatch(full_span, source_data, repo, commit):
    record = SourceEvidence(evidence_id=evidence_id_for(full_span), location=full_span)
    with pytest.raises(ValueError, match="snapshot"):
        validate_evidence(record, CommitRef(repo_id=repo, commit=commit), **source_data)


@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("file", "unknown source file"),
        ("text", "unavailable"),
        ("truncated", "line count"),
        ("bounds", "line_count"),
        ("indexed", "different file_id"),
    ],
)
def test_unavailable_span(source_file, full_span, source_data, issue, message):
    if issue == "file":
        source_data["files"].clear()
    elif issue == "text":
        source_data["source_texts"].clear()
    elif issue == "truncated":
        source_data["source_texts"][source_file.file_id] = "one\n"
    elif issue == "bounds":
        full_span = SourceLocation(
            file_id=source_file.file_id, start_line=5, end_line=5
        )
    else:
        full_span = SourceLocation(file_id="a" * 32, start_line=1, end_line=1)
        source_data["files"][full_span.file_id] = source_file
    record = SourceEvidence(evidence_id=evidence_id_for(full_span), location=full_span)
    with pytest.raises(ValueError, match=message):
        validate_evidence(record, source_file.revision, **source_data)
