"""Query, ordered answer claims, and citation handoff contracts."""

from collections.abc import Mapping
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas.evidence import SourceEvidence, validate_evidence
from src.schemas.repository import CommitRef, SourceFile, SourceID


class UserQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    query_id: UUID = Field(strict=False)
    revision: CommitRef
    text: str = Field(pattern=r"\S")


class AnswerClaim(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, revalidate_instances="always"
    )

    text: str = Field(pattern=r"\S")
    evidence_ids: list[SourceID] = Field(default_factory=list)

    @field_validator("evidence_ids")
    @classmethod
    def check_citations(cls, ids: list[SourceID]) -> list[SourceID]:
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate evidence ID within a claim")
        return ids


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, revalidate_instances="always"
    )

    answer_id: UUID = Field(strict=False)
    query_id: UUID = Field(strict=False)
    claims: list[AnswerClaim] = Field(min_length=1)


def validate_answer(
    answer: GeneratedAnswer,
    query: UserQuery,
    *,
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    previous_answer: GeneratedAnswer | None = None,
) -> None:
    """Resolve citations against the query snapshot. Supply the prior version on revision."""
    answer = GeneratedAnswer.model_validate(answer)
    if answer.query_id != query.query_id:
        raise ValueError("answer and query IDs differ")
    if previous_answer is not None:
        if previous_answer.query_id != query.query_id:
            raise ValueError("previous answer is for a different query")
        if previous_answer.answer_id == answer.answer_id:
            raise ValueError("a revised answer requires a new answer_id")
    cited_ids = {
        evidence_id for claim in answer.claims for evidence_id in claim.evidence_ids
    }
    for evidence_id in cited_ids:
        record = evidence.get(evidence_id)
        if record is None or record.evidence_id != evidence_id:
            raise ValueError("unknown or misindexed evidence ID")
        validate_evidence(
            record, query.revision, files=files, source_texts=source_texts
        )
