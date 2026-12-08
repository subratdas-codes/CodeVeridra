"""Evidence requirements, recorded recovery attempts, and their reported outcomes."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from src.schemas.evidence import SourceEvidence, validate_evidence
from src.schemas.generation import UserQuery
from src.schemas.repository import (
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)


class ObligationKind(StrEnum):
    SOURCE_DEFINITION = "source_definition"
    CALL_TARGET = "call_target"
    BRANCH_CONDITION = "branch_condition"
    RUNTIME_OBSERVATION = "runtime_observation"


class EvidenceObligation(BaseModel):
    """A question about evidence, optionally anchored to a known source range."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    obligation_id: UUID = Field(strict=False)
    query_id: UUID = Field(strict=False)
    requirement: str = Field(pattern=r"\S")
    kind: ObligationKind = Field(strict=False)
    anchor: SourceLocation | None = None


class RecoveryAction(StrEnum):
    READ_SOURCE = "read_source"
    FOLLOW_GRAPH = "follow_graph"
    SEARCH_CHUNKS = "search_chunks"
    CHECK_RUN_RECORD = "check_run_record"


def _distinct_evidence_ids(ids: list[SourceID]) -> list[SourceID]:
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate evidence ID")
    return ids


_EvidenceIDs = Annotated[list[SourceID], AfterValidator(_distinct_evidence_ids)]


class RecoveryAttempt(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, revalidate_instances="always"
    )

    attempt_no: int = Field(ge=1)
    action: RecoveryAction = Field(strict=False)
    target: str = Field(pattern=r"\S")
    found_evidence_ids: _EvidenceIDs = Field(default_factory=list)


class EvidenceStatus(StrEnum):
    SATISFIED = "satisfied"
    MISSING = "missing"
    UNAVAILABLE = "unavailable"


class RecoveryResult(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, revalidate_instances="always"
    )

    obligation_id: UUID = Field(strict=False)
    status: EvidenceStatus = Field(strict=False)
    attempts: list[RecoveryAttempt] = Field(default_factory=list)
    supporting_evidence_ids: _EvidenceIDs = Field(default_factory=list)
    reason: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        for expected, attempt in enumerate(self.attempts, start=1):
            if attempt.attempt_no != expected:
                raise ValueError("attempt numbers must be consecutive from 1")
        if self.status == EvidenceStatus.SATISFIED:
            if not self.supporting_evidence_ids:
                raise ValueError("a satisfied result requires supporting evidence")
        else:
            if self.supporting_evidence_ids:
                raise ValueError("an open result cannot list supporting evidence")
            if self.reason is None:
                raise ValueError("an open result requires a reason")
        return self


def validate_obligation(
    obligation: EvidenceObligation,
    query: UserQuery,
    *,
    files: Mapping[SourceID, SourceFile],
) -> None:
    """Check the query and any anchor using file metadata, even if source text is unavailable."""
    if obligation.query_id != query.query_id:
        raise ValueError("obligation and query IDs differ")
    if obligation.anchor is not None:
        source_file = files.get(obligation.anchor.file_id)
        if source_file is None:
            raise ValueError("unknown anchor file")
        validate_location(obligation.anchor, source_file)
        if source_file.revision != query.revision:
            raise ValueError("anchor belongs to a different repository snapshot")


def validate_recovery_result(
    result: RecoveryResult,
    obligation: EvidenceObligation,
    query: UserQuery,
    *,
    max_recovery_attempts: int,
    evidence: Mapping[SourceID, SourceEvidence],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> None:
    """Check links, source provenance, and the caller's configured attempt budget.

    Semantic support, no-progress detection, and stopping decisions belong to EERE.
    """
    result = RecoveryResult.model_validate(result)
    if result.obligation_id != obligation.obligation_id:
        raise ValueError("result and obligation IDs differ")
    validate_obligation(obligation, query, files=files)
    if type(max_recovery_attempts) is not int or max_recovery_attempts < 0:
        raise ValueError("max_recovery_attempts must be a nonnegative integer")
    if len(result.attempts) > max_recovery_attempts:
        raise ValueError("recovery attempt budget exceeded")
    if (
        obligation.kind == ObligationKind.RUNTIME_OBSERVATION
        and result.status == EvidenceStatus.SATISFIED
    ):
        raise ValueError("source evidence cannot satisfy a runtime observation")

    referenced_ids = set(result.supporting_evidence_ids)
    for attempt in result.attempts:
        referenced_ids.update(attempt.found_evidence_ids)
    for evidence_id in referenced_ids:
        record = evidence.get(evidence_id)
        if record is None or record.evidence_id != evidence_id:
            raise ValueError("unknown or misindexed evidence ID")
        validate_evidence(
            record, query.revision, files=files, source_texts=source_texts
        )
