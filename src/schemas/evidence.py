"""Citable static source spans at a pinned repository commit."""

from collections.abc import Mapping
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    make_source_id,
    read_source_span,
)


def evidence_id_for(location: SourceLocation) -> SourceID:
    return make_source_id(
        "evidence", location.file_id, location.start_line, location.end_line
    )


class SourceEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    evidence_id: SourceID
    location: SourceLocation

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.evidence_id != evidence_id_for(self.location):
            raise ValueError("evidence_id does not match its source span")
        return self


def validate_evidence(
    evidence: SourceEvidence,
    revision: CommitRef,
    *,
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> None:
    """Check that a citation can be read at this snapshot. Claim review is separate."""
    read_source_span(
        evidence.location, revision, files=files, source_texts=source_texts
    )
