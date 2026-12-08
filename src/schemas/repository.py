"""Repository snapshots, versioned file identities, and inclusive source spans."""

import hashlib
import json
import re
from collections.abc import Mapping
from io import StringIO
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceID = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{32}$")]


def make_source_id(kind: str, *parts: str | int) -> SourceID:
    """Hash the ordered identity fields. Producers must agree on their order and types."""
    payload = json.dumps([kind, *parts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class CommitRef(BaseModel):
    """A repository snapshot pinned to a full Git object ID."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    repo_id: str = Field(pattern=r"\S")
    commit: str = Field(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")

    def file_id_for(self, path: str) -> SourceID:
        """Derive the file ID using the exact repository-relative path."""
        return make_source_id("file", self.repo_id, self.commit, path)


class SourceFile(BaseModel):
    """A file's ID must match its snapshot and path.

    A collection accepting multiple records must also check that an existing ID
    maps to the same identity fields before inserting or replacing a record.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    file_id: SourceID
    revision: CommitRef
    path: str
    line_count: int = Field(ge=0)

    @field_validator("path")
    @classmethod
    def check_path(cls, path: str) -> str:
        if "\\" in path or "\x00" in path or re.match(r"^[A-Za-z]:", path):
            raise ValueError("expected a repository-relative POSIX path")
        if any(part in {"", ".", ".."} for part in path.split("/")):
            raise ValueError("path contains an empty, dot, or parent component")
        return path

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.file_id != self.revision.file_id_for(self.path):
            raise ValueError("file_id does not match the repository, commit, and path")
        return self


class SourceLocation(BaseModel):
    """One-based, inclusive lines within a version-specific file."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    file_id: SourceID
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def check_line_order(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be at least start_line")
        return self


def validate_location(location: SourceLocation, source_file: SourceFile) -> None:
    """Raise ValueError if the location cannot be cited in the supplied file."""
    if location.file_id != source_file.file_id:
        raise ValueError("location references a different file_id")
    if location.end_line > source_file.line_count:
        raise ValueError("location exceeds the file's line_count")


def read_source_span(
    location: SourceLocation,
    revision: CommitRef,
    *,
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> str:
    """Read inclusive lines from decoded snapshot text indexed by versioned file ID.

    LF, CRLF, and CR delimit lines. Keep every original terminator, including the
    last selected line's terminator if present. A final terminator adds no empty line.
    """
    source_file = files.get(location.file_id)
    if source_file is None:
        raise ValueError("unknown source file")
    validate_location(location, source_file)
    if source_file.revision != revision:
        raise ValueError("source file belongs to a different repository snapshot")
    text = source_texts.get(location.file_id)
    if text is None:
        raise ValueError("source text is unavailable for the pinned file")
    with StringIO(text, newline="") as stream:
        lines = stream.readlines()
    if len(lines) != source_file.line_count:
        raise ValueError("source text line count does not match the pinned file")
    return "".join(lines[location.start_line - 1 : location.end_line])
