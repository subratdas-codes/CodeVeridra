"""Source chunks and per-run rankings for repository retrieval."""

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    make_source_id,
    read_source_span,
)


class RetrievalMethod(StrEnum):
    BM25 = "bm25"
    COSINE = "cosine"
    GRAPH = "graph"
    RERANKER = "reranker"
    RRF = "rrf"


def chunk_id_for(location: SourceLocation, chunker_version: str) -> SourceID:
    return make_source_id(
        "chunk",
        location.file_id,
        location.start_line,
        location.end_line,
        chunker_version,
    )


class CodeChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    chunk_id: SourceID
    location: SourceLocation
    text: str = Field(pattern=r"\S")
    chunker_version: str = Field(pattern=r"\S")

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.chunk_id != chunk_id_for(self.location, self.chunker_version):
            raise ValueError("chunk_id does not match its span and chunker version")
        return self


def validate_chunk(
    chunk: CodeChunk,
    revision: CommitRef,
    *,
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
) -> None:
    expected = read_source_span(
        chunk.location, revision, files=files, source_texts=source_texts
    )
    if chunk.text != expected:
        raise ValueError("chunk text differs from the pinned source span")


class RetrievalResult(BaseModel):
    """Rank 1 is best within this run. The scorer defines the raw score's scale."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    query_id: UUID = Field(strict=False)
    run_id: UUID = Field(strict=False)
    chunk_id: SourceID
    method: RetrievalMethod = Field(strict=False)
    scorer: str = Field(pattern=r"\S")
    rank: int = Field(ge=1)
    raw_score: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_score(self) -> Self:
        if self.raw_score is None:
            if self.method != RetrievalMethod.GRAPH:
                raise ValueError("this retrieval method requires a raw_score")
        elif self.method == RetrievalMethod.COSINE and not -1 <= self.raw_score <= 1:
            raise ValueError("cosine similarity must be between -1 and 1")
        return self


def validate_retrieval_runs(
    results: Iterable[RetrievalResult], *, chunks: Mapping[SourceID, CodeChunk]
) -> None:
    """Check complete run records, including interleaved runs or paginated ranks."""
    metadata: dict[UUID, tuple[UUID, RetrievalMethod, str]] = {}
    ranked_positions: set[tuple[UUID, int]] = set()
    ranked_chunks: set[tuple[UUID, SourceID]] = set()
    for result in results:
        chunk = chunks.get(result.chunk_id)
        if chunk is None or chunk.chunk_id != result.chunk_id:
            raise ValueError("unknown or misindexed chunk")
        signature = (result.query_id, result.method, result.scorer)
        if metadata.setdefault(result.run_id, signature) != signature:
            raise ValueError(
                "inconsistent query, method, or scorer within a retrieval run"
            )
        position = (result.run_id, result.rank)
        entry = (result.run_id, result.chunk_id)
        if position in ranked_positions:
            raise ValueError("duplicate rank within a retrieval run")
        if entry in ranked_chunks:
            raise ValueError("duplicate chunk within a retrieval run")
        ranked_positions.add(position)
        ranked_chunks.add(entry)
