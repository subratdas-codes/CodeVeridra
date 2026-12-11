"""Exact cosine retrieval for a single validated repository snapshot."""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from heapq import nsmallest
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from src.embeddings.encoder import (
    ChunkEmbedding,
    EncoderSpec,
    TextEncoder,
    Vector,
    cosine_similarity,
    magnitude,
)
from src.schemas.generation import UserQuery
from src.schemas.repository import CommitRef, SourceFile, SourceID
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)

_FORMAT = "exact-cosine-v1"


class _SavedRow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    chunk_id: SourceID
    vector: Vector


class _Snapshot(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    format: Literal["exact-cosine-v1"]
    revision: CommitRef
    encoder: dict[str, str | int]
    rows: list[_SavedRow]


def _check_vector(vector: Sequence[float], spec: EncoderSpec) -> None:
    if len(vector) != spec.dimension:
        raise ValueError("vector dimension differs from encoder specification")
    if not math.isclose(magnitude(vector), 1.0, rel_tol=1e-12):
        raise ValueError("an L2 embedding must be a unit vector")


class ExactVectorIndex:
    """A read-only index built from the complete chunk and embedding batches.

    Rows join by chunk ID. Source mappings are needed only during construction
    or reload; the index retains its own validated chunk and vector mappings.
    """

    def __init__(
        self,
        revision: CommitRef,
        spec: EncoderSpec,
        embeddings: Iterable[ChunkEmbedding],
        *,
        chunks: Iterable[CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
    ) -> None:
        if spec.normalization != "l2":
            raise ValueError("the index requires L2 normalization")
        self._revision = revision
        self._spec = spec
        self._chunks: dict[SourceID, CodeChunk] = {}
        self._vectors: dict[SourceID, Vector] = {}
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                raise ValueError("duplicate chunk ID in corpus")
            validate_chunk(chunk, revision, files=files, source_texts=source_texts)
            self._chunks[chunk.chunk_id] = chunk
        for row in embeddings:
            if row.chunk_id not in self._chunks:
                raise ValueError("embedding has no matching chunk")
            if row.chunk_id in self._vectors:
                raise ValueError("duplicate chunk ID in embeddings")
            if row.spec != spec:
                raise ValueError("embedding encoder specification differs from index")
            _check_vector(row.vector, spec)
            self._vectors[row.chunk_id] = tuple(row.vector)
        if len(self._vectors) != len(self._chunks):
            raise ValueError("chunk is missing its embedding")

    def search(
        self, query: UserQuery, encoder: TextEncoder, *, top_k: int
    ) -> list[RetrievalResult]:
        """Score every row; order by descending cosine then ascending chunk ID."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if query.revision != self._revision:
            raise ValueError("query belongs to a different repository snapshot")
        if encoder.spec != self._spec:
            raise ValueError("query encoder specification differs from index")
        if not self._vectors:
            return []
        direction = encoder.encode_text(query.text)
        _check_vector(direction, self._spec)
        candidates = (
            (-cosine_similarity(direction, vector), chunk_id)
            for chunk_id, vector in self._vectors.items()
        )
        run_id = uuid4()
        scorer = (
            _FORMAT
            + "/"
            + json.dumps(asdict(self._spec), sort_keys=True, separators=(",", ":"))
        )
        results = [
            RetrievalResult(
                query_id=query.query_id,
                run_id=run_id,
                chunk_id=chunk_id,
                method=RetrievalMethod.COSINE,
                scorer=scorer,
                rank=rank,
                raw_score=-negative_score,
            )
            for rank, (negative_score, chunk_id) in enumerate(
                nsmallest(top_k, candidates), start=1
            )
        ]
        validate_retrieval_runs(results, chunks=self._chunks)
        return results

    def to_json(self) -> str:
        """Serialize metadata and ID-labelled rows in deterministic order."""
        return _Snapshot(
            format=_FORMAT,
            revision=self._revision,
            encoder=asdict(self._spec),
            rows=[
                _SavedRow(chunk_id=key, vector=self._vectors[key])
                for key in sorted(self._vectors)
            ],
        ).model_dump_json()

    @classmethod
    def from_json(
        cls,
        data: str | bytes,
        revision: CommitRef,
        spec: EncoderSpec,
        *,
        chunks: Iterable[CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
    ) -> Self:
        """Reload trusted JSON against an independently supplied snapshot and space."""
        saved = _Snapshot.model_validate_json(data)
        if saved.revision != revision:
            raise ValueError("saved index belongs to a different repository snapshot")
        if saved.encoder != asdict(spec):
            raise ValueError("saved encoder specification differs from expected")
        rows = (ChunkEmbedding(row.chunk_id, row.vector, spec) for row in saved.rows)
        return cls(
            revision, spec, rows, chunks=chunks, files=files, source_texts=source_texts
        )
