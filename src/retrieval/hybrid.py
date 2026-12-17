"""Identifier-aware BM25 and reciprocal rank fusion over one pinned corpus."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from sys import float_info
from uuid import uuid4

from src.embeddings.encoder import TextEncoder
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.generation import UserQuery
from src.schemas.repository import CommitRef, SourceFile, SourceID
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)

_TERM = re.compile(r"\w+|==|!=|<=|>=|->|=>|::|:=|\*\*|//|&&|\|\|")
_BOUNDARY = re.compile(
    r"_+|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
    r"|(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])"
)


def tokenize(text: str) -> list[str]:
    """Keep exact spellings, case-folded names and parts once per source occurrence."""
    tokens = []
    for match in _TERM.finditer(text):
        word = match.group()
        parts = (part.casefold() for part in _BOUNDARY.split(word) if part)
        tokens.extend(dict.fromkeys((word, word.casefold(), *parts)))
    return tokens


@dataclass(frozen=True)
class HybridResults:
    """Original candidate lists and their rank-only fusion."""

    bm25: list[RetrievalResult]
    cosine: list[RetrievalResult]
    fused: list[RetrievalResult]


class BM25Index:
    """Lexical statistics and the validated chunk mapping used at fusion."""

    def __init__(
        self,
        revision: CommitRef,
        *,
        chunks: Iterable[CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        for name, value in (("k1", k1), ("b", b)):
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if b > 1:
            raise ValueError("b must be between 0 and 1")
        self._k1, self._b = float(k1), float(b)
        self._revision = revision
        self._chunks: dict[SourceID, CodeChunk] = {}
        self._lengths: dict[SourceID, int] = {}
        self._postings: dict[str, dict[SourceID, int]] = defaultdict(dict)
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                raise ValueError("duplicate chunk ID in lexical corpus")
            validate_chunk(chunk, revision, files=files, source_texts=source_texts)
            self._chunks[chunk.chunk_id] = chunk
            terms = tokenize(chunk.text)
            self._lengths[chunk.chunk_id] = len(terms)
            for term, frequency in Counter(terms).items():
                self._postings[term][chunk.chunk_id] = frequency
        self._average_length = sum(self._lengths.values()) / max(1, len(self._chunks))

    def _check_request(self, query: UserQuery, top_k: int) -> None:
        if query.revision != self._revision:
            raise ValueError("query belongs to a different repository snapshot")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")

    def _ranking(
        self,
        query: UserQuery,
        scores: Mapping[SourceID, float],
        top_k: int,
        method: RetrievalMethod,
        scorer: str,
    ) -> list[RetrievalResult]:
        ordered = sorted(scores, key=lambda key: (-scores[key], key))
        run_id = uuid4()
        results = [
            RetrievalResult(
                query_id=query.query_id,
                run_id=run_id,
                chunk_id=key,
                method=method,
                scorer=scorer,
                rank=rank,
                raw_score=scores[key],
            )
            for rank, key in enumerate(ordered[:top_k], start=1)
        ]
        validate_retrieval_runs(results, chunks=self._chunks)
        return results

    def search(self, query: UserQuery, *, top_k: int = 5) -> list[RetrievalResult]:
        """Score terms present in both the query and corpus, once per query term."""
        self._check_request(query, top_k)
        scores: dict[SourceID, float] = defaultdict(float)
        count = len(self._chunks)
        # Scale both sides of tf * (k1 + 1) / (tf + k1 * length_factor)
        # by 1 / (k1 + 1) so even a large finite k1 is safe.
        tf_weight = 1 / (1 + self._k1)
        length_weight = self._k1 / (1 + self._k1)
        for term in dict.fromkeys(tokenize(query.text)):
            posting = self._postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log1p((count - df + 0.5) / (df + 0.5))
            for key, frequency in posting.items():
                length_factor = (1 - self._b) + self._b * (
                    self._lengths[key] / self._average_length
                )
                denominator = frequency * tf_weight + length_factor * length_weight
                scores[key] += idf * (frequency / denominator)
        scorer = f"bm25-code-v1/k1={self._k1}/b={self._b}"
        return self._ranking(query, scores, top_k, RetrievalMethod.BM25, scorer)

    def fuse(
        self,
        query: UserQuery,
        bm25: Sequence[RetrievalResult],
        cosine: Sequence[RetrievalResult],
        *,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievalResult]:
        """Fuse one run per method using the supplied ranks, including ranks from pages."""
        self._check_request(query, top_k)
        if type(rrf_k) is not int or not 0 <= rrf_k <= float_info.max:
            raise ValueError(
                "rrf_k must be a nonnegative integer in the finite float range"
            )
        validate_retrieval_runs((*bm25, *cosine), chunks=self._chunks)
        scores: dict[SourceID, float] = defaultdict(float)
        for method, hits in (
            (RetrievalMethod.BM25, bm25),
            (RetrievalMethod.COSINE, cosine),
        ):
            for hit in hits:
                # model_copy(update=...) can bypass field validation on a frozen record.
                RetrievalResult.model_validate(hit.model_dump())
                if hit.query_id != query.query_id or hit.method != method:
                    raise ValueError(
                        "input ranking has a different query or retrieval method"
                    )
                if hit.run_id != hits[0].run_id:
                    raise ValueError("each input ranking must contain a single run")
                scores[hit.chunk_id] += 1 / (rrf_k + hit.rank)
        return self._ranking(
            query, scores, top_k, RetrievalMethod.RRF, f"rrf-v1/k={rrf_k}"
        )

    def hybrid_search(
        self,
        query: UserQuery,
        vector_index: ExactVectorIndex,
        encoder: TextEncoder,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> HybridResults:
        """Retrieve top_k candidates per method and return up to top_k fused hits."""
        lexical = self.search(query, top_k=top_k)
        vector = vector_index.search(query, encoder, top_k=top_k)
        fused = self.fuse(query, lexical, vector, top_k=top_k, rrf_k=rrf_k)
        return HybridResults(lexical, vector, fused)
