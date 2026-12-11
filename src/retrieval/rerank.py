"""Bounded query–chunk reranking over D4 and D5 outputs."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from sys import float_info
from typing import Protocol
from uuid import uuid4

from src.retrieval.graph_search import GraphExpansion
from src.retrieval.hybrid import HybridResults, tokenize
from src.schemas.generation import UserQuery
from src.schemas.graph import GraphRelationship
from src.schemas.repository import CommitRef, SourceFile, SourceID, validate_location
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)


class PairScorer(Protocol):
    """Return one finite score per chunk in input order; larger scores rank first.

    Adapters enforce their own deadlines and signal operational failures with
    TimeoutError, OSError or RuntimeError. Invalid output fails validation.
    """

    name: str
    version: str

    def score(
        self, query: UserQuery, candidates: Sequence[CodeChunk]
    ) -> Sequence[float]: ...


class FakeScorer:
    """Count distinct D4 tokens shared by the query and each chunk."""

    name = "fake-token-overlap"
    version = "v1"

    def score(self, query: UserQuery, candidates: Sequence[CodeChunk]) -> list[float]:
        terms = set(tokenize(query.text))
        return [float(len(terms.intersection(tokenize(c.text)))) for c in candidates]


@dataclass(frozen=True)
class RerankOutcome:
    """Keep upstream runs and graph steps alongside the new ranking."""

    results: list[RetrievalResult]
    shortlist: tuple[SourceID, ...]
    hybrid: HybridResults | None
    graph: GraphExpansion | None
    fallback_reason: str | None


def _checked_scores(raw: Sequence[float], count: int) -> list[float]:
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes, bytearray, memoryview))
        or len(raw) != count
    ):
        raise ValueError("scorer must return one score per candidate in input order")
    scores = []
    for value in raw:
        if (
            type(value) not in (int, float)
            or not -float_info.max <= value <= float_info.max
        ):
            raise ValueError("reranker scores must be finite numbers")
        scores.append(float(value))
    return scores


class Reranker:
    """Validate the pinned chunk corpus once for repeated shortlist scoring."""

    def __init__(
        self,
        revision: CommitRef,
        *,
        chunks: Iterable[CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
    ) -> None:
        self._revision = revision
        self._files = dict(files)
        self._chunks: dict[SourceID, CodeChunk] = {}
        for chunk in chunks:
            chunk = CodeChunk.model_validate(chunk.model_dump())
            if chunk.chunk_id in self._chunks:
                raise ValueError("duplicate chunk ID in corpus")
            validate_chunk(
                chunk, revision, files=self._files, source_texts=source_texts
            )
            self._chunks[chunk.chunk_id] = chunk

    def _check_graph_steps(
        self,
        query: UserQuery,
        graph: GraphExpansion,
        upstream: Sequence[RetrievalResult],
    ) -> None:
        known = {(hit.run_id, hit.chunk_id): hit for hit in upstream}
        for step in graph.steps:
            seed = RetrievalResult.model_validate(step.seed.model_dump())
            if seed.query_id != query.query_id:
                raise ValueError("graph seed belongs to a different query")
            if known.setdefault((seed.run_id, seed.chunk_id), seed) != seed:
                raise ValueError(
                    "graph seed conflicts with its original retrieval result"
                )
            edge = GraphRelationship.model_validate(step.relationship)
            for span in (edge.site, *step.spans):
                file = self._files.get(span.file_id)
                if file is None or file.revision != query.revision:
                    raise ValueError("graph span is outside the query snapshot")
                validate_location(span, file)
            for condition in edge.conditions:
                validate_location(condition.location, self._files[edge.site.file_id])
            for span, key in step.spans.items():
                if key is None:
                    continue
                chunk = self._chunks.get(key)
                if chunk is None:
                    raise ValueError("graph span references an unknown chunk")
                loc = chunk.location
                if (
                    loc.file_id != span.file_id
                    or loc.start_line > span.start_line
                    or loc.end_line < span.end_line
                ):
                    raise ValueError("mapped chunk does not cover the graph span")
        validate_retrieval_runs(known.values(), chunks=self._chunks)

    def rerank(
        self,
        query: UserQuery,
        scorer: PairScorer,
        *,
        hybrid: HybridResults | None = None,
        graph: GraphExpansion | None = None,
        shortlist_size: int = 10,
        top_k: int = 5,
    ) -> RerankOutcome:
        """Pool by upstream rank, preferring fused hits at ties; score each ID once."""
        if query.revision != self._revision:
            raise ValueError("query belongs to a different repository snapshot")
        for name, value in (("shortlist_size", shortlist_size), ("top_k", top_k)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not all(
            isinstance(part, str) and part.strip()
            for part in (scorer.name, scorer.version)
        ):
            raise ValueError("scorer name and version must be nonblank")
        label = f"{scorer.name}@{scorer.version}"
        fused = hybrid.fused if hybrid else []
        expanded = graph.results if graph else []
        lanes = [(RetrievalMethod.RRF, fused), (RetrievalMethod.GRAPH, expanded)]
        if hybrid:
            lanes.extend(
                (
                    (RetrievalMethod.BM25, hybrid.bm25),
                    (RetrievalMethod.COSINE, hybrid.cosine),
                )
            )
        all_hits = []
        for method, hits in lanes:
            for hit in hits:
                RetrievalResult.model_validate(hit.model_dump())
                if (
                    hit.query_id != query.query_id
                    or hit.method != method
                    or hit.run_id != hits[0].run_id
                ):
                    raise ValueError(
                        "input ranking must be one run for the expected query and method"
                    )
                all_hits.append(hit)
        validate_retrieval_runs(all_hits, chunks=self._chunks)
        if graph:
            self._check_graph_steps(query, graph, all_hits)

        # Stable sort keeps fused-before-graph priority at equal upstream ranks.
        ordered = sorted([*fused, *expanded], key=lambda hit: hit.rank)
        shortlist = tuple(dict.fromkeys(hit.chunk_id for hit in ordered))[
            :shortlist_size
        ]
        if not shortlist:
            return RerankOutcome([], shortlist, hybrid, graph, None)
        candidates = tuple(self._chunks[key] for key in shortlist)
        fallback_reason = None
        try:
            raw = scorer.score(query, candidates)
        except (OSError, RuntimeError) as exc:
            # Keep exception payloads out of results. Adapter timeouts arrive as exceptions.
            fallback_reason = f"{label}: {type(exc).__name__}"
            label = "baseline-reciprocal-position@v1"
            scores = [1 / rank for rank in range(1, len(shortlist) + 1)]
        else:
            scores = _checked_scores(raw, len(shortlist))
        run_id = uuid4()
        ranking = sorted(zip(shortlist, scores, strict=True), key=lambda row: -row[1])
        results = [
            RetrievalResult(
                query_id=query.query_id,
                run_id=run_id,
                chunk_id=key,
                method=RetrievalMethod.RERANKER,
                scorer=label,
                rank=rank,
                raw_score=score,
            )
            for rank, (key, score) in enumerate(ranking[:top_k], start=1)
        ]
        validate_retrieval_runs(results, chunks=self._chunks)
        return RerankOutcome(results, shortlist, hybrid, graph, fallback_reason)
