"""Bounded source-context retrieval over Member 1's ordered graph occurrences."""

from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from uuid import uuid4

from src.schemas.code import CodeSymbol
from src.schemas.generation import UserQuery
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    RelationKind,
    validate_node,
    validate_relationship,
)
from src.schemas.repository import CommitRef, SourceFile, SourceID, SourceLocation
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalMethod,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)


@dataclass(frozen=True)
class GraphStep:
    """One occurrence and its first discovery path. Positions use producer order."""

    occurrence: int
    parent_occurrence: int | None
    via_node_id: SourceID
    seed: RetrievalResult
    depth: int
    relationship: GraphRelationship
    spans: dict[SourceLocation, SourceID | None]


@dataclass(frozen=True)
class GraphExpansion:
    results: list[RetrievalResult]
    steps: list[GraphStep]


def _overlaps(a: SourceLocation, b: SourceLocation) -> bool:
    """The caller groups locations by file before comparing their lines."""
    return a.start_line <= b.end_line and b.start_line <= a.end_line


def _header(symbol: CodeSymbol) -> SourceLocation:
    loc = symbol.location
    return SourceLocation(
        file_id=loc.file_id, start_line=loc.start_line, end_line=loc.start_line
    )


class GraphRetriever:
    """Read a supplied snapshot; relationships retain their producer's occurrence order."""

    def __init__(
        self,
        revision: CommitRef,
        *,
        chunks: Iterable[CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
        nodes: Mapping[SourceID, GraphNode],
        symbols: Mapping[SourceID, CodeSymbol],
        relationships: Sequence[GraphRelationship],
    ) -> None:
        self._revision = revision
        self._chunks: dict[SourceID, CodeChunk] = {}
        self._by_file: dict[SourceID, list[CodeChunk]] = defaultdict(list)
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                raise ValueError("duplicate chunk ID in graph corpus")
            validate_chunk(chunk, revision, files=files, source_texts=source_texts)
            self._chunks[chunk.chunk_id] = chunk
            self._by_file[chunk.location.file_id].append(chunk)
        for group in self._by_file.values():
            group.sort(
                key=lambda c: (
                    c.location.end_line - c.location.start_line,
                    c.location.start_line,
                    c.chunk_id,
                )
            )

        self._symbols: dict[SourceID, CodeSymbol] = {}
        self._file_symbols: dict[SourceID, list[CodeSymbol]] = defaultdict(list)
        for key, node in nodes.items():
            if key != node.node_id:
                raise ValueError("misindexed graph node")
            file = validate_node(node, files=files, symbols=symbols)
            if file.revision != revision:
                raise ValueError(
                    "graph node belongs to a different repository snapshot"
                )
            if node.kind == "symbol":
                symbol = symbols[key]
                self._symbols[key] = symbol
                self._file_symbols[file.file_id].append(symbol)
        for group_symbols in self._file_symbols.values():
            group_symbols.sort(
                key=lambda s: (
                    s.location.end_line - s.location.start_line,
                    s.location.start_line,
                    s.symbol_id,
                )
            )

        self._edges: list[GraphRelationship] = []
        self._sites: dict[SourceID, list[int]] = defaultdict(list)
        self._adjacent: dict[SourceID, list[int]] = defaultdict(list)
        for i, record in enumerate(relationships):
            edge = GraphRelationship.model_validate(record)
            validate_relationship(edge, nodes=nodes, symbols=symbols, files=files)
            self._edges.append(edge)
            if edge.kind != RelationKind.DEFINES:
                self._sites[edge.site.file_id].append(i)
            self._adjacent[edge.source_id].append(i)
            if edge.target_id is not None and edge.target_id != edge.source_id:
                self._adjacent[edge.target_id].append(i)

    def _anchors(self, location: SourceLocation) -> Iterator[tuple[int, SourceID]]:
        # A direct occurrence wins over the enclosing function's other calls.
        direct = False
        for i in self._sites.get(location.file_id, ()):
            edge = self._edges[i]
            if _overlaps(location, edge.site):
                direct = True
                yield i, edge.source_id
        for symbol in self._file_symbols.get(location.file_id, ()):
            # A whole-definition seed can cover both its header and a nested call.
            anchor = _header(symbol) if direct else symbol.location
            if _overlaps(location, anchor):
                for i in self._adjacent.get(symbol.symbol_id, ()):
                    yield i, symbol.symbol_id

    def _cover(self, span: SourceLocation) -> SourceID | None:
        for chunk in self._by_file.get(span.file_id, ()):
            if (
                chunk.location.start_line <= span.start_line
                and chunk.location.end_line >= span.end_line
            ):
                return chunk.chunk_id
        return None

    def _map_spans(
        self, edge: GraphRelationship
    ) -> dict[SourceLocation, SourceID | None]:
        guards = [condition.location for condition in edge.conditions]
        sites = [*guards, edge.site]
        mapped = {}
        if guards:
            context = SourceLocation(
                file_id=edge.site.file_id,
                start_line=min(s.start_line for s in sites),
                end_line=max(s.end_line for s in sites),
            )
            if (cover := self._cover(context)) is not None:
                mapped[context] = cover
        for node_id in (edge.source_id, edge.target_id):
            if node_id in self._symbols:
                sites.append(_header(self._symbols[node_id]))
        for span in sites:
            mapped[span] = self._cover(span)
        return mapped

    def search(
        self,
        query: UserQuery,
        seeds: Sequence[RetrievalResult],
        *,
        top_k: int = 5,
        max_depth: int = 1,
        max_fanout: int = 4,
        max_expansions: int = 16,
        max_seeds: int = 5,
    ) -> GraphExpansion:
        """Expand one seed run breadth-first. Each hop visits one static occurrence."""
        if query.revision != self._revision:
            raise ValueError("query belongs to a different repository snapshot")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        for name, value in (
            ("max_depth", max_depth),
            ("max_fanout", max_fanout),
            ("max_expansions", max_expansions),
            ("max_seeds", max_seeds),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        validate_retrieval_runs(seeds, chunks=self._chunks)
        for hit in seeds:
            RetrievalResult.model_validate(hit.model_dump())
            if hit.query_id != query.query_id or hit.run_id != seeds[0].run_id:
                raise ValueError("seeds must come from one run for the given query")

        queue = deque()
        seen: set[int] = set()

        def enqueue(
            options: Iterable[tuple[int, SourceID]],
            seed: RetrievalResult,
            depth: int,
            parent: int | None,
        ) -> None:
            if depth > max_depth or max_fanout == 0 or len(seen) >= max_expansions:
                return
            added = 0
            for i, via in options:
                if i in seen:
                    continue
                seen.add(i)
                queue.append((i, via, seed, depth, parent))
                added += 1
                if added == max_fanout or len(seen) == max_expansions:
                    break

        for seed in sorted(seeds, key=lambda r: r.rank)[:max_seeds]:
            enqueue(self._anchors(self._chunks[seed.chunk_id].location), seed, 1, None)

        steps = []
        ranked: dict[SourceID, None] = {}
        while queue:
            i, via, seed, depth, parent = queue.popleft()
            edge = self._edges[i]
            spans = self._map_spans(edge)
            steps.append(
                GraphStep(
                    i, parent, via, seed, depth, edge.model_copy(deep=True), spans
                )
            )
            ranked.update((key, None) for key in spans.values() if key is not None)
            if edge.target_id is not None:
                neighbor = edge.target_id if via == edge.source_id else edge.source_id
                enqueue(
                    ((j, neighbor) for j in self._adjacent[neighbor]),
                    seed,
                    depth + 1,
                    i,
                )

        run_id = uuid4()
        scorer = f"graph-bfs-v1/depth={max_depth}/fanout={max_fanout}/edges={max_expansions}/seeds={max_seeds}"
        results = [
            RetrievalResult(
                query_id=query.query_id,
                run_id=run_id,
                method=RetrievalMethod.GRAPH,
                scorer=scorer,
                rank=rank,
                chunk_id=key,
            )
            for rank, key in enumerate(list(ranked)[:top_k], start=1)
        ]
        validate_retrieval_runs(results, chunks=self._chunks)
        return GraphExpansion(results, steps)
