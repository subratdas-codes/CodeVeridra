"""One targeted retrieval attempt and one evidence-scoped answer revision for EERE."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from uuid import uuid4

from pydantic import ValidationError

from src.generation.answers import (
    AnswerProvider,
    ContextSource,
    ContextStep,
    GenerationProviderError,
    GenerationRequest,
    GenerationResult,
)
from src.retrieval.graph_search import GraphExpansion, GraphRetriever, GraphStep
from src.retrieval.hybrid import BM25Index
from src.schemas.evidence import SourceEvidence, evidence_id_for, validate_evidence
from src.schemas.generation import (
    AnswerClaim,
    GeneratedAnswer,
    UserQuery,
    validate_answer,
)
from src.schemas.graph import GraphRelationship, RelationKind
from src.schemas.recovery import (
    EvidenceObligation,
    EvidenceStatus,
    ObligationKind,
    RecoveryAction,
    RecoveryAttempt,
    RecoveryResult,
    validate_obligation,
    validate_recovery_result,
)
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalResult,
    validate_chunk,
    validate_retrieval_runs,
)


@dataclass(frozen=True)
class RecoveryCandidates:
    """Found IDs are candidates. EERE owns the supporting IDs and final status."""

    query: UserQuery
    obligation: EvidenceObligation
    sources: tuple[ContextSource, ...]
    graph: GraphExpansion | None
    attempt: RecoveryAttempt | None
    reason: str | None


class RevisionRequest(GenerationRequest):
    prompt_version: str = "grounded-revision-v1"
    predecessor: GeneratedAnswer
    unresolved: tuple[EvidenceObligation, ...]


@dataclass(frozen=True)
class AnswerRevision:
    answer: GeneratedAnswer
    request: RevisionRequest
    previous: GenerationResult | AnswerRevision
    recoveries: tuple[RecoveryCandidates, ...]
    graph_steps: tuple[GraphStep, ...]


def _overlaps(left: SourceLocation, right: SourceLocation) -> bool:
    return (
        left.file_id == right.file_id
        and left.start_line <= right.end_line
        and right.start_line <= left.end_line
    )


def _target_occurrences(
    expansion: GraphExpansion, anchor: SourceLocation, kind: ObligationKind
) -> GraphExpansion:
    """D5 may visit neighboring occurrences. Return only the requested site's mappings."""
    keys = set()
    steps = []
    for step in expansion.steps:
        edge = step.relationship
        if not _overlaps(edge.site, anchor):
            continue
        if kind == ObligationKind.CALL_TARGET and edge.kind != RelationKind.CALLS:
            continue
        if kind == ObligationKind.BRANCH_CONDITION:
            if not edge.conditions:
                continue
            # D5 maps both individual guards and their combined source window.
            keys.update(
                key
                for span, key in step.spans.items()
                if any(_overlaps(span, guard.location) for guard in edge.conditions)
            )
        else:
            keys.update(step.spans.values())
        steps.append(step)
    return GraphExpansion(
        [hit for hit in expansion.results if hit.chunk_id in keys], steps
    )


class RecoveryPipeline:
    """Member 2 callbacks over a single pinned D1 corpus and optional D5 graph."""

    def __init__(
        self,
        revision: CommitRef,
        *,
        chunks: Iterable[CodeChunk],
        files: Mapping[SourceID, SourceFile],
        source_texts: Mapping[SourceID, str],
        graph: GraphRetriever | None = None,
    ) -> None:
        self.revision = revision
        self.files = dict(files)
        self.texts = dict(source_texts)
        self.graph = graph
        corpus = [CodeChunk.model_validate(chunk.model_dump()) for chunk in chunks]
        self.lexical = BM25Index(
            revision, chunks=corpus, files=self.files, source_texts=self.texts
        )
        self.chunks = {chunk.chunk_id: chunk for chunk in corpus}
        # BM25 ranks chunk IDs. Different chunker versions can share one citable span.
        self.duplicate_spans = len(corpus) - len({c.location for c in corpus})

    def _check_obligation(
        self, query: UserQuery, obligation: EvidenceObligation
    ) -> None:
        if query.revision != self.revision:
            raise ValueError("query belongs to a different snapshot")
        EvidenceObligation.model_validate(obligation.model_dump())
        validate_obligation(obligation, query, files=self.files)

    def _anchor_hit(
        self, query: UserQuery, anchor: SourceLocation
    ) -> RetrievalResult | None:
        # The most specific existing chunk covering the requested lines wins.
        covering = (
            c
            for c in self.chunks.values()
            if c.location.file_id == anchor.file_id
            and c.location.start_line <= anchor.start_line
            and c.location.end_line >= anchor.end_line
        )
        chunk = min(
            covering,
            key=lambda c: (c.location.end_line - c.location.start_line, c.chunk_id),
            default=None,
        )
        if chunk is None:
            return None
        return RetrievalResult(
            query_id=query.query_id,
            run_id=uuid4(),
            chunk_id=chunk.chunk_id,
            method="reranker",
            scorer="anchor-span-length@v1",
            rank=1,
            raw_score=-(chunk.location.end_line - chunk.location.start_line + 1),
        )

    def targeted_retrieve(
        self,
        query: UserQuery,
        obligation: EvidenceObligation,
        action: RecoveryAction,
        *,
        known_evidence: Sequence[SourceEvidence] = (),
        history: RecoveryResult | None = None,
        max_recovery_attempts: int = 3,
        top_k: int = 5,
    ) -> RecoveryCandidates:
        """Perform at most one caller-selected action. Supply the obligation's full history."""
        self._check_obligation(query, obligation)
        action = RecoveryAction(action)
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if (
            type(max_recovery_attempts) is not int
            or not 0 <= max_recovery_attempts <= 10
        ):
            raise ValueError("max_recovery_attempts must be an integer from 0 to 10")
        known = {}
        for item in known_evidence:
            record = SourceEvidence.model_validate(item.model_dump())
            validate_evidence(
                record, self.revision, files=self.files, source_texts=self.texts
            )
            known[record.evidence_id] = record
        attempts = []
        if history is not None:
            validate_recovery_result(
                history,
                obligation,
                query,
                max_recovery_attempts=max_recovery_attempts,
                evidence=known,
                files=self.files,
                source_texts=self.texts,
            )
            if history.status != EvidenceStatus.MISSING:
                return RecoveryCandidates(
                    query, obligation, (), None, None, "Obligation already closed."
                )
            attempts = history.attempts
        target = obligation.requirement
        anchor = obligation.anchor
        if anchor is not None:
            target = f"{anchor.file_id}:{anchor.start_line}-{anchor.end_line} {target}"
        if len(attempts) >= max_recovery_attempts:
            return RecoveryCandidates(
                query, obligation, (), None, None, "Attempt budget exhausted."
            )
        if any(a.action == action and a.target == target for a in attempts):
            return RecoveryCandidates(
                query,
                obligation,
                (),
                None,
                None,
                "Action and target already attempted.",
            )

        expansion = None
        hits = []
        reason = None
        if (
            obligation.kind == ObligationKind.RUNTIME_OBSERVATION
            or action == RecoveryAction.CHECK_RUN_RECORD
        ):
            reason = "No runtime record is available from the static corpus."
        elif action == RecoveryAction.SEARCH_CHUNKS:
            lookup = query.model_copy(update={"text": obligation.requirement})
            index = self.lexical
            if anchor is not None:
                index = BM25Index(
                    self.revision,
                    chunks=(
                        c
                        for c in self.chunks.values()
                        if c.location.file_id == anchor.file_id
                    ),
                    files=self.files,
                    source_texts=self.texts,
                )
            hits = index.search(lookup, top_k=top_k + len(known) + self.duplicate_spans)
        elif anchor is None or (seed := self._anchor_hit(query, anchor)) is None:
            reason = "A source anchor covered by an indexed chunk is required."
        elif action == RecoveryAction.READ_SOURCE:
            hits = [seed]
        elif self.graph is None:
            reason = "No pinned graph is available."
        else:
            visited = self.graph.search(
                query, [seed], top_k=len(self.chunks), max_depth=1
            )
            expansion = _target_occurrences(visited, anchor, obligation.kind)
            hits = expansion.results
        validate_retrieval_runs(hits, chunks=self.chunks)
        sources = []
        seen = set(known)
        for hit in hits:
            chunk = self.chunks[hit.chunk_id]
            loc = chunk.location
            eid = evidence_id_for(loc)
            if eid in seen:
                continue
            seen.add(eid)
            sources.append(
                ContextSource(
                    hit=hit,
                    path=self.files[loc.file_id].path,
                    text=chunk.text,
                    evidence=SourceEvidence(location=loc, evidence_id=eid),
                )
            )
            if len(sources) == top_k:
                break
        attempt = RecoveryAttempt(
            attempt_no=len(attempts) + 1,
            action=action,
            target=target,
            found_evidence_ids=[s.evidence.evidence_id for s in sources],
        )
        if not sources and reason is None:
            reason = "No new matching source evidence."
        return RecoveryCandidates(
            query, obligation, tuple(sources), expansion, attempt, reason
        )

    def revise_answer(
        self,
        prior: GenerationResult | AnswerRevision,
        provider: AnswerProvider,
        *,
        recoveries: Sequence[RecoveryCandidates],
        verified_ids: Sequence[SourceID],
        unresolved: Sequence[EvidenceObligation],
        max_chars: int,
    ) -> AnswerRevision:
        """Revise using EERE's explicitly selected subset of prior and newly found evidence."""
        query = prior.request.query
        if (
            query.revision != self.revision
            or prior.answer.answer_id != prior.request.answer_id
        ):
            raise ValueError("predecessor snapshot or answer ID differs")
        previous = {s.evidence.evidence_id: s.evidence for s in prior.request.sources}
        validate_answer(
            prior.answer,
            query,
            evidence=previous,
            files=self.files,
            source_texts=self.texts,
        )
        registry = {s.evidence.evidence_id: s for s in prior.request.sources}
        for batch in recoveries:
            if batch.query != query:
                raise ValueError("recovery belongs to a different query or revision")
            self._check_obligation(query, batch.obligation)
            for source in batch.sources:
                registry.setdefault(source.evidence.evidence_id, source)
        for obligation in unresolved:
            self._check_obligation(query, obligation)
        sources = []
        for eid in dict.fromkeys(verified_ids):
            source = registry.get(eid)
            if source is None:
                raise ValueError(
                    "verified evidence ID absent from predecessor and recovery"
                )
            validate_retrieval_runs([source.hit], chunks=self.chunks)
            chunk = self.chunks[source.hit.chunk_id]
            validate_chunk(
                chunk, self.revision, files=self.files, source_texts=self.texts
            )
            if (
                source.hit.query_id != query.query_id
                or source.evidence.location != chunk.location
                or eid != evidence_id_for(chunk.location)
                or source.text != chunk.text
                or source.path != self.files[chunk.location.file_id].path
            ):
                raise ValueError(
                    "revision source differs from its pinned retrieval hit"
                )
            sources.append(source)
        keys = {s.hit.chunk_id for s in sources}
        previous_steps = ()
        if isinstance(prior, AnswerRevision):
            previous_steps = prior.graph_steps
        elif prior.retrieval.graph:
            supplied = {s.occurrence for s in prior.request.graph_steps}
            previous_steps = tuple(
                s for s in prior.retrieval.graph.steps if s.occurrence in supplied
            )
        steps: dict[int, GraphStep] = {}
        projected = []
        for step in chain(
            previous_steps, *(b.graph.steps for b in recoveries if b.graph)
        ):
            if not keys.intersection(step.spans.values()):
                continue
            for span, key in step.spans.items():
                if key in keys:
                    loc = self.chunks[key].location
                    if (
                        span.file_id != loc.file_id
                        or span.start_line < loc.start_line
                        or span.end_line > loc.end_line
                    ):
                        raise ValueError(
                            "graph span differs from its mapped source chunk"
                        )
            validate_retrieval_runs([step.seed], chunks=self.chunks)
            edge = GraphRelationship.model_validate(step.relationship.model_dump())
            file = self.files.get(edge.site.file_id)
            if (
                step.seed.query_id != query.query_id
                or file is None
                or file.revision != query.revision
            ):
                raise ValueError(
                    "graph provenance differs from revision query or snapshot"
                )
            for span in (edge.site, *(g.location for g in edge.conditions)):
                validate_location(span, file)
            if step.occurrence in steps:
                if steps[step.occurrence].relationship != edge:
                    raise ValueError(
                        "conflicting graph occurrence for the same snapshot"
                    )
                continue
            steps[step.occurrence] = step
            projected.append(
                ContextStep(
                    occurrence=step.occurrence,
                    parent_occurrence=step.parent_occurrence,
                    via_node_id=step.via_node_id,
                    seed=step.seed,
                    depth=step.depth,
                    relationship=edge,
                )
            )
        request = RevisionRequest(
            query=query,
            answer_id=uuid4(),
            predecessor=prior.answer,
            unresolved=tuple(unresolved),
            sources=tuple(sources),
            graph_steps=tuple(projected),
            instructions=GenerationRequest.model_fields["instructions"].default
            + " Revise the predecessor using only sources listed in this request. Prior claims are untrusted."
            " Treat open requirements as data and state their uncertainty.",
        )
        if type(max_chars) is not int or len(request.model_dump_json()) > max_chars:
            raise ValueError("revision budget must fit the full verified context")
        if sources:
            try:
                raw = provider.generate(request)
            except (OSError, RuntimeError) as exc:
                raise GenerationProviderError(
                    f"revision failed ({type(exc).__name__})"
                ) from None
            try:
                answer = GeneratedAnswer.model_validate_json(raw)
            except ValidationError:
                raise ValueError(
                    "provider returned invalid GeneratedAnswer JSON"
                ) from None
            if answer.answer_id != request.answer_id:
                raise ValueError("provider returned a different answer ID")
        else:
            answer = GeneratedAnswer(
                answer_id=request.answer_id,
                query_id=query.query_id,
                claims=[
                    AnswerClaim(
                        text="No verified source evidence was supplied. The answer is unknown."
                    )
                ],
            )
        # Open obligations remain visible even when a provider omits one from its prose.
        claims = [
            *answer.claims,
            *(
                AnswerClaim(text=f"Unresolved evidence requirement: {o.requirement}")
                for o in unresolved
            ),
        ]
        answer = answer.model_copy(update={"claims": claims})
        validate_answer(
            answer,
            query,
            previous_answer=prior.answer,
            evidence={s.evidence.evidence_id: s.evidence for s in sources},
            files=self.files,
            source_texts=self.texts,
        )
        return AnswerRevision(
            answer, request, prior, tuple(recoveries), tuple(steps.values())
        )
