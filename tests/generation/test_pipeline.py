"""Member 2 recovery callbacks using the shared, synthetic billing snapshot."""

from dataclasses import replace
from unittest.mock import Mock
from uuid import UUID

import pytest

from src.embeddings.encoder import FakeEncoder
from src.generation.answers import (
    GenerationProviderError,
    MockAnswerProvider,
    generate_answer,
)
from src.generation.pipeline import RecoveryPipeline
from src.retrieval.chunking import chunk_file
from src.retrieval.graph_search import GraphRetriever
from src.retrieval.hybrid import BM25Index
from src.retrieval.rerank import FakeScorer, Reranker
from src.retrieval.vector_search import ExactVectorIndex
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer
from src.schemas.recovery import RecoveryResult, validate_recovery_result
from src.schemas.repository import read_source_span
from src.schemas.retrieval import chunk_id_for

pytest_plugins = ("tests.integration.test_shared_contracts",)


@pytest.fixture
def setup(billing, sources, call, graph, query):
    text = sources["source_texts"][billing.file_id]
    corpus = chunk_file(billing, text, chunk_size=1, overlap=0)
    window = next(
        c
        for c in chunk_file(billing, text, chunk_size=3, overlap=2)
        if c.location.start_line == 2
    )
    corpus.append(window)
    chunks = {c.chunk_id: c for c in corpus}
    # Only the call made it into the initial retrieval pool.
    initial = [next(c for c in corpus if c.location == call.site)]
    encoder = FakeEncoder()
    vector = ExactVectorIndex(
        query.revision,
        encoder.spec,
        encoder.encode_chunks(initial),
        chunks=initial,
        **sources,
    )
    hybrid = BM25Index(query.revision, chunks=initial, **sources).hybrid_search(
        query, vector, encoder
    )
    ranked = Reranker(query.revision, chunks=corpus, **sources).rerank(
        query, FakeScorer(), hybrid=hybrid
    )

    def draft(request):
        return GeneratedAnswer(
            answer_id=request.answer_id,
            query_id=query.query_id,
            claims=[
                AnswerClaim(
                    text="The source contains send().",
                    evidence_ids=[request.sources[0].evidence.evidence_id],
                ),
                AnswerClaim(
                    text="The enclosing guards and last execution are unknown."
                ),
            ],
        ).model_dump_json()

    prior = generate_answer(
        query, ranked, Mock(generate=draft), chunks=chunks, **sources, max_chars=6000
    )
    retriever = GraphRetriever(
        query.revision,
        chunks=corpus,
        source_texts=sources["source_texts"],
        **graph,
        relationships=[call],
    )
    pipeline = RecoveryPipeline(
        query.revision, chunks=corpus, **sources, graph=retriever
    )
    return pipeline, prior


def recover(setup, obligation, action="follow_graph", **options):
    pipeline, prior = setup
    return pipeline.targeted_retrieve(
        prior.request.query, obligation, action, **options
    )


def revise(setup, batches, ids, unresolved=(), provider=None, **options):
    pipeline, prior = setup
    return pipeline.revise_answer(
        prior,
        provider or MockAnswerProvider(),
        recoveries=batches,
        verified_ids=ids,
        unresolved=unresolved,
        **({"max_chars": 16000} | options),
    )


def test_d1_to_d8_nested_guards(setup, obligations, query, sources):
    pipeline, prior = setup
    branch, runtime = obligations
    old = prior.request.sources[0].evidence
    assert old.location.start_line == old.location.end_line == 4
    assert "unknown" in prior.answer.claims[1].text
    batch = recover(setup, branch, known_evidence=[old], top_k=1)
    (found,) = batch.sources
    assert batch.reason is None and batch.attempt.attempt_no == 1
    assert (
        found.path,
        found.evidence.location.start_line,
        found.evidence.location.end_line,
    ) == ("billing.py", 2, 4)
    assert found.text == read_source_span(
        found.evidence.location, query.revision, **sources
    )
    assert found.evidence.evidence_id == evidence_id_for(found.evidence.location)
    assert found.hit.run_id != prior.request.sources[0].hit.run_id
    assert batch.graph.steps[0].seed.run_id != found.hit.run_id
    # Substitute Kamlesh's decision for this fixture only.
    accepted = RecoveryResult(
        obligation_id=branch.obligation_id,
        status="satisfied",
        attempts=[batch.attempt],
        supporting_evidence_ids=[found.evidence.evidence_id],
    )
    validate_recovery_result(
        accepted,
        branch,
        query,
        max_recovery_attempts=1,
        evidence={found.evidence.evidence_id: found.evidence},
        **sources,
    )
    revised = revise(
        setup,
        [batch, batch],
        [*accepted.supporting_evidence_ids, old.evidence_id, old.evidence_id],
        [runtime],
    )
    assert (
        revised.previous is prior and revised.answer.answer_id != prior.answer.answer_id
    )
    assert revised.answer.query_id == query.query_id
    assert len(revised.request.sources) == 2
    assert (
        revised.request.predecessor == prior.answer
        and revised.request.unresolved == (runtime,)
    )
    assert len(revised.request.graph_steps) == 1
    guard, unknown, pending = revised.answer.claims
    assert "ready (true) then approved (true)" in guard.text
    assert guard.evidence_ids == accepted.supporting_evidence_ids
    assert "unknown" in unknown.text and not unknown.evidence_ids
    assert runtime.requirement in pending.text and not pending.evidence_ids
    again = revise((pipeline, revised), [], [found.evidence.evidence_id], [runtime])
    assert again.request.graph_steps == revised.request.graph_steps
    assert again.answer.answer_id != revised.answer.answer_id


@pytest.mark.parametrize(
    "action", ["read_source", "search_chunks", "follow_graph", "check_run_record"]
)
def test_runtime_obligation_returns_unavailable(setup, obligations, action):
    result = recover(setup, obligations[1], action)
    assert "runtime record" in result.reason and not result.sources
    assert result.attempt.found_evidence_ids == []


def test_repeated_request_history_and_direct_read(setup, obligations):
    branch, _ = obligations
    first = recover(setup, branch, "read_source")
    assert first.sources[0].evidence.location == branch.anchor
    history = RecoveryResult(
        obligation_id=branch.obligation_id,
        status="missing",
        reason="Need guards",
        attempts=[first.attempt],
    )
    known = [s.evidence for s in first.sources]
    for budget, reason in [(1, "budget"), (2, "already attempted")]:
        stopped = recover(
            setup,
            branch,
            "read_source",
            history=history,
            known_evidence=known,
            max_recovery_attempts=budget,
        )
        assert stopped.attempt is None and reason in stopped.reason
    second = recover(
        setup, branch, history=history, known_evidence=known, max_recovery_attempts=2
    )
    assert second.attempt.attempt_no == 2
    assert not set(second.attempt.found_evidence_ids).intersection(
        first.attempt.found_evidence_ids
    )
    no_new = recover(setup, branch, "read_source", known_evidence=known)
    assert not no_new.sources and "No new" in no_new.reason
    closed = RecoveryResult.model_validate(
        history.model_dump() | {"status": "unavailable"}
    )
    assert recover(setup, branch, history=closed, known_evidence=known).attempt is None
    with pytest.raises(ValueError, match="evidence ID"):
        recover(setup, branch, history=history)


@pytest.mark.parametrize("anchored", [True, False])
def test_lexical_lookup_and_no_match(setup, obligations, anchored):
    obligation = obligations[0]
    for term in ["approved", "unfindable987"]:
        request = obligation.model_copy(
            update={
                "requirement": term,
                "anchor": obligation.anchor if anchored else None,
            }
        )
        batch = recover(setup, request, "search_chunks", top_k=1)
        if term == "approved":
            assert (
                "approved" in batch.sources[0].text
                and batch.sources[0].hit.method == "bm25"
            )
        else:
            assert batch.reason and not batch.sources


@pytest.mark.parametrize(
    "branch", ["no anchor", "no graph", "empty corpus", "zero budget"]
)
def test_unavailable(setup, obligations, sources, branch):
    pipe, prior = setup
    o = obligations[0]
    if branch == "no anchor":
        o = o.model_copy(update={"anchor": None})
    if branch in ("no graph", "empty corpus"):
        pipe = RecoveryPipeline(
            pipe.revision,
            chunks=pipe.chunks.values() if branch == "no graph" else [],
            **sources,
        )
    batch = recover(
        (pipe, prior), o, max_recovery_attempts=0 if branch == "zero budget" else 3
    )
    assert not batch.sources and batch.reason
    assert (batch.attempt is None) == (branch == "zero budget")


@pytest.mark.parametrize(
    "options",
    [
        {"top_k": 0},
        {"top_k": True},
        {"max_recovery_attempts": -1},
        {"max_recovery_attempts": 11},
        {"max_recovery_attempts": False},
    ],
)
def test_invalid_limits(setup, obligations, options):
    with pytest.raises(ValueError):
        recover(setup, obligations[0], **options)


@pytest.mark.parametrize("field,value", [("commit", "2" * 40), ("repo_id", "other")])
def test_foreign_query_anchor_and_evidence(setup, obligations, query, field, value):
    pipe, prior = setup
    foreign = query.revision.model_copy(update={field: value})
    other = query.model_copy(update={"revision": foreign})
    o = obligations[0]
    with pytest.raises(ValueError, match="snapshot"):
        pipe.targeted_retrieve(other, o, "read_source")
    foreign_span = o.anchor.model_copy(
        update={"file_id": foreign.file_id_for("billing.py")}
    )
    foreign_citation = SourceEvidence(
        evidence_id=evidence_id_for(foreign_span), location=foreign_span
    )
    with pytest.raises(ValueError, match="unknown source file"):
        recover(setup, o, known_evidence=[foreign_citation])
    with pytest.raises(ValueError, match="anchor file"):
        recover(
            setup,
            o.model_copy(
                update={
                    "anchor": o.anchor.model_copy(
                        update={"file_id": foreign.file_id_for("billing.py")}
                    )
                }
            ),
        )
    batch = recover(setup, o)
    with pytest.raises(ValueError, match="different query"):
        revise(setup, [replace(batch, query=other)], [])
    wrong = replace(prior, request=prior.request.model_copy(update={"query": other}))
    with pytest.raises(ValueError, match="snapshot"):
        revise((pipe, wrong), [], [])


def test_invalid_obligation(setup, obligations):
    with pytest.raises(ValueError, match="query IDs"):
        recover(setup, obligations[0].model_copy(update={"query_id": UUID(int=22)}))
    with pytest.raises(ValueError):
        recover(setup, obligations[0], "invented")


def test_empty_verified_context_preserves_uncertainty(setup, obligations):
    provider = Mock()
    revision = revise(setup, [], [], obligations, provider)
    assert "unknown" in revision.answer.claims[0].text
    assert revision.request.unresolved == tuple(obligations)
    provider.generate.assert_not_called()


@pytest.mark.parametrize(
    "problem",
    [
        "malformed",
        "query",
        "reused answer",
        "invented citation",
        "omitted citation",
        "quota",
    ],
)
def test_invalid_revision_and_provider_failure(setup, obligations, problem):
    _, prior = setup
    batch = recover(setup, obligations[0], top_k=1)

    def response(request):
        if problem == "quota":
            raise RuntimeError("private payload")
        if problem == "malformed":
            return "broken JSON"
        eid = (
            prior.request.sources[0].evidence.evidence_id
            if problem == "omitted citation"
            else "0" * 32
        )
        return GeneratedAnswer(
            answer_id=prior.answer.answer_id
            if problem == "reused answer"
            else request.answer_id,
            query_id=UUID(int=77) if problem == "query" else request.query.query_id,
            claims=[AnswerClaim(text="test", evidence_ids=[eid])],
        ).model_dump_json()

    provider = Mock(generate=Mock(side_effect=response))
    with pytest.raises(
        GenerationProviderError if problem == "quota" else ValueError
    ) as error:
        revise(setup, [batch], batch.attempt.found_evidence_ids, provider=provider)
    assert "private payload" not in str(error.value)
    assert provider.generate.call_count == 1


def test_invalid_verified_evidence_and_budget(setup, obligations):
    batch = recover(setup, obligations[0], top_k=1)
    with pytest.raises(ValueError, match="absent"):
        revise(setup, [batch], ["0" * 32])
    fake = batch.sources[0].model_copy(update={"text": "different text"})
    with pytest.raises(ValueError, match="pinned retrieval"):
        revise(
            setup, [replace(batch, sources=(fake,))], batch.attempt.found_evidence_ids
        )
    provider = Mock()
    with pytest.raises(ValueError, match="budget"):
        revise(
            setup,
            [batch],
            batch.attempt.found_evidence_ids,
            provider=provider,
            max_chars=1,
        )
    provider.generate.assert_not_called()


@pytest.mark.parametrize("resolution", ["uncertain", "unresolved"])
def test_static_target_uncertainty_survives_revision(
    setup, obligations, graph, call, sources, resolution
):
    pipe, prior = setup
    edge = type(call).model_validate(
        call.model_dump()
        | {
            "resolution": resolution,
            "target_id": None,
            "candidate_ids": [call.target_id] if resolution == "uncertain" else [],
        }
    )
    retriever = GraphRetriever(
        pipe.revision,
        chunks=pipe.chunks.values(),
        source_texts=sources["source_texts"],
        relationships=[edge],
        **graph,
    )
    scoped = RecoveryPipeline(
        pipe.revision, chunks=pipe.chunks.values(), graph=retriever, **sources
    )
    branch, runtime = obligations
    target = type(branch).model_validate(branch.model_dump() | {"kind": "call_target"})
    found = recover((scoped, prior), target, top_k=1)
    revised = revise(
        (scoped, prior), [found], found.attempt.found_evidence_ids, [runtime]
    )
    assert revised.request.graph_steps[0].relationship == edge
    assert f"target is {resolution}" in revised.answer.claims[0].text


@pytest.mark.parametrize("case", ["different site", "no guards", "different kind"])
def test_no_relevant_graph_edge(setup, obligations, graph, call, sources, case):
    pipe, prior = setup
    branch = obligations[0]
    fields = {}
    if case == "different site":
        branch = branch.model_copy(
            update={
                "anchor": call.site.model_copy(update={"start_line": 1, "end_line": 1})
            }
        )
    elif case == "different kind":
        fields["kind"] = "imports"
        branch = type(branch).model_validate(
            branch.model_dump() | {"kind": "call_target"}
        )
    else:
        fields["conditions"] = []
    edge = type(call).model_validate(call.model_dump() | fields)
    retriever = GraphRetriever(
        pipe.revision,
        chunks=pipe.chunks.values(),
        relationships=[edge],
        **graph,
        source_texts=sources["source_texts"],
    )
    scoped = RecoveryPipeline(
        pipe.revision, chunks=pipe.chunks.values(), graph=retriever, **sources
    )
    found = recover((scoped, prior), branch)
    assert not found.sources and not found.graph.steps and found.reason


@pytest.mark.parametrize("problem", ["foreign seed", "conflicting occurrence"])
def test_graph_provenance_rechecked_at_revision(setup, obligations, problem):
    good = recover(setup, obligations[0], top_k=1)
    step = good.graph.steps[0]
    if problem == "foreign seed":
        step = replace(
            step, seed=step.seed.model_copy(update={"query_id": UUID(int=98)})
        )
    else:
        step = replace(
            step,
            relationship=step.relationship.model_copy(
                update={"target_text": "another_call"}
            ),
        )
    altered = replace(good, graph=replace(good.graph, steps=[step]))
    inputs = [altered] if problem == "foreign seed" else [good, altered]
    with pytest.raises(ValueError, match="graph"):
        revise(setup, inputs, good.attempt.found_evidence_ids)


def test_stale_graph_span_mapping(setup, obligations):
    good = recover(setup, obligations[0], top_k=1)
    source = good.sources[0]
    foreign_span = source.evidence.location.model_copy(update={"file_id": "0" * 32})
    step = replace(good.graph.steps[0], spans={foreign_span: source.hit.chunk_id})
    altered = replace(good, graph=replace(good.graph, steps=[step]))
    with pytest.raises(ValueError, match="graph span"):
        revise(setup, [altered], good.attempt.found_evidence_ids)


def test_d7_graph_mapping_survives_header_only_revision(setup, obligations, sources):
    pipe, prior = setup
    target = type(obligations[0]).model_validate(
        obligations[0].model_dump() | {"kind": "call_target"}
    )
    batch = recover(setup, target)
    ranked = Reranker(pipe.revision, chunks=pipe.chunks.values(), **sources).rerank(
        prior.request.query, FakeScorer(), graph=batch.graph, top_k=len(pipe.chunks)
    )
    header = next(
        hit
        for hit in ranked.results
        if pipe.chunks[hit.chunk_id].location.start_line == 6
    )
    draft = generate_answer(
        prior.request.query,
        replace(ranked, results=[header]),
        MockAnswerProvider(),
        chunks=pipe.chunks,
        **sources,
        max_chars=12000,
    )
    eid = draft.request.sources[0].evidence.evidence_id
    revised = revise((pipe, draft), [], [eid])
    assert revised.request.graph_steps == draft.request.graph_steps
    assert revised.graph_steps[0].spans == batch.graph.steps[0].spans
    abstained = revise((pipe, revised), [], [])
    assert abstained.request.graph_steps == ()


def test_multiple_chunk_versions_do_not_hide_new_lexical_evidence(
    setup, obligations, sources
):
    pipe, prior = setup
    chunks = list(pipe.chunks.values())
    line = next(c for c in chunks if c.location.start_line == c.location.end_line == 3)
    for version in ("alternate-v1", "alternate-v2"):
        chunks.append(
            line.model_copy(
                update={
                    "chunk_id": chunk_id_for(line.location, version),
                    "chunker_version": version,
                }
            )
        )
    scoped = RecoveryPipeline(pipe.revision, chunks=chunks, **sources)
    o = obligations[0].model_copy(update={"requirement": "approved"})
    old = SourceEvidence(
        evidence_id=evidence_id_for(line.location), location=line.location
    )
    header = next(
        c.location for c in chunks if c.location.start_line == c.location.end_line == 1
    )
    known_header = SourceEvidence(evidence_id=evidence_id_for(header), location=header)
    result = recover(
        (scoped, prior), o, "search_chunks", known_evidence=[old, known_header], top_k=1
    )
    assert result.sources[0].evidence.location.start_line == 2
