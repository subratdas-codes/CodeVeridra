"""Three-member handoff using synthetic records. The source is only ever read as text."""

from uuid import UUID

import pytest
from pydantic import TypeAdapter, ValidationError

from src.schemas.code import CodeSymbol, ExecutionCondition, SymbolKind, symbol_id_for
from src.schemas.evaluation import EvaluationResult
from src.schemas.evidence import SourceEvidence, evidence_id_for, validate_evidence
from src.schemas.generation import (
    AnswerClaim,
    GeneratedAnswer,
    UserQuery,
    validate_answer,
)
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    validate_node,
    validate_relationship,
)
from src.schemas.recovery import (
    EvidenceObligation,
    RecoveryAttempt,
    RecoveryResult,
    validate_recovery_result,
)
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    read_source_span,
)
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalResult,
    chunk_id_for,
    validate_chunk,
    validate_retrieval_runs,
)

BILLING = """def charge(ready, approved):
    if ready:
        if approved:
            send()

def send():
    pass
"""
QUESTION = "What guards send(), and did it run in the last job?"
GUARD_CLAIM = (
    "The call to send() is inside the ready branch and then the approved branch."
)
UNKNOWN_RUNTIME = "Whether send() executed in the last job cannot be established from the supplied evidence."


def handoff(record):
    """Give the consumer a fresh record decoded from the producer's JSON."""
    restored = type(record).model_validate_json(record.model_dump_json())
    assert restored == record
    return restored


def changed(record, **fields):
    """Revalidate single-record constraints before exercising a cross-record rejection."""
    return type(record).model_validate({**record.model_dump(), **fields})


def billing_file(commit):
    revision = handoff(CommitRef(repo_id="synthetic/billing", commit=commit))
    return handoff(
        SourceFile(
            file_id=revision.file_id_for("billing.py"),
            revision=revision,
            path="billing.py",
            line_count=7,
        )
    )


def span(file, start, end):
    return SourceLocation(file_id=file.file_id, start_line=start, end_line=end)


def function(file, name, start, end):
    location = span(file, start, end)
    return handoff(
        CodeSymbol(
            symbol_id=symbol_id_for(location, SymbolKind.FUNCTION, name),
            qualified_name=name,
            kind="function",
            location=location,
        )
    )


def cite(location):
    return handoff(
        SourceEvidence(evidence_id=evidence_id_for(location), location=location)
    )


@pytest.fixture
def billing():
    return billing_file("1" * 40)


@pytest.fixture
def sources(billing):
    return {
        "files": {billing.file_id: billing},
        "source_texts": {billing.file_id: BILLING},
    }


@pytest.fixture
def functions(billing):
    return function(billing, "charge", 1, 4), function(billing, "send", 6, 7)


@pytest.fixture
def graph(billing, functions, sources):
    nodes = [GraphNode(node_id=billing.file_id, kind="file")]
    nodes.extend(GraphNode(node_id=s.symbol_id, kind="symbol") for s in functions)
    return {
        "files": sources["files"],
        "symbols": {s.symbol_id: s for s in functions},
        "nodes": {n.node_id: handoff(n) for n in nodes},
    }


@pytest.fixture
def call(billing, functions):
    charge, send = functions
    guards = [
        ExecutionCondition(
            expression=name, branch="if_true", location=span(billing, line, line)
        )
        for name, line in [("ready", 2), ("approved", 3)]
    ]
    return handoff(
        GraphRelationship(
            source_id=charge.symbol_id,
            kind="calls",
            site=span(billing, 4, 4),
            target_text="send",
            resolution="resolved",
            target_id=send.symbol_id,
            conditions=guards,
        )
    )


@pytest.fixture
def query(billing):
    return handoff(
        UserQuery(query_id=UUID(int=1), revision=billing.revision, text=QUESTION)
    )


@pytest.fixture
def chunk(call):
    version = "fixture-lines-v1"
    return handoff(
        CodeChunk(
            chunk_id=chunk_id_for(call.site, version),
            location=call.site,
            text="            send()\n",
            chunker_version=version,
        )
    )


@pytest.fixture
def hit(query, chunk):
    return handoff(
        RetrievalResult(
            query_id=query.query_id,
            run_id=UUID(int=2),
            chunk_id=chunk.chunk_id,
            method="bm25",
            scorer="synthetic-bm25-v1",
            rank=1,
            raw_score=8.2,
        )
    )


@pytest.fixture
def initial_evidence(chunk):
    return cite(chunk.location)


@pytest.fixture
def draft(query, initial_evidence):
    return handoff(
        GeneratedAnswer(
            answer_id=UUID(int=3),
            query_id=query.query_id,
            claims=[
                AnswerClaim(
                    text=GUARD_CLAIM, evidence_ids=[initial_evidence.evidence_id]
                )
            ],
        )
    )


@pytest.fixture
def obligations(query, call):
    branch = EvidenceObligation(
        obligation_id=UUID(int=4),
        query_id=query.query_id,
        kind="branch_condition",
        requirement="Establish the enclosing conditions of send().",
        anchor=call.site,
    )
    runtime = EvidenceObligation(
        obligation_id=UUID(int=5),
        query_id=query.query_id,
        kind="runtime_observation",
        requirement="Establish whether send() executed during the last job.",
        anchor=call.site,
    )
    return handoff(branch), handoff(runtime)


@pytest.fixture
def recovered(billing, call):
    return cite(
        span(billing, call.conditions[0].location.start_line, call.site.end_line)
    )


@pytest.fixture
def branch_result(obligations, recovered):
    branch, _ = obligations
    read = RecoveryAttempt(
        attempt_no=1,
        action="read_source",
        target="billing.py lines 2–4",
        found_evidence_ids=[recovered.evidence_id],
    )
    return handoff(
        RecoveryResult(
            obligation_id=branch.obligation_id,
            status="satisfied",
            attempts=[read],
            supporting_evidence_ids=[recovered.evidence_id],
        )
    )


def test_three_member_handoff(
    billing,
    functions,
    graph,
    call,
    sources,
    query,
    chunk,
    hit,
    initial_evidence,
    draft,
    obligations,
    recovered,
    branch_result,
):
    # Member 1 supplies a snapshot, two definitions, and the guarded call occurrence.
    charge, send = functions
    assert len(BILLING.splitlines()) == billing.line_count == 7
    assert query.revision == billing.revision
    assert (charge.location, send.location) == (
        span(billing, 1, 4),
        span(billing, 6, 7),
    )
    assert billing.file_id == billing.revision.file_id_for("billing.py")
    for node in graph["nodes"].values():
        assert (
            validate_node(node, files=graph["files"], symbols=graph["symbols"])
            == billing
        )
    for symbol in functions:
        assert symbol.symbol_id == symbol_id_for(
            symbol.location, symbol.kind, symbol.qualified_name
        )
        definition = handoff(
            GraphRelationship(
                source_id=billing.file_id,
                kind="defines",
                site=symbol.location,
                target_text=symbol.qualified_name,
                resolution="resolved",
                target_id=symbol.symbol_id,
            )
        )
        validate_relationship(definition, **graph)
        assert graph["nodes"][definition.source_id].kind == "file"
        assert graph["nodes"][definition.target_id].kind == "symbol"
    validate_relationship(call, **graph)
    assert (call.source_id, call.target_id) == (charge.symbol_id, send.symbol_id)
    assert [
        (guard.expression, guard.branch, guard.location.start_line)
        for guard in call.conditions
    ] == [("ready", "if_true", 2), ("approved", "if_true", 3)]

    # Member 2's single hit resolves to line 4. Its citation is structurally valid.
    assert hit.query_id == query.query_id
    chunks = {chunk.chunk_id: chunk}
    validate_retrieval_runs([hit], chunks=chunks)
    retrieved = chunks[hit.chunk_id]
    validate_chunk(retrieved, query.revision, **sources)
    assert retrieved.chunk_id == chunk_id_for(
        retrieved.location, retrieved.chunker_version
    )
    assert retrieved.location == initial_evidence.location == span(billing, 4, 4)
    evidence = {initial_evidence.evidence_id: initial_evidence}
    validate_answer(draft, query, evidence=evidence, **sources)
    cited_span = evidence[draft.claims[0].evidence_ids[0]].location
    assert (
        read_source_span(cited_span, query.revision, **sources)
        == "            send()\n"
    )
    assert draft.claims[0].text == GUARD_CLAIM

    # Member 3's support judgments are predefined fixture expectations.
    branch, runtime = obligations
    assert recovered.location == span(billing, 2, 4)
    assert recovered.evidence_id == evidence_id_for(recovered.location)
    assert read_source_span(recovered.location, query.revision, **sources) == (
        "    if ready:\n        if approved:\n            send()\n"
    )
    evidence[recovered.evidence_id] = recovered
    unavailable = handoff(
        RecoveryResult(
            obligation_id=runtime.obligation_id,
            status="unavailable",
            reason="No execution record exists in the supplied fixture.",
        )
    )
    for result, obligation in [(branch_result, branch), (unavailable, runtime)]:
        validate_recovery_result(
            result,
            obligation,
            query,
            max_recovery_attempts=1,
            evidence=evidence,
            **sources,
        )
    assert (branch_result.status, unavailable.status) == ("satisfied", "unavailable")
    assert branch_result.attempts[0].found_evidence_ids == [recovered.evidence_id]
    assert unavailable.supporting_evidence_ids == []

    revised = handoff(
        GeneratedAnswer(
            answer_id=UUID(int=6),
            query_id=query.query_id,
            claims=[
                AnswerClaim(
                    text=GUARD_CLAIM, evidence_ids=branch_result.supporting_evidence_ids
                ),
                AnswerClaim(text=UNKNOWN_RUNTIME),
            ],
        )
    )
    validate_answer(revised, query, previous_answer=draft, evidence=evidence, **sources)
    assert revised.answer_id != draft.answer_id
    assert [c.text for c in revised.claims] == [GUARD_CLAIM, UNKNOWN_RUNTIME]
    assert revised.claims[0].evidence_ids == [recovered.evidence_id]
    assert revised.claims[1].evidence_ids == []

    # Synthetic reviewer labels: line 4 misses both guards; lines 2–4 show both.
    protocol = "synthetic-review-v1"
    before = handoff(
        EvaluationResult(
            answer_id=draft.answer_id,
            metric="citation_support_rate",
            protocol=protocol,
            passed=0,
            total=1,
        )
    )
    after = handoff(
        EvaluationResult(
            answer_id=revised.answer_id,
            metric="citation_support_rate",
            protocol=protocol,
            passed=1,
            total=1,
        )
    )
    results = [branch_result, unavailable]
    resolution = handoff(
        EvaluationResult(
            answer_id=revised.answer_id,
            metric="obligation_resolution_rate",
            protocol=protocol,
            passed=sum(r.status == "satisfied" for r in results),
            total=len(results),
        )
    )
    unmeasured = handoff(
        EvaluationResult(
            answer_id=revised.answer_id,
            metric="citation_support_rate",
            protocol="synthetic-second-review",
            reason="Second review has not begun.",
        )
    )
    assert (before.answer_id, before.rate) == (draft.answer_id, 0.0)
    assert (after.answer_id, after.rate) == (revised.answer_id, 1.0)
    assert (
        resolution.answer_id,
        resolution.passed,
        resolution.total,
        resolution.rate,
    ) == (revised.answer_id, 1, 2, 0.5)
    assert unmeasured.rate is None


def test_same_line_occurrences_survive_collection_handoff(call, graph):
    # Separate transport case: two supplied occurrences with identical line-level fields.
    # The seven-line billing fixture itself has only one call.
    batch = TypeAdapter(list[GraphRelationship])
    first, second = batch.validate_json(batch.dump_json([call, call]))
    assert first == second == call
    assert first is not second
    for occurrence in [first, second]:
        validate_relationship(occurrence, **graph)


def test_separate_retrieval_runs(hit, chunk):
    second = handoff(
        changed(
            hit,
            run_id=UUID(int=7),
            method="graph",
            scorer="synthetic-graph",
            raw_score=None,
        )
    )
    validate_retrieval_runs([hit, second], chunks={chunk.chunk_id: chunk})
    assert second.run_id != hit.run_id
    assert second.chunk_id == hit.chunk_id


def test_zero_budget_allows_direct_source_support(
    branch_result, recovered, obligations, query, sources
):
    direct = changed(branch_result, attempts=[])
    validate_recovery_result(
        direct,
        obligations[0],
        query,
        max_recovery_attempts=0,
        evidence={recovered.evidence_id: recovered},
        **sources,
    )


def test_cross_commit_graph_target(call, graph):
    other = billing_file("2" * 40)
    target = function(other, "send", 6, 7)
    graph["files"][other.file_id] = other
    graph["symbols"][target.symbol_id] = target
    graph["nodes"][target.symbol_id] = GraphNode(
        node_id=target.symbol_id, kind="symbol"
    )
    with pytest.raises(ValueError, match="crosses repository snapshots"):
        validate_relationship(changed(call, target_id=target.symbol_id), **graph)


def test_unknown_source_file(initial_evidence, query, sources):
    with pytest.raises(ValueError, match="unknown source file"):
        validate_evidence(
            initial_evidence,
            query.revision,
            files={},
            source_texts=sources["source_texts"],
        )


def test_unknown_graph_node(call, graph):
    del graph["nodes"][call.target_id]
    with pytest.raises(ValueError, match="missing or misindexed graph node"):
        validate_relationship(call, **graph)


def test_out_of_bounds_call_site(call, billing, graph):
    with pytest.raises(ValueError, match="exceeds the file's line_count"):
        validate_relationship(changed(call, site=span(billing, 8, 8)), **graph)


def test_incorrect_chunk_content(chunk, query, sources):
    with pytest.raises(ValueError, match="chunk text differs"):
        validate_chunk(changed(chunk, text="send()"), query.revision, **sources)


def test_unknown_retrieved_chunk(hit):
    with pytest.raises(ValueError, match="unknown or misindexed chunk"):
        validate_retrieval_runs([hit], chunks={})


def test_inconsistent_retrieval_run(hit, chunk):
    with pytest.raises(ValueError, match="inconsistent query, method, or scorer"):
        validate_retrieval_runs(
            [hit, changed(hit, scorer="different-scorer")],
            chunks={chunk.chunk_id: chunk},
        )


def test_unknown_citation(draft, query, sources):
    with pytest.raises(ValueError, match="unknown or misindexed evidence"):
        validate_answer(draft, query, evidence={}, **sources)


def test_cross_commit_citation(draft, initial_evidence, query, sources):
    other_query = changed(query, revision=billing_file("2" * 40).revision)
    with pytest.raises(ValueError, match="different repository snapshot"):
        validate_answer(
            draft,
            other_query,
            evidence={initial_evidence.evidence_id: initial_evidence},
            **sources,
        )


def test_mismatched_query_ids(draft, query, initial_evidence, sources):
    with pytest.raises(ValueError, match="answer and query IDs differ"):
        validate_answer(
            draft,
            changed(query, query_id=UUID(int=9)),
            evidence={initial_evidence.evidence_id: initial_evidence},
            **sources,
        )


def test_reused_answer_id(draft, query, recovered, sources):
    revision = changed(
        draft,
        claims=[AnswerClaim(text=GUARD_CLAIM, evidence_ids=[recovered.evidence_id])],
    )
    with pytest.raises(ValueError, match="new answer_id"):
        validate_answer(
            revision,
            query,
            previous_answer=draft,
            evidence={recovered.evidence_id: recovered},
            **sources,
        )


@pytest.mark.parametrize(
    "problem", ["wrong_obligation", "over_budget", "static_runtime"]
)
def test_rejected_recovery_handoffs(
    problem, obligations, branch_result, recovered, query, sources
):
    branch, runtime = obligations
    if problem == "wrong_obligation":
        result, requirement, budget, message = (
            branch_result,
            runtime,
            1,
            "result and obligation IDs differ",
        )
    elif problem == "over_budget":
        result, requirement, budget, message = (
            branch_result,
            branch,
            0,
            "budget exceeded",
        )
    else:
        result = changed(branch_result, obligation_id=runtime.obligation_id)
        requirement, budget, message = (
            runtime,
            1,
            "cannot satisfy a runtime observation",
        )
    with pytest.raises(ValueError, match=message):
        validate_recovery_result(
            result,
            requirement,
            query,
            max_recovery_attempts=budget,
            evidence={recovered.evidence_id: recovered},
            **sources,
        )


def test_invalid_evaluation_counts(draft):
    with pytest.raises(ValidationError, match="passed cannot exceed total"):
        EvaluationResult(
            answer_id=draft.answer_id,
            metric="citation_support_rate",
            protocol="synthetic-review-v1",
            passed=2,
            total=1,
        )
