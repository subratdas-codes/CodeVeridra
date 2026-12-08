from uuid import UUID

import pytest
from pydantic import ValidationError

from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import (
    AnswerClaim,
    GeneratedAnswer,
    UserQuery,
    validate_answer,
)
from src.schemas.repository import CommitRef, SourceLocation
from src.schemas.retrieval import (
    CodeChunk,
    RetrievalResult,
    chunk_id_for,
    validate_chunk,
    validate_retrieval_runs,
)


@pytest.fixture
def query(source_file):
    return UserQuery(
        query_id=UUID(int=1), revision=source_file.revision, text="What guards send()?"
    )


def answer(query, claims, **fields):
    return GeneratedAnswer(
        **{
            "answer_id": UUID(int=3),
            "query_id": query.query_id,
            "claims": claims,
            **fields,
        }
    )


def test_retrieved_span_to_cited_answer(source_file, source_data, full_span, query):
    chunk = CodeChunk(
        chunk_id=chunk_id_for(full_span, "lines-v1"),
        location=full_span,
        chunker_version="lines-v1",
        text=source_data["source_texts"][source_file.file_id],
    )
    validate_chunk(chunk, query.revision, **source_data)
    hit = RetrievalResult(
        query_id=query.query_id,
        run_id=UUID(int=2),
        chunk_id=chunk.chunk_id,
        method="graph",
        scorer="call-site-v1",
        rank=1,
    )
    validate_retrieval_runs([hit], chunks={chunk.chunk_id: chunk})
    span = SourceLocation(file_id=chunk.location.file_id, start_line=2, end_line=3)
    citation = SourceEvidence(evidence_id=evidence_id_for(span), location=span)
    cited = AnswerClaim(
        text="The call is guarded by ready.", evidence_ids=[citation.evidence_id]
    )
    uncertain = AnswerClaim(text="Whether the call ran is unknown.")
    response = answer(query, [cited, uncertain])
    assert UserQuery.model_validate_json(query.model_dump_json()) == query
    assert AnswerClaim.model_validate_json(cited.model_dump_json()) == cited
    restored = GeneratedAnswer.model_validate_json(response.model_dump_json())
    assert restored == response
    assert restored.claims == [cited, uncertain]
    validate_answer(
        restored, query, evidence={citation.evidence_id: citation}, **source_data
    )


@pytest.mark.parametrize(
    "fields", [{"query_id": "bad"}, {"text": " \t"}, {"unknown": 1}]
)
def test_invalid_query(query, fields):
    with pytest.raises(ValidationError):
        UserQuery.model_validate({**query.model_dump(), **fields})


@pytest.mark.parametrize(
    "fields",
    [
        {"text": " \n"},
        {"unknown": 1},
        {"evidence_ids": ["bad"]},
        {"evidence_ids": ["a" * 32, "a" * 32]},
    ],
)
def test_invalid_claim(fields):
    with pytest.raises(ValidationError):
        AnswerClaim(**{"text": "synthetic claim", **fields})


@pytest.mark.parametrize(
    "fields",
    [{"answer_id": "bad"}, {"query_id": "bad"}, {"unknown": 1}, {"claims": []}],
)
def test_invalid_answer(query, fields):
    data = {
        "query_id": query.query_id,
        "answer_id": UUID(int=3),
        "claims": [AnswerClaim(text="test")],
    }
    with pytest.raises(ValidationError):
        GeneratedAnswer(**{**data, **fields})


def test_uncited_and_list_defaults(query):
    first, second = AnswerClaim(text="Unverified."), AnswerClaim(text="Unknown.")
    first.evidence_ids.append("a" * 32)
    assert second.evidence_ids == []
    validate_answer(
        answer(query, [second]), query, evidence={}, files={}, source_texts={}
    )


@pytest.mark.parametrize("misindexed", [False, True])
def test_missing_citation(query, full_span, source_data, misindexed):
    record = SourceEvidence(evidence_id=evidence_id_for(full_span), location=full_span)
    missing = "a" * 32
    response = answer(query, [AnswerClaim(text="Claim", evidence_ids=[missing])])
    with pytest.raises(ValueError, match="unknown or misindexed evidence"):
        validate_answer(
            response,
            query,
            evidence={missing: record} if misindexed else {},
            **source_data,
        )


@pytest.mark.parametrize(
    "issue", ["different_repo", "different_commit", "outside_file", "unavailable"]
)
def test_citation_provenance(query, full_span, source_data, issue):
    if issue in {"different_repo", "different_commit"}:
        revision = CommitRef(
            repo_id="other" if issue == "different_repo" else query.revision.repo_id,
            commit="2" * 40 if issue == "different_commit" else query.revision.commit,
        )
        query = UserQuery(query_id=query.query_id, revision=revision, text=query.text)
    elif issue == "outside_file":
        full_span = SourceLocation(file_id=full_span.file_id, start_line=4, end_line=5)
    else:
        source_data["source_texts"].clear()
    record = SourceEvidence(evidence_id=evidence_id_for(full_span), location=full_span)
    response = answer(
        query, [AnswerClaim(text="Claim", evidence_ids=[record.evidence_id])]
    )
    with pytest.raises(ValueError, match="snapshot|line_count|unavailable"):
        validate_answer(
            response, query, evidence={record.evidence_id: record}, **source_data
        )


def test_mismatched_query_id(query, source_data):
    response = answer(query, [AnswerClaim(text="Unknown.")], query_id=UUID(int=10))
    with pytest.raises(ValueError, match="query IDs differ"):
        validate_answer(response, query, evidence={}, **source_data)


def test_answer_revisions_have_fresh_ids_on_same_query(query, source_data):
    original = answer(query, [AnswerClaim(text="Original.")])
    revised = answer(query, [AnswerClaim(text="Revision.")], answer_id=UUID(int=4))
    validate_answer(
        revised, query, previous_answer=original, evidence={}, **source_data
    )
    reused = answer(query, revised.claims, answer_id=original.answer_id)
    with pytest.raises(ValueError, match="new answer_id"):
        validate_answer(
            reused, query, previous_answer=original, evidence={}, **source_data
        )
    unrelated = answer(query, original.claims, query_id=UUID(int=10))
    with pytest.raises(ValueError, match="previous answer"):
        validate_answer(
            revised, query, previous_answer=unrelated, evidence={}, **source_data
        )


def test_recheck_nested_citations_at_handoff(query, source_data):
    response = answer(query, [AnswerClaim(text="Claim", evidence_ids=["a" * 32])])
    response.claims[0].evidence_ids.append("a" * 32)
    with pytest.raises(ValidationError, match="duplicate evidence"):
        validate_answer(response, query, evidence={}, **source_data)
