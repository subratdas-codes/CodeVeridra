from uuid import UUID

import pytest

from src.eere.obligations import generate_obligations
from src.eere.verification import trace_claim_provenance
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.recovery import ObligationKind
from src.schemas.repository import CommitRef, SourceFile, SourceLocation

TEXT = "def charge(ready, approved):\r\n    if ready:\r\n        if approved:\r\n            send()"


@pytest.fixture
def query():
    return UserQuery(
        query_id=UUID(int=1),
        revision=CommitRef(repo_id="demo/billing", commit="1" * 40),
        text="What guards send(), and did it run in the last job?",
    )


def citation(source, first, last):
    location = SourceLocation(file_id=source.file_id, start_line=first, end_line=last)
    return SourceEvidence(evidence_id=evidence_id_for(location), location=location)


@pytest.fixture
def source(query):
    return SourceFile(
        file_id=query.revision.file_id_for("Billing.py"),
        revision=query.revision,
        path="Billing.py",
        line_count=4,
    )


@pytest.fixture
def inputs(query, source):
    files = {source.file_id: source}
    records = [citation(source, 4, 4), citation(source, 2, 3)]
    return {
        "obligations": generate_obligations(query, files=files),
        "files": files,
        "evidence": {r.evidence_id: r for r in records},
        "source_texts": {source.file_id: TEXT},
    }


def make_answer(query, *claims, version=2):
    return GeneratedAnswer(
        query_id=query.query_id,
        answer_id=UUID(int=version),
        claims=[AnswerClaim(text=text, evidence_ids=ids) for text, ids in claims],
    )


def test_exact_ordered_claim_local_spans_and_replay(query, source, inputs):
    call, guards = inputs["evidence"].values()
    answer = make_answer(
        query,
        ("send() ran.", [call.evidence_id]),
        ("Both conditions guard the call.", [guards.evidence_id, call.evidence_id]),
        ("Execution remains unknown.", []),
    )
    traces = trace_claim_provenance(query, answer, **inputs)
    assert traces == trace_claim_provenance(query, answer, **inputs)
    assert [(t.answer_id, t.claim_index, t.claim_text) for t in traces] == [
        (answer.answer_id, i, claim.text) for i, claim in enumerate(answer.claims)
    ]
    assert all(
        (t.query_id, t.revision) == (query.query_id, query.revision) for t in traces
    )
    assert [[s.evidence for s in t.citations] for t in traces] == [
        [call],
        [guards, call],
        [],
    ]
    assert traces[0].citations[0].text == "            send()"
    assert traces[1].citations[0].text == "    if ready:\r\n        if approved:\r\n"
    assert all(s.file == source for t in traces for s in t.citations)


def test_k1_handoff_keeps_anchor_separate_from_claim_citations(query, inputs):
    call, guards = inputs["evidence"].values()
    inputs["obligations"] = generate_obligations(
        query,
        files=inputs["files"],
        anchors={(ObligationKind.BRANCH_CONDITION, "send()", None): [guards.location]},
    )
    assert len(inputs["obligations"]) == 2
    answer = make_answer(query, ("Both conditions guard send().", [call.evidence_id]))
    (trace,) = trace_claim_provenance(query, answer, **inputs)
    assert tuple(s.evidence for s in trace.citations) == (call,)


@pytest.mark.parametrize(
    "problem, message",
    [
        ("unknown", "unknown or misindexed evidence ID"),
        ("misindexed", "unknown or misindexed evidence ID"),
        ("missing_file", "unknown source file"),
        ("wrong_file", "different file_id"),
        ("out_of_bounds", "exceeds the file's line_count"),
        ("missing_text", "source text is unavailable"),
        ("wrong_length", "text line count"),
        ("forged_span", "evidence_id does not match"),
        ("forged_file", "file_id does not match"),
    ],
)
def test_bad_citation_handoff(query, source, inputs, problem, message):
    call, guards = inputs["evidence"].values()
    eid = call.evidence_id
    if problem == "unknown":
        inputs["evidence"].pop(eid)
    elif problem == "misindexed":
        inputs["evidence"][eid] = guards
    elif problem == "missing_file":
        inputs["files"].clear()
    elif problem == "wrong_file":
        path = "Other.py"
        inputs["files"][source.file_id] = SourceFile(
            file_id=query.revision.file_id_for(path),
            path=path,
            revision=query.revision,
            line_count=4,
        )
    elif problem == "out_of_bounds":
        record = citation(source, 4, 5)
        eid = record.evidence_id
        inputs["evidence"][eid] = record
    elif problem == "missing_text":
        inputs["source_texts"].clear()
    elif problem == "wrong_length":
        inputs["source_texts"][source.file_id] = "send()"
    elif problem == "forged_span":
        inputs["evidence"][eid] = call.model_copy(update={"location": guards.location})
    elif problem == "forged_file":
        inputs["files"][source.file_id] = source.model_copy(update={"path": "Other.py"})
    with pytest.raises(ValueError, match=message):
        trace_claim_provenance(query, make_answer(query, ("Claim", [eid])), **inputs)


@pytest.mark.parametrize(
    "field,value", [("commit", "2" * 40), ("repo_id", "other/billing")]
)
def test_snapshot_mismatch(query, inputs, field, value):
    other = query.model_copy(
        update={
            "revision": CommitRef.model_validate(
                query.revision.model_dump() | {field: value}
            )
        }
    )
    eid = next(iter(inputs["evidence"]))
    with pytest.raises(ValueError, match="different repository snapshot"):
        trace_claim_provenance(other, make_answer(other, ("Claim", [eid])), **inputs)


@pytest.mark.parametrize("wrong_part", ["answer", "obligation"])
def test_query_identity_mismatch(query, inputs, wrong_part):
    other = query.model_copy(update={"query_id": UUID(int=99)})
    answer = make_answer(other if wrong_part == "answer" else query, ("Claim", []))
    if wrong_part == "obligation":
        inputs["obligations"] = generate_obligations(other, files=inputs["files"])
    with pytest.raises(ValueError, match=f"{wrong_part} and query IDs differ"):
        trace_claim_provenance(query, answer, **inputs)


def test_revision_has_its_own_claim_identity(query, inputs):
    draft = make_answer(query, ("Claim", []))
    revised = make_answer(query, ("Claim", []), version=3)
    (original,) = trace_claim_provenance(query, draft, **inputs)
    (current,) = trace_claim_provenance(query, revised, previous_answer=draft, **inputs)
    assert current.claim_index == original.claim_index == 0
    assert current.answer_id != original.answer_id
    with pytest.raises(ValueError, match="new answer_id"):
        trace_claim_provenance(query, draft, previous_answer=draft, **inputs)
