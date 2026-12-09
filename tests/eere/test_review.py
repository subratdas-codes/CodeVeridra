"""Synthetic producer records, real K1–K2.4 routing and claim-local evidence."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch
from uuid import UUID

import pytest
from pydantic import ValidationError

from src.eere import review
from src.eere.guards import GuardProposition
from src.eere.obligations import generate_obligations
from src.eere.review import (
    Link,
    ObligationBatch,
    ReviewedSlot,
    ReviewState,
    RowKey,
    review_answer,
)
from src.eere.verification import Decision, Proposition
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.repository import CommitRef
from tests.eere.test_symbol_verification import Fixture
from tests.integration import test_shared_contracts as shared

billing, functions, graph = shared.billing, shared.functions, shared.graph
sources, call, query = shared.sources, shared.call, shared.query
chunk, initial_evidence = shared.chunk, shared.initial_evidence
draft, recovered = shared.draft, shared.recovered


def slot(query, answer, claim, ordinal, fragment, links=(), *, start=None):
    start = answer.claims[claim].text.index(fragment) if start is None else start
    return ReviewedSlot(
        query_id=query.query_id,
        revision=query.revision,
        answer_id=answer.answer_id,
        claim_index=claim,
        ordinal=ordinal,
        start=start,
        end=start + len(fragment),
        fragment=fragment,
        links=tuple(links),
    )


def assoc(candidate, **fields):
    return Link(
        obligation_id=candidate.obligation_id, candidates=(candidate,), **fields
    )


@pytest.fixture
def symbols_case():
    f = Fixture(text="def send(): pass\ndef run():\n    send()")
    send = f.symbol("send", 1, 1)
    run = f.symbol("run", 2, 3)
    f.edge("defines", f.file.file_id, f.loc(1), "send", send)
    f.edge("calls", run, f.loc(3), "send", send)
    query = UserQuery(
        query_id=UUID(int=11),
        revision=f.revision,
        text="Where is send defined? Which function does run call?",
    )
    definition, target = generate_obligations(query, files=f.files)
    evidence = shared.cite(f.loc(1, 3))
    answer = GeneratedAnswer(
        query_id=query.query_id,
        answer_id=UUID(int=12),
        claims=[
            AnswerClaim(
                text="send defined; run calls send", evidence_ids=[evidence.evidence_id]
            ),
            AnswerClaim(text="run calls send", evidence_ids=[evidence.evidence_id]),
        ],
    )

    def prop(index, ob, fragment, owner, site):
        return Proposition(
            answer.answer_id,
            index,
            ob.obligation_id,
            fragment,
            owner,
            site,
            send,
            "send",
            None if ob == definition else "send",
        )

    defn = prop(0, definition, "send defined", f.file.file_id, f.loc(1))
    call = prop(0, target, "run calls send", run, f.loc(3))
    props = [
        slot(query, answer, 0, 0, defn.fragment, [assoc(defn)]),
        slot(query, answer, 0, 1, call.fragment, [assoc(call)]),
        slot(query, answer, 1, 0, call.fragment, [assoc(replace(call, claim_index=1))]),
    ]
    return {
        "query": query,
        "answer": answer,
        "propositions": props,
        "evidence": {evidence.evidence_id: evidence},
        "files": f.files,
        "source_texts": f.texts,
        "nodes": f.nodes,
        "symbols": f.symbols,
        "relationships": f.edges,
    }


def batch(data):
    q = data["query"]
    return ObligationBatch(
        query_id=q.query_id,
        revision=q.revision,
        obligations=tuple(generate_obligations(q, files=data["files"])),
    )


def test_definition_and_call_routes_one_trace_and_many_claims(symbols_case):
    with patch.object(
        review, "trace_claim_provenance", wraps=review.trace_claim_provenance
    ) as traced:
        result = review_answer(**symbols_case)
    traced.assert_called_once()
    assert result.inventory_origin == "generated"
    assert result.summary.state == ReviewState.SUPPORTED
    assert [r.leaf.decision for r in result.summary.rows] == [Decision.SUPPORTED] * 3
    assert result.claims[0].summary.rows == result.summary.rows[:2]
    assert result.obligations[1].summary.rows == result.summary.rows[1:]
    assert result.summary.rows[1].leaf.occurrences[0].spelling == "send"
    assert result.summary.supporting_ids == tuple(symbols_case["evidence"])
    assert all(
        r.leaf.supporting_ids == result.summary.supporting_ids
        for r in result.summary.rows
    )


def test_one_slot_independent_vs_alternative_obligations(symbols_case):
    data = symbols_case
    a, b, _ = data["propositions"]
    # One reviewed text range can contain both assertions.
    fragment = data["answer"].claims[0].text
    props = [replace(s.links[0].candidates[0], fragment=fragment) for s in (a, b)]

    def run(group):
        links = [assoc(p, alternative_group=group) for p in reversed(props)]
        data["propositions"][0:2] = [
            slot(data["query"], data["answer"], 0, 0, fragment, links)
        ]
        return review_answer(**data)

    first = run(None)
    assert first.claims[0].summary.state == ReviewState.SUPPORTED
    assert [row.key.obligation_id for row in first.claims[0].summary.rows] == [
        p.obligation_id for p in props
    ]
    second = run(0)
    assert second.summary.state == ReviewState.AMBIGUOUS
    assert all(
        r.leaf.decision == Decision.SUPPORTED for r in second.claims[0].summary.rows
    )
    assert second.claims[0].summary.supporting_ids == ()


def test_candidate_ambiguity_and_missing_association(symbols_case):
    data = symbols_case
    a, b, c = data["propositions"]
    link = b.links[0]
    doubled = link.model_copy(update={"candidates": link.candidates * 2})
    empty = c.links[0].model_copy(update={"candidates": ()})
    data["propositions"] = [
        a,
        b.model_copy(update={"links": (doubled,)}),
        c.model_copy(update={"links": (empty,)}),
    ]
    result = review_answer(**data)
    assert result.summary.state == ReviewState.AMBIGUOUS
    assert len(result.summary.rows[1].leaf.associations) == 2
    assert result.summary.rows[2].leaf.reason == "No claim-obligation association."


def test_actual_conflict_vs_different_evidence(symbols_case):
    data = symbols_case
    original = data["answer"]
    data["answer"] = original.model_copy(
        update={"claims": [original.claims[0], AnswerClaim(text="run calls send")]}
    )
    partial = review_answer(**data)
    assert partial.claims[1].uncited
    assert partial.summary.state == ReviewState.PARTIAL
    assert not partial.conflicts and partial.summary.rows[-1].leaf.supporting_ids == ()
    # A second reviewer now asserts another callee for the very same resolved call.
    data["answer"] = original.model_copy(
        update={
            "claims": [
                original.claims[0],
                AnswerClaim(
                    text="run calls run", evidence_ids=original.claims[1].evidence_ids
                ),
            ]
        }
    )
    candidate = data["propositions"][-1].links[0].candidates[0]
    other = replace(
        candidate,
        fragment="run calls run",
        claimed_symbol_id=candidate.owner_id,
        claimed_qualified_name="run",
    )
    data["propositions"][-1] = slot(
        data["query"], data["answer"], 1, 0, other.fragment, [assoc(other)]
    )
    result = review_answer(**data)
    assert (
        result.summary.state
        == result.obligations[1].summary.state
        == ReviewState.CONFLICT
    )
    assert len(result.conflicts) == 1
    assert [r.leaf.decision for r in result.obligations[1].summary.rows] == [
        Decision.SUPPORTED,
        Decision.MISMATCH,
    ]


def test_explicit_incompatibility(query, call, sources, graph):
    _, runtime = generate_obligations(query, files=sources["files"])
    claims = [
        AnswerClaim(text=t)
        for t in ("It ran in the last job.", "It did not run in the last job.")
    ]
    answer = GeneratedAnswer(
        query_id=query.query_id, answer_id=UUID(int=7), claims=claims
    )
    slots = []
    second = RowKey(claim_index=1, ordinal=0, obligation_id=runtime.obligation_id)
    for i, claim in enumerate(claims):
        p = GuardProposition(
            answer.answer_id,
            i,
            runtime.obligation_id,
            claim.text,
            call.source_id,
            call.site,
            "send",
        )
        link = assoc(p, incompatible_with=(second,) if i == 0 else ())
        slots.append(slot(query, answer, i, 0, claim.text, [link]))
    result = review_answer(
        query,
        answer,
        propositions=slots,
        relationships=[call],
        evidence={},
        **{**graph, **sources},
    )
    assert result.conflicts[0].reason == "Explicitly reviewed incompatibility."
    assert result.summary.state == ReviewState.CONFLICT
    assert all(
        r.leaf.decision == Decision.INSUFFICIENT and not r.leaf.supporting_ids
        for r in result.summary.rows
    )


def test_unassociated_omitted_repeated_ranges(symbols_case):
    data = symbols_case
    answer = data["answer"]
    answer = answer.model_copy(
        update={"claims": [AnswerClaim(text="repeat repeat"), answer.claims[1]]}
    )
    data.update(
        answer=answer,
        propositions=[
            slot(data["query"], answer, 0, i, "repeat", start=i * 7) for i in (1, 0)
        ],
    )
    result = review_answer(**data)
    assert [(s.ordinal, s.start, s.end) for s in result.claims[0].slots] == [
        (0, 0, 6),
        (1, 7, 13),
    ]
    assert result.claims[0].unassociated and result.claims[0].uncited
    assert result.claims[1].unassociated and not result.claims[1].uncited
    assert all(o.summary.state == ReviewState.OMITTED for o in result.obligations)
    assert result.summary.state == ReviewState.OPEN


def test_partial_when_unreviewed_slots_or_obligations_remain(symbols_case):
    data = symbols_case
    a, b, _c = data["propositions"]
    data["propositions"] = [a, b.model_copy(update={"links": ()})]
    result = review_answer(**data)
    assert result.claims[0].summary.state == ReviewState.PARTIAL
    assert result.obligations[1].summary.state == ReviewState.OMITTED
    assert result.summary.state == ReviewState.PARTIAL


@pytest.mark.parametrize("mode", ["explicit", "batch", "generated"])
def test_empty_inventory(symbols_case, mode):
    data = symbols_case
    data["propositions"] = []
    if mode == "generated":
        data["query"] = data["query"].model_copy(
            update={"text": "Explain the invoice."}
        )
    else:
        data["obligations"] = (
            ()
            if mode == "explicit"
            else batch(data).model_copy(update={"obligations": ()})
        )
    result = review_answer(**data)
    assert result.summary.state == ReviewState.EMPTY and result.obligations == ()
    assert all(c.unassociated for c in result.claims)
    assert (
        result.inventory_origin
        == {
            "explicit": "explicit_empty",
            "batch": "supplied",
            "generated": "generated",
        }[mode]
    )


def test_immutable_report_and_determinism(symbols_case):
    data = symbols_case
    data["obligations"] = batch(data)
    report = review_answer(**data)
    for name in ("files", "source_texts", "nodes", "symbols", "evidence"):
        data[name] = dict(reversed(tuple(data[name].items())))
    data["propositions"].reverse()
    assert review_answer(**data) == report
    data["answer"].claims.clear()
    data["propositions"].clear()
    data["relationships"].clear()
    assert len(report.summary.rows) == 3 and len(report.claims[0].slots) == 2
    with pytest.raises(FrozenInstanceError):
        report.summary.rows = ()
    with pytest.raises(ValidationError):
        report.claims[0].slots[0].links[0].obligation_id = UUID(int=4)
    with pytest.raises(FrozenInstanceError):
        report.summary.rows[0].leaf.associations[0].fragment = "mutated"


@pytest.mark.parametrize(
    "problem",
    [
        "batch_query",
        "batch_revision",
        "batch_repo",
        "bare_obligations",
        "duplicate_obligation",
        "obligation_query",
        "slot_query",
        "slot_revision",
        "slot_answer",
        "duplicate_slot",
        "index",
        "range",
        "fragment",
        "empty_answer",
        "unknown_link",
        "duplicate_link",
        "group",
        "missing_conflict",
        "self_conflict",
        "candidate_claim",
        "candidate_kind",
        "candidate_fragment",
        "wrong_answer_query",
        "misindexed_evidence",
        "unscoped_text",
    ],
)
def test_reject_malformed_handoff(symbols_case, problem):
    d = symbols_case
    a = d["propositions"][0]
    link = a.links[0]
    p = link.candidates[0]
    inv = batch(d)
    wrong = UUID(int=99)
    rev = CommitRef(
        repo_id="other" if problem == "batch_repo" else d["query"].revision.repo_id,
        commit="9" * 40,
    )
    if problem.startswith("batch"):
        d["obligations"] = inv.model_copy(
            update={"query_id": wrong}
            if problem == "batch_query"
            else {"revision": rev}
        )
    elif problem == "bare_obligations":
        d["obligations"] = inv.obligations
    elif problem == "duplicate_obligation":
        d["obligations"] = inv.model_copy(update={"obligations": inv.obligations * 2})
    elif problem == "obligation_query":
        d["obligations"] = inv.model_copy(
            update={
                "obligations": (
                    inv.obligations[0].model_copy(update={"query_id": wrong}),
                )
            }
        )
    elif problem == "duplicate_slot":
        d["propositions"].append(a)
    elif problem in {"empty_answer", "wrong_answer_query"}:
        d["answer"] = d["answer"].model_copy(
            update={"claims": []} if problem == "empty_answer" else {"query_id": wrong}
        )
    elif problem == "misindexed_evidence":
        d["evidence"]["a" * 32] = next(iter(d["evidence"].values()))
    elif problem == "unscoped_text":
        d["source_texts"]["b" * 32] = "pass"
    elif problem.startswith("slot") or problem in {"index", "range", "fragment"}:
        field, value = {
            "slot_query": ("query_id", wrong),
            "slot_revision": ("revision", rev),
            "slot_answer": ("answer_id", wrong),
            "index": ("claim_index", 3),
            "range": ("end", len(d["answer"].claims[0].text) + 1),
            "fragment": ("start", 1),
        }[problem]
        d["propositions"][0] = a.model_copy(update={field: value})
    else:
        if problem in {"self_conflict", "missing_conflict"}:
            key = RowKey(
                claim_index=0,
                ordinal=0 if problem == "self_conflict" else 20,
                obligation_id=link.obligation_id,
            )
            link = link.model_copy(update={"incompatible_with": (key,)})
        elif problem.startswith("candidate"):
            if problem == "candidate_kind":
                candidate = GuardProposition(
                    p.answer_id,
                    0,
                    p.obligation_id,
                    p.fragment,
                    p.owner_id,
                    p.site,
                    "send",
                )
            else:
                candidate = (
                    replace(p, claim_index=1)
                    if problem == "candidate_claim"
                    else replace(p, fragment="defined")
                )
            link = link.model_copy(update={"candidates": (candidate,)})
        elif problem == "unknown_link":
            link = link.model_copy(update={"obligation_id": wrong})
        elif problem == "group":
            link = link.model_copy(update={"alternative_group": 1})
        d["propositions"][0] = a.model_copy(
            update={"links": (link, link) if problem == "duplicate_link" else (link,)}
        )
    with pytest.raises(ValueError):
        review_answer(**d)


@pytest.mark.parametrize("extended", [False, True], ids=["original", "extended"])
def test_billing_handoff(
    query, graph, sources, call, draft, initial_evidence, recovered, extended
):
    if extended:
        query = query.model_copy(
            update={
                "query_id": UUID(int=14),
                "text": "Which function does charge call? " + shared.QUESTION,
            }
        )
        draft = draft.model_copy(
            update={"query_id": query.query_id, "answer_id": UUID(int=15)}
        )
    obligations = generate_obligations(query, files=sources["files"])
    guard, runtime = obligations[-2:]
    evidence = {e.evidence_id: e for e in (initial_evidence, recovered)}
    inputs = {
        **graph,
        **sources,
        "query": query,
        "relationships": [call],
        "evidence": evidence,
    }

    def make_guard(answer, index, ob, text):
        return GuardProposition(
            answer.answer_id,
            index,
            ob.obligation_id,
            text,
            call.source_id,
            call.site,
            "send",
            tuple(call.conditions) if ob == guard else (),
        )

    prop = make_guard(draft, 0, guard, shared.GUARD_CLAIM)
    before = review_answer(
        **inputs,
        answer=draft,
        propositions=[slot(query, draft, 0, 0, prop.fragment, [assoc(prop)])],
    )
    assert "outer" in before.summary.rows[0].leaf.reason
    assert before.obligations[-1].summary.state == ReviewState.OMITTED
    claims = [
        AnswerClaim(text=shared.GUARD_CLAIM, evidence_ids=[recovered.evidence_id]),
        AnswerClaim(text=shared.UNKNOWN_RUNTIME),
    ]
    if extended:
        claims = [
            AnswerClaim(
                text="charge calls send. " + shared.GUARD_CLAIM + " It ran.",
                evidence_ids=[recovered.evidence_id],
            )
        ]
    answer = GeneratedAnswer(
        query_id=query.query_id,
        answer_id=UUID(int=91),
        claims=claims,
    )
    props = [
        make_guard(answer, 0, guard, shared.GUARD_CLAIM),
        make_guard(
            answer,
            0 if extended else 1,
            runtime,
            "It ran." if extended else shared.UNKNOWN_RUNTIME,
        ),
    ]
    if extended:
        props.insert(
            0,
            Proposition(
                answer.answer_id,
                0,
                obligations[0].obligation_id,
                "charge calls send",
                call.source_id,
                call.site,
                call.target_id,
                "send",
                "send",
            ),
        )
    slots = [
        slot(query, answer, p.claim_index, i, p.fragment, [assoc(p)])
        for i, p in enumerate(props)
    ]
    after = review_answer(
        **inputs, answer=answer, previous_answer=draft, propositions=slots
    )
    assert (
        after.previous_answer_id == before.answer_id
        and after.answer_id != before.answer_id
    )
    assert [o.obligation.obligation_id for o in after.obligations] == [
        ob.obligation_id for ob in obligations
    ]
    assert after.summary.state == ReviewState.PARTIAL
    assert after.claims[0].summary.state == (
        ReviewState.PARTIAL if extended else ReviewState.SUPPORTED
    )
    assert after.summary.supporting_ids == (recovered.evidence_id,)
    assert all(row.supported for row in after.summary.rows[:-1])
    assert (
        after.summary.rows[-1].leaf.supporting_ids == ()
        and "execution record" in after.summary.rows[-1].leaf.reason
    )
    with pytest.raises(ValueError, match="new answer_id"):
        review_answer(
            **inputs, answer=answer, previous_answer=answer, propositions=slots
        )


def test_summary_order_keeps_every_row_local_use(symbols_case):
    d = symbols_case
    definition, target, _ = d["propositions"]
    a = shared.cite(definition.links[0].candidates[0].site)
    b = shared.cite(target.links[0].candidates[0].site)
    broad = next(iter(d["evidence"].values()))
    d["evidence"] = {e.evidence_id: e for e in (a, b, broad)}
    d["answer"] = d["answer"].model_copy(
        update={
            "claims": [
                AnswerClaim(
                    text=d["answer"].claims[0].text,
                    evidence_ids=[b.evidence_id, broad.evidence_id, a.evidence_id],
                ),
                AnswerClaim(
                    text=d["answer"].claims[1].text, evidence_ids=[a.evidence_id]
                ),
            ]
        }
    )
    report = review_answer(**d)
    assert [r.leaf.supporting_ids for r in report.summary.rows] == [
        (broad.evidence_id, a.evidence_id),
        (b.evidence_id, broad.evidence_id),
        (),
    ]
    assert report.summary.supporting_ids == (
        broad.evidence_id,
        a.evidence_id,
        b.evidence_id,
    )
    assert report.summary.state == ReviewState.PARTIAL and report.conflicts == ()


def test_invalid_unused_evidence_with_no_routed_rows(symbols_case):
    d = symbols_case
    d["propositions"] = []
    extra = shared.cite(d["relationships"][1].site.model_copy(update={"end_line": 200}))
    d["evidence"][extra.evidence_id] = extra
    with pytest.raises(ValueError, match="line_count"):
        review_answer(**d)


def test_graph_revision_checked_without_propositions(symbols_case):
    d = symbols_case
    old = Fixture("old.py", "pass")
    file = old.add_file(
        "stale.py", "pass", CommitRef(repo_id="elsewhere", commit="1" * 40)
    )
    d["files"][file.file_id] = file
    d["propositions"] = []
    with pytest.raises(ValueError, match="pinned file"):
        review_answer(**d)


def test_guard_disagreement_survives_aggregation(
    query, call, sources, graph, recovered
):
    guard, _ = generate_obligations(query, files=sources["files"])
    answer = GeneratedAnswer(
        query_id=query.query_id,
        answer_id=UUID(int=21),
        claims=[
            AnswerClaim(
                text="approved then ready", evidence_ids=[recovered.evidence_id]
            )
        ],
    )
    p = GuardProposition(
        answer.answer_id,
        0,
        guard.obligation_id,
        answer.claims[0].text,
        call.source_id,
        call.site,
        "send",
        tuple(reversed(call.conditions)),
    )
    result = review_answer(
        query,
        answer,
        propositions=[slot(query, answer, 0, 0, p.fragment, [assoc(p)])],
        evidence={recovered.evidence_id: recovered},
        relationships=[call],
        **{**graph, **sources},
    )
    assert result.summary.state == ReviewState.OPEN and not result.conflicts
    assert (
        result.summary.rows[0].leaf.reason == "Incorrect guard order or multiplicity."
    )


@pytest.mark.parametrize("bad", ["", {}])
def test_malformed_empty_scope_is_not_an_empty_inventory(symbols_case, bad):
    with pytest.raises(TypeError, match="explicit empty sequence"):
        review_answer(**symbols_case, obligations=bad)


def test_unreviewed_input_is_rejected(symbols_case):
    symbols_case["propositions"] = [symbols_case["answer"].claims[0]]
    with pytest.raises(TypeError, match="human-reviewed"):
        review_answer(**symbols_case)


def test_external_ambiguity_retains_both_references_without_selecting_winner(
    symbols_case,
):
    d = symbols_case
    a, b, _c = d["propositions"]
    p = a.links[0].candidates[0]
    target = b.links[0].candidates[0]
    # Both candidate interpretations refer to the exact same occurrence of the fragment.
    target = replace(
        target,
        fragment=p.fragment,
        claimed_symbol_id=target.owner_id,
        claimed_qualified_name="run",
    )
    links = (assoc(p, alternative_group=1), assoc(target, alternative_group=1))
    d["propositions"] = [a.model_copy(update={"links": links})]
    result = review_answer(**d)
    assert [r.leaf.decision for r in result.summary.rows] == [
        Decision.SUPPORTED,
        Decision.MISMATCH,
    ]
    assert all(o.summary.state == ReviewState.AMBIGUOUS for o in result.obligations)
    assert (
        result.summary.state == ReviewState.AMBIGUOUS
        and result.summary.supporting_ids == ()
    )
