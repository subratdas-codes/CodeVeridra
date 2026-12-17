"""Synthetic K2.3 handoffs. Expectations below are independent of the AST extractor."""

from dataclasses import replace
from uuid import UUID

import pytest

from src.eere.guards import GuardProposition, verify_guard
from src.eere.obligations import generate_obligations
from src.eere.verification import CitedSpan, Decision, trace_claim_provenance
from src.schemas.code import ExecutionCondition
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.repository import CommitRef
from tests.eere.test_symbol_verification import Fixture
from tests.integration import test_shared_contracts as shared
from tests.integration.test_shared_contracts import BILLING, GUARD_CLAIM, QUESTION

# Reuse the transported three-member records for the final handoff test.
billing, functions, graph = shared.billing, shared.functions, shared.graph
sources, call, query = shared.sources, shared.call, shared.query
chunk, initial_evidence = shared.chunk, shared.initial_evidence
draft, recovered = shared.draft, shared.recovered

NEST = "if a:\n    if b:\n        if c:\n            send()\n"
ABC = ((1, 1, "a", True), (2, 2, "b", True), (3, 3, "c", True))


def case(
    text=NEST,
    expected=ABC,
    line=4,
    cited=None,
    *,
    owner=None,
    runtime=False,
    negative=False,
    second_file=False,
    path="billing.py",
    end=None,
):
    f = Fixture(path, text)
    owner_id = f.symbol(*owner) if owner else f.file.file_id
    site = f.loc(line, end)
    conditions = tuple(
        ExecutionCondition(
            expression=expression,
            location=f.loc(start, stop),
            branch="if_true" if truth else "if_false",
        )
        for start, stop, expression, truth in expected
    )
    target = f.symbol("send", 6, 7) if text == BILLING else None
    edge = f.edge("calls", owner_id, site, "send", target)
    f.edges[0] = edge.model_copy(update={"conditions": list(conditions)})
    query = UserQuery(query_id=UUID(int=1), revision=f.revision, text=QUESTION)
    obligations = generate_obligations(query, files=f.files)
    obligation = obligations[int(runtime)]
    cited_file = f.add_file("other.py", text) if second_file else f.file
    citations = []
    for start, stop in [(1, len(text.splitlines()))] if cited is None else cited:
        loc = f.loc(start, stop, cited_file)
        citations.append(SourceEvidence(location=loc, evidence_id=evidence_id_for(loc)))
    runtime_text = "It did not run." if negative else "It ran."
    static_text = (
        GUARD_CLAIM if text == BILLING else "Lexical guards: " + repr(expected)
    )
    answer = GeneratedAnswer(
        answer_id=UUID(int=2),
        query_id=query.query_id,
        claims=[
            AnswerClaim(
                text=static_text + " " + runtime_text,
                evidence_ids=[e.evidence_id for e in citations],
            ),
            AnswerClaim(text=static_text),
        ],
    )
    trace, other = trace_claim_provenance(
        query,
        answer,
        obligations=obligations,
        evidence={e.evidence_id: e for e in citations},
        files=f.files,
        source_texts=f.texts,
    )
    prop = GuardProposition(
        answer.answer_id,
        0,
        obligation.obligation_id,
        runtime_text if runtime else static_text,
        owner_id,
        site,
        "send",
        conditions if not runtime else (),
    )
    return (
        f,
        other,
        {
            "query": query,
            "obligation": obligation,
            "trace": trace,
            "associations": [prop],
            "relationships": f.edges,
            "nodes": f.nodes,
            "symbols": f.symbols,
            "files": f.files,
            "source_texts": f.texts,
        },
    )


def review(data, reason, decision=Decision.INSUFFICIENT):
    result = verify_guard(**data)
    assert result.decision == decision and reason in result.reason
    if decision != Decision.SUPPORTED:
        assert result.supporting_ids == ()
    return result


@pytest.mark.parametrize(
    "cited", [[(1, 4)], [(4, 4), (1, 1), (3, 3), (2, 2)], [(2, 4), (1, 2)]]
)
def test_compatible_citations_in_claim_order(cited):
    f, _, data = case(cited=cited)
    result = review(data, "lexical", Decision.SUPPORTED)
    assert result.supporting_ids == tuple(
        evidence_id_for(f.loc(*span)) for span in cited
    )
    assert result == verify_guard(**data)


@pytest.mark.parametrize(
    "missing,reason", [(1, "outer"), (2, "middle"), (3, "inner"), (4, "call-site")]
)
def test_missing_lines(missing, reason):
    _, _, data = case(cited=[(i, i) for i in range(1, 5) if i != missing])
    review(data, reason)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("reverse", "order"),
        ("false", "polarity"),
        ("nearby", "Unrelated"),
        (0, "Omitted outer"),
        (1, "Omitted middle"),
        (2, "Omitted inner"),
    ],
)
def test_wrong_assertion(change, reason):
    f, _, data = case()
    prop = data["associations"][0]
    chain = list(prop.conditions)
    if change == "reverse":
        chain.reverse()
    elif change == "false":
        chain[1] = chain[1].model_copy(update={"branch": "if_false"})
    elif change == "nearby":
        chain[1] = chain[1].model_copy(update={"location": f.loc(1)})
    else:
        chain.pop(change)
    data["associations"] = [replace(prop, conditions=tuple(chain))]
    review(data, reason)


@pytest.mark.parametrize(
    "expression", ["a and (b or c)", "(\n  α and\n  β\n)", "items[1:3] == [2, 3]"]
)
def test_original_expression(expression):
    stop = expression.count("\n") + 1
    _, _, data = case(
        f"if {expression}:\n    send()\n", [(1, stop, expression, True)], stop + 1
    )
    review(data, "lexical", Decision.SUPPORTED)
    if stop > 1:
        _, _, data = case(
            f"if {expression}:\n    send()\n",
            [(1, stop, expression, True)],
            stop + 1,
            [(1, 1), (3, stop + 1)],
        )
        review(data, "lines [2]")


@pytest.mark.parametrize(
    "text,expected,line,transition",
    [
        ("if a: pass\n# else:\nelse:\n    send()", [(1, 1, "a", False)], 4, 3),
        (
            "if a: pass\nelif b: pass\nelif c:\n    send()",
            [(1, 1, "a", False), (2, 2, "b", False), (3, 3, "c", True)],
            4,
            2,
        ),
        (
            "if a: pass\nelif b: pass\nelse:\n    send()",
            [(1, 1, "a", False), (2, 2, "b", False)],
            4,
            3,
        ),
        (
            "if a: pass\nelse:\n    if b:\n        send()",
            [(1, 1, "a", False), (3, 3, "b", True)],
            4,
            2,
        ),
    ],
)
def test_branch_transitions(text, expected, line, transition):
    _, _, data = case(text, expected, line)
    review(data, "lexical", Decision.SUPPORTED)
    _, _, data = case(
        text, expected, line, [(i, i) for i in range(1, line + 1) if i != transition]
    )
    review(data, "Missing evidence")


@pytest.mark.parametrize(
    "change", ["empty", "location", "order", "expression", "polarity"]
)
def test_graph_disagreement(change):
    f, _, data = case()
    chain = list(f.edges[0].conditions)
    if change == "empty":
        chain = []
    elif change == "order":
        chain.reverse()
    else:
        fields = {"location": f.loc(3), "polarity": "if_false", "expression": "nearby"}
        chain[0] = chain[0].model_copy(
            update={"branch" if change == "polarity" else change: fields[change]}
        )
    f.edges[0] = f.edges[0].model_copy(update={"conditions": chain})
    review(data, "Graph conditions disagree")


def test_empty_metadata_and_early_return():
    _, _, data = case(
        "def fn():\n    if blocked: return\n    send()", [], 3, owner=("fn", 1, 3)
    )
    review(data, "No enclosing lexical guard")
    _, _, data = case(
        "def fn():\n    if blocked: return\n    if ready: send()",
        [(3, 3, "ready", True)],
        3,
        owner=("fn", 1, 3),
    )
    review(data, "lexical", Decision.SUPPORTED)


@pytest.mark.parametrize(
    "stmt",
    [
        "while ok: send()",
        "for x in xs: send()",
        "with ctx: send()",
        "try:\n        send()\n    except: pass",
        "ok and send()",
        "send() if ok else None",
        "lambda: send()",
        "[send() for x in xs]",
        "(send() for x in xs)",
        "assert send()",
    ],
)
def test_unsupported_context(stmt):
    text = "if a:\n    " + stmt
    line = next(i for i, s in enumerate(text.splitlines(), 1) if "send()" in s)
    _, _, data = case(text, [(1, 1, "a", True)], line)
    review(data, "Unsupported")


@pytest.mark.parametrize(
    "body,owner",
    [
        ("    def fn():\n        if b: send()", ("fn", 2, 3)),
        (
            "    class C:\n        def fn(self):\n            if b: send()",
            ("C.fn", 3, 4, "method"),
        ),
        (
            "    def fn():\n        def inner():\n            if b: send()",
            ("fn.inner", 3, 4),
        ),
    ],
)
def test_boundary(body, owner):
    line = len(body.splitlines()) + 1
    _, _, data = case("if a:\n" + body, [(line, line, "b", True)], line, owner=owner)
    review(data, "lexical", Decision.SUPPORTED)


@pytest.mark.parametrize(
    "text", ["if a: send(); send()", "if a: send(); (lambda: send())"]
)
def test_occurrence_ambiguity_before_guard_comparison(text):
    _, _, data = case(text, [(1, 1, "wrong", False)], 1)
    review(data, "Ambiguous call", Decision.AMBIGUOUS)


def test_cross_claim_and_file():
    _, other, data = case(second_file=True)
    review(data, "call-site")
    _, other, data = case()
    data.update(
        trace=other, associations=[replace(data["associations"][0], claim_index=1)]
    )
    review(data, "call-site")


@pytest.mark.parametrize("count", [0, 2])
def test_association_count(count):
    _, _, data = case()
    data["associations"] *= count
    review(data, "association", Decision.AMBIGUOUS if count else Decision.INSUFFICIENT)


@pytest.mark.parametrize(
    "problem",
    [
        "trace_query",
        "trace_revision",
        "graph_revision",
        "citation_revision",
        "site",
        "claim",
        "obligation",
        "kind",
        "owner",
        "fragment",
    ],
)
def test_invalid_inputs(problem):
    f, _, data = case()
    prop = data["associations"][0]
    trace = data["trace"]
    other = CommitRef(repo_id=f.revision.repo_id, commit="2" * 40)
    if problem == "trace_query":
        data["trace"] = replace(trace, query_id=UUID(int=19))
    elif problem == "trace_revision":
        data["trace"] = replace(trace, revision=other)
    elif problem in {"graph_revision", "citation_revision", "site"}:
        file = f.add_file("other.py", NEST, other)
        if problem != "graph_revision":
            del f.nodes[file.file_id]
        loc = f.loc(1, file=file)
        if problem == "site":
            data["associations"] = [replace(prop, site=loc)]
        elif problem == "citation_revision":
            evidence = SourceEvidence(location=loc, evidence_id=evidence_id_for(loc))
            data["trace"] = replace(
                trace, citations=(CitedSpan(evidence, file, "if a:\n"),)
            )
    elif problem == "kind":
        data["obligation"] = data["obligation"].model_copy(
            update={"kind": "call_target"}
        )
    else:
        fields = {
            "claim": ("claim_index", 4),
            "obligation": ("obligation_id", UUID(int=3)),
            "owner": ("owner_id", "unknown"),
            "fragment": ("fragment", "absent"),
        }
        field, value = fields[problem]
        data["associations"] = [replace(prop, **{field: value})]
    with pytest.raises(ValueError):
        verify_guard(**data)


@pytest.mark.parametrize("negative", [False, True])
def test_complete_billing_handoff(negative):
    guards = [(2, 2, "ready", True), (3, 3, "approved", True)]

    def billing(cited, runtime=False):
        return case(
            BILLING,
            guards,
            4,
            cited,
            owner=("charge", 1, 4),
            runtime=runtime,
            negative=negative,
        )[2]

    initial = review(billing([(4, 4)]), "outer")
    assert "inner" in initial.reason
    data = billing([(2, 4)])
    result = review(data, "lexical", Decision.SUPPORTED)
    assert result.supporting_ids == (data["trace"].citations[0].evidence.evidence_id,)
    runtime = billing([(2, 4)], True)
    assert runtime["trace"] == data["trace"]
    assert runtime["obligation"].obligation_id != result.obligation_id
    review(runtime, "no authentic execution record")
    review(billing([], True), "no authentic execution record")


@pytest.mark.parametrize(
    "path,text,reason",
    [
        ("billing.js", NEST, "language"),
        ("billing.py", NEST.replace("if a:", "if ?:"), "syntax"),
    ],
)
def test_unsupported_source(path, text, reason):
    _, _, data = case(text, path=path)
    review(data, reason)


def test_real_nearby_guard_is_unrelated():
    text = "if nearby: log()\nif ready: send()"
    f, _, data = case(text, [(2, 2, "ready", True)], 2)
    prop = data["associations"][0]
    wrong = ExecutionCondition(expression="nearby", branch="if_true", location=f.loc(1))
    data["associations"] = [replace(prop, conditions=(wrong,))]
    review(data, "Unrelated")


def test_multiline_call_and_crlf_expression_fragments():
    expr = "(α\r\n    and β)"
    text = f"if {expr}:\r\n    send(\r\n        1)"
    _, _, data = case(
        text, [(1, 2, expr, True)], 3, [(4, 4), (1, 1), (3, 3), (2, 2)], end=4
    )
    review(data, "lexical", Decision.SUPPORTED)


@pytest.mark.parametrize(
    "issue", ["absent_edge", "duplicate_edge", "wrong_owner", "stale_text"]
)
def test_binding_and_snapshot_rechecks(issue):
    f, _, data = case()
    if issue == "absent_edge":
        f.edges.clear()
    elif issue == "duplicate_edge":
        f.edges.extend(f.edges[:])
        review(data, "Ambiguous", Decision.AMBIGUOUS)
        return
    elif issue == "wrong_owner":
        wrong = f.add_file("owner.py", "pass")
        data["associations"] = [
            replace(data["associations"][0], owner_id=wrong.file_id)
        ]
    else:
        f.texts[f.file.file_id] = NEST.replace("if a:", "if z:")
        with pytest.raises(ValueError, match="citation differs"):
            verify_guard(**data)
        return
    review(data, "occurrence and graph disagree")


def test_guard_after_a_dedent():
    text = "if old:\n    pass\nif active:\n    send()"
    _, _, data = case(text, [(3, 3, "active", True)], 4)
    review(data, "lexical", Decision.SUPPORTED)


def test_shared_billing_draft_to_revised_handoff(
    query, graph, sources, call, draft, initial_evidence, recovered
):
    branch, runtime = generate_obligations(query, files=sources["files"])
    evidence = {e.evidence_id: e for e in (initial_evidence, recovered)}
    revised = GeneratedAnswer(
        answer_id=UUID(int=6),
        query_id=query.query_id,
        claims=[
            AnswerClaim(text=GUARD_CLAIM, evidence_ids=[recovered.evidence_id]),
            AnswerClaim(text="Whether send() ran in the last job is unknown."),
        ],
    )
    review_graph = {**graph, **sources, "relationships": [call]}

    def judge(answer, previous=None):
        traces = trace_claim_provenance(
            query,
            answer,
            previous_answer=previous,
            obligations=(branch, runtime),
            evidence=evidence,
            **sources,
        )
        results = []
        for trace, obligation in zip(traces, (branch, runtime)):
            prop = GuardProposition(
                answer.answer_id,
                trace.claim_index,
                obligation.obligation_id,
                trace.claim_text,
                call.source_id,
                call.site,
                "send",
                tuple(call.conditions) if obligation == branch else (),
            )
            results.append(
                verify_guard(
                    query, obligation, trace, associations=[prop], **review_graph
                )
            )
        return results

    (before,) = judge(draft)
    assert before.decision == Decision.INSUFFICIENT
    assert "outer" in before.reason and "inner" in before.reason
    after, unknown = judge(revised, draft)
    assert after.decision == Decision.SUPPORTED
    assert after.supporting_ids == (recovered.evidence_id,)
    assert unknown.decision == Decision.INSUFFICIENT and unknown.supporting_ids == ()
    assert (before.answer_id, after.answer_id) == (draft.answer_id, revised.answer_id)
