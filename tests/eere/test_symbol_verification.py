"""K2.2 uses synthetic graph records and real K1/K2.1 handoffs."""

from dataclasses import replace
from uuid import UUID

import pytest

from src.eere.obligations import generate_obligations
from src.eere.verification import (
    Decision,
    Proposition,
    trace_claim_provenance,
    verify_proposition,
)
from src.schemas.code import CodeSymbol, symbol_id_for
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import GraphNode, GraphRelationship
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import CommitRef, SourceFile, SourceLocation

SOURCE = """class Mailer:
    def send(self):
        pass
class Auditor:
    def send(self):
        pass
def dispatch():
    send()
    other(); send()
    send(); send()
    # send()
    "send()"
    def inner():
        send()
    return inner
def send(): pass
def send(): pass
def other(): pass
"""


class Fixture:
    def __init__(self, path="billing.py", text=SOURCE):
        self.revision = CommitRef(repo_id="example/billing", commit="1" * 40)
        self.files = {}
        self.symbols = {}
        self.nodes = {}
        self.texts = {}
        self.edges = []
        self.file = self.add_file(path, text)

    def add_file(self, path, text, revision=None):
        revision = revision or self.revision
        file = SourceFile(
            file_id=revision.file_id_for(path),
            revision=revision,
            path=path,
            line_count=len(text.splitlines()),
        )
        self.files[file.file_id] = file
        self.texts[file.file_id] = text
        self.nodes[file.file_id] = GraphNode(node_id=file.file_id, kind="file")
        return file

    def loc(self, line, end=None, file=None):
        return SourceLocation(
            file_id=(file or self.file).file_id, start_line=line, end_line=end or line
        )

    def symbol(self, name, start, end, kind="function", file=None):
        loc = self.loc(start, end, file)
        sid = symbol_id_for(loc, kind, name)
        self.symbols[sid] = CodeSymbol(
            symbol_id=sid, qualified_name=name, kind=kind, location=loc
        )
        self.nodes[sid] = GraphNode(node_id=sid, kind="symbol")
        return sid

    def edge(self, kind, owner, site, spelling, target=None, candidates=()):
        edge = GraphRelationship(
            source_id=owner,
            kind=kind,
            site=site,
            target_text=spelling,
            target_id=target,
            candidate_ids=list(candidates),
            resolution="resolved"
            if target
            else "uncertain"
            if candidates
            else "unresolved",
        )
        self.edges.append(edge)
        return edge

    def handoff(
        self,
        *,
        definition,
        owner,
        target,
        site,
        cited,
        selector=None,
        fragment=None,
        explicit_definition=False,
    ):
        name = self.symbols[target].qualified_name
        owner_name = (
            self.symbols[owner].qualified_name
            if owner in self.symbols
            else self.file.path
        )
        question = (
            f"Where is {name} defined?"
            if definition
            else f"Which function does {owner_name} call?"
        )
        query = UserQuery(query_id=UUID(int=1), revision=self.revision, text=question)
        if explicit_definition:
            obligation = EvidenceObligation(
                obligation_id=UUID(int=3),
                query_id=query.query_id,
                kind=ObligationKind.SOURCE_DEFINITION,
                requirement=f"Locate {name}.",
            )
        else:
            (obligation,) = generate_obligations(query, files=self.files)
        evidence = {}
        for location in cited:
            eid = evidence_id_for(location)
            evidence[eid] = SourceEvidence(evidence_id=eid, location=location)
        fragment = fragment or (
            f"{name} is defined here" if definition else f"{owner_name} calls {name}"
        )
        answer = GeneratedAnswer(
            query_id=query.query_id,
            answer_id=UUID(int=2),
            claims=[
                AnswerClaim(
                    text=fragment + " and it ran yesterday.",
                    evidence_ids=list(evidence),
                ),
                AnswerClaim(text="Separate claim."),
            ],
        )
        trace, uncited = trace_claim_provenance(
            query,
            answer,
            obligations=[obligation],
            evidence=evidence,
            files=self.files,
            source_texts=self.texts,
        )
        prop = Proposition(
            answer.answer_id,
            0,
            obligation.obligation_id,
            fragment,
            owner,
            site,
            target,
            name,
            selector,
        )
        return {
            "query": query,
            "obligation": obligation,
            "trace": trace,
            "associations": [prop],
            "relationships": self.edges,
            "nodes": self.nodes,
            "symbols": self.symbols,
            "files": self.files,
            "source_texts": self.texts,
        }, uncited


@pytest.fixture
def fixture():
    return Fixture()


@pytest.mark.parametrize(
    "name,kind,start,end,owner_info",
    [
        ("Mailer", "class", 1, 3, None),
        ("Mailer.send", "method", 2, 3, ("Mailer", 1, 3, "class")),
        ("Auditor.send", "method", 5, 6, ("Auditor", 4, 6, "class")),
        ("dispatch.inner", "function", 13, 14, ("dispatch", 7, 15, "function")),
        ("send", "function", 16, 16, None),
        ("send", "function", 17, 17, None),
    ],
)
def test_cited_definition_header(fixture, name, kind, start, end, owner_info):
    f = fixture
    owner = f.symbol(*owner_info) if owner_info else f.file.file_id
    target = f.symbol(name, start, end, kind)
    f.edge("defines", owner, f.loc(start, end), name, target)
    data, _ = f.handoff(
        definition=True,
        owner=owner,
        target=target,
        site=f.loc(start),
        cited=[f.loc(start)],
    )
    result = verify_proposition(**data)
    assert result.decision == Decision.SUPPORTED
    assert result.supporting_ids == (evidence_id_for(f.loc(start)),)
    assert result.associations[0].fragment != data["trace"].claim_text
    assert result == verify_proposition(**data)


@pytest.mark.parametrize("line", [8, 11, 12])
def test_other_syntax_is_not_declaration(fixture, line):
    f = fixture
    target = f.symbol("send", 16, 16)
    f.edge("defines", f.file.file_id, f.loc(line), "send", target)
    data, _ = f.handoff(
        definition=True,
        owner=f.file.file_id,
        target=target,
        site=f.loc(line),
        cited=[f.loc(line)],
    )
    assert verify_proposition(**data).decision == Decision.INSUFFICIENT


@pytest.mark.parametrize(
    "mixup",
    ["file", "class", "repeat", "qualified_name", "owner", "missing", "edge_target"],
)
def test_definition_identity_failures(fixture, mixup):
    f = fixture
    owner = f.symbol("Mailer", 1, 3, "class")
    actual = f.symbol("Mailer.send", 2, 3, "method")
    target = actual
    if mixup == "file":
        other = f.add_file("another.py", SOURCE)
        target = f.symbol("Mailer.send", 2, 3, "method", other)
    elif mixup in {"class", "edge_target"}:
        target = f.symbol("Auditor.send", 5, 6, "method")
    elif mixup == "repeat":
        owner = f.file.file_id
        actual = f.symbol("send", 16, 16)
        target = f.symbol("send", 17, 17)
    elif mixup == "owner":
        owner = f.symbol("Auditor", 4, 6, "class")
    location = f.symbols[actual].location
    if mixup != "missing":
        f.edge(
            "defines",
            owner,
            location,
            "send",
            target if mixup == "edge_target" else actual,
        )
    data, _ = f.handoff(
        definition=True,
        owner=owner,
        target=actual if mixup == "edge_target" else target,
        site=location,
        cited=[location],
    )
    if mixup == "qualified_name":
        data["associations"] = [
            replace(data["associations"][0], claimed_qualified_name="Auditor.send")
        ]
    result = verify_proposition(**data)
    assert result.decision == (
        Decision.INSUFFICIENT if mixup in {"owner", "missing"} else Decision.MISMATCH
    )
    assert not result.supporting_ids


def call_case(f, line=8, selector=None, cited=True, resolution="resolved"):
    owner = f.symbol("dispatch", 7, 15)
    target = f.symbol("send", 17, 17)
    if resolution == "resolved":
        f.edge("calls", owner, f.loc(line), "send", target)
    elif resolution == "uncertain":
        f.edge("calls", owner, f.loc(line), "send", candidates=[target])
    elif resolution == "unresolved":
        f.edge("calls", owner, f.loc(line), "send")
    return f.handoff(
        definition=False,
        owner=owner,
        target=target,
        site=f.loc(line),
        cited=[f.loc(line)] if cited else [],
        selector=selector,
    )


@pytest.mark.parametrize(
    "resolution,decision",
    [
        ("resolved", Decision.SUPPORTED),
        ("uncertain", Decision.AMBIGUOUS),
        ("unresolved", Decision.INSUFFICIENT),
        ("missing", Decision.INSUFFICIENT),
    ],
)
def test_call_resolution(fixture, resolution, decision):
    data, _ = call_case(fixture, resolution=resolution)
    result = verify_proposition(**data)
    assert result.decision == decision
    if resolution != "missing":
        (binding,) = result.occurrences
        assert binding.resolution == resolution and binding.spelling == "send"
        if resolution == "uncertain":
            assert binding.candidate_ids == (data["associations"][0].claimed_symbol_id,)
    assert bool(result.supporting_ids) == (decision == Decision.SUPPORTED)


@pytest.mark.parametrize(
    "line,selector,duplicate,decision",
    [
        (9, None, False, Decision.AMBIGUOUS),
        (9, "send", False, Decision.SUPPORTED),
        (10, "send", False, Decision.AMBIGUOUS),
        (8, "send", True, Decision.AMBIGUOUS),
        (11, None, False, Decision.INSUFFICIENT),
        (12, None, False, Decision.INSUFFICIENT),
        (14, None, False, Decision.INSUFFICIENT),
    ],
)
def test_occurrence_selection(fixture, line, selector, duplicate, decision):
    data, _ = call_case(fixture, line, selector)
    if line == 9:
        fixture.edge(
            "calls",
            data["associations"][0].owner_id,
            fixture.loc(9),
            "other",
            fixture.symbol("other", 18, 18),
        )
    if duplicate:
        fixture.edges.append(fixture.edges[0])
    result = verify_proposition(**data)
    assert result.decision == decision
    if duplicate:
        assert (
            len(result.occurrences) == 2
            and result.occurrences[0] == result.occurrences[1]
        )


@pytest.mark.parametrize(
    "change,decision",
    [
        ("target", Decision.MISMATCH),
        ("site", Decision.INSUFFICIENT),
        ("owner", Decision.INSUFFICIENT),
        ("uncited", Decision.INSUFFICIENT),
        ("missing", Decision.INSUFFICIENT),
        ("ambiguous", Decision.AMBIGUOUS),
    ],
)
def test_claim_local_associations(fixture, change, decision):
    f = fixture
    data, uncited = call_case(f)
    (prop,) = data["associations"]
    if change == "target":
        prop = replace(
            prop,
            claimed_symbol_id=f.symbol("other", 18, 18),
            claimed_qualified_name="other",
        )
    elif change == "site":
        prop = replace(prop, site=f.loc(9))
    elif change == "owner":
        prop = replace(prop, owner_id=f.symbol("other", 18, 18))
    elif change == "uncited":
        data["trace"] = uncited
        prop = replace(prop, claim_index=1, fragment=uncited.claim_text)
    data["associations"] = (
        [] if change == "missing" else [prop, prop] if change == "ambiguous" else [prop]
    )
    result = verify_proposition(**data)
    assert result.decision == decision and not result.supporting_ids


@pytest.mark.parametrize(
    "problem",
    ["commit", "repo", "dangling", "misindexed", "wrong_claim", "wrong_fragment"],
)
def test_malformed_handoff(fixture, problem):
    f = fixture
    data, _ = call_case(f)
    (prop,) = data["associations"]
    if problem in {"commit", "repo"}:
        rev = CommitRef(
            repo_id="other" if problem == "repo" else f.revision.repo_id,
            commit="2" * 40 if problem == "commit" else f.revision.commit,
        )
        f.add_file("stale.py", SOURCE, rev)
    elif problem == "dangling":
        f.edges[0] = f.edges[0].model_copy(update={"target_id": "0" * 32})
    elif problem == "misindexed":
        f.symbols["f" * 32] = f.symbols[prop.claimed_symbol_id]
    elif problem == "wrong_claim":
        data["associations"] = [replace(prop, answer_id=UUID(int=99))]
    else:
        data["associations"] = [replace(prop, fragment="not supplied")]
    with pytest.raises(ValueError):
        verify_proposition(**data)


@pytest.mark.parametrize(
    "path,text,reason",
    [
        ("billing.js", SOURCE, "Unsupported source language"),
        (
            "billing.py",
            SOURCE.replace("def dispatch():", "def dispatch(: "),
            "Cannot inspect source syntax",
        ),
    ],
)
def test_unavailable_syntax(path, text, reason):
    data, _ = call_case(Fixture(path, text))
    result = verify_proposition(**data)
    assert result.decision == Decision.INSUFFICIENT and reason in result.reason


def test_continued_definition_name_requires_more_than_first_line():
    f = Fixture(text="def \\\nsend(): pass\n")
    target = f.symbol("send", 1, 2)
    f.edge("defines", f.file.file_id, f.loc(1, 2), "send", target)
    data, _ = f.handoff(
        definition=True,
        owner=f.file.file_id,
        target=target,
        site=f.loc(1),
        cited=[f.loc(1)],
    )
    result = verify_proposition(**data)
    assert result.decision == Decision.INSUFFICIENT and not result.supporting_ids


@pytest.mark.parametrize(
    "mode", ["resolved", "uncertain", "missing_source", "bad_declaration"]
)
def test_cross_file_target_preserves_binding_and_citation_boundary(fixture, mode):
    f = fixture
    data, _ = call_case(f, resolution="missing")
    (prop,) = data["associations"]
    other = f.add_file("transport.py", "def send(): pass\n")
    remote = f.symbol("send", 1, 1, file=other)
    data["associations"] = [replace(prop, claimed_symbol_id=remote)]
    if mode == "uncertain":
        f.edge(
            "calls",
            prop.owner_id,
            prop.site,
            "send",
            candidates=[remote, prop.claimed_symbol_id],
        )
    else:
        f.edge("calls", prop.owner_id, prop.site, "send", remote)
    if mode == "missing_source":
        del f.texts[other.file_id]
    elif mode == "bad_declaration":
        f.texts[other.file_id] = "# def send(): pass\n"
    result = verify_proposition(**data)
    if mode == "resolved":
        assert result.decision == Decision.SUPPORTED
        assert result.supporting_ids == (evidence_id_for(prop.site),)
    elif mode == "uncertain":
        assert result.decision == Decision.AMBIGUOUS
        assert result.occurrences[0].candidate_ids == (remote, prop.claimed_symbol_id)
    else:
        assert result.decision == Decision.INSUFFICIENT and not result.supporting_ids


@pytest.mark.parametrize("resolution", ["uncertain", "unresolved"])
def test_open_definition_binding(fixture, resolution):
    f = fixture
    target = f.symbol("send", 16, 16)
    f.edge(
        "defines",
        f.file.file_id,
        f.loc(16),
        "send",
        candidates=[target] if resolution == "uncertain" else [],
    )
    data, _ = f.handoff(
        definition=True,
        owner=f.file.file_id,
        target=target,
        site=f.loc(16),
        cited=[f.loc(16)],
    )
    result = verify_proposition(**data)
    assert result.decision == Decision.INSUFFICIENT
    assert result.reason == "Definition binding is open."
    assert result.supporting_ids == ()


@pytest.mark.parametrize("expr", ["lambda: send()", "[send() for x in xs]"])
def test_implicit_scope_call_is_not_owned_by_outer_function(expr):
    f = Fixture(text=SOURCE.replace("    send()\n", f"    {expr}\n", 1))
    data, _ = call_case(f)
    result = verify_proposition(**data)
    assert result.decision == Decision.INSUFFICIENT
    assert result.supporting_ids == ()


def test_symbol_review_rejects_runtime_obligation(fixture):
    data, _ = call_case(fixture)
    query = UserQuery(
        query_id=data["query"].query_id,
        revision=fixture.revision,
        text="Did send() run in the last job?",
    )
    (runtime,) = generate_obligations(query, files=fixture.files)
    data.update(query=query, obligation=runtime)
    with pytest.raises(ValueError, match="definition or call-target"):
        verify_proposition(**data)


@pytest.mark.parametrize(
    "source,name,kind,start,end,owner_name",
    [
        ("def Kelvin(): pass\n", "Kelvin", "function", 1, 1, None),
        ("def \u212aelvin(): pass", "Kelvin", "function", 1, 1, None),
        ("def cafe\u0301(): pass\r", "caf\u00e9", "function", 1, 1, None),
        ("def \u2118ay(): pass\n", "\u2118ay", "function", 1, 1, None),
        ("async def \u212aelvin():\r\n    pass", "Kelvin", "function", 1, 2, None),
        ("class \uff23lient:\n    pass\n", "Client", "class", 1, 2, None),
        (
            "class \uff23lient:\r\n    def cafe\u0301(self): pass\r\n",
            "Client.caf\u00e9",
            "method",
            2,
            2,
            "Client",
        ),
        (
            "class \uff23lient:\n    async def \u212aelvin(self): pass",
            "Client.Kelvin",
            "method",
            2,
            2,
            "Client",
        ),
        ("def \u212aelvin \\\n    (): pass\n", "Kelvin", "function", 1, 2, None),
    ],
)
def test_r6_definition_header_preserves_pinned_evidence(
    source, name, kind, start, end, owner_name
):
    fixture = Fixture(text=source)
    owner = (
        fixture.symbol(owner_name, 1, end, kind="class")
        if owner_name
        else fixture.file.file_id
    )
    target = fixture.symbol(name, start, end, kind=kind)
    definition = fixture.loc(start, end)
    citation = fixture.loc(start)
    edge = fixture.edge("defines", owner, definition, name, target)
    # K1's current question grammar cannot generate some Unicode names.
    data, _ = fixture.handoff(
        definition=True,
        owner=owner,
        target=target,
        site=citation,
        cited=[citation],
        explicit_definition=not name.isascii(),
    )
    trace = data["trace"]
    (span,) = trace.citations
    result = verify_proposition(**data)
    assert result.decision is Decision.SUPPORTED
    assert result.diagnostics == ()
    assert result.supporting_ids == (evidence_id_for(citation),)
    assert span.evidence.location == citation
    assert span.text == source.splitlines(keepends=True)[start - 1]
    assert fixture.texts[fixture.file.file_id] == source
    assert fixture.symbols[target].location == definition
    assert result.occurrences[0].site == edge.site == definition
    assert result.occurrences[0].target_id == target


@pytest.mark.parametrize(
    "source,asserted,decision,construct",
    [
        ("def cafe\u0301x(): pass\n", "caf\u00e9", "target_mismatch", None),
        ("def \u212aelvin(): pass\n", "KELVIN", "target_mismatch", None),
        ("def \u212aelvin(: pass\n", "Kelvin", "insufficient", None),
        ("def \\\n\u212aelvin(): pass\n", "Kelvin", "insufficient", "continued_header"),
        (
            "async \\\n def \u212aelvin(): pass\n",
            "Kelvin",
            "insufficient",
            "continued_header",
        ),
    ],
)
def test_r6_definition_header_keeps_mismatches_and_unsupported_syntax_open(
    source, asserted, decision, construct
):
    fixture = Fixture(text=source)
    owner = fixture.file.file_id
    target = fixture.symbol(asserted, 1, fixture.file.line_count)
    fixture.edge(
        "defines", owner, fixture.loc(1, fixture.file.line_count), asserted, target
    )
    data, _ = fixture.handoff(
        definition=True,
        owner=owner,
        target=target,
        site=fixture.loc(1),
        cited=[fixture.loc(1)],
        explicit_definition=not asserted.isascii(),
    )
    result = verify_proposition(**data)
    assert result.decision == decision and not result.supporting_ids
    if decision == "target_mismatch":
        (fact,) = result.diagnostics
        assert fact.asserted_name == asserted
        assert fact.observed_name != asserted
        assert fact.observed_site == fixture.loc(1)
    else:
        (fact,) = result.diagnostics
        assert fact.reason.value == "unsupported_syntax"
        if construct:
            assert fact.construct_kind == construct
        else:
            assert "Cannot inspect source syntax" in result.reason


def test_r6_normalized_call_target_preserves_original_call_citation():
    fixture = Fixture(
        text="def dispatch():\n    \u212aelvin()\r\ndef \u212aelvin(): pass\n"
    )
    caller = fixture.symbol("dispatch", 1, 2)
    callee = fixture.symbol("Kelvin", 3, 3)
    fixture.edge("calls", caller, fixture.loc(2), "Kelvin", callee)
    data, _ = fixture.handoff(
        definition=False,
        owner=caller,
        target=callee,
        site=fixture.loc(2),
        cited=[fixture.loc(2)],
        selector="Kelvin",
    )
    result = verify_proposition(**data)
    assert result.decision is Decision.SUPPORTED
    assert result.occurrences[0].target_id == callee
    assert result.supporting_ids == (evidence_id_for(fixture.loc(2)),)
    assert data["trace"].citations[0].text == "    \u212aelvin()\r\n"
