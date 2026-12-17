"""Joint K2.V2.6 checks using native retrieval and independently issued EERE replay."""

import json
from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from src.eere import review
from src.eere.call_target_v2 import CallTargetVerifierV2
from src.eere.guard_verification_v2 import GuardVerifierV2
from src.eere.recovery import SearchChunksBatch, recover_search_chunks
from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    admit_replayed_graph_v2,
    lookup_occurrence_v2,
)
from src.eere.review import ObligationBatch
from src.eere.verification import Proposition
from src.eere.verification_v2 import (
    AssertionIntakeV2,
    ClaimBindingV2,
    DecisionV2,
    GuardAssertionV2,
    GuardPropositionV2,
    OccurrenceAssertionV2,
    PropositionV2,
    ReasonCodeV2,
    ReviewedAssertionV2,
    ReviewedObligationScopeV2,
)
from src.ingestion.snapshot import ingest_snapshot
from src.knowledge_graph import admission as s6
from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    RevisionV1,
    SourceFragmentV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_b4, native_handoff, native_traversal
from src.schemas.code import BranchKind, SymbolKind, symbol_id_for
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind
from src.schemas.recovery import EvidenceObligation, EvidenceStatus, ObligationKind
from src.schemas.repository import CommitRef, SourceLocation
from src.schemas.retrieval import CodeChunk, validate_chunk
from tests.eere.test_recovery_actions import context_from
from tests.eere.test_review import assoc, slot
from tests.eere.test_verification_v2 import citation, structural
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)
from tests.retrieval.test_native_adapter import arguments, chunk, issued
from tests.retrieval.test_native_handoff import cases
from tests.retrieval.test_native_traversal import options

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/native_d5"
GUARDED_FP = "54ca7766c6a84336b4f00ca1e642cdeae9880d321d5d7bcf9ba8cb05d356605f"
ALTERNATIVES_FP = "6665f951cdfeffa5d85236cdc5a52fd4ca211d2d49c6c4844a1e676a1036df6a"
APP = (
    "from lib import send\r\nif (\r\n    cafe\u0301\r\n):\r\n"
    "    é = 0; send(); send()\r\nelif other:\r\n    send()\r\nelse:\r\n    send()\r\n"
)
LIB = "def send(): pass\r\n"
SCOPE = "K2.V2.6 interoperability"


@pytest.fixture(scope="module", params=("guarded", "limited", "alternatives"))
def published(request):
    """Reconstruct the actual matched pair from the corrected published inputs."""
    name = request.param
    folder = FIXTURES / name
    raw = (folder / "evidence.json").read_bytes()
    inputs = json.loads((folder / "input.json").read_bytes())
    saved = json.loads((folder / "handoff.json").read_bytes())
    graph, case_inputs = cases(name)
    assert canonical_graph_evidence_v1(graph) == raw
    assert graph.fingerprint == (
        ALTERNATIVES_FP if name == "alternatives" else GUARDED_FP
    )
    chunks = tuple(CodeChunk.model_validate(item) for item in inputs["chunks"])
    assert chunks == case_inputs["chunks"]
    policy = inputs["policy"] | {
        "kinds": tuple(RelationKind(kind) for kind in inputs["policy"]["kinds"])
    }
    with issued(graph) as args:
        pair = native_handoff.retrieve_native_pair(
            **(
                args
                | {
                    "query": UserQuery.model_validate(inputs["query"]),
                    "candidate": decode_graph_evidence_v1(raw),
                    "chunks": chunks,
                    "seeds": tuple(inputs["seeds"]),
                    "scope_limits": s6.AdmissionScopeLimitsV1(**inputs["scope_limits"]),
                    "index_limits": IndexLimitsV1(**inputs["index_limits"]),
                    "policy": TraversalPolicyV1(**policy),
                    "budget": TraversalBudgetV1(**inputs["budget"]),
                    "selection_budget": inputs["selection_budget"],
                }
            )
        )
    actual = json.loads(native_handoff.serialize_native_handoff(pair))
    for arm in ("b3_run", "b4_run"):
        assert actual[arm]["run_id"] != saved[arm]["run_id"]
        actual[arm]["run_id"] = saved[arm]["run_id"]
    assert actual == saved
    return name, graph, pair


def test_published_exact_events_and_limit_meanings(published):
    """T01/T03/T04: distinguish pins, native IDs, and three different shortages."""
    name, graph, pair = published
    assert pair.binding == s6.ArtifactBindingV1(
        graph.content.revision,
        graph.content.contract,
        graph.fingerprint_policy,
        graph.fingerprint,
    )
    if name == "alternatives":
        opened, represented, fileless, unresolved = pair.events
        assert opened.identity == represented.identity == fileless.identity
        assert unresolved.identity != opened.identity
        assert [event.candidate_ordinal for event in pair.events] == [None, 0, 1, None]
        assert [event.outcome for event in pair.events] == [
            "candidates_opened",
            "discovered",
            "unavailable_endpoint",
            "unresolved",
        ]
        assert represented.native_target_id is not None
        assert fileless.native_target_id is fileless.walked_destination_id is None
        assert fileless.physical_site == represented.physical_site
        omitted = next(row for row in pair.inventory if row.identity == opened.identity)
        assert (omitted.projection, omitted.seen_events) == (
            "shared_omitted",
            (0, 1, 2),
        )
    else:
        first, second = pair.events[1:3]
        assert first.identity != second.identity
        assert first.native_target_id == second.native_target_id
        assert (first.physical_site.start_line, second.physical_site.start_line) == (
            5,
            6,
        )
        assert pair.evidence[0].guards[0].header.text == "if (\r\n    café\r\n):"
        if name == "limited":
            assert pair.trace.termination == "resource_limit"
            assert pair.trace.stopped_by == ("max_retained_steps",)
            assert pair.trace.counters.retained_steps == 4
            assert not pair.trace.scope_exhausted
            assert {link.status for link in pair.b4.diagnostics.links} == {
                "selected",
                "missing_cover",
                "selection_budget_excluded",
            }
        else:
            assert pair.trace.scope_exhausted and not pair.trace.stopped_by
            outer, inner = pair.evidence[-1].guards
            assert (outer.branch, inner.branch) == (BranchKind.IF_FALSE,) * 2
            assert outer.transition.next_condition == inner.condition
            assert [outer.transition.header.text, inner.transition.header.text] == [
                "elif other:",
                "else:",
            ]


@pytest.fixture(scope="module")
def historical(tmp_path_factory):
    """Real pinned Git bytes. The authorized revision is neither HEAD nor the worktree."""
    root = tmp_path_factory.mktemp("interop-history")
    pin = commit_fixture(root, {"app.py": APP, "lib.py": LIB})
    write_files(root, {"app.py": "newer_only()\n"})
    git(root, "add", "app.py")
    git(root, "commit", "-m", "later fixture revision")
    later = CommitRef(repo_id=pin.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty_only()\n"})
    config = configuration()
    revision = RevisionV1.from_shared(pin)

    def produce(*, plan):
        source = ingest_snapshot(
            root,
            plan.revision.to_shared(),
            plan.producer_config.ingestion.to_policy(),
            allowed_root=root,
        )
        return build(producers(source=source, config=plan.producer_config))

    owner = s6.create_admission_authority_v1(
        plan=s6.AuthorizedProducerPlanV1(str(root), revision, config),
        producer=produce,
        limits=s6.AuthorityLimitsV1(),
    )
    try:
        args = arguments(owner, s6.run_authorized_producer_v1(owner))
        s6_graph = s6.get_producer_output_v1(owner, args["produced"])
        replay = ReplayAuthorityV2(revision, config, root, root, SCOPE)
        fid = pin.file_id_for("app.py")
        chunks = (
            chunk(fid, APP.splitlines(keepends=True)[4], 5, 5),
            chunk(fid, "".join(APP.splitlines(keepends=True)[1:4]), 2, 4),
            chunk(pin.file_id_for("lib.py"), LIB),
            chunk(fid, "elif other:\r\n", 6, 6),
            chunk(fid, "    send()\r\n", 7, 7),
        )
        yield args, s6_graph, replay, chunks, later
    finally:
        s6.close_admission_authority_v1(owner)


def historical_pair(historical, *, query=None, cap=2):
    args, graph, _, chunks, _ = historical
    if query is not None:
        args = args | {"query": query}
    raw = canonical_graph_evidence_v1(graph)
    return native_handoff.retrieve_native_pair(
        **options(
            args,
            graph.content.revision.to_shared().file_id_for("app.py"),
            chunks=chunks,
            candidate=decode_graph_evidence_v1(raw),
        ),
        selection_budget=cap,
    )


@contextmanager
def independent_admission(historical):
    _, graph, replay, _, _ = historical
    token = admit_replayed_graph_v2(
        decode_graph_evidence_v1(canonical_graph_evidence_v1(graph)),
        authority=replay,
    )
    try:
        admitted = replay.admitted_graph(token, scope=SCOPE)
        assert admitted is not graph
        assert canonical_graph_evidence_v1(admitted) == canonical_graph_evidence_v1(
            graph
        )
        yield token, admitted
    finally:
        replay.revoke(token, scope=SCOPE)


def test_t01_t02_t03_historical_occurrences_and_independent_issuance(historical):
    args, graph, replay, _, later = historical
    pair = historical_pair(historical)
    fid = graph.content.revision.to_shared().file_id_for("app.py")
    row = json.loads(native_handoff.serialize_native_handoff(pair))
    assert row["binding"]["revision"] == graph.content.revision.to_shared().model_dump()
    assert row["binding"]["fingerprint"] == graph.fingerprint
    for value in (pair, row, pair.binding, args["produced"]):
        with pytest.raises(AdmissionError, match="issued replay admission"):
            replay.admitted_graph(value, scope=SCOPE)
        with pytest.raises(TypeError, match="decoded untrusted graph evidence"):
            admit_replayed_graph_v2(value, authority=replay)
    newer_authority = replace(replay, revision=RevisionV1.from_shared(later))
    with pytest.raises(AdmissionError, match="authorized pin"):
        admit_replayed_graph_v2(
            decode_graph_evidence_v1(canonical_graph_evidence_v1(graph)),
            authority=newer_authority,
        )

    with independent_admission(historical) as (token, artifact):
        assert artifact.content.source_texts[fid] == APP
        assert artifact.content.revision.to_shared() != later
        with pytest.raises(AdmissionError, match="Unknown or revoked"):
            replace(replay).admitted_graph(token, scope=SCOPE)
        for index, column in enumerate((12, 20)):
            event = pair.events[index + 1]
            assert event.identity == (RelationKind.CALLS, fid, index)
            record = lookup_occurrence_v2(
                token,
                event.identity,
                authority=replay,
                scope=SCOPE,
                artifact=artifact,
            )
            assert record is not None and record.call is not None
            assert record.call.source.span == ByteSpanV1(fid, 5, column, 5, column + 6)
            assert record.call.source.text == "send()"
            assert event.physical_site == record.site
        with pytest.raises(AdmissionError, match="Artifact is not"):
            lookup_occurrence_v2(
                token,
                pair.events[1].identity,
                authority=replay,
                scope=SCOPE,
                artifact=graph,
            )
        else_event = next(
            event for event in pair.events if event.physical_site.start_line == 9
        )
        else_guards = next(
            detail.guards
            for detail in pair.evidence
            if detail.event == else_event.event
        )
        assert [g.condition for g in else_guards] == [(fid, 0), (fid, 1)]
        assert [g.header.text for g in else_guards] == [
            "if (\r\n    cafe\u0301\r\n):",
            "elif other:",
        ]
        assert [g.transition.header.span.start_line for g in else_guards] == [6, 8]
        assert [g.branch for g in else_guards] == [BranchKind.IF_FALSE] * 2
        assert else_guards[0].transition.next_condition == (fid, 1)
        assert else_guards[1].transition.next_condition is None
    with pytest.raises(AdmissionError, match="Unknown or revoked"):
        replay.admitted_graph(token, scope=SCOPE)


def test_t05_common_issued_traversal_and_separate_selection(historical):
    expand = native_traversal.expand_neighborhood_v1
    issued_walks = []

    def record_walk(*args, **kwargs):
        result = expand(*args, **kwargs)
        issued_walks.append(result)
        return result

    with (
        patch.object(
            native_traversal,
            "expand_neighborhood_v1",
            side_effect=record_walk,
        ) as walk,
        patch.object(
            native_handoff, "project_b4_guards", wraps=native_handoff.project_b4_guards
        ) as project,
        patch.object(
            native_b4, "select_b3_chunks", wraps=native_b4.select_b3_chunks
        ) as b3,
        patch.object(
            native_b4, "select_b4_chunks", wraps=native_b4.select_b4_chunks
        ) as b4,
    ):
        pair = historical_pair(historical)

    walk.assert_called_once()
    project.assert_called_once()
    b3.assert_called_once()
    b4.assert_called_once()
    projection, resources = project.call_args.args
    assert resources.result is issued_walks[0] is projection.live_trace.result
    common = projection.common_input
    assert b3.call_args.args == (common,)
    assert b4.call_args.args[0] is common
    assert tuple(b3.call_args.kwargs) == ("selection_budget",)
    assert [f.name for f in fields(common)] == ["buckets", "events"]
    assert b4.call_args.args[1].events == pair.b4.diagnostics.guard_events
    assert pair.b3_run.run_id != pair.b4_run.run_id


def shared_snapshot(graph):
    content = graph.content
    return {
        "files": {row.file_id: row.to_shared() for row in content.files},
        "source_texts": content.source_texts,
        "nodes": {row.node_id: row.to_shared() for row in content.nodes},
        "symbols": {row.symbol_id: row.to_shared() for row in content.symbols},
        "relationships": [
            row.shared_value.to_shared()
            for row in content.records
            if row.shared_value is not None
        ],
    }


def single_arm_batch(plan, pair, arm, chunks, snapshot):
    """Test provider boundary. Revalidate source and retain exactly returned IDs."""
    assert pair.query_id == plan.request.query_id
    assert (
        pair.binding.revision.to_shared()
        == plan.scope.revision
        == plan.request.revision
    )
    run = pair.b3_run if arm == "b3" else pair.b4_run
    results = tuple(
        row for row in native_handoff.shared_results(pair) if row.run_id == run.run_id
    )[: plan.max_hits]
    corpus = {row.chunk_id: row for row in chunks}
    mapping = {}
    for row in results:
        original = corpus[row.chunk_id]
        checked = CodeChunk.model_validate(original.model_dump())
        validate_chunk(
            checked,
            plan.scope.revision,
            files=snapshot["files"],
            source_texts=snapshot["source_texts"],
        )
        mapping[row.chunk_id] = checked
    return SearchChunksBatch(plan.scope, plan.request, results, mapping)


def reviewed_judgment(replay, token, query, occurrence, citations, *, guard, correct):
    fid = occurrence.identity[1]
    text = (
        (
            "The complete execution guard is true."
            if correct
            else "There are no recorded execution guards."
        )
        if guard
        else "The call resolves to lib.send."
    )
    evidence = {item.evidence_id: item for item in citations}
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[AnswerClaim(text=text, evidence_ids=list(evidence))],
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        requirement=query.text,
        kind=ObligationKind.BRANCH_CONDITION if guard else ObligationKind.CALL_TARGET,
    )
    binding = ClaimBindingV2(
        query.query_id,
        RevisionV1.from_shared(query.revision),
        answer.answer_id,
        0,
        0,
        len(text),
        text,
        obligation.obligation_id,
    )
    anchor = SourceFragmentV1(occurrence.call_span, "send()")
    scope = ReviewedObligationScopeV2(
        query.query_id,
        binding.revision,
        obligation.obligation_id,
        obligation.requirement,
        obligation.kind,
        occurrence.identity,
        None,
        None,
        (anchor,),
        "review",
        "scope/2",
    )
    writer, reader = AssertionIntakeV2.provision(replay, scope=SCOPE)
    if guard:
        # A wrong complete inventory is independently reviewed as written.
        guards = (
            GuardAssertionV2((fid, 0), structural("café"), BranchKind.IF_TRUE, ()),
        )
        prop = GuardPropositionV2(binding, occurrence, guards if correct else ())
        verifier = GuardVerifierV2(
            authority=replay, reader=reader, scope=SCOPE
        ).verify_guard_v2
    else:
        target_file = query.revision.file_id_for("lib.py")
        location = SourceLocation(file_id=target_file, start_line=1, end_line=1)
        target = symbol_id_for(location, SymbolKind.FUNCTION, "send")
        prop = PropositionV2(binding, occurrence, target, "send")
        verifier = CallTargetVerifierV2(
            authority=replay,
            reader=reader,
            scope=SCOPE,
        ).verify_proposition_v2
    writer.register_reviewed(
        query,
        answer,
        obligation,
        ReviewedAssertionV2(prop, "review", "assertion/2", (anchor,)),
        graph=token,
        evidence=evidence,
        reviewed_scope=scope,
    )
    return verifier, (query, answer, obligation, prop), evidence


def test_t06_t07_retrieval_coverage_and_semantic_judgments_are_independent(historical):
    args, graph, replay, chunks, _ = historical
    pair = historical_pair(historical)
    query = args["query"]
    fid = query.revision.file_id_for("app.py")
    occurrence = OccurrenceAssertionV2(
        (RelationKind.CALLS, fid, 0),
        ByteSpanV1(fid, 5, 12, 5, 18),
        None,
        None,
        None,
        "module",
        structural("send"),
    )
    expected_call, expected_header = chunks[:2]
    assert [
        row.chunk_id
        for row in native_handoff.shared_results(pair)
        if row.run_id == pair.b4_run.run_id
    ] == [expected_call.chunk_id, expected_header.chunk_id]
    assert expected_header.chunk_id not in [
        row.chunk_id
        for row in native_handoff.shared_results(pair)
        if row.run_id == pair.b3_run.run_id
    ]
    assert not graph.content.control_flow_complete
    call = citation(fid, 5)
    header_location = expected_header.location
    header = SourceEvidence(
        location=header_location, evidence_id=evidence_id_for(header_location)
    )
    with independent_admission(historical) as (token, _):
        for guard, correct, cited, expected in (
            (False, True, (call,), ReasonCodeV2.TARGET_CORROBORATED),
            (True, True, (call,), ReasonCodeV2.REQUIRED_CITATION_MISSING),
            (True, True, (call, header), ReasonCodeV2.GUARDS_CORROBORATED),
            (True, False, (call, header), ReasonCodeV2.GUARD_SEQUENCE_MISMATCH),
        ):
            verifier, positionals, evidence = reviewed_judgment(
                replay,
                token,
                query,
                occurrence,
                cited,
                guard=guard,
                correct=correct,
            )
            judgment = verifier(*positionals, graph=token, evidence=evidence)
            assert judgment.reason_code is expected
            if expected is ReasonCodeV2.REQUIRED_CITATION_MISSING:
                assert judgment.decision is DecisionV2.INSUFFICIENT
                assert judgment.missing_spans == (ByteSpanV1(fid, 2, 0, 4, 2),)
            if guard and correct and header in cited:
                with patch.object(
                    review, "verify_guard", wraps=review.verify_guard
                ) as legacy:
                    with pytest.raises(AdmissionError, match="issued replay admission"):
                        verifier(*positionals, graph=pair, evidence=evidence)
                    legacy.assert_not_called()
                runtime = positionals[2].model_copy(
                    update={"kind": ObligationKind.RUNTIME_OBSERVATION}
                )
                with pytest.raises(ValueError, match="branch-condition obligation"):
                    verifier(
                        *positionals[:2],
                        runtime,
                        positionals[3],
                        graph=token,
                        evidence=evidence,
                    )


def legacy_context(historical):
    _, graph, _, _, _ = historical
    snapshot = shared_snapshot(graph)
    query = UserQuery(
        query_id=uuid4(),
        revision=graph.content.revision.to_shared(),
        text="Where is send defined?",
    )
    fid = query.revision.file_id_for("lib.py")
    location = SourceLocation(file_id=fid, start_line=1, end_line=1)
    target = symbol_id_for(location, SymbolKind.FUNCTION, "send")
    fragment = "send is defined in lib.py."
    answer = GeneratedAnswer(
        answer_id=uuid4(),
        query_id=query.query_id,
        claims=[AnswerClaim(text=fragment, evidence_ids=[])],
    )
    obligation = EvidenceObligation(
        obligation_id=uuid4(),
        query_id=query.query_id,
        kind=ObligationKind.SOURCE_DEFINITION,
        requirement=query.text,
    )
    proposition = Proposition(
        answer.answer_id,
        0,
        obligation.obligation_id,
        fragment,
        fid,
        location,
        target,
        "send",
        None,
    )
    context = context_from(
        {
            **snapshot,
            "query": query,
            "answer": answer,
            "evidence": {},
            "obligations": ObligationBatch(
                query_id=query.query_id,
                revision=query.revision,
                obligations=(obligation,),
            ),
            "propositions": [slot(query, answer, 0, 0, fragment, [assoc(proposition)])],
        }
    )
    return snapshot, context, obligation


@pytest.mark.parametrize(("arm", "limit"), (("b3", 1), ("b4", 1), ("b3", 2)))
def test_t08_scoped_recovery_consumes_exact_validated_single_run(
    historical, arm, limit
):
    snapshot, context, obligation = legacy_context(historical)
    _, _, _, chunks, _ = historical
    called = []

    def provider(plan):
        pair = historical_pair(historical, query=plan.request)
        batch = single_arm_batch(plan, pair, arm, chunks, snapshot)
        assert len(native_handoff.shared_results(pair)) > plan.max_hits
        assert len(batch.results) == plan.max_hits == limit
        expected = pair.b3_run if arm == "b3" else pair.b4_run
        assert {row.run_id for row in batch.results} == {expected.run_id}
        called.append(batch)
        return batch

    result = recover_search_chunks(
        context,
        obligation.obligation_id,
        max_recovery_attempts=1,
        max_hits=limit,
        provider=provider,
    )
    assert len(called) == 1, result.result.reason
    assert result.batch == called[0]
    assert set(result.batch.chunks) == {hit.chunk_id for hit in result.batch.results}
    assert len(result.candidates) == limit
    if limit == 2:
        assert result.result.status is EvidenceStatus.SATISFIED
        assert result.result.supporting_evidence_ids == [
            candidate.evidence_id
            for candidate in result.candidates
            if candidate.location.file_id
            == context.query.revision.file_id_for("lib.py")
        ]
    else:
        assert result.result.status is EvidenceStatus.MISSING


@pytest.mark.parametrize("fault", ("extra_mapping", "wrong_text", "combined"))
def test_t08_invalid_batches_fail_without_retry_or_candidate_review(historical, fault):
    snapshot, context, obligation = legacy_context(historical)
    _, _, _, chunks, _ = historical
    called = []

    def invalid_provider(plan):
        called.append(plan)
        fresh = historical_pair(historical, query=plan.request)
        batch = single_arm_batch(
            replace(plan, max_hits=1), fresh, "b4", chunks, snapshot
        )
        if fault == "extra_mapping":
            assert plan.max_hits == 2
            unused = next(c for c in chunks if c.chunk_id not in batch.chunks)
            return replace(batch, chunks=dict(batch.chunks) | {unused.chunk_id: unused})
        if fault == "wrong_text":
            (selected,) = batch.chunks.values()
            fabricated = selected.model_copy(update={"text": "not the pinned source"})
            return replace(batch, chunks={selected.chunk_id: fabricated})
        rows = native_handoff.shared_results(fresh)
        ids = {row.chunk_id for row in rows}
        return replace(
            batch,
            results=rows,
            chunks={c.chunk_id: c for c in chunks if c.chunk_id in ids},
        )

    result = recover_search_chunks(
        context,
        obligation.obligation_id,
        max_recovery_attempts=1,
        max_hits=2 if fault == "extra_mapping" else 1,
        provider=invalid_provider,
    )
    assert len(called) == 1, result.result.reason
    assert result.batch is None
    assert not result.candidates
    assert result.candidate_review is None
    assert "Chunk search failed or returned invalid evidence" in result.result.reason
