"""Genuine pinned Git S1-S6 integration; fixture repository code is never run.

The trusted test root selects paths, commits, policies and runner independently
of decoded candidates. No private S6 registry is edited or used for admission.
Expected occurrence ordinals, spans, guards and small-graph walks are specified
below independently of the production traversal/index helpers.
"""

import copy
import hashlib
import json
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path

import pytest

from src.ingestion.snapshot import IngestionPolicy, ingest_snapshot
from src.knowledge_graph import adjacency as ix
from src.knowledge_graph import admission as a
from src.knowledge_graph import traversal as t
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import ConditionPolicy, extract_file_conditions
from src.knowledge_graph.consumer_contract import (
    SUPPORTED_PRODUCER_VERSIONS,
    ConditionConfigV1,
    ContextEvidenceV1,
    GraphEvidenceV1,
    IngestionConfigV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    RevisionV1,
    UntrustedGraphEvidenceV1,
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.graph_snapshot import build_graph_snapshot
from src.knowledge_graph.nodes import build_graph_nodes
from src.knowledge_graph.relationships import build_graph_relationships
from src.parsing.call_resolution import resolve_calls
from src.parsing.calls import extract_snapshot_calls
from src.parsing.dependency_resolution import consolidate_dependency_resolutions
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    ModuleIndexPolicy,
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import (
    ObservationResult,
    SnapshotParsePolicy,
    parse_snapshot,
)
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.graph import NodeKind, RelationKind, Resolution
from src.schemas.repository import CommitRef
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files

IDENT = "cafe\u03010\u0301"
NORMALIZED = "caf\u00e90\u0301"
OLD_APP = (
    "from lib import send as dispatch\r\n"
    f"def {IDENT}():\r\n"
    "    if (\r\n"
    f"        {IDENT}\r\n"
    "    ):\r\n"
    "        if ready:\r\n"
    "            dispatch(); dispatch()\r\n"
    "        elif fallback:\r\n"
    "            dispatch(\r\n"
    "            )\r\n"
    "        else:\r\n"
    "            dispatch()\r\n"
    "    elif alternate:\r\n"
    "        dispatch()\r\n"
    "    else:\r\n"
    "        dispatch()\r\n"
    "if flag:\r\n"
    "    def maybe(): pass\r\n"
    "maybe()\r\n"
    "outside()\r\n"
    "anon = lambda: hidden()\r\n"
    f"{IDENT}()\r\n"
    "import pkg\r\n"
    "import twins\r\n"
    "import ns\r\n"
)
NEW_APP = (
    OLD_APP.replace("send as dispatch", "other as dispatch")
    .replace("if ready:", "if not ready:")
    .replace("            dispatch(); dispatch()\r\n", "            outside()\r\n", 1)
    .replace(
        "        else:\r\n            dispatch()\r\n",
        "        else:\r\n            dispatch(); dispatch()\r\n",
        1,
    )
    .replace(
        "if flag:\r\n    def maybe(): pass\r\n",
        "if flag:\r\n    def maybe(): pass\r\nelse:\r\n    def maybe(): pass\r\n",
    )
    + "def added(): dispatch()\r\n"
)
DEFAULT_BUDGET = t.TraversalBudgetV1(3, 256, 4096, 4096, 16)
CALLS = t.TraversalPolicyV1()
IMPORTS = t.TraversalPolicyV1(kinds=(RelationKind.IMPORTS,))
DOMAIN = b"codeveridra.graph-evidence.sha256/1\0"


def _config(roots):
    """Capture effective values at this trusted invocation, never from a candidate."""
    return ProducerConfigV1(
        SUPPORTED_PRODUCER_VERSIONS,
        git(Path(__file__).resolve().parents[2], "rev-parse", "HEAD"),
        ParserRuntimeV1("cpython", tuple(sys.version_info[:3]), (3, 11), "CVA1"),
        IngestionConfigV1.from_policy(IngestionPolicy(skip_unsupported=True)),
        ParsingConfigV1.from_policy(SnapshotParsePolicy()),
        ConditionConfigV1.from_policy(ConditionPolicy()),
        roots,
    )


def _runner(root, observations):
    def run(*, plan):
        assert Path(plan.repository_path) == root
        source = ingest_snapshot(
            root,
            plan.revision.to_shared(),
            plan.producer_config.ingestion.to_policy(),
            allowed_root=root,
        )
        parsed = parse_snapshot(source, plan.producer_config.parsing.to_policy())
        symbols = extract_snapshot_symbols(parsed)
        imports = extract_snapshot_imports(parsed)
        calls = extract_snapshot_calls(parsed)
        modules = build_module_index(
            imports,
            symbols,
            ModuleIndexPolicy(plan.producer_config.module_source_roots),
        )
        dependencies = consolidate_dependency_resolutions(
            parsed,
            calls,
            symbols,
            imports,
            modules,
            resolve_imports(imports, modules),
            resolve_calls(parsed, calls, symbols, imports, modules),
        )
        conditions = tuple(
            extract_file_conditions(
                entry, source, policy=plan.producer_config.conditions.to_policy()
            )
            for entry in parsed.files
            if type(entry) is ObservationResult
        )
        association = associate_dependency_conditions(
            parsed,
            source,
            modules,
            dependencies,
            conditions,
            policy=plan.producer_config.conditions.to_policy(),
        )
        relationships = build_graph_relationships(
            build_graph_nodes(symbols, association), source
        )
        snapshot = build_graph_snapshot(relationships, source)
        graph = build_graph_evidence_v1(
            snapshot, parsed, producer_config=plan.producer_config
        )
        observations.append((source, parsed, snapshot))
        return graph

    return run


def _authority(root, revision, config, observations):
    return a.create_admission_authority_v1(
        plan=a.AuthorizedProducerPlanV1(
            str(root), RevisionV1.from_shared(revision), config
        ),
        producer=_runner(root, observations),
        limits=a.AuthorityLimitsV1(),
    )


@dataclass(frozen=True)
class _Context:
    owner: a.TrustedAdmissionAuthorityV1
    scope: a.AdmissionScopeV1
    produced: a.AuthorizedProducerRunV1
    handle: a.AdmissionHandleV1
    index: ix.AdjacencyIndexV1
    graph: GraphEvidenceV1


@contextmanager
def _open(owner, produced, *, candidate=None):
    scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
    try:
        handle = (
            a.admit_local_graph_evidence_v1(owner, scope, produced=produced)
            if candidate is None
            else a.admit_replayed_graph_evidence_v1(
                owner, scope, candidate, produced=produced
            )
        )
        graph = a.get_producer_output_v1(owner, produced)
        index = ix.build_adjacency_index_v1(scope, handle, limits=ix.IndexLimitsV1())
        yield _Context(owner, scope, produced, handle, index, graph)
    finally:
        a.close_admission_scope_v1(owner, scope)


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("s64-source-history")
    first = commit_fixture(
        root,
        {
            "app.py": OLD_APP.encode("utf-8"),
            "lib.py": b"def send(): pass\ndef other(): pass\n",
            "one/pkg.py": b"",
            "two/pkg/leaf.py": b"",
            "one/twins.py": b"",
            "two/twins.py": b"",
            "src/__init__.py": b"",
            "src/rel/__init__.py": b"",
            "src/rel/app.py": b"from . import child\n",
            "src/rel/child.py": b"",
            "ns/leaf.py": b"",
            "bad.py": b"if :",
            "notes.txt": b"not Python",
        },
    )
    write_files(
        root,
        {
            "app.py": NEW_APP.encode("utf-8"),
            "lib.py": b"def send(): pass\ndef other():\n return 2\n",
        },
    )
    git(root, "add", "app.py", "lib.py")
    git(root, "commit", "-m", "changed definitions aliases calls and branch polarity")
    second = CommitRef(repo_id=first.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(
        root,
        {
            "app.py": b"raise RuntimeError('fixture must never execute')\n",
            "lib.py": b"def dirty_only(): pass\n",
        },
    )
    config = _config(("", "one", "two", "src"))
    old_seen, new_seen = [], []
    old_owner = _authority(root, first, config, old_seen)
    new_owner = _authority(root, second, config, new_seen)
    try:
        original = a.run_authorized_producer_v1(old_owner)
        rebuilt = a.run_authorized_producer_v1(old_owner)
        newer = a.run_authorized_producer_v1(new_owner)
        yield {
            "root": root,
            "first": first,
            "second": second,
            "config": config,
            "owner": old_owner,
            "new_owner": new_owner,
            "original": original,
            "rebuilt": rebuilt,
            "newer": newer,
            "old_seen": old_seen,
            "new_seen": new_seen,
        }
    finally:
        a.close_admission_authority_v1(old_owner)
        a.close_admission_authority_v1(new_owner)


@pytest.fixture(params=("local", "replay"))
def admitted(history, request):
    original = a.get_producer_output_v1(history["owner"], history["original"])
    candidate = (
        decode_graph_evidence_v1(canonical_graph_evidence_v1(original))
        if request.param == "replay"
        else None
    )
    produced = history["rebuilt"] if request.param == "replay" else history["original"]
    with _open(history["owner"], produced, candidate=candidate) as context:
        yield context


def _symbol(graph, name, path="app.py"):
    fid = graph.content.revision.to_shared().file_id_for(path)
    return next(
        s.symbol_id
        for s in graph.content.symbols
        if s.qualified_name == name and s.location.file_id == fid
    )


def _bfs(context, source, *, policy=CALLS, budget=DEFAULT_BUDGET):
    return t.breadth_first_v1(
        context.scope,
        context.handle,
        context.index,
        source,
        policy=policy,
        budget=budget,
    )


def _joined(context, trace, ordinal):
    event = a.TraversalEventRefV1(trace, ordinal)
    site = a.get_traversal_event_site_v1(
        context.scope, context.handle, event, expected_binding=trace.binding
    )
    full = a.get_traversal_event_evidence_v1(
        context.scope,
        context.handle,
        event,
        expected_binding=trace.binding,
        expected_choice=site.choice,
    )
    assert site.event is full.event is event
    assert event.result is trace and site.choice == full.choice
    assert (
        site.site.identity == full.occurrence.identity == trace.steps[ordinal].identity
    )
    return site, full


def _span(fragment):
    s = fragment.span
    return s.start_line, s.start_byte_column, s.end_line, s.end_byte_column


def test_pinned_ingestion_complete_plan_binding_and_fresh_replay(history, admitted):
    graph = admitted.graph
    fid = history["first"].file_id_for("app.py")
    assert graph.content.source_texts[fid] == OLD_APP
    assert graph.content.revision == RevisionV1.from_shared(history["first"])
    assert graph.content.producer_config == history["config"]
    assert graph.content.producer_config.runtime.version == tuple(sys.version_info[:3])
    binding = admitted.index.binding
    assert (
        binding == a.lookup_issued_admission_v1(admitted.scope, admitted.handle).binding
    )
    assert (
        binding.graph_contract,
        binding.fingerprint_policy,
        binding.fingerprint,
    ) == (
        "codeveridra.graph-evidence/1",
        "codeveridra.graph-evidence.sha256/1",
        graph.fingerprint,
    )
    assert binding.revision == graph.content.revision
    original = a.get_producer_output_v1(history["owner"], history["original"])
    rebuilt = a.get_producer_output_v1(history["owner"], history["rebuilt"])
    assert original is not rebuilt and canonical_graph_evidence_v1(
        original
    ) == canonical_graph_evidence_v1(rebuilt)
    assert history["old_seen"][0][0] is not history["old_seen"][1][0]
    assert history["old_seen"][0][1] is not history["old_seen"][1][1]
    assert history["old_seen"][0][2].ingestion.stats == history["old_seen"][0][0].stats
    assert (history["root"] / "app.py").read_bytes().startswith(b"raise RuntimeError")
    wire = json.loads(canonical_graph_evidence_v1(graph))
    content_bytes = json.dumps(
        wire["content"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    assert hashlib.sha256(DOMAIN + content_bytes).hexdigest() == graph.fingerprint
    assert graph.content.control_flow_complete is False
    assert any(
        n.node_id == history["first"].file_id_for("bad.py") and n.kind is NodeKind.FILE
        for n in admitted.index.nodes
    )


def test_exact_parallel_calls_unicode_byte_spans_and_native_selector(admitted):
    graph = admitted.graph
    fid = graph.content.revision.to_shared().file_id_for("app.py")
    caller, send = _symbol(graph, NORMALIZED), _symbol(graph, "send", "lib.py")
    trace = _bfs(admitted, caller, budget=replace(DEFAULT_BUDGET, max_depth=1))
    assert tuple(v.node_id for v in trace.visits) == (caller, send)
    assert [s.identity for s in trace.steps] == [
        (RelationKind.CALLS, fid, n) for n in range(6)
    ]
    assert [s.outcome for s in trace.steps] == ["discovered"] + [
        "already_discovered"
    ] * 5
    first, second = _joined(admitted, trace, 0)[1], _joined(admitted, trace, 1)[1]
    assert (
        first.occurrence.call.source.text
        == second.occurrence.call.source.text
        == "dispatch()"
    )
    assert _span(first.occurrence.call.source) == (7, 12, 7, 22)
    assert _span(second.occurrence.call.source) == (7, 24, 7, 34)
    assert first.occurrence.identity != second.occurrence.identity
    multiline = _joined(admitted, trace, 2)[1].occurrence.call.source
    assert multiline.text == "dispatch(\r\n            )" and _span(multiline) == (
        9,
        12,
        10,
        13,
    )
    module_trace = _bfs(admitted, fid)
    ordinal = next(
        i
        for i, s in enumerate(module_trace.steps)
        if s.identity == (RelationKind.CALLS, fid, 9)
    )
    unicode_call = _joined(admitted, module_trace, ordinal)[1].occurrence.call
    assert unicode_call.source.text == IDENT + "()" and _span(unicode_call.source) == (
        22,
        0,
        22,
        11,
    )
    assert unicode_call.callee.text == IDENT and _span(unicode_call.callee) == (
        22,
        0,
        22,
        9,
    )
    assert unicode_call.selector.target_parts == (NORMALIZED,)
    assert unicode_call.selector.text == NORMALIZED


def test_ordered_nested_headers_transitions_and_guard_free_same_trace(admitted):
    caller = _symbol(admitted.graph, NORMALIZED)
    trace = _bfs(admitted, caller)
    fid = admitted.graph.content.revision.to_shared().file_id_for("app.py")
    outer = next(c for c in admitted.graph.content.conditions if c.identity == (fid, 0))
    assert outer.ast_expression.text == IDENT and _span(outer.ast_expression) == (
        4,
        8,
        4,
        17,
    )
    assert outer.header.text == f"if (\r\n        {IDENT}\r\n    ):"
    assert _span(outer.header) == (3, 4, 5, 6)
    expected = [
        [(0, "if_true"), (1, "if_true")],
        [(0, "if_true"), (1, "if_true")],
        [(0, "if_true"), (1, "if_false"), (2, "if_true")],
        [(0, "if_true"), (1, "if_false"), (2, "if_false")],
        [(0, "if_false"), (3, "if_true")],
        [(0, "if_false"), (3, "if_false")],
    ]
    for n, guards in enumerate(expected):
        site, full = _joined(admitted, trace, n)
        assert [
            (g.condition[1], g.branch.value)
            for g in full.occurrence.context.execution_guards
        ] == guards
        assert site.site.site == full.occurrence.site
        _assert_guard_free(site)
    false_inner = _joined(admitted, trace, 3)[1].occurrence.context.execution_guards
    assert [g.transition.header.text for g in false_inner if g.transition] == [
        "elif fallback:",
        "else:",
    ]
    false_outer = _joined(admitted, trace, 5)[1].occurrence.context.execution_guards
    assert [g.transition.header.text for g in false_outer if g.transition] == [
        "elif alternate:",
        "else:",
    ]
    _assert_guard_free(admitted.index)
    assert trace == _bfs(
        admitted, caller
    )  # full-evidence joins cannot change common topology selection


def _assert_guard_free(value):
    pending, seen = [value], set()
    forbidden = {
        "execution_guards",
        "lexical_guards",
        "context",
        "header",
        "conditions",
        "occurrence",
        "producer_limitations",
        "verification_limitations",
    }
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        assert not isinstance(
            item,
            (
                GraphEvidenceV1,
                UntrustedGraphEvidenceV1,
                ContextEvidenceV1,
                a.AdmissionHandleV1,
                a.AdmissionScopeV1,
                a.TrustedAdmissionAuthorityV1,
            ),
        )
        if is_dataclass(item) and not isinstance(item, type):
            assert not forbidden.intersection(f.name for f in fields(item))
            pending.extend(getattr(item, f.name) for f in fields(item))
        elif isinstance(item, Mapping):
            pending.extend(item.values())
            pending.extend(item.keys())
        elif isinstance(item, tuple):
            pending.extend(item)


def test_unknown_and_empty_contexts_and_native_omissions_survive(admitted):
    fid = admitted.graph.content.revision.to_shared().file_id_for("app.py")
    trace = _bfs(admitted, fid)
    records = {}
    for ordinal, step in enumerate(trace.steps):
        if step.identity in (
            (RelationKind.CALLS, fid, 6),
            (RelationKind.CALLS, fid, 7),
            (RelationKind.CALLS, fid, 8),
        ):
            records[step.identity[2]] = _joined(admitted, trace, ordinal)[1].occurrence
    assert records[7].context.execution_guards == ()
    assert (
        records[8].context.execution_guards is None and records[8].shared_value is None
    )
    assert records[6].consolidated_resolution.state is Resolution.UNCERTAIN
    assert len(records[6].consolidated_resolution.candidates) == 1
    explored = _bfs(
        admitted, fid, policy=replace(CALLS, uncertainty="explore_candidates")
    )
    singleton = [
        s for s in explored.steps if s.identity == (RelationKind.CALLS, fid, 6)
    ]
    assert [s.outcome for s in singleton] == ["candidates_opened", "discovered"]
    assert (
        singleton[1].candidate_ordinal == 0
        and singleton[1].resolution is Resolution.UNCERTAIN
    )
    hidden = next(
        s for s in explored.steps if s.identity == (RelationKind.CALLS, fid, 8)
    )
    assert hidden.outcome == "unresolved"


def test_original_candidates_fileless_and_collapsed_ordinal_joins(admitted):
    rev = admitted.graph.content.revision.to_shared()
    fid = rev.file_id_for("app.py")
    trace = _bfs(
        admitted,
        fid,
        policy=replace(IMPORTS, uncertainty="explore_candidates"),
        budget=replace(DEFAULT_BUDGET, max_depth=1),
    )
    # Import ordinals: 0=aliased member; 1=pkg; 2=twins; 3=ns.
    pkg = [s for s in trace.steps if s.identity == (RelationKind.IMPORTS, fid, 1)]
    assert [s.candidate_ordinal for s in pkg] == [None, 0, 1]
    assert pkg[1].native_target_id == rev.file_id_for("one/pkg.py")
    assert pkg[2].outcome == "unavailable_endpoint" and pkg[2].native_target_id is None
    twins = [s for s in trace.steps if s.identity == (RelationKind.IMPORTS, fid, 2)]
    assert [s.candidate_ordinal for s in twins] == [None, 0, 1]
    assert [s.native_target_id for s in twins[1:]] == [
        rev.file_id_for("one/twins.py"),
        rev.file_id_for("two/twins.py"),
    ]
    ns = [s for s in trace.steps if s.identity == (RelationKind.IMPORTS, fid, 3)]
    # Namespace-only modules remain uncertain even as singleton alternatives.
    assert [s.outcome for s in ns] == ["candidates_opened", "unavailable_endpoint"]
    assert [s.candidate_ordinal for s in ns] == [None, 0]
    assert ns[1].native_target_id is None
    relative = rev.file_id_for("src/rel/app.py")
    collapsed = _bfs(
        admitted, relative, policy=replace(IMPORTS, uncertainty="explore_candidates")
    )
    assert [s.candidate_ordinal for s in collapsed.steps] == [None, 0, 1]
    assert [s.outcome for s in collapsed.steps] == [
        "candidates_opened",
        "discovered",
        "already_discovered",
    ]
    full = _joined(admitted, collapsed, 1)[1]
    assert full.occurrence.shared_value is None
    assert full.occurrence.nonrepresentable_reasons == ("distinct_targets_share_node",)
    changed = replace(full.choice, candidate_ordinal=1)
    with pytest.raises(ValueError, match="exact issued event"):
        a.get_traversal_event_evidence_v1(
            admitted.scope,
            admitted.handle,
            full.event,
            expected_binding=collapsed.binding,
            expected_choice=changed,
        )
    assert _joined(admitted, collapsed, 2)[1].choice.candidate_ordinal == 1


def test_reverse_bidirectional_and_minimum_candidate_witness(admitted):
    graph = admitted.graph
    caller, send = _symbol(graph, NORMALIZED), _symbol(graph, "send", "lib.py")
    reverse = _bfs(
        admitted,
        send,
        policy=replace(CALLS, direction="reverse"),
        budget=replace(DEFAULT_BUDGET, max_depth=1),
    )
    calls = [s for s in reverse.steps if s.identity[0] is RelationKind.CALLS]
    assert len(calls) == 6 and all(
        s.native_source_id == caller and s.native_target_id == send for s in calls
    )
    assert all(s.walk_direction == "reverse" and s.to_node_id == caller for s in calls)
    both = _bfs(
        admitted,
        caller,
        policy=replace(CALLS, direction="bidirectional"),
        budget=replace(DEFAULT_BUDGET, max_depth=1),
    )
    assert tuple(v.node_id for v in both.visits) == (
        caller,
        send,
        graph.content.revision.to_shared().file_id_for("app.py"),
    )
    path = t.minimum_hop_path_v1(
        admitted.scope,
        admitted.handle,
        admitted.index,
        caller,
        send,
        policy=CALLS,
        budget=t.TraversalBudgetV1(1, 2, 1, 1, 1),
    )
    assert path.witness == t.PathWitnessV1((caller, send), (0,), "resolved_static")
    assert path.trace.counters.completed_expansions == 0
    fid = graph.content.revision.to_shared().file_id_for("app.py")
    maybe = _symbol(graph, "maybe")
    candidate = t.minimum_hop_path_v1(
        admitted.scope,
        admitted.handle,
        admitted.index,
        fid,
        maybe,
        policy=replace(CALLS, uncertainty="explore_candidates"),
        budget=DEFAULT_BUDGET,
    )
    assert (
        candidate.witness.node_ids == (fid, maybe)
        and candidate.witness.uncertainty == "contains_candidates"
    )
    assert (
        candidate.trace.steps[candidate.witness.step_ordinals[0]].candidate_ordinal == 0
    )


def test_two_revisions_same_text_never_authorizes_substitution(history, admitted):
    with _open(history["new_owner"], history["newer"]) as newer:
        old_trace = _bfs(admitted, _symbol(admitted.graph, NORMALIZED))
        new_trace = _bfs(newer, _symbol(newer.graph, NORMALIZED))
        old = _joined(admitted, old_trace, 0)[1]
        second_call = next(
            n
            for n, s in enumerate(new_trace.steps)
            if s.identity
            == (RelationKind.CALLS, history["second"].file_id_for("app.py"), 2)
        )
        new = _joined(newer, new_trace, second_call)[1]
        assert (
            old.occurrence.call.source.text
            == new.occurrence.call.source.text
            == "dispatch()"
        )
        assert old.choice.native_target_id == _symbol(admitted.graph, "send", "lib.py")
        assert new.choice.native_target_id == _symbol(newer.graph, "other", "lib.py")
        assert [g.branch.value for g in old.occurrence.context.execution_guards] == [
            "if_true",
            "if_true",
        ]
        assert [g.branch.value for g in new.occurrence.context.execution_guards] == [
            "if_true",
            "if_false",
            "if_false",
        ]
        assert old.occurrence.identity != new.occurrence.identity
        assert (
            newer.graph.content.source_texts[history["second"].file_id_for("app.py")]
            == NEW_APP
        )
        assert (
            len(newer.graph.content.records) == len(admitted.graph.content.records) + 3
        )
        assert old_trace.binding != new_trace.binding
        with pytest.raises(ValueError, match="binding"):
            a.get_occurrence_evidence_v1(
                admitted.scope,
                admitted.handle,
                old.choice.identity,
                expected_binding=new_trace.binding,
            )
        with pytest.raises(a.AdmissionError):
            a.get_traversal_event_evidence_v1(
                admitted.scope,
                admitted.handle,
                new.event,
                expected_binding=old_trace.binding,
            )


def test_rehashed_modified_configuration_remains_untrusted(history, admitted):
    wire = json.loads(canonical_graph_evidence_v1(admitted.graph))
    wire["content"]["producer_config"]["implementation_commit"] = "f" * 40
    content = json.dumps(
        wire["content"], ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    wire["fingerprint"] = hashlib.sha256(DOMAIN + content).hexdigest()
    changed = decode_graph_evidence_v1(
        json.dumps(
            wire, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    )
    assert type(changed) is UntrustedGraphEvidenceV1
    with pytest.raises(ValueError, match="canonical content"):
        a.admit_replayed_graph_evidence_v1(
            history["owner"], admitted.scope, changed, produced=history["rebuilt"]
        )


def test_equal_value_copies_and_foreign_scope_are_not_issued(history, admitted):
    source = _symbol(admitted.graph, NORMALIZED)
    trace = _bfs(admitted, source)
    with pytest.raises(a.AdmissionError):
        t.breadth_first_v1(
            admitted.scope,
            copy.copy(admitted.handle),
            admitted.index,
            source,
            policy=CALLS,
            budget=DEFAULT_BUDGET,
        )
    with pytest.raises(a.AdmissionError):
        t.breadth_first_v1(
            admitted.scope,
            admitted.handle,
            copy.copy(admitted.index),
            source,
            policy=CALLS,
            budget=DEFAULT_BUDGET,
        )
    equal_trace = replace(trace)
    assert equal_trace == trace and equal_trace is not trace
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_evidence_v1(
            admitted.scope,
            admitted.handle,
            a.TraversalEventRefV1(equal_trace, 0),
            expected_binding=trace.binding,
        )
    with (
        _open(history["owner"], history["original"]) as other,
        pytest.raises(a.AdmissionError),
    ):
        a.get_traversal_event_site_v1(
            other.scope,
            other.handle,
            a.TraversalEventRefV1(trace, 0),
            expected_binding=trace.binding,
        )


def test_release_and_direct_native_absence_semantics(admitted):
    source = _symbol(admitted.graph, NORMALIZED)
    first, second = _bfs(admitted, source), _bfs(admitted, source)
    assert first == second and first is not second
    a.release_traversal_result_v1(admitted.scope, admitted.handle, first)
    with pytest.raises(a.AdmissionError):
        _joined(admitted, first, 0)
    _joined(admitted, second, 0)
    fid = admitted.graph.content.revision.to_shared().file_id_for("app.py")
    assert (
        a.get_occurrence_evidence_v1(
            admitted.scope,
            admitted.handle,
            (RelationKind.CALLS, fid, 999),
            expected_binding=second.binding,
        )
        is None
    )
    assert (
        a.get_topology_site_v1(
            admitted.scope,
            admitted.handle,
            (RelationKind.CALLS, fid, 999),
            expected_binding=second.binding,
        )
        is None
    )
    with pytest.raises(TypeError):
        a.get_occurrence_evidence_v1(
            admitted.scope,
            admitted.handle,
            (RelationKind.CALLS, fid, True),
            expected_binding=second.binding,
        )


@pytest.mark.parametrize("operation", ("admission", "index"))
def test_invalidation_preserves_unrelated_live_admission(admitted, operation):
    source = _symbol(admitted.graph, NORMALIZED)
    first = _bfs(admitted, source)
    other_handle = a.admit_local_graph_evidence_v1(
        admitted.owner, admitted.scope, produced=admitted.produced
    )
    other_index = ix.build_adjacency_index_v1(
        admitted.scope, other_handle, limits=ix.IndexLimitsV1()
    )
    other = replace(admitted, handle=other_handle, index=other_index)
    second = _bfs(other, source)
    if operation == "admission":
        a.invalidate_admission_v1(admitted.scope, admitted.handle)
    else:
        ix.release_adjacency_index_v1(admitted.scope, admitted.handle, admitted.index)
    with pytest.raises(a.AdmissionError):
        _joined(admitted, first, 0)
    _joined(other, second, 0)


def test_scope_and_authority_closure_use_public_lifecycle(history):
    observations = []
    owner = _authority(
        history["root"], history["first"], history["config"], observations
    )
    try:
        receipt = a.run_authorized_producer_v1(owner)
        graph = a.get_producer_output_v1(owner, receipt)
        contexts = []
        for _ in range(2):
            scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
            handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
            index = ix.build_adjacency_index_v1(
                scope, handle, limits=ix.IndexLimitsV1()
            )
            ctx = _Context(owner, scope, receipt, handle, index, graph)
            contexts.append((ctx, _bfs(ctx, _symbol(graph, NORMALIZED))))
        first, second = contexts
        a.close_admission_scope_v1(owner, first[0].scope)
        with pytest.raises(a.AdmissionError):
            _joined(first[0], first[1], 0)
        _joined(second[0], second[1], 0)
        a.close_admission_authority_v1(owner)
        with pytest.raises(a.AdmissionError):
            _joined(second[0], second[1], 0)
    finally:
        a.close_admission_authority_v1(owner)


@pytest.fixture(scope="module")
def topology_history(tmp_path_factory):
    root = tmp_path_factory.mktemp("s64-topology-history")
    first = commit_fixture(
        root,
        {
            "a.py": b"import b\nimport x\n",
            "b.py": b"import c\n",
            "c.py": b"import x\n",
            "x.py": b"import y\n",
            "y.py": b"",
            "z.py": b"",
        },
    )
    write_files(root, {"a.py": b"import y\n"})
    git(root, "add", "a.py")
    git(root, "commit", "-m", "newer topology")
    write_files(root, {"a.py": b"dirty_only()\n"})
    config = _config(("",))
    owner = _authority(root, first, config, [])
    try:
        receipt = a.run_authorized_producer_v1(owner)
        yield owner, receipt, first
    finally:
        a.close_admission_authority_v1(owner)


def test_historical_bfs_multiseed_dfs_reopening_and_path(topology_history):
    owner, receipt, revision = topology_history
    with _open(owner, receipt) as ctx:
        A, B, C, X, Y = (
            revision.file_id_for(f"{name}.py") for name in ("a", "b", "c", "x", "y")
        )
        assert ctx.graph.content.source_texts[A] == "import b\nimport x\n"
        bfs = _bfs(ctx, A, policy=IMPORTS)
        assert tuple(v.node_id for v in bfs.visits) == (A, B, X, C, Y)
        multi = t.expand_neighborhood_v1(
            ctx.scope,
            ctx.handle,
            ctx.index,
            (C, A, C),
            policy=IMPORTS,
            budget=DEFAULT_BUDGET,
        )
        assert multi.seeds == (C, A) and multi.counters.input_seeds == 3
        assert tuple(v.node_id for v in multi.visits) == (C, A, X, B, Y)
        assert tuple(v.seed_id for v in multi.visits) == (C, A, C, A, C)
        dfs = t.depth_first_v1(
            ctx.scope, ctx.handle, ctx.index, A, policy=IMPORTS, budget=DEFAULT_BUDGET
        )
        assert tuple(v.node_id for v in dfs.visits) == (A, B, C, X, X, Y)
        assert [v.depth for v in dfs.visits] == [0, 1, 2, 3, 1, 2]
        assert [v.parent_step for v in dfs.visits] == [None, 0, 1, 2, 3, 4]
        assert dfs.steps[3].outcome == "shallower_revisit"
        assert (
            dfs.counters.discovered_nodes,
            dfs.counters.retained_visits,
            dfs.counters.expanded_states,
        ) == (5, 6, 5)
        shortest = t.minimum_hop_path_v1(
            ctx.scope,
            ctx.handle,
            ctx.index,
            A,
            Y,
            policy=IMPORTS,
            budget=DEFAULT_BUDGET,
        )
        assert shortest.witness == t.PathWitnessV1((A, X, Y), (1, 3), "resolved_static")
        assert [
            shortest.trace.steps[n].identity for n in shortest.witness.step_ordinals
        ] == [(RelationKind.IMPORTS, A, 1), (RelationKind.IMPORTS, X, 0)]
        assert shortest.trace.counters.completed_expansions == 2
        _joined(ctx, shortest.trace, 3)
        assert dfs == t.depth_first_v1(
            ctx.scope, ctx.handle, ctx.index, A, policy=IMPORTS, budget=DEFAULT_BUDGET
        )
        assert bfs == _bfs(ctx, A, policy=IMPORTS)


def test_historical_resource_scope_status_and_exact_boundaries(topology_history):
    owner, receipt, revision = topology_history
    with _open(owner, receipt) as ctx:
        A, X, Y, Z = (
            revision.file_id_for(f"{name}.py") for name in ("a", "x", "y", "z")
        )
        zero = t.minimum_hop_path_v1(
            ctx.scope,
            ctx.handle,
            ctx.index,
            A,
            A,
            policy=IMPORTS,
            budget=t.TraversalBudgetV1(0, 1, 0, 0, 1),
        )
        assert zero.witness == t.PathWitnessV1((A,), (), "resolved_static")
        depth = t.minimum_hop_path_v1(
            ctx.scope,
            ctx.handle,
            ctx.index,
            A,
            Y,
            policy=IMPORTS,
            budget=replace(DEFAULT_BUDGET, max_depth=1),
        )
        assert (
            depth.status == "not_found_within_scope"
            and depth.trace.depth_boundary_reached
        )
        absent = t.minimum_hop_path_v1(
            ctx.scope,
            ctx.handle,
            ctx.index,
            A,
            Z,
            policy=IMPORTS,
            budget=DEFAULT_BUDGET,
        )
        assert (
            absent.status == "not_found_within_scope"
            and absent.trace.termination == "frontier_exhausted"
        )
        for work, steps, reasons in (
            (0, 0, ("max_edge_examinations", "max_retained_steps")),
            (0, 8, ("max_edge_examinations",)),
            (8, 0, ("max_retained_steps",)),
        ):
            truncated = t.minimum_hop_path_v1(
                ctx.scope,
                ctx.handle,
                ctx.index,
                A,
                Y,
                policy=IMPORTS,
                budget=t.TraversalBudgetV1(3, 8, work, steps, 1),
            )
            assert truncated.status == "truncated" and truncated.witness is None
            assert (
                not truncated.trace.scope_exhausted
                and truncated.trace.stopped_by == reasons
            )
            assert truncated.trace.counters.completed_expansions == 0
        node = _bfs(ctx, A, policy=IMPORTS, budget=t.TraversalBudgetV1(3, 1, 1, 1, 1))
        assert node.steps[0].outcome == "node_budget_blocked" and node.stopped_by == (
            "max_discovered_nodes",
        )
        equal = t.minimum_hop_path_v1(
            ctx.scope,
            ctx.handle,
            ctx.index,
            A,
            X,
            policy=IMPORTS,
            budget=t.TraversalBudgetV1(1, 3, 2, 2, 1),
        )
        assert (
            equal.status == "found"
            and len(equal.trace.steps) == 2
            and equal.trace.counters.completed_expansions == 0
        )
        isolated = _bfs(
            ctx, Z, policy=IMPORTS, budget=t.TraversalBudgetV1(1, 1, 0, 0, 1)
        )
        assert isolated.scope_exhausted and isolated.termination == "frontier_exhausted"
        assert isolated.counters.completed_expansions == 1
        with pytest.raises(ValueError, match="seed"):
            t.expand_neighborhood_v1(
                ctx.scope,
                ctx.handle,
                ctx.index,
                (A, A),
                policy=IMPORTS,
                budget=replace(DEFAULT_BUDGET, max_seeds=1),
            )
