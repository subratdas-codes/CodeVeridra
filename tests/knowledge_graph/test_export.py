"""Real pinned producers and S6 admission; analyzed Python remains inert text."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.ingestion.snapshot import (
    BlobLimits,
    DiscoveryPolicy,
    IngestionError,
    IngestionPolicy,
    SnapshotIntegrityError,
    UnsupportedSourceError,
)
from src.knowledge_graph import admission as s6
from src.knowledge_graph import export
from src.knowledge_graph.adjacency import (
    IndexLimitsV1,
    build_adjacency_index_v1,
    release_adjacency_index_v1,
)
from src.knowledge_graph.conditions import ConditionPolicy
from src.knowledge_graph.consumer_contract import (
    SUPPORTED_PRODUCER_VERSIONS,
    ConditionConfigV1,
    GraphEvidenceV1,
    IngestionConfigV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    RevisionV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.traversal import (
    TraversalBudgetV1,
    TraversalPolicyV1,
    expand_neighborhood_v1,
)
from src.parsing.python_ast import SnapshotBudgetExceeded, SnapshotParsePolicy
from src.schemas.code import BranchKind
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef

IMPLEMENTATION = "7e454ae08da8ce7f0809b257952c155e44e52796"
APP = (
    "from lib import send\r\nif (\r\n    cafe\u0301\r\n):\r\n"
    "    \u00e9 = 0; send(); send()\r\nelif other:\r\n"
    "    send()\r\nelse:\r\n    send()\r\n"
)
LIB = "def send(): pass\r\n"


def git(root, *args):
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return (
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "-c",
                "user.name=S72 Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                *args,
            ],
            cwd=root,
            env=env,
            capture_output=True,
            check=True,
            timeout=10,
        )
        .stdout.decode()
        .strip()
    )


def repository(root, files):
    root.mkdir()
    git(root, "init", "--template=")
    for path, text in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    git(root, "add", "--all")
    git(root, "commit", "--allow-empty", "-m", "authorized source")
    return CommitRef(repo_id="s72/historical", commit=git(root, "rev-parse", "HEAD"))


def configuration(**changes):
    config = ProducerConfigV1(
        SUPPORTED_PRODUCER_VERSIONS,
        IMPLEMENTATION,
        ParserRuntimeV1("cpython", tuple(sys.version_info[:3]), (3, 11), "CVA1"),
        IngestionConfigV1.from_policy(IngestionPolicy(skip_unsupported=True)),
        ParsingConfigV1.from_policy(SnapshotParsePolicy()),
        ConditionConfigV1.from_policy(ConditionPolicy()),
        ("",),
    )
    return replace(config, **changes)


def plan_for(root, revision, config=None):
    return s6.AuthorizedProducerPlanV1(
        str(root), RevisionV1.from_shared(revision), config or configuration()
    )


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("s72-history") / "repo"
    revision = repository(root, {"app.py": APP, "lib.py": LIB})
    (root / "app.py").write_bytes(b"newer_only()\n")
    git(root, "add", "app.py")
    git(root, "commit", "-m", "later revision")
    (root / "app.py").write_bytes(b"dirty_only()\n")
    (root / "lib.py").write_bytes(b"def staged_only(): pass\n")
    git(root, "add", "lib.py")
    (root / "untracked.py").write_bytes(b"untracked_only()\n")
    return root, revision, plan_for(root, revision)


@pytest.fixture(scope="module")
def graph(history):
    root, _, plan = history
    return export.make_authorized_runner_v1(allowed_root=str(root))(plan=plan)


def test_historical_revision_ignores_later_staged_dirty_and_untracked(history, graph):
    root, revision, plan = history
    assert git(root, "rev-parse", "HEAD") != revision.commit
    assert {f.path for f in graph.content.files} == {"app.py", "lib.py"}
    assert graph.content.source_texts[revision.file_id_for("app.py")] == APP
    assert graph.content.source_texts[revision.file_id_for("lib.py")] == LIB
    assert graph.content.revision == plan.revision
    assert git(root, "status", "--porcelain").splitlines() == [
        "M app.py",
        "M  lib.py",
        "?? untracked.py",
    ]
    assert (root / "app.py").read_bytes() == b"dirty_only()\n"


def test_deterministic_canonical_evidence_and_complete_config(history, graph):
    root, _, plan = history
    again = export.make_authorized_runner_v1(allowed_root=str(root))(plan=plan)
    assert again is not graph
    assert canonical_graph_evidence_v1(again) == canonical_graph_evidence_v1(graph)
    assert again.fingerprint == graph.fingerprint
    assert again.content.producer_config == plan.producer_config
    assert again.content.producer_config.implementation_commit == IMPLEMENTATION
    assert again.content.control_flow_complete is False


def test_parallel_occurrences_unicode_crlf_guards_and_native_target(history, graph):
    _, revision, _ = history
    fid = revision.file_id_for("app.py")
    calls = [r for r in graph.content.records if r.identity[0] is RelationKind.CALLS]
    assert [r.identity for r in calls] == [
        (RelationKind.CALLS, fid, i) for i in range(4)
    ]
    first, second, _, otherwise = calls
    for row, col in ((first, 12), (second, 20)):
        assert row.call.source.text == "send()"
        assert row.call.source.span.start_line == row.call.source.span.end_line == 5
        assert (
            row.call.source.span.start_byte_column,
            row.call.source.span.end_byte_column,
        ) == (col, col + 6)
        assert row.native_resolution.state is Resolution.RESOLVED
    assert first.shared_value.target_id == second.shared_value.target_id
    lib_id = revision.file_id_for("lib.py")
    expected = hashlib.sha256(
        json.dumps(
            ["symbol", lib_id, "function", "send", 1], separators=(",", ":")
        ).encode()
    ).hexdigest()[:32]
    assert first.shared_value.target_id == expected
    outer, inner = otherwise.context.execution_guards
    assert (outer.condition, inner.condition) == ((fid, 0), (fid, 1))
    assert outer.branch is inner.branch is BranchKind.IF_FALSE
    assert outer.transition.next_condition == inner.condition
    assert [outer.transition.header.text, inner.transition.header.text] == [
        "elif other:",
        "else:",
    ]
    header = graph.content.conditions[0].header
    assert header.text == "if (\r\n    cafe\u0301\r\n):"
    assert (
        header.span.start_line,
        header.span.end_line,
        header.span.end_byte_column,
    ) == (2, 4, 2)


def test_effective_nondefault_policies_are_forwarded_without_substitution(
    history, monkeypatch
):
    root, revision, _ = history
    config = configuration(
        ingestion=IngestionConfigV1.from_policy(
            IngestionPolicy(
                discovery=DiscoveryPolicy(frozenset({"ignored"}), 200000, 100),
                blob_limits=BlobLimits(10000),
                max_eligible_files=10,
                max_source_bytes=30000,
                skip_unsupported=False,
            )
        ),
        parsing=ParsingConfigV1.from_policy(
            SnapshotParsePolicy(
                max_characters=10000,
                max_nodes=2000,
                max_depth=100,
                max_files=10,
                max_total_characters=30000,
                max_retained_nodes=5000,
                max_retained_observations=5000,
            )
        ),
        conditions=ConditionConfigV1.from_policy(
            ConditionPolicy(
                max_nodes=2000,
                max_depth=100,
                max_guard_entries=1000,
                max_characters=10000,
            )
        ),
    )
    spies = {}
    for name in (
        "ingest_snapshot",
        "parse_snapshot",
        "extract_file_conditions",
        "build_module_index",
        "build_graph_evidence_v1",
    ):
        spies[name] = Mock(wraps=getattr(export, name))
        monkeypatch.setattr(export, name, spies[name])
    plan = plan_for(root, revision, config)
    result = export.make_authorized_runner_v1(allowed_root=str(root))(plan=plan)
    assert result.content.producer_config == config == plan.producer_config
    assert spies["ingest_snapshot"].call_args.args[2] == config.ingestion.to_policy()
    assert spies["parse_snapshot"].call_args.args[1] == config.parsing.to_policy()
    assert all(
        call.kwargs["policy"] == config.conditions.to_policy()
        for call in spies["extract_file_conditions"].call_args_list
    )
    assert (
        spies["build_module_index"].call_args.args[2].source_roots
        == config.module_source_roots
    )
    assert (
        spies["build_graph_evidence_v1"].call_args.kwargs["producer_config"] == config
    )


def test_candidates_fileless_alternatives_keep_original_identities(tmp_path):
    root = tmp_path / "candidates"
    revision = repository(
        root,
        {
            "app.py": "import pkg\nimport missing\n",
            "one/pkg.py": "",
            "two/pkg/leaf.py": "",
        },
    )
    plan = plan_for(root, revision, configuration(module_source_roots=("one", "two")))
    result = export.make_authorized_runner_v1(allowed_root=str(root))(plan=plan)
    fid = revision.file_id_for("app.py")
    imports = [
        r for r in result.content.records if r.identity[0] is RelationKind.IMPORTS
    ]
    assert [r.identity for r in imports] == [
        (RelationKind.IMPORTS, fid, 0),
        (RelationKind.IMPORTS, fid, 1),
    ]
    assert imports[0].consolidated_resolution.state is Resolution.UNCERTAIN
    assert len(imports[0].consolidated_resolution.candidates) == 2
    assert imports[1].consolidated_resolution.state is Resolution.UNRESOLVED
    assert imports[0].identity in result.content.omitted_identities
    owner = s6.create_admission_authority_v1(
        plan=plan,
        producer=export.make_authorized_runner_v1(allowed_root=str(root)),
        limits=s6.AuthorityLimitsV1(),
    )
    try:
        receipt = s6.run_authorized_producer_v1(owner)
        scope = s6.open_admission_scope_v1(owner, limits=s6.AdmissionScopeLimitsV1())
        handle = s6.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
        trace = expand_neighborhood_v1(
            scope,
            handle,
            index,
            seeds=(fid,),
            policy=TraversalPolicyV1(
                kinds=(RelationKind.IMPORTS,),
                uncertainty="explore_candidates",
            ),
            budget=TraversalBudgetV1(1, 8, 32, 32, 2),
        )
        assert [s.candidate_ordinal for s in trace.steps] == [None, 0, 1, None]
        assert [s.outcome for s in trace.steps] == [
            "candidates_opened",
            "discovered",
            "unavailable_endpoint",
            "unresolved",
        ]
        s6.release_traversal_result_v1(scope, handle, trace)
        release_adjacency_index_v1(scope, handle, index)
    finally:
        s6.close_admission_authority_v1(owner)


def test_real_s6_local_and_fresh_replay_admission(history, graph):
    root, revision, plan = history
    owner = s6.create_admission_authority_v1(
        plan=plan,
        producer=export.make_authorized_runner_v1(allowed_root=str(root)),
        limits=s6.AuthorityLimitsV1(),
    )
    try:
        receipt = s6.run_authorized_producer_v1(owner)
        scope = s6.open_admission_scope_v1(owner, limits=s6.AdmissionScopeLimitsV1())
        local = s6.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(graph))
        fresh_receipt = s6.run_authorized_producer_v1(owner)
        replayed = s6.admit_replayed_graph_evidence_v1(
            owner, scope, candidate, produced=fresh_receipt
        )
        assert (
            s6.lookup_issued_admission_v1(scope, local).basis
            == "authorized_local_producer"
        )
        assert (
            s6.lookup_issued_admission_v1(scope, replayed).basis == "independent_replay"
        )
        record = s6.get_occurrence_evidence_v1(
            scope,
            replayed,
            (RelationKind.CALLS, revision.file_id_for("app.py"), 1),
            expected_binding=s6.lookup_issued_admission_v1(scope, replayed).binding,
        )
        assert record.call.source.span.start_byte_column == 20
        assert s6.get_producer_output_v1(owner, fresh_receipt) is not graph
        with pytest.raises(TypeError):
            s6.admit_replayed_graph_evidence_v1(
                owner, scope, graph, produced=fresh_receipt
            )
        wrong = replace(candidate, fingerprint="0" * 64)
        with pytest.raises(ValueError):
            s6.admit_replayed_graph_evidence_v1(
                owner, scope, wrong, produced=fresh_receipt
            )
    finally:
        s6.close_admission_authority_v1(owner)


@pytest.mark.parametrize(
    "files,successful,rejected",
    [({}, 0, 0), ({"empty.py": ""}, 1, 0), ({"bad.py": "def broken(:\n"}, 0, 1)],
)
def test_empty_and_syntax_rejected_sources_remain_explicit(
    tmp_path, files, successful, rejected
):
    root = tmp_path / "empty"
    revision = repository(root, files)
    result = export.make_authorized_runner_v1(allowed_root=str(root))(
        plan=plan_for(root, revision)
    )
    assert result.content.records == ()
    assert len(result.content.inventory.successful_file_ids) == successful
    assert len(result.content.inventory.rejected_files) == rejected
    assert result.content.control_flow_complete is False


@pytest.mark.parametrize("skip", [False, True])
def test_unsupported_blob_policy_is_respected(tmp_path, skip):
    root = tmp_path / "unsupported"
    revision = repository(
        root, {"binary.py": b"\0not-python", "good.py": "value = 1\n"}
    )
    plan = plan_for(
        root,
        revision,
        configuration(
            ingestion=IngestionConfigV1.from_policy(
                IngestionPolicy(skip_unsupported=skip)
            )
        ),
    )
    runner = export.make_authorized_runner_v1(allowed_root=str(root))
    if not skip:
        with pytest.raises(UnsupportedSourceError):
            runner(plan=plan)
    else:
        result = runner(plan=plan)
        assert {f.path for f in result.content.files} == {"good.py"}
        assert result.content.inventory.content_skips[0].reason_code == "binary_content"


def test_original_latin1_bom_and_empty_source_statistics_are_not_reconstructed(
    tmp_path,
):
    root = tmp_path / "encodings"
    revision = repository(
        root,
        {
            "latin.py": b"# coding: latin-1\r\ncaf\xe9 = 1\r\n",
            "bom.py": b"\xef\xbb\xbfvalue = 2\r\n",
            "empty.py": b"",
        },
    )
    result = export.make_authorized_runner_v1(allowed_root=str(root))(
        plan=plan_for(root, revision)
    )
    assert (
        result.content.source_texts[revision.file_id_for("latin.py")]
        == "# coding: latin-1\r\ncaf\u00e9 = 1\r\n"
    )
    assert (
        result.content.source_texts[revision.file_id_for("bom.py")] == "value = 2\r\n"
    )
    assert result.content.source_texts[revision.file_id_for("empty.py")] == ""


def test_analyzed_module_is_not_executed(tmp_path):
    marker = tmp_path / "must-not-exist"
    root = tmp_path / "inert"
    source = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')\nraise RuntimeError('analyzed code ran')\n"
    revision = repository(root, {"danger.py": source})
    result = export.make_authorized_runner_v1(allowed_root=str(root))(
        plan=plan_for(root, revision)
    )
    assert result.content.source_texts[revision.file_id_for("danger.py")] == source
    assert not marker.exists()


@pytest.mark.parametrize("value", [None, 1, Path("."), b"root"])
def test_factory_requires_exact_string_root(value):
    with pytest.raises(TypeError, match="allowed_root"):
        export.make_authorized_runner_v1(allowed_root=value)


@pytest.mark.parametrize("value", ["", " "])
def test_factory_rejects_empty_root(value):
    with pytest.raises(ValueError, match="nonempty"):
        export.make_authorized_runner_v1(allowed_root=value)


def test_factory_rejects_missing_and_file_roots(tmp_path):
    with pytest.raises(FileNotFoundError):
        export.make_authorized_runner_v1(allowed_root=str(tmp_path / "missing"))
    file = tmp_path / "file"
    file.write_text("text")
    with pytest.raises(ValueError, match="directory"):
        export.make_authorized_runner_v1(allowed_root=str(file))


def test_captured_root_survives_cwd_change_and_refuses_other_repository(
    history, tmp_path, monkeypatch
):
    root, revision, plan = history
    monkeypatch.chdir(root.parent)
    runner = export.make_authorized_runner_v1(allowed_root=root.name)
    monkeypatch.chdir(tmp_path)
    assert runner(plan=plan).content.revision == plan.revision
    other = tmp_path / "other"
    other_revision = repository(other, {"app.py": APP, "lib.py": LIB})
    with pytest.raises(IngestionError, match="authorized"):
        runner(plan=plan_for(other, other_revision))
    with pytest.raises(SnapshotIntegrityError):
        runner(plan=replace(plan, revision=RevisionV1(revision.repo_id, "0" * 40)))


@pytest.mark.parametrize("value", [None, {}, "plan"])
def test_runner_rejects_nonplan_inputs_before_ingestion(history, monkeypatch, value):
    root, _, _ = history
    ingest = Mock()
    monkeypatch.setattr(export, "ingest_snapshot", ingest)
    with pytest.raises(TypeError, match="AuthorizedProducerPlanV1"):
        export.make_authorized_runner_v1(allowed_root=str(root))(plan=value)
    ingest.assert_not_called()


def test_runtime_mismatch_and_bypass_mutation_reject_before_ingestion(
    history, monkeypatch
):
    root, _, plan = history
    ingest = Mock()
    monkeypatch.setattr(export, "ingest_snapshot", ingest)
    wrong_runtime = replace(plan.producer_config.runtime, version=(3, 11, 18))
    wrong = replace(
        plan, producer_config=replace(plan.producer_config, runtime=wrong_runtime)
    )
    runner = export.make_authorized_runner_v1(allowed_root=str(root))
    with pytest.raises(ValueError, match="runtime"):
        runner(plan=wrong)
    corrupted = replace(plan)
    object.__setattr__(corrupted, "repository_path", "")
    with pytest.raises(ValueError):
        runner(plan=corrupted)
    ingest.assert_not_called()


def test_parse_budget_failure_propagates(history):
    root, _, plan = history
    config = replace(
        plan.producer_config,
        parsing=ParsingConfigV1.from_policy(SnapshotParsePolicy(max_files=0)),
    )
    with pytest.raises(SnapshotBudgetExceeded):
        export.make_authorized_runner_v1(allowed_root=str(root))(
            plan=replace(plan, producer_config=config)
        )


STAGES = (
    "ingest_snapshot",
    "parse_snapshot",
    "extract_snapshot_symbols",
    "extract_snapshot_imports",
    "extract_snapshot_calls",
    "build_module_index",
    "resolve_imports",
    "resolve_calls",
    "consolidate_dependency_resolutions",
    "extract_file_conditions",
    "associate_dependency_conditions",
    "build_graph_nodes",
    "build_graph_relationships",
    "build_graph_snapshot",
    "build_graph_evidence_v1",
    "canonical_graph_evidence_v1",
)


@pytest.mark.parametrize("stage", STAGES)
def test_stage_failure_never_publishes_partial_evidence_and_authority_remains_usable(
    history, monkeypatch, stage
):
    root, _, plan = history
    owner = s6.create_admission_authority_v1(
        plan=plan,
        producer=export.make_authorized_runner_v1(allowed_root=str(root)),
        limits=s6.AuthorityLimitsV1(max_producer_runs=1),
    )
    failure = RuntimeError("producer stage failed")
    try:
        with monkeypatch.context() as patch:
            patch.setattr(export, stage, Mock(side_effect=failure))
            with pytest.raises(RuntimeError) as caught:
                s6.run_authorized_producer_v1(owner)
            assert caught.value is failure
        receipt = s6.run_authorized_producer_v1(owner)
        assert type(s6.get_producer_output_v1(owner, receipt)) is GraphEvidenceV1
    finally:
        s6.close_admission_authority_v1(owner)


def test_invalid_builder_output_rejects_before_return_and_s6_publication(
    history, monkeypatch
):
    root, _, plan = history
    monkeypatch.setattr(
        export, "build_graph_evidence_v1", lambda *args, **kwargs: object()
    )
    with pytest.raises(TypeError):
        export.make_authorized_runner_v1(allowed_root=str(root))(plan=plan)
