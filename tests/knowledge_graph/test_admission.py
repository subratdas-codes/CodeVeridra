"""S6 issuance tests; synthetic runners are trusted test doubles, not provenance.

Historical cases below execute actual authorized S1-S5 producers from pinned Git
objects. Fixture repository code is parsed only, never imported or executed.
"""

import copy
import json
import multiprocessing
import os
import pickle
import weakref
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from src.ingestion.snapshot import ingest_snapshot
from src.knowledge_graph import admission as a
from src.knowledge_graph.adjacency import IndexLimitsV1, build_adjacency_index_v1
from src.knowledge_graph.consumer_contract import (
    RevisionV1,
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)
from tests.knowledge_graph.test_graph_evidence_decoder import seal
from tests.knowledge_graph.test_graph_evidence_replay import promote_singleton

ROOT = str(Path(__file__).resolve().parents[2])


@pytest.fixture(scope="module")
def graph():
    return build(
        producers(
            [
                (
                    "app.py",
                    "from lib import send\nimport missing\nif flag:\n def maybe(): pass\nmaybe()\nsend(); send()\nf=lambda: hidden()\n",
                ),
                ("lib.py", "def send(): pass\ndef other(): pass\n"),
            ]
        )
    )


def authority_for(graph, *, runner=None, limits=None, plan=None):
    # Explicit trusted TEST root. This fixture does not claim source provenance.
    if runner is None:

        def runner(*, plan):
            return graph

    return a.create_admission_authority_v1(
        plan=plan
        or a.AuthorizedProducerPlanV1(
            ROOT, graph.content.revision, graph.content.producer_config
        ),
        producer=runner,
        limits=limits or a.AuthorityLimitsV1(),
    )


@pytest.fixture
def context(graph):
    authority = authority_for(graph)
    scope = a.open_admission_scope_v1(authority, limits=a.AdmissionScopeLimitsV1())
    produced = a.run_authorized_producer_v1(authority)
    handle = a.admit_local_graph_evidence_v1(authority, scope, produced=produced)
    yield authority, scope, produced, handle
    a.close_admission_authority_v1(authority)


def test_defaults_and_exact_owned_output(context, graph):
    authority, scope, receipt, handle = context
    assert a.AuthorityLimitsV1() == a.AuthorityLimitsV1(8, 8)
    assert a.AdmissionScopeLimitsV1() == a.AdmissionScopeLimitsV1(8, 8, 32)
    assert a.get_producer_output_v1(authority, receipt) is graph
    info = a.lookup_issued_admission_v1(scope, handle)
    assert info.basis == "authorized_local_producer"
    assert info.binding == a.ArtifactBindingV1(
        graph.content.revision,
        "codeveridra.graph-evidence/1",
        "codeveridra.graph-evidence.sha256/1",
        graph.fingerprint,
    )
    for _ in range(2):
        assert (
            a.lookup_issued_admission_v1(scope, handle, expected_binding=info.binding)
            == info
        )


@pytest.mark.parametrize(
    "cls",
    [
        a.TrustedAdmissionAuthorityV1,
        a.AdmissionScopeV1,
        a.AuthorizedProducerRunV1,
        a.AdmissionHandleV1,
    ],
)
def test_no_public_opaque_constructor(cls):
    with pytest.raises(TypeError, match="issuance"):
        cls()


@pytest.mark.parametrize(
    "clone", [copy.copy, copy.deepcopy, lambda value: object.__new__(type(value))]
)
@pytest.mark.parametrize("part", ["authority", "scope", "receipt", "handle"])
def test_new_equal_or_fabricated_objects_never_issue(context, clone, part):
    authority, scope, receipt, handle = context
    if part == "authority":
        operation = lambda: a.get_producer_output_v1(clone(authority), receipt)
    elif part == "scope":
        operation = lambda: a.lookup_issued_admission_v1(clone(scope), handle)
    elif part == "receipt":
        operation = lambda: a.admit_local_graph_evidence_v1(
            authority, scope, produced=clone(receipt)
        )
    else:
        operation = lambda: a.lookup_issued_admission_v1(scope, clone(handle))
    with pytest.raises(a.AdmissionError):
        operation()


@pytest.mark.parametrize("part", [0, 1, 2, 3])
def test_opaque_objects_cannot_be_serialized(context, part):
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(context[part])
    with pytest.raises(TypeError, match="serialized"):
        multiprocessing.reduction.ForkingPickler.dumps(context[part])


def test_diagnostic_equal_fields_or_expected_digest_are_not_authority(context, graph):
    authority, scope, receipt, handle = context
    info = a.lookup_issued_admission_v1(scope, handle)
    reconstructed = a.AdmissionInfoV1(info.binding, "independent_replay")
    with pytest.raises(TypeError):
        a.lookup_issued_admission_v1(scope, reconstructed)
    with pytest.raises(TypeError):
        a.admit_local_graph_evidence_v1(authority, scope, produced=graph)
    with pytest.raises(TypeError):
        a.admit_local_graph_evidence_v1(
            authority, scope, produced=receipt, expected_fingerprint=graph.fingerprint
        )


def test_replay_retains_only_owned_output_and_plan_only_runner_input(graph):
    calls = []

    def runner(*, plan):
        calls.append(plan)
        return graph

    authority = authority_for(graph, runner=runner)
    try:
        scope = a.open_admission_scope_v1(authority, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(authority)
        candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(graph))
        handle = a.admit_replayed_graph_evidence_v1(
            authority, scope, candidate, produced=receipt
        )
        assert len(calls) == 1 and calls[0].revision == graph.content.revision
        assert a.lookup_issued_admission_v1(scope, handle).basis == "independent_replay"
        record = graph.content.records[0]
        info = a.lookup_issued_admission_v1(scope, handle)
        assert (
            a.get_occurrence_evidence_v1(
                scope, handle, record.identity, expected_binding=info.binding
            )
            is record
        )
        assert candidate.content is not graph.content
        with pytest.raises(TypeError):
            a.admit_replayed_graph_evidence_v1(
                authority, scope, candidate, produced=graph
            )
        with pytest.raises(TypeError):
            a.admit_replayed_graph_evidence_v1(
                authority, scope, graph, produced=receipt
            )
    finally:
        a.close_admission_authority_v1(authority)


def test_rehashed_uncertain_to_resolved_is_not_trusted():
    original = build(
        producers(
            [("app.py", "if flag:\n def target(): pass\ndef other(): pass\ntarget()\n")]
        )
    )
    authority = authority_for(original)
    try:
        scope = a.open_admission_scope_v1(authority, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(authority)
        wire = promote_singleton(json.loads(canonical_graph_evidence_v1(original)))
        candidate = decode_graph_evidence_v1(seal(wire))
        assert (
            next(r for r in original.content.records if r.call).native_resolution.state
            is Resolution.UNCERTAIN
        )
        assert (
            next(r for r in candidate.content.records if r.call).native_resolution.state
            is Resolution.RESOLVED
        )
        with pytest.raises(ValueError, match="canonical content"):
            a.admit_replayed_graph_evidence_v1(
                authority, scope, candidate, produced=receipt
            )
        assert not scope._admissions  # No partial publication after failed replay.
    finally:
        a.close_admission_authority_v1(authority)


@pytest.mark.parametrize("changed", ["repo", "revision", "configuration"])
def test_plan_mismatch_cannot_publish_receipt(graph, changed):
    revision, config = graph.content.revision, graph.content.producer_config
    if changed == "repo":
        revision = RevisionV1("other-repository", revision.commit)
    elif changed == "revision":
        revision = RevisionV1(revision.repo_id, "b" * 40)
    else:
        config = replace(
            config,
            ingestion=replace(
                config.ingestion, max_source_bytes=config.ingestion.max_source_bytes + 1
            ),
        )
    authority = authority_for(
        graph, plan=a.AuthorizedProducerPlanV1(ROOT, revision, config)
    )
    try:
        with pytest.raises(ValueError, match="authorized"):
            a.run_authorized_producer_v1(authority)
        assert not authority._runs and not authority._running
    finally:
        a.close_admission_authority_v1(authority)


def test_foreign_contexts_with_equal_artifacts_are_not_interchangeable(context, graph):
    authority, scope, receipt, handle = context
    foreign = authority_for(graph)
    try:
        other = a.open_admission_scope_v1(foreign, limits=a.AdmissionScopeLimitsV1())
        sibling = a.open_admission_scope_v1(
            authority, limits=a.AdmissionScopeLimitsV1()
        )
        for target_scope in (other, sibling):
            with pytest.raises(a.AdmissionError):
                a.lookup_issued_admission_v1(target_scope, handle)
        with pytest.raises(a.AdmissionError):
            a.admit_local_graph_evidence_v1(foreign, other, produced=receipt)
        with pytest.raises(a.AdmissionError):
            a.admit_local_graph_evidence_v1(foreign, scope, produced=receipt)
        with pytest.raises(a.AdmissionError):
            a.close_admission_scope_v1(foreign, scope)
    finally:
        a.close_admission_authority_v1(foreign)


def test_receipt_release_does_not_revoke_existing_admission(context):
    authority, scope, receipt, handle = context
    info = a.lookup_issued_admission_v1(scope, handle)
    a.release_producer_run_v1(authority, receipt)
    assert a.lookup_issued_admission_v1(scope, handle) == info
    with pytest.raises(a.AdmissionError):
        a.get_producer_output_v1(authority, receipt)
    with pytest.raises(a.AdmissionError):
        a.admit_local_graph_evidence_v1(authority, scope, produced=receipt)


@pytest.mark.parametrize("action", ["invalidate", "scope", "authority"])
def test_lifetime_end_invalidates_dependent_indexes(context, action):
    authority, scope, _receipt, handle = context
    index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
    if action == "invalidate":
        a.invalidate_admission_v1(scope, handle)
    elif action == "scope":
        a.close_admission_scope_v1(authority, scope)
    else:
        a.close_admission_authority_v1(authority)
    assert not scope._indexes and not scope._admissions
    for operation in (
        lambda: a.lookup_issued_admission_v1(scope, handle),
        lambda: build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1()),
        lambda: a._require_index(scope, handle, index),
    ):
        with pytest.raises(a.AdmissionError):
            operation()
    if action != "invalidate":
        with pytest.raises(a.AdmissionError):
            a.close_admission_scope_v1(authority, scope)
    if action == "authority":
        with pytest.raises(a.AdmissionError):
            a.run_authorized_producer_v1(authority)


def test_native_lookup_missing_vs_omitted_unknown_and_site(context, graph):
    _, scope, _, handle = context
    binding = a.lookup_issued_admission_v1(scope, handle).binding
    for record in graph.content.records:
        found = a.get_occurrence_evidence_v1(
            scope, handle, record.identity, expected_binding=binding
        )
        assert found is record
        site = a.get_topology_site_v1(
            scope, handle, record.identity, expected_binding=binding
        )
        assert (
            site.identity,
            site.site,
            site.source_owner_id,
            site.definition_symbol_id,
        ) == (
            record.identity,
            record.site,
            record.source_owner_id,
            record.definition_symbol_id,
        )
        assert not hasattr(site, "context") and not hasattr(site, "graph")
    omitted = next(
        r
        for r in graph.content.records
        if r.call and r.context.execution_guards is None
    )
    assert omitted.shared_value is None
    assert (
        a.get_occurrence_evidence_v1(
            scope, handle, omitted.identity, expected_binding=binding
        )
        is omitted
    )
    absent = (RelationKind.CALLS, graph.content.files[0].file_id, 9999)
    assert (
        a.get_occurrence_evidence_v1(scope, handle, absent, expected_binding=binding)
        is None
    )
    assert (
        a.get_topology_site_v1(scope, handle, absent, expected_binding=binding) is None
    )
    with pytest.raises(ValueError, match="binding"):
        a.get_occurrence_evidence_v1(
            scope,
            handle,
            absent,
            expected_binding=replace(binding, fingerprint="0" * 64),
        )


@pytest.mark.parametrize(
    "bad,error",
    [
        ([], TypeError),
        ((), ValueError),
        (("calls", "a" * 32, 0), TypeError),
        ((RelationKind.CALLS, "a" * 32, True), TypeError),
        ((RelationKind.CALLS, "a" * 32, -1), ValueError),
        ((RelationKind.CALLS, "bad", 0), ValueError),
        ((RelationKind.DEFINES, "a" * 32, 0), TypeError),
    ],
)
def test_malformed_native_identity_is_not_a_lookup_miss(context, bad, error):
    _, scope, _, handle = context
    with pytest.raises(error):
        a.get_topology_site_v1(
            scope,
            handle,
            bad,
            expected_binding=a.lookup_issued_admission_v1(scope, handle).binding,
        )


@pytest.mark.parametrize(
    "cls,field",
    [
        (a.AuthorityLimitsV1, "max_open_scopes"),
        (a.AuthorityLimitsV1, "max_producer_runs"),
        (a.AdmissionScopeLimitsV1, "max_admissions"),
        (a.AdmissionScopeLimitsV1, "max_indexes"),
        (a.AdmissionScopeLimitsV1, "max_results"),
    ],
)
@pytest.mark.parametrize(
    "value,error",
    [
        (True, TypeError),
        (False, TypeError),
        (-1, ValueError),
        (1.0, TypeError),
        (None, TypeError),
    ],
)
def test_limits_are_exact_nonnegative_integers(cls, field, value, error):
    with pytest.raises(error):
        cls(**{field: value})


def test_capacity_equality_zero_release_and_failure_recovery(graph):
    authority = authority_for(graph, limits=a.AuthorityLimitsV1(1, 1))
    try:
        scope = a.open_admission_scope_v1(
            authority, limits=a.AdmissionScopeLimitsV1(1, 1, 0)
        )
        receipt = a.run_authorized_producer_v1(authority)
        for operation in (
            lambda: a.open_admission_scope_v1(
                authority, limits=a.AdmissionScopeLimitsV1()
            ),
            lambda: a.run_authorized_producer_v1(authority),
        ):
            with pytest.raises(a.AdmissionError):
                operation()
        handle = a.admit_local_graph_evidence_v1(authority, scope, produced=receipt)
        with pytest.raises(a.AdmissionError):
            a.admit_local_graph_evidence_v1(authority, scope, produced=receipt)
        candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(graph))
        with (
            patch.object(
                a,
                "validate_replayed_graph_evidence_v1",
                side_effect=AssertionError("no replay when full"),
            ),
            pytest.raises(a.AdmissionError),
        ):
            a.admit_replayed_graph_evidence_v1(
                authority, scope, candidate, produced=receipt
            )
        a.invalidate_admission_v1(scope, handle)
        new = a.admit_local_graph_evidence_v1(authority, scope, produced=receipt)
        assert a.lookup_issued_admission_v1(scope, new)
        a.release_producer_run_v1(authority, receipt)
        assert a.run_authorized_producer_v1(authority) is not receipt
        a.close_admission_scope_v1(authority, scope)
        zero = a.open_admission_scope_v1(
            authority, limits=a.AdmissionScopeLimitsV1(0, 0, 0)
        )
        live = next(iter(authority._runs.values())).receipt
        with pytest.raises(a.AdmissionError):
            a.admit_local_graph_evidence_v1(authority, zero, produced=live)
    finally:
        a.close_admission_authority_v1(authority)
        a.close_admission_authority_v1(authority)
    no_capacity = authority_for(graph, limits=a.AuthorityLimitsV1(0, 0))
    try:
        with pytest.raises(a.AdmissionError):
            a.run_authorized_producer_v1(no_capacity)
        with pytest.raises(a.AdmissionError):
            a.open_admission_scope_v1(no_capacity, limits=a.AdmissionScopeLimitsV1())
    finally:
        a.close_admission_authority_v1(no_capacity)


def test_producer_failure_and_lifetime_change_do_not_publish(graph):
    calls = []

    def runner(*, plan):
        calls.append(plan)
        if len(calls) == 1:
            raise RuntimeError("producer failure")
        return graph

    authority = authority_for(graph, runner=runner, limits=a.AuthorityLimitsV1(1, 1))
    try:
        with pytest.raises(RuntimeError, match="producer failure"):
            a.run_authorized_producer_v1(authority)
        assert not authority._runs and not authority._running
        assert a.run_authorized_producer_v1(authority)
    finally:
        a.close_admission_authority_v1(authority)

    def closes(*, plan):
        a.close_admission_authority_v1(closing)
        return graph

    closing = authority_for(graph, runner=closes)
    with pytest.raises(a.AdmissionError, match="closed"):
        a.run_authorized_producer_v1(closing)
    assert not closing._runs


def test_values_detached_and_no_metadata_authority(context, graph):
    _, scope, _, handle = context
    shared = graph.content.revision.to_shared()
    revision = RevisionV1.from_shared(shared)
    plan = a.AuthorizedProducerPlanV1(ROOT, revision, graph.content.producer_config)
    object.__setattr__(shared, "repo_id", "disposable-model-mutation")
    assert plan.revision == graph.content.revision
    assert plan.producer_config == graph.content.producer_config
    assert plan.producer_config is not graph.content.producer_config
    info = a.lookup_issued_admission_v1(scope, handle)
    with pytest.raises(FrozenInstanceError):
        info.basis = "independent_replay"
    with pytest.raises(ValueError):
        replace(info, basis="claimed")
    with pytest.raises(TypeError):
        a.create_admission_authority_v1(
            plan=plan, producer=None, limits=a.AuthorityLimitsV1()
        )


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"graph_contract": "unknown/1"}, ValueError),
        ({"fingerprint_policy": "unknown/1"}, ValueError),
        ({"fingerprint": "A" * 64}, ValueError),
        ({"fingerprint": "f" * 63}, ValueError),
        ({"fingerprint": "g" * 64}, ValueError),
        ({"fingerprint": 0}, TypeError),
        ({"revision": {}}, TypeError),
    ],
)
def test_binding_rejects_unsupported_or_malformed_fields(context, changes, error):
    _, scope, _, handle = context
    binding = a.lookup_issued_admission_v1(scope, handle).binding
    with pytest.raises(error):
        replace(binding, **changes)


@pytest.mark.parametrize(
    "path,error", [(" ", ValueError), (b"root", TypeError), ("\ud800", ValueError)]
)
def test_plan_path_must_be_scalar_nonempty_text(graph, path, error):
    with pytest.raises(error):
        a.AuthorizedProducerPlanV1(
            path, graph.content.revision, graph.content.producer_config
        )


@pytest.mark.parametrize("fault", ["file", "definition", "dependency"])
def test_site_rejects_wrong_file_or_kind_specific_fields(graph, fault):
    record = next(
        r
        for r in graph.content.records
        if (r.definition_symbol_id is not None) == (fault == "definition")
    )
    values = {
        "identity": record.identity,
        "site": record.site,
        "source_owner_id": record.source_owner_id,
        "definition_symbol_id": record.definition_symbol_id,
    }
    if fault == "file":
        values["site"] = replace(record.site, file_id="f" * 32)
    else:
        values["definition_symbol_id"] = "f" * 32
    with pytest.raises(ValueError):
        a.TopologySiteV1(**values)


def test_callback_reentrancy_and_unsupported_return_never_publish(graph):
    def reentrant(*, plan):
        with pytest.raises(a.AdmissionError):
            a.run_authorized_producer_v1(owner)
        return graph

    owner = authority_for(graph, runner=reentrant)
    try:
        assert a.run_authorized_producer_v1(owner)
    finally:
        a.close_admission_authority_v1(owner)
    bad = authority_for(graph, runner=lambda **kwargs: {})
    try:
        with pytest.raises(TypeError):
            a.run_authorized_producer_v1(bad)
        assert not bad._runs and not bad._running
    finally:
        a.close_admission_authority_v1(bad)


@pytest.mark.parametrize("fault", ["receipt_release", "scope_close", "wrong_return"])
def test_replay_revalidates_lifetime_and_exact_rebuilt_return(context, graph, fault):
    owner, scope, receipt, _ = context
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(graph))
    real_replay = a.validate_replayed_graph_evidence_v1

    def changes_lifetime(candidate, *, independently_rebuilt):
        result = real_replay(candidate, independently_rebuilt=independently_rebuilt)
        if fault == "receipt_release":
            a.release_producer_run_v1(owner, receipt)
        elif fault == "scope_close":
            a.close_admission_scope_v1(owner, scope)
        else:
            return replace(result)
        return result

    before = len(scope._admissions)
    with (
        patch.object(
            a, "validate_replayed_graph_evidence_v1", side_effect=changes_lifetime
        ),
        pytest.raises(RuntimeError if fault == "wrong_return" else a.AdmissionError),
    ):
        a.admit_replayed_graph_evidence_v1(owner, scope, candidate, produced=receipt)
    assert len(scope._admissions) <= before


def test_close_releases_owned_callback_and_scope_owner(graph):
    class Runner:
        def __call__(self, *, plan):
            return graph

    runner = Runner()
    ref = weakref.ref(runner)
    owner = authority_for(graph, runner=runner)
    scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
    del runner
    assert ref() is not None
    a.close_admission_scope_v1(owner, scope)
    assert scope._authority is None
    a.close_admission_authority_v1(owner)
    assert ref() is None


def _spawn_check(connection, public_info, parent_pid):
    """Actual Windows spawn; no claim that Windows supports inherited fork state."""
    try:
        graph = build(producers())
        owner = authority_for(graph)
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(owner)
        handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        results = {"pid": os.getpid(), "parent": parent_pid}
        try:
            a.lookup_issued_admission_v1(scope, public_info)
        except TypeError:
            results["public_dto_rejected"] = True
        # A reconstructed parent-stamped control is not valid in this process.
        # This simulates stale PID metadata, NOT an actual inherited Windows fork.
        owner._pid = parent_pid
        try:
            a.lookup_issued_admission_v1(scope, handle)
        except a.AdmissionError:
            results["foreign_pid_rejected"] = True
        owner._pid = os.getpid()
        a.close_admission_authority_v1(owner)
        connection.send(results)
    finally:
        connection.close()


def test_windows_spawn_public_metadata_and_process_identity(context):
    _, scope, _, handle = context
    ctx = multiprocessing.get_context("spawn")
    read, write = ctx.Pipe(duplex=False)
    child = ctx.Process(
        target=_spawn_check,
        args=(write, a.lookup_issued_admission_v1(scope, handle), os.getpid()),
    )
    try:
        child.start()
        write.close()
        assert read.poll(90), "spawn child did not complete"
        result = read.recv()
        child.join(30)
        assert child.exitcode == 0 and result["pid"] != result["parent"]
        assert result["public_dto_rejected"] is True
        assert result["foreign_pid_rejected"] is True
    finally:
        if child.is_alive():
            child.terminate()
            child.join(10)
        read.close()
        write.close()
        child.close()


def test_historical_pinned_authorized_runs_replay_and_rehashed_target(tmp_path):
    raw = (
        "from lib import send\r\nif (\r\n    cafe\u03010\u0301\r\n):\r\n    send(); send()\r\n"
        "if flag:\r\n def maybe(): pass\r\nmaybe()\r\nf=lambda: hidden()\r\nimport ns\r\n"
    ).encode()
    revision = commit_fixture(
        tmp_path,
        {
            "app.py": raw,
            "lib.py": b"def send(): pass\ndef other(): pass\n",
            "latin.py": b"# coding: latin-1\nname='caf\xe9'\n",
            "ns/leaf.py": b"",
            "bad.py": b"if :",
            "notes.txt": b"skip",
        },
    )
    write_files(tmp_path, {"app.py": b"newer_only()\n"})
    git(tmp_path, "add", "app.py")
    git(tmp_path, "commit", "-m", "newer authorized fixture revision")
    newer = CommitRef(
        repo_id=revision.repo_id, commit=git(tmp_path, "rev-parse", "HEAD")
    )
    write_files(tmp_path, {"app.py": b"dirty_only()\n"})
    config = configuration()
    observed = []

    def runner(*, plan):
        assert plan.repository_path == str(tmp_path)
        source = ingest_snapshot(
            tmp_path,
            revision,
            plan.producer_config.ingestion.to_policy(),
            allowed_root=tmp_path,
        )
        graph, parsed, _ = producers(source=source, config=plan.producer_config)
        observed.append((source, parsed))
        return build_graph_evidence_v1(
            graph, parsed, producer_config=plan.producer_config
        )

    owner = a.create_admission_authority_v1(
        plan=a.AuthorizedProducerPlanV1(
            str(tmp_path), RevisionV1.from_shared(revision), config
        ),
        producer=runner,
        limits=a.AuthorityLimitsV1(),
    )
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        first_run, second_run = (
            a.run_authorized_producer_v1(owner),
            a.run_authorized_producer_v1(owner),
        )
        first, second = (
            a.get_producer_output_v1(owner, first_run),
            a.get_producer_output_v1(owner, second_run),
        )
        assert first is not second and first.fingerprint == second.fingerprint
        assert observed[0][0] is not observed[1][0]
        assert (
            observed[0][1].files[0].parsed.outcome
            is not observed[1][1].files[0].parsed.outcome
        )
        fid = revision.file_id_for("app.py")
        assert first.content.source_texts[fid].encode() == raw
        candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(first))
        handle = a.admit_replayed_graph_evidence_v1(
            owner, scope, candidate, produced=second_run
        )
        info = a.lookup_issued_admission_v1(scope, handle)
        calls = [r for r in second.content.records if r.call]
        assert [r.identity for r in calls[:2]] == [
            (RelationKind.CALLS, fid, 0),
            (RelationKind.CALLS, fid, 1),
        ]
        assert calls[0].call.source.text == "send()"
        assert (
            a.get_occurrence_evidence_v1(
                scope, handle, calls[0].identity, expected_binding=info.binding
            )
            is calls[0]
        )
        assert "cafe\u03010\u0301" in second.content.conditions[0].header.text
        index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
        maybe = next(r for r in calls if r.native_target_text == "maybe()")
        assert (
            index.record_by_identity[maybe.identity].candidates[0].candidate_ordinal
            == 0
        )
        assert (
            index.record_by_identity[maybe.identity].resolution is Resolution.UNCERTAIN
        )
        wire = json.loads(canonical_graph_evidence_v1(first))
        wrong = next(
            s.symbol_id for s in first.content.symbols if s.qualified_name == "other"
        )
        call = next(r for r in wire["content"]["records"] if r["call"])
        call["native_resolution"]["target_id"] = wrong
        call["consolidated_resolution"]["selected"]["symbol_id"] = wrong
        call["shared_value"]["target_id"] = wrong
        call["representable_target_id"] = wrong
        modified = decode_graph_evidence_v1(seal(wire))
        with pytest.raises(ValueError, match="canonical content"):
            a.admit_replayed_graph_evidence_v1(
                owner, scope, modified, produced=second_run
            )
        newer_source = ingest_snapshot(
            tmp_path, newer, config.ingestion.to_policy(), allowed_root=tmp_path
        )
        newer_graph, newer_parsed, _ = producers(source=newer_source, config=config)
        different_revision = build_graph_evidence_v1(
            newer_graph, newer_parsed, producer_config=config
        )
        with pytest.raises(ValueError, match="canonical content"):
            a.admit_replayed_graph_evidence_v1(
                owner,
                scope,
                decode_graph_evidence_v1(
                    canonical_graph_evidence_v1(different_revision)
                ),
                produced=second_run,
            )
        assert a.lookup_issued_admission_v1(scope, handle) == info
    finally:
        a.close_admission_authority_v1(owner)


def test_reconstructed_scope_with_matching_owned_fields_is_still_unissued(context):
    _, scope, _, handle = context
    reconstructed = copy.copy(scope)
    # Negative boundary probe only: a same-process field copy is NOT issuance.
    # This does not claim a sandbox against arbitrary private-memory access.
    for name in a.AdmissionScopeV1.__slots__:
        setattr(reconstructed, name, getattr(scope, name))
    assert reconstructed is not scope
    assert reconstructed._admissions == scope._admissions
    with pytest.raises(a.AdmissionError, match="unissued"):
        a.lookup_issued_admission_v1(reconstructed, handle)
    assert a.lookup_issued_admission_v1(scope, handle)


def test_invalidation_keeps_other_admission_and_index_alive(context):
    from src.knowledge_graph.adjacency import release_adjacency_index_v1

    owner, scope, receipt, first = context
    second = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
    first_index = build_adjacency_index_v1(scope, first, limits=IndexLimitsV1())
    second_index = build_adjacency_index_v1(scope, second, limits=IndexLimitsV1())
    a.invalidate_admission_v1(scope, first)
    with pytest.raises(a.AdmissionError):
        release_adjacency_index_v1(scope, first, first_index)
    assert a.lookup_issued_admission_v1(scope, second)
    release_adjacency_index_v1(scope, second, second_index)
    assert not scope._indexes


def _s62_result(scope, handle, *, start=None, budget=None, policy=None):
    from src.knowledge_graph import traversal as t

    index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
    if start is None:
        start = index.nodes[0].node_id
    result = t.breadth_first_v1(
        scope,
        handle,
        index,
        start,
        policy=policy or t.TraversalPolicyV1(),
        budget=budget or t.TraversalBudgetV1(3, 256, 4096, 4096, 16),
    )
    return index, result


def test_result_capacity_release_and_exact_repeated_issuance(context):
    from src.knowledge_graph import traversal as t

    owner, _, receipt, _ = context
    scope = a.open_admission_scope_v1(
        owner, limits=a.AdmissionScopeLimitsV1(max_results=1)
    )
    handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
    index, first = _s62_result(scope, handle)
    with (
        patch.object(
            t, "_bfs", side_effect=AssertionError("capacity must precede allocation")
        ),
        pytest.raises(a.AdmissionError, match="capacity"),
    ):
        t.expand_neighborhood_v1(
            scope, handle, index, (), policy=first.policy, budget=first.budget
        )
    a.release_traversal_result_v1(scope, handle, first)
    second = t.breadth_first_v1(
        scope, handle, index, first.seeds[0], policy=first.policy, budget=first.budget
    )
    assert second == first and second is not first
    assert a._require_result(scope, handle, second).result is second
    with pytest.raises(a.AdmissionError):
        a.release_traversal_result_v1(scope, handle, first)


def test_zero_result_capacity_and_failed_construction_are_atomic(context):
    from src.knowledge_graph import traversal as t

    owner, _, receipt, _ = context
    scope = a.open_admission_scope_v1(
        owner, limits=a.AdmissionScopeLimitsV1(max_results=0)
    )
    handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
    index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
    with (
        patch.object(t, "_bfs", side_effect=AssertionError("must not allocate")),
        pytest.raises(a.AdmissionError),
    ):
        t.expand_neighborhood_v1(
            scope,
            handle,
            index,
            (),
            policy=t.TraversalPolicyV1(),
            budget=t.TraversalBudgetV1(0, 0, 0, 0, 0),
        )
    assert scope._results == {} and scope._pending_results == 0


@pytest.mark.parametrize(
    "clone", [copy.copy, copy.deepcopy, lambda value: replace(value)]
)
def test_copied_result_has_no_issued_event_authority(context, clone):
    _, scope, _, handle = context
    _, result = _s62_result(scope, handle)
    event = a.TraversalEventRefV1(clone(result), 0)
    assert event.result == result and event.result is not result
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_site_v1(
            scope, handle, event, expected_binding=result.binding
        )
    with pytest.raises(a.AdmissionError):
        a.release_traversal_result_v1(scope, handle, event.result)


@pytest.mark.parametrize(
    "operation", ["admission", "index", "scope", "authority", "result"]
)
def test_result_dependency_invalidation(context, operation):
    from src.knowledge_graph.adjacency import release_adjacency_index_v1

    owner, scope, receipt, handle = context
    index, result = _s62_result(scope, handle)
    # A separate scope is unaffected by local admission/index/result changes.
    other_scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
    other_handle = a.admit_local_graph_evidence_v1(owner, other_scope, produced=receipt)
    _, other_result = _s62_result(other_scope, other_handle)
    if operation == "admission":
        a.invalidate_admission_v1(scope, handle)
    elif operation == "index":
        release_adjacency_index_v1(scope, handle, index)
    elif operation == "scope":
        a.close_admission_scope_v1(owner, scope)
    elif operation == "authority":
        a.close_admission_authority_v1(owner)
    else:
        a.release_traversal_result_v1(scope, handle, result)
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_evidence_v1(
            scope,
            handle,
            a.TraversalEventRefV1(result, 0),
            expected_binding=result.binding,
        )
    assert scope._results == {}
    if operation != "authority":
        assert (
            a._require_result(other_scope, other_handle, other_result).result
            is other_result
        )


def test_receipt_release_does_not_invalidate_results(context):
    owner, scope, receipt, handle = context
    _, result = _s62_result(scope, handle)
    a.release_producer_run_v1(owner, receipt)
    assert a._require_result(scope, handle, result).result is result


def test_exact_event_join_and_structural_choice_are_separate(context):
    _, scope, _, handle = context
    index, result = _s62_result(scope, handle)
    event = a.TraversalEventRefV1(result, 0)
    site = a.get_traversal_event_site_v1(
        scope, handle, event, expected_binding=result.binding
    )
    evidence = a.get_traversal_event_evidence_v1(
        scope,
        handle,
        event,
        expected_binding=result.binding,
        expected_choice=site.choice,
    )
    assert site.event is event and evidence.event is event
    assert evidence.occurrence.identity == site.site.identity == site.choice.identity
    assert (
        a.validate_traversal_choice_v1(
            scope, handle, index, site.choice, policy=result.policy
        )
        is index.record_by_identity[site.choice.identity]
    )
    wrong_binding = replace(result.binding, fingerprint="0" * 64)
    with pytest.raises(ValueError, match="binding"):
        a.get_traversal_event_site_v1(
            scope, handle, event, expected_binding=wrong_binding
        )
    with pytest.raises(ValueError):
        a.TraversalEventRefV1(result, len(result.steps))
    with pytest.raises(TypeError):
        a.TraversalEventRefV1(result, True)
    foreign = a.admit_local_graph_evidence_v1(
        scope._authority, scope, produced=context[2]
    )
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_site_v1(
            scope, foreign, event, expected_binding=result.binding
        )


def test_collapsed_candidate_substitution_cannot_change_issued_history():
    from src.knowledge_graph import traversal as t

    config = configuration(roots=("", "src", "src/pkg", "src/pkg/deep"))
    graph = build(
        producers(
            [
                ("src/__init__.py", ""),
                ("src/pkg/__init__.py", ""),
                ("src/pkg/deep/__init__.py", ""),
                ("src/pkg/deep/more/__init__.py", ""),
                ("src/pkg/deep/more/app.py", "from . import child\n"),
                ("src/pkg/deep/more/child.py", ""),
            ],
            config=config,
        )
    )
    owner = authority_for(graph)
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(owner)
        handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        source = graph.content.revision.to_shared().file_id_for(
            "src/pkg/deep/more/app.py"
        )
        policy = t.TraversalPolicyV1(
            kinds=(RelationKind.IMPORTS,), uncertainty="explore_candidates"
        )
        index, result = _s62_result(
            scope,
            handle,
            start=source,
            policy=policy,
            budget=t.TraversalBudgetV1(1, 8, 16, 16, 1),
        )
        assert [step.candidate_ordinal for step in result.steps] == [None, 0, 1, 2, 3]
        event = a.TraversalEventRefV1(
            result, 2
        )  # candidate 1, already discovered via 0
        original = a.get_traversal_event_site_v1(
            scope, handle, event, expected_binding=result.binding
        )
        substituted = replace(original.choice, candidate_ordinal=3)
        assert substituted.native_target_id == original.choice.native_target_id
        assert a.validate_traversal_choice_v1(
            scope, handle, index, substituted, policy=policy
        )
        with pytest.raises(ValueError, match="exact issued event"):
            a.get_traversal_event_evidence_v1(
                scope,
                handle,
                event,
                expected_binding=result.binding,
                expected_choice=substituted,
            )
    finally:
        a.close_admission_authority_v1(owner)


def test_result_validation_failure_and_released_index_cannot_publish(context):
    from src.knowledge_graph import traversal as t

    _, scope, _, handle = context
    index, result = _s62_result(scope, handle)
    clone = replace(result)
    with (
        patch.object(
            t, "_validate_index_result", side_effect=ValueError("invalid trace")
        ),
        pytest.raises(ValueError, match="invalid trace"),
    ):
        a._publish_result(scope, handle, index, clone)
    assert id(clone) not in scope._results
    a._release_index(scope, handle, index)
    with pytest.raises(a.AdmissionError):
        a._publish_result(scope, handle, index, clone)


def _s62_spawn_result_check(connection, parent_result, parent_pid):
    """Actual Windows spawn: equal public data cannot transfer trace issuance."""
    owner = None
    try:
        graph = build(producers([("a.py", "import b\n"), ("b.py", "")]))
        owner = authority_for(graph)
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(owner)
        handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        _, child_result = _s62_result(
            scope, handle, start=graph.content.revision.to_shared().file_id_for("a.py")
        )
        rejected = False
        try:
            a.get_traversal_event_site_v1(
                scope,
                handle,
                a.TraversalEventRefV1(parent_result, 0),
                expected_binding=child_result.binding,
            )
        except a.AdmissionError:
            rejected = True
        connection.send(
            {
                "different_pid": os.getpid() != parent_pid,
                "equal": child_result == parent_result,
                "unissued_parent_rejected": rejected,
            }
        )
    finally:
        if owner is not None:
            a.close_admission_authority_v1(owner)
        connection.close()


def test_windows_spawn_equal_result_cannot_transfer_issuance():
    from src.knowledge_graph import traversal as t

    graph = build(producers([("a.py", "import b\n"), ("b.py", "")]))
    owner = authority_for(graph)
    process = None
    read = write = None
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(owner)
        handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
        # CALLS policy intentionally records one kind_excluded import event.
        result = t.breadth_first_v1(
            scope,
            handle,
            index,
            graph.content.revision.to_shared().file_id_for("a.py"),
            policy=t.TraversalPolicyV1(),
            budget=t.TraversalBudgetV1(3, 256, 4096, 4096, 16),
        )
        ctx = multiprocessing.get_context("spawn")
        read, write = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_s62_spawn_result_check, args=(write, result, os.getpid())
        )
        process.start()
        write.close()
        assert read.poll(90), "spawn child did not complete"
        observed = read.recv()
        process.join(30)
        assert process.exitcode == 0
        assert observed == {
            "different_pid": True,
            "equal": True,
            "unissued_parent_rejected": True,
        }
    finally:
        if process is not None:
            if process.is_alive():
                process.terminate()
                process.join(10)
            process.close()
        if read is not None:
            read.close()
        if write is not None:
            write.close()
        a.close_admission_authority_v1(owner)


@pytest.mark.parametrize(
    "change",
    [
        {"native_source_id": "0" * 32},
        {"native_target_id": "0" * 32},
        {"identity": (RelationKind.CALLS, "0" * 32, 0)},
        {"outcome": "self_loop"},
        {"walked_destination_id": "0" * 32},
    ],
)
def test_structural_choice_substitution_rejected(context, change):
    _, scope, _, handle = context
    index, result = _s62_result(scope, handle)
    event = a.TraversalEventRefV1(result, 0)
    actual = a.get_traversal_event_site_v1(
        scope, handle, event, expected_binding=result.binding
    )
    # Choose an actual concrete discovered call event rather than a filtered one.
    event = next(
        a.TraversalEventRefV1(result, n)
        for n, s in enumerate(result.steps)
        if s.outcome == "discovered"
    )
    actual = a.get_traversal_event_site_v1(
        scope, handle, event, expected_binding=result.binding
    )
    bad = replace(actual.choice, **change)
    with pytest.raises(ValueError):
        a.validate_traversal_choice_v1(scope, handle, index, bad, policy=result.policy)


def test_wrong_binding_and_unimplemented_result_cannot_publish(context):
    _, scope, _, handle = context
    index, result = _s62_result(scope, handle)
    wrong = replace(result, binding=replace(result.binding, fingerprint="0" * 64))
    with pytest.raises(ValueError, match="binding"):
        a._publish_result(scope, handle, index, wrong)
    assert id(wrong) not in scope._results
    event = a.TraversalEventRefV1(result, 0)
    choice = a.get_traversal_event_site_v1(
        scope, handle, event, expected_binding=result.binding
    ).choice
    with pytest.raises(ValueError, match="binding"):
        a.validate_traversal_choice_v1(
            scope,
            handle,
            index,
            replace(choice, binding=wrong.binding),
            policy=result.policy,
        )


def test_reverse_candidate_requires_its_exact_incoming_choice():
    from src.knowledge_graph import traversal as t

    graph = build(
        producers(
            [("one/app.py", "import app\n"), ("two/app.py", "")],
            config=configuration(roots=("one", "two")),
        )
    )
    owner = authority_for(graph)
    try:
        scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
        receipt = a.run_authorized_producer_v1(owner)
        handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
        target = graph.content.revision.to_shared().file_id_for("two/app.py")
        policy = t.TraversalPolicyV1(
            direction="reverse",
            kinds=(RelationKind.IMPORTS,),
            uncertainty="explore_candidates",
        )
        index, result = _s62_result(
            scope,
            handle,
            start=target,
            policy=policy,
            budget=t.TraversalBudgetV1(1, 4, 8, 8, 1),
        )
        choice = a.get_traversal_event_site_v1(
            scope,
            handle,
            a.TraversalEventRefV1(result, 1),
            expected_binding=result.binding,
        ).choice
        source = graph.content.revision.to_shared().file_id_for("one/app.py")
        bad = replace(choice, candidate_ordinal=0, native_target_id=source)
        with pytest.raises(ValueError, match="incoming incidence"):
            a.validate_traversal_choice_v1(scope, handle, index, bad, policy=policy)
        with pytest.raises(ValueError, match="policy"):
            a.validate_traversal_choice_v1(
                scope,
                handle,
                index,
                choice,
                policy=replace(policy, direction="forward"),
            )
    finally:
        a.close_admission_authority_v1(owner)


def _s63_issued(scope, handle, driver, *, index=None):
    from src.knowledge_graph import traversal as t

    if index is None:
        index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
    record = next(
        r
        for r in index.records
        if r.identity[0] is RelationKind.CALLS
        and r.resolution is Resolution.RESOLVED
        and r.selected.node_id is not None
    )
    policy = t.TraversalPolicyV1()
    budget = t.TraversalBudgetV1(3, 256, 4096, 4096, 16)
    if driver == "dfs":
        result = t.depth_first_v1(
            scope, handle, index, record.source_id, policy=policy, budget=budget
        )
        return index, result, None
    wrapper = t.minimum_hop_path_v1(
        scope,
        handle,
        index,
        record.source_id,
        record.selected.node_id,
        policy=policy,
        budget=budget,
    )
    return index, wrapper.trace, wrapper


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_trace_capacity_release_and_no_wrapper_slot(context, driver):
    owner, _, receipt, _ = context
    scope = a.open_admission_scope_v1(
        owner, limits=a.AdmissionScopeLimitsV1(max_results=1)
    )
    handle = a.admit_local_graph_evidence_v1(owner, scope, produced=receipt)
    index, trace, wrapper = _s63_issued(scope, handle, driver)
    assert len(scope._results) == 1
    assert a._require_result(scope, handle, trace).result is trace
    if wrapper is not None:
        assert wrapper.trace is trace and wrapper.status == "found"
        assert id(wrapper) not in scope._results
    with pytest.raises(a.AdmissionError, match="capacity"):
        _s63_issued(scope, handle, driver, index=index)
    a.release_traversal_result_v1(scope, handle, trace)
    _, second, _ = _s63_issued(scope, handle, driver, index=index)
    assert second == trace and second is not trace


@pytest.mark.parametrize("driver", ["dfs", "path"])
@pytest.mark.parametrize(
    "clone", [copy.copy, copy.deepcopy, lambda value: replace(value)]
)
def test_s63_copied_traces_cannot_authorize_joins(context, driver, clone):
    _, scope, _, handle = context
    _, trace, _ = _s63_issued(scope, handle, driver)
    copied = clone(trace)
    assert copied == trace and copied is not trace
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_evidence_v1(
            scope,
            handle,
            a.TraversalEventRefV1(copied, 0),
            expected_binding=trace.binding,
        )
    with pytest.raises(a.AdmissionError):
        a.release_traversal_result_v1(scope, handle, copied)


@pytest.mark.parametrize("driver", ["dfs", "path"])
@pytest.mark.parametrize(
    "operation", ["admission", "index", "scope", "authority", "result"]
)
def test_s63_dependent_trace_invalidation(context, driver, operation):
    owner, scope, _, handle = context
    index, trace, _ = _s63_issued(scope, handle, driver)
    other_index, other_trace, _ = _s63_issued(scope, handle, "path")
    if operation == "admission":
        a.invalidate_admission_v1(scope, handle)
    elif operation == "index":
        a._release_index(scope, handle, index)
    elif operation == "scope":
        a.close_admission_scope_v1(owner, scope)
    elif operation == "authority":
        a.close_admission_authority_v1(owner)
    else:
        a.release_traversal_result_v1(scope, handle, trace)
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_site_v1(
            scope,
            handle,
            a.TraversalEventRefV1(trace, 0),
            expected_binding=trace.binding,
        )
    if operation in ("index", "result"):
        assert a._require_result(scope, handle, other_trace).index is other_index


@pytest.mark.parametrize("driver", ["dfs", "path"])
def test_s63_foreign_scope_and_wrong_artifact_join_rejected(context, driver):
    owner, scope, receipt, handle = context
    _, trace, _ = _s63_issued(scope, handle, driver)
    event = a.TraversalEventRefV1(trace, 0)
    other_scope = a.open_admission_scope_v1(owner, limits=a.AdmissionScopeLimitsV1())
    other_handle = a.admit_local_graph_evidence_v1(owner, other_scope, produced=receipt)
    with pytest.raises(a.AdmissionError):
        a.get_traversal_event_evidence_v1(
            other_scope, other_handle, event, expected_binding=trace.binding
        )
    with pytest.raises(ValueError, match="binding"):
        a.get_traversal_event_evidence_v1(
            scope,
            handle,
            event,
            expected_binding=replace(trace.binding, fingerprint="0" * 64),
        )
