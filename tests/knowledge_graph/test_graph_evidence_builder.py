"""Complete trusted producer composition; synthetic source is never executed."""

import hashlib
import os
import subprocess
import sys
from dataclasses import replace
from unittest.mock import PropertyMock, patch

import pytest

from src.ingestion.snapshot import (
    BlobLimits,
    DiscoveryPolicy,
    IngestionError,
    IngestionPolicy,
    ingest_snapshot,
)
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import ConditionPolicy, extract_file_conditions
from src.knowledge_graph.consumer_contract import (
    SUPPORTED_PRODUCER_VERSIONS,
    ConditionConfigV1,
    FrozenMap,
    GraphEvidenceV1,
    IngestionConfigV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
)
from src.knowledge_graph.consumer_serialization import (
    canonical_value_bytes,
    fingerprint_content_bytes,
)
from src.knowledge_graph.graph_snapshot import GraphSnapshot, build_graph_snapshot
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
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef
from tests.integration.test_dependency_pipeline import git, write_files
from tests.parsing.test_dependency_resolution import snapshot as source_fixture


def configuration(*, roots=("",), ingestion=None, parsing=None, conditions=None):
    return ProducerConfigV1(
        SUPPORTED_PRODUCER_VERSIONS,
        "a" * 40,
        ParserRuntimeV1("cpython", tuple(sys.version_info[:3]), (3, 11), "CVA1"),
        IngestionConfigV1.from_policy(
            ingestion or IngestionPolicy(skip_unsupported=True)
        ),
        ParsingConfigV1.from_policy(parsing or SnapshotParsePolicy()),
        ConditionConfigV1.from_policy(conditions or ConditionPolicy()),
        roots,
    )


def producers(entries=(), *, config=None, source=None):
    config = config or configuration()
    if source is None:
        source = source_fixture(entries)
        # These in-memory unit fixtures explicitly construct UTF-8 bytes. The
        # older S4 helper counts characters; do not reuse that byte statistic.
        # Caller-supplied original S1 (Latin-1/BOM included) is never recomputed.
        source = replace(
            source,
            stats=replace(
                source.stats,
                accepted_bytes=sum(
                    len(text.encode("utf-8")) for text in source.source_texts.values()
                ),
            ),
        )
    parsed = parse_snapshot(source, config.parsing.to_policy())
    symbols, imports, calls = (
        extract_snapshot_symbols(parsed),
        extract_snapshot_imports(parsed),
        extract_snapshot_calls(parsed),
    )
    index = build_module_index(
        imports, symbols, ModuleIndexPolicy(config.module_source_roots)
    )
    dependencies = consolidate_dependency_resolutions(
        parsed,
        calls,
        symbols,
        imports,
        index,
        resolve_imports(imports, index),
        resolve_calls(parsed, calls, symbols, imports, index),
    )
    conditions = tuple(
        extract_file_conditions(entry, source, policy=config.conditions.to_policy())
        for entry in parsed.files
        if type(entry) is ObservationResult
    )
    associations = associate_dependency_conditions(
        parsed,
        source,
        index,
        dependencies,
        conditions,
        policy=config.conditions.to_policy(),
    )
    inventory = build_graph_relationships(
        build_graph_nodes(symbols, associations), source
    )
    return build_graph_snapshot(inventory, source), parsed, config


def small_empty():
    return producers(
        config=configuration(
            ingestion=IngestionPolicy(
                DiscoveryPolicy(frozenset(), 1, 1), BlobLimits(0), 0, 0, False
            ),
            parsing=SnapshotParsePolicy(0, 1, 1, 0, 0, 0, 0),
            conditions=ConditionPolicy(1, 1, 0, 0),
        )
    )


@pytest.fixture(scope="module")
def basic():
    return producers(
        [
            (
                "app.py",
                "from lib import send\nimport absent\nif flag:\n def choice(): pass\nelse:\n def choice(): pass\nsend(); send()\nchoice()\nfactory()()\nf = lambda: hidden()\n",
            ),
            ("lib.py", "def send(): pass\n"),
        ]
    )


def build(parts):
    graph, parsed, config = parts
    return build_graph_evidence_v1(graph, parsed, producer_config=config)


@pytest.mark.parametrize("entries", [[], [("bad.py", "if :")], [("empty.py", "")]])
def test_empty_and_rejected_graphs_are_complete(entries):
    graph, parsed, config = producers(entries)
    value = build_graph_evidence_v1(graph, parsed, producer_config=config)
    assert value.content.records == () and value.content.control_flow_complete is False
    assert len(value.content.files) == len(entries)
    assert len(value.content.inventory.rejected_files) == int(
        bool(entries and entries[0][0] == "bad.py")
    )
    assert canonical_graph_evidence_v1(value).startswith(b'{"content":')


def test_all_kinds_resolution_states_and_exact_accounting(basic):
    graph, _, _ = basic
    value = build(basic)
    assert tuple(r.identity for r in value.content.records) == tuple(
        r.identity for r in graph.records
    )
    assert {r.identity[0] for r in value.content.records} == set(RelationKind)
    assert {
        r.consolidated_resolution.state
        for r in value.content.records
        if r.consolidated_resolution
    } == set(Resolution)
    imported = next(
        r for r in value.content.records if r.identity[0] is RelationKind.IMPORTS
    )
    assert imported.native_resolution.member.candidates == (
        imported.native_resolution.member.selected,
    )
    assert (
        imported.consolidated_resolution.candidates
        == imported.shared_value.candidate_ids
        == ()
    )
    calls = [r for r in value.content.records if r.identity[0] is RelationKind.CALLS]
    assert [r.call.source.text for r in calls[:2]] == ["send()", "send()"]
    assert calls[0].identity != calls[1].identity and calls[0].site == calls[1].site
    assert [r.call.source.text for r in calls[3:5]] == ["factory()()", "factory()"]
    assert calls[-1].context.execution_guards is None
    assert calls[-1].nonrepresentable_reasons == ("unknown_execution_guards",)
    assert len(value.content.projected_identities) + len(
        value.content.omitted_identities
    ) == len(graph.records)


@pytest.mark.parametrize("collapse", [False, True])
def test_fileless_and_collapsing_alternatives_remain_explicit(collapse):
    if collapse:
        parts = producers(
            [
                ("src/__init__.py", ""),
                ("src/pkg/__init__.py", ""),
                ("src/pkg/app.py", "from . import child"),
                ("src/pkg/child.py", ""),
            ],
            config=configuration(roots=("", "src")),
        )
    else:
        parts = producers(
            [("app.py", "import pkg"), ("one/pkg.py", ""), ("two/pkg/leaf.py", "")],
            config=configuration(roots=("one", "two")),
        )
    value = build(parts)
    (record,) = value.content.records
    assert (
        record.shared_value is None
        and record.consolidated_resolution.state is Resolution.UNCERTAIN
    )
    assert len(record.consolidated_resolution.candidates) == 2
    assert record.nonrepresentable_reasons == (
        ("distinct_targets_share_node",) if collapse else ("fileless_targets",)
    )
    canonical_graph_evidence_v1(value)


def test_accessor_is_obtained_once_and_handoff_is_detached(basic):
    graph, parsed, config = basic
    original = graph.ingestion
    with patch.object(
        GraphSnapshot, "ingestion", new_callable=PropertyMock, return_value=original
    ) as accessor:
        value = build_graph_evidence_v1(graph, parsed, producer_config=config)
        assert accessor.call_count == 1
    copied = dict(value.content.source_texts)
    copied.clear()
    graph.project_shared().relationships[0].conditions.clear()
    assert value.content.source_texts and build(basic) == value


def test_legacy_and_required_explicit_configuration(basic):
    graph, parsed, config = basic
    with pytest.raises(ValueError, match="Original ingestion handoff unavailable"):
        build_graph_evidence_v1(
            GraphSnapshot(graph.inventory, graph.source_texts, graph.by_identity),
            parsed,
            producer_config=config,
        )
    with pytest.raises(TypeError):
        build_graph_evidence_v1(graph, parsed)
    with pytest.raises(TypeError):
        build_graph_evidence_v1(graph, parsed, producer_config=None)


@pytest.mark.parametrize(
    "fault",
    [
        "revision",
        "missing_parse",
        "nodes",
        "symbol",
        "records",
        "duplicate",
        "identity_index",
        "condition",
        "binding",
        "ast",
    ],
)
def test_contradictory_producer_handoffs_rejected(basic, fault):
    graph, parsed, config = basic
    ni = graph.inventory.node_inventory
    if fault == "revision":
        parsed = replace(
            parsed, revision=parsed.revision.model_copy(update={"commit": "b" * 40})
        )
    elif fault == "missing_parse":
        parsed = replace(parsed, files=parsed.files[:-1])
    elif fault == "nodes":
        graph = replace(
            graph,
            inventory=replace(graph.inventory, node_inventory=replace(ni, nodes={})),
        )
    elif fault == "symbol":
        graph = replace(
            graph,
            inventory=replace(graph.inventory, node_inventory=replace(ni, symbols={})),
        )
    elif fault in {"records", "duplicate"}:
        records = (
            graph.records[:-1]
            if fault == "records"
            else (*graph.records, graph.records[-1])
        )
        graph = replace(graph, inventory=replace(graph.inventory, records=records))
    elif fault == "identity_index":
        graph = replace(graph, by_identity={})
    elif fault == "condition":
        associations = replace(ni.associations, conditions=())
        graph = replace(
            graph,
            inventory=replace(
                graph.inventory, node_inventory=replace(ni, associations=associations)
            ),
        )
    elif fault == "binding":
        from tests.knowledge_graph.test_nodes import changed_dependency

        dep = next(
            d
            for d in ni.associations.dependencies.dependencies
            if d.category.value == "call" and d.resolution.bindings
        )
        binding = next(b for b in dep.resolution.bindings if b.kind == "import")
        forged = replace(
            binding,
            import_resolution=replace(
                binding.import_resolution,
                occurrence=replace(binding.import_resolution.occurrence, ordinal=99),
            ),
        )
        changed = replace(dep, resolution=replace(dep.resolution, bindings=(forged,)))
        index = ni.associations.dependencies.dependencies.index(dep)
        graph = replace(
            graph,
            inventory=replace(
                graph.inventory,
                node_inventory=replace(
                    ni, associations=changed_dependency(ni.associations, index, changed)
                ),
            ),
        )
    else:
        # Disposable fresh pipeline: never mutate the module fixture's trusted AST.
        graph, parsed, config = producers([("app.py", "send()")])
        parsed.files[0].parsed.outcome.body[0].value.col_offset = 1
    with pytest.raises((TypeError, ValueError)):
        build_graph_evidence_v1(graph, parsed, producer_config=config)


@pytest.mark.parametrize(
    "part,field,value",
    [
        ("ingestion", "max_source_bytes", 0),
        ("ingestion", "max_eligible_files", 0),
        ("ingestion", "discovery_max_entries", 1),
        ("ingestion", "excluded_directories", ("vendor",)),
        ("parsing", "max_characters", 0),
        ("parsing", "max_nodes", 1),
        ("parsing", "max_depth", 1),
        ("parsing", "max_files", 0),
        ("parsing", "max_total_characters", 0),
        ("parsing", "max_retained_nodes", 0),
        ("parsing", "max_retained_observations", 0),
        ("conditions", "max_characters", 0),
    ],
)
def test_declared_configuration_crosschecks_retained_facts(part, field, value):
    graph, parsed, config = producers(
        [("vendor/app.py", "if gate:\n send()"), ("lib.py", "")]
    )
    changed = replace(
        config, **{part: replace(getattr(config, part), **{field: value})}
    )
    with pytest.raises((TypeError, ValueError)):
        build_graph_evidence_v1(graph, parsed, producer_config=changed)


@pytest.mark.parametrize(
    "bad",
    ["digest", "dangling_target", "source_text", "guard", "ordinal", "definition"],
)
def test_public_integrity_boundary_rejects_forgery(basic, bad):
    value = build(basic)
    if bad == "digest":
        changed = replace(value, fingerprint="0" * 64)
    else:
        content = value.content
        if bad == "source_text":
            fid = content.files[0].file_id
            texts = dict(content.source_texts)
            texts[fid] = texts[fid].replace("send", "xxxx")
            content = replace(content, source_texts=FrozenMap(texts))
        elif bad == "definition":
            first = content.records[0]
            content = replace(
                content,
                records=content.records[1:],
                projected_identities=tuple(
                    i for i in content.projected_identities if i != first.identity
                ),
            )
        else:
            record = next(
                r
                for r in content.records
                if r.identity[0] is RelationKind.CALLS
                and r.shared_value
                and r.native_resolution.state is Resolution.RESOLVED
            )
            if bad == "dangling_target":
                sid = "e" * 32
                from src.knowledge_graph.consumer_contract import TargetAlternativeV1

                altered = replace(
                    record,
                    native_resolution=replace(record.native_resolution, target_id=sid),
                    consolidated_resolution=replace(
                        record.consolidated_resolution,
                        selected=TargetAlternativeV1(sid, None),
                    ),
                    representable_target_id=sid,
                    shared_value=replace(record.shared_value, target_id=sid),
                )
            elif bad == "guard":
                from src.knowledge_graph.consumer_contract import (
                    ExecutionConditionV1,
                    GuardEvidenceV1,
                )
                from src.schemas.code import BranchKind

                guard = GuardEvidenceV1(
                    (record.site.file_id, 99), BranchKind.IF_TRUE, None
                )
                altered = replace(
                    record,
                    context=replace(
                        record.context,
                        lexical_guards=(guard,),
                        execution_guards=(guard,),
                    ),
                    shared_value=replace(
                        record.shared_value,
                        conditions=(
                            ExecutionConditionV1(
                                "fake", BranchKind.IF_TRUE, record.site
                            ),
                        ),
                    ),
                )
            else:
                identity = (RelationKind.CALLS, record.identity[1], 88)
                altered = replace(
                    record,
                    identity=identity,
                    call=replace(record.call, identity=identity),
                )
            records = tuple(
                altered if r.identity == record.identity else r for r in content.records
            )
            projected = tuple(
                altered.identity if i == record.identity else i
                for i in content.projected_identities
            )
            # Ordinal 88 also violates native ordering if later calls remain.
            try:
                content = replace(
                    content, records=records, projected_identities=projected
                )
            except ValueError:
                assert bad == "ordinal"
                return
        changed = GraphEvidenceV1(
            content,
            value.fingerprint_policy,
            fingerprint_content_bytes(canonical_value_bytes(content)),
        )
    with pytest.raises((TypeError, ValueError)):
        canonical_graph_evidence_v1(changed)


def test_deterministic_content_and_envelope_and_nondefault_policies(basic):
    first, second = build(basic), build(basic)
    assert canonical_graph_evidence_v1(first) == canonical_graph_evidence_v1(second)
    payload = canonical_value_bytes(first.content)
    assert (
        first.fingerprint
        == hashlib.sha256(
            b"codeveridra.graph-evidence.sha256/1\0" + payload
        ).hexdigest()
    )
    assert b'"fingerprint":' not in payload and b'"fingerprint_policy":' not in payload
    assert build(small_empty()).content.producer_config.parsing.max_files == 0


@pytest.mark.parametrize(
    "policy",
    [
        SnapshotParsePolicy(max_characters=0),
        SnapshotParsePolicy(max_nodes=1),
        SnapshotParsePolicy(max_depth=1),
    ],
)
def test_declared_rejection_limits_match_actual_native_rejections(policy):
    parts = producers([("app.py", "send()")], config=configuration(parsing=policy))
    value = build(parts)
    assert len(value.content.inventory.rejected_files) == 1
    assert value.content.records == ()
    canonical_graph_evidence_v1(value)


@pytest.mark.parametrize(
    "fault", ["cycle", "parsed_type", "visited_bool", "entry", "files_list"]
)
def test_malformed_retained_trees_rejected_before_native_walkers(fault):
    graph, parsed, config = producers([("app.py", "send()")])
    entry = parsed.files[0]
    if fault == "cycle":
        call = entry.parsed.outcome.body[0].value
        call.func = call
    elif fault == "parsed_type":
        parsed = replace(parsed, files=(replace(entry, parsed=None),))
    elif fault == "visited_bool":
        parsed = replace(parsed, files=(replace(entry, visited_nodes=True),))
    elif fault == "entry":
        parsed = replace(parsed, files=(None,))
    else:
        parsed = replace(parsed, files=list(parsed.files))
    with pytest.raises((TypeError, ValueError)):
        build_graph_evidence_v1(graph, parsed, producer_config=config)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_transition",
        "dangling_transition",
        "shared_expression",
        "binding_reference",
        "cross_file_owner",
    ],
)
def test_integrity_checks_guard_binding_and_ownership_references(basic, fault):
    value = build(basic)
    content = value.content
    if fault in {"missing_transition", "dangling_transition", "shared_expression"}:
        # A real if/elif/else chain supplies native transition provenance.
        value = build(
            producers([("app.py", "if flag:\n a()\nelif other:\n b()\nelse:\n c()")])
        )
        content = value.content
        record = content.records[-1]
        if fault == "shared_expression":
            conditions = (
                replace(record.shared_value.conditions[0], expression="forged"),
                *record.shared_value.conditions[1:],
            )
            altered = replace(
                record, shared_value=replace(record.shared_value, conditions=conditions)
            )
        else:
            guard = record.context.execution_guards[0]
            transition = (
                None
                if fault == "missing_transition"
                else replace(guard.transition, next_condition=(record.site.file_id, 99))
            )
            guard = replace(guard, transition=transition)
            sequence = (guard, *record.context.execution_guards[1:])
            altered = replace(
                record,
                context=replace(
                    record.context, lexical_guards=sequence, execution_guards=sequence
                ),
            )
    else:
        record = next(r for r in content.records if r.identity[0] is RelationKind.CALLS)
        if fault == "binding_reference":
            binding = record.native_resolution.bindings[0]
            altered = replace(
                record,
                native_resolution=replace(
                    record.native_resolution,
                    bindings=(
                        replace(
                            binding,
                            import_identity=(
                                RelationKind.IMPORTS,
                                record.site.file_id,
                                99,
                            ),
                        ),
                    ),
                ),
            )
        else:
            owner = next(
                s.symbol_id
                for s in content.symbols
                if s.location.file_id != record.site.file_id
            )
            altered = replace(
                record,
                source_owner_id=owner,
                context=replace(
                    record.context,
                    body_owner_id=owner,
                    execution_context="function_body",
                ),
                shared_value=replace(record.shared_value, source_id=owner),
            )
    records = tuple(
        altered if r.identity == record.identity else r for r in content.records
    )
    changed = replace(content, records=records)
    forged = GraphEvidenceV1(
        changed,
        value.fingerprint_policy,
        fingerprint_content_bytes(canonical_value_bytes(changed)),
    )
    with pytest.raises(ValueError):
        canonical_graph_evidence_v1(forged)


def test_complete_integrity_rejects_utf8_split_coordinates():
    from src.knowledge_graph.consumer_contract import ByteSpanV1, SourceFragmentV1

    value = build(producers([("app.py", "\u00e9;send()")]))
    (record,) = value.content.records
    fid = record.site.file_id
    span = ByteSpanV1(fid, 1, 1, 1, 7)  # Column one is inside the encoded e-acute.
    call = replace(
        record.call,
        source=SourceFragmentV1(span, "send()"),
        callee=SourceFragmentV1(ByteSpanV1(fid, 1, 1, 1, 5), "send"),
    )
    altered = replace(
        record, call=call, context=replace(record.context, source_span=span)
    )
    content = replace(value.content, records=(altered,))
    forged = GraphEvidenceV1(
        content,
        value.fingerprint_policy,
        fingerprint_content_bytes(canonical_value_bytes(content)),
    )
    with pytest.raises(ValueError, match="UTF-8 byte boundary"):
        canonical_graph_evidence_v1(forged)


def test_runtime_roots_and_nonimpacting_configuration_declarations(basic):
    graph, parsed, config = basic
    with pytest.raises(ValueError, match="runtime"):
        build_graph_evidence_v1(
            graph,
            parsed,
            producer_config=replace(
                config, runtime=replace(config.runtime, version=(3, 11, 999))
            ),
        )
    with pytest.raises(ValueError):
        build_graph_evidence_v1(
            graph,
            parsed,
            producer_config=replace(config, module_source_roots=("missing",)),
        )
    first = build(basic)
    changed = replace(
        config,
        ingestion=replace(
            config.ingestion, max_source_bytes=config.ingestion.max_source_bytes + 1
        ),
    )
    second = build_graph_evidence_v1(graph, parsed, producer_config=changed)
    assert first.fingerprint != second.fingerprint
    assert first.content.records == second.content.records
    # Both declarations are locally compatible; neither proves past invocation.


def test_complete_builder_preserves_evaluation_ownership_and_limitations():
    text = "def send(): pass\nif gate:\n @deco(send())\n def run(value=send()):\n  if ready:\n   send()\nclass C:\n send()\nassert send()\nwith manager:\n send()\n"
    value = build(producers([("app.py", text)]))
    calls = [r for r in value.content.records if r.identity[0] is RelationKind.CALLS]
    header = next(r for r in calls if r.site.start_line == 4)
    body = next(r for r in calls if r.site.start_line == 6)
    assert header.context.body_owner_id is None
    assert header.context.execution_guards[0].condition == (header.site.file_id, 0)
    assert body.context.body_owner_id == body.source_owner_id
    assert [g.condition[1] for g in body.context.lexical_guards] == [0, 1]
    assert [g.condition[1] for g in body.context.execution_guards] == [1]
    class_call = next(r for r in calls if r.site.start_line == 8)
    assert class_call.context.execution_context == "class_body"
    assert "class_body" in class_call.context.verification_limitations
    assert (
        "assert_expression"
        in next(
            r for r in calls if r.site.start_line == 9
        ).context.verification_limitations
    )
    with_call = next(r for r in calls if r.site.start_line == 11)
    assert with_call.context.execution_guards == ()
    assert "implicit_protocol" in with_call.context.verification_limitations
    assert "anonymous_scope" not in with_call.context.verification_limitations
    canonical_graph_evidence_v1(value)


def test_integrity_rejects_gap_after_removing_a_native_call(basic):
    value = build(basic)
    removed = next(
        r for r in value.content.records if r.identity[0] is RelationKind.CALLS
    )
    content = replace(
        value.content,
        records=tuple(
            r for r in value.content.records if r.identity != removed.identity
        ),
        projected_identities=tuple(
            i for i in value.content.projected_identities if i != removed.identity
        ),
    )
    forged = GraphEvidenceV1(
        content,
        value.fingerprint_policy,
        fingerprint_content_bytes(canonical_value_bytes(content)),
    )
    with pytest.raises(ValueError, match="dependency ordinal accounting"):
        canonical_graph_evidence_v1(forged)


def _configuration_git(root, *args, data=b""):
    """Raw Git transport for names that Windows cannot materialize as files."""
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    return subprocess.run(
        ["git", *args],
        cwd=root,
        env=env,
        input=data,
        capture_output=True,
        check=True,
        timeout=10,
    ).stdout


def _configuration_repository(root, entries, config, *, object_format="sha1"):
    root.mkdir()
    git(root, "init", "--template=", f"--object-format={object_format}")
    git(root, "commit", "--allow-empty", "-m", "base")
    base = git(root, "rev-parse", "HEAD").encode("ascii")
    tree = {}
    for path, mode, raw in entries:
        oid = (
            base
            if mode == b"160000"
            else _configuration_git(
                root, "hash-object", "-w", "--stdin", data=raw
            ).strip()
        )
        directory = tree
        components = path.split(b"/")
        for component in components[:-1]:
            directory = directory.setdefault(component, {})
        directory[components[-1]] = (mode, oid)

    def store_tree(directory):
        records = []
        for name, value in directory.items():
            if isinstance(value, dict):
                header = b"040000 tree " + store_tree(value)
            else:
                mode, oid = value
                header = mode + (b" commit " if mode == b"160000" else b" blob ") + oid
            records.append(header + b"\t" + name + b"\0")
        return _configuration_git(root, "mktree", "-z", data=b"".join(records)).strip()

    pinned = git(
        root,
        "commit-tree",
        store_tree(tree).decode("ascii"),
        "-p",
        base.decode("ascii"),
        "-m",
        "pinned configuration",
    )
    git(root, "update-ref", "HEAD", pinned)
    revision = CommitRef(repo_id="configuration", commit=pinned)
    source = ingest_snapshot(
        root, revision, config.ingestion.to_policy(), allowed_root=root
    )
    return revision, producers(source=source, config=config)


@pytest.fixture(scope="module")
def configuration_history(tmp_path_factory):
    root = tmp_path_factory.mktemp("configuration-history") / "repo"
    config = configuration(
        ingestion=IngestionPolicy(
            discovery=DiscoveryPolicy(frozenset({"excluded"})), skip_unsupported=True
        )
    )
    revision, parts = _configuration_repository(
        root,
        [
            (b"app.py", b"100644", b"x=1\n"),
            (b"excluded/hidden.py", b"100755", b"send()\n"),
        ],
        config,
    )
    # Both a newer commit and a dirty checkout must be irrelevant to this source.
    write_files(root, {"app.py": "newer()\n"})
    git(root, "add", "app.py")
    git(root, "commit", "-m", "newer")
    write_files(root, {"app.py": "dirty()\n"})
    return root, revision, parts


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("blob_max_bytes", 0, "Ingestion inventory/statistics"),
        ("discovery_max_output_bytes", 1, "Discovery listing"),
        ("excluded_directories", (), "Discovery skip"),
    ],
)
def test_original_audit_configurations_rejected(
    configuration_history, field, value, error
):
    root, revision, parts = configuration_history
    graph, parsed, config = parts
    assert graph.ingestion.stats.accepted_bytes == 4
    assert graph.ingestion.stats.accepted_files == 1
    assert graph.ingestion.discovery_skips[0].path_bytes == b"excluded/hidden.py"
    assert build(parts).content.source_texts[revision.file_id_for("app.py")] == "x=1\n"
    altered = replace(config, ingestion=replace(config.ingestion, **{field: value}))
    with pytest.raises(ValueError, match=error):
        build_graph_evidence_v1(graph, parsed, producer_config=altered)
    if field == "discovery_max_output_bytes":
        with pytest.raises(IngestionError) as caught:
            ingest_snapshot(
                root, revision, altered.ingestion.to_policy(), allowed_root=root
            )
        assert caught.value.reason_code == "discovery_byte_limit"
    else:
        actual = ingest_snapshot(
            root, revision, altered.ingestion.to_policy(), allowed_root=root
        )
        assert actual.stats != graph.ingestion.stats


def test_configuration_exact_limits_and_one_byte_short(configuration_history):
    root, revision, parts = configuration_history
    listing = _configuration_git(
        root, "ls-tree", "-r", "-z", "--full-tree", revision.commit
    )
    # Two regular records: 40 OID bytes + 14 framing bytes + each exact path.
    assert len(listing) == 2 * 54 + len(b"app.py") + len(b"excluded/hidden.py")
    original = parts[2]
    exact = replace(
        original,
        ingestion=replace(
            original.ingestion,
            discovery_max_output_bytes=len(listing),
            discovery_max_entries=2,
            blob_max_bytes=4,
            max_eligible_files=1,
            max_source_bytes=4,
        ),
    )
    source = ingest_snapshot(
        root, revision, exact.ingestion.to_policy(), allowed_root=root
    )
    value = build(producers(source=source, config=exact))
    assert value.content.source_texts[revision.file_id_for("app.py")] == "x=1\n"
    for field, insufficient in (
        ("blob_max_bytes", 3),
        ("max_source_bytes", 3),
        ("discovery_max_output_bytes", len(listing) - 1),
        ("discovery_max_entries", 1),
        ("max_eligible_files", 0),
    ):
        changed = replace(
            exact, ingestion=replace(exact.ingestion, **{field: insufficient})
        )
        with pytest.raises(ValueError):
            build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


@pytest.mark.parametrize("entries", [[], [(b"empty.py", b"100644", b"")]])
def test_configuration_empty_sources_allow_zero_blob_and_source_budgets(
    tmp_path, entries
):
    config = configuration(
        ingestion=IngestionPolicy(blob_limits=BlobLimits(0), max_source_bytes=0)
    )
    _, parts = _configuration_repository(tmp_path / "repo", entries, config)
    assert build(parts).content.records == ()
    assert parts[0].ingestion.stats.accepted_bytes == 0


def test_configuration_multiple_files_use_aggregate_bound_only(tmp_path):
    config = configuration(
        ingestion=IngestionPolicy(blob_limits=BlobLimits(4), max_source_bytes=8)
    )
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", b"x=1\n"), (b"b.py", b"100644", b"y=2\n")],
        config,
    )
    assert parts[0].ingestion.stats.accepted_bytes == 8
    assert len(build(parts).content.files) == 2  # Total bytes need not fit ONE blob.
    with pytest.raises(ValueError, match="Ingestion inventory/statistics"):
        build_graph_evidence_v1(
            parts[0],
            parts[1],
            producer_config=replace(
                config, ingestion=replace(config.ingestion, blob_max_bytes=3)
            ),
        )


@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
def test_configuration_raw_skip_precedence_and_listing_bound(tmp_path, object_format):
    entries = [
        (b"app.py", b"100644", b""),
        (b"ignored/link.py", b"120000", b"app.py"),
        (b"ignored/module", b"160000", b""),
        (b"ignored/bad\xff.py", b"100644", b""),
        (b"ignored/bad\\name.py", b"100644", b""),
    ]
    original = configuration(
        ingestion=IngestionPolicy(discovery=DiscoveryPolicy(frozenset()))
    )
    root = tmp_path / "repo"
    revision, parts = _configuration_repository(
        root, entries, original, object_format=object_format
    )
    source = parts[0].ingestion
    assert {s.reason for s in source.discovery_skips} == {
        "symlink",
        "submodule",
        "invalid_utf8",
        "unsupported_path",
    }
    raw = _configuration_git(
        root, "ls-tree", "-r", "-z", "--full-tree", revision.commit
    )
    # The submodule's known 'commit' type contributes two extra framing bytes.
    expected = sum(len(revision.commit) + 14 + len(path) for path, _, _ in entries) + 2
    assert len(raw) == expected
    exact = replace(
        original,
        ingestion=replace(
            original.ingestion,
            excluded_directories=("app.py", "ignored"),
            discovery_max_output_bytes=expected,
            discovery_max_entries=len(entries),
            blob_max_bytes=0,
            max_source_bytes=0,
        ),
    )
    # Earlier independent skip reasons win; matching the filename is not exclusion.
    actual = ingest_snapshot(
        root, revision, exact.ingestion.to_policy(), allowed_root=root
    )
    assert actual == source
    value = build(producers(source=actual, config=exact))
    assert any(
        s.path_bytes == b"ignored/bad\xff.py"
        for s in value.content.inventory.discovery_skips
    )
    with pytest.raises(ValueError, match="Discovery listing"):
        build_graph_evidence_v1(
            parts[0],
            parts[1],
            producer_config=replace(
                exact,
                ingestion=replace(
                    exact.ingestion, discovery_max_output_bytes=expected - 1
                ),
            ),
        )


@pytest.mark.parametrize("excluded", [(), ("EXCLUDED",), ("hidden.py",), ("cluded",)])
def test_configuration_exclusions_match_case_sensitive_parent_components(
    configuration_history, excluded
):
    _, _, parts = configuration_history
    changed = replace(
        parts[2], ingestion=replace(parts[2].ingestion, excluded_directories=excluded)
    )
    with pytest.raises(ValueError, match="Discovery skip"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_configuration_exclusions_precede_extension_skips(tmp_path):
    original = configuration(
        ingestion=IngestionPolicy(discovery=DiscoveryPolicy(frozenset()))
    )
    _, parts = _configuration_repository(
        tmp_path / "repo", [(b"docs/info.txt", b"100644", b"notes")], original
    )
    assert build(parts).content.inventory.discovery_skips[0].reason == "extension"
    changed = replace(
        original, ingestion=replace(original.ingestion, excluded_directories=("docs",))
    )
    with pytest.raises(ValueError, match="Discovery skip"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


@pytest.mark.parametrize("field", ["blob_max_bytes", "max_source_bytes"])
@pytest.mark.parametrize(
    "raw,reason",
    [
        (b"x\0y", "binary_content"),
        (b"# coding: cp1252\n", "unsupported_codec"),
        (b"# coding: ascii\n\xff", "invalid_encoding"),
    ],
)
def test_configuration_decode_skips_require_nonzero_earlier_byte_allowances(
    tmp_path, field, raw, reason
):
    _, parts = _configuration_repository(
        tmp_path / "repo", [(b"bad.py", b"100644", raw)], configuration()
    )
    assert build(parts).content.inventory.content_skips[0].reason_code == reason
    changed = replace(parts[2], ingestion=replace(parts[2].ingestion, **{field: 0}))
    with pytest.raises(ValueError, match="Content skip"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_configuration_oversize_skip_allows_zero_budgets_and_requires_skip_policy(
    tmp_path,
):
    config = configuration(
        ingestion=IngestionPolicy(
            blob_limits=BlobLimits(0), max_source_bytes=0, skip_unsupported=True
        )
    )
    _, parts = _configuration_repository(
        tmp_path / "repo", [(b"big.py", b"100644", b"x=1\n")], config
    )
    assert (
        build(parts).content.inventory.content_skips[0].reason_code == "blob_too_large"
    )
    changed = replace(
        config, ingestion=replace(config.ingestion, skip_unsupported=False)
    )
    with pytest.raises(ValueError, match="Ingestion inventory/statistics"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_configuration_consistency_does_not_authenticate_unretained_limits(
    configuration_history,
):
    root, revision, parts = configuration_history
    for limit in (100, 101):
        changed = replace(
            parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=limit)
        )
        actual = ingest_snapshot(
            root, revision, changed.ingestion.to_policy(), allowed_root=root
        )
        assert actual == parts[0].ingestion
        assert (
            build_graph_evidence_v1(
                parts[0], parts[1], producer_config=changed
            ).content.producer_config
            == changed
        )


@pytest.mark.parametrize("skipped_first", [False, True])
def test_configuration_decode_skip_respects_known_prior_accepted_bytes(
    tmp_path, skipped_first
):
    accepted, skipped = (b"z.py", b"a.py") if skipped_first else (b"a.py", b"z.py")
    root = tmp_path / "repo"
    config = configuration(
        ingestion=IngestionPolicy(
            blob_limits=BlobLimits(4), max_source_bytes=5, skip_unsupported=True
        )
    )
    revision, parts = _configuration_repository(
        root, [(accepted, b"100644", b"x=1\n"), (skipped, b"100644", b"\0")], config
    )
    assert (
        build(parts).content.inventory.content_skips[0].reason_code == "binary_content"
    )
    exact = replace(config, ingestion=replace(config.ingestion, max_source_bytes=4))
    if skipped_first:
        actual = ingest_snapshot(
            root, revision, exact.ingestion.to_policy(), allowed_root=root
        )
        assert actual == parts[0].ingestion
        assert build_graph_evidence_v1(parts[0], parts[1], producer_config=exact)
    else:
        with pytest.raises(ValueError, match="Content skip"):
            build_graph_evidence_v1(parts[0], parts[1], producer_config=exact)
        with pytest.raises(IngestionError) as caught:
            ingest_snapshot(
                root, revision, exact.ingestion.to_policy(), allowed_root=root
            )
        assert caught.value.reason_code == "collection_byte_limit"


@pytest.mark.parametrize("raw", [b"x=1\n", b"\0"])
def test_configuration_new_exclusion_rejects_accepted_or_content_skipped_paths(
    tmp_path, raw
):
    config = configuration(
        ingestion=IngestionPolicy(
            discovery=DiscoveryPolicy(frozenset()), skip_unsupported=True
        )
    )
    _, parts = _configuration_repository(
        tmp_path / "repo", [(b"src/file.py", b"100644", raw)], config
    )
    assert build(parts)
    changed = replace(
        config, ingestion=replace(config.ingestion, excluded_directories=("src",))
    )
    with pytest.raises(ValueError, match="Admitted path"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_configuration_discovery_bound_does_not_invent_unretained_mode(tmp_path):
    root = tmp_path / "repo"
    config = configuration()
    revision, parts = _configuration_repository(
        root, [(b"bad\xff.py", b"160000", b"")], config
    )
    assert parts[0].ingestion.discovery_skips[0].reason == "invalid_utf8"
    listing = _configuration_git(
        root, "ls-tree", "-r", "-z", "--full-tree", revision.commit
    )
    # Earlier path rejection did not retain whether this was blob or commit.
    # The two-byte ambiguity cannot be resolved by inventing a discarded mode.
    minimum = 54 + len(b"bad\xff.py")
    assert len(listing) == minimum + 2
    declared = replace(
        config, ingestion=replace(config.ingestion, discovery_max_output_bytes=minimum)
    )
    assert build_graph_evidence_v1(parts[0], parts[1], producer_config=declared)
    with pytest.raises(IngestionError) as caught:
        ingest_snapshot(
            root, revision, declared.ingestion.to_policy(), allowed_root=root
        )
    assert caught.value.reason_code == "discovery_byte_limit"


@pytest.mark.parametrize(
    "bom,empty_count,original_bytes", [(b"", 1, 6), (b"\xef\xbb\xbf", 2, 9)]
)
def test_source_bytes_original_empty_file_masking_rejected(
    tmp_path, bom, empty_count, original_bytes
):
    root = tmp_path / "repo"
    entries = [(b"long.py", b"100644", bom + b"x=123\n")]
    entries += [(f"empty{i}.py".encode(), b"100644", b"") for i in range(empty_count)]
    revision, parts = _configuration_repository(root, entries, configuration())
    assert parts[0].ingestion.stats.accepted_bytes == original_bytes
    assert parts[0].ingestion.stats.accepted_files == empty_count + 1
    assert (
        build(parts).content.source_texts[revision.file_id_for("long.py")] == "x=123\n"
    )
    write_files(root, {"long.py": "newer()\n"})
    git(root, "add", "long.py")
    git(root, "commit", "-m", "newer source byte history")
    write_files(root, {"long.py": "dirty()\n"})
    actual = ingest_snapshot(
        root, revision, parts[2].ingestion.to_policy(), allowed_root=root
    )
    assert actual == parts[0].ingestion
    changed = replace(parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=3))
    with pytest.raises(ValueError, match="Decoded source length"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_source_bytes_exact_ascii_and_one_byte_short(tmp_path):
    config = configuration(
        ingestion=IngestionPolicy(blob_limits=BlobLimits(6), max_source_bytes=6)
    )
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", b"x=123\n"), (b"empty.py", b"100644", b"")],
        config,
    )
    assert len(build(parts).content.files) == 2
    for limit in (7, 100):
        assert build_graph_evidence_v1(
            parts[0],
            parts[1],
            producer_config=replace(
                config, ingestion=replace(config.ingestion, blob_max_bytes=limit)
            ),
        )
    with pytest.raises(ValueError, match="Decoded source length"):
        build_graph_evidence_v1(
            parts[0],
            parts[1],
            producer_config=replace(
                config, ingestion=replace(config.ingestion, blob_max_bytes=5)
            ),
        )


@pytest.mark.parametrize(
    "raw,text",
    [
        (b"# coding: ascii\r\nx=1\n# end\r", "# coding: ascii\r\nx=1\n# end\r"),
        (
            b"# coding: latin-1\r\ncaf\xe9=1\n# end\r",
            "# coding: latin-1\r\ncafé=1\n# end\r",
        ),
        (
            "# coding: utf-8\r\n变量='é'\n# 😀\r".encode(),
            "# coding: utf-8\r\n变量='é'\n# 😀\r",
        ),
        (b"\xef\xbb\xbf" + "café=1\r\n# 😀\n".encode(), "café=1\r\n# 😀\n"),
    ],
)
def test_source_bytes_supported_codecs_and_exact_terminators(tmp_path, raw, text):
    config = configuration(
        ingestion=IngestionPolicy(
            blob_limits=BlobLimits(len(raw)), max_source_bytes=len(raw)
        )
    )
    revision, parts = _configuration_repository(
        tmp_path / "repo", [(b"source.py", b"100644", raw)], config
    )
    assert parts[0].ingestion.stats.accepted_bytes == len(raw)
    assert build(parts).content.source_texts[revision.file_id_for("source.py")] == text
    if b"latin-1" in raw:
        assert len(text.encode("utf-8")) == len(raw) + 1
    if raw.startswith(b"\xef\xbb\xbf"):
        assert len(text.encode("utf-8")) == len(raw) - 3


def test_source_bytes_aggregate_gate_is_still_independent(tmp_path):
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", b"\xef\xbb\xbf1\n"), (b"b.py", b"100644", b"2\n")],
        configuration(),
    )
    assert parts[0].ingestion.stats.accepted_bytes == 7
    assert all(len(t) == 2 for t in parts[0].source_texts.values())
    changed = replace(parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=3))
    with pytest.raises(ValueError, match="Ingestion inventory/statistics"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_source_bytes_total_must_cover_all_character_lower_bounds(tmp_path):
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", b"x=123\n"), (b"b.py", b"100644", b"y=123\n")],
        configuration(),
    )
    assert build(parts)
    source = parts[0].ingestion
    forged = replace(source, stats=replace(source.stats, accepted_bytes=11))
    graph = replace(parts[0], _ingestion=forged)
    with pytest.raises(ValueError, match="Accepted byte total.*codec bounds"):
        build_graph_evidence_v1(graph, parts[1], producer_config=parts[2])


@pytest.mark.parametrize("case", ["empty_bom", "ascii_bom", "unicode"])
def test_source_bytes_codec_capacity_can_be_stricter_than_n_times_limit(tmp_path, case):
    if case == "empty_bom":
        entries = [(b"a.py", b"100644", b"\xef\xbb\xbf"), (b"b.py", b"100644", b"")]
        limit, reason = 2, "Accepted byte total.*codec bounds"
    elif case == "ascii_bom":
        entries = [
            (b"a.py", b"100644", b"\xef\xbb\xbf1\n"),
            (b"b.py", b"100644", b"12\n"),
        ]
        limit, reason = 4, "Accepted byte total.*codec bounds"
    else:
        entries = [
            (b"a.py", b"100644", "变量\n".encode()),
            (b"b.py", b"100644", b""),
            (b"c.py", b"100644", b""),
        ]
        limit, reason = 3, "Supported source codecs"
    _, parts = _configuration_repository(tmp_path / "repo", entries, configuration())
    assert build(parts)
    assert parts[0].ingestion.stats.accepted_bytes <= len(entries) * limit
    assert all(len(t) <= limit for t in parts[0].source_texts.values())
    changed = replace(
        parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=limit)
    )
    with pytest.raises(ValueError, match=reason):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_source_bytes_codec_increment_contradiction_inside_interval(tmp_path):
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", b"1\n")],
        configuration(),
    )
    assert build(parts)
    source = parts[0].ingestion
    # The actual native output has two bytes. A forged total of three is
    # inside its {2,5} size interval, but cannot be produced by a BOM increment.
    graph = replace(
        parts[0],
        _ingestion=replace(source, stats=replace(source.stats, accepted_bytes=3)),
    )
    with pytest.raises(ValueError, match="source codec size increments"):
        build_graph_evidence_v1(graph, parts[1], producer_config=parts[2])


def test_source_bytes_earlier_character_bounds_prevent_empty_suffix_masking(tmp_path):
    root = tmp_path / "repo"
    config = configuration(
        ingestion=IngestionPolicy(
            blob_limits=BlobLimits(4), max_source_bytes=5, skip_unsupported=True
        )
    )
    revision, parts = _configuration_repository(
        root,
        [
            (b"a.py", b"100644", b"123\n"),
            (b"middle.py", b"100644", b"\0"),
            (b"z.py", b"100644", b""),
        ],
        config,
    )
    assert build(parts)
    changed = replace(config, ingestion=replace(config.ingestion, max_source_bytes=4))
    with pytest.raises(ValueError, match="Content skip"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)
    with pytest.raises(IngestionError) as caught:
        ingest_snapshot(
            root, revision, changed.ingestion.to_policy(), allowed_root=root
        )
    assert caught.value.reason_code == "collection_byte_limit"


def test_source_bytes_bounds_do_not_identify_bom_owner(tmp_path):
    configs = []
    for name, a, z in [
        ("first_bom", b"\xef\xbb\xbf1\n", b""),
        ("last_bom", b"1\n", b"\xef\xbb\xbf"),
    ]:
        root = tmp_path / name
        revision, parts = _configuration_repository(
            root, [(b"a.py", b"100644", a), (b"z.py", b"100644", z)], configuration()
        )
        assert parts[0].ingestion.stats.accepted_bytes == 5
        changed = replace(
            parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=3)
        )
        value = build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)
        assert sorted(value.content.source_texts.values()) == ["", "1\n"]
        actual = ingest_snapshot(
            root, revision, changed.ingestion.to_policy(), allowed_root=root
        )
        configs.append(actual == parts[0].ingestion)
    assert configs == [False, True]  # Same lengths/total cannot locate the BOM.


@pytest.mark.parametrize(
    "raw,text",
    [
        (
            b"#!/python\r# coding: latin_1\ncaf\xe9=1\r\n",
            "#!/python\r# coding: latin_1\ncafé=1\r\n",
        ),
        (b"# \xc3\xa9\r# coding: latin-1\nv=1\r\n", "# Ã©\r# coding: latin-1\nv=1\r\n"),
        (
            b"\xef\xbb\xbf# coding: UTF_8_fixture_suffix\r\nv=1\n",
            "# coding: UTF_8_fixture_suffix\r\nv=1\n",
        ),
        (b"# coding: utf8\nv=1\n", "# coding: utf8\nv=1\n"),
        (
            "x=1\n# coding: latin-1\ncafé=1\n".encode(),
            "x=1\n# coding: latin-1\ncafé=1\n",
        ),
        (b"\xef\xbb\xbf\xef\xbb\xbf1\n", "\ufeff1\n"),
    ],
)
def test_source_bytes_native_declaration_rules_and_aliases(tmp_path, raw, text):
    config = configuration(
        ingestion=IngestionPolicy(
            blob_limits=BlobLimits(len(raw)), max_source_bytes=len(raw)
        )
    )
    revision, parts = _configuration_repository(
        tmp_path / "repo", [(b"a.py", b"100644", raw)], config
    )
    assert build(parts).content.source_texts[revision.file_id_for("a.py")] == text
    assert parts[0].ingestion.stats.accepted_bytes == len(raw)


@pytest.mark.parametrize("text", ["# coding: utf-8\ncafé=1\n", "café=1\n"])
def test_source_bytes_utf8_constraint_cannot_borrow_latin1_size(tmp_path, text):
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", text.encode()), (b"b.py", b"100644", "é\n".encode())],
        configuration(),
    )
    assert build(parts)
    limit = len(text)
    assert parts[0].ingestion.stats.accepted_bytes <= 2 * limit
    changed = replace(
        parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=limit)
    )
    with pytest.raises(ValueError, match="Supported source codecs"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_source_bytes_leading_decoded_bom_requires_another_original_bom(tmp_path):
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [
            (b"a.py", b"100644", b"\xef\xbb\xbf\xef\xbb\xbf1\n"),
            (b"z.py", b"100644", b""),
        ],
        configuration(),
    )
    assert build(parts)
    assert parts[0].ingestion.stats.accepted_bytes == 8
    changed = replace(parts[2], ingestion=replace(parts[2].ingestion, blob_max_bytes=5))
    with pytest.raises(ValueError, match="Supported source codecs"):
        build_graph_evidence_v1(parts[0], parts[1], producer_config=changed)


def test_source_bytes_native_bom_alias_conflict_remains_a_content_skip(tmp_path):
    _, parts = _configuration_repository(
        tmp_path / "repo",
        [(b"a.py", b"100644", b"\xef\xbb\xbf# coding: utf8\nv=1\n")],
        configuration(),
    )
    assert (
        build(parts).content.inventory.content_skips[0].reason_code
        == "invalid_encoding"
    )


def test_source_bytes_unit_fixture_counts_utf8_without_rewriting_original_ingestion(
    tmp_path,
):
    synthetic = producers([("unit.py", "é;send()")])
    assert synthetic[0].ingestion.stats.accepted_bytes == 9
    assert build(synthetic)
    raw = b"# coding: latin-1\ncaf\xe9=1\n"
    _, actual = _configuration_repository(
        tmp_path / "repo", [(b"latin.py", b"100644", raw)], configuration()
    )
    source = actual[0].ingestion
    assert source.stats.accepted_bytes == len(raw)
    assert (
        sum(len(t.encode("utf-8")) for t in source.source_texts.values())
        == len(raw) + 1
    )
    rebuilt = producers(source=source, config=actual[2])
    assert rebuilt[0].ingestion.stats == source.stats
    assert build(rebuilt)
