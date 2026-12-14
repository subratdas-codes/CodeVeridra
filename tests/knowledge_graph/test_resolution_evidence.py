"""Independent native/consolidated/projection assertions; no resolver substitution."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from src.ingestion.snapshot import ContentSkip, PythonEntry
from src.knowledge_graph.consumer_contract import (
    BindingEvidenceV1,
    ConsolidatedResolutionV1,
    ExecutionConditionV1,
    LocationV1,
    ModuleCandidateV1,
    NativeCallResolutionV1,
    NativeImportDecisionV1,
    SharedRelationshipValueV1,
    TargetAlternativeV1,
)
from src.knowledge_graph.consumer_serialization import canonical_value_bytes
from src.knowledge_graph.inventory_evidence import build_inventory_status_v1
from src.knowledge_graph.relationships import build_graph_relationships
from src.knowledge_graph.resolution_evidence import (
    convert_consolidated_resolution_v1,
    convert_native_resolution_v1,
    convert_projection_v1,
    validate_resolution_layers_v1,
)
from src.parsing.module_resolution import ModuleKind, ResolutionReason, SourceState
from src.schemas.code import BranchKind
from src.schemas.graph import RelationKind, Resolution
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.integration.test_graph_pipeline import graph_pipeline
from tests.knowledge_graph.test_nodes import changed_dependency
from tests.knowledge_graph.test_relationships import prepare


@pytest.fixture(scope="module")
def native():
    nodes, source = prepare(
        [
            (
                "app.py",
                "from pkg import send\nimport absent\nsend()\nif flag:\n def choose(): pass\nelse:\n def choose(): pass\nchoose()\n",
            ),
            ("pkg.py", "def send(): pass\n"),
        ]
    )
    relationships = build_graph_relationships(nodes, source)
    records = tuple(r for r in relationships.records if r.association)
    return nodes, source, records


def module():
    return ModuleCandidateV1(
        "pkg", ModuleKind.MODULE, "", "pkg.py", "f" * 32, SourceState.PARSED, None, True
    )


@pytest.mark.parametrize(
    "value,expected",
    [
        (
            BindingEvidenceV1(
                "send", None, LocationV1("f" * 32, 1, 1), "definition", None
            ),
            b'{"import_identity":null,"kind":"definition","location":{"end_line":1,"file_id":"'
            + b"f" * 32
            + b'","start_line":1},"name":"send","scope_symbol_id":null}',
        ),
        (
            NativeCallResolutionV1(Resolution.UNRESOLVED, None, (), "unknown", ()),
            b'{"bindings":[],"candidate_ids":[],"reason":"unknown","state":"unresolved","target_id":null}',
        ),
        (
            ConsolidatedResolutionV1(Resolution.UNRESOLVED, None, ()),
            b'{"candidates":[],"selected":null,"state":"unresolved"}',
        ),
        (
            SharedRelationshipValueV1(
                "f" * 32,
                RelationKind.CALLS,
                LocationV1("f" * 32, 1, 1),
                "send()",
                Resolution.UNRESOLVED,
                None,
                (),
                (),
            ),
            b'{"candidate_ids":[],"conditions":[],"kind":"calls","resolution":"unresolved","site":{"end_line":1,"file_id":"'
            + b"f" * 32
            + b'","start_line":1},"source_id":"'
            + b"f" * 32
            + b'","target_id":null,"target_text":"send()"}',
        ),
    ],
)
def test_independent_resolution_canonical_byte_fixtures(value, expected):
    assert canonical_value_bytes(value) == expected
    assert canonical_value_bytes(value) == expected


def test_native_resolved_import_singletons_are_not_consolidated_candidates(native):
    nodes, source, records = native
    record = records[0]
    dep = record.association.dependency
    result = convert_native_resolution_v1(dep, inventory=nodes)
    assert result.module.state is result.member.state is Resolution.RESOLVED
    assert result.module.selected == result.module.candidates[0]
    assert result.member.selected == result.member.candidates[0]
    assert len(result.module.candidates) == len(result.member.candidates) == 1
    assert result.module.selected.path == "pkg.py"
    assert result.module.selected.source_root == ""
    assert result.member.selected.name == "send"
    assert result.member.reason is ResolutionReason.RESOLVED_MEMBER_SYMBOL
    consolidated = convert_consolidated_resolution_v1(dep, inventory=nodes)
    assert (
        consolidated.candidates == ()
        and consolidated.selected.symbol_id == result.member.selected.symbol_id
    )
    shared, target, candidates, omitted, reasons = convert_projection_v1(
        record, inventory=nodes, source=source
    )
    assert shared.resolution is Resolution.RESOLVED
    assert target == consolidated.selected.symbol_id and candidates == ()
    assert shared.target_text == "from pkg import send"
    assert omitted == reasons == ()
    assert record.value.to_shared() == shared.to_shared()
    assert (
        json.loads(canonical_value_bytes(result))["member"]["candidates"][0]["name"]
        == "send"
    )


def test_native_call_binding_original_import_identity_and_empty_candidates(native):
    nodes, source, records = native
    call = records[2]
    result = convert_native_resolution_v1(call.association.dependency, inventory=nodes)
    assert result.state is Resolution.RESOLVED and result.candidate_ids == ()
    assert result.target_id == call.value.target_id
    imported = next(b for b in result.bindings if b.kind == "import")
    assert imported.name == "send" and imported.scope_symbol_id is None
    assert imported.import_identity == records[0].identity
    assert imported.location.start_line == 1
    assert result.reason == call.association.dependency.resolution.reason
    validate_resolution_layers_v1(
        call.association.dependency, call, inventory=nodes, source=source
    )
    with pytest.raises(FrozenInstanceError):
        imported.name = "changed"


def test_uncertain_multiple_candidates_and_unresolved_external_possible(native):
    nodes, source, records = native
    missing = convert_native_resolution_v1(
        records[1].association.dependency, inventory=nodes
    )
    assert missing.module.state is Resolution.UNRESOLVED
    assert missing.module.selected is None and missing.module.candidates == ()
    assert missing.module.external_possible is True
    assert missing.module.reason is ResolutionReason.MISSING_REPOSITORY_MODULE
    call = records[3]
    converted = convert_native_resolution_v1(
        call.association.dependency, inventory=nodes
    )
    assert converted.state is Resolution.UNCERTAIN and converted.target_id is None
    assert len(converted.candidate_ids) == 2
    assert (
        converted.candidate_ids == call.association.dependency.resolution.candidate_ids
    )
    shared, _, candidates, _, _ = convert_projection_v1(
        call, inventory=nodes, source=source
    )
    assert shared.candidate_ids == candidates == converted.candidate_ids
    assert records[1].value.resolution is Resolution.UNRESOLVED


def test_relative_import_contexts_are_preserved():
    nodes, source = prepare(
        [
            ("pkg/__init__.py", "def send(): pass\n"),
            ("pkg/app.py", "from . import send\nsend()"),
        ]
    )
    record = next(
        r for r in build_graph_relationships(nodes, source).records if r.association
    )
    value = convert_native_resolution_v1(record.association.dependency, inventory=nodes)
    assert value.target_module == "pkg" and value.relative_contexts == ("pkg",)
    assert value.module.selected.path == "pkg/__init__.py"


@pytest.mark.parametrize("mixed", [False, True])
def test_fileless_namespace_alternatives_preserved_without_partial_projection(mixed):
    entries = [("app.py", "import pkg"), ("two/pkg/leaf.py", "")]
    if mixed:
        entries.append(("one/pkg.py", ""))
    nodes, source = prepare(entries, roots=("one", "two"))
    (record,) = build_graph_relationships(nodes, source).records
    dep = record.association.dependency
    native = convert_native_resolution_v1(dep, inventory=nodes)
    assert native.module.state is Resolution.UNCERTAIN
    assert len(native.module.candidates) == 1 + int(mixed)
    consolidated = convert_consolidated_resolution_v1(dep, inventory=nodes)
    shared, target, candidates, omitted, reasons = convert_projection_v1(
        record, inventory=nodes, source=source
    )
    assert shared is target is None
    assert len(candidates) == int(mixed) and len(omitted) == 1
    assert omitted[0].module.source_file_id is None
    assert omitted[0].module.state is SourceState.NAMESPACE_UNSUPPORTED
    assert omitted[0] in consolidated.candidates
    assert reasons == ("fileless_targets",)


def test_candidate_to_node_collapse_retains_native_roots_and_all_alternatives():
    nodes, source = prepare(
        [
            ("src/__init__.py", ""),
            ("src/pkg/__init__.py", ""),
            ("src/pkg/app.py", "from . import child"),
            ("src/pkg/child.py", ""),
        ],
        roots=("", "src"),
    )
    (record,) = build_graph_relationships(nodes, source).records
    dep = record.association.dependency
    result = convert_native_resolution_v1(dep, inventory=nodes)
    assert result.member.state is Resolution.UNCERTAIN
    assert [v.source_root for v in result.member.candidates] == ["src", ""]
    assert [v.module_name for v in result.member.candidates] == [
        "pkg.child",
        "src.pkg.child",
    ]
    consolidated = convert_consolidated_resolution_v1(dep, inventory=nodes)
    assert len(consolidated.candidates) == 2
    shared, target, candidates, omitted, reasons = convert_projection_v1(
        record, inventory=nodes, source=source
    )
    assert shared is target is None and len(candidates) == 1
    assert omitted == () and reasons == ("distinct_targets_share_node",)


def test_rejected_skipped_candidates_and_unknown_guard_omissions():
    skipped = ContentSkip(
        PythonEntry("binary.py", "100644", "b" * 40), "binary_content"
    )
    nodes, source = prepare(
        [
            ("app.py", "import bad\nimport binary\nvalue = lambda: hidden()"),
            ("bad.py", "if :"),
        ],
        content=(skipped,),
    )
    records = [
        r for r in build_graph_relationships(nodes, source).records if r.association
    ]
    states = []
    for record in records[:2]:
        converted = convert_native_resolution_v1(
            record.association.dependency, inventory=nodes
        )
        assert converted.module.state is Resolution.UNCERTAIN
        assert converted.module.candidates[0].package_chain_complete is True
        states.append(converted.module.candidates[0].state)
        assert (
            len(
                convert_consolidated_resolution_v1(
                    record.association.dependency, inventory=nodes
                ).candidates
            )
            == 1
        )
    assert states == [SourceState.REJECTED, SourceState.SKIPPED]
    shared, target, candidates, omitted, reasons = convert_projection_v1(
        records[1], inventory=nodes, source=source
    )
    assert shared is None and omitted[0].module.reason_code == "binary_content"
    assert target is None and candidates == ()
    assert reasons == ("fileless_targets",)
    assert convert_projection_v1(records[2], inventory=nodes, source=source) == (
        None,
        None,
        (),
        (),
        ("unknown_execution_guards",),
    )
    assert records[2].context.execution_guards is None


@pytest.mark.parametrize(
    "state,selected,candidates",
    [
        (Resolution.RESOLVED, None, ()),
        (Resolution.RESOLVED, module(), ()),
        (Resolution.UNCERTAIN, module(), (module(),)),
        (Resolution.UNCERTAIN, None, ()),
        (Resolution.UNRESOLVED, None, (module(),)),
    ],
)
def test_invalid_native_import_selection_states(state, selected, candidates):
    with pytest.raises((TypeError, ValueError)):
        NativeImportDecisionV1(
            state,
            selected,
            candidates,
            ResolutionReason.AMBIGUOUS_LOCAL_CANDIDATES,
            False,
        )


def test_native_uncertain_singleton_is_valid_and_not_selected():
    candidate = module()
    value = NativeImportDecisionV1(
        Resolution.UNCERTAIN,
        None,
        (candidate,),
        ResolutionReason.AMBIGUOUS_LOCAL_CANDIDATES,
        True,
    )
    assert (
        value.selected is None
        and value.candidates == (module(),)
        and value.external_possible
    )
    assert value.candidates[0] is not candidate
    assert json.loads(canonical_value_bytes(value))["state"] == "uncertain"


@pytest.mark.parametrize("fault", ["selected", "duplicate", "external", "reason"])
def test_additional_native_import_contradictions(fault):
    candidate = module()
    kwargs = {
        "state": Resolution.RESOLVED,
        "selected": candidate,
        "candidates": (candidate,),
        "reason": ResolutionReason.RESOLVED_MODULE,
        "external_possible": False,
    }
    if fault == "selected":
        kwargs["selected"] = replace(candidate, module_name="other", path="other.py")
    elif fault == "duplicate":
        kwargs.update(
            state=Resolution.UNCERTAIN, selected=None, candidates=(candidate, candidate)
        )
    elif fault == "external":
        kwargs["external_possible"] = 1
    else:
        kwargs["reason"] = "resolved_module"
    with pytest.raises((TypeError, ValueError)):
        NativeImportDecisionV1(**kwargs)


def test_unresolved_base_cannot_select_or_supply_uncertain_member(native):
    nodes, _, records = native
    value = convert_native_resolution_v1(
        records[0].association.dependency, inventory=nodes
    )
    missing = NativeImportDecisionV1(
        Resolution.UNRESOLVED,
        None,
        (),
        ResolutionReason.MISSING_REPOSITORY_MODULE,
        True,
    )
    with pytest.raises(ValueError, match="base"):
        replace(value, module=missing)


@pytest.mark.parametrize(
    "state,target,candidates",
    [
        (Resolution.RESOLVED, None, ()),
        (Resolution.RESOLVED, "e" * 32, ("e" * 32,)),
        (Resolution.UNCERTAIN, None, ()),
        (Resolution.UNCERTAIN, None, ("e" * 32, "e" * 32)),
        (Resolution.UNRESOLVED, "e" * 32, ()),
    ],
)
def test_call_and_shared_invalid_selection_states(state, target, candidates):
    for build in (
        lambda: NativeCallResolutionV1(state, target, candidates, "reason", ()),
        lambda: SharedRelationshipValueV1(
            "f" * 32,
            RelationKind.CALLS,
            LocationV1("f" * 32, 1, 1),
            "f()",
            state,
            target,
            candidates,
            (),
        ),
    ):
        with pytest.raises((TypeError, ValueError)):
            build()


def test_consolidated_target_variant_and_state_rejections():
    for args in ((None, None), ("e" * 32, module())):
        with pytest.raises(ValueError):
            TargetAlternativeV1(*args)
    target = TargetAlternativeV1("e" * 32, None)
    with pytest.raises(ValueError):
        ConsolidatedResolutionV1(Resolution.RESOLVED, target, (target,))
    with pytest.raises(ValueError):
        BindingEvidenceV1("send", None, LocationV1("f" * 32, 1, 1), "import", None)


@pytest.mark.parametrize("state", list(Resolution))
def test_shared_relationship_fresh_reconstruction_and_mutation_isolation(state):
    condition = ExecutionConditionV1(
        "ready", BranchKind.IF_TRUE, LocationV1("f" * 32, 1, 1)
    )
    value = SharedRelationshipValueV1(
        "f" * 32,
        RelationKind.CALLS,
        LocationV1("f" * 32, 1, 1),
        "send()",
        state,
        "e" * 32 if state is Resolution.RESOLVED else None,
        ("e" * 32,) if state is Resolution.UNCERTAIN else (),
        (condition,),
    )
    first, second = value.to_shared(), value.to_shared()
    assert first == second and first is not second and first.site is not second.site
    assert first.conditions[0] is not second.conditions[0]
    first.conditions.clear()
    first.candidate_ids.clear()
    assert value.to_shared() == second
    assert SharedRelationshipValueV1.from_shared(second) == value


def test_binding_provenance_must_resolve_original_import(native):
    nodes, _, records = native
    original = records[2].association.dependency
    binding = next(b for b in original.resolution.bindings if b.kind == "import")
    imported = replace(
        binding.import_resolution,
        occurrence=replace(binding.import_resolution.occurrence, ordinal=99),
    )
    bindings = tuple(
        replace(b, import_resolution=imported) if b is binding else b
        for b in original.resolution.bindings
    )
    bad = replace(original, resolution=replace(original.resolution, bindings=bindings))
    index = nodes.associations.dependencies.dependencies.index(original)
    altered = replace(
        nodes, associations=changed_dependency(nodes.associations, index, bad)
    )
    with pytest.raises(ValueError, match="import provenance"):
        convert_native_resolution_v1(bad, inventory=altered)


@pytest.mark.parametrize(
    "fault",
    ["state", "selected", "text", "file", "revision", "association", "source_revision"],
)
def test_invalid_cross_layer_combinations_rejected(native, fault):
    nodes, source, records = native
    record = records[2]
    if fault == "state":
        record = replace(
            record, value=replace(record.value, resolution=Resolution.UNRESOLVED)
        )
    elif fault == "selected":
        record = replace(
            record,
            value=replace(
                record.value,
                target_id=next(
                    sid for sid in nodes.symbols if sid != record.value.target_id
                ),
            ),
        )
    elif fault == "text":
        record = replace(
            record, value=replace(record.value, target_text="not the call")
        )
    elif fault == "file":
        source = replace(source, files={})
    elif fault == "revision":
        nodes = replace(
            nodes, revision=nodes.revision.model_copy(update={"commit": "b" * 40})
        )
    elif fault == "association":
        record = replace(record, association=records[3].association)
    else:
        source = replace(
            source, revision=source.revision.model_copy(update={"commit": "b" * 40})
        )
    with pytest.raises((TypeError, ValueError)):
        convert_projection_v1(record, inventory=nodes, source=source)


def test_actual_historical_git_resolution_projection_and_inventory(tmp_path):
    app = "from pkg import send\r\nimport absent\nsend()\r\n"
    revision = commit_fixture(
        tmp_path,
        {
            "app.py": app,
            "pkg.py": "def send(): pass\n",
            "bad.py": "if :",
            "binary.py": b"a\x00b",
            "notes.txt": "skip",
        },
    )
    write_files(tmp_path, {"app.py": "newer_only()\n"})
    git(tmp_path, "add", "app.py")
    git(tmp_path, "commit", "-m", "newer resolution")
    write_files(tmp_path, {"pkg.py": "def dirty(): pass\n"})
    graph, p = graph_pipeline(tmp_path, revision)
    before = graph.project_shared()
    inventory = graph.inventory.node_inventory
    records = [r for r in graph.records if r.association]
    imported = convert_native_resolution_v1(
        records[0].association.dependency, inventory=inventory
    )
    assert imported.member.selected == imported.member.candidates[0]
    consolidated = convert_consolidated_resolution_v1(
        records[0].association.dependency, inventory=inventory
    )
    assert consolidated.candidates == ()
    for record in records:
        projected, _, _, _, _ = convert_projection_v1(
            record, inventory=inventory, source=p["source"]
        )
        assert projected.to_shared() == record.value.to_shared()
    status = build_inventory_status_v1(p["source"], p["parsed"])
    assert [r.source_file_id for r in status.rejected_files] == [
        revision.file_id_for("bad.py")
    ]
    assert status.content_skips[0].reason_code == "binary_content"
    assert status.discovery_skips[0].path_bytes == b"notes.txt"
    assert graph.source_texts[revision.file_id_for("app.py")] == app
    assert graph.project_shared() == before
