"""Immutable foundations and explicit configuration, without evidence extraction."""

import ast
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from src.ingestion.snapshot import BlobLimits, DiscoveryPolicy, IngestionPolicy
from src.knowledge_graph.conditions import ConditionPolicy
from src.knowledge_graph.consumer_contract import (
    SUPPORTED_PRODUCER_VERSIONS,
    ASTNodeV1,
    ByteSpanV1,
    CalleeSelectorV1,
    CallEvidenceV1,
    ConditionConfigV1,
    ConditionSyntaxV1,
    ConsolidatedResolutionV1,
    ContextEvidenceV1,
    ExecutionConditionV1,
    FileV1,
    FrozenMap,
    GraphEvidenceContentV1,
    GraphEvidenceV1,
    GuardEvidenceV1,
    IngestionConfigV1,
    InventoryStatusV1,
    LocationV1,
    MemberCandidateV1,
    ModuleCandidateV1,
    NativeCallResolutionV1,
    NativeImportDecisionV1,
    NativeImportResolutionV1,
    NodeV1,
    OccurrenceEvidenceV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    RevisionV1,
    SharedRelationshipValueV1,
    SourceFragmentV1,
    SymbolV1,
    TargetAlternativeV1,
)
from src.parsing.calls import CallTargetKind
from src.parsing.module_resolution import (
    MemberTargetKind,
    ModuleKind,
    ResolutionReason,
    SourceState,
)
from src.parsing.python_ast import SnapshotParsePolicy
from src.schemas.code import (
    BranchKind,
    CodeSymbol,
    ExecutionCondition,
    SymbolKind,
    symbol_id_for,
)
from src.schemas.graph import GraphNode, NodeKind, RelationKind, Resolution
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    validate_location,
)


def shared_values():
    revision = CommitRef(repo_id="répo/K", commit="1" * 40)
    file = SourceFile(
        file_id=revision.file_id_for("Pkg/Café.py"),
        revision=revision,
        path="Pkg/Café.py",
        line_count=7,
    )
    location = SourceLocation(file_id=file.file_id, start_line=2, end_line=4)
    symbol = CodeSymbol(
        symbol_id=symbol_id_for(location, SymbolKind.FUNCTION, "café"),
        qualified_name="café",
        kind=SymbolKind.FUNCTION,
        location=location,
    )
    node = GraphNode(node_id=symbol.symbol_id, kind=NodeKind.SYMBOL)
    condition = ExecutionCondition(
        expression="café\r\n and ready", branch=BranchKind.IF_FALSE, location=location
    )
    return list(
        zip(
            (RevisionV1, FileV1, LocationV1, SymbolV1, NodeV1, ExecutionConditionV1),
            (revision, file, location, symbol, node, condition),
        )
    )


def config():
    return ProducerConfigV1(
        versions=FrozenMap(dict(SUPPORTED_PRODUCER_VERSIONS)),
        implementation_commit="a" * 40,
        runtime=ParserRuntimeV1("cpython", (3, 11, 9), (3, 11), "CVA1"),
        ingestion=IngestionConfigV1(
            ("vendor", "generated"), 12345, 27, 2048, 11, 8192, True
        ),
        parsing=ParsingConfigV1(1234, 99, 17, 9, 8000, 777, 222),
        conditions=ConditionConfigV1(55, 13, 444, 2345),
        module_source_roots=("src", ""),
    )


@pytest.mark.parametrize("index", range(6))
def test_shared_roundtrip_is_fresh_detached_and_strict(index):
    cls, source = shared_values()[index]
    value = cls.from_shared(source)
    first, second = value.to_shared(), value.to_shared()
    assert first == second == source
    assert first is not second and first is not source
    assert all(
        not isinstance(getattr(value, f.name), type(source)) for f in fields(value)
    )
    for name in ("revision", "location"):
        if hasattr(source, name):
            assert getattr(first, name) is not getattr(second, name)
            assert getattr(first, name) is not getattr(source, name)
    with pytest.raises(FrozenInstanceError):
        setattr(value, fields(value)[0].name, None)
    # Deliberately bypass a source model's freeze to check there is no alias.
    object.__setattr__(source, fields(value)[0].name, "corrupted")
    assert value.to_shared() == second


def test_nested_value_replicas_are_detached_and_unicode_is_preserved():
    values = {cls: cls.from_shared(source) for cls, source in shared_values()}
    original = values[RevisionV1]
    file = FileV1(
        original.to_shared().file_id_for("Pkg/Café.py"), original, "Pkg/Café.py", 7
    )
    assert file.revision == original and file.revision is not original
    assert file.path == "Pkg/Café.py" and file.revision.repo_id == "répo/K"
    condition = values[ExecutionConditionV1]
    assert condition.expression == "café\r\n and ready"
    with pytest.raises(FrozenInstanceError):
        file.revision.commit = "2" * 40
    validate_location(values[LocationV1].to_shared(), file.to_shared())


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (RevisionV1, {"repo_id": " ", "commit": "1" * 40}),
        (RevisionV1, {"repo_id": "repo", "commit": "abc"}),
        (RevisionV1, {"repo_id": 1, "commit": "1" * 40}),
        (RevisionV1, {"repo_id": "\ud800", "commit": "1" * 40}),
        (LocationV1, {"file_id": "f" * 32, "start_line": True, "end_line": 2}),
        (LocationV1, {"file_id": "f" * 32, "start_line": 0, "end_line": 2}),
        (LocationV1, {"file_id": "f" * 32, "start_line": 3, "end_line": 2}),
        (LocationV1, {"file_id": "bad", "start_line": 1, "end_line": 1}),
        (NodeV1, {"node_id": "f" * 32, "kind": "symbol"}),
        (NodeV1, {"node_id": "bad", "kind": NodeKind.FILE}),
    ],
)
def test_invalid_value_fields(cls, kwargs):
    with pytest.raises((TypeError, ValueError)):
        cls(**kwargs)


@pytest.mark.parametrize(
    "index,field,bad",
    [
        (0, "repo_id", 7),
        (0, "commit", "short"),
        (1, "file_id", "0" * 32),
        (1, "path", "../x.py"),
        (1, "line_count", True),
        (1, "revision", {"repo_id": "x", "commit": "1" * 40}),
        (2, "start_line", True),
        (2, "end_line", 1),
        (3, "symbol_id", "0" * 32),
        (3, "kind", "function"),
        (4, "kind", "symbol"),
        (5, "branch", "if_false"),
        (5, "expression", " "),
        (5, "location", {}),
    ],
)
def test_shared_model_copy_bypasses_are_rejected(index, field, bad):
    cls, source = shared_values()[index]
    corrupted = source.model_copy(update={field: bad})
    with pytest.raises((TypeError, ValueError)):
        cls.from_shared(corrupted)


@pytest.mark.parametrize("index", range(6))
def test_wrong_shared_model_type_is_rejected(index):
    cls, _ = shared_values()[index]
    with pytest.raises(TypeError):
        cls.from_shared({})


def test_file_and_symbol_direct_construction_uses_existing_id_validators():
    revision = RevisionV1("r", "1" * 40)
    with pytest.raises(ValueError, match="file_id"):
        FileV1("0" * 32, revision, "x.py", 1)
    loc = LocationV1("f" * 32, 1, 1)
    with pytest.raises(ValueError, match="symbol_id"):
        SymbolV1("0" * 32, "work", SymbolKind.FUNCTION, loc)
    with pytest.raises(TypeError):
        FileV1("f" * 32, revision.to_shared(), "x.py", 1)


def test_frozen_map_owns_nested_containers_and_has_stable_order():
    source = {"é": {"items": ["first", {"value": 3}]}, "a": True}
    result = FrozenMap(source)
    source["é"]["items"].append("later")
    source["é"]["items"][1]["value"] = 999
    source.clear()
    assert tuple(result) == ("a", "é")
    assert result["é"]["items"] == ("first", FrozenMap({"value": 3}))
    assert result == FrozenMap({"é": {"items": ["first", {"value": 3}]}, "a": True})
    assert hash(result) == hash(FrozenMap(dict(reversed(list(result.items())))))
    assert len(result) == 2
    with pytest.raises(KeyError):
        result["absent"]
    with pytest.raises(TypeError):
        result["a"] = False
    with pytest.raises(FrozenInstanceError):
        result._items = ()
    with pytest.raises(TypeError):
        result["é"]["items"][1]["value"] = 5


@pytest.mark.parametrize(
    "value",
    [
        1.2,
        b"raw",
        ast.Name(id="x"),
        object(),
        {1, 2},
        CommitRef(repo_id="r", commit="1" * 40),
    ],
)
def test_map_rejects_unapproved_values(value):
    with pytest.raises(TypeError):
        FrozenMap({"key": value})


@pytest.mark.parametrize(
    "value", [[], {1: "value"}, {"\ud800": "value"}, {"ok": "\ud800"}]
)
def test_map_rejects_invalid_mappings_keys_and_strings(value):
    with pytest.raises((TypeError, ValueError)):
        FrozenMap(value)


@pytest.mark.parametrize("kind", ["list", "map"])
def test_map_rejects_cycles(kind):
    value = [] if kind == "list" else {}
    if kind == "list":
        value.append(value)
    else:
        value["self"] = value
    with pytest.raises(ValueError, match="Cyclic"):
        FrozenMap({"root": value})


def test_map_detaches_approved_nested_records():
    original = config()
    result = FrozenMap({"config": original})["config"]
    assert result == original and result is not original
    assert result.versions is not original.versions
    assert result.ingestion is not original.ingestion


def test_explicit_nondefault_policy_roundtrips_and_canonical_ordering():
    value = config()
    assert value.module_source_roots == ("", "src")
    assert value.ingestion.excluded_directories == ("generated", "vendor")
    assert value.runtime == ParserRuntimeV1("cpython", (3, 11, 9), (3, 11), "CVA1")
    for record, cls in (
        (value.ingestion, IngestionConfigV1),
        (value.parsing, ParsingConfigV1),
        (value.conditions, ConditionConfigV1),
    ):
        policy = record.to_policy()
        assert cls.from_policy(policy) == record
        assert record.to_policy() is not policy
    assert value.ingestion.to_policy() == IngestionPolicy(
        DiscoveryPolicy(frozenset({"vendor", "generated"}), 12345, 27),
        BlobLimits(2048),
        11,
        8192,
        True,
    )
    assert value.parsing.to_policy() == SnapshotParsePolicy(
        1234, 99, 17, 9, 8000, 777, 222
    )
    assert value.conditions.to_policy() == ConditionPolicy(55, 13, 444, 2345)
    assert (
        replace(value, implementation_commit="a" * 64).implementation_commit == "a" * 64
    )


@pytest.mark.parametrize(
    "field,change",
    [
        ("graph_producer", None),
        ("callee_selector", "future/2"),
        ("condition_evidence", 1),
        ("context_policy", ""),
        ("python_ast_profile", "cpython-3.12-ast/1"),
        ("chunker", "v1"),
    ],
)
def test_producer_versions_are_complete_known_and_supported(field, change):
    versions = dict(SUPPORTED_PRODUCER_VERSIONS)
    if change is None:
        versions.pop(field)
    else:
        versions[field] = change
    with pytest.raises(ValueError, match="version"):
        replace(config(), versions=versions)


def test_configuration_is_detached_from_caller_version_map():
    source = dict(SUPPORTED_PRODUCER_VERSIONS)
    original = config()
    value = replace(original, versions=source)
    source.clear()
    assert value.versions == SUPPORTED_PRODUCER_VERSIONS
    assert value.ingestion is not original.ingestion
    assert value.runtime is not original.runtime
    with pytest.raises(FrozenInstanceError):
        value.conditions.max_nodes = 4


@pytest.mark.parametrize(
    "field,bad",
    [
        ("implementation", "pypy"),
        ("version", (3, 12, 0)),
        ("version", (3, 11, True)),
        ("version", (3, 11, -1)),
        ("version", [3, 11, 9]),
        ("feature_version", (3, 10)),
        ("worker_protocol", "CVA2"),
        ("worker_protocol", b"CVA1"),
    ],
)
def test_runtime_rejects_unsupported_profiles_and_types(field, bad):
    with pytest.raises((TypeError, ValueError)):
        replace(config().runtime, **{field: bad})


@pytest.mark.parametrize(
    "field,bad",
    [
        ("implementation_commit", "abc"),
        ("implementation_commit", 123),
        ("runtime", {}),
        ("ingestion", IngestionPolicy()),
        ("parsing", SnapshotParsePolicy()),
        ("conditions", ConditionPolicy()),
        ("module_source_roots", ()),
        ("module_source_roots", ("src", "src")),
        ("module_source_roots", ("../src",)),
        ("module_source_roots", ("C:/src",)),
        ("module_source_roots", ("src\\lib",)),
        ("module_source_roots", ["src"]),
    ],
)
def test_invalid_producer_configuration(field, bad):
    with pytest.raises((TypeError, ValueError)):
        replace(config(), **{field: bad})


@pytest.mark.parametrize("part", ["ingestion", "parsing", "conditions"])
def test_policy_integer_fields_reject_booleans_and_negative_values(part):
    record = getattr(config(), part)
    for field in fields(record):
        if type(getattr(record, field.name)) is int:
            for bad in (True, -1, "3"):
                with pytest.raises((TypeError, ValueError)):
                    replace(record, **{field.name: bad})


@pytest.mark.parametrize(
    "field,bad",
    [
        ("excluded_directories", ("vendor", "vendor")),
        ("excluded_directories", ("bad/path",)),
        ("excluded_directories", ("..",)),
        ("excluded_directories", ["vendor"]),
        ("skip_unsupported", 1),
        ("discovery_max_entries", 0),
        ("discovery_max_output_bytes", 0),
    ],
)
def test_ingestion_policy_specific_constraints(field, bad):
    with pytest.raises((TypeError, ValueError)):
        replace(config().ingestion, **{field: bad})


@pytest.mark.parametrize("part", ["parsing", "conditions"])
@pytest.mark.parametrize("field", ["max_nodes", "max_depth"])
def test_positive_traversal_limits(part, field):
    with pytest.raises(ValueError):
        replace(getattr(config(), part), **{field: 0})


def test_zero_and_arbitrary_precision_policy_limits_are_not_invented_restrictions():
    assert (
        IngestionConfigV1((), 1, 1, 0, 0, 0, False).to_policy().blob_limits.max_bytes
        == 0
    )
    assert ParsingConfigV1(0, 1, 1, 0, 0, 0, 0).to_policy().max_files == 0
    assert ConditionConfigV1(1, 1, 0, 0).to_policy().max_guard_entries == 0
    huge = 2**100
    assert replace(config().ingestion, max_source_bytes=huge).max_source_bytes == huge


@pytest.mark.parametrize(
    "cls",
    [
        ProducerConfigV1,
        ParserRuntimeV1,
        IngestionConfigV1,
        ParsingConfigV1,
        ConditionConfigV1,
    ],
)
def test_no_configuration_defaults(cls):
    with pytest.raises(TypeError):
        cls()


@pytest.mark.parametrize("cls", [IngestionConfigV1, ParsingConfigV1, ConditionConfigV1])
def test_policy_conversion_does_not_accept_arbitrary_objects(cls):
    with pytest.raises(TypeError):
        cls.from_policy({})


def aggregate_content():
    """Independent small value fixture; no producer, Git or analyzed code execution."""
    revision = RevisionV1("synthetic", "1" * 40)
    fid = revision.to_shared().file_id_for("app.py")
    symbol = SymbolV1.from_shared(
        CodeSymbol(
            symbol_id=symbol_id_for(
                SourceLocation(file_id=fid, start_line=1, end_line=1),
                SymbolKind.FUNCTION,
                "send",
            ),
            qualified_name="send",
            kind=SymbolKind.FUNCTION,
            location=SourceLocation(file_id=fid, start_line=1, end_line=1),
        )
    )
    sid = symbol.symbol_id
    module = ModuleCandidateV1(
        "app", ModuleKind.MODULE, "", "app.py", fid, SourceState.PARSED, None, True
    )
    decision = NativeImportDecisionV1(
        Resolution.RESOLVED, module, (module,), ResolutionReason.RESOLVED_MODULE, False
    )
    records = []
    for kind, line, text, node_kind in (
        (RelationKind.DEFINES, 1, "send", "FunctionDef"),
        (RelationKind.IMPORTS, 2, "import app", "Import"),
        (RelationKind.CALLS, 3, "send()", "Call"),
    ):
        identity = kind, fid, sid if kind is RelationKind.DEFINES else 0
        site = LocationV1(fid, line, line)
        span = ByteSpanV1(
            fid, line, 0, line, 16 if kind is RelationKind.DEFINES else len(text)
        )
        context = ContextEvidenceV1(
            line, node_kind, span, None, None, None, "module", (), (), (), ()
        )
        call = None
        if kind is RelationKind.CALLS:
            selector = CalleeSelectorV1(
                "python311-callee-ast/1",
                "send",
                CallTargetKind.NAME,
                ("send",),
                "Name",
                ASTNodeV1(
                    "Name",
                    FrozenMap(
                        {
                            "id": {"str": "73656e64"},
                            "ctx": ASTNodeV1("Load", FrozenMap({})),
                        }
                    ),
                ),
            )
            call = CallEvidenceV1(
                identity,
                SourceFragmentV1(span, text),
                SourceFragmentV1(ByteSpanV1(fid, 3, 0, 3, 4), "send"),
                selector,
            )
        target = fid if kind is RelationKind.IMPORTS else sid
        native = (
            None
            if kind is RelationKind.DEFINES
            else (
                NativeImportResolutionV1("app", decision, None, ())
                if kind is RelationKind.IMPORTS
                else NativeCallResolutionV1(
                    Resolution.RESOLVED, sid, (), "direct_definition", ()
                )
            )
        )
        consolidated = (
            None
            if kind is RelationKind.DEFINES
            else ConsolidatedResolutionV1(
                Resolution.RESOLVED,
                TargetAlternativeV1(None, module)
                if kind is RelationKind.IMPORTS
                else TargetAlternativeV1(sid, None),
                (),
            )
        )
        records.append(
            OccurrenceEvidenceV1(
                identity,
                fid,
                site,
                text,
                sid if kind is RelationKind.DEFINES else None,
                call,
                context,
                native,
                consolidated,
                SharedRelationshipValueV1(
                    fid, kind, site, text, Resolution.RESOLVED, target, (), ()
                ),
                target,
                (),
                (),
                (),
            )
        )
    return GraphEvidenceContentV1(
        "codeveridra.graph-evidence/1",
        revision,
        config(),
        (FileV1(fid, revision, "app.py", 3),),
        FrozenMap({fid: "def send(): pass\r\nimport app\nsend()\r"}),
        (symbol,),
        (NodeV1(fid, NodeKind.FILE), NodeV1(sid, NodeKind.SYMBOL)),
        InventoryStatusV1((fid,), (), (), ()),
        (),
        tuple(records),
        tuple(r.identity for r in records),
        (),
        False,
    )


@pytest.fixture(scope="module")
def aggregate():
    return aggregate_content()


def test_complete_records_preserve_all_three_native_identity_kinds(aggregate):
    definition, imported, call = aggregate.records
    assert definition.identity == (
        RelationKind.DEFINES,
        aggregate.files[0].file_id,
        aggregate.symbols[0].symbol_id,
    )
    assert imported.identity == (RelationKind.IMPORTS, aggregate.files[0].file_id, 0)
    assert call.identity == (RelationKind.CALLS, aggregate.files[0].file_id, 0)
    assert definition.native_resolution is definition.call is None
    assert imported.native_resolution.module.candidates == (
        imported.native_resolution.module.selected,
    )
    assert imported.consolidated_resolution.candidates == ()
    assert call.call.source.text == "send()" and call.call.selector.text == "send"


@pytest.mark.parametrize("state", list(Resolution))
def test_complete_call_resolution_states(aggregate, state):
    original = aggregate.records[2]
    target = original.representable_target_id if state is Resolution.RESOLVED else None
    candidates = ("e" * 32, "d" * 32) if state is Resolution.UNCERTAIN else ()
    value = replace(
        original,
        native_resolution=NativeCallResolutionV1(
            state, target, candidates, "direct_definition", ()
        ),
        consolidated_resolution=ConsolidatedResolutionV1(
            state,
            TargetAlternativeV1(target, None) if target else None,
            tuple(TargetAlternativeV1(c, None) for c in candidates),
        ),
        shared_value=replace(
            original.shared_value,
            resolution=state,
            target_id=target,
            candidate_ids=candidates,
        ),
        representable_target_id=target,
        representable_candidate_ids=candidates,
    )
    assert value.native_resolution.state is state
    assert value.representable_candidate_ids == candidates


def omitted_import(original, *, collapse=False):
    fid = original.site.file_id
    if collapse:
        module = original.native_resolution.module.selected
        modules = (module, replace(module, module_name="alias"))
        reason = ResolutionReason.AMBIGUOUS_LOCAL_CANDIDATES
    else:
        modules = (
            ModuleCandidateV1(
                "app",
                ModuleKind.NAMESPACE_PACKAGE,
                "",
                "app",
                None,
                SourceState.NAMESPACE_UNSUPPORTED,
                "namespace_package_unsupported",
                False,
            ),
        )
        reason = ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED
    decision = NativeImportDecisionV1(Resolution.UNCERTAIN, None, modules, reason, True)
    targets = tuple(TargetAlternativeV1(None, module) for module in modules)
    return replace(
        original,
        native_resolution=NativeImportResolutionV1("app", decision, None, ()),
        consolidated_resolution=ConsolidatedResolutionV1(
            Resolution.UNCERTAIN, None, targets
        ),
        shared_value=None,
        representable_target_id=None,
        representable_candidate_ids=(fid,) if collapse else (),
        unrepresented_targets=() if collapse else targets,
        nonrepresentable_reasons=("distinct_targets_share_node",)
        if collapse
        else ("fileless_targets",),
    )


@pytest.mark.parametrize("collapse", [False, True])
def test_omitted_import_keeps_fileless_or_collapsing_alternatives(aggregate, collapse):
    value = omitted_import(aggregate.records[1], collapse=collapse)
    assert value.shared_value is None
    assert len(value.native_resolution.module.candidates) == (2 if collapse else 1)
    assert value.native_resolution.module.external_possible is True
    assert value.unrepresented_targets == (
        () if collapse else value.consolidated_resolution.candidates
    )
    with pytest.raises(ValueError):
        replace(value, nonrepresentable_reasons=())
    with pytest.raises(ValueError):
        replace(value, shared_value=aggregate.records[1].shared_value)


def unknown_call(original):
    return replace(
        original,
        context=replace(
            original.context,
            execution_context="unsupported_anonymous_scope",
            execution_guards=None,
            producer_limitations=("anonymous_scope",),
            verification_limitations=("anonymous_scope",),
        ),
        shared_value=None,
        nonrepresentable_reasons=("unknown_execution_guards",),
    )


def test_unknown_execution_guards_remain_none_and_partition_as_omitted(aggregate):
    call = unknown_call(aggregate.records[2])
    value = replace(
        aggregate,
        records=(*aggregate.records[:2], call),
        projected_identities=aggregate.projected_identities[:2],
        omitted_identities=(call.identity,),
    )
    assert value.records[2].context.execution_guards is None
    assert value.records[0].context.execution_guards == ()
    assert value.control_flow_complete is False
    with pytest.raises(ValueError):
        replace(call, context=aggregate.records[2].context)


@pytest.mark.parametrize(
    "index,changes",
    [
        (0, {"definition_symbol_id": None}),
        (0, {"definition_symbol_id": "e" * 32}),
        (0, {"native_resolution": "call"}),
        (0, {"source_owner_id": "e" * 32}),
        (1, {"definition_symbol_id": "e" * 32}),
        (1, {"native_resolution": None}),
        (1, {"consolidated_resolution": None}),
        (2, {"call": None}),
        (2, {"native_target_text": "send"}),
        (2, {"representable_target_id": None}),
        (2, {"representable_target_id": True}),
        (2, {"representable_candidate_ids": []}),
        (2, {"shared_value": None}),
        (2, {"nonrepresentable_reasons": ("unknown",)}),
    ],
)
def test_invalid_local_occurrence_combinations(aggregate, index, changes):
    with pytest.raises((TypeError, ValueError)):
        replace(aggregate.records[index], **changes)


@pytest.mark.parametrize(
    "fault",
    [
        "call_on_import",
        "call_on_definition",
        "resolution_on_definition",
        "native_kind",
        "native_selection",
        "native_state",
        "import_selection",
        "call_identity",
        "context",
        "site",
        "owner",
        "shared_text",
        "shared_kind",
        "shared_target",
        "shared_conditions",
    ],
)
def test_cross_piece_occurrence_contradictions(aggregate, fault):
    definition, imported, call = aggregate.records
    original, changes = call, {}
    if fault in {"call_on_import", "call_on_definition"}:
        original = imported if fault == "call_on_import" else definition
        changes = {"call": call.call}
    elif fault == "resolution_on_definition":
        original, changes = (
            definition,
            {"consolidated_resolution": call.consolidated_resolution},
        )
    elif fault == "native_kind":
        changes = {"native_resolution": imported.native_resolution}
    elif fault == "native_selection":
        changes = {
            "native_resolution": replace(call.native_resolution, target_id="e" * 32)
        }
    elif fault == "native_state":
        changes = {
            "native_resolution": NativeCallResolutionV1(
                Resolution.UNRESOLVED, None, (), "unknown", ()
            )
        }
    elif fault == "import_selection":
        original, changes = (
            imported,
            {"consolidated_resolution": call.consolidated_resolution},
        )
    elif fault == "call_identity":
        changes = {
            "call": replace(
                call.call, identity=(RelationKind.CALLS, call.site.file_id, 9)
            )
        }
    elif fault == "context":
        changes = {"context": imported.context}
    elif fault == "site":
        changes = {"site": definition.site}
    elif fault == "owner":
        changes = {"source_owner_id": aggregate.symbols[0].symbol_id}
    else:
        field = fault.removeprefix("shared_")
        altered = {
            "text": {"target_text": "different"},
            "kind": {"kind": RelationKind.IMPORTS},
            "target": {"target_id": "e" * 32},
            "conditions": {
                "conditions": (
                    ExecutionConditionV1("ready", BranchKind.IF_TRUE, call.site),
                )
            },
        }[field]
        changes = {"shared_value": replace(call.shared_value, **altered)}
    with pytest.raises((TypeError, ValueError)):
        replace(original, **changes)


def test_same_line_occurrences_are_not_deduplicated_by_span_or_selector(aggregate):
    call = aggregate.records[2]
    identity = RelationKind.CALLS, call.site.file_id, 1
    second = replace(
        call, identity=identity, call=replace(call.call, identity=identity)
    )
    value = replace(
        aggregate,
        records=(*aggregate.records, second),
        projected_identities=(*aggregate.projected_identities, identity),
    )
    assert value.records[-1].call.selector == value.records[-2].call.selector
    assert value.records[-1].site == value.records[-2].site
    assert value.records[-1].identity != value.records[-2].identity
    # Structural acceptance does not authenticate these claimed coordinates.


@pytest.mark.parametrize(
    "field",
    [
        "files",
        "symbols",
        "nodes",
        "conditions",
        "records",
        "projected_identities",
        "omitted_identities",
    ],
)
def test_aggregate_sequences_require_immutable_tuple_boundaries(aggregate, field):
    with pytest.raises(TypeError):
        replace(aggregate, **{field: list(getattr(aggregate, field))})


@pytest.mark.parametrize(
    "fault",
    [
        "file_duplicate",
        "symbol_duplicate",
        "node_duplicate",
        "record_duplicate",
        "projected_duplicate",
        "omitted_duplicate",
        "missing_projection",
        "unknown_projection",
        "unknown_omission",
        "overlap",
        "wrong_partition",
        "out_of_order",
        "record_order",
        "node_order",
        "revision",
        "texts",
        "inventory",
        "config",
        "contract",
        "control_flow",
        "control_flow_int",
    ],
)
def test_content_accounting_and_versions_rejected(aggregate, fault):
    fid = aggregate.files[0].file_id
    changes = {
        "file_duplicate": {"files": aggregate.files * 2},
        "symbol_duplicate": {"symbols": aggregate.symbols * 2},
        "node_duplicate": {"nodes": aggregate.nodes * 2},
        "record_duplicate": {"records": (*aggregate.records, aggregate.records[2])},
        "projected_duplicate": {
            "projected_identities": aggregate.projected_identities * 2
        },
        "omitted_duplicate": {
            "omitted_identities": (aggregate.records[0].identity,) * 2
        },
        "missing_projection": {
            "projected_identities": aggregate.projected_identities[:-1]
        },
        "unknown_projection": {
            "projected_identities": (
                *aggregate.projected_identities,
                (RelationKind.CALLS, fid, 99),
            )
        },
        "unknown_omission": {"omitted_identities": ((RelationKind.CALLS, fid, 99),)},
        "overlap": {"omitted_identities": aggregate.projected_identities[:1]},
        "wrong_partition": {
            "projected_identities": (),
            "omitted_identities": aggregate.projected_identities,
        },
        "out_of_order": {"projected_identities": aggregate.projected_identities[::-1]},
        "record_order": {"records": aggregate.records[::-1]},
        "node_order": {"nodes": aggregate.nodes[::-1]},
        "revision": {"revision": RevisionV1("synthetic", "2" * 40)},
        "texts": {"source_texts": FrozenMap({})},
        "inventory": {"inventory": InventoryStatusV1((), (), (), ())},
        "config": {"producer_config": None},
        "contract": {"contract": "codeveridra.graph-evidence/2"},
        "control_flow": {"control_flow_complete": True},
        "control_flow_int": {"control_flow_complete": 0},
    }[fault]
    with pytest.raises((TypeError, ValueError)):
        replace(aggregate, **changes)


def test_aggregate_deep_detachment_source_text_and_no_mutable_models(aggregate):
    mapping = dict(aggregate.source_texts)
    value = replace(aggregate, source_texts=mapping)
    fid = aggregate.files[0].file_id
    mapping[fid] = "changed"
    assert value.source_texts[fid] == "def send(): pass\r\nimport app\nsend()\r"
    assert value.records[2] is not aggregate.records[2]
    assert value.records[2].call is not aggregate.records[2].call
    assert value.producer_config is not aggregate.producer_config
    assert value.files[0] is not aggregate.files[0]
    assert value.records[2].context.execution_guards == ()
    envelope = GraphEvidenceV1(value, "codeveridra.graph-evidence.sha256/1", "0" * 64)
    assert envelope.content == value and envelope.content is not value

    def inspect(item):
        from pydantic import BaseModel

        assert not isinstance(item, (ast.AST, BaseModel, dict, list, set))
        if isinstance(item, FrozenMap):
            for nested in item.values():
                inspect(nested)
        elif isinstance(item, tuple):
            for nested in item:
                inspect(nested)
        elif hasattr(type(item), "__dataclass_fields__"):
            for field in fields(item):
                inspect(getattr(item, field.name))

    inspect(envelope)
    with pytest.raises(FrozenInstanceError):
        value.records = ()
    with pytest.raises(TypeError):
        value.source_texts[fid] = "mutated"


@pytest.mark.parametrize(
    "policy,digest",
    [
        ("unknown/1", "a" * 64),
        ("codeveridra.graph-evidence.sha256/2", "a" * 64),
        ("codeveridra.graph-evidence.sha256/1", "A" * 64),
        ("codeveridra.graph-evidence.sha256/1", "g" * 64),
        ("codeveridra.graph-evidence.sha256/1", "a" * 63),
        ("codeveridra.graph-evidence.sha256/1", b"a" * 64),
    ],
)
def test_envelope_policy_and_digest_shape(aggregate, policy, digest):
    with pytest.raises((TypeError, ValueError)):
        GraphEvidenceV1(aggregate, policy, digest)


@pytest.mark.parametrize(
    "cls", [OccurrenceEvidenceV1, GraphEvidenceContentV1, GraphEvidenceV1]
)
def test_aggregate_records_have_no_implicit_required_defaults(cls):
    with pytest.raises(TypeError):
        cls()


def test_shape_only_envelope_does_not_claim_fingerprint_or_semantic_validation(
    aggregate,
):
    from src.knowledge_graph.consumer_serialization import canonical_value_bytes

    envelope = GraphEvidenceV1(
        aggregate, "codeveridra.graph-evidence.sha256/1", "0" * 64
    )
    assert envelope.fingerprint == "0" * 64  # Deliberately not computed from content.
    for value in (aggregate, envelope):
        assert type(canonical_value_bytes(value)) is bytes
    from src.knowledge_graph.consumer_serialization import canonical_graph_evidence_v1

    with pytest.raises(ValueError, match="fingerprint/content mismatch"):
        canonical_graph_evidence_v1(envelope)


def test_guard_order_and_definition_time_vs_body_ownership(aggregate):
    call = aggregate.records[2]
    fid, sid = call.site.file_id, aggregate.symbols[0].symbol_id
    guard = GuardEvidenceV1((fid, 0), BranchKind.IF_FALSE, None)
    condition = ExecutionConditionV1(
        "ready", BranchKind.IF_FALSE, LocationV1(fid, 2, 2)
    )
    guarded = replace(
        call,
        context=replace(
            call.context, lexical_guards=(guard,), execution_guards=(guard,)
        ),
        shared_value=replace(call.shared_value, conditions=(condition,)),
    )
    assert guarded.context.execution_guards[0].branch is BranchKind.IF_FALSE
    with pytest.raises(ValueError):
        replace(
            guarded,
            shared_value=replace(
                guarded.shared_value,
                conditions=(replace(condition, branch=BranchKind.IF_TRUE),),
            ),
        )
    definition_time = replace(
        call,
        context=replace(
            call.context, lexical_owner_id=sid, definition_field="decorator_list"
        ),
    )
    assert definition_time.source_owner_id == fid
    body = replace(
        call,
        source_owner_id=sid,
        context=replace(
            call.context,
            lexical_owner_id=sid,
            body_owner_id=sid,
            execution_context="function_body",
        ),
        shared_value=replace(call.shared_value, source_id=sid),
    )
    assert body.source_owner_id == sid and body.context.execution_guards == ()


@pytest.mark.parametrize("symbol", [False, True])
def test_from_import_member_composition_retains_native_singleton(aggregate, symbol):
    original = aggregate.records[1]
    module = original.native_resolution.module.selected
    sid = aggregate.symbols[0].symbol_id if symbol else None
    member = MemberCandidateV1(
        "send" if symbol else "app",
        MemberTargetKind.SYMBOL if symbol else MemberTargetKind.MODULE,
        "app",
        "",
        "app.py",
        module.source_file_id,
        sid,
        SourceState.PARSED,
    )
    decision = NativeImportDecisionV1(
        Resolution.RESOLVED,
        member,
        (member,),
        ResolutionReason.RESOLVED_MEMBER_SYMBOL
        if symbol
        else ResolutionReason.RESOLVED_MEMBER_SUBMODULE,
        False,
    )
    text = "from app import send" if symbol else "from app import app"
    target = (
        TargetAlternativeV1(sid, None) if symbol else TargetAlternativeV1(None, module)
    )
    target_id = sid or module.source_file_id
    value = replace(
        original,
        native_target_text=text,
        context=replace(
            original.context,
            node_kind="ImportFrom",
            source_span=ByteSpanV1(original.site.file_id, 2, 0, 2, len(text)),
        ),
        native_resolution=replace(original.native_resolution, member=decision),
        consolidated_resolution=ConsolidatedResolutionV1(
            Resolution.RESOLVED, target, ()
        ),
        shared_value=replace(
            original.shared_value, target_text=text, target_id=target_id
        ),
        representable_target_id=target_id,
    )
    assert value.native_resolution.member.candidates == (member,)
    with pytest.raises(ValueError):
        replace(
            value,
            consolidated_resolution=ConsolidatedResolutionV1(
                Resolution.RESOLVED, TargetAlternativeV1("e" * 32, None), ()
            ),
        )


def test_empty_content_and_unknown_files_are_structural_cases(aggregate):
    value = replace(
        aggregate,
        files=(),
        source_texts={},
        symbols=(),
        nodes=(),
        inventory=InventoryStatusV1((), (), (), ()),
        records=(),
        projected_identities=(),
    )
    assert value.files == value.records == () and not value.control_flow_complete
    with pytest.raises(ValueError, match="successful file"):
        replace(
            aggregate,
            files=(),
            source_texts={},
            inventory=InventoryStatusV1((), (), (), ()),
        )


def test_condition_identity_uniqueness_and_native_order(aggregate):
    fid = aggregate.files[0].file_id
    first = ConditionSyntaxV1(
        (fid, 0),
        1,
        SourceFragmentV1(ByteSpanV1(fid, 1, 3, 1, 8), "ready"),
        "if",
        SourceFragmentV1(ByteSpanV1(fid, 1, 0, 1, 9), "if ready:"),
    )
    second = replace(first, identity=(fid, 1), node_ordinal=2)
    assert replace(aggregate, conditions=(first, second)).conditions == (first, second)
    for conditions in ((first, first), (second, first)):
        with pytest.raises(ValueError):
            replace(aggregate, conditions=conditions)


def test_multiple_file_order_is_checked_without_normalizing_paths(aggregate):
    revision = aggregate.revision
    other = FileV1(revision.to_shared().file_id_for("z.py"), revision, "z.py", 0)
    value = replace(
        aggregate,
        files=(*aggregate.files, other),
        source_texts={**dict(aggregate.source_texts), other.file_id: ""},
        nodes=(
            aggregate.nodes[0],
            NodeV1(other.file_id, NodeKind.FILE),
            aggregate.nodes[1],
        ),
        inventory=InventoryStatusV1(
            (*aggregate.inventory.successful_file_ids, other.file_id), (), (), ()
        ),
    )
    assert value.files[1].path == "z.py"
    with pytest.raises(ValueError, match="path order"):
        replace(value, files=value.files[::-1])
