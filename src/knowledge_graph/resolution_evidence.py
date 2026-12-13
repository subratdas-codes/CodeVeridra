"""Preserve three distinct resolution layers from trusted direct S4/S5 records.

No resolver execution, graph-wide occurrence assembly or external semantic replay.
Local cross-layer checks reuse native S5 projection rules, including omissions.
"""

from src.ingestion.snapshot import IngestionResult
from src.knowledge_graph.consumer_contract import (
    BindingEvidenceV1,
    ConsolidatedResolutionV1,
    ExecutionConditionV1,
    FileV1,
    LocationV1,
    MemberCandidateV1,
    ModuleCandidateV1,
    NativeCallResolutionV1,
    NativeImportDecisionV1,
    NativeImportResolutionV1,
    NodeV1,
    RevisionV1,
    SharedRelationshipValueV1,
    SymbolV1,
    TargetAlternativeV1,
)
from src.knowledge_graph.nodes import GraphNodeInventory
from src.knowledge_graph.relationships import (
    NonrepresentableRelationship,
    RepresentedRelationship,
    _dependency_targets,
    _guards,
    _node_id,
    _record,
    _Source,
)
from src.parsing.call_resolution import CallResolution
from src.parsing.dependency_resolution import (
    DependencyCategory,
    DependencyRecord,
    DependencyTarget,
    _call_record,
    _evidence,
)
from src.parsing.module_resolution import (
    ImportResolution,
    MemberCandidate,
    ModuleCandidate,
    ResolutionDecision,
    SourceState,
)
from src.schemas.graph import RelationKind, Resolution, validate_node
from src.schemas.repository import validate_location


class _Scope:
    def __init__(self, inventory):
        if type(inventory) is not GraphNodeInventory:
            raise TypeError("Expected original S5 node inventory")
        self.inventory = inventory
        self.revision = RevisionV1.from_shared(inventory.revision)
        for fid, file in inventory.files.items():
            checked = FileV1.from_shared(file)
            if checked.file_id != fid or checked.revision != self.revision:
                raise ValueError("Misindexed/cross-revision source file")
        for sid, symbol in inventory.symbols.items():
            checked = SymbolV1.from_shared(symbol)
            if (
                checked.symbol_id != sid
                or checked.location.file_id not in inventory.files
            ):
                raise ValueError("Unknown/misindexed source symbol")
            validate_location(
                checked.location.to_shared(), inventory.files[checked.location.file_id]
            )
        self.dependencies, self.imports, self.associations = {}, {}, {}
        for dep in inventory.associations.dependencies.dependencies:
            if type(dep) is not DependencyRecord:
                raise TypeError("Expected native dependency record")
            key = dep.occurrence_identity
            if key in self.dependencies:
                raise ValueError("Duplicate dependency identity in producer scope")
            self.dependencies[key] = dep
            if dep.category is DependencyCategory.IMPORT:
                if type(dep.resolution) is not ImportResolution:
                    raise TypeError("Expected original import resolution")
                self.imports[
                    (dep.location.file_id, dep.resolution.occurrence.ordinal)
                ] = dep.resolution
        for association in inventory.associations.associations:
            key = association.occurrence_identity
            if key in self.associations:
                raise ValueError("Duplicate native association")
            self.associations[key] = association

    def dependency(self, record):
        if (
            type(record) is not DependencyRecord
            or self.dependencies.get(record.occurrence_identity) != record
        ):
            raise ValueError(
                "Dependency is absent/contradictory in original producer scope"
            )
        file = FileV1.from_shared(record.source_file)
        if (
            file.revision != self.revision
            or self.inventory.files.get(file.file_id) != record.source_file
            or record.source_file not in self.inventory.successful_files
        ):
            raise ValueError("Dependency source is not a pinned successful file")
        LocationV1.from_shared(record.location)
        validate_location(record.location, record.source_file)
        record.resolution.occurrence.__post_init__()
        association = self.associations.get(record.occurrence_identity)
        if association is None or association.dependency != record:
            raise ValueError("Missing/contradictory native dependency association")
        _dependency_targets(record, association.context)
        return association

    def module(self, value):
        if type(value) is not ModuleCandidate:
            raise TypeError("Expected original module candidate")
        fid = None
        if value.source_file is not None:
            file = FileV1.from_shared(value.source_file)
            fid = file.file_id
            if (
                file.revision != self.revision
                or self.inventory.files.get(fid) != value.source_file
                or file.path != value.path
            ):
                raise ValueError("Unknown/cross-revision module source")
            expected = (
                self.inventory.successful_files
                if value.state is SourceState.PARSED
                else tuple(r.source_file for r in self.inventory.rejected_files)
            )
            if value.source_file not in expected:
                raise ValueError("Module source state contradicts processing inventory")
        elif value.state is SourceState.SKIPPED:
            skips = {s.entry.path: s.reason_code for s in self.inventory.content_skips}
            for skip in self.inventory.discovery_skips:
                try:
                    skips[skip.path_bytes.decode("utf-8")] = skip.reason
                except UnicodeDecodeError:
                    continue
            if skips.get(value.path) != value.reason_code:
                raise ValueError(
                    "Skipped module source/reason is absent from inventory"
                )
        return ModuleCandidateV1(
            value.module_name,
            value.kind,
            value.source_root,
            value.path,
            fid,
            value.state,
            value.reason_code,
            value.package_chain_complete,
        )

    def member(self, value):
        if type(value) is not MemberCandidate:
            raise TypeError("Expected original member candidate")
        fid = None
        if value.source_file is not None:
            file = FileV1.from_shared(value.source_file)
            fid = file.file_id
            if (
                file.revision != self.revision
                or self.inventory.files.get(fid) != value.source_file
                or file.path != value.path
            ):
                raise ValueError("Unknown/cross-revision imported member source")
        if value.symbol_id is not None:
            symbol = self.inventory.symbols.get(value.symbol_id)
            if symbol is None or symbol.location.file_id != fid:
                raise ValueError("Imported member symbol absent from its source file")
        return MemberCandidateV1(
            value.name,
            value.kind,
            value.module_name,
            value.source_root,
            value.path,
            fid,
            value.symbol_id,
            value.state,
        )

    def decision(self, value, convert):
        if type(value) is not ResolutionDecision:
            raise TypeError("Expected native ResolutionDecision")
        value.__post_init__()
        return NativeImportDecisionV1(
            value.state,
            convert(value.selected) if value.selected is not None else None,
            tuple(convert(c) for c in value.candidates),
            value.reason,
            value.external_possible,
        )

    def native(self, record):
        self.dependency(record)
        value = record.resolution
        if record.category is DependencyCategory.IMPORT:
            return NativeImportResolutionV1(
                value.target_module,
                self.decision(value.module, self.module),
                self.decision(value.member, self.member)
                if value.member is not None
                else None,
                value.relative_contexts,
            )
        if (
            record.category is not DependencyCategory.CALL
            or type(value) is not CallResolution
        ):
            raise TypeError("Dependency category/native resolution type mismatch")
        checked = _call_record(
            value,
            record.source_file,
            self.inventory.files,
            self.inventory,
            self.imports,
        )
        if checked != record:
            raise ValueError("Native call and consolidated decisions disagree")
        bindings = []
        for binding in value.bindings:
            _evidence(binding, self.inventory.files, self.inventory, self.imports)
            imported = binding.import_resolution
            identity = (
                None
                if imported is None
                else (
                    RelationKind.IMPORTS,
                    imported.occurrence.location.file_id,
                    imported.occurrence.ordinal,
                )
            )
            bindings.append(
                BindingEvidenceV1(
                    binding.name,
                    binding.scope_symbol_id,
                    LocationV1.from_shared(binding.location),
                    binding.kind,
                    identity,
                )
            )
        return NativeCallResolutionV1(
            value.state,
            value.target_id,
            value.candidate_ids,
            value.reason,
            tuple(bindings),
        )

    def target(self, value):
        if type(value) is not DependencyTarget:
            raise TypeError("Expected original consolidated target")
        value.__post_init__()
        if value.symbol_id is not None:
            if value.symbol_id not in self.inventory.symbols:
                raise ValueError("Consolidated symbol target is absent")
            return TargetAlternativeV1(value.symbol_id, None)
        return TargetAlternativeV1(None, self.module(value.module))

    def consolidated(self, record):
        self.dependency(record)
        result = ConsolidatedResolutionV1(
            record.state,
            self.target(record.selected) if record.selected is not None else None,
            tuple(self.target(c) for c in record.candidates),
        )
        if (
            result.selected is not None
            and result.selected.module is not None
            and (
                result.selected.module.state is not SourceState.PARSED
                or not result.selected.module.package_chain_complete
            )
        ):
            raise ValueError("Selected module lacks parsed supported package context")
        return result


def convert_native_resolution_v1(
    record: DependencyRecord, *, inventory: GraphNodeInventory
):
    """Retain native import singleton semantics and original call binding refs."""
    return _Scope(inventory).native(record)


def convert_consolidated_resolution_v1(
    record: DependencyRecord, *, inventory: GraphNodeInventory
) -> ConsolidatedResolutionV1:
    return _Scope(inventory).consolidated(record)


def validate_resolution_layers_v1(
    record: DependencyRecord,
    relationship: RepresentedRelationship | NonrepresentableRelationship,
    *,
    inventory: GraphNodeInventory,
    source: IngestionResult,
) -> None:
    """Check one local handoff without resolver execution or graph-wide assembly."""
    if type(relationship) not in (
        RepresentedRelationship,
        NonrepresentableRelationship,
    ):
        raise TypeError("Expected native represented/nonrepresentable relationship")
    scope = _Scope(inventory)
    association = scope.dependency(record)
    scope.native(record)
    scope.consolidated(record)
    if relationship.association != association or relationship.definition is not None:
        raise ValueError(
            "Relationship does not retain the original dependency association"
        )
    for key, node in inventory.nodes.items():
        NodeV1.from_shared(node)
        if key != node.node_id:
            raise ValueError("Misindexed endpoint node")
        validate_node(node, files=inventory.files, symbols=inventory.symbols)
    pinned = _Source(source, inventory)
    guards = _guards(inventory, pinned)
    context = association.context
    targets = _dependency_targets(record, context)
    kind = (
        RelationKind.CALLS
        if record.category is DependencyCategory.CALL
        else RelationKind.IMPORTS
    )
    represented, fileless = [], []
    for target in targets:
        node_id = _node_id(target, inventory, kind)
        if node_id is None:
            fileless.append(target)
        else:
            represented.append(node_id)
    unique = tuple(dict.fromkeys(represented))
    selected = unique[0] if record.state is Resolution.RESOLVED and unique else None
    candidates = unique if record.state is Resolution.UNCERTAIN else ()
    text = pinned.fragment(context.location, context.start_column, context.end_column)
    expected = _record(
        inventory,
        guards,
        (kind, record.source_file.file_id, record.resolution.occurrence.ordinal),
        kind,
        association.source_owner_id,
        text,
        context,
        record.state,
        selected,
        candidates,
        tuple(fileless),
        association=association,
        collapsed=len(unique) != len(represented),
    )
    if type(relationship) is not type(expected) or relationship != expected:
        raise ValueError("Native/consolidated/projected layers or omissions disagree")
    if type(relationship) is RepresentedRelationship:
        _shared_value(relationship)


def _shared_value(relationship):
    value = relationship.value
    if type(value.conditions) is not tuple:
        raise TypeError("Expected native immutable condition tuple")
    return SharedRelationshipValueV1(
        value.source_id,
        value.kind,
        LocationV1.from_shared(value.site),
        value.target_text,
        value.resolution,
        value.target_id,
        value.candidate_ids,
        tuple(ExecutionConditionV1.from_shared(c) for c in value.conditions),
    )


def convert_projection_v1(
    relationship: RepresentedRelationship | NonrepresentableRelationship,
    *,
    inventory: GraphNodeInventory,
    source: IngestionResult,
) -> tuple[
    SharedRelationshipValueV1 | None,
    str | None,
    tuple[str, ...],
    tuple[TargetAlternativeV1, ...],
    tuple[str, ...],
]:
    """Preserve projection, original unrepresented targets and omission reasons.

    This tuple is a local conversion result, not a new wire record/envelope.
    """
    if (
        type(relationship)
        not in (RepresentedRelationship, NonrepresentableRelationship)
        or relationship.association is None
    ):
        raise TypeError("Expected a native dependency relationship")
    validate_resolution_layers_v1(
        relationship.association.dependency,
        relationship,
        inventory=inventory,
        source=source,
    )
    if type(relationship) is RepresentedRelationship:
        shared = _shared_value(relationship)
        return shared, shared.target_id, shared.candidate_ids, (), ()
    scope = _Scope(inventory)
    return (
        None,
        relationship.representable_target_id,
        tuple(relationship.representable_candidate_ids),
        tuple(scope.target(t) for t in relationship.unrepresented_targets),
        tuple(relationship.reasons),
    )
