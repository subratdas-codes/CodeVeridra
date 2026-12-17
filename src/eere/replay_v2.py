"""Trusted orchestration for pinned K2 V2 evidence.

Only trusted orchestration provisions authorities, approved producer profiles
and request scopes. Python handles enforce admission within this application,
under trusted code and process administration. They cannot contain arbitrary
code execution, reflection, compromised replay, or stolen in-scope handles.
"""

import ast
from _thread import LockType
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from os import getpid
from pathlib import Path
from threading import Lock
from time import monotonic_ns
from types import MappingProxyType
from weakref import WeakKeyDictionary

from src.ingestion.snapshot import IngestionResult, ingest_snapshot
from src.knowledge_graph.call_evidence import encode_structural_ast_v1
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import FileConditions, extract_file_conditions
from src.knowledge_graph.consumer_contract import (
    ASTNodeV1,
    ByteSpanV1,
    ConditionIdentity,
    GraphEvidenceV1,
    OccurrenceEvidenceV1,
    ProducerConfigV1,
    RelationshipIdentity,
    RevisionV1,
    SourceFragmentV1,
    UntrustedGraphEvidenceV1,
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
    validate_condition_identity_v1,
    validate_relationship_identity_v1,
    validate_replayed_graph_evidence_v1,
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
    SnapshotParseResult,
    parse_snapshot,
)
from src.parsing.symbols import extract_snapshot_symbols


class AdmissionError(ValueError):
    """Evidence is outside the current trusted admission."""


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class ReplayedGraphEvidenceV2:
    """Opaque handle. Only the issuing registry can establish admission."""


@dataclass(frozen=True, slots=True)
class _ConditionTest:
    node_ordinal: int
    fragment: SourceFragmentV1
    structural_ast: ASTNodeV1


@dataclass(frozen=True, slots=True)
class _ReplayBuild:
    graph: GraphEvidenceV1
    condition_tests: Mapping[ConditionIdentity, _ConditionTest]


@dataclass(frozen=True, slots=True)
class _Admission:
    issuer: "ReplayAuthorityV2"
    replay: _ReplayBuild
    records: Mapping[RelationshipIdentity, OccurrenceEvidenceV1]
    expires_ns: int


def _condition_tests(
    graph: GraphEvidenceV1,
    parsed: SnapshotParseResult,
    conditions: tuple[FileConditions, ...],
    source: IngestionResult,
) -> Mapping[ConditionIdentity, _ConditionTest]:
    """Capture test ASTs from this build's retained parse and native inventory.

    The builder freshly corroborates the retained parse, native node ordinals
    and exact UTF-8 fragments against pinned source. Join those checked native
    records to unique tests in the same parse. Do not derive ASTs from candidate
    content or treat an independently supplied tree with matching spans as proof.
    """
    revision = graph.content.revision
    if RevisionV1.from_shared(source.revision) != revision:
        raise AdmissionError("Condition source revision differs from graph revision")
    successful = {
        entry.parsed.source_file.file_id: entry.parsed
        for entry in parsed.files
        if type(entry) is ObservationResult
    }
    native_files = {native.source_file.file_id: native for native in conditions}
    if len(native_files) != len(conditions) or native_files.keys() != successful.keys():
        raise AdmissionError("Replay condition files differ from the retained parse")

    exported = {condition.identity: condition for condition in graph.content.conditions}
    tests = {}
    for file_id, retained in successful.items():
        if retained.source_file != source.files.get(file_id):
            raise AdmissionError("Retained condition file differs from pinned source")
        native = native_files[file_id]
        by_span = {}
        for node in ast.walk(retained.outcome):
            if type(node) is ast.If:
                test = node.test
                span = ByteSpanV1(
                    file_id,
                    test.lineno,
                    test.col_offset,
                    test.end_lineno,
                    test.end_col_offset,
                )
                if span in by_span:
                    raise AdmissionError("Ambiguous parser test byte span")
                by_span[span] = test

        for condition in native.conditions:
            identity = (file_id, condition.ordinal)
            syntax = exported.pop(identity, None)
            if syntax is None:
                raise AdmissionError("Missing or duplicate exported condition identity")
            fragment = syntax.ast_expression
            span = fragment.span
            if (
                syntax.node_ordinal != condition.node_ordinal
                or span.to_location().to_shared() != condition.if_true.location
                or span.start_byte_column != condition.start_column
                or span.end_byte_column != condition.end_column
                or fragment.text != condition.if_true.expression
            ):
                raise AdmissionError("Condition evidence differs from native test")
            test = by_span.pop(span, None)
            if test is None:
                raise AdmissionError("Condition has no unique retained parser test")
            tests[identity] = _ConditionTest(
                condition.node_ordinal, fragment, encode_structural_ast_v1(test)
            )
        if by_span:
            raise AdmissionError("Retained parser test absent from condition inventory")
    if exported:
        raise AdmissionError("Exported condition absent from native inventory")
    # Producer FrozenMap accepts string keys. Own the tuple-keyed dictionary here,
    # and retain only immutable producer values rather than the Python AST.
    return MappingProxyType(tests)


def _rebuild(authority: "ReplayAuthorityV2") -> _ReplayBuild:
    config = authority.producer_config
    source = ingest_snapshot(
        authority.local_root,
        authority.revision.to_shared(),
        config.ingestion.to_policy(),
        allowed_root=authority.allowed_root,
    )
    parsed = parse_snapshot(source, config.parsing.to_policy())
    symbols = extract_snapshot_symbols(parsed)
    imports = extract_snapshot_imports(parsed)
    calls = extract_snapshot_calls(parsed)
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
    policy = config.conditions.to_policy()
    conditions = tuple(
        extract_file_conditions(entry, source, policy=policy)
        for entry in parsed.files
        if type(entry) is ObservationResult
    )
    associations = associate_dependency_conditions(
        parsed, source, index, dependencies, conditions, policy=policy
    )
    inventory = build_graph_relationships(
        build_graph_nodes(symbols, associations), source
    )
    snapshot = build_graph_snapshot(inventory, source)
    graph = build_graph_evidence_v1(snapshot, parsed, producer_config=config)
    return _ReplayBuild(
        graph,
        _condition_tests(
            graph,
            parsed,
            snapshot.inventory.node_inventory.associations.conditions,
            source,
        ),
    )


@dataclass(frozen=True, slots=True, eq=False)
class ReplayAuthorityV2:
    """One trusted local repository pin, producer profile and orchestration scope.

    The orchestrator attests the running producer implementation and owns scope
    assignment. Revision and config are independent of the request artifact.
    """

    revision: RevisionV1
    producer_config: ProducerConfigV1
    local_root: str | Path
    allowed_root: str | Path
    scope: str
    ttl_ns: int = 300_000_000_000
    _clock: Callable[[], int] = field(default=monotonic_ns, repr=False)
    _pid: int = field(default_factory=getpid, init=False, repr=False)
    _lock: LockType = field(default_factory=Lock, init=False, repr=False)
    _admissions: WeakKeyDictionary[ReplayedGraphEvidenceV2, _Admission] = field(
        default_factory=WeakKeyDictionary, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if (
            type(self.revision) is not RevisionV1
            or type(self.producer_config) is not ProducerConfigV1
        ):
            raise TypeError("Expected approved revision and producer configuration")
        if type(self.scope) is not str or not self.scope.strip():
            raise ValueError("Expected a nonempty orchestration scope")
        if type(self.ttl_ns) is not int or self.ttl_ns <= 0:
            raise ValueError("Expected positive admission lifetime in nanoseconds")

    def _check_scope(self, scope: str) -> None:
        if getpid() != self._pid or type(scope) is not str or scope != self.scope:
            raise AdmissionError("Wrong admission process or scope")

    def rebuild(self) -> GraphEvidenceV1:
        """Rebuild from the authorized pin and profile without issuing a handle."""
        self._check_scope(self.scope)
        return _rebuild(self).graph

    def admit_fresh(self) -> ReplayedGraphEvidenceV2:
        """Admit this authority's own fresh producer invocation."""
        self._check_scope(self.scope)
        rebuilt = _rebuild(self)
        canonical_graph_evidence_v1(rebuilt.graph)
        return self._issue(rebuilt)

    def _issue(self, rebuilt: _ReplayBuild) -> ReplayedGraphEvidenceV2:
        graph = rebuilt.graph
        if (
            graph.content.revision != self.revision
            or graph.content.producer_config != self.producer_config
        ):
            raise AdmissionError(
                "Replay graph differs from the authorized pin or profile"
            )
        handle = ReplayedGraphEvidenceV2()
        records = MappingProxyType(
            {record.identity: record for record in graph.content.records}
        )
        with self._lock:
            self._admissions[handle] = _Admission(
                self, rebuilt, records, self._clock() + self.ttl_ns
            )
        return handle

    def _registered(self, handle: ReplayedGraphEvidenceV2) -> _Admission:
        """Resolve within the caller's locked, scope-checked registry operation."""
        if type(handle) is not ReplayedGraphEvidenceV2:
            raise AdmissionError("Expected an issued replay admission handle")
        entry = self._admissions.get(handle)
        if entry is None or entry.issuer is not self:
            raise AdmissionError("Unknown or revoked replay admission")
        if self._clock() >= entry.expires_ns:
            del self._admissions[handle]
            raise AdmissionError("Expired replay admission")
        return entry

    def _resolve(self, handle: ReplayedGraphEvidenceV2, scope: str) -> _Admission:
        self._check_scope(scope)
        with self._lock:
            return self._registered(handle)

    def revoke(self, handle: ReplayedGraphEvidenceV2, *, scope: str) -> None:
        """Revoke a live admission in its issuing authority and scope."""
        self._check_scope(scope)
        with self._lock:
            self._registered(handle)
            del self._admissions[handle]

    def admitted_graph(
        self, handle: ReplayedGraphEvidenceV2, *, scope: str
    ) -> GraphEvidenceV1:
        """Get the exact immutable graph for an active handle."""
        return self._resolve(handle, scope).replay.graph

    def _artifact_entry(
        self, handle: ReplayedGraphEvidenceV2, scope: str, artifact: GraphEvidenceV1
    ) -> _Admission:
        entry = self._resolve(handle, scope)
        if artifact is not entry.replay.graph:
            raise AdmissionError("Artifact is not the graph bound to this admission")
        return entry

    def _condition_ast(
        self,
        handle: ReplayedGraphEvidenceV2,
        identity: ConditionIdentity,
        *,
        scope: str,
        artifact: GraphEvidenceV1,
    ) -> ASTNodeV1 | None:
        entry = self._artifact_entry(handle, scope, artifact)
        validate_condition_identity_v1(identity)
        test = entry.replay.condition_tests.get(identity)
        return test.structural_ast if test is not None else None


def admit_replayed_graph_v2(
    candidate: UntrustedGraphEvidenceV1,
    *,
    authority: ReplayAuthorityV2,
) -> ReplayedGraphEvidenceV2:
    """Compare complete content against an independent authorized rebuild."""
    if type(authority) is not ReplayAuthorityV2:
        raise TypeError("Expected a trusted orchestration replay authority")
    authority._check_scope(authority.scope)
    if type(candidate) is not UntrustedGraphEvidenceV1:
        raise TypeError("Expected decoded untrusted graph evidence")
    if (
        candidate.content.revision != authority.revision
        or candidate.content.producer_config != authority.producer_config
    ):
        raise AdmissionError("Candidate differs from the authorized pin or profile")
    rebuilt = _rebuild(authority)
    checked = validate_replayed_graph_evidence_v1(
        candidate, independently_rebuilt=rebuilt.graph
    )
    if checked is not rebuilt.graph:
        raise AdmissionError(
            "Producer replay did not return the independently built graph"
        )
    return authority._issue(rebuilt)


def lookup_occurrence_v2(
    handle: ReplayedGraphEvidenceV2,
    identity: RelationshipIdentity,
    *,
    authority: ReplayAuthorityV2,
    scope: str,
    artifact: GraphEvidenceV1,
) -> OccurrenceEvidenceV1 | None:
    """Read an exact native record, including omissions. Return None if absent.

    Malformed identities raise producer validation errors. Invalid admission or
    artifact association raises AdmissionError before looking up any record.
    """
    if type(authority) is not ReplayAuthorityV2:
        raise TypeError("Expected a trusted orchestration replay authority")
    entry = authority._artifact_entry(handle, scope, artifact)
    validate_relationship_identity_v1(identity)
    return entry.records.get(identity)
