"""Immutable native topology, with process-local issuance owned by admission.

All native occurrences survive, including shared omissions and nontraversable
records. No guard/context/source text, full graph or authority handle appears in
public topology values. Native consolidated alternatives, not shared node IDs,
determine endpoints and candidate ordinals. No graph traversal is performed.

After S5 admission, preflight is O(R); expected construction/storage is
O(N + R + A + I), including grouping, owned copies and private rank/incidence
lookups. I <= R + A. Canonical validation/replay and existing artifact allocation
precede these limits. Count limits are not hard process resource containment.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from src.knowledge_graph import admission as a
from src.knowledge_graph.consumer_contract import (
    GraphEvidenceV1,
    NodeV1,
    OccurrenceEvidenceV1,
    RelationshipIdentity,
    TargetAlternativeV1,
)
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import SourceID

WalkDirection = Literal["forward", "reverse"]


@dataclass(frozen=True, slots=True)
class IndexLimitsV1:
    max_nodes: int = 100_000
    max_records: int = 250_000
    max_alternatives: int = 500_000

    def __post_init__(self):
        for value in (self.max_nodes, self.max_records, self.max_alternatives):
            a._limit(value)


@dataclass(frozen=True, slots=True)
class EndpointRefV1:
    candidate_ordinal: int | None
    node_id: SourceID | None
    availability: Literal["present", "fileless"]

    def __post_init__(self):
        if self.candidate_ordinal is not None:
            a._limit(self.candidate_ordinal)
        a._exact(self.availability, str)
        if self.availability not in ("present", "fileless"):
            raise ValueError("Unknown endpoint availability")
        if self.node_id is not None:
            a._source_id(self.node_id)
        if (self.node_id is not None) != (self.availability == "present"):
            raise ValueError("Endpoint identity and availability disagree")


def _copy_endpoint(value: EndpointRefV1) -> EndpointRefV1:
    a._exact(value, EndpointRefV1)
    return EndpointRefV1(value.candidate_ordinal, value.node_id, value.availability)


@dataclass(frozen=True, slots=True)
class TopologyRecordV1:
    identity: RelationshipIdentity
    source_id: SourceID
    resolution: Resolution
    selected: EndpointRefV1 | None
    candidates: tuple[EndpointRefV1, ...]

    def __post_init__(self):
        a._identity(self.identity)
        a._source_id(self.source_id)
        a._exact(self.resolution, Resolution)
        a._exact(self.candidates, tuple)
        selected = _copy_endpoint(self.selected) if self.selected is not None else None
        candidates = tuple(_copy_endpoint(c) for c in self.candidates)
        object.__setattr__(self, "selected", selected)
        object.__setattr__(self, "candidates", candidates)
        if self.resolution is Resolution.RESOLVED:
            valid = (
                selected is not None
                and not candidates
                and selected.candidate_ordinal is None
            )
        elif self.resolution is Resolution.UNCERTAIN:
            valid = (
                selected is None
                and bool(candidates)
                and all(c.candidate_ordinal == i for i, c in enumerate(candidates))
            )
        else:
            valid = selected is None and not candidates
        if not valid:
            raise ValueError("Topology resolution/selection/ordinal contradiction")
        if self.identity[0] is RelationKind.DEFINES and (
            self.resolution is not Resolution.RESOLVED
            or selected.node_id != self.identity[2]
        ):
            raise ValueError("Definition endpoint disagrees with native identity")


@dataclass(frozen=True, slots=True)
class IncidenceV1:
    identity: RelationshipIdentity
    record_rank: int
    walk_direction: WalkDirection
    choice_ordinals: tuple[int | None, ...]

    def __post_init__(self):
        a._identity(self.identity)
        a._limit(self.record_rank)
        a._exact(self.walk_direction, str)
        if self.walk_direction not in ("forward", "reverse"):
            raise ValueError("Unknown walk direction")
        a._exact(self.choice_ordinals, tuple)
        if self.choice_ordinals == (None,):
            return
        previous = -1
        for ordinal in self.choice_ordinals:
            a._limit(ordinal)
            if ordinal <= previous:
                raise ValueError("Choice ordinals must be strictly increasing")
            previous = ordinal


def _indexed(value, expected, *, native=False):
    if not isinstance(value, Mapping):
        raise TypeError("Expected indexed immutable values")
    owned = dict(value)
    for key in owned:
        (a._identity if native else a._source_id)(key)
    if owned.keys() != expected.keys() or any(
        type(owned[key]) is not type(expected[key]) or owned[key] != expected[key]
        for key in expected
    ):
        raise ValueError("Lookup does not match ordered inventory")
    # Use newly owned canonical entries, not caller containers/model instances.
    return MappingProxyType(expected)


def _buckets(value, node_ids):
    if not isinstance(value, Mapping):
        raise TypeError("Expected adjacency mapping")
    owned = {}
    for key, bucket in value.items():
        a._source_id(key)
        a._exact(bucket, tuple)
        entries = []
        for incidence in bucket:
            a._exact(incidence, IncidenceV1)
            entries.append(
                IncidenceV1(
                    incidence.identity,
                    incidence.record_rank,
                    incidence.walk_direction,
                    incidence.choice_ordinals,
                )
            )
        owned[key] = tuple(entries)
    if owned.keys() != node_ids:
        raise ValueError("Adjacency must include exactly all nodes")
    return MappingProxyType(owned)


def _choices(record: TopologyRecordV1) -> tuple[EndpointRefV1, ...]:
    return (record.selected,) if record.selected is not None else record.candidates


def _choice(record: TopologyRecordV1, ordinal: int | None) -> EndpointRefV1:
    if record.selected is not None and ordinal is None:
        return record.selected
    if type(ordinal) is int and 0 <= ordinal < len(record.candidates):
        return record.candidates[ordinal]
    raise ValueError("Incidence references no native endpoint choice")


@dataclass(frozen=True, slots=True)
class AdjacencyIndexV1:
    binding: a.ArtifactBindingV1
    topology_profile: Literal["s6-native-endpoints/1"]
    nodes: tuple[NodeV1, ...]
    records: tuple[TopologyRecordV1, ...]
    node_by_id: Mapping[SourceID, NodeV1]
    record_by_identity: Mapping[RelationshipIdentity, TopologyRecordV1]
    outgoing: Mapping[SourceID, tuple[IncidenceV1, ...]]
    incoming: Mapping[SourceID, tuple[IncidenceV1, ...]]

    def __post_init__(self):
        a._exact(self.binding, a.ArtifactBindingV1)
        a._exact(self.topology_profile, str)
        if self.topology_profile != "s6-native-endpoints/1":
            raise ValueError("Unsupported topology profile")
        a._exact(self.nodes, tuple)
        a._exact(self.records, tuple)
        nodes = []
        for value in self.nodes:
            a._exact(value, NodeV1)
            nodes.append(NodeV1(value.node_id, value.kind))
        records = []
        for value in self.records:
            a._exact(value, TopologyRecordV1)
            records.append(
                TopologyRecordV1(
                    value.identity,
                    value.source_id,
                    value.resolution,
                    value.selected,
                    value.candidates,
                )
            )
        object.__setattr__(self, "nodes", tuple(nodes))
        object.__setattr__(self, "records", tuple(records))
        by_node = {n.node_id: n for n in nodes}
        by_record = {r.identity: r for r in records}
        if len(by_node) != len(nodes) or len(by_record) != len(records):
            raise ValueError("Duplicate native node or record identity")
        object.__setattr__(self, "node_by_id", _indexed(self.node_by_id, by_node))
        object.__setattr__(
            self,
            "record_by_identity",
            _indexed(self.record_by_identity, by_record, native=True),
        )
        object.__setattr__(self, "outgoing", _buckets(self.outgoing, by_node.keys()))
        object.__setattr__(self, "incoming", _buckets(self.incoming, by_node.keys()))
        _validate_projection(self)


def _validate_projection(index: AdjacencyIndexV1) -> None:
    ranks = {r.identity: i for i, r in enumerate(index.records)}
    expected_present = 0
    for record in index.records:
        if record.source_id not in index.node_by_id:
            raise ValueError("Missing native source endpoint")
        for endpoint in _choices(record):
            if endpoint.node_id is not None:
                if endpoint.node_id not in index.node_by_id:
                    raise ValueError("Missing native target endpoint")
                expected_present += 1
    outgoing_seen, incoming_seen = set(), set()
    for direction, buckets in (
        ("forward", index.outgoing),
        ("reverse", index.incoming),
    ):
        for node, bucket in buckets.items():
            previous_rank = -1
            for incidence in bucket:
                record = index.record_by_identity.get(incidence.identity)
                if (
                    record is None
                    or incidence.record_rank != ranks[record.identity]
                    or incidence.record_rank <= previous_rank
                    or incidence.walk_direction != direction
                ):
                    raise ValueError("Incidence identity/rank/direction contradiction")
                previous_rank = incidence.record_rank
                if direction == "forward":
                    expected = tuple(e.candidate_ordinal for e in _choices(record))
                    if (
                        record.source_id != node
                        or incidence.choice_ordinals != expected
                    ):
                        raise ValueError(
                            "Outgoing incidence disagrees with native choices"
                        )
                    outgoing_seen.add(record.identity)
                else:
                    if not incidence.choice_ordinals:
                        raise ValueError("Incoming incidence requires a present choice")
                    for ordinal in incidence.choice_ordinals:
                        endpoint = _choice(record, ordinal)
                        key = (record.identity, ordinal)
                        if endpoint.node_id != node or key in incoming_seen:
                            raise ValueError("Incoming endpoint/choice contradiction")
                        incoming_seen.add(key)
    if (
        len(outgoing_seen) != len(index.records)
        or len(incoming_seen) != expected_present
    ):
        raise ValueError("Incomplete native incidence accounting")


def _preflight(graph: GraphEvidenceV1, limits: IndexLimitsV1) -> None:
    content = graph.content
    if (
        len(content.nodes) > limits.max_nodes
        or len(content.records) > limits.max_records
    ):
        raise ValueError("Native node/record index limit exceeded")
    count = 0
    for record in content.records:
        if record.identity[0] is RelationKind.DEFINES:
            count += 1
        else:
            resolution = record.consolidated_resolution
            count += len(resolution.candidates) + int(resolution.selected is not None)
        if count > limits.max_alternatives:
            raise ValueError("Selected/candidate endpoint index limit exceeded")


def _endpoint(target: TargetAlternativeV1, ordinal: int | None) -> EndpointRefV1:
    node_id = (
        target.symbol_id
        if target.symbol_id is not None
        else target.module.source_file_id
    )
    return EndpointRefV1(
        ordinal, node_id, "present" if node_id is not None else "fileless"
    )


def _project_record(record: OccurrenceEvidenceV1) -> TopologyRecordV1:
    if record.identity[0] is RelationKind.DEFINES:
        return TopologyRecordV1(
            record.identity,
            record.source_owner_id,
            Resolution.RESOLVED,
            EndpointRefV1(None, record.definition_symbol_id, "present"),
            (),
        )
    resolution = record.consolidated_resolution
    return TopologyRecordV1(
        record.identity,
        record.source_owner_id,
        resolution.state,
        _endpoint(resolution.selected, None)
        if resolution.selected is not None
        else None,
        tuple(_endpoint(target, i) for i, target in enumerate(resolution.candidates)),
    )


def _construct(
    graph: GraphEvidenceV1, binding: a.ArtifactBindingV1
) -> AdjacencyIndexV1:
    nodes = graph.content.nodes
    records = tuple(_project_record(record) for record in graph.content.records)
    outgoing = {node.node_id: [] for node in nodes}
    incoming = {node.node_id: [] for node in nodes}
    for rank, record in enumerate(records):
        choices = _choices(record)
        outgoing[record.source_id].append(
            IncidenceV1(
                record.identity,
                rank,
                "forward",
                tuple(e.candidate_ordinal for e in choices),
            )
        )
        groups = {}
        for endpoint in choices:
            if endpoint.node_id is not None:
                groups.setdefault(endpoint.node_id, []).append(
                    endpoint.candidate_ordinal
                )
        for node, ordinals in groups.items():
            incoming[node].append(
                IncidenceV1(record.identity, rank, "reverse", tuple(ordinals))
            )
    return AdjacencyIndexV1(
        binding,
        "s6-native-endpoints/1",
        nodes,
        records,
        {n.node_id: n for n in nodes},
        {r.identity: r for r in records},
        {n: tuple(v) for n, v in outgoing.items()},
        {n: tuple(v) for n, v in incoming.items()},
    )


def build_adjacency_index_v1(
    scope: a.AdmissionScopeV1,
    admission: a.AdmissionHandleV1,
    *,
    limits: IndexLimitsV1,
) -> AdjacencyIndexV1:
    """Require issuance, preflight, construct/freeze, then publish atomically."""
    a._exact(limits, IndexLimitsV1)
    with a._index_build(scope, admission) as entry:
        checked_limits = IndexLimitsV1(
            limits.max_nodes, limits.max_records, limits.max_alternatives
        )
        _preflight(entry.graph, checked_limits)
        index = _construct(entry.graph, entry.info.binding)
        ranks = MappingProxyType(
            {record.identity: i for i, record in enumerate(index.records)}
        )
        incidences = MappingProxyType(
            {
                (node, incidence.identity, direction): incidence
                for direction, buckets in (
                    ("forward", index.outgoing),
                    ("reverse", index.incoming),
                )
                for node, bucket in buckets.items()
                for incidence in bucket
            }
        )
        a._publish_index(scope, admission, index, ranks, incidences)
        return index


def release_adjacency_index_v1(
    scope: a.AdmissionScopeV1,
    admission: a.AdmissionHandleV1,
    index: AdjacencyIndexV1,
) -> None:
    a._release_index(scope, admission, index)
