"""Deterministic bounded native traversal; topology is not runtime execution.

Public frozen records are values, not issuance capabilities. Trusted entry and
event joins require the exact live index/result in admission's process registry.
No graph, guards, source text or authority handle is retained in result DTOs.

Expected work/storage is O(S + V + O + C + X), excluding existing index and
producer validation: raw seeds S, retained visits V, examined occurrences O,
examined candidates C, retained events X. Lazy bidirectional merge uses constant
cursor storage per expansion; it never materializes an adjacency union. Count
budgets are not hard CPU, memory or wall-clock containment.

DFS reopens only strictly better depths, retaining old witnesses. Consequently
V <= N(D+1); repeated occurrence/candidate work is charged again. Its suspended
frames own lazy cursors, not expanded adjacency/event lists. A minimum-hop query
uses BFS and reconstructs one witness in O(h) work/storage for h returned hops.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from src.knowledge_graph import admission as a
from src.knowledge_graph.adjacency import AdjacencyIndexV1, IncidenceV1
from src.knowledge_graph.consumer_contract import RelationshipIdentity
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import SourceID

Direction = Literal["forward", "reverse", "bidirectional"]
WalkDirection = a.WalkDirection
StepOutcomeV1 = a.StepOutcomeV1
UncertaintyMode = Literal["resolved_only", "explore_candidates"]
LimitCodeV1 = Literal[
    "max_discovered_nodes", "max_edge_examinations", "max_retained_steps"
]
TerminationV1 = Literal[
    "frontier_exhausted", "depth_scope_exhausted", "target_found", "resource_limit"
]
_KINDS = (RelationKind.CALLS, RelationKind.IMPORTS, RelationKind.DEFINES)
_OUTCOMES = (
    "discovered",
    "shallower_revisit",
    "already_discovered",
    "self_loop",
    "kind_excluded",
    "uncertain_excluded",
    "candidates_opened",
    "unresolved",
    "unavailable_endpoint",
    "node_budget_blocked",
)


def _enum(value, allowed):
    a._exact(value, str)
    if value not in allowed:
        raise ValueError("Unsupported traversal value")


@dataclass(frozen=True, slots=True)
class TraversalPolicyV1:
    direction: Direction = "forward"
    kinds: tuple[RelationKind, ...] = (RelationKind.CALLS,)
    uncertainty: UncertaintyMode = "resolved_only"
    topology_profile: Literal["s6-native-endpoints/1"] = "s6-native-endpoints/1"

    def __post_init__(self):
        _enum(self.direction, ("forward", "reverse", "bidirectional"))
        _enum(self.uncertainty, ("resolved_only", "explore_candidates"))
        _enum(self.topology_profile, ("s6-native-endpoints/1",))
        a._exact(self.kinds, tuple)
        for kind in self.kinds:
            a._exact(kind, RelationKind)
        if not self.kinds or self.kinds != tuple(k for k in _KINDS if k in self.kinds):
            raise ValueError("Expected canonical nonempty relationship-kind subset")


@dataclass(frozen=True, slots=True)
class TraversalBudgetV1:
    max_depth: int
    max_discovered_nodes: int
    max_edge_examinations: int
    max_retained_steps: int
    max_seeds: int

    def __post_init__(self):
        for value in (
            self.max_depth,
            self.max_discovered_nodes,
            self.max_edge_examinations,
            self.max_retained_steps,
            self.max_seeds,
        ):
            a._limit(value)


@dataclass(frozen=True, slots=True)
class VisitV1:
    ordinal: int
    node_id: SourceID
    seed_id: SourceID
    depth: int
    parent_step: int | None

    def __post_init__(self):
        for n in (self.ordinal, self.depth):
            a._limit(n)
        a._source_id(self.node_id)
        a._source_id(self.seed_id)
        if self.parent_step is not None:
            a._limit(self.parent_step)
        if (self.parent_step is None) != (self.depth == 0):
            raise ValueError("Root/parent depth contradiction")
        if self.depth == 0 and self.node_id != self.seed_id:
            raise ValueError("Root must identify its originating seed")


@dataclass(frozen=True, slots=True)
class TraversalStepV1:
    ordinal: int
    from_visit: int
    identity: RelationshipIdentity
    candidate_ordinal: int | None
    native_source_id: SourceID
    native_target_id: SourceID | None
    walk_direction: WalkDirection
    to_node_id: SourceID | None
    to_visit: int | None
    resolution: Resolution
    outcome: StepOutcomeV1

    def __post_init__(self):
        a._limit(self.ordinal)
        a._limit(self.from_visit)
        a._identity(self.identity)
        a._source_id(self.native_source_id)
        a._exact(self.resolution, Resolution)
        _enum(self.walk_direction, ("forward", "reverse"))
        _enum(self.outcome, _OUTCOMES)
        for value in (self.candidate_ordinal, self.to_visit):
            if value is not None:
                a._limit(value)
        for value in (self.native_target_id, self.to_node_id):
            if value is not None:
                a._source_id(value)
        if (self.to_visit is not None) != (
            self.outcome in ("discovered", "shallower_revisit")
        ):
            raise ValueError("Only discovery events reference a destination visit")
        base = self.outcome in (
            "kind_excluded",
            "uncertain_excluded",
            "candidates_opened",
            "unresolved",
        )
        if base and any(
            v is not None
            for v in (self.candidate_ordinal, self.native_target_id, self.to_node_id)
        ):
            raise ValueError(
                "Nonendpoint occurrence event must have null choice fields"
            )
        if (
            self.outcome == "unresolved"
            and self.resolution is not Resolution.UNRESOLVED
        ):
            raise ValueError("Unresolved event requires unresolved occurrence")
        if (
            self.outcome in ("uncertain_excluded", "candidates_opened")
            and self.resolution is not Resolution.UNCERTAIN
        ):
            raise ValueError("Candidate opening/exclusion requires uncertainty")
        if not base:
            if self.resolution is Resolution.UNRESOLVED or (
                (self.candidate_ordinal is not None)
                != (self.resolution is Resolution.UNCERTAIN)
            ):
                raise ValueError("Endpoint event resolution/ordinal contradiction")
            if self.outcome == "unavailable_endpoint":
                if (
                    self.native_target_id is not None
                    or self.to_node_id is not None
                    or self.walk_direction != "forward"
                ):
                    raise ValueError("Unavailable endpoint cannot invent a walked node")
            elif self.native_target_id is None or self.to_node_id is None:
                raise ValueError("Concrete event requires native and walked endpoints")


@dataclass(frozen=True, slots=True)
class TraversalCountersV1:
    input_seeds: int
    effective_seeds: int
    discovered_nodes: int
    retained_visits: int
    expanded_nodes: int
    expanded_states: int
    completed_expansions: int
    occurrence_examinations: int
    candidate_examinations: int
    retained_steps: int

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            a._limit(getattr(self, name))
        if not (
            self.effective_seeds <= self.input_seeds
            and self.effective_seeds <= self.discovered_nodes <= self.retained_visits
            and self.expanded_nodes <= self.expanded_states <= self.retained_visits
            and self.completed_expansions <= self.expanded_states
            and self.retained_steps == self.edge_examinations
        ):
            raise ValueError("Contradictory traversal counters")

    @property
    def edge_examinations(self) -> int:
        return self.occurrence_examinations + self.candidate_examinations


@dataclass(frozen=True, slots=True)
class TraversalResultV1:
    binding: a.ArtifactBindingV1
    algorithm: Literal["bfs", "dfs"]
    policy: TraversalPolicyV1
    budget: TraversalBudgetV1
    seeds: tuple[SourceID, ...]
    query_target: SourceID | None
    visits: tuple[VisitV1, ...]
    steps: tuple[TraversalStepV1, ...]
    counters: TraversalCountersV1
    termination: TerminationV1
    scope_exhausted: bool
    depth_boundary_reached: bool
    stopped_by: tuple[LimitCodeV1, ...]

    def __post_init__(self):
        a._exact(self.binding, a.ArtifactBindingV1)
        a._exact(self.policy, TraversalPolicyV1)
        a._exact(self.budget, TraversalBudgetV1)
        a._exact(self.counters, TraversalCountersV1)
        _enum(self.algorithm, ("bfs", "dfs"))
        _enum(
            self.termination,
            (
                "frontier_exhausted",
                "depth_scope_exhausted",
                "target_found",
                "resource_limit",
            ),
        )
        for value in (self.seeds, self.visits, self.steps, self.stopped_by):
            a._exact(value, tuple)
        for value in (self.scope_exhausted, self.depth_boundary_reached):
            a._exact(value, bool)
        for seed in self.seeds:
            a._source_id(seed)
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Effective seeds must be deduplicated")
        if self.query_target is not None:
            a._source_id(self.query_target)
        for visit in self.visits:
            a._exact(visit, VisitV1)
        for step in self.steps:
            a._exact(step, TraversalStepV1)
        for reason in self.stopped_by:
            _enum(
                reason,
                ("max_discovered_nodes", "max_edge_examinations", "max_retained_steps"),
            )
        if self.stopped_by not in (
            (),
            ("max_discovered_nodes",),
            ("max_edge_examinations",),
            ("max_retained_steps",),
            ("max_edge_examinations", "max_retained_steps"),
        ):
            raise ValueError("Noncanonical simultaneous limit reasons")
        if self.algorithm == "dfs" and self.query_target is not None:
            raise ValueError("Target queries require minimum-hop BFS")
        if self.termination == "target_found" and self.query_target is None:
            raise ValueError("Target-found termination requires a target query")
        _validate_history(self)


def _validate_history(result):
    """Linear immutable witness/state validation, independent of issuance.

    Index-aware checks additionally validate native choices. Issuance attests to the
    trusted engine's execution; DTO validation alone cannot authenticate a history.
    """
    c, b, visits, steps = result.counters, result.budget, result.visits, result.steps
    dfs = result.algorithm == "dfs"
    if (
        c.effective_seeds != len(result.seeds)
        or c.retained_visits != len(visits)
        or c.retained_steps != len(steps)
        or c.input_seeds > b.max_seeds
        or c.discovered_nodes > b.max_discovered_nodes
        or len(steps) > min(b.max_edge_examinations, b.max_retained_steps)
        or len(visits) > c.effective_seeds + len(steps)
        or ((dfs or result.query_target is not None) and len(result.seeds) != 1)
    ):
        raise ValueError("Counters/budget disagree with retained inventory")
    known = {}
    for i, visit in enumerate(visits):
        if visit.ordinal != i or visit.depth > b.max_depth:
            raise ValueError("Invalid traversal visit inventory")
        if i < len(result.seeds):
            if visit.node_id != result.seeds[i] or visit.depth != 0:
                raise ValueError("Seed visit order/depth mismatch")
            known[visit.node_id] = i
        elif visit.depth == 0:
            raise ValueError("Unlisted seed visit")
    if len(visits) < len(result.seeds):
        raise ValueError("Missing seed visits")
    admitted = len(result.seeds)
    previous_from = -1
    occurrence_count = candidate_count = 0
    # Candidate cursors belong to individual expansion states: a DFS child may
    # suspend its parent's candidate run without replacing that parent's opening.
    opened = {}
    active = [0] if dfs and visits and visits[0].depth < b.max_depth else []
    for i, step in enumerate(steps):
        if (
            step.ordinal != i
            or step.from_visit >= admitted
            or (
                not dfs
                and (
                    step.from_visit >= c.expanded_states
                    or step.from_visit < previous_from
                )
            )
        ):
            raise ValueError("Invalid traversal event reference/order")
        parent = visits[step.from_visit]
        if parent.depth >= b.max_depth or (
            not dfs and step.outcome == "shallower_revisit"
        ):
            raise ValueError("Invalid depth-boundary expansion or BFS reopening")
        if dfs:
            while active and active[-1] != step.from_visit:
                active.pop()
            if not active or known.get(parent.node_id) != step.from_visit:
                raise ValueError("DFS must resume a live ancestor cursor")
        key = (step.from_visit, step.identity, step.walk_direction)
        if step.candidate_ordinal is None:
            occurrence_count += 1
            opened[step.from_visit] = (
                key if step.outcome == "candidates_opened" else None,
                -1,
            )
        else:
            candidate_count += 1
            opening, last_candidate = opened.get(step.from_visit, (None, -1))
            if opening != key or step.candidate_ordinal <= last_candidate:
                raise ValueError("Candidate event lacks ordered occurrence opening")
            opened[step.from_visit] = (key, step.candidate_ordinal)
        if step.outcome in ("discovered", "shallower_revisit"):
            if step.to_visit != admitted or admitted >= len(visits):
                raise ValueError("Discovery must reference next retained visit")
            child = visits[admitted]
            if (
                child.node_id != step.to_node_id
                or child.parent_step != i
                or child.seed_id != parent.seed_id
                or child.depth != parent.depth + 1
                or child.node_id == parent.node_id
            ):
                raise ValueError("Discovery witness contradicts visit")
            old = known.get(child.node_id)
            if step.outcome == "discovered":
                if old is not None:
                    raise ValueError("Discovery must admit a new unique node")
            elif old is None or child.depth >= visits[old].depth:
                raise ValueError("DFS reopening must strictly improve best depth")
            known[child.node_id] = admitted
            if dfs and child.depth < b.max_depth:
                active.append(admitted)
            admitted += 1
        elif step.outcome == "already_discovered":
            old = known.get(step.to_node_id)
            if (
                old is None
                or step.to_node_id == parent.node_id
                or (dfs and parent.depth + 1 < visits[old].depth)
            ):
                raise ValueError(
                    "Already-discovered event has no earlier distinct visit"
                )
        elif step.outcome == "self_loop" and step.to_node_id != parent.node_id:
            raise ValueError("Self-loop must walk back to current node")
        elif step.outcome == "node_budget_blocked" and (
            i != len(steps) - 1
            or len(known) != b.max_discovered_nodes
            or step.to_node_id in known
        ):
            raise ValueError("Invalid blocked discovery")
        previous_from = step.from_visit
    if (
        admitted != len(visits)
        or len(known) != c.discovered_nodes
        or (occurrence_count, candidate_count)
        != (
            c.occurrence_examinations,
            c.candidate_examinations,
        )
    ):
        raise ValueError("Incomplete discovery or examination accounting")
    eligible = sum(v.depth < b.max_depth for v in visits)
    if c.expanded_states > eligible or c.expanded_nodes > c.discovered_nodes:
        raise ValueError("Expansion accounting exceeds admitted states/nodes")
    if dfs:
        if c.expanded_states != eligible or c.expanded_nodes != len(
            {v.node_id for v in visits if v.depth < b.max_depth}
        ):
            raise ValueError("DFS expansion accounting mismatch")
    elif c.expanded_nodes != c.expanded_states:
        raise ValueError("BFS expansion accounting mismatch")
    boundary = any(v.depth == b.max_depth for v in visits)
    if boundary != result.depth_boundary_reached:
        raise ValueError("Depth boundary flag disagrees with visits")
    if result.termination == "resource_limit":
        if result.scope_exhausted or not result.stopped_by or not c.expanded_states:
            raise ValueError(
                "Resource stop requires incomplete search and explicit cause"
            )
        if result.stopped_by == ("max_discovered_nodes",):
            if not steps or steps[-1].outcome != "node_budget_blocked":
                raise ValueError("Node stop requires blocked event")
        else:
            expected = tuple(
                name
                for name in ("max_edge_examinations", "max_retained_steps")
                if len(steps) == getattr(b, name)
            )
            if result.stopped_by != expected:
                raise ValueError("Resource reasons disagree with exhausted capacity")
        if (not dfs and c.completed_expansions != c.expanded_states - 1) or (
            dfs and c.completed_expansions >= c.expanded_states
        ):
            raise ValueError("Stopped expansion must be incomplete")
    elif result.termination == "target_found":
        if result.scope_exhausted or result.stopped_by or not visits:
            raise ValueError("Target-found termination must stop immediately")
        if result.seeds[0] == result.query_target:
            if len(visits) != 1 or steps or c.expanded_states or c.completed_expansions:
                raise ValueError("Self-path must stop before expansion")
        elif (
            not steps
            or steps[-1].outcome != "discovered"
            or steps[-1].to_node_id != result.query_target
            or c.completed_expansions != c.expanded_states - 1
        ):
            raise ValueError("Target query must stop on its discovery event")
    elif (
        not result.scope_exhausted
        or result.stopped_by
        or result.termination
        != ("depth_scope_exhausted" if boundary else "frontier_exhausted")
        or c.expanded_states != eligible
        or c.completed_expansions != eligible
        or any(s.outcome == "node_budget_blocked" for s in steps)
    ):
        raise ValueError("Natural termination/counter contradiction")
    if result.query_target is not None and (
        (result.query_target in known) != (result.termination == "target_found")
    ):
        raise ValueError("Target admission and termination disagree")


def _validate_index_result(entry, result):
    """Check every retained choice against the live original immutable index."""
    index = entry.index
    if (
        result.binding != index.binding
        or result.policy.topology_profile != index.topology_profile
    ):
        raise ValueError("Index/result binding or topology profile mismatch")
    for visit in result.visits:
        if visit.node_id not in index.node_by_id:
            raise ValueError("Traversal visit is outside native node inventory")
    if result.query_target is not None and result.query_target not in index.node_by_id:
        raise ValueError("Query target is outside admitted node inventory")
    previous = {}
    for step in result.steps:
        a._validate_choice(entry, a._choice_from_step(result, step), result.policy)
        rank = entry.native_ranks[step.identity]
        last_rank = previous.get(step.from_visit, -1)
        if rank < last_rank or (rank == last_rank and step.candidate_ordinal is None):
            raise ValueError("Traversal native incidence order mismatch")
        previous[step.from_visit] = rank


def _incidences(index, node, direction):
    """Lazy ordered merge; equal native rank chooses full forward occurrence."""
    outgoing = index.outgoing[node] if direction != "reverse" else ()
    incoming = index.incoming[node] if direction != "forward" else ()
    left = right = 0
    while left < len(outgoing) or right < len(incoming):
        if right == len(incoming) or (
            left < len(outgoing)
            and outgoing[left].record_rank <= incoming[right].record_rank
        ):
            incidence = outgoing[left]
            yield incidence
            left += 1
            if (
                right < len(incoming)
                and incoming[right].record_rank == incidence.record_rank
            ):
                right += 1
        else:
            yield incoming[right]
            right += 1


class _SearchState:
    """Shared charged-event machinery; drivers own FIFO or suspended cursors."""

    def __init__(self, index, seeds, raw_count, policy, budget, algorithm, target=None):
        self.index, self.seeds, self.raw_count = index, seeds, raw_count
        self.policy, self.budget, self.algorithm, self.target = (
            policy,
            budget,
            algorithm,
            target,
        )
        self.visits = [VisitV1(i, seed, seed, 0, None) for i, seed in enumerate(seeds)]
        self.best = {v.node_id: v.ordinal for v in self.visits}
        self.steps = []
        self.expanded_nodes = set()
        self.expanded = self.completed = self.occurrences = self.candidates = 0
        self.stopped = ()
        self.found = target is not None and target in self.best

    @property
    def halted(self):
        return self.found or bool(self.stopped)

    def reserve(self):
        self.stopped = tuple(
            name
            for name in ("max_edge_examinations", "max_retained_steps")
            if len(self.steps) >= getattr(self.budget, name)
        )
        return not self.stopped

    def emit(self, visit, incidence: IncidenceV1, record, endpoint, outcome):
        target = destination = to_visit = ordinal = None
        if endpoint is not None:
            target, ordinal = endpoint.node_id, endpoint.candidate_ordinal
            if target is None:
                outcome = "unavailable_endpoint"
            else:
                destination = (
                    target
                    if incidence.walk_direction == "forward"
                    else record.source_id
                )
                if destination == visit.node_id:
                    outcome = "self_loop"
                elif destination in self.best and not (
                    self.algorithm == "dfs"
                    and visit.depth + 1 < self.visits[self.best[destination]].depth
                ):
                    outcome = "already_discovered"
                elif (
                    destination not in self.best
                    and len(self.best) >= self.budget.max_discovered_nodes
                ):
                    outcome = "node_budget_blocked"
                    self.stopped = ("max_discovered_nodes",)
                else:
                    outcome = (
                        "shallower_revisit"
                        if destination in self.best
                        else "discovered"
                    )
                    to_visit = len(self.visits)
                    self.best[destination] = to_visit
                    self.visits.append(
                        VisitV1(
                            to_visit,
                            destination,
                            visit.seed_id,
                            visit.depth + 1,
                            len(self.steps),
                        )
                    )
                    self.found = destination == self.target
        step = TraversalStepV1(
            len(self.steps),
            visit.ordinal,
            record.identity,
            ordinal,
            record.source_id,
            target,
            incidence.walk_direction,
            destination,
            to_visit,
            record.resolution,
            outcome,
        )
        self.steps.append(step)
        return step

    def start(self, visit):
        # Defensive only: strict single-start cursor DFS normally has no stale
        # pending nonancestor frame. Skipping one changes no historical counters.
        if (
            visit.depth >= self.budget.max_depth
            or self.best[visit.node_id] != visit.ordinal
        ):
            return False
        self.expanded += 1
        self.expanded_nodes.add(visit.node_id)
        return True

    def events(self, visit):
        for incidence in _incidences(self.index, visit.node_id, self.policy.direction):
            if not self.reserve():
                return
            self.occurrences += 1
            record = self.index.records[incidence.record_rank]
            if record.identity[0] not in self.policy.kinds:
                yield self.emit(visit, incidence, record, None, "kind_excluded")
            elif record.resolution is Resolution.UNRESOLVED:
                yield self.emit(visit, incidence, record, None, "unresolved")
            elif record.resolution is Resolution.UNCERTAIN:
                if self.policy.uncertainty == "resolved_only":
                    yield self.emit(
                        visit, incidence, record, None, "uncertain_excluded"
                    )
                else:
                    yield self.emit(visit, incidence, record, None, "candidates_opened")
                    for ordinal in incidence.choice_ordinals:
                        if not self.reserve():
                            return
                        self.candidates += 1
                        yield self.emit(
                            visit, incidence, record, record.candidates[ordinal], None
                        )
                        if self.halted:
                            return
            else:
                yield self.emit(visit, incidence, record, record.selected, None)
            if self.halted:
                return

    def result(self):
        boundary = any(v.depth == self.budget.max_depth for v in self.visits)
        return TraversalResultV1(
            self.index.binding,
            self.algorithm,
            self.policy,
            self.budget,
            self.seeds,
            self.target,
            tuple(self.visits),
            tuple(self.steps),
            TraversalCountersV1(
                self.raw_count,
                len(self.seeds),
                len(self.best),
                len(self.visits),
                len(self.expanded_nodes),
                self.expanded,
                self.completed,
                self.occurrences,
                self.candidates,
                len(self.steps),
            ),
            "target_found"
            if self.found
            else "resource_limit"
            if self.stopped
            else "depth_scope_exhausted"
            if boundary
            else "frontier_exhausted",
            not self.halted,
            boundary,
            self.stopped,
        )


def _bfs(index, seeds, raw_count, policy, budget, *, target=None):
    state = _SearchState(index, seeds, raw_count, policy, budget, "bfs", target)
    queue = deque(range(len(state.visits)))
    while queue and not state.halted:
        visit = state.visits[queue.popleft()]
        if not state.start(visit):
            continue
        for step in state.events(visit):
            if step.to_visit is not None:
                queue.append(step.to_visit)
            if state.halted:
                break
        if not state.halted:
            state.completed += 1
    return state.result()


def _dfs(index, seeds, raw_count, policy, budget):
    state = _SearchState(index, seeds, raw_count, policy, budget, "dfs")
    stack = []
    if state.start(state.visits[0]):
        stack.append(state.events(state.visits[0]))
    while stack and not state.halted:
        step = next(stack[-1], None)
        if state.halted:
            break
        if step is None:
            state.completed += 1
            stack.pop()
        elif step.to_visit is not None:
            child = state.visits[step.to_visit]
            if state.start(child):
                stack.append(state.events(child))
    return state.result()


def breadth_first_v1(
    scope: a.AdmissionScopeV1,
    admission: a.AdmissionHandleV1,
    index: AdjacencyIndexV1,
    start: SourceID,
    *,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
) -> TraversalResultV1:
    a._source_id(start)
    return expand_neighborhood_v1(
        scope, admission, index, (start,), policy=policy, budget=budget
    )


def expand_neighborhood_v1(
    scope: a.AdmissionScopeV1,
    admission: a.AdmissionHandleV1,
    index: AdjacencyIndexV1,
    seeds: tuple[SourceID, ...],
    *,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
) -> TraversalResultV1:
    """Atomic issued multi-source BFS; raw seed limit applies before deduplication."""
    a._exact(policy, TraversalPolicyV1)
    a._exact(budget, TraversalBudgetV1)
    a._exact(seeds, tuple)
    with a._result_build(scope, admission, index):
        if len(seeds) > budget.max_seeds:
            raise ValueError("Raw seed count exceeds max_seeds")
        effective = {}
        for seed in seeds:
            a._source_id(seed)
            if seed not in index.node_by_id:
                raise ValueError("Seed is absent from admitted node inventory")
            effective[seed] = None
        if len(effective) > budget.max_discovered_nodes:
            raise ValueError("Effective seeds exceed node capacity")
        result = _bfs(index, tuple(effective), len(seeds), policy, budget)
        a._publish_result(scope, admission, index, result)
        return result


def depth_first_v1(
    scope: a.AdmissionScopeV1,
    admission: a.AdmissionHandleV1,
    index: AdjacencyIndexV1,
    start: SourceID,
    *,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
) -> TraversalResultV1:
    """Single-source cursor DFS with immutable strictly shallower reopenings."""
    a._exact(policy, TraversalPolicyV1)
    a._exact(budget, TraversalBudgetV1)
    with a._result_build(scope, admission, index):
        _single_query(index, start, budget)
        result = _dfs(index, (start,), 1, policy, budget)
        a._publish_result(scope, admission, index, result)
        return result


def _single_query(index, source, budget, target=None):
    if budget.max_seeds < 1:
        raise ValueError("Raw seed count exceeds max_seeds")
    for node in (source,) if target is None else (source, target):
        a._source_id(node)
        if node not in index.node_by_id:
            raise ValueError("Query node is absent from admitted node inventory")
    if budget.max_discovered_nodes < 1:
        raise ValueError("Effective seed exceeds node capacity")


@dataclass(frozen=True, slots=True)
class PathWitnessV1:
    node_ids: tuple[SourceID, ...]
    step_ordinals: tuple[int, ...]
    uncertainty: Literal["resolved_static", "contains_candidates"]

    def __post_init__(self):
        a._exact(self.node_ids, tuple)
        a._exact(self.step_ordinals, tuple)
        _enum(self.uncertainty, ("resolved_static", "contains_candidates"))
        for node in self.node_ids:
            a._source_id(node)
        previous = -1
        for ordinal in self.step_ordinals:
            a._limit(ordinal)
            if ordinal <= previous:
                raise ValueError("Witness event ordinals must be strictly increasing")
            previous = ordinal
        if not self.node_ids or len(self.node_ids) != len(self.step_ordinals) + 1:
            raise ValueError("Witness node/hop count mismatch")
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("Minimum-hop witness cannot repeat a node")
        if not self.step_ordinals and self.uncertainty != "resolved_static":
            raise ValueError("Zero-hop witness contains no candidate choices")

    @property
    def hop_count(self) -> int:
        return len(self.step_ordinals)


def _witness_from_trace(trace):
    # Target-found invariant provides the final discovery visit without a scan.
    current = trace.steps[-1].to_visit if trace.steps else 0
    nodes, ordinals = [], []
    contains_candidates = False
    while True:
        visit = trace.visits[current]
        nodes.append(visit.node_id)
        if visit.parent_step is None:
            break
        step = trace.steps[visit.parent_step]
        ordinals.append(step.ordinal)
        contains_candidates |= step.resolution is Resolution.UNCERTAIN
        current = step.from_visit
    return PathWitnessV1(
        tuple(reversed(nodes)),
        tuple(reversed(ordinals)),
        "contains_candidates" if contains_candidates else "resolved_static",
    )


@dataclass(frozen=True, slots=True)
class ShortestPathResultV1:
    """Value wrapper; only its ORIGINAL scope-issued trace authorizes joins.

    One max_results slot owns the trace. Release using
    release_traversal_result_v1(scope, admission, result.trace). A copied wrapper
    does not register a copied trace or transfer admission authority.
    """

    status: Literal["found", "not_found_within_scope", "truncated"]
    witness: PathWitnessV1 | None
    trace: TraversalResultV1

    def __post_init__(self):
        _enum(self.status, ("found", "not_found_within_scope", "truncated"))
        a._exact(self.trace, TraversalResultV1)
        if self.trace.algorithm != "bfs" or self.trace.query_target is None:
            raise ValueError("Minimum-hop result requires a queried BFS trace")
        if self.witness is not None:
            a._exact(self.witness, PathWitnessV1)
        expected = (
            "found"
            if self.trace.termination == "target_found"
            else "not_found_within_scope"
            if self.trace.scope_exhausted
            else "truncated"
        )
        if self.status != expected:
            raise ValueError("Minimum-hop status contradicts trace termination")
        if self.status == "found":
            if self.witness != _witness_from_trace(self.trace):
                raise ValueError("Witness contradicts exact retained parent events")
        elif self.witness is not None:
            raise ValueError("Only found results may contain a witness")


def minimum_hop_path_v1(
    scope: a.AdmissionScopeV1,
    admission: a.AdmissionHandleV1,
    index: AdjacencyIndexV1,
    source: SourceID,
    target: SourceID,
    *,
    policy: TraversalPolicyV1,
    budget: TraversalBudgetV1,
) -> ShortestPathResultV1:
    """Minimize hops under the selected policy, not uncertainty or runtime risk."""
    a._exact(policy, TraversalPolicyV1)
    a._exact(budget, TraversalBudgetV1)
    with a._result_build(scope, admission, index):
        a._source_id(target)
        _single_query(index, source, budget, target)
        trace = _bfs(index, (source,), 1, policy, budget, target=target)
        witness = (
            _witness_from_trace(trace) if trace.termination == "target_found" else None
        )
        status = (
            "found"
            if witness is not None
            else "not_found_within_scope"
            if trace.scope_exhausted
            else "truncated"
        )
        result = ShortestPathResultV1(status, witness, trace)
        # Construct and validate the wrapper/witness BEFORE trace publication.
        a._publish_result(scope, admission, index, trace)
        return result
