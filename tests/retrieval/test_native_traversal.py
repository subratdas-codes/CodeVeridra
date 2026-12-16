"""M3 behavior at the real M2/S6 boundary and common minimum-cover primitives."""

from contextlib import contextmanager
from dataclasses import fields
from unittest.mock import Mock

import pytest

from src.knowledge_graph import admission as a
from src.knowledge_graph.adjacency import IndexLimitsV1
from src.knowledge_graph.consumer_contract import (
    LocationV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_traversal as m
from src.retrieval.native_contracts import BaseEvent, BaseRequest, CommonInput, Window
from src.schemas.graph import RelationKind as K
from src.schemas.graph import Resolution
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)
from tests.retrieval.test_native_adapter import admitted, chunk, issued


@pytest.fixture(scope="module")
def calls():
    return build(
        producers(
            [
                (
                    "app.py",
                    "from lib import send\n\ndef main():\n    send()\n    send()\n",
                ),
                ("lib.py", "# library\n\n\ndef send():\n    send()\n"),
            ]
        )
    )


@pytest.fixture(scope="module")
def imports():
    return build(
        producers(
            [
                ("app.py", "import pkg\nimport missing\n"),
                ("one/pkg.py", ""),
                ("two/pkg/leaf.py", ""),
            ],
            config=configuration(roots=("one", "two")),
        )
    )


def fid(graph, path):
    return graph.content.revision.to_shared().file_id_for(path)


def symbol(graph, name):
    (item,) = [s for s in graph.content.symbols if s.qualified_name == name]
    return item.symbol_id


def options(args, seed, **changes):
    return (
        args
        | {
            "seeds": (seed,),
            "index_limits": IndexLimitsV1(),
            "policy": TraversalPolicyV1(),
            "budget": TraversalBudgetV1(1, 8, 32, 32, 2),
        }
        | changes
    )


@contextmanager
def project(graph, seed, **changes):
    with issued(graph) as args:
        projection, resources = m.execute_common_traversal_and_project(
            **options(args, seed, **changes)
        )
        try:
            yield projection, resources
        finally:
            m.cleanup_m3_resources(resources)


@pytest.mark.parametrize(
    "direction,seed_name,expected",
    [
        (
            "forward",
            "main",
            [
                ("discovered", "app.py", 4, "lib.py", 4, "send"),
                ("already_discovered", "app.py", 5, "lib.py", 4, "send"),
            ],
        ),
        (
            "reverse",
            "send",
            [
                ("discovered", "app.py", 4, "app.py", 3, "main"),
                ("already_discovered", "app.py", 5, "app.py", 3, "main"),
                ("self_loop", "lib.py", 5, "lib.py", 4, "send"),
            ],
        ),
        ("forward", "send", [("self_loop", "lib.py", 5, "lib.py", 4, "send")]),
    ],
)
def test_exact_call_and_destination_coordinates(calls, direction, seed_name, expected):
    """Resolve exact site and symbol anchors, including repeated visits and the recursive call."""
    seed = symbol(calls, seed_name)
    slots = {f.file_id: i for i, f in enumerate(calls.content.files)}
    with project(calls, seed, policy=TraversalPolicyV1(direction=direction)) as (p, _):
        rows = [
            (e, b)
            for e, b in zip(p.event_records, p.common_input.events, strict=True)
            if e.identity[0] is K.CALLS
        ]
        for (e, b), (outcome, path, line, dest_path, dest_line, dest_name) in zip(
            rows, expected, strict=True
        ):
            site, definition = b.requests
            assert e.outcome == outcome and e.walk_direction == direction
            assert e.walked_from_id == seed and e.walked_destination_id == symbol(
                calls, dest_name
            )
            assert e.resolution is Resolution.RESOLVED
            assert site == BaseRequest(
                e.event,
                "site",
                None,
                slots[fid(calls, path)],
                LocationV1(fid(calls, path), line, line),
            )
            assert definition == BaseRequest(
                e.event,
                "destination_definition",
                symbol(calls, dest_name),
                slots[fid(calls, dest_path)],
                LocationV1(fid(calls, dest_path), dest_line, dest_line),
            )
            assert e.physical_site == site.span and b.definition_state == "requested"
            assert (e.to_visit is not None) == (outcome == "discovered")


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_defines_occurrence_and_destination_roles(calls, direction):
    """DEFINES identifies the original symbol in either direction; the reverse destination is a file."""
    file = fid(calls, "app.py")
    main = symbol(calls, "main")
    seed = file if direction == "forward" else main
    with project(calls, seed, policy=TraversalPolicyV1(direction, (K.DEFINES,))) as (
        p,
        _,
    ):
        ((e, b),) = [
            (e, b)
            for e, b in zip(p.event_records, p.common_input.events, strict=True)
            if e.identity[0] is K.DEFINES
        ]
        assert e.definition_symbol_id == main
        site, occurrence, *dest = b.requests
        assert site.span == e.physical_site
        anchor = LocationV1(file, 3, 3)
        assert occurrence == BaseRequest(
            e.event, "occurrence_definition", main, 0, anchor
        )
        assert dest == (
            [BaseRequest(e.event, "destination_definition", main, 0, anchor)]
            if direction == "forward"
            else []
        )
        assert (b.definition_state, e.walked_destination_id) == (
            ("requested", main) if direction == "forward" else ("file_endpoint", file)
        )


def test_issued_trace_once_and_complete(calls, monkeypatch):
    """Count one real BFS and one site join per ordinal; rejoin every returned reference."""
    expand = Mock(wraps=m.expand_neighborhood_v1)
    join = Mock(wraps=m.get_traversal_event_site_v1)
    monkeypatch.setattr(m, "expand_neighborhood_v1", expand)
    monkeypatch.setattr(m, "get_traversal_event_site_v1", join)
    main = symbol(calls, "main")
    with project(
        calls,
        main,
        seeds=(main, main),
        chunks=(chunk(fid(calls, "app.py"), "    send()\n", 4, 4),),
    ) as (p, r):
        expand.assert_called_once()
        result = r.result
        assert result is p.live_trace.result
        assert result.binding == r.index.binding
        assert (
            result.seeds,
            result.termination,
            result.scope_exhausted,
            result.depth_boundary_reached,
            result.stopped_by,
        ) == ((main,), "depth_scope_exhausted", True, True, ())
        assert (
            result.counters.input_seeds,
            result.counters.effective_seeds,
            result.counters.retained_steps,
        ) == (2, 1, 2)
        assert join.call_count == 2
        assert [len(bucket) for bucket in p.common_input.buckets] == [1, 0]
        assert {f.name for f in fields(p)} == {
            "live_trace",
            "common_input",
            "event_records",
            "inventory",
        }
        assert {f.name for f in fields(p.common_input)} == {"events", "buckets"}
        for i, (ref, e, b, step) in enumerate(
            zip(
                p.live_trace.refs,
                p.event_records,
                p.common_input.events,
                result.steps,
                strict=True,
            )
        ):
            assert ref is join.call_args_list[i].args[2]
            assert ref.result is result and ref.step_ordinal == e.event == b.event == i
            j = a.get_traversal_event_site_v1(
                r.admission.scope,
                r.admission.handle,
                ref,
                expected_binding=result.binding,
            )
            for name in (
                "identity",
                "candidate_ordinal",
                "native_source_id",
                "native_target_id",
                "walk_direction",
                "walked_from_id",
                "walked_destination_id",
                "resolution",
                "outcome",
            ):
                assert getattr(e, name) == getattr(j.choice, name)
            v = result.visits[step.from_visit]
            assert (
                e.from_visit,
                e.to_visit,
                e.seed_id,
                e.from_depth,
                e.physical_site,
            ) == (step.from_visit, step.to_visit, v.seed_id, v.depth, j.site.site)


def test_candidate_inventory_and_unresolved(imports):
    """Keep fileless candidate ordinal 1 and all three visits to the same shared-omitted occurrence."""
    file = fid(imports, "app.py")
    policy = TraversalPolicyV1(kinds=(K.IMPORTS,), uncertainty="explore_candidates")
    with project(imports, file, policy=policy) as (p, _):
        assert [
            (e.outcome, e.candidate_ordinal, e.walked_destination_id)
            for e in p.event_records
        ] == [
            ("candidates_opened", None, None),
            ("discovered", 0, fid(imports, "one/pkg.py")),
            ("unavailable_endpoint", 1, None),
            ("unresolved", None, None),
        ]
        assert [b.definition_state for b in p.common_input.events] == [
            "no_walked_endpoint",
            "uncertain",
            "no_walked_endpoint",
            "no_walked_endpoint",
        ]
        assert [tuple(q.role for q in b.requests) for b in p.common_input.events] == [
            ("site",)
        ] * 4
        omitted, projected = p.inventory
        assert (
            omitted.identity,
            omitted.projection,
            omitted.nonrepresentable_reasons,
            omitted.seen_events,
        ) == ((K.IMPORTS, file, 0), "shared_omitted", ("fileless_targets",), (0, 1, 2))
        assert (projected.identity, projected.projection, projected.seen_events) == (
            (K.IMPORTS, file, 1),
            "projected",
            (3,),
        )


def test_reverse_preserves_original_candidate_one():
    """Reverse incidence retains its native alternative ordinal even when it is the only examined candidate."""
    g = build(
        producers(
            [("one/app.py", "import app\n"), ("two/app.py", "")],
            config=configuration(roots=("one", "two")),
        )
    )
    seed = fid(g, "two/app.py")
    with project(
        g, seed, policy=TraversalPolicyV1("reverse", (K.IMPORTS,), "explore_candidates")
    ) as (p, _):
        opening, candidate = p.event_records
        assert (
            opening.outcome,
            opening.candidate_ordinal,
            opening.walked_destination_id,
        ) == ("candidates_opened", None, None)
        assert (
            candidate.candidate_ordinal,
            candidate.walk_direction,
            candidate.native_target_id,
            candidate.walked_destination_id,
        ) == (1, "reverse", seed, fid(g, "one/app.py"))
        assert p.common_input.events[1].definition_state == "uncertain"


@pytest.mark.parametrize(
    "kind,outcomes",
    [
        (K.CALLS, ("kind_excluded", "kind_excluded")),
        (K.IMPORTS, ("uncertain_excluded", "unresolved")),
    ],
)
def test_exclusions_preserve_sites(imports, kind, outcomes):
    """Policy-excluded occurrences retain their actual sites and offer no selection requests."""
    with project(
        imports, fid(imports, "app.py"), policy=TraversalPolicyV1(kinds=(kind,))
    ) as (p, _):
        assert tuple(e.outcome for e in p.event_records) == outcomes
        assert [e.physical_site.start_line for e in p.event_records] == [1, 2]
        excluded = [
            b for b in p.common_input.events if b.disposition == "policy_excluded"
        ]
        assert [(b.outcome, b.definition_state, b.requests) for b in excluded] == [
            (o, "excluded", ()) for o in outcomes if o.endswith("excluded")
        ]


def test_node_budget_keeps_endpoint(calls):
    """A blocked discovery keeps its destination and stop reason with zero eligible requests."""
    with project(
        calls, symbol(calls, "main"), budget=TraversalBudgetV1(1, 1, 8, 8, 1)
    ) as (p, r):
        (e,) = p.event_records
        (b,) = p.common_input.events
        assert (e.outcome, e.to_visit, e.walked_destination_id) == (
            "node_budget_blocked",
            None,
            symbol(calls, "send"),
        )
        assert (b.disposition, b.definition_state, b.requests) == (
            "node_limit",
            "excluded",
            (),
        )
        assert (
            r.result.termination,
            r.result.stopped_by,
            r.result.scope_exhausted,
        ) == ("resource_limit", ("max_discovered_nodes",), False)


@pytest.mark.parametrize(
    "depth,steps,termination,stops",
    [
        (0, 8, "depth_scope_exhausted", ()),
        (1, 0, "resource_limit", ("max_retained_steps",)),
    ],
)
def test_zero_events_preserve_termination(calls, depth, steps, termination, stops):
    """Return a complete zero-step projection and preserve the precise exhaustion or limit reason."""
    with project(
        calls, symbol(calls, "main"), budget=TraversalBudgetV1(depth, 8, 8, steps, 1)
    ) as (p, r):
        assert r.result.termination == termination and r.result.stopped_by == stops
        assert r.result.counters.retained_steps == 0
        assert p.event_records == p.common_input.events == p.live_trace.refs == ()
        assert [row.identity for row in p.inventory] == [
            row.identity for row in calls.content.records
        ]
        assert len(p.inventory) > 0 and all(
            row.seen_events == () for row in p.inventory
        )


def test_replay_association_and_substitution(calls):
    """Replay joins the owned producer and validates the offered chunks; caller-supplied tables have no input slot."""
    seed = symbol(calls, "main")
    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(calls))
    with issued(calls) as args:
        opts = options(args, seed, candidate=candidate)
        p, r = m.execute_common_traversal_and_project(**opts)
        try:
            assert (
                a.lookup_issued_admission_v1(
                    r.admission.scope, r.admission.handle
                ).basis
                == "independent_replay"
            )
            assert len(p.event_records) == 2
            # Same artifact and binding, different trusted receipt and chunk inventory.
            with (
                issued(calls) as foreign,
                admitted(
                    foreign, chunks=(chunk(fid(calls, "lib.py"), "# library\n"),)
                ) as (foreign_corpus, foreign_resources),
            ):
                assert len(foreign_corpus.chunks) == 1
                assert p.common_input.buckets == ((), ())
                for keyword, substitute in (
                    ("validated_corpus", foreign_corpus),
                    ("m2_resources", foreign_resources),
                ):
                    with pytest.raises(TypeError, match=keyword):
                        m.execute_common_traversal_and_project(
                            **opts, **{keyword: substitute}
                        )
                assert (
                    a.lookup_issued_admission_v1(
                        foreign_resources.scope, foreign_resources.handle
                    ).binding
                    == r.result.binding
                )
        finally:
            m.cleanup_m3_resources(r)
        with pytest.raises(ValueError, match="text differs"):
            m.execute_common_traversal_and_project(
                **(opts | {"chunks": (chunk(fid(calls, "app.py"), "forged"),)})
            )
        with issued(calls) as foreign, pytest.raises(a.AdmissionError, match="receipt"):
            m.execute_common_traversal_and_project(
                **(opts | {"produced": foreign["produced"]})
            )


def test_released_and_foreign_references(calls):
    """Foreign scopes, released results and invalidated handles cannot join M3's issued reference."""
    seed = symbol(calls, "main")
    with issued(calls) as args, issued(calls) as foreign:
        p, r = m.execute_common_traversal_and_project(**options(args, seed))
        _, other = m.execute_common_traversal_and_project(**options(foreign, seed))
        ref = p.live_trace.refs[0]
        try:
            with pytest.raises(a.AdmissionError):
                a.get_traversal_event_site_v1(
                    other.admission.scope,
                    other.admission.handle,
                    ref,
                    expected_binding=r.result.binding,
                )
        finally:
            m.cleanup_m3_resources(other)
        m.cleanup_m3_resources(r)
        with pytest.raises(a.AdmissionError):
            a.get_traversal_event_site_v1(
                r.admission.scope,
                r.admission.handle,
                ref,
                expected_binding=r.result.binding,
            )
        with pytest.raises(a.AdmissionError):
            a.lookup_issued_admission_v1(r.admission.scope, r.admission.handle)
        assert a.get_producer_output_v1(args["authority"], args["produced"]) is calls


@pytest.mark.parametrize(
    "phase,expected",
    [
        ("index", ["scope"]),
        ("expand", ["index", "scope"]),
        ("join", ["result", "index", "scope"]),
    ],
)
def test_entry_interruption_releases_acquired_resources(
    calls, monkeypatch, phase, expected
):
    """Interrupt each acquisition stage or site join and observe real releases in dependency order."""
    order = []
    primary = KeyboardInterrupt(phase)

    def interrupt(*args, **kwargs):
        raise primary

    def instrument(patch, attr, label):
        original = getattr(m, attr)

        def release(*args):
            original(*args)
            order.append(label)

        patch.setattr(m, attr, release)

    with issued(calls) as args:
        opts = options(args, symbol(calls, "main"))
        with monkeypatch.context() as patch:
            for attr, label in (
                ("release_traversal_result_v1", "result"),
                ("release_adjacency_index_v1", "index"),
                ("cleanup_m2_resources", "scope"),
            ):
                instrument(patch, attr, label)
            patch.setattr(
                m,
                {
                    "index": "build_adjacency_index_v1",
                    "expand": "expand_neighborhood_v1",
                    "join": "get_traversal_event_site_v1",
                }[phase],
                interrupt,
            )
            with pytest.raises(KeyboardInterrupt) as caught:
                m.execute_common_traversal_and_project(**opts)
        assert caught.value is primary and order == expected
        p, r = m.execute_common_traversal_and_project(**opts)
        assert len(p.event_records) == 2
        m.cleanup_m3_resources(r)


@pytest.mark.parametrize("fail_projection", [True, False])
def test_cleanup_notes_and_primary_identity(calls, monkeypatch, fail_projection):
    """All secondary failures are attached in release order even when cleanup is interrupted."""
    problem = ValueError("projection")
    failures = [
        KeyboardInterrupt("result"),
        RuntimeError("index"),
        RuntimeError("scope"),
    ]
    order = []

    def fail_join(*args, **kwargs):
        raise problem

    def track_release(patch, attr, error):
        original = getattr(m, attr)

        def release(*args):
            original(*args)
            order.append(str(error))
            raise error

        patch.setattr(m, attr, release)

    with issued(calls) as args:
        opts = options(args, symbol(calls, "main"))
        with monkeypatch.context() as patch:
            for attr, error in zip(
                (
                    "release_traversal_result_v1",
                    "release_adjacency_index_v1",
                    "cleanup_m2_resources",
                ),
                failures,
                strict=True,
            ):
                track_release(patch, attr, error)
            primary = problem if fail_projection else failures[0]
            if fail_projection:
                patch.setattr(m, "get_traversal_event_site_v1", fail_join)
                with pytest.raises(ValueError) as caught:
                    m.execute_common_traversal_and_project(**opts)
            else:
                _, r = m.execute_common_traversal_and_project(**opts)
                assert order == []
                with pytest.raises(KeyboardInterrupt) as caught:
                    m.cleanup_m3_resources(r)
        assert caught.value is primary and order == ["result", "index", "scope"]
        notes = [
            f"{stage} also failed: {err!r}"
            for stage, err in zip(
                ("result release", "index release", "scope close"),
                failures,
                strict=True,
            )
        ]
        assert primary.__notes__ == (notes if fail_projection else notes[1:])
        assert a.get_producer_output_v1(args["authority"], args["produced"]) is calls


FILE = "a" * 32


def window(i, start, end, file=FILE):
    return Window(f"{i:032x}", LocationV1(file, start, end))


def test_cover_containment_and_ties():
    """Use full physical containment and stable start/ID tie breaking, independent of bucket order."""
    winner = window(1, 2, 5)
    rows = (
        window(9, 1, 8),
        window(3, 3, 6),
        window(2, 2, 5),
        window(4, 3, 4),
        winner,
        window(5, 3, 5, "b" * 32),
    )
    for order in (rows, tuple(reversed(rows))):
        assert m._find_minimum_cover(LocationV1(FILE, 3, 5), order) == winner
    assert m._find_minimum_cover(LocationV1(FILE, 8, 8), (window(1, 1, 5),)) is None


@pytest.mark.parametrize(
    "budget,statuses,ranks",
    [
        (
            0,
            (
                "selection_budget_excluded",
                "selection_budget_excluded",
                "missing_cover",
                "selection_budget_excluded",
            ),
            (),
        ),
        (
            1,
            ("selected", "selection_budget_excluded", "missing_cover", "selected"),
            (1,),
        ),
        (2, ("selected", "selected", "missing_cover", "selected"), (1, 2)),
    ],
)
def test_budget_and_repeated_links(budget, statuses, ranks):
    """Exhausting capacity preserves missing-cover diagnostics and links back to an existing rank."""
    first, second = window(1, 1, 5), window(2, 9, 10)
    events = []
    for i, line in enumerate((3, 9, 8, 4)):
        q = BaseRequest(i, "site", None, 0, LocationV1(FILE, line, line))
        events.append(
            BaseEvent(i, "unresolved", "eligible", "no_walked_endpoint", (q,))
        )
    links, ranked = m._build_links_and_ranking(
        CommonInput(((second, first),), tuple(events)), budget
    )
    assert tuple(r.rank for r in ranked) == ranks
    assert tuple(link.request for link in links) == tuple(e.requests[0] for e in events)
    assert tuple(link.status for link in links) == statuses
    assert tuple(link.best for link in links) == (first, second, None, first)
    assert tuple(link.rank for link in links) == (
        1 if budget else None,
        2 if budget == 2 else None,
        None,
        1 if budget else None,
    )


class DerivedInt(int):
    """Check exact integer type at the budget boundary."""


@pytest.mark.parametrize("invalid", [True, DerivedInt(1), -1, 1.0, None])
def test_invalid_selection_budget(invalid):
    """Reject invalid budgets even for a completely empty input."""
    with pytest.raises(ValueError, match="budget"):
        m._build_links_and_ranking(CommonInput((), ()), invalid)


@pytest.mark.parametrize("invalidated", ["admission", "result"])
def test_revocation_during_entry_fails_closed(calls, monkeypatch, invalidated):
    """Revoke a genuine dependency immediately before use, retaining the original S6 error."""
    with issued(calls) as args:
        opts = options(args, symbol(calls, "main"))
        captured = []
        if invalidated == "admission":
            original = m.build_adjacency_index_v1

            def revoke(scope, handle, **kwargs):
                a.invalidate_admission_v1(scope, handle)
                try:
                    return original(scope, handle, **kwargs)
                except a.AdmissionError as exc:
                    captured.append(exc)
                    raise

            operation = "build_adjacency_index_v1"
        else:
            original = m.get_traversal_event_site_v1

            def revoke(scope, handle, ref, **kwargs):
                a.release_traversal_result_v1(scope, handle, ref.result)
                # Admission is still live. Only this result was revoked.
                assert (
                    a.lookup_issued_admission_v1(scope, handle).binding
                    == opts["expected_binding"]
                )
                try:
                    return original(scope, handle, ref, **kwargs)
                except a.AdmissionError as exc:
                    captured.append(exc)
                    raise

            operation = "get_traversal_event_site_v1"
        with monkeypatch.context() as patch:
            patch.setattr(m, operation, revoke)
            with pytest.raises(a.AdmissionError) as caught:
                m.execute_common_traversal_and_project(**opts)
        assert captured == [caught.value] and captured[0] is caught.value
        if invalidated == "result":
            (note,) = caught.value.__notes__
            assert "result release" in note and "AdmissionError" in note
        p, r = m.execute_common_traversal_and_project(**opts)
        assert len(p.event_records) == 2
        m.cleanup_m3_resources(r)


def test_guarded_call_offers_only_topology():
    """A real guarded call and an excluded definition yield only common topology requests."""
    graph = build(
        producers([("app.py", "def target(): pass\nif enabled:\n    target()\n")])
    )
    with project(graph, fid(graph, "app.py")) as (p, _):
        excluded, call = p.common_input.events
        assert excluded.outcome == "kind_excluded" and excluded.requests == ()
        assert call.outcome == "discovered"
        assert [(q.role, q.span.start_line) for q in call.requests] == [
            ("site", 3),
            ("destination_definition", 1),
        ]
        assert {f.name for f in fields(call)} == {
            "event",
            "outcome",
            "disposition",
            "definition_state",
            "requests",
        }
        assert all(type(q) is BaseRequest for q in call.requests)
