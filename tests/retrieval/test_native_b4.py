"""B4 projection uses live S6 evidence; matched selectors consume only detached records."""

from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import Mock

import pytest

from src.knowledge_graph import admission as s6
from src.knowledge_graph.consumer_contract import LocationV1
from src.knowledge_graph.traversal import TraversalBudgetV1, TraversalPolicyV1
from src.retrieval import native_b4 as b4
from src.retrieval.native_b3 import select_b3_chunks
from src.retrieval.native_contracts import (
    CommonInput,
    GuardEvent,
    GuardInput,
    LiveTrace,
)
from src.retrieval.native_traversal import (
    cleanup_m3_resources,
    execute_common_traversal_and_project,
)
from src.schemas.graph import RelationKind
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)
from tests.retrieval.test_native_adapter import chunk, issued
from tests.retrieval.test_native_traversal import fid, options, symbol


@contextmanager
def live(graph, seed, **changes):
    with issued(graph) as args:
        projection, resources = execute_common_traversal_and_project(
            **options(args, seed, **changes)
        )
        try:
            yield (
                projection,
                resources,
                {
                    "produced": args["produced"],
                    "expected_binding": args["expected_binding"],
                },
            )
        finally:
            cleanup_m3_resources(resources)


@pytest.fixture(scope="module")
def guarded():
    return build(
        producers(
            [
                (
                    "app.py",
                    "from lib import send\nif enabled:\n    send()\n    send()\n",
                ),
                ("lib.py", "def send(): pass\n"),
            ]
        )
    )


def batch(graph):
    app, lib = fid(graph, "app.py"), fid(graph, "lib.py")
    return (
        chunk(app, "    send()\n    send()\n", 3, 4),
        chunk(app, "if enabled:\n", 2, 2),
        chunk(lib, "def send(): pass\n"),
    )


def test_nested_unicode_headers_and_transitions(monkeypatch):
    text = (
        "from lib import send\r\ndef main():\r\n    if (\r\n        caf\u00e9\r\n    ):\r\n"
        "        if pr\u00eat:\r\n            send()\r\n        elif autre:\r\n            send()\r\n"
        "        else:\r\n            send()\r\n"
    )
    graph = build(producers([("app.py", text), ("lib.py", "def send(): pass\n")]))
    app = fid(graph, "app.py")
    with live(graph, symbol(graph, "main")) as (p, r, auth):
        spy = Mock(wraps=s6.get_traversal_event_evidence_v1)
        monkeypatch.setattr(s6, "get_traversal_event_evidence_v1", spy)
        guards, details = b4.project_b4_guards(p, r, **auth)
        assert len(details) == spy.call_count == 3
        for i, call in enumerate(spy.call_args_list):
            assert call.args[2] is p.live_trace.refs[i]
            assert (
                call.kwargs["expected_choice"].identity == p.event_records[i].identity
            )
        assert [d.call_source.span.start_line for d in details] == [7, 9, 11]
        for detail in details:
            assert (
                detail.native_target_text,
                detail.call_source.text,
                detail.callee.text,
                detail.selector_text,
            ) == ("send()", "send()", "send", "send")
            assert detail.execution_context == "function_body"
            assert detail.producer_limitations == detail.verification_limitations == ()
        assert [
            [(g.condition[1], g.branch.value) for g in d.guards] for d in details
        ] == [
            [(0, "if_true"), (1, "if_true")],
            [(0, "if_true"), (1, "if_false"), (2, "if_true")],
            [(0, "if_true"), (1, "if_false"), (2, "if_false")],
        ]
        outer, inner, alternate = details[2].guards
        assert outer.header.text == "if (\r\n        caf\u00e9\r\n    ):"
        assert (
            inner.header.text == "if pr\u00eat:"
            and inner.header.span.end_byte_column == 17
        )
        assert (
            inner.transition.from_condition,
            inner.transition.next_condition,
            inner.transition.keyword,
            inner.transition.header.text,
        ) == ((app, 1), (app, 2), "elif", "elif autre:")
        assert (
            alternate.keyword,
            alternate.transition.keyword,
            alternate.transition.next_condition,
            alternate.transition.header.text,
        ) == ("elif", "else", None, "else:")
        assert [(q.role, q.position, q.span) for q in guards.events[2].requests] == [
            ("condition_header", 0, LocationV1(app, 3, 5)),
            ("condition_header", 1, LocationV1(app, 6, 6)),
            ("transition_header", 1, LocationV1(app, 8, 8)),
            ("condition_header", 2, LocationV1(app, 8, 8)),
            ("transition_header", 2, LocationV1(app, 10, 10)),
        ]
        # A transition and its next condition may offer the same chunk as two distinct links.
        no_windows = b4.select_b4_chunks(p.common_input, guards, selection_budget=4)
        assert [
            link.request
            for link in no_windows.diagnostics.links
            if link.request.event == 2
        ] == [
            p.common_input.events[2].requests[0],
            *guards.events[2].requests,
            *p.common_input.events[2].requests[1:],
        ]


def test_unknown_empty_and_guarded_unresolved():
    graph = build(
        producers(
            [("app.py", "outside()\nif flag:\n    f=lambda: hidden()\n    missing()\n")]
        )
    )
    with live(graph, fid(graph, "app.py")) as (p, r, auth):
        guards, details = b4.project_b4_guards(p, r, **auth)
        assert [e.outcome for e in p.event_records] == ["unresolved"] * 3
        assert [g.state for g in guards.events] == ["known_empty", "unknown", "known"]
        outside, anon, missing = details
        assert (
            anon.native_target_text,
            anon.execution_context,
            anon.producer_limitations,
            anon.verification_limitations,
        ) == (
            "hidden()",
            "unsupported_anonymous_scope",
            ("anonymous_scope",),
            ("anonymous_scope",),
        )
        assert anon.guards == outside.guards == ()
        assert (
            outside.execution_state == "known_empty"
            and anon.execution_state == "unknown"
        )
        assert missing.guards[0].header.text == "if flag:"


def test_fileless_and_candidate_opening_keep_original_choices(monkeypatch):
    graph = build(
        producers(
            [
                ("app.py", "if ok:\n    import pkg\n    import absent\n"),
                ("one/pkg.py", ""),
                ("two/pkg/leaf.py", ""),
            ],
            config=configuration(roots=("one", "two")),
        )
    )
    app = fid(graph, "app.py")
    with live(
        graph,
        app,
        policy=TraversalPolicyV1(
            kinds=(RelationKind.IMPORTS,), uncertainty="explore_candidates"
        ),
    ) as (p, r, auth):
        spy = Mock(wraps=s6.get_traversal_event_evidence_v1)
        monkeypatch.setattr(s6, "get_traversal_event_evidence_v1", spy)
        guards, details = b4.project_b4_guards(p, r, **auth)
        choices = [c.kwargs["expected_choice"] for c in spy.call_args_list]
        assert [(c.identity, c.candidate_ordinal, c.outcome) for c in choices] == [
            ((RelationKind.IMPORTS, app, 0), None, "candidates_opened"),
            ((RelationKind.IMPORTS, app, 0), 0, "discovered"),
            ((RelationKind.IMPORTS, app, 0), 1, "unavailable_endpoint"),
            ((RelationKind.IMPORTS, app, 1), None, "unresolved"),
        ]
        assert [d.native_target_text for d in details] == ["import pkg"] * 3 + [
            "import absent"
        ]
        assert [g.state for g in guards.events] == ["known"] * 4
        assert all(
            d.call_source is None and d.callee is None and d.selector_text is None
            for d in details
        )
        altered = replace(p.event_records[1], candidate_ordinal=1)
        with pytest.raises(ValueError, match="choice"):
            b4.project_b4_guards(
                replace(
                    p, event_records=(p.event_records[0], altered, *p.event_records[2:])
                ),
                r,
                **auth,
            )


def test_exclusions_never_join_or_fabricate(guarded, monkeypatch):
    with live(
        guarded, fid(guarded, "app.py"), budget=TraversalBudgetV1(1, 1, 12, 12, 1)
    ) as (p, r, auth):
        assert [e.outcome for e in p.event_records] == [
            "kind_excluded",
            "node_budget_blocked",
        ]
        forbidden = Mock(side_effect=AssertionError("Full join for an excluded event"))
        monkeypatch.setattr(s6, "get_traversal_event_evidence_v1", forbidden)
        guards, details = b4.project_b4_guards(p, r, **auth)
        forbidden.assert_not_called()
        assert guards.events == (
            GuardEvent(0, "excluded", ()),
            GuardEvent(1, "excluded", ()),
        )
        assert details == ()


@pytest.mark.parametrize(
    "cap,expected_b3,expected_b4",
    [(0, (), ()), (2, (0, 2), (0, 1)), (3, (0, 2), (0, 1, 2))],
)
def test_matched_after_cleanup(guarded, cap, expected_b3, expected_b4, monkeypatch):
    chunks = batch(guarded)
    with live(guarded, fid(guarded, "app.py"), chunks=chunks) as (p, r, auth):
        guards, _ = b4.project_b4_guards(p, r, **auth)
    common = p.common_input
    left = Mock(wraps=b4.select_b3_chunks)
    right = Mock(wraps=b4.select_b4_chunks)
    monkeypatch.setattr(b4, "select_b3_chunks", left)
    monkeypatch.setattr(b4, "select_b4_chunks", right)
    b3, result = b4.select_matched_chunks(common, guards, selection_budget=cap)
    left.assert_called_once_with(common, selection_budget=cap)
    right.assert_called_once_with(common, guards, selection_budget=cap)
    assert left.call_args.args[0] is right.call_args.args[0] is common
    assert [x.window.chunk_id for x in b3.ranked] == [
        chunks[i].chunk_id for i in expected_b3
    ]
    assert [x.window.chunk_id for x in result.ranked] == [
        chunks[i].chunk_id for i in expected_b4
    ]
    links = result.diagnostics.links
    assert [link.request.role for link in links] == [
        "site",
        "condition_header",
        "destination_definition",
    ] * 2
    for b3link, b4link in zip(
        b3.diagnostics.links, (links[0], links[2], links[3], links[5]), strict=True
    ):
        assert b3link.request is b4link.request
    expected_ranks = {0: [None, None, None], 2: [1, 2, None], 3: [1, 2, 3]}[cap] * 2
    assert [link.rank for link in links] == expected_ranks
    assert [link.status for link in links] == [
        "selection_budget_excluded" if rank is None else "selected"
        for rank in expected_ranks
    ]
    assert result.diagnostics.events == b3.diagnostics.events == common.events
    # Make guard metadata unreadable during the independent B3 invocation.
    with monkeypatch.context() as patch:
        patch.setattr(
            GuardInput,
            "events",
            property(lambda _: pytest.fail("B3 read guard metadata")),
        )
        assert select_b3_chunks(common, selection_budget=cap) == b3


def test_missing_guard_and_budget_excluded_definition(guarded):
    site, _, definition = batch(guarded)
    with live(guarded, fid(guarded, "app.py"), chunks=(site, definition)) as (
        p,
        r,
        auth,
    ):
        guards, _ = b4.project_b4_guards(p, r, **auth)
        links = b4.select_b4_chunks(
            p.common_input, guards, selection_budget=1
        ).diagnostics.links
        assert [
            (link.status, link.best.chunk_id if link.best else None) for link in links
        ] == [
            ("selected", site.chunk_id),
            ("missing_cover", None),
            ("selection_budget_excluded", definition.chunk_id),
        ] * 2


def test_no_guard_opportunities_match():
    graph = build(producers([("app.py", "missing()\n")]))
    app = fid(graph, "app.py")
    with live(graph, app, chunks=(chunk(app, "missing()\n"),)) as (p, r, auth):
        guards, _ = b4.project_b4_guards(p, r, **auth)
        assert guards.events == (GuardEvent(0, "known_empty", ()),)
        left, right = b4.select_matched_chunks(
            p.common_input, guards, selection_budget=1
        )
        assert len(left.ranked) == 1 and left.ranked == right.ranked
        assert left.diagnostics.links == right.diagnostics.links


def test_substituted_trace_and_foreign_resources(guarded):
    seed = fid(guarded, "app.py")
    with (
        live(guarded, seed) as (p, r, auth),
        live(guarded, seed) as (_, foreign, other),
    ):
        copied = replace(r.result)
        refs = tuple(
            s6.TraversalEventRefV1(copied, i) for i in range(len(copied.steps))
        )
        fake = replace(p, live_trace=LiveTrace(copied, refs))
        with pytest.raises(ValueError, match="original"):
            b4.project_b4_guards(fake, r, **auth)
        with pytest.raises(s6.AdmissionError, match="result"):
            b4.project_b4_guards(fake, replace(r, result=copied), **auth)
        with pytest.raises(s6.AdmissionError, match="result"):
            b4.project_b4_guards(p, replace(foreign, result=r.result), **other)
        with pytest.raises(ValueError, match="index"):
            b4.project_b4_guards(p, replace(r, index=foreign.index), **auth)
        with pytest.raises(ValueError, match="binding"):
            b4.project_b4_guards(
                p,
                r,
                **(
                    auth
                    | {
                        "expected_binding": replace(
                            auth["expected_binding"], fingerprint="0" * 64
                        )
                    }
                ),
            )


def test_released_zero_step_result_fails_with_live_admission(guarded):
    seed = fid(guarded, "app.py")
    with issued(guarded) as args:
        p, r = execute_common_traversal_and_project(
            **options(args, seed, budget=TraversalBudgetV1(0, 2, 2, 2, 1))
        )
        auth = {
            "expected_binding": args["expected_binding"],
            "produced": args["produced"],
        }
        assert b4.project_b4_guards(p, r, **auth) == (GuardInput(()), ())
        s6.release_traversal_result_v1(r.admission.scope, r.admission.handle, r.result)
        with pytest.raises(s6.AdmissionError, match="result"):
            b4.project_b4_guards(p, r, **auth)
        assert (
            s6.lookup_issued_admission_v1(r.admission.scope, r.admission.handle).binding
            == auth["expected_binding"]
        )
        with pytest.raises(s6.AdmissionError, match="result"):
            cleanup_m3_resources(r)
        assert s6.get_producer_output_v1(r.authority, args["produced"]) is guarded


@pytest.mark.parametrize(
    "ordinal, message", [(999, "matching condition"), (1, "authorized artifact")]
)
def test_site_history_and_condition_association(ordinal, message, monkeypatch):
    guarded = build(
        producers([("app.py", "if first:\n    send()\nif second:\n    send()\n")])
    )
    with live(guarded, fid(guarded, "app.py")) as (p, r, auth):
        first, *rest = p.event_records
        for changed, reason in [
            (
                replace(first, physical_site=LocationV1(first.identity[1], 50, 50)),
                "site",
            ),
            (replace(first, seed_id="0" * 32), "history"),
        ]:
            with pytest.raises(ValueError, match=reason):
                b4.project_b4_guards(
                    replace(p, event_records=(changed, *rest)), r, **auth
                )
        original = s6.get_traversal_event_evidence_v1

        def substitute_condition(*args, **kwargs):
            full = original(*args, **kwargs)
            ctx = full.occurrence.context
            (guard,) = ctx.execution_guards
            bad = replace(guard, condition=(guard.condition[0], ordinal))
            # Exercise the projection's inventory check with an otherwise well-formed guard.
            return replace(
                full,
                occurrence=replace(
                    full.occurrence,
                    context=replace(
                        ctx, lexical_guards=(bad,), execution_guards=(bad,)
                    ),
                ),
            )

        monkeypatch.setattr(s6, "get_traversal_event_evidence_v1", substitute_condition)
        with pytest.raises(ValueError, match=message):
            b4.project_b4_guards(p, r, **auth)


def test_reverse_guard_stays_at_native_call_site(guarded):
    seed = symbol(guarded, "send")
    with live(guarded, seed, policy=TraversalPolicyV1(direction="reverse")) as (
        p,
        r,
        auth,
    ):
        guards, details = b4.project_b4_guards(p, r, **auth)
        assert [detail.call_source.span.start_line for detail in details] == [3, 4]
        for detail in details:
            event = p.event_records[detail.event]
            assert event.walk_direction == "reverse" and event.native_target_id == seed
            (request,) = guards.events[detail.event].requests
            assert request.span == LocationV1(fid(guarded, "app.py"), 2, 2)
            assert request.file_slot == 0


def test_projection_rejects_wrong_inputs_and_swapped_join(guarded, monkeypatch):
    with live(guarded, fid(guarded, "app.py")) as (p, r, auth):
        with pytest.raises(TypeError, match="M3"):
            b4.project_b4_guards(p.common_input, r, **auth)
        with pytest.raises(TypeError, match="live trace"):
            b4.project_b4_guards(replace(p, live_trace=r.result), r, **auth)
        swapped = s6.get_traversal_event_evidence_v1(
            r.admission.scope,
            r.admission.handle,
            p.live_trace.refs[2],
            expected_binding=auth["expected_binding"],
        )
        monkeypatch.setattr(
            s6, "get_traversal_event_evidence_v1", Mock(return_value=swapped)
        )
        with pytest.raises(ValueError, match="joined event"):
            b4.project_b4_guards(p, r, **auth)


def test_failed_join_propagates_and_resources_remain_owned(guarded, monkeypatch):
    with live(guarded, fid(guarded, "app.py")) as (p, r, auth):
        failure = s6.AdmissionError("evidence join interrupted")
        with monkeypatch.context() as patch:
            patch.setattr(
                s6, "get_traversal_event_evidence_v1", Mock(side_effect=failure)
            )
            with pytest.raises(s6.AdmissionError) as caught:
                b4.project_b4_guards(p, r, **auth)
        assert caught.value is failure
        assert s6.get_producer_output_v1(r.authority, auth["produced"]) is guarded
        assert len(b4.project_b4_guards(p, r, **auth)[1]) == 2


class DerivedInt(int):
    """Budget subtype disallowed by the approved ranking primitive."""


@pytest.mark.parametrize("budget", [False, 1.0, -1, DerivedInt(2), None])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="budget"):
        b4.select_b4_chunks(
            CommonInput((), ()), GuardInput(()), selection_budget=budget
        )


def test_invalid_input_and_alignment(guarded):
    with live(guarded, fid(guarded, "app.py")) as (p, r, auth):
        common = p.common_input
        guards, _ = b4.project_b4_guards(p, r, **auth)
        for c, g in [(p, guards), (common, common)]:
            with pytest.raises(TypeError, match="exact"):
                b4.select_b4_chunks(c, g, selection_budget=0)
        with pytest.raises(ValueError, match="shorter"):
            b4.select_b4_chunks(
                common, GuardInput(guards.events[:-1]), selection_budget=0
            )
        excluded, known, again = guards.events
        for wrong in [
            replace(excluded, state="unknown"),
            GuardEvent(known.event, "excluded", ()),
        ]:
            rows = list(guards.events)
            rows[wrong.event] = wrong
            with pytest.raises(ValueError, match="eligibility"):
                b4.select_b4_chunks(common, GuardInput(tuple(rows)), selection_budget=0)
        (request,) = known.requests
        wrong_slot = replace(known, requests=(replace(request, file_slot=99),))
        with pytest.raises(ValueError, match="slot"):
            b4.select_b4_chunks(
                common, GuardInput((excluded, wrong_slot, again)), selection_budget=0
            )
        with pytest.raises(ValueError, match="positions"):
            b4.select_b4_chunks(
                common,
                GuardInput(
                    (
                        excluded,
                        replace(known, requests=(replace(request, position=2),)),
                        again,
                    )
                ),
                selection_budget=0,
            )
