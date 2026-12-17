"""Behavior of the public B3 selector on detached and S6-derived common inputs."""

import sys
from dataclasses import FrozenInstanceError

import pytest

from src.knowledge_graph.consumer_contract import LocationV1
from src.retrieval.native_b3 import select_b3_chunks
from src.retrieval.native_contracts import (
    B3SelectionDiagnostics,
    B3SelectionResult,
    BaseEvent,
    BaseRequest,
    CommonInput,
    GuardInput,
    Link,
    RankedChunk,
    Window,
)
from tests.knowledge_graph.test_graph_evidence_builder import build, producers
from tests.retrieval.test_native_adapter import chunk
from tests.retrieval.test_native_traversal import fid, project

APP = "a" * 32
LIB = "b" * 32
SYMBOL = "c" * 32


def window(number, start, end, file=APP):
    return Window(f"{number:032x}", LocationV1(file, start, end))


def site_event(ordinal, start, end):
    request = BaseRequest(ordinal, "site", None, 0, LocationV1(APP, start, end))
    return BaseEvent(
        ordinal, "unresolved", "eligible", "no_walked_endpoint", (request,)
    )


def test_empty_input_and_zero_budget():
    assert select_b3_chunks(
        CommonInput((), ()), selection_budget=0
    ) == B3SelectionResult((), B3SelectionDiagnostics((), ()))


def test_ordered_definitions_and_distinct_ranks():
    body = window(1, 2, 4)
    anchor = window(2, 2, 2)
    target = window(3, 2, 2, LIB)
    defines = (
        BaseRequest(0, "site", None, 0, body.location),
        BaseRequest(0, "occurrence_definition", SYMBOL, 0, anchor.location),
        BaseRequest(0, "destination_definition", SYMBOL, 0, anchor.location),
    )
    call = (
        BaseRequest(1, "site", None, 0, anchor.location),
        BaseRequest(1, "destination_definition", "d" * 32, 1, target.location),
    )
    events = (
        BaseEvent(0, "discovered", "eligible", "requested", defines),
        BaseEvent(1, "discovered", "eligible", "requested", call),
        BaseEvent(2, "uncertain_excluded", "policy_excluded", "excluded", ()),
        BaseEvent(3, "node_budget_blocked", "node_limit", "excluded", ()),
    )
    result = select_b3_chunks(
        CommonInput(((anchor, body), (target,)), events), selection_budget=3
    )
    assert result.ranked == (
        RankedChunk(1, body),
        RankedChunk(2, anchor),
        RankedChunk(3, target),
    )
    assert result.diagnostics == B3SelectionDiagnostics(
        events,
        (
            Link(defines[0], "selected", body, 1),
            Link(defines[1], "selected", anchor, 2),
            Link(defines[2], "selected", anchor, 2),
            Link(call[0], "selected", anchor, 2),
            Link(call[1], "selected", target, 3),
        ),
    )
    with pytest.raises(FrozenInstanceError):
        result.diagnostics.links[0].rank = 9


def test_minimum_complete_cover_is_independent_of_bucket_order():
    event = site_event(0, 4, 6)
    winner = window(2, 3, 6)
    bucket = (
        window(1, 4, 5),  # shorter but misses line 6
        window(3, 5, 6),  # shorter but misses line 4
        window(4, 1, 8),
        window(5, 4, 7),  # same length, later start
        window(6, 3, 6),  # same coordinates, higher ID
        winner,
    )
    for order in (bucket, tuple(reversed(bucket))):
        result = select_b3_chunks(CommonInput((order,), (event,)), selection_budget=1)
        assert result.ranked == (RankedChunk(1, winner),)
        assert result.diagnostics.links == (
            Link(event.requests[0], "selected", winner, 1),
        )


@pytest.mark.parametrize("budget", [0, 1])
def test_budget_exclusion_missing_cover_and_repeated_links(budget):
    first, second = window(1, 1, 5), window(2, 9, 10)
    events = tuple(site_event(i, n, n) for i, n in enumerate((1, 9, 8, 5)))
    common = CommonInput(((first, second),), events)
    result = select_b3_chunks(common, selection_budget=budget)
    first_status, rank = (
        ("selected", 1) if budget else ("selection_budget_excluded", None)
    )
    assert result.ranked == ((RankedChunk(1, first),) if budget else ())
    assert result.diagnostics == B3SelectionDiagnostics(
        events,
        (
            Link(events[0].requests[0], first_status, first, rank),
            Link(events[1].requests[0], "selection_budget_excluded", second, None),
            Link(events[2].requests[0], "missing_cover", None, None),
            Link(events[3].requests[0], first_status, first, rank),
        ),
    )


class DerivedInt(int):
    """Integer subclass outside the approved budget type."""


@pytest.mark.parametrize("invalid", [False, True, -1, 1.0, DerivedInt(1), None])
def test_invalid_budget_rejected_even_when_empty(invalid):
    with pytest.raises(ValueError, match="budget"):
        select_b3_chunks(CommonInput((), ()), selection_budget=invalid)


class DerivedCommon(CommonInput):
    """A subclass is outside the closed input record dictionary."""


class Accessor:
    @property
    def events(self):
        raise AssertionError("The selector read a substitute's events")


@pytest.mark.parametrize(
    "invalid", [None, {}, GuardInput(()), DerivedCommon((), ()), Accessor()]
)
def test_only_exact_common_input_is_accepted(invalid):
    with pytest.raises(TypeError, match="CommonInput"):
        select_b3_chunks(invalid, selection_budget=1)


def test_equal_independently_constructed_inputs_produce_equal_results():
    def make_common():
        return CommonInput(((window(4, 1, 3),),), (site_event(0, 2, 2),))

    left, right = make_common(), make_common()
    assert left == right and left is not right
    first = select_b3_chunks(left, selection_budget=1)
    second = select_b3_chunks(right, selection_budget=1)
    assert first == second
    assert second.ranked == (RankedChunk(1, window(4, 1, 3)),)


def test_real_projection_selects_after_cleanup_without_s6_calls():
    graph = build(
        producers(
            [
                ("app.py", "from lib import send\nsend()\n"),
                ("lib.py", "# library\n\ndef send(): pass\n"),
            ]
        )
    )
    app, lib = fid(graph, "app.py"), fid(graph, "lib.py")
    call = chunk(app, "send()\n", 2, 2)
    definition = chunk(lib, "def send(): pass\n", 3, 3)
    with project(graph, app, chunks=(call, definition)) as (projection, _):
        common = projection.common_input
        before = select_b3_chunks(common, selection_budget=2)

    # Observe Python calls by defining module, including functions imported under aliases.
    modules = set()

    def record(frame, event, arg):
        if event == "call":
            modules.add(frame.f_globals["__name__"])

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        after = select_b3_chunks(common, selection_budget=2)
    finally:
        sys.setprofile(previous)
    assert "src.retrieval.native_traversal" in modules
    assert modules.isdisjoint(
        {
            "src.knowledge_graph.admission",
            "src.knowledge_graph.adjacency",
            "src.knowledge_graph.traversal",
        }
    )
    assert before == after
    assert after.diagnostics.events == common.events
    assert [
        (link.request.role, link.request.span, link.rank)
        for link in after.diagnostics.links
    ] == [
        ("site", LocationV1(app, 2, 2), 1),
        ("destination_definition", LocationV1(lib, 3, 3), 2),
    ]
    assert [r.window.chunk_id for r in after.ranked] == [
        call.chunk_id,
        definition.chunk_id,
    ]
