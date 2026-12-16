"""B3 selection from the immutable common topology projection."""

from src.retrieval.native_contracts import (
    B3SelectionDiagnostics,
    B3SelectionResult,
    CommonInput,
)
from src.retrieval.native_traversal import _build_links_and_ranking


def select_b3_chunks(
    common: CommonInput,
    *,
    selection_budget: int,
) -> B3SelectionResult:
    """Rank distinct covering chunks and retain every common event and request link."""
    if type(common) is not CommonInput:
        raise TypeError("Expected exact CommonInput")
    links, ranked = _build_links_and_ranking(common, selection_budget)
    return B3SelectionResult(ranked, B3SelectionDiagnostics(common.events, links))
