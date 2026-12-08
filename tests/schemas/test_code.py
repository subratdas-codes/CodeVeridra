import pytest
from pydantic import ValidationError

from src.schemas.code import (
    BranchKind,
    CodeSymbol,
    ExecutionCondition,
    SymbolKind,
    symbol_id_for,
)
from src.schemas.repository import SourceLocation


@pytest.fixture
def location():
    # The billing.py file from Design Review 03.
    return SourceLocation(
        file_id="8f2f83a15279ff98a7578b9a66b5a9fc", start_line=1, end_line=4
    )


@pytest.mark.parametrize("kind", list(SymbolKind))
def test_nested_symbol_and_json_round_trip(location, kind):
    name = "Outer.Inner.save"
    symbol = CodeSymbol(
        symbol_id=symbol_id_for(location, kind, name),
        qualified_name=name,
        kind=kind.value,
        location=location,
    )
    assert symbol.kind is kind
    assert symbol.qualified_name == name
    assert CodeSymbol.model_validate_json(symbol.model_dump_json()) == symbol


def test_symbol_identity_vector_and_repeated_definitions(location):
    first = symbol_id_for(location, SymbolKind.FUNCTION, "charge")
    assert first == "0543e1cbeeb863a40a051ab00b5fe137"
    assert first == symbol_id_for(location, SymbolKind.FUNCTION, "charge")
    later = SourceLocation(file_id=location.file_id, start_line=5, end_line=7)
    repeated = CodeSymbol(
        symbol_id=symbol_id_for(later, SymbolKind.FUNCTION, "charge"),
        qualified_name="charge",
        kind="function",
        location=later,
    )
    assert repeated.symbol_id != first
    extended = SourceLocation(file_id=location.file_id, start_line=1, end_line=9)
    assert symbol_id_for(extended, SymbolKind.FUNCTION, "charge") == first


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "module"),
        ("qualified_name", "  \n"),
        ("symbol_id", "wrong"),
        ("symbol_id", "0" * 32),
        ("unknown", True),
    ],
)
def test_reject_invalid_symbol(location, field, value):
    data = {
        "symbol_id": symbol_id_for(location, SymbolKind.FUNCTION, "charge"),
        "kind": "function",
        "qualified_name": "charge",
        "location": location,
    }
    with pytest.raises(ValidationError):
        CodeSymbol(**{**data, field: value})


@pytest.mark.parametrize("branch", list(BranchKind))
def test_verbatim_guard_and_json_round_trip(location, branch):
    expression = "  ready and (1 / 0)  "
    condition = ExecutionCondition(
        expression=expression, branch=branch.value, location=location
    )
    assert condition.expression == expression
    assert condition.branch is branch
    assert (
        ExecutionCondition.model_validate_json(condition.model_dump_json()) == condition
    )


@pytest.mark.parametrize(
    ("field", "value"), [("expression", "\t"), ("branch", "maybe"), ("extra", 0)]
)
def test_reject_invalid_condition(location, field, value):
    data = {"expression": "ready", "branch": "if_true", "location": location}
    with pytest.raises(ValidationError):
        ExecutionCondition(**{**data, field: value})
