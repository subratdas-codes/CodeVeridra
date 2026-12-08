"""Source symbols and the branch expressions surrounding an occurrence."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.repository import SourceID, SourceLocation, make_source_id


class SymbolKind(StrEnum):
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"


def symbol_id_for(
    location: SourceLocation, kind: SymbolKind, qualified_name: str
) -> SourceID:
    """Use the definition's first line to distinguish repeated names in a file."""
    return make_source_id(
        "symbol", location.file_id, kind, qualified_name, location.start_line
    )


class CodeSymbol(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    symbol_id: SourceID
    qualified_name: str = Field(pattern=r"\S")
    kind: SymbolKind = Field(strict=False)
    location: SourceLocation

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.symbol_id != symbol_id_for(
            self.location, self.kind, self.qualified_name
        ):
            raise ValueError("symbol_id does not match the definition")
        return self


class BranchKind(StrEnum):
    IF_TRUE = "if_true"
    IF_FALSE = "if_false"


class ExecutionCondition(BaseModel):
    """The original guard expression and the branch containing a source occurrence."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    expression: str = Field(pattern=r"\S")
    branch: BranchKind = Field(strict=False)
    location: SourceLocation
