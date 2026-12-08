"""Protocol-specific counts for an evaluated answer version."""

from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class MetricKind(StrEnum):
    """Count supported cited claims or satisfied obligations among the items assessed."""

    CITATION_SUPPORT_RATE = "citation_support_rate"
    OBLIGATION_RESOLUTION_RATE = "obligation_resolution_rate"


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    answer_id: UUID = Field(strict=False)
    metric: MetricKind = Field(strict=False)
    protocol: str = Field(pattern=r"\S")
    passed: int | None = Field(default=None, ge=0)
    total: int | None = Field(default=None, ge=0)
    reason: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        if (self.passed is None) != (self.total is None):
            raise ValueError("passed and total must be provided together")
        if (
            self.passed is not None
            and self.total is not None
            and self.passed > self.total
        ):
            raise ValueError("passed cannot exceed total")
        if not self.total and self.reason is None:
            raise ValueError("missing counts or a zero denominator require a reason")
        return self

    @property
    def rate(self) -> float | None:
        """The observed fraction in [0, 1], or None when no denominator is available."""
        if self.passed is None or not self.total:
            return None
        return self.passed / self.total
