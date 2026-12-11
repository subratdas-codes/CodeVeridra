"""Immutable K3.1 vocabulary. Only shared schema types flow into this module."""

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.code import ExecutionCondition
from src.schemas.graph import Resolution
from src.schemas.repository import CommitRef, SourceID, SourceLocation


class DiagnosticReason(StrEnum):
    """Machine-readable reasons for evidence gaps and verification outcomes.

    These are stable codes emitted at K2 decision points. They do not replace
    human-readable reasons; they augment them for programmatic recovery (K4).
    """

    # Citation coverage gaps
    MISSING_CITATION = "missing_citation"
    INSUFFICIENT_SPAN = "insufficient_span"
    IRRELEVANT_CITATION = "irrelevant_citation"

    # Definition and call-target gaps
    TARGET_MISMATCH = "target_mismatch"
    UNRESOLVED_TARGET = "unresolved_target"
    MISSING_DEFINES_EDGE = "missing_defines_edge"
    AMBIGUOUS_OCCURRENCE = "ambiguous_occurrence"

    # Guard and runtime gaps
    GUARD_EVIDENCE_MISSING = "guard_evidence_missing"
    GUARD_ASSERTION_INCORRECT = "guard_assertion_incorrect"
    GUARD_ASSERTION_INCOMPLETE = "guard_assertion_incomplete"
    RUNTIME_RECORD_UNAVAILABLE = "runtime_record_unavailable"
    RUNTIME_RECORD_MISSING = "runtime_record_missing"

    # Syntax and language limitations
    UNSUPPORTED_SYNTAX = "unsupported_syntax"
    UNSUPPORTED_LANGUAGE = "unsupported_language"

    # Provenance and scope violations
    CROSS_REVISION_FACT = "cross_revision_fact"
    WRONG_JOB_SCOPE = "wrong_job_scope"
    MISSING_AVAILABILITY_PROVENANCE = "missing_availability_provenance"
    INCONSISTENT_AVAILABILITY = "inconsistent_availability"

    # Inventory completeness
    INCOMPLETE_PERMITTED_INVENTORY = "incomplete_permitted_inventory"
    EMPTY_SEARCH_NOT_PROOF = "empty_search_not_proof"
    BUDGET_EXHAUSTION_NOT_PROOF = "budget_exhaustion_not_proof"

    # Static vs runtime confusion
    STATIC_NOT_RUNTIME_PROOF = "static_not_runtime_proof"
    MISSING_DEFINITION = "missing_definition"
    GRAPH_SOURCE_DISAGREEMENT = "graph_source_disagreement"
    MISSING_BRANCH_TRANSITION = "missing_branch_transition"
    NO_ENCLOSING_GUARD = "no_enclosing_guard"
    SOURCE_TEXT_MISSING = "source_text_missing"
    MISSING_ASSOCIATION = "missing_association"
    AMBIGUOUS_ASSOCIATION = "ambiguous_association"


class GuardPosition(StrEnum):
    OUTER = "outer"
    MIDDLE = "middle"
    INNER = "inner"
    CALL_SITE = "call_site"


class Record(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", revalidate_instances="always"
    )


class Scope(Record):
    query_id: UUID
    revision: CommitRef
    answer_id: UUID


class AssociationGap(Record):
    reason: Literal[
        DiagnosticReason.MISSING_ASSOCIATION, DiagnosticReason.AMBIGUOUS_ASSOCIATION
    ]


class SiteFact(Record):
    site: SourceLocation


class CitationGap(SiteFact):
    reason: Literal[
        DiagnosticReason.MISSING_CITATION,
        DiagnosticReason.IRRELEVANT_CITATION,
        DiagnosticReason.INSUFFICIENT_SPAN,
    ]
    required: SourceLocation
    # Individual claim-local spans remain separate even if their union covers the site.
    evidence_ids: tuple[SourceID, ...]

    @model_validator(mode="after")
    def check_citations(self):
        if (self.reason == DiagnosticReason.MISSING_CITATION) != (
            not self.evidence_ids
        ):
            raise ValueError("citation reason and evidence references disagree")
        if self.required.file_id != self.site.file_id or not (
            self.site.start_line
            <= self.required.start_line
            <= self.required.end_line
            <= self.site.end_line
        ):
            raise ValueError("required citation range outside associated site")
        return self


class TargetMismatch(SiteFact):
    reason: Literal[DiagnosticReason.TARGET_MISMATCH] = DiagnosticReason.TARGET_MISMATCH
    asserted_id: SourceID
    asserted_name: str
    observed_id: SourceID | None
    observed_name: str
    observed_site: SourceLocation


class OpenBinding(SiteFact):
    reason: Literal[DiagnosticReason.UNRESOLVED_TARGET] = (
        DiagnosticReason.UNRESOLVED_TARGET
    )
    resolution: Literal[Resolution.UNCERTAIN, Resolution.UNRESOLVED]
    candidate_ids: tuple[SourceID, ...]

    @model_validator(mode="after")
    def check_candidates(self):
        if bool(self.candidate_ids) != (self.resolution == Resolution.UNCERTAIN) or len(
            set(self.candidate_ids)
        ) != len(self.candidate_ids):
            raise ValueError("open binding candidates disagree with resolution")
        return self


class OccurrenceCandidate(SiteFact):
    spelling: str
    resolution: Resolution
    target_id: SourceID | None
    candidate_ids: tuple[SourceID, ...]

    @model_validator(mode="after")
    def check_resolution(self):
        if (self.target_id is not None) != (self.resolution == Resolution.RESOLVED):
            raise ValueError("only a resolved candidate has a target")
        if bool(self.candidate_ids) != (self.resolution == Resolution.UNCERTAIN) or len(
            set(self.candidate_ids)
        ) != len(self.candidate_ids):
            raise ValueError("invalid alternative target IDs")
        return self


class OccurrenceGap(SiteFact):
    reason: Literal[
        DiagnosticReason.AMBIGUOUS_OCCURRENCE,
        DiagnosticReason.GRAPH_SOURCE_DISAGREEMENT,
    ]
    source_spellings: tuple[str, ...]
    graph_candidates: tuple[OccurrenceCandidate, ...]


class SourceGap(SiteFact):
    reason: Literal[
        DiagnosticReason.MISSING_DEFINITION,
        DiagnosticReason.MISSING_DEFINES_EDGE,
        DiagnosticReason.GRAPH_SOURCE_DISAGREEMENT,
        DiagnosticReason.UNSUPPORTED_LANGUAGE,
        DiagnosticReason.UNSUPPORTED_SYNTAX,
        DiagnosticReason.SOURCE_TEXT_MISSING,
        DiagnosticReason.NO_ENCLOSING_GUARD,
    ]
    construct_kind: str


class GuardGap(SiteFact):
    reason: Literal[
        DiagnosticReason.GUARD_EVIDENCE_MISSING,
        DiagnosticReason.MISSING_BRANCH_TRANSITION,
    ]
    position: GuardPosition
    missing_lines: tuple[Annotated[int, Field(ge=1)], ...] = Field(min_length=1)


class AssertionGap(SiteFact):
    reason: Literal[
        DiagnosticReason.GUARD_ASSERTION_INCORRECT,
        DiagnosticReason.GUARD_ASSERTION_INCOMPLETE,
        DiagnosticReason.GRAPH_SOURCE_DISAGREEMENT,
    ]
    difference: Literal[
        "polarity",
        "order_or_multiplicity",
        "expression_or_location",
        "omission",
        "graph_conditions",
    ]
    asserted: tuple[ExecutionCondition, ...]
    observed: tuple[ExecutionCondition, ...]
    omitted_positions: tuple[GuardPosition, ...] = ()

    @model_validator(mode="after")
    def check_difference(self):
        expected = {
            "omission": DiagnosticReason.GUARD_ASSERTION_INCOMPLETE,
            "graph_conditions": DiagnosticReason.GRAPH_SOURCE_DISAGREEMENT,
        }.get(self.difference, DiagnosticReason.GUARD_ASSERTION_INCORRECT)
        if self.reason != expected or bool(self.omitted_positions) != (
            self.difference == "omission"
        ):
            raise ValueError("guard difference and reason disagree")
        return self


class MissingRuntime(SiteFact):
    reason: Literal[DiagnosticReason.RUNTIME_RECORD_MISSING] = (
        DiagnosticReason.RUNTIME_RECORD_MISSING
    )


DiagnosticFact = (
    AssociationGap
    | CitationGap
    | TargetMismatch
    | OpenBinding
    | OccurrenceGap
    | SourceGap
    | GuardGap
    | AssertionGap
    | MissingRuntime
)


class AvailabilityObservation(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class AvailabilityProvenance(StrEnum):
    DECLARED = "declared"
    AUTHENTICATED = "authenticated"
    INFERRED = "inferred"


class RuntimeResource(Record):
    """Producer-issued opaque run and record identifiers, scoped by producer."""

    producer: str = Field(pattern=r"\S")
    run_id: str = Field(pattern=r"^\S+$")
    record_id: str = Field(pattern=r"^\S+$")


class ObservationReference(Scope):
    """Identity of a supplied observation. This record carries no attestation."""

    obligation_id: UUID
    resource: SourceID | RuntimeResource
    reference: str = Field(pattern=r"\S")


class AvailabilityFact(ObservationReference):
    observation: AvailabilityObservation
    provenance: AvailabilityProvenance
    inventory_complete: bool = False
    limitation: (
        Literal[
            DiagnosticReason.INCOMPLETE_PERMITTED_INVENTORY,
            DiagnosticReason.EMPTY_SEARCH_NOT_PROOF,
            DiagnosticReason.BUDGET_EXHAUSTION_NOT_PROOF,
            DiagnosticReason.UNSUPPORTED_SYNTAX,
            DiagnosticReason.RUNTIME_RECORD_MISSING,
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def require_supported_provenance(self):
        if self.observation == AvailabilityObservation.UNAVAILABLE and (
            not self.inventory_complete or self.limitation is not None
        ):
            raise ValueError("limited observations cannot establish unavailability")
        if self.provenance is AvailabilityProvenance.AUTHENTICATED:
            raise ValueError("no independent authentication contract is available")
        return self
