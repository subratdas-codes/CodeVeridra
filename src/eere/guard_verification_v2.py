"""Adjudicate complete ordered execution-guard assertions on replayed Git source.

Presence-only and absence-only propositions have no V2 representation.
Successful judgments describe recorded static guards for one native call.
"""

import ast
from collections.abc import Mapping
from dataclasses import dataclass

from src.eere.call_target_v2 import _corroborate_occurrence
from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    ReplayedGraphEvidenceV2,
    _ConditionTest,
    lookup_occurrence_v2,
)
from src.eere.verification_v2 import (
    ArtifactBindingV2,
    AssertionIntakeV2,
    DecisionV2,
    GuardAssertionV2,
    GuardPropositionV2,
    JudgmentV2,
    ReasonCodeV2,
    TransitionAssertionV2,
    _covers,
    _file_map,
    _pinned_fragment,
)
from src.knowledge_graph.call_evidence import encode_structural_ast_v1
from src.knowledge_graph.consumer_contract import (
    ASTNodeV1,
    ByteSpanV1,
    ConditionIdentity,
    ConditionSyntaxV1,
    GraphEvidenceV1,
    OccurrenceEvidenceV1,
)
from src.schemas.code import BranchKind
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import SourceFile, SourceID


def _corroborate_condition(
    syntax: ConditionSyntaxV1,
    test: _ConditionTest | None,
    artifact: GraphEvidenceV1,
    files: Mapping[SourceID, SourceFile],
    call_node_ordinal: int,
) -> ASTNodeV1:
    """Corroborate the exact private replay association and its physical source."""
    if (
        test is None
        or test.node_ordinal != syntax.node_ordinal
        or test.fragment != syntax.ast_expression
        or syntax.node_ordinal >= call_node_ordinal
    ):
        raise ValueError(
            "Private guard test association differs from admitted condition"
        )
    for fragment in (syntax.ast_expression, syntax.header):
        if _pinned_fragment(artifact, files, fragment.span) != fragment.text:
            raise ValueError("Admitted condition fragment differs from pinned source")
    # S5 already proves the node association and tokenizes complete headers.
    # This inert expression cross-check can detect a contradictory sidecar.
    # It never supplies the authoritative test used for the assertion comparison.
    try:
        parsed = ast.parse(
            "(\n" + test.fragment.text + "\n)", mode="eval", feature_version=(3, 11)
        ).body
        corroborated = encode_structural_ast_v1(parsed)
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Cannot corroborate admitted condition syntax") from error
    if corroborated != test.structural_ast:
        raise ValueError("Private guard AST contradicts the pinned expression")
    return test.structural_ast


def _guard_requirements(
    proposition: GuardPropositionV2,
    record: OccurrenceEvidenceV1,
    artifact: GraphEvidenceV1,
    files: Mapping[SourceID, SourceFile],
    private_tests: Mapping[ConditionIdentity, _ConditionTest],
) -> tuple[ByteSpanV1, ...] | None:
    """Return complete required spans on agreement, or None on semantic mismatch."""
    guards = record.context.execution_guards
    if guards is None:
        raise ValueError("Unknown execution guards cannot supply citation requirements")
    indexed = {syntax.identity: syntax for syntax in artifact.content.conditions}
    if any(item.condition not in indexed for item in proposition.expected_guards):
        raise ValueError("Reviewed guard identity is absent from the admitted artifact")

    required = [record.context.source_span]
    observed = []
    for index, guard in enumerate(guards):
        syntax = indexed.get(guard.condition)
        if syntax is None or guard.condition[0] != record.identity[1]:
            raise ValueError("Admitted guard references a missing or foreign condition")
        structure = _corroborate_condition(
            syntax,
            private_tests.get(guard.condition),
            artifact,
            files,
            record.context.node_ordinal,
        )
        required.append(syntax.header.span)
        transition = guard.transition
        transitions = ()
        if transition is None:
            if guard.branch is BranchKind.IF_FALSE:
                raise ValueError("Admitted false guard lacks a transition")
        else:
            if (
                _pinned_fragment(artifact, files, transition.header.span)
                != transition.header.text
            ):
                raise ValueError("Admitted transition differs from pinned source")
            if transition.keyword == "elif":
                following = indexed.get(transition.next_condition)
                if (
                    following is None
                    or following.header_keyword != "elif"
                    or following.header != transition.header
                    or index + 1 >= len(guards)
                    or guards[index + 1].condition != following.identity
                ):
                    raise ValueError(
                        "Admitted elif transition contradicts the ordered guard chain"
                    )
            transitions = (
                TransitionAssertionV2(
                    transition.from_condition,
                    transition.keyword,
                    transition.next_condition,
                    transition.header,
                ),
            )
            required.append(transition.header.span)
        observed.append(
            GuardAssertionV2(guard.condition, structure, guard.branch, transitions)
        )

    if tuple(observed) != proposition.expected_guards:
        return None
    # An elif transition and its own condition can require the same header.
    return tuple(dict.fromkeys(required))


@dataclass(frozen=True, slots=True, kw_only=True)
class GuardVerifierV2:
    """Trusted composition supplies the replay authority and registered reader.

    Expose the bound method to request handlers. Registration, authority choice,
    and the private condition inventory stay within trusted orchestration.
    """

    authority: ReplayAuthorityV2
    reader: AssertionIntakeV2
    scope: str

    def __post_init__(self) -> None:
        if (
            type(self.authority) is not ReplayAuthorityV2
            or type(self.reader) is not AssertionIntakeV2
        ):
            raise TypeError(
                "Expected orchestration-owned replay authority and intake reader"
            )
        if type(self.scope) is not str or self.scope != self.authority.scope:
            raise AdmissionError("Wrong guard verifier scope")

    def verify_guard_v2(
        self,
        query: UserQuery,
        answer: GeneratedAnswer,
        obligation: EvidenceObligation,
        proposition: GuardPropositionV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        evidence: Mapping[SourceID, SourceEvidence],
        previous_answer: GeneratedAnswer | None = None,
    ) -> JudgmentV2:
        """Verify the full ordered execution-guard inventory of one reviewed call."""
        if type(proposition) is not GuardPropositionV2:
            raise TypeError("Expected a complete GuardPropositionV2")
        if (
            type(obligation) is not EvidenceObligation
            or obligation.kind is not ObligationKind.BRANCH_CONDITION
        ):
            raise ValueError("Expected a branch-condition obligation")

        artifact = self.authority.admitted_graph(graph, scope=self.scope)
        entry = self.reader.require_reviewed(
            query,
            answer,
            obligation,
            proposition,
            graph=graph,
            evidence=evidence,
            previous_answer=previous_answer,
        )
        if (
            entry.claim.admission() is not graph
            or entry.claim.artifact != ArtifactBindingV2.from_graph(artifact)
        ):
            raise AdmissionError(
                "Reviewed guard assertion belongs to another admission or artifact"
            )
        record = lookup_occurrence_v2(
            graph,
            proposition.occurrence.identity,
            authority=self.authority,
            scope=self.scope,
            artifact=artifact,
        )
        if record is None:
            raise ValueError(
                "Native guard occurrence is absent from the admitted artifact"
            )

        files = _file_map(artifact)
        _corroborate_occurrence(proposition.occurrence, record, artifact, files)
        required_spans = ()
        supporting_ids = ()
        missing_spans = ()
        if (
            entry.obligation.reason_code
            is ReasonCodeV2.OBLIGATION_BINDING_UNESTABLISHED
        ):
            decision, reason = DecisionV2.INSUFFICIENT, entry.obligation.reason_code
        elif entry.obligation.reason_code is ReasonCodeV2.OBLIGATION_SCOPE_MISMATCH:
            decision, reason = DecisionV2.MISMATCH, entry.obligation.reason_code
        elif record.context.verification_limitations:
            decision, reason = (
                DecisionV2.UNSUPPORTED,
                ReasonCodeV2.EXECUTION_CONTEXT_UNSUPPORTED,
            )
        elif record.context.execution_guards is None:
            decision, reason = (
                DecisionV2.INSUFFICIENT,
                ReasonCodeV2.EXECUTION_GUARDS_UNKNOWN,
            )
        else:
            # Use the issued entry to retain access to the original parser-node
            # ordinal and fragment as well as the AST. No second registry exists.
            admission = self.authority._artifact_entry(graph, self.scope, artifact)
            requirements = _guard_requirements(
                proposition, record, artifact, files, admission.replay.condition_tests
            )
            if requirements is None:
                decision, reason = (
                    DecisionV2.MISMATCH,
                    ReasonCodeV2.GUARD_SEQUENCE_MISMATCH,
                )
            else:
                required_spans = requirements
                missing_spans = tuple(
                    sorted(
                        (
                            span
                            for span in required_spans
                            if not _covers(span, entry.claim.citations)
                        ),
                        key=lambda span: (
                            files[span.file_id].path.encode("utf-8"),
                            span.start_line,
                            span.start_byte_column,
                            span.end_line,
                            span.end_byte_column,
                        ),
                    )
                )
                if missing_spans:
                    decision, reason = (
                        DecisionV2.INSUFFICIENT,
                        ReasonCodeV2.REQUIRED_CITATION_MISSING,
                    )
                else:
                    decision, reason = (
                        DecisionV2.SUPPORTED,
                        ReasonCodeV2.GUARDS_CORROBORATED,
                    )
                    locations = tuple(span.to_location() for span in required_spans)
                    supporting_ids = tuple(
                        citation.evidence_id
                        for citation in entry.claim.citations
                        if any(
                            citation.location.file_id == location.file_id
                            and citation.location.start_line <= location.end_line
                            and location.start_line <= citation.location.end_line
                            for location in locations
                        )
                    )

        judgment = JudgmentV2(
            "branch_condition",
            entry.claim.binding,
            record.identity,
            artifact.fingerprint,
            "codeveridra.k2-verifier/2",
            decision,
            reason,
            supporting_ids,
            missing_spans,
        )
        self.reader.validate_judgment(
            judgment,
            query,
            answer,
            obligation,
            proposition,
            graph=graph,
            evidence=evidence,
            required_spans=required_spans,
            previous_answer=previous_answer,
        )
        return judgment
