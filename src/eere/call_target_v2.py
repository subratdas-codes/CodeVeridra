"""Independently adjudicate a reviewed static call target on admitted Git source."""

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from unicodedata import normalize

from src.eere.replay_v2 import (
    AdmissionError,
    ReplayAuthorityV2,
    ReplayedGraphEvidenceV2,
    lookup_occurrence_v2,
)
from src.eere.verification_v2 import (
    ArtifactBindingV2,
    AssertionIntakeV2,
    DecisionV2,
    JudgmentV2,
    OccurrenceAssertionV2,
    PropositionV2,
    ReasonCodeV2,
    _covers,
    _file_map,
    _pinned_fragment,
)
from src.knowledge_graph.call_evidence import encode_structural_ast_v1
from src.knowledge_graph.consumer_contract import (
    GraphEvidenceV1,
    NativeCallResolutionV1,
    NativeImportResolutionV1,
    OccurrenceEvidenceV1,
    RelationshipIdentity,
    SymbolV1,
    structural_target_v1,
)
from src.schemas.evidence import SourceEvidence
from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.graph import RelationKind, Resolution
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import SourceFile, SourceID


def _corroborate_occurrence(
    assertion: OccurrenceAssertionV2,
    record: OccurrenceEvidenceV1,
    artifact: GraphEvidenceV1,
    files: Mapping[SourceID, SourceFile],
) -> None:
    """Check occurrence links and compare structural syntax on pinned fragments."""
    call = record.call
    context = record.context
    if (
        record.identity != assertion.identity
        or call is None
        or call.identity != assertion.identity
        or call.source.span != assertion.call_span
        or context.source_span != call.source.span
        or record.site != call.source.span.to_location()
        or record.native_target_text != call.source.text
    ):
        raise ValueError("Reviewed occurrence differs from the admitted native call")
    if (
        context.lexical_owner_id,
        context.body_owner_id,
        context.definition_field,
        context.execution_context,
    ) != (
        assertion.expected_lexical_owner_id,
        assertion.expected_body_owner_id,
        assertion.expected_definition_field,
        assertion.expected_execution_context,
    ):
        raise ValueError("Reviewed ownership or execution context differs from replay")

    for fragment in (call.source, call.callee):
        if _pinned_fragment(artifact, files, fragment.span) != fragment.text:
            raise ValueError("Call evidence differs from the pinned source bytes")
    # As in S5, parentheses restore implicit continuations in an analysis copy.
    # Parse only already admitted fragments. Never compile or execute a fixture.
    try:
        expression = ast.parse(
            "(\n" + call.source.text + "\n)", mode="eval", feature_version=(3, 11)
        ).body
        callee = ast.parse(
            "(\n" + call.callee.text + "\n)", mode="eval", feature_version=(3, 11)
        ).body
        if type(expression) is not ast.Call:
            raise ValueError("Pinned call span does not contain a call")
        structure = encode_structural_ast_v1(expression.func)
        kind, parts = structural_target_v1(structure)
        selector_text = ast.unparse(expression.func)
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Cannot corroborate admitted callee syntax") from error
    selector = call.selector
    if (
        selector.policy != "python311-callee-ast/1"
        or selector.text != selector_text
        or selector.target_kind is not kind
        or selector.target_parts != parts
        or selector.target_node_kind != structure.node
        or selector.structural_ast != structure
        or encode_structural_ast_v1(callee) != structure
        or assertion.expected_callee_ast != structure
    ):
        raise ValueError(
            "Reviewed or replayed callee selector disagrees with pinned syntax"
        )


def _native_resolution(record: OccurrenceEvidenceV1) -> NativeCallResolutionV1:
    """Corroborate the three layers without deriving a target from projection."""
    native = record.native_resolution
    consolidated = record.consolidated_resolution
    shared = record.shared_value
    if (
        type(native) is not NativeCallResolutionV1
        or consolidated is None
        or consolidated.state is not native.state
        or (
            consolidated.selected is not None
            and consolidated.selected.module is not None
        )
        or (consolidated.selected.symbol_id if consolidated.selected else None)
        != native.target_id
        or tuple(item.symbol_id for item in consolidated.candidates)
        != native.candidate_ids
        or record.representable_target_id != native.target_id
        or record.representable_candidate_ids != native.candidate_ids
        or (
            shared is not None
            and (shared.resolution, shared.target_id, shared.candidate_ids)
            != (native.state, native.target_id, native.candidate_ids)
        )
    ):
        raise ValueError(
            "Contradictory admitted native, consolidated or shared resolution"
        )
    return native


def _resolved_symbol(
    native: NativeCallResolutionV1,
    artifact: GraphEvidenceV1,
    lookup: Callable[[RelationshipIdentity], OccurrenceEvidenceV1],
) -> SymbolV1:
    """Corroborate a replayed selection with its definition and provenance."""
    symbol = next(
        (
            item
            for item in artifact.content.symbols
            if item.symbol_id == native.target_id
        ),
        None,
    )
    if symbol is None or not native.bindings:
        raise ValueError(
            "Resolved call lacks a pinned symbol or native binding provenance"
        )
    definition = lookup(
        (RelationKind.DEFINES, symbol.location.file_id, symbol.symbol_id)
    )
    if (
        definition.definition_symbol_id != symbol.symbol_id
        or definition.site != symbol.location
        or definition.native_target_text != symbol.qualified_name
    ):
        raise ValueError("Selected symbol disagrees with its native definition")
    for binding in native.bindings:
        if binding.kind == "import":
            if binding.import_identity is None:
                raise ValueError("Import binding lacks native occurrence provenance")
            imported = lookup(binding.import_identity)
            if (
                type(imported.native_resolution) is not NativeImportResolutionV1
                or imported.site != binding.location
            ):
                raise ValueError("Call binding contradicts its native import evidence")
    # The independent S1–S5 replay establishes which binding selected the symbol.
    # This leaf checks the retained references and never runs a second resolver.
    return symbol


@dataclass(frozen=True, slots=True, kw_only=True)
class CallTargetVerifierV2:
    """Trusted composition owns the authority and the provisioned intake reader.

    Request handlers receive the bound verifier method. They cannot choose the
    reader or authority for each request. This is an application boundary for
    trusted orchestration, not isolation from arbitrary in-process Python code.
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
            raise AdmissionError("Wrong call-target verifier scope")

    def verify_proposition_v2(
        self,
        query: UserQuery,
        answer: GeneratedAnswer,
        obligation: EvidenceObligation,
        proposition: PropositionV2,
        *,
        graph: ReplayedGraphEvidenceV2,
        evidence: Mapping[SourceID, SourceEvidence],
        previous_answer: GeneratedAnswer | None = None,
    ) -> JudgmentV2:
        """Return the static judgment for an active reviewed call-target claim."""
        if type(proposition) is not PropositionV2:
            raise TypeError("Expected a call-target PropositionV2")
        if (
            type(obligation) is not EvidenceObligation
            or obligation.kind is not ObligationKind.CALL_TARGET
        ):
            raise ValueError("Expected a call-target obligation")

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
                "Reviewed assertion belongs to another admission or artifact"
            )

        def lookup(identity: RelationshipIdentity) -> OccurrenceEvidenceV1:
            record = lookup_occurrence_v2(
                graph,
                identity,
                authority=self.authority,
                scope=self.scope,
                artifact=artifact,
            )
            if record is None:
                raise ValueError(
                    "Native occurrence is absent from the admitted artifact"
                )
            return record

        record = lookup(proposition.occurrence.identity)
        _corroborate_occurrence(
            proposition.occurrence, record, artifact, _file_map(artifact)
        )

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
        else:
            native = _native_resolution(record)
            if native.state is Resolution.UNCERTAIN:
                decision, reason = (
                    DecisionV2.AMBIGUOUS,
                    ReasonCodeV2.BINDING_ALTERNATIVES_UNRESOLVED,
                )
            elif native.state is Resolution.UNRESOLVED:
                decision, reason = (
                    DecisionV2.INSUFFICIENT,
                    ReasonCodeV2.BINDING_UNRESOLVED,
                )
            else:
                symbol = _resolved_symbol(native, artifact, lookup)
                if proposition.expected_target_id != symbol.symbol_id or normalize(
                    "NFKC", proposition.expected_qualified_name
                ) != normalize("NFKC", symbol.qualified_name):
                    decision, reason = DecisionV2.MISMATCH, ReasonCodeV2.TARGET_MISMATCH
                else:
                    # The EERE design requires the full call site for this
                    # proposition. Definition/import evidence corroborates resolution.
                    site = record.call.source.span
                    required_spans = (site,)
                    if not _covers(site, entry.claim.citations):
                        decision, reason = (
                            DecisionV2.INSUFFICIENT,
                            ReasonCodeV2.REQUIRED_CITATION_MISSING,
                        )
                        missing_spans = required_spans
                    else:
                        decision, reason = (
                            DecisionV2.SUPPORTED,
                            ReasonCodeV2.TARGET_CORROBORATED,
                        )
                        supporting_ids = tuple(
                            item.evidence_id
                            for item in entry.claim.citations
                            if item.location.file_id == record.site.file_id
                            and item.location.start_line <= record.site.end_line
                            and record.site.start_line <= item.location.end_line
                        )

        judgment = JudgmentV2(
            "call_target",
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
