"""Recognize, deduplicate and construct query-scoped evidence obligations."""

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from uuid import NAMESPACE_URL, uuid5

from src.schemas.generation import GeneratedAnswer, UserQuery
from src.schemas.recovery import EvidenceObligation, ObligationKind, validate_obligation
from src.schemas.repository import (
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)

_OBLIGATION_NAMESPACE = uuid5(NAMESPACE_URL, "urn:codeveridra:eere:obligation")
_RULE_VERSION = "eere-obligation-v1"
_V1_TEMPLATES = {
    ObligationKind.SOURCE_DEFINITION: "Locate the source definition of {subject}",
    ObligationKind.CALL_TARGET: "Identify the function called by {subject} at the relevant call site",
    ObligationKind.BRANCH_CONDITION: "Identify the enclosing conditions guarding {subject}",
    ObligationKind.RUNTIME_OBSERVATION: "Establish whether {subject} ran",
}

_TARGET = r"(?P<target>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\(\))?)"

# Match complete clauses so unsupported arguments or qualifiers cannot be lost.
_START = r"(?:^|(?<=[?;])|\.(?=\s)|\band\b)\s*"
_END = r"\s*(?=$|[?;]|\.(?=\s|$)|,?\s*\band\s+(?:where|which|what|did)\b)"
_RULES = (
    (ObligationKind.SOURCE_DEFINITION, rf"where\s+is\s+{_TARGET}\s+defined"),
    (ObligationKind.CALL_TARGET, rf"which\s+function\s+does\s+{_TARGET}\s+call"),
    (ObligationKind.BRANCH_CONDITION, rf"what\s+guards\s+{_TARGET}"),
    (
        ObligationKind.RUNTIME_OBSERVATION,
        rf"did\s+(?!not\b){_TARGET}\s+run(?:\s+in\s+the\s+(?P<scope>last\s+job))?",
    ),
)
_PATTERNS = tuple(
    (kind, re.compile(_START + rule + _END, re.ASCII | re.IGNORECASE))
    for kind, rule in _RULES
)


def _match_requirements(text: str) -> list[tuple[ObligationKind, str, str | None]]:
    """Return explicit candidates in question order, retaining repeats and pronouns."""
    matches = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text):
            candidate = (kind, match["target"], match.groupdict().get("scope"))
            matches.append((match.start("target"), candidate))
    matches.sort(key=lambda item: item[0])
    return [candidate for _, candidate in matches]


def _canonical_scope(scope: str | None) -> str | None:
    if scope is not None and re.fullmatch(
        r"last\s+job", scope, re.IGNORECASE | re.ASCII
    ):
        return "last job"
    return scope


def _distinct_requirements(
    candidates: Iterable[tuple[ObligationKind, str, str | None]],
) -> list[tuple[ObligationKind, str, str | None]]:
    """Resolve bare runtime 'it' from prior mentions and keep first known identities."""
    result = []
    seen = set()
    named_targets = set()
    has_unnamed_callee = False

    for kind, target, scope in candidates:
        if kind == ObligationKind.CALL_TARGET:
            # The question mentions a caller and asks about a second, unnamed symbol.
            has_unnamed_callee = True
        if target == "it":
            if (
                kind != ObligationKind.RUNTIME_OBSERVATION
                or has_unnamed_callee
                or len(named_targets) != 1
            ):
                result.append((kind, target, scope))
                continue
            target = next(iter(named_targets))
        else:
            named_targets.add(target)

        key = (kind, target, _canonical_scope(scope))
        if key not in seen:
            seen.add(key)
            result.append((kind, target, scope))
    return result


def _make_obligation(
    query: UserQuery,
    candidate: tuple[ObligationKind, str, str | None],
    *,
    occurrence: int | None = None,
    anchor: SourceLocation | None = None,
) -> EvidenceObligation:
    """Construct one v1 obligation from an ordered, post-resolution candidate."""
    kind, target, raw_scope = candidate
    scope = _canonical_scope(raw_scope)
    subject = target
    if target == "it":
        if type(occurrence) is not int or occurrence < 1:
            raise ValueError("unresolved 'it' requires a positive integer occurrence")
        subject = f'the unresolved referent of "it" (occurrence {occurrence})'
    elif occurrence is not None:
        raise ValueError("occurrence is only valid for unresolved 'it'")

    # Field order, JSON encoding and namespace are part of the v1 identity contract.
    name = json.dumps(
        [
            _RULE_VERSION,
            str(query.query_id),
            query.revision.repo_id,
            query.revision.commit,
            kind.value,
            target,
            scope,
            occurrence,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    requirement = _V1_TEMPLATES[kind].format(subject=subject)
    if scope == "last job":
        requirement += " in the last job"
    elif scope is not None:
        requirement += f" within scope {json.dumps(scope, ensure_ascii=False)}"
    return EvidenceObligation(
        obligation_id=uuid5(_OBLIGATION_NAMESPACE, name),
        query_id=query.query_id,
        requirement=requirement + ".",
        kind=kind,
        anchor=anchor,
    )


_RequirementKey = tuple[ObligationKind, str, str | None]


def _index_anchors(
    query: UserQuery,
    files: Mapping[SourceID, SourceFile],
    anchors: Mapping[_RequirementKey, Iterable[SourceLocation]],
) -> dict[_RequirementKey, SourceLocation | None]:
    selected: dict[_RequirementKey, SourceLocation | None] = {}
    for (kind, target, scope), locations in anchors.items():
        key = (kind, target, _canonical_scope(scope))
        for location in locations:
            # Recheck field constraints even for a model copied with unchecked updates.
            location = SourceLocation.model_validate(location.model_dump())
            source = files.get(location.file_id)
            if source is None:
                raise ValueError("unknown anchor file")
            validate_location(location, source)
            if source.revision != query.revision:
                raise ValueError("anchor belongs to a different repository snapshot")
            if key not in selected:
                selected[key] = location
            elif selected[key] != location:
                # Once distinct spans disagree, later duplicates cannot resolve them.
                selected[key] = None
    return selected


def generate_obligations(
    query: UserQuery,
    *,
    files: Mapping[SourceID, SourceFile],
    anchors: Mapping[_RequirementKey, Iterable[SourceLocation]] | None = None,
    draft: GeneratedAnswer | None = None,
) -> list[EvidenceObligation]:
    """Generate validated requirements in first-mention order from the query text.

    Anchor keys are (kind, exact target, scope). All supplied spans must belong
    to the query snapshot. Only one distinct span for a named target is attached.
    A draft must belong to the query. Its claims do not determine requirements.
    Unsupported questions yield an empty list. Invalid handoffs raise ValueError.
    """
    if draft is not None and draft.query_id != query.query_id:
        raise ValueError("draft and query IDs differ")
    selected = _index_anchors(query, files, anchors if anchors is not None else {})
    candidates = _distinct_requirements(_match_requirements(query.text))
    counts: Counter[_RequirementKey] = Counter()
    obligations = []
    for candidate in candidates:
        kind, target, scope = candidate
        key = (kind, target, _canonical_scope(scope))
        occurrence = None
        anchor = selected.get(key)
        if target == "it":
            counts[key] += 1
            occurrence = counts[key]
            anchor = None
        obligation = _make_obligation(
            query, candidate, occurrence=occurrence, anchor=anchor
        )
        validate_obligation(obligation, query, files=files)
        obligations.append(obligation)
    return obligations
