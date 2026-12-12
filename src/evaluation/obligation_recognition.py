"""Offline scoring of structured K1 predictions against independent labels."""

import hashlib
import json
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from hmac import compare_digest
from types import MappingProxyType
from typing import TypeVar
from uuid import UUID

from src.eere.obligation_recognition import (
    CANDIDATE_VERSION,
    LEGACY_VERSION,
    Abstention,
    AbstentionReason,
    AnchorMap,
    RecognitionRecord,
    RecognitionResult,
    RequirementKey,
    normalized_subject,
    recognize_candidate,
    recognize_legacy,
    valid_subject,
)
from src.schemas.generation import UserQuery
from src.schemas.recovery import EvidenceObligation, ObligationKind
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceID,
    SourceLocation,
    validate_location,
)


@dataclass(frozen=True)
class GoldObligation:
    query_id: UUID
    revision: CommitRef
    kind: ObligationKind
    subjects: tuple[str, ...]
    scope: str | None = None
    occurrence: int | None = None
    unicode_equivalence: bool = False
    anchors: tuple[SourceLocation, ...] = ()

    def __post_init__(self) -> None:
        if not self.subjects or any(not valid_subject(item) for item in self.subjects):
            raise ValueError("gold must name at least one valid subject")
        if len(set(self.subjects)) != len(self.subjects):
            raise ValueError("duplicate gold subject")
        if self.occurrence is not None and (
            type(self.occurrence) is not int or self.occurrence < 1
        ):
            raise ValueError("invalid gold occurrence")


@dataclass(frozen=True)
class Counts:
    matched: int
    emitted: int
    required: int

    @property
    def precision(self) -> Fraction | None:
        return Fraction(self.matched, self.emitted) if self.emitted else None

    @property
    def recall(self) -> Fraction | None:
        return Fraction(self.matched, self.required) if self.required else None


@dataclass(frozen=True)
class RecognitionMetrics:
    counts: Counts
    pairs: tuple[tuple[int, int], ...]
    anchor_checks: int
    correct_anchors: int


@dataclass(frozen=True, init=False)
class ReplayInputs:
    """Snapshot built-in file and anchor dicts independently of reviewer labels."""

    _files: tuple[tuple[SourceID, SourceFile], ...]
    _anchors: tuple[tuple[RequirementKey, tuple[SourceLocation, ...]], ...] | None

    def __init__(
        self, files: dict[SourceID, SourceFile], anchors: AnchorMap | None = None
    ):
        object.__setattr__(
            self,
            "_files",
            _file_rows(tuple(_concrete(files, dict, "replay files").items())),
        )
        object.__setattr__(
            self,
            "_anchors",
            None
            if anchors is None
            else _anchor_rows(
                tuple(_concrete(anchors, dict, "replay anchors").items())
            ),
        )

    @property
    def files(self) -> Mapping[SourceID, SourceFile]:
        return MappingProxyType(dict(_file_rows(self._files)))

    @property
    def anchors(self) -> AnchorMap | None:
        return (
            None
            if self._anchors is None
            else MappingProxyType(dict(_anchor_rows(self._anchors)))
        )


_ReplayMaps = tuple[Mapping[SourceID, SourceFile], AnchorMap | None]


def _check_anchor(
    location: SourceLocation, files: Mapping[SourceID, SourceFile]
) -> None:
    file = files.get(location.file_id)
    if file is None:
        raise ValueError("anchor lacks pinned source provenance")
    validate_location(location, file)


def _validate_replay(
    supplied: RecognitionResult,
    inputs: _ReplayMaps | None,
) -> tuple[
    RecognitionResult, tuple[RecognitionRecord, ...], Mapping[SourceID, SourceFile]
]:
    files, anchors = inputs if inputs is not None else ({}, None)
    if any(file.revision != supplied.query.revision for file in files.values()):
        raise ValueError("replay files do not belong to the pinned query revision")
    if supplied.version == LEGACY_VERSION:
        expected = recognize_legacy(supplied.query, files=files, anchors=anchors)
    elif supplied.version == CANDIDATE_VERSION:
        expected = recognize_candidate(supplied.query, files=files, anchors=anchors)
    else:
        raise ValueError("unknown recognizer version")
    unique = {}
    order = []
    for record in supplied.records:
        if record.obligation.anchor is not None:
            _check_anchor(record.obligation.anchor, files)
        identity = record.obligation.obligation_id
        data = _record_data(record)
        if unique.setdefault(identity, data) != data:
            raise ValueError(
                "duplicate predicted identity asserted incompatible requirements"
            )
        order.append(identity)
    if tuple(unique.values()) != tuple(map(_record_data, expected.records)) or tuple(
        map(_abstention_data, supplied.abstentions)
    ) != tuple(map(_abstention_data, expected.abstentions)):
        raise ValueError("structured predictions differ from replayed obligations")
    trusted = {record.obligation.obligation_id: record for record in expected.records}
    return expected, tuple(trusted[identity] for identity in order), files


def _eligible(prediction: RecognitionRecord, gold: GoldObligation) -> bool:
    if (
        prediction.obligation.query_id != gold.query_id
        or prediction.revision != gold.revision
        or prediction.obligation.kind is not gold.kind
        or prediction.scope != gold.scope
        or prediction.occurrence != gold.occurrence
    ):
        return False
    if prediction.subject in gold.subjects:
        return True
    return gold.unicode_equivalence and any(
        normalized_subject(prediction.subject) == normalized_subject(subject)
        for subject in gold.subjects
    )


def _match(edges: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, int], ...]:
    """Find maximum cardinality with stable breadth-first augmenting paths."""
    owner: dict[int, int] = {}
    chosen: dict[int, int] = {}
    for start in range(len(edges)):
        queue = deque([start])
        seen_predictions = {start}
        previous: dict[int, int] = {}
        while queue:
            prediction = queue.popleft()
            for target in edges[prediction]:
                if target in previous:
                    continue
                previous[target] = prediction
                if target not in owner:
                    while True:
                        current = previous[target]
                        owner[target] = current
                        prior = chosen.get(current)
                        chosen[current] = target
                        if prior is None:
                            break
                        target = prior
                    queue.clear()
                    break
                other = owner[target]
                if other not in seen_predictions:
                    seen_predictions.add(other)
                    queue.append(other)
    return tuple(sorted(chosen.items()))


def compare_recognition(
    result: RecognitionResult,
    gold: Sequence[GoldObligation],
    *,
    inputs: ReplayInputs | None = None,
) -> RecognitionMetrics:
    """Replay one case from public inputs before matching independent gold."""
    result = _snapshot_result(result)
    gold = tuple(map(_snapshot_gold, _sequence(gold, "gold obligations")))
    expected, predictions, files = _validate_replay(
        result, None if inputs is None else _snapshot_inputs(inputs)
    )
    return _compare_replayed(expected.query, predictions, gold, files)


def _compare_replayed(
    query: UserQuery,
    predictions: tuple[RecognitionRecord, ...],
    gold: tuple[GoldObligation, ...],
    files: Mapping[SourceID, SourceFile],
) -> RecognitionMetrics:
    if any(
        (item.query_id, item.revision) != (query.query_id, query.revision)
        for item in gold
    ):
        raise ValueError("recognition comparison requires one query and revision")
    for item in gold:
        for anchor in item.anchors:
            _check_anchor(anchor, files)
    keys = {
        (
            item.kind,
            frozenset(normalized_subject(name) for name in item.subjects)
            if item.unicode_equivalence
            else frozenset(item.subjects),
            item.scope,
            item.occurrence,
        )
        for item in gold
    }
    if len(keys) != len(gold):
        raise ValueError("duplicate gold obligation")
    seen: set[UUID] = set()
    edge_lists = []
    for item in predictions:
        identity = item.obligation.obligation_id
        if identity not in seen:
            seen.add(identity)
            edges = tuple(
                index
                for index, expected in enumerate(gold)
                if _eligible(item, expected)
            )
        else:
            edges = ()
        edge_lists.append(edges)
    pairs = _match(tuple(edge_lists))
    checked = [
        (predictions[left], gold[right]) for left, right in pairs if gold[right].anchors
    ]
    return RecognitionMetrics(
        Counts(len(pairs), len(predictions), len(gold)),
        pairs,
        len(checked),
        sum(item.obligation.anchor in expected.anchors for item, expected in checked),
    )


class Split(StrEnum):
    DEVELOPMENT = "development"
    BLIND = "blind"


class CaseStratum(StrEnum):
    SOURCE_DEFINITION = "source_definition"
    CALL_TARGET = "call_target"
    BRANCH_CONDITION = "branch_condition"
    RUNTIME_OBSERVATION = "runtime_observation"
    MIXED_INTENT = "mixed_intent"
    NEGATIVE_CONTROL = "negative_control"


@dataclass(frozen=True)
class RecognitionCase:
    case_id: str
    group_id: str
    split: Split
    query: UserQuery
    stratum: CaseStratum | None = None


@dataclass(frozen=True)
class CaseLabels:
    case_id: str
    query: UserQuery
    gold: tuple[GoldObligation, ...] = ()
    expects_abstention: bool = False
    mixed_intent: bool = False


@dataclass(frozen=True)
class FrozenRecognitionManifest:
    """Ordered case and label inventory sealed by an independent reviewer."""

    dataset_id: str
    protocol_version: str
    label_set_version: str
    cases: tuple[RecognitionCase, ...]
    labels: tuple[CaseLabels, ...]

    @property
    def fingerprint(self) -> str:
        return _manifest_digest(_snapshot_manifest(self))


def _manifest_digest(manifest: FrozenRecognitionManifest) -> str:
    payload = [
        "k1-recognition-manifest",
        manifest.dataset_id,
        manifest.protocol_version,
        manifest.label_set_version,
        [
            (
                item.case_id,
                item.group_id,
                item.split,
                item.stratum,
                item.query.model_dump(mode="json"),
            )
            for item in manifest.cases
        ],
        [
            (
                label.case_id,
                label.query.model_dump(mode="json"),
                label.expects_abstention,
                label.mixed_intent,
                [
                    (
                        str(item.query_id),
                        item.revision.model_dump(mode="json"),
                        item.kind,
                        item.subjects,
                        item.scope,
                        item.occurrence,
                        item.unicode_equivalence,
                        [span.model_dump(mode="json") for span in item.anchors],
                    )
                    for item in label.gold
                ],
            )
            for label in manifest.labels
        ],
    ]
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


# Provisioned in the trusted evaluator artifact after independent reviewer
# registration. The evaluation request has no registration or digest override.
# Production remains closed until a reviewer-approved pin is installed.
_REVIEWER_REGISTRATIONS: Mapping[str, str] = MappingProxyType({})


_T = TypeVar("_T")
_Enum = TypeVar("_Enum", bound=StrEnum)
_TUPLE_ITERATOR = type(iter(()))


def _concrete(value: object, expected: type[_T], field: str) -> _T:
    if type(value) is not expected:
        raise ValueError(f"{field} must be a concrete {expected.__name__}")
    if expected is str:
        # ASCII-escaped JSON gives a Unicode scalar and its raw surrogate
        # pair the same encoding, while Python compares them differently.
        try:
            str.encode(value, "utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(f"{field} must contain Unicode scalar values") from error
    return value


def _enum_member(value: object, expected: type[_Enum], field: str) -> _Enum:
    member = _concrete(value, expected, field)
    # A str-backed lookalike can have the exact class and serialization of
    # a real member. Check identity without consulting its name or value.
    if not any(member is valid for valid in expected.__members__.values()):
        raise ValueError(f"{field} must be a canonical {expected.__name__} member")
    return member


def _sequence(value: object, field: str) -> tuple:
    if type(value) is not tuple and type(value) is not list:
        raise ValueError(f"{field} must be a concrete tuple or list")
    return tuple(value)


def _uuid(value: UUID, field: str) -> UUID:
    raw = _concrete(value, UUID, field)
    return UUID(int=_concrete(raw.int, int, field))


def _optional(value: object, expected: type[_T], field: str) -> _T | None:
    return None if value is None else _concrete(value, expected, field)


def _snapshot_revision(value: CommitRef) -> CommitRef:
    revision = _concrete(value, CommitRef, "revision")
    return CommitRef(
        repo_id=_concrete(revision.repo_id, str, "repository ID"),
        commit=_concrete(revision.commit, str, "commit"),
    )


def _snapshot_query(value: UserQuery) -> UserQuery:
    query = _concrete(value, UserQuery, "query")
    return UserQuery(
        query_id=_uuid(query.query_id, "query ID"),
        revision=_snapshot_revision(query.revision),
        text=_concrete(query.text, str, "query text"),
    )


def _snapshot_location(value: SourceLocation) -> SourceLocation:
    location = _concrete(value, SourceLocation, "anchor")
    return SourceLocation(
        file_id=_concrete(location.file_id, str, "anchor file ID"),
        start_line=_concrete(location.start_line, int, "anchor start line"),
        end_line=_concrete(location.end_line, int, "anchor end line"),
    )


def _file_rows(value) -> tuple[tuple[SourceID, SourceFile], ...]:
    rows = []
    for row in _concrete(value, tuple, "file rows"):
        key, file = _concrete(row, tuple, "file row")
        key = _concrete(key, str, "replay file key")
        file = _concrete(file, SourceFile, "replay source file")
        pinned = SourceFile(
            file_id=_concrete(file.file_id, str, "replay file ID"),
            revision=_snapshot_revision(file.revision),
            path=_concrete(file.path, str, "replay file path"),
            line_count=_concrete(file.line_count, int, "replay file line count"),
        )
        if key != pinned.file_id:
            raise ValueError("replay files do not belong to the pinned query revision")
        rows.append((key, pinned))
    _index(rows, lambda row: row[0])
    return tuple(rows)


def _anchor_rows(
    value,
) -> tuple[tuple[RequirementKey, tuple[SourceLocation, ...]], ...]:
    rows = []
    for row in _concrete(value, tuple, "anchor rows"):
        key, locations = _concrete(row, tuple, "anchor row")
        kind, subject, scope = _concrete(key, tuple, "anchor key")
        key = (
            _enum_member(kind, ObligationKind, "anchor kind"),
            _concrete(subject, str, "anchor subject"),
            _optional(scope, str, "anchor scope"),
        )
        if not valid_subject(key[1]):
            raise ValueError("invalid raw anchor subject")
        locations = (
            tuple(locations)
            if type(locations) is _TUPLE_ITERATOR
            else _sequence(locations, "anchor locations")
        )
        rows.append((key, tuple(map(_snapshot_location, locations))))
    _index(rows, lambda row: row[0])
    return tuple(rows)


def _record_data(record: RecognitionRecord) -> tuple:
    item = record.obligation
    anchor = item.anchor
    return (
        record.revision.repo_id,
        record.revision.commit,
        item.obligation_id.int,
        item.query_id.int,
        item.requirement,
        item.kind,
        record.subject,
        record.scope,
        record.occurrence,
        None
        if anchor is None
        else (anchor.file_id, anchor.start_line, anchor.end_line),
    )


def _abstention_data(item: Abstention) -> tuple[int, int, AbstentionReason]:
    return item.start, item.end, item.reason


def _snapshot_record(value: RecognitionRecord) -> RecognitionRecord:
    record = _concrete(value, RecognitionRecord, "prediction record")
    item = _concrete(record.obligation, EvidenceObligation, "prediction obligation")
    return RecognitionRecord(
        revision=_snapshot_revision(record.revision),
        obligation=EvidenceObligation(
            obligation_id=_uuid(item.obligation_id, "obligation ID"),
            query_id=_uuid(item.query_id, "obligation query ID"),
            requirement=_concrete(item.requirement, str, "obligation requirement"),
            kind=_enum_member(item.kind, ObligationKind, "predicted obligation kind"),
            anchor=None if item.anchor is None else _snapshot_location(item.anchor),
        ),
        subject=_concrete(record.subject, str, "predicted subject"),
        scope=_optional(record.scope, str, "predicted scope"),
        occurrence=_optional(record.occurrence, int, "predicted occurrence"),
    )


def _snapshot_abstention(value: Abstention) -> Abstention:
    item = _concrete(value, Abstention, "prediction abstention")
    return Abstention(
        _concrete(item.start, int, "abstention start"),
        _concrete(item.end, int, "abstention end"),
        _enum_member(item.reason, AbstentionReason, "abstention reason"),
    )


def _snapshot_result(value: RecognitionResult) -> RecognitionResult:
    result = _concrete(value, RecognitionResult, "prediction result")
    return RecognitionResult(
        _concrete(result.version, str, "recognizer version"),
        _snapshot_query(result.query),
        tuple(
            map(
                _snapshot_record, _concrete(result.records, tuple, "prediction records")
            )
        ),
        tuple(
            map(
                _snapshot_abstention,
                _concrete(result.abstentions, tuple, "prediction abstentions"),
            )
        ),
    )


def _snapshot_gold(value: GoldObligation) -> GoldObligation:
    item = _concrete(value, GoldObligation, "gold obligation")
    return GoldObligation(
        query_id=_uuid(item.query_id, "gold query ID"),
        revision=_snapshot_revision(item.revision),
        kind=_enum_member(item.kind, ObligationKind, "obligation kind"),
        subjects=tuple(
            _concrete(subject, str, "gold subject")
            for subject in _concrete(item.subjects, tuple, "gold subjects")
        ),
        scope=_optional(item.scope, str, "scope"),
        occurrence=_optional(item.occurrence, int, "occurrence"),
        unicode_equivalence=_concrete(item.unicode_equivalence, bool, "Unicode policy"),
        anchors=tuple(
            _snapshot_location(anchor)
            for anchor in _concrete(item.anchors, tuple, "gold anchors")
        ),
    )


def _snapshot_case(value: RecognitionCase) -> RecognitionCase:
    case = _concrete(value, RecognitionCase, "case")
    return RecognitionCase(
        case_id=_concrete(case.case_id, str, "case ID"),
        group_id=_concrete(case.group_id, str, "group ID"),
        split=_enum_member(case.split, Split, "split"),
        query=_snapshot_query(case.query),
        stratum=None
        if case.stratum is None
        else _enum_member(case.stratum, CaseStratum, "stratum"),
    )


def _snapshot_labels(value: CaseLabels) -> CaseLabels:
    label = _concrete(value, CaseLabels, "case label")
    return CaseLabels(
        case_id=_concrete(label.case_id, str, "label case ID"),
        query=_snapshot_query(label.query),
        gold=tuple(map(_snapshot_gold, _concrete(label.gold, tuple, "gold inventory"))),
        expects_abstention=_concrete(
            label.expects_abstention, bool, "abstention label"
        ),
        mixed_intent=_concrete(label.mixed_intent, bool, "mixed-intent label"),
    )


def _snapshot_manifest(value: FrozenRecognitionManifest) -> FrozenRecognitionManifest:
    manifest = _concrete(value, FrozenRecognitionManifest, "manifest record")
    return FrozenRecognitionManifest(
        dataset_id=_concrete(manifest.dataset_id, str, "dataset ID"),
        protocol_version=_concrete(manifest.protocol_version, str, "protocol version"),
        label_set_version=_concrete(manifest.label_set_version, str, "label version"),
        cases=tuple(map(_snapshot_case, _concrete(manifest.cases, tuple, "cases"))),
        labels=tuple(
            map(_snapshot_labels, _concrete(manifest.labels, tuple, "labels"))
        ),
    )


@dataclass(frozen=True)
class RecognitionReport:
    version: str
    split: Split
    counts: Counts
    per_intent: tuple[tuple[ObligationKind, Counts], ...]
    total_cases: int
    complete_cases: int
    mixed_cases: int
    complete_mixed_cases: int
    negative_controls: int
    false_trigger_cases: int
    no_obligations_cases: int
    abstained_cases: int
    anchor_checks: int
    correct_anchors: int


def _index(items, key):
    result = {}
    for item in items:
        identity = key(item)
        if identity in result:
            raise ValueError("duplicate evaluation identity")
        result[identity] = item
    return result


def _validate_cases(cases: Sequence[RecognitionCase]) -> None:
    _index(cases, lambda item: item.case_id)
    _index(cases, lambda item: item.query.query_id)
    _index(cases, lambda item: (item.query.revision, item.query.text))
    groups: dict[str, Split] = {}
    repositories: dict[str, Split] = {}
    questions: dict[str, Split] = {}
    for case in cases:
        if (
            not case.case_id.strip()
            or not case.group_id.strip()
            or not isinstance(case.split, Split)
            or groups.setdefault(case.group_id, case.split) is not case.split
            or repositories.setdefault(case.query.revision.repo_id, case.split)
            is not case.split
            or questions.setdefault(case.query.text, case.split) is not case.split
        ):
            raise ValueError("invalid case metadata or group crosses evaluation splits")


def score_recognition(
    cases: Sequence[RecognitionCase],
    predictions: Sequence[RecognitionResult],
    labels: Sequence[CaseLabels],
    *,
    split: Split,
    inputs: dict[str, ReplayInputs] | None = None,
) -> RecognitionReport:
    """Score a development population. Registered evaluation uses the gate."""
    if _enum_member(split, Split, "evaluation split") is not Split.DEVELOPMENT:
        raise ValueError("reviewer registration is required for blind evaluation")
    return _score_recognition(
        tuple(map(_snapshot_case, _sequence(cases, "evaluation cases"))),
        _snapshot_results(predictions),
        tuple(map(_snapshot_labels, _sequence(labels, "evaluation labels"))),
        split=split,
        inputs=_snapshot_input_map(inputs),
    )


def _snapshot_results(
    results: Sequence[RecognitionResult],
) -> tuple[RecognitionResult, ...]:
    return tuple(map(_snapshot_result, _sequence(results, "evaluation predictions")))


def _snapshot_inputs(value: ReplayInputs) -> _ReplayMaps:
    inputs = _concrete(value, ReplayInputs, "replay inputs")
    return inputs.files, inputs.anchors


def _snapshot_input_map(
    inputs: dict[str, ReplayInputs] | None,
) -> dict[str, _ReplayMaps]:
    if inputs is None:
        return {}
    return {
        _concrete(key, str, "replay case ID"): _snapshot_inputs(value)
        for key, value in _concrete(inputs, dict, "replay input map").items()
    }


def _score_recognition(
    cases: tuple[RecognitionCase, ...],
    predictions: tuple[RecognitionResult, ...],
    labels: tuple[CaseLabels, ...],
    *,
    split: Split,
    inputs: dict[str, _ReplayMaps],
) -> RecognitionReport:
    _validate_cases(cases)
    selected = tuple(case for case in cases if case.split is split)
    outputs = _index(predictions, lambda result: result.query.query_id)
    gold = _index(labels, lambda label: label.case_id)
    if (
        not selected
        or outputs.keys() != {case.query.query_id for case in selected}
        or gold.keys() != {case.case_id for case in selected}
    ):
        raise ValueError("evaluation inputs must cover exactly the selected split")
    if not inputs.keys() <= {case.case_id for case in selected}:
        raise ValueError("replay inputs reference a case outside the selected split")
    versions = {item.version for item in predictions}
    if len(versions) != 1:
        raise ValueError("mixed recognizer versions")
    (version,) = versions
    totals = [0, 0, 0]
    per_kind = {kind: [0, 0, 0] for kind in ObligationKind}
    complete = mixed = complete_mixed = negative = false_trigger = empty = abstained = 0
    checks = correct = 0
    for case in selected:
        supplied = outputs[case.query.query_id]
        label = gold[case.case_id]
        kinds = {item.kind for item in label.gold}
        identity = (case.query.query_id, case.query.revision)
        if (
            case.query != supplied.query
            or case.query != label.query
            or any(
                (item.obligation.query_id, item.revision) != identity
                for item in supplied.records
            )
            or any((item.query_id, item.revision) != identity for item in label.gold)
            or label.expects_abstention != (not label.gold)
            or label.mixed_intent != (len(kinds) > 1)
        ):
            raise ValueError(
                "query, revision, or evaluation labels do not match the case"
            )
        replay, records, files = _validate_replay(supplied, inputs.get(case.case_id))
        score = _compare_replayed(replay.query, records, label.gold, files)
        totals[0] += score.counts.matched
        totals[1] += score.counts.emitted
        totals[2] += score.counts.required
        for _, right in score.pairs:
            per_kind[label.gold[right].kind][0] += 1
        for item in records:
            per_kind[item.obligation.kind][1] += 1
        for item in label.gold:
            per_kind[item.kind][2] += 1
        all_correct = (
            score.counts.matched == score.counts.required == score.counts.emitted
        )
        complete += all_correct
        mixed += label.mixed_intent
        complete_mixed += label.mixed_intent and all_correct
        negative += label.expects_abstention
        false_trigger += label.expects_abstention and bool(records)
        empty += not records
        abstained += bool(replay.abstentions)
        checks += score.anchor_checks
        correct += score.correct_anchors
    return RecognitionReport(
        version,
        split,
        Counts(*totals),
        tuple((kind, Counts(*values)) for kind, values in per_kind.items()),
        len(selected),
        complete,
        mixed,
        complete_mixed,
        negative,
        false_trigger,
        empty,
        abstained,
        checks,
        correct,
    )


def accuracy_gate_failures(
    manifest: FrozenRecognitionManifest,
    baseline: Sequence[RecognitionResult],
    candidate: Sequence[RecognitionResult],
    *,
    inputs: dict[str, ReplayInputs] | None = None,
) -> tuple[str, ...]:
    """Score against the evaluator deployment's reviewer-owned registration."""
    manifest = _snapshot_manifest(manifest)
    registered = _REVIEWER_REGISTRATIONS.get(manifest.dataset_id)
    if registered is None:
        raise ValueError("blind dataset has no independent reviewer registration")
    if not compare_digest(_manifest_digest(manifest), registered):
        raise ValueError(
            "blind manifest differs from the independently frozen fingerprint"
        )
    if (
        not manifest.dataset_id.strip()
        or manifest.protocol_version != "k1-g2-v1"
        or not manifest.label_set_version.strip()
    ):
        raise ValueError("invalid blind manifest protocol or version")
    _validate_cases(manifest.cases)
    blind = tuple(case for case in manifest.cases if case.split is Split.BLIND)
    required_population = {stratum: 20 for stratum in CaseStratum}
    if Counter(case.stratum for case in blind) != required_population:
        raise ValueError("blind population requires 20 cases in each of six strata")
    labels = _index(manifest.labels, lambda item: item.case_id)
    if labels.keys() != {case.case_id for case in blind}:
        raise ValueError("blind labels must cover exactly the frozen blind cases")
    for case in blind:
        label = labels[case.case_id]
        kinds = {item.kind for item in label.gold}
        if not kinds:
            stratum = CaseStratum.NEGATIVE_CONTROL
        elif len(kinds) > 1:
            stratum = CaseStratum.MIXED_INTENT
        else:
            stratum = CaseStratum(next(iter(kinds)).value)
        if case.stratum is not stratum:
            raise ValueError("blind case label does not match its registered stratum")
    replay_inputs = _snapshot_input_map(inputs)
    before = _score_recognition(
        manifest.cases,
        _snapshot_results(baseline),
        manifest.labels,
        split=Split.BLIND,
        inputs=replay_inputs,
    )
    after = _score_recognition(
        manifest.cases,
        _snapshot_results(candidate),
        manifest.labels,
        split=Split.BLIND,
        inputs=replay_inputs,
    )
    if (before.version, after.version) != (LEGACY_VERSION, CANDIDATE_VERSION):
        raise ValueError(
            "blind gate requires the pinned baseline and candidate versions"
        )
    return _threshold_failures(before, after)


def _threshold_failures(
    before: RecognitionReport, after: RecognitionReport
) -> tuple[str, ...]:
    failures = []
    if after.counts.precision is None or after.counts.precision < Fraction(95, 100):
        failures.append("micro precision below 95%")
    if (
        before.counts.recall is None
        or after.counts.recall is None
        or after.counts.recall - before.counts.recall < Fraction(10, 100)
    ):
        failures.append("micro recall gain below 10 percentage points")
    for (kind, previous), (_, current) in zip(
        before.per_intent, after.per_intent, strict=True
    ):
        if current.precision is None or current.precision < Fraction(90, 100):
            failures.append(f"{kind.value} precision below 90%")
        if (
            current.recall is None
            or previous.recall is None
            or current.recall < previous.recall
        ):
            failures.append(f"{kind.value} recall declined or is unmeasured")
    if not after.mixed_cases or Fraction(
        after.complete_mixed_cases, after.mixed_cases
    ) < Fraction(75, 100):
        failures.append("mixed-intent completeness below 75%")
    if not after.negative_controls or Fraction(
        after.false_trigger_cases, after.negative_controls
    ) > Fraction(5, 100):
        failures.append("negative controls exceed 5% false triggers or are unmeasured")
    return tuple(failures)
