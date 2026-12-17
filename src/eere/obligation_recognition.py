"""Opt-in obligation recognition for offline comparison with the frozen K1 default."""

import hashlib
import json
import keyword
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import chain
from unicodedata import normalize

from src.eere.obligations import (
    _PATTERNS,
    _canonical_scope,
    _distinct_requirements,
    _index_anchors,
    _make_obligation,
    _match_requirements,
    generate_obligations,
)
from src.schemas.generation import UserQuery
from src.schemas.recovery import EvidenceObligation, ObligationKind, validate_obligation
from src.schemas.repository import CommitRef, SourceFile, SourceID, SourceLocation

RequirementKey = tuple[ObligationKind, str, str | None]
AnchorMap = Mapping[RequirementKey, Iterable[SourceLocation]]
LEGACY_VERSION = "k1-legacy-v1"
CANDIDATE_VERSION = "k1-generalized-v1"
_FLAGS = re.ASCII | re.IGNORECASE


class AbstentionReason(StrEnum):
    UNSUPPORTED_INTENT = "unsupported_intent"
    UNSUPPORTED_SCOPE = "unsupported_scope"
    UNSUPPORTED_EXPRESSION = "unsupported_expression"
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    MALFORMED_CLAUSE = "malformed_clause"
    UNCERTAIN_BOUNDARY = "uncertain_boundary"


@dataclass(frozen=True)
class Abstention:
    start: int
    end: int
    reason: AbstentionReason


@dataclass(frozen=True)
class RecognitionRecord:
    revision: CommitRef
    obligation: EvidenceObligation
    subject: str
    scope: str | None
    occurrence: int | None = None


@dataclass(frozen=True)
class RecognitionResult:
    version: str
    query: UserQuery
    records: tuple[RecognitionRecord, ...]
    abstentions: tuple[Abstention, ...] = ()

    @property
    def obligations(self) -> tuple[EvidenceObligation, ...]:
        return tuple(record.obligation for record in self.records)

    @property
    def fingerprint(self) -> str:
        payload = [
            self.version,
            self.query.model_dump(mode="json"),
            [
                (
                    item.obligation.model_dump(mode="json"),
                    item.subject,
                    item.scope,
                    item.occurrence,
                )
                for item in self.records
            ],
            [(item.start, item.end, item.reason) for item in self.abstentions],
        ]
        encoded = json.dumps(
            payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(encoded.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class _Clause:
    start: int
    end: int
    malformed: bool
    header_end: int | None = None
    uncertain_boundary: bool = False


_LEAD = re.compile(
    r"(?:where\s+(?:is|are)|which\s+(?:function|callable|conditions)|what\s+guards|"
    r"did|(?:locate|find|identify)\s+the|(?:check|determine)\s+whether)\s+",
    _FLAGS,
)
_JOIN = re.compile(r",?[ \t]+(?:and(?:[ \t]+then)?|then)[ \t]+", _FLAGS)
_LIST_JOIN = re.compile(r"[ \t]+and[ \t]+", _FLAGS)
_SPACE = re.compile(r"\s+")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = frozenset(_OPEN_TO_CLOSE.values())
_FORWARD_NEGATIVE_HEADER = re.compile(
    r"(?:please\s+)?(?:(?:(?:you|we)\s+)?(?:do\s+not|don['’]t|must\s+not|"
    r"should\s+not)|never)\s+"
    r"(?:address|answer|ask|check|consider|evaluate|investigate|respond\s+to|review|verify)"
    r"(?:\s+(?:these|the\s+(?:following|next))\s+(?:questions?|requests?|items?))?",
    _FLAGS,
)
_OTHER_REQUEST = re.compile(
    r"(?:explain|describe|summarize|outline)\s+(?P<object>.+)", _FLAGS
)
_SUBORDINATION = re.compile(
    r"\b(?:and|or|when|where|what|which|who|why|how|whether|if|unless|"
    r"before|after|following|below|questions?|requests?|items?)\b",
    _FLAGS,
)
_SIMPLE_OBJECT = re.compile(r"[\w][\w.-]*(?:\s+[\w][\w.-]*){0,3}")
_LOCAL_ADJUNCT = re.compile(
    r"(?:only\s+)?(?:in|on|at|during|within|under)\s+"
    r"(?:(?:the|a|an)\s+)?(?P<name>[^\W\d_][\w-]*)(?:\s+only)?",
    _FLAGS,
)
_SCOPE_REFERENCES = frozenset(
    (
        "all",
        "another",
        "any",
        "both",
        "each",
        "either",
        "every",
        "everything",
        "it",
        "neither",
        "none",
        "one",
        "same",
        "that",
        "them",
        "these",
        "this",
        "those",
    )
)
_OBJECT_ATTACHMENTS = frozenset(
    (
        "about",
        "at",
        "by",
        "during",
        "except",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "over",
        "through",
        "to",
        "under",
        "with",
        "within",
        "without",
    )
)
_QUOTED_OBJECT = re.compile(
    r"""(?P<quote>['"])(?:\\.|(?!(?P=quote))[^\\])*(?P=quote)"""
)


def _split_clause(
    text: str,
    start: int,
    end: int,
    malformed: bool,
    joins: list[tuple[int, int]],
    header_end: int | None,
) -> Iterable[_Clause]:
    whole = _Clause(start, end, malformed, header_end)
    if malformed or header_end is not None or not joins:
        yield whole
        return
    # A valid whole clause takes precedence. Soft boundaries are accepted only
    # when every resulting clause is itself a complete supported request.
    pieces = tuple(
        _Clause(left, right, False)
        for left, right in zip(
            (start, *(after for _, after in joins)),
            (*(before for before, _ in joins), end),
            strict=True,
        )
    )
    if isinstance(_parse(text[start:end].strip()), AbstentionReason) and all(
        not isinstance(_parse(text[item.start : item.end].strip()), AbstentionReason)
        for item in pieces
    ):
        yield from pieces
    else:
        yield whole


def _split_boundaries(text: str) -> Iterable[_Clause]:
    """Only top-level punctuation and supported intent leads separate clauses."""
    start = index = 0
    stack: list[str] = []
    quote = None
    malformed = False
    header_end = None
    joins: list[tuple[int, int]] = []
    while index < len(text):
        char = text[index]
        if quote is not None:
            if char == "\\" and quote != chr(96):
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in (chr(96), '"', "'"):
            quote = char
        elif char in _OPEN_TO_CLOSE:
            stack.append(_OPEN_TO_CLOSE[char])
        elif char in _CLOSERS:
            if stack and stack[-1] == char:
                stack.pop()
            else:
                malformed = True
        elif not stack:
            if char in "?;" or (
                char == "." and (index + 1 == len(text) or text[index + 1].isspace())
            ):
                yield from _split_clause(
                    text, start, index, malformed, joins, header_end
                )
                joins.clear()
                start, malformed = index + 1, False
                header_end = None
            elif char == ":" and header_end is None:
                header_end = index
            elif char in "\r\n":
                whitespace = _SPACE.match(text, index)
                next_start = whitespace.end()
                if _LEAD.match(text, next_start):
                    joins.append((index, next_start))
                index = next_start
                continue
            elif char in ", \t" and (index == start or not text[index - 1].isspace()):
                join = _JOIN.match(text, index)
                if join and _LEAD.match(text, join.end()):
                    joins.append((index, join.end()))
                    index = join.end()
                    continue
        index += 1
    yield from _split_clause(
        text,
        start,
        len(text),
        malformed or bool(stack) or quote is not None,
        joins,
        header_end,
    )


def _independent_other(fragment: str) -> bool:
    """Recognize a narrow complete speech act with no downstream K1 intent."""
    match = _OTHER_REQUEST.fullmatch(fragment)
    if match is None:
        return False
    subject = match["object"]
    return bool(
        _QUOTED_OBJECT.fullmatch(subject)
        or (
            _SIMPLE_OBJECT.fullmatch(subject)
            and not _SUBORDINATION.search(subject)
            and not set(subject.lower().split())
            & (_SCOPE_REFERENCES | _OBJECT_ATTACHMENTS)
        )
    )


def _local_annotation(fragment: str) -> bool:
    """Accept a bounded preposition with a single named scope."""
    if fragment[0] not in "([" or fragment[-1] != _OPEN_TO_CLOSE[fragment[0]]:
        return False
    match = _LOCAL_ADJUNCT.fullmatch(fragment[1:-1].strip())
    return match is not None and (
        match["name"].lower() not in _SCOPE_REFERENCES
        and not _SUBORDINATION.fullmatch(match["name"])
    )


def _intent(
    parsed: tuple[tuple[RequirementKey, ...], bool] | AbstentionReason,
) -> ObligationKind | None:
    if isinstance(parsed, AbstentionReason):
        return None
    return parsed[0][0][0]


def _forward_negative_block(
    text: str,
    clause: _Clause,
    remaining: Iterable[_Clause],
    preceding: Iterable[_Clause],
) -> bool:
    """A restricted command with an explicit, complete forward complement."""
    if clause.malformed or clause.header_end is None:
        return False
    header = text[clause.start : clause.header_end].strip()
    if not _FORWARD_NEGATIVE_HEADER.fullmatch(header):
        return False
    earlier: set[tuple[ObligationKind, str]] = set()
    for item in preceding:
        if item.uncertain_boundary:
            continue
        parsed = _parse(text[item.start : item.end].strip())
        if not isinstance(parsed, AbstentionReason):
            earlier.update(
                (kind, normalized_subject(subject)) for kind, subject, _ in parsed[0]
            )
    earlier_kinds = {kind for kind, _ in earlier}
    # A later qualifier can refer back across the block, so validate the
    # complete complement before releasing preceding requests.
    first = _Clause(clause.header_end + 1, clause.end, False)
    for item in chain((first,), remaining):
        fragment = text[item.start : item.end].strip()
        if not fragment and item is not first:
            continue
        parsed = _parse(fragment)
        if (
            item.malformed
            or item.header_end is not None
            or isinstance(parsed, AbstentionReason)
        ):
            return False
        for kind, subject, _ in parsed[0]:
            # Repeating the same request or using an open reference in the
            # same intent may withdraw the earlier obligation.
            if (
                (kind, normalized_subject(subject)) in earlier
                or (kind, "it") in earlier
                or (subject == "it" and kind in earlier_kinds)
            ):
                return False
    return True


def _clauses(text: str) -> Iterable[_Clause]:
    """Release a request group only when its outer context is established."""
    ready: list[_Clause] = []
    pending: list[_Clause] = []
    local_note: _Clause | None = None
    remaining = iter(_split_boundaries(text))
    for clause in remaining:
        fragment = text[clause.start : clause.end].strip()
        if not fragment:
            continue
        parsed = _parse(fragment)
        if local_note is not None:
            assert pending
            start = (ready or pending)[0].start
            # A static definition request starts a distinct task after a
            # locally scoped execution question. A second execution request
            # could inherit the same environment or time restriction.
            if (
                clause.malformed
                or clause.header_end is not None
                or _intent(parsed) is not ObligationKind.SOURCE_DEFINITION
            ):
                yield _Clause(
                    start, len(text), clause.malformed, uncertain_boundary=True
                )
                return
            ready.append(
                _Clause(
                    pending[0].start, local_note.end, False, uncertain_boundary=True
                )
            )
            pending.clear()
            local_note = None
        if not clause.malformed and clause.header_end is None:
            if not isinstance(parsed, AbstentionReason):
                pending.append(clause)
                continue
            if _independent_other(fragment):
                ready.extend(pending)
                pending.clear()
                ready.append(clause)
                continue
            if (
                len(pending) == 1
                and text[clause.end : clause.end + 1] == ";"
                and _local_annotation(fragment)
                and _intent(_parse(text[pending[0].start : pending[0].end].strip()))
                is ObligationKind.RUNTIME_OBSERVATION
            ):
                local_note = clause
                continue
        if _forward_negative_block(text, clause, remaining, chain(ready, pending)):
            yield from ready
            yield from pending
            yield _Clause(clause.start, len(text), False, uncertain_boundary=True)
            return
        if ready or pending or text[clause.end :].strip(" \t\r\n.;?"):
            start = (ready or pending)[0].start if ready or pending else clause.start
            yield _Clause(start, len(text), clause.malformed, uncertain_boundary=True)
            return
        yield clause
    if local_note is not None:
        yield _Clause(
            (ready or pending)[0].start, len(text), False, uncertain_boundary=True
        )
        return
    yield from ready
    yield from pending


_RULES = tuple(
    (kind, re.compile(pattern, _FLAGS), multiple)
    for kind, pattern, multiple in (
        (
            ObligationKind.SOURCE_DEFINITION,
            r"(?:locate|find) the definitions? of (?P<subject>.+)",
            True,
        ),
        (
            ObligationKind.SOURCE_DEFINITION,
            r"where (?:is|are) (?P<subject>.+) defined",
            True,
        ),
        (
            ObligationKind.CALL_TARGET,
            r"(?:identify|find) the (?:function|callable) (?:called|invoked) by (?P<subject>.+)",
            False,
        ),
        (
            ObligationKind.CALL_TARGET,
            r"which (?:function|callable) does (?P<subject>.+) (?:call|invoke)",
            False,
        ),
        (
            ObligationKind.BRANCH_CONDITION,
            r"(?:what guards|which conditions guard) (?P<subject>.+)",
            True,
        ),
        (
            ObligationKind.BRANCH_CONDITION,
            r"identify the guards for (?P<subject>.+)",
            True,
        ),
        (
            ObligationKind.RUNTIME_OBSERVATION,
            r"did (?P<subject>.+?) (?:run|execute)\b(?P<tail>.*)",
            False,
        ),
        (
            ObligationKind.RUNTIME_OBSERVATION,
            r"(?:check whether|determine whether) (?P<subject>.+?) (?:ran|executed)\b(?P<tail>.*)",
            False,
        ),
    )
)


def normalized_subject(subject: str) -> str:
    """Comparison key for an already validated identifier or named empty call."""
    path = subject.removesuffix("()")
    return (
        ".".join(normalize("NFKC", part) for part in path.split("."))
        + subject[len(path) :]
    )


def _subject(text: str) -> str | None:
    text = text.strip()
    tick = chr(96)
    if text.startswith(tick) and text.endswith(tick):
        text = text[1:-1]
    path = text.removesuffix("()")
    if all(
        piece.isidentifier() and not keyword.iskeyword(normalized_subject(piece))
        for piece in path.split(".")
    ):
        return text
    return None


def valid_subject(subject: str) -> bool:
    """Check an exact, undecorated subject before using it as an input key."""
    return _subject(subject) == subject


def _subjects(text: str, multiple: bool) -> tuple[str, ...] | None:
    # An identifier enclosed in backticks cannot contain an unquoted list separator.
    terms = _LIST_JOIN.split(text) if multiple else [text]
    subjects = tuple(_subject(term) for term in terms)
    return (
        tuple(item for item in subjects if item is not None) if all(subjects) else None
    )


def _parse(text: str) -> tuple[tuple[RequirementKey, ...], bool] | AbstentionReason:
    for kind, pattern in _PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            if _subject(match["target"]) is None:
                return AbstentionReason.UNSUPPORTED_EXPRESSION
            return (
                (
                    kind,
                    match["target"],
                    _canonical_scope(match.groupdict().get("scope")),
                ),
            ), True
    text = _SPACE.sub(" ", text)
    for kind, pattern, multiple in _RULES:
        match = pattern.fullmatch(text)
        if match is None:
            continue
        tail = match.groupdict().get("tail", "")
        if tail and not re.fullmatch(r"\s+in\s+the\s+last\s+job", tail, _FLAGS):
            return AbstentionReason.UNSUPPORTED_SCOPE
        subjects = _subjects(match["subject"], multiple)
        if subjects is None:
            return AbstentionReason.UNSUPPORTED_EXPRESSION
        return tuple(
            (kind, name, "last job" if tail else None) for name in subjects
        ), False
    return AbstentionReason.UNSUPPORTED_INTENT


class _References:
    def __init__(self) -> None:
        self.named: set[str] = set()
        self.unnamed_callee = False

    def resolve(self, key: RequirementKey) -> RequirementKey:
        kind, subject, scope = key
        if kind is ObligationKind.CALL_TARGET:
            self.unnamed_callee = True
        if subject != "it":
            self.named.add(subject)
        elif (
            kind is ObligationKind.RUNTIME_OBSERVATION
            and not self.unnamed_callee
            and len(self.named) == 1
        ):
            subject = next(iter(self.named))
        return kind, subject, scope


def _normalized_anchors(
    exact: Mapping[RequirementKey, SourceLocation | None],
) -> dict[RequirementKey, SourceLocation | None]:
    result: dict[RequirementKey, SourceLocation | None] = {}
    for (kind, subject, scope), span in exact.items():
        key = (kind, normalized_subject(subject), scope)
        if key not in result:
            result[key] = span
        elif result[key] != span:
            result[key] = None
    return result


def recognize_candidate(
    query: UserQuery,
    *,
    files: Mapping[SourceID, SourceFile],
    anchors: AnchorMap | None = None,
) -> RecognitionResult:
    """Recognize complete supported clauses without consuming answers or labels."""
    query = UserQuery.model_validate(query.model_dump(warnings="error"))
    anchor_rows = {key: tuple(locations) for key, locations in (anchors or {}).items()}
    file_ids = {
        location.file_id for location in chain.from_iterable(anchor_rows.values())
    }
    checked_files = {
        key: SourceFile.model_validate(files[key].model_dump(warnings="error"))
        for key in file_ids
        if key in files
    }
    if any(not valid_subject(subject) for _, subject, _ in anchor_rows):
        raise ValueError("invalid raw anchor subject")
    exact = _index_anchors(query, checked_files, anchor_rows)
    normalized = _normalized_anchors(exact)
    references = _References()
    legacy_context = True
    occurrences: Counter[RequirementKey] = Counter()
    legacy: list[tuple[int, RecognitionRecord]] = []
    additions: list[tuple[int, RecognitionRecord]] = []
    seen_legacy: set[RequirementKey] = set()
    seen_additions: set[RequirementKey] = set()
    abstentions = []
    for clause in _clauses(query.text):
        text = query.text[clause.start : clause.end].strip()
        if not text:
            continue
        if clause.malformed:
            parsed = AbstentionReason.MALFORMED_CLAUSE
        elif clause.uncertain_boundary:
            parsed = AbstentionReason.UNCERTAIN_BOUNDARY
        else:
            parsed = _parse(text)
        if isinstance(parsed, AbstentionReason):
            abstentions.append(Abstention(clause.start, clause.end, parsed))
            references = _References()
            legacy_context = False
            continue
        keys, is_legacy = parsed
        seen = seen_legacy if is_legacy else seen_additions
        for raw in keys:
            kind, subject, scope = references.resolve(raw)
            key = (kind, subject, scope)
            occurrence = None
            if subject == "it":
                abstentions.append(
                    Abstention(
                        clause.start,
                        clause.end,
                        AbstentionReason.AMBIGUOUS_REFERENCE,
                    )
                )
                # Preserve open v1 records on uninterrupted legacy sequences.
                # An unsupported or new clause cannot bridge legacy context.
                if not legacy_context or not references.named:
                    continue
                occurrences[key] += 1
                occurrence = occurrences[key]
            elif key in seen:
                continue
            seen.add(key)
            anchor = None
            if subject != "it":
                anchor = (
                    exact.get(key)
                    if is_legacy
                    else normalized.get((kind, normalized_subject(subject), scope))
                )
            obligation = _make_obligation(
                query, key, occurrence=occurrence, anchor=anchor
            )
            validate_obligation(obligation, query, files=checked_files)
            entry = (
                clause.start,
                RecognitionRecord(
                    query.revision, obligation, subject, scope, occurrence
                ),
            )
            (legacy if is_legacy else additions).append(entry)
        if any(raw[1] != "it" for raw in keys):
            legacy_context = legacy_context and is_legacy

    legacy_ids = {item.obligation.obligation_id for _, item in legacy}
    combined = legacy + [
        (start, item)
        for start, item in additions
        if item.obligation.obligation_id not in legacy_ids
    ]
    combined.sort(key=lambda entry: entry[0])
    return RecognitionResult(
        CANDIDATE_VERSION,
        query,
        tuple(record for _, record in combined),
        tuple(abstentions),
    )


def recognize_legacy(
    query: UserQuery,
    *,
    files: Mapping[SourceID, SourceFile],
    anchors: AnchorMap | None = None,
) -> RecognitionResult:
    """Expose structured keys for the actual unchanged K1 outputs in offline tests."""
    obligations = generate_obligations(query, files=files, anchors=anchors)
    keys = _distinct_requirements(_match_requirements(query.text))
    counts: Counter[RequirementKey] = Counter()
    records = []
    for obligation, (kind, subject, scope) in zip(obligations, keys, strict=True):
        key = kind, subject, _canonical_scope(scope)
        counts[key] += 1
        records.append(
            RecognitionRecord(
                query.revision,
                obligation,
                subject,
                key[2],
                counts[key] if subject == "it" else None,
            )
        )
    return RecognitionResult(LEGACY_VERSION, query, tuple(records))
