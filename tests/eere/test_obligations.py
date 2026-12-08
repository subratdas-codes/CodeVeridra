from uuid import UUID

import pytest
from pydantic import ValidationError

from src.eere.obligations import (
    _distinct_requirements,
    _make_obligation,
    _match_requirements,
    generate_obligations,
)
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.recovery import EvidenceObligation, validate_obligation
from src.schemas.recovery import ObligationKind as Kind
from src.schemas.repository import CommitRef, SourceFile, SourceLocation


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Where is login defined?", [(Kind.SOURCE_DEFINITION, "login", None)]),
        ("Which function does charge call?", [(Kind.CALL_TARGET, "charge", None)]),
        ("What guards send()?", [(Kind.BRANCH_CONDITION, "send()", None)]),
        (
            "Did send() run in the last job?",
            [(Kind.RUNTIME_OBSERVATION, "send()", "last job")],
        ),
        (
            "What guards send(), and did it run?",
            [
                (Kind.BRANCH_CONDITION, "send()", None),
                (Kind.RUNTIME_OBSERVATION, "it", None),
            ],
        ),
        (
            "What guards send(), and did it run in the last job?",
            [
                (Kind.BRANCH_CONDITION, "send()", None),
                (Kind.RUNTIME_OBSERVATION, "it", "last job"),
            ],
        ),
        (
            "Did send() run? What guards send()?",
            [
                (Kind.RUNTIME_OBSERVATION, "send()", None),
                (Kind.BRANCH_CONDITION, "send()", None),
            ],
        ),
        (
            "What guards send()? What guards send()?",
            [(Kind.BRANCH_CONDITION, "send()", None)] * 2,
        ),
        (
            "WHERE IS PaymentService defined?",
            [(Kind.SOURCE_DEFINITION, "PaymentService", None)],
        ),
        (
            "What guards payment._send_2()?",
            [(Kind.BRANCH_CONDITION, "payment._send_2()", None)],
        ),
        (
            "Where is process_payment defined?",
            [(Kind.SOURCE_DEFINITION, "process_payment", None)],
        ),
    ],
)
def test_explicit_candidates(question, expected):
    assert _match_requirements(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Can send() run?",
        "Hello, how are you?",
        "",
        "What guards send(invoice)?",
        "What guards send-payment?",
        "What guards payment..send()?",
        "What guards send().retry?",
        "What guards sendé?",
        "Did send() run in production?",
        "Did send() run in the last job on staging?",
        "Did send() not run?",
        "Did not run?",
        "Do not ask what guards send().",
    ],
)
def test_unrecognized_clauses(question):
    assert _match_requirements(question) == []


GUARD = Kind.BRANCH_CONDITION
RUN = Kind.RUNTIME_OBSERVATION
SEND_GUARD = (GUARD, "send()", None)
RETRY_GUARD = (GUARD, "retry()", None)
IT_RUN = (RUN, "it", None)
SEND_RUN = (RUN, "send()", None)


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        ([], []),
        ([SEND_GUARD, RETRY_GUARD, SEND_GUARD], [SEND_GUARD, RETRY_GUARD]),
        ([SEND_GUARD, SEND_GUARD, IT_RUN], [SEND_GUARD, SEND_RUN]),
        ([IT_RUN, IT_RUN, SEND_GUARD], [IT_RUN, IT_RUN, SEND_GUARD]),
        (
            [SEND_GUARD, RETRY_GUARD, IT_RUN, IT_RUN],
            [SEND_GUARD, RETRY_GUARD, IT_RUN, IT_RUN],
        ),
        (
            [(Kind.CALL_TARGET, "charge", None), IT_RUN],
            [(Kind.CALL_TARGET, "charge", None), IT_RUN],
        ),
        (
            [SEND_GUARD, (GUARD, "it", None), (GUARD, "it", None)],
            [SEND_GUARD, (GUARD, "it", None), (GUARD, "it", None)],
        ),
    ],
)
def test_reference_context_and_first_occurrence(candidates, expected):
    original = candidates.copy()
    assert _distinct_requirements(candidates) == expected
    assert candidates == original


def test_kind_is_part_of_identity():
    candidates = [(kind, "send()", None) for kind in Kind]
    assert _distinct_requirements(candidates * 2) == candidates


def test_target_spelling_is_part_of_identity():
    targets = ["Send()", "send()", "send", "payment.send()", "it()", "worker.it", "IT"]
    candidates = [(RUN, target, None) for target in targets]
    assert _distinct_requirements(candidates * 2) == candidates


def test_only_supported_scope_is_normalized_for_comparison():
    scopes = [None, "LAST  JOB", "last job", "JOB-A", "job-a", "job  A", "job A"]
    candidates = [(RUN, "send()", scope) for scope in scopes]
    assert _distinct_requirements(candidates) == [
        (RUN, "send()", scope)
        for scope in [None, "LAST  JOB", "JOB-A", "job-a", "job  A", "job A"]
    ]


def test_billing_question_resolves_before_deduplication():
    question = "What guards send()? Did it run in the last job? Did send() run in the last job?"
    candidates = _match_requirements(question)
    assert _distinct_requirements(candidates) == [
        SEND_GUARD,
        (RUN, "send()", "last job"),
    ]
    assert candidates == [
        SEND_GUARD,
        (RUN, "it", "last job"),
        (RUN, "send()", "last job"),
    ]


def test_each_question_starts_with_fresh_context():
    assert _distinct_requirements([SEND_GUARD, IT_RUN]) == [SEND_GUARD, SEND_RUN]
    assert _distinct_requirements([IT_RUN, IT_RUN]) == [IT_RUN, IT_RUN]


def billing_query(
    *,
    query_id=1,
    repo="synthetic/billing-Δ",
    commit="1" * 40,
    text="What guards send(), and did it run in the last job?",
):
    return UserQuery(
        query_id=UUID(int=query_id),
        revision=CommitRef(repo_id=repo, commit=commit),
        text=text,
    )


def test_v1_uuid_fixture_and_replay():
    query = billing_query()
    candidate = (RUN, "send()", "LAST  JOB")
    record = _make_obligation(query, candidate)
    # Independent Node crypto SHA-1 calculation, using RFC namespace bytes and JSON.stringify.
    assert record.obligation_id == UUID("12668e22-131e-551a-9875-4281b8e9a634")
    assert record.obligation_id.version == 5
    assert record == _make_obligation(
        UserQuery.model_validate_json(query.model_dump_json()), candidate
    )
    assert record.query_id == query.query_id
    assert record.anchor is None


@pytest.mark.parametrize(
    "change",
    [{"query_id": 2}, {"repo": "other"}, {"commit": "2" * 40}, {"commit": "1" * 64}],
)
def test_query_and_revision_identity(change):
    original = _make_obligation(billing_query(), SEND_RUN)
    changed = _make_obligation(billing_query(**change), SEND_RUN)
    assert changed.obligation_id != original.obligation_id


def test_target_spelling_and_kind_change_uuid():
    ids = [
        _make_obligation(billing_query(), (kind, target, None)).obligation_id
        for kind in Kind
        for target in ["send", "send()", "Send()", "payment.send()", "it()", "IT"]
    ]
    assert len(set(ids)) == len(ids)


def test_scope_identity_and_wording():
    query = billing_query()
    scopes = [None, "null", "JOB-A", "job-a", "", "last job"]
    records = [_make_obligation(query, (RUN, "send()", scope)) for scope in scopes]
    assert len({record.obligation_id for record in records}) == len(scopes)
    assert records[-1] == _make_obligation(query, (RUN, "send()", "LAST\t JOB"))
    assert (
        records[2].requirement == 'Establish whether send() ran within scope "JOB-A".'
    )


def test_serialized_fields_keep_their_boundaries():
    # Joining target and scope with a pipe would give the same name for both.
    left = (RUN, 'a|"Δ', "b\\c")
    right = (RUN, "a", '"Δ|b\\c')
    assert "|".join(left) == "|".join(right)
    assert (
        _make_obligation(billing_query(), left).obligation_id
        != _make_obligation(billing_query(), right).obligation_id
    )


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        (Kind.SOURCE_DEFINITION, "Locate the source definition of send()."),
        (
            Kind.CALL_TARGET,
            "Identify the function called by send() at the relevant call site.",
        ),
        (GUARD, "Identify the enclosing conditions guarding send()."),
        (RUN, "Establish whether send() ran."),
    ],
)
def test_v1_templates(kind, text):
    record = _make_obligation(billing_query(), (kind, "send()", None))
    assert isinstance(record, EvidenceObligation)
    assert record.kind == kind
    assert record.requirement == text


@pytest.mark.parametrize("kind", list(Kind))
def test_unresolved_occurrences_are_stable_and_distinct(kind):
    query = billing_query()
    candidate = (kind, "it", None)
    first = _make_obligation(query, candidate, occurrence=1)
    second = _make_obligation(query, candidate, occurrence=2)
    assert first.obligation_id != second.obligation_id
    assert second == _make_obligation(query, candidate, occurrence=2)
    assert 'unresolved referent of "it" (occurrence 2)' in second.requirement
    assert second.anchor is None


@pytest.mark.parametrize("occurrence", [None, 0, -1, True, False, 1.0, "1"])
def test_invalid_unresolved_occurrence(occurrence):
    with pytest.raises(ValueError, match="positive integer"):
        _make_obligation(billing_query(), IT_RUN, occurrence=occurrence)


def test_named_target_rejects_occurrence():
    with pytest.raises(ValueError, match="only valid"):
        _make_obligation(billing_query(), SEND_RUN, occurrence=1)


def test_anchor_changes_only_location_and_validator_checks_snapshot():
    query = billing_query()
    file_id = query.revision.file_id_for("billing.py")
    source = SourceFile(
        file_id=file_id, revision=query.revision, path="billing.py", line_count=7
    )
    files = {file_id: source}
    original = _make_obligation(query, SEND_GUARD)
    for start in [4, 2]:
        anchor = SourceLocation(file_id=file_id, start_line=start, end_line=4)
        anchored = _make_obligation(query, SEND_GUARD, anchor=anchor)
        assert anchored.anchor == anchor
        assert anchored.obligation_id == original.obligation_id
        validate_obligation(anchored, query, files=files)
    other = billing_query(commit="2" * 40)
    stale = _make_obligation(other, SEND_GUARD, anchor=anchor)
    with pytest.raises(ValueError, match="different repository snapshot"):
        validate_obligation(stale, other, files=files)


def test_billing_text_to_obligations():
    query = billing_query()
    candidates = _distinct_requirements(_match_requirements(query.text))
    records = [_make_obligation(query, candidate) for candidate in candidates]
    assert [(r.kind, r.requirement) for r in records] == [
        (GUARD, "Identify the enclosing conditions guarding send()."),
        (RUN, "Establish whether send() ran in the last job."),
    ]
    assert len({r.obligation_id for r in records}) == 2
    for record in records:
        validate_obligation(record, query, files={})


@pytest.fixture
def billing_file():
    revision = billing_query().revision
    return SourceFile(
        file_id=revision.file_id_for("billing.py"),
        revision=revision,
        path="billing.py",
        line_count=7,
    )


def span(file, start, end):
    return SourceLocation(file_id=file.file_id, start_line=start, end_line=end)


def test_public_billing_handoff_and_replay(billing_file):
    query = billing_query()
    files = {billing_file.file_id: billing_file}
    location = span(billing_file, 2, 4)
    expected = [
        _make_obligation(query, SEND_GUARD, anchor=location),
        _make_obligation(query, (RUN, "send()", "last job")),
    ]
    for _ in range(2):
        records = generate_obligations(
            query, files=files, anchors={SEND_GUARD: iter([location, location])}
        )
        assert records == expected
        assert records[1].obligation_id == UUID("12668e22-131e-551a-9875-4281b8e9a634")
        for record in records:
            validate_obligation(record, query, files=files)
    unanchored = generate_obligations(query, files={})
    assert [r.obligation_id for r in unanchored] == [r.obligation_id for r in expected]
    assert all(r.anchor is None for r in unanchored)


def test_public_four_kinds_and_duplicate_in_question_order():
    query = billing_query(
        text="Did send() run? Where is Login defined? What guards send()? "
        "Which function does charge call? What guards send()?"
    )
    expected = [
        SEND_RUN,
        (Kind.SOURCE_DEFINITION, "Login", None),
        SEND_GUARD,
        (Kind.CALL_TARGET, "charge", None),
    ]
    assert generate_obligations(query, files={}) == [
        _make_obligation(query, c) for c in expected
    ]


def test_unresolved_numbers_are_local_to_canonical_identity(billing_file):
    prefix = "What guards send()? What guards retry()? "
    tail = "Did it run in the LAST  JOB? Did it run? What guards it? Did it run in the last job?"
    query = billing_query(text=prefix + tail)
    scoped = (RUN, "it", "last job")
    expected = [
        _make_obligation(query, c, occurrence=n)
        for c, n in [(scoped, 1), (IT_RUN, 1), ((GUARD, "it", None), 1), (scoped, 2)]
    ]
    for extra in ["", "Where is Account defined? "]:
        variant = billing_query(text=prefix + extra + tail)
        records = generate_obligations(
            variant,
            files={billing_file.file_id: billing_file},
            anchors={scoped: [span(billing_file, 4, 4)]},
        )
        assert records[-4:] == expected
        assert len({r.obligation_id for r in records}) == len(records)


def test_unnamed_callee_keeps_runtime_reference_open():
    query = billing_query(text="Which function does charge call? Did it run?")
    assert generate_obligations(query, files={})[1] == _make_obligation(
        query, IT_RUN, occurrence=1
    )


@pytest.mark.parametrize("options", [None, {}, {SEND_GUARD: []}])
def test_absent_anchor_options(options):
    assert all(
        r.anchor is None
        for r in generate_obligations(billing_query(), files={}, anchors=options)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_canonical_anchor_groups_stay_ambiguous(billing_file, reverse):
    query = billing_query()
    first, second = span(billing_file, 2, 4), span(billing_file, 4, 4)
    if reverse:
        first, second = second, first
    key = (RUN, "send()", "last job")
    variant = (RUN, "send()", "LAST  JOB")
    files = {billing_file.file_id: billing_file}
    records = generate_obligations(
        query, files=files, anchors={variant: iter([first]), key: iter([second, first])}
    )
    assert records == generate_obligations(query, files=files)
    records = generate_obligations(
        query, files=files, anchors={variant: iter([first]), key: iter([first])}
    )
    assert records[0].anchor is None
    assert records[1].anchor == first


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("unknown", "unknown anchor file"),
        ("misindexed", "different file_id"),
        ("stale", "different repository snapshot"),
        ("too_long", "line_count"),
    ],
)
def test_invalid_anchors_even_on_unused_keys(billing_file, problem, message):
    query = billing_query(text="Hello")
    files = {billing_file.file_id: billing_file}
    location = span(billing_file, 2, 4)
    if problem in {"unknown", "misindexed"}:
        location = SourceLocation(file_id="f" * 32, start_line=2, end_line=4)
        if problem == "misindexed":
            files[location.file_id] = billing_file
    elif problem == "stale":
        query = billing_query(text="Hello", commit="2" * 40)
    else:
        location = span(billing_file, 2, 8)
    with pytest.raises(ValueError, match=message):
        generate_obligations(query, files=files, anchors={SEND_GUARD: [location]})


def test_invalid_after_ambiguity_still_raises(billing_file):
    options = [
        span(billing_file, 4, 4),
        span(billing_file, 2, 4),
        span(billing_file, 4, 8),
    ]
    with pytest.raises(ValueError, match="line_count"):
        generate_obligations(
            billing_query(),
            files={billing_file.file_id: billing_file},
            anchors={SEND_GUARD: iter(options)},
        )


@pytest.mark.parametrize(
    "change", [{"start_line": 0}, {"end_line": 1}, {"file_id": "invalid"}]
)
def test_malformed_anchor_fields(billing_file, change):
    location = span(billing_file, 2, 4)
    with pytest.raises(ValidationError):
        SourceLocation.model_validate(location.model_dump() | change)
    with pytest.raises(ValidationError):
        generate_obligations(
            billing_query(),
            files={billing_file.file_id: billing_file},
            anchors={SEND_GUARD: [location.model_copy(update=change)]},
        )


@pytest.mark.parametrize(
    "claim", ["send() is guarded by approved.", "send() ran in the last job."]
)
def test_matching_draft_cannot_remove_requirements(claim):
    query = billing_query()
    draft = GeneratedAnswer(
        answer_id=UUID(int=3), query_id=query.query_id, claims=[AnswerClaim(text=claim)]
    )
    assert generate_obligations(query, files={}, draft=draft) == generate_obligations(
        query, files={}
    )


def test_empty_result_and_draft_check_precedes_anchors(billing_file):
    query = billing_query(text="Hello")
    options = {SEND_GUARD: [span(billing_file, 2, 4)]}
    assert (
        generate_obligations(
            query, files={billing_file.file_id: billing_file}, anchors=options
        )
        == []
    )
    draft = GeneratedAnswer(
        answer_id=UUID(int=3),
        query_id=UUID(int=2),
        claims=[AnswerClaim(text="Unknown.")],
    )
    with pytest.raises(ValueError, match="draft and query IDs differ"):
        generate_obligations(query, files={}, anchors=options, draft=draft)
