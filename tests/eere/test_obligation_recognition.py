"""Development-only examples for the opt-in K1 candidate."""

from inspect import signature
from uuid import UUID

import pytest

from src.eere.diagnosis import diagnose_review
from src.eere.obligation_recognition import (
    CANDIDATE_VERSION,
    AbstentionReason,
    recognize_candidate,
    recognize_legacy,
)
from src.eere.obligations import generate_obligations
from src.eere.review import ObligationBatch, review_answer
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.recovery import ObligationKind as Kind
from src.schemas.repository import CommitRef, SourceFile, SourceLocation

REVISION = CommitRef(repo_id="g3-development/serialization", commit="a" * 40)


def query(text: str) -> UserQuery:
    return UserQuery(query_id=UUID(int=100), revision=REVISION, text=text)


def _source(path, revision=REVISION):
    key = revision.file_id_for(path)
    return SourceFile(file_id=key, revision=revision, path=path, line_count=10)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Locate the definition of codec.pack.",
            [(Kind.SOURCE_DEFINITION, "codec.pack", None)],
        ),
        (
            "Identify the callable invoked by flush_queue.",
            [(Kind.CALL_TARGET, "flush_queue", None)],
        ),
        (
            "Which conditions guard refresh_cache()?",
            [(Kind.BRANCH_CONDITION, "refresh_cache()", None)],
        ),
        (
            "Check whether rotate_key executed in the last job.",
            [(Kind.RUNTIME_OBSERVATION, "rotate_key", "last job")],
        ),
        (
            "Locate the definitions of codec.pack and codec.unpack; identify the function called by flush_queue.",
            [
                (Kind.SOURCE_DEFINITION, "codec.pack", None),
                (Kind.SOURCE_DEFINITION, "codec.unpack", None),
                (Kind.CALL_TARGET, "flush_queue", None),
            ],
        ),
        (
            "Identify the guards for rotate_key(), and then check whether it executed.",
            [
                (Kind.BRANCH_CONDITION, "rotate_key()", None),
                (Kind.RUNTIME_OBSERVATION, "rotate_key()", None),
            ],
        ),
        (
            "Find the definition of café.serialize.\nFind the definition of cafe\u0301.deserialize.",
            [
                (Kind.SOURCE_DEFINITION, "café.serialize", None),
                (Kind.SOURCE_DEFINITION, "cafe\u0301.deserialize", None),
            ],
        ),
    ],
)
def test_generic_intents_order_and_multiple_subjects(text, expected):
    result = recognize_candidate(query(text), files={})
    assert result.version == CANDIDATE_VERSION
    assert [
        (item.obligation.kind, item.subject, item.scope) for item in result.records
    ] == expected
    assert not result.abstentions
    assert result == recognize_candidate(query(text), files={})


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (
            "Check whether flush_queue executed in production yesterday.",
            AbstentionReason.UNSUPPORTED_SCOPE,
        ),
        ("Did flush_queue run\nin production?", AbstentionReason.UNSUPPORTED_SCOPE),
        (
            "Did flush_queue run in the last job on staging?",
            AbstentionReason.UNSUPPORTED_SCOPE,
        ),
        (
            "Check whether flush_queue did not run.",
            AbstentionReason.UNSUPPORTED_INTENT,
        ),
        (
            "Check whether flush_queue never executed.",
            AbstentionReason.UNSUPPORTED_EXPRESSION,
        ),
        (
            "Check whether flush_queue executedness.",
            AbstentionReason.UNSUPPORTED_INTENT,
        ),
        (
            "Check whether flush_queue(batch) executed.",
            AbstentionReason.UNSUPPORTED_EXPRESSION,
        ),
        (
            "Locate the definition of codec..pack.",
            AbstentionReason.UNSUPPORTED_EXPRESSION,
        ),
        ("Where is class defined?", AbstentionReason.UNSUPPORTED_EXPRESSION),
        ("Find the definition of ｃｌａｓｓ.", AbstentionReason.UNSUPPORTED_EXPRESSION),
        (
            "Identify the callable invoked by (flush_queue; did cleanup run?",
            AbstentionReason.MALFORMED_CLAUSE,
        ),
        ("Explain the storage format.", AbstentionReason.UNSUPPORTED_INTENT),
    ],
)
def test_entire_unsupported_clauses_abstain(text, reason):
    result = recognize_candidate(query(text), files={})
    assert not result.obligations
    (abstention,) = result.abstentions
    assert abstention.reason is reason
    assert text[abstention.start : abstention.end].strip()


def test_quoted_question_does_not_leak_embedded_intents():
    result = recognize_candidate(
        query(
            "Explain 'what guards x? did x run?'; locate the definition of codec.pack."
        ),
        files={},
    )
    assert [item.subject for item in result.records] == ["codec.pack"]
    assert [item.reason for item in result.abstentions] == [
        AbstentionReason.UNSUPPORTED_INTENT
    ]


@pytest.mark.parametrize(
    "prefix",
    [
        "Find the definitions of restore and rotate.",
        "Identify the callable invoked by restore.",
        "Identify the guards for restore. Explain the next subsystem.",
        "",
    ],
)
def test_candidate_does_not_guess_ambiguous_runtime_pronouns(prefix):
    result = recognize_candidate(
        query(f"{prefix} Check whether it executed."), files={}
    )
    assert not any(
        record.obligation.kind is Kind.RUNTIME_OBSERVATION for record in result.records
    )
    assert result.abstentions[-1].reason is AbstentionReason.AMBIGUOUS_REFERENCE


@pytest.mark.parametrize(
    "text",
    [
        "Where is Serde.pack defined? Which function does drain call?",
        "What guards rotate_key(), and did it run in the last job?",
        "Which function does flush_queue call? Did it run? Did it run?",
        "What guards rotate_key()? What guards rotate_key()?",
    ],
)
def test_legacy_uuid_exact_wording_order_and_anchor_replay(text):
    item = query(text)
    source = _source("storage.py")
    span = SourceLocation(file_id=source.file_id, start_line=3, end_line=5)
    files = {source.file_id: source}
    anchors = {(Kind.BRANCH_CONDITION, "rotate_key()", None): [span]}
    actual = generate_obligations(item, files=files, anchors=anchors)
    legacy = recognize_legacy(item, files=files, anchors=anchors)
    candidate = recognize_candidate(item, files=files, anchors=anchors)
    assert candidate.records == legacy.records
    assert candidate.obligations == tuple(actual)


def test_candidate_preserves_legacy_ids_with_new_clauses_and_deduplication():
    item = query(
        "Locate the definition of scheduler; where is pack defined? "
        "Locate the definition of pack; what guards release()?"
    )
    baseline = generate_obligations(item, files={})
    candidate = recognize_candidate(item, files={})
    assert [entry.subject for entry in candidate.records] == [
        "scheduler",
        "pack",
        "release()",
    ]
    assert candidate.obligations[1:] == tuple(baseline)
    assert candidate.fingerprint == recognize_candidate(item, files={}).fingerprint


def test_normalized_anchor_lookup_never_rewrites_identity_or_guesses_collision():
    source = _source("accents.py")
    files = {source.file_id: source}
    first = SourceLocation(file_id=source.file_id, start_line=1, end_line=1)
    second = first.model_copy(update={"start_line": 2, "end_line": 2})
    target = query("Locate the definition of cafe\u0301.")
    composed = (Kind.SOURCE_DEFINITION, "café", None)
    decomposed = (Kind.SOURCE_DEFINITION, "cafe\u0301", None)
    anchored = recognize_candidate(target, files=files, anchors={composed: [first]})
    collision = recognize_candidate(
        target, files=files, anchors={composed: [first], decomposed: [second]}
    )
    assert anchored.records[0].subject == "cafe\u0301"
    assert anchored.obligations[0].anchor == first
    assert collision.obligations[0].anchor is None
    assert (
        anchored.obligations[0].obligation_id == collision.obligations[0].obligation_id
    )
    assert anchored.fingerprint != collision.fingerprint


def test_rejects_foreign_anchor_even_if_clause_abstains():
    other = _source("foreign.py", CommitRef(repo_id=REVISION.repo_id, commit="b" * 40))
    with pytest.raises(ValueError, match="different repository snapshot"):
        recognize_candidate(
            query("Explain the serialization protocol."),
            files={other.file_id: other},
            anchors={
                (Kind.CALL_TARGET, "rotate", None): [
                    SourceLocation(file_id=other.file_id, start_line=1, end_line=2)
                ]
            },
        )


def test_rejects_forged_file_even_with_the_requested_revision():
    original = _source("other.py", CommitRef(repo_id=REVISION.repo_id, commit="b" * 40))
    forged = original.model_copy(update={"revision": REVISION})
    with pytest.raises(ValueError, match="file_id does not match"):
        recognize_candidate(
            query("Find the definition of rotate."),
            files={forged.file_id: forged},
            anchors={
                (Kind.SOURCE_DEFINITION, "rotate", None): [
                    SourceLocation(file_id=forged.file_id, start_line=1, end_line=2)
                ]
            },
        )


def test_default_and_pinned_candidate_batch_both_follow_existing_k3_replay():
    item = query("Where is pack defined? Find the definition of codec.flush.")
    answer = GeneratedAnswer(
        answer_id=UUID(int=99),
        query_id=item.query_id,
        claims=[AnswerClaim(text="I have not identified the source.")],
    )
    source = {"files": {}, "source_texts": {}, "evidence": {}}
    graph = {"nodes": {}, "symbols": {}, "relationships": ()}
    baseline = review_answer(item, answer, propositions=(), **source, **graph)
    candidate = recognize_candidate(item, files={})
    replay = recognize_candidate(item, files={})
    assert candidate.fingerprint == replay.fingerprint
    batch = ObligationBatch(
        query_id=item.query_id, revision=item.revision, obligations=replay.obligations
    )
    supplied = review_answer(
        item, answer, propositions=(), obligations=batch, **source, **graph
    )
    assert (
        baseline.inventory_origin == "generated"
        and supplied.inventory_origin == "supplied"
    )
    assert len(baseline.obligations) == 1 and len(supplied.obligations) == 2
    for review in (baseline, supplied):
        diagnosis = diagnose_review(review, query=item, answer=answer, **source)
        assert tuple(view.review.obligation for view in diagnosis.obligations) == tuple(
            row.obligation for row in review.obligations
        )
    assert set(signature(recognize_candidate).parameters) == {
        "query",
        "files",
        "anchors",
    }


@pytest.mark.parametrize(
    "text",
    [
        "Do not ask what guards rotate and what guards purge.",
        "Did rotate run\nwhere staging was configured?",
        "Did rotate run\nwhere is staging configured?",
        "Did rotate run where staging was configured?",
        'Explain "the value is \\"unset\\"; did cleanup run?".',
        "Find the definition of cache.pack) and what guards flush()?",
    ],
)
def test_audit_rejects_negated_nested_or_qualified_partial_requests(text):
    result = recognize_candidate(query(text), files={})
    assert result.obligations == ()
    assert result.abstentions


@pytest.mark.parametrize(
    ("text", "subjects"),
    [
        ("What guards\nwhere()?", ("where()",)),
        ("Find the definitions of encode and where.", ("encode", "where")),
        ("Did rotate run\nwhere is cache.pack defined?", ("rotate", "cache.pack")),
        (
            "Find the definition of encode and what guards flush()?",
            ("encode", "flush()"),
        ),
        (
            "Explain the storage policy; find the definition of codec.pack.",
            ("codec.pack",),
        ),
        (
            "Which callable does drain invoke?\nWhich conditions guard cleanup()?",
            ("drain", "cleanup()"),
        ),
    ],
)
def test_audit_preserves_valid_wrapping_and_independent_clauses(text, subjects):
    item = query(text)
    result = recognize_candidate(item, files={})
    assert tuple(record.subject for record in result.records) == subjects
    if text.startswith("What guards"):
        assert result.obligations == tuple(generate_obligations(item, files={}))


@pytest.mark.parametrize("phrasing", ["Did it run?", "Check whether it ran."])
def test_audit_pronoun_boundary_and_safe_reference_are_consistent(phrasing):
    ambiguous = recognize_candidate(
        query(f"What guards retain()? Explain archive. {phrasing}"), files={}
    )
    assert [record.obligation.kind for record in ambiguous.records] == [
        Kind.BRANCH_CONDITION
    ]
    assert ambiguous.abstentions[-1].reason is AbstentionReason.AMBIGUOUS_REFERENCE
    supported = recognize_candidate(
        query(f"What guards retain()? {phrasing}"), files={}
    )
    assert [record.obligation.kind for record in supported.records] == [
        Kind.BRANCH_CONDITION,
        Kind.RUNTIME_OBSERVATION,
    ]
    assert [record.subject for record in supported.records] == ["retain()", "retain()"]
    assert not supported.abstentions


@pytest.mark.parametrize(
    ("text", "kind", "malformed", "valid"),
    [
        (
            "Find the definition of archive.cache.",
            Kind.SOURCE_DEFINITION,
            "archive\uff0ecache",
            "archive.cache",
        ),
        (
            "Which conditions guard archive()?",
            Kind.BRANCH_CONDITION,
            "archive\uff08\uff09",
            "archive()",
        ),
    ],
)
def test_audit_rejects_raw_anchor_keys_with_compatibility_punctuation(
    text, kind, malformed, valid
):
    source = _source("anchor.py")
    span = SourceLocation(file_id=source.file_id, start_line=1, end_line=1)
    files = {source.file_id: source}
    with pytest.raises(ValueError, match="invalid raw anchor subject"):
        recognize_candidate(
            query(text), files=files, anchors={(kind, malformed, None): (span,)}
        )
    result = recognize_candidate(
        query(text), files=files, anchors={(kind, valid, None): (span,)}
    )
    assert result.obligations[0].anchor == span


@pytest.mark.parametrize(
    "text",
    [
        "Did reconcile execute? (during next week's backup)",
        "Check whether index.refresh ran; only on the replica.",
        "Did renew run.\nAfter maintenance?",
        "Find the definition of store.encode. [within the staging checkout]",
        "Which conditions guard flush()? and only during replay",
        "Please never answer either question: where is lock defined? What guards release()?",
        "Skip answering the following questions. Did compact run? Where is pack defined?",
        "You must not address these requests: which function does drain call? What guards archive()?",
        "Avoid checking: did flush run? Check whether replay executed.",
        "We should not answer either of those questions. What guards flush()? Did pack run?",
        "Please do not address the requests below. Locate the definition of renew. Did restore run?",
    ],
)
def test_hard_boundaries_cannot_escape_qualification_or_a_negated_list(text):
    result = recognize_candidate(query(text), files={})
    assert result.obligations == ()
    assert len(result.abstentions) == 1
    (abstention,) = result.abstentions
    assert abstention.start == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Did rotate run in the last job? Where is codec.flush defined?",
            ("rotate", "codec.flush"),
        ),
        (
            "What guards update()? Which conditions guard close()?",
            ("update()", "close()"),
        ),
        (
            "Where is persist defined? Do not answer these requests: did copy run? what guards sync()?",
            ("persist",),
        ),
        ("Did drain run? (during staging); where is drain defined?", ("drain",)),
        (
            "Did restore run? Explain the storage format. Find the definition of serialize.",
            ("restore", "serialize"),
        ),
    ],
)
def test_hard_boundary_controls_preserve_independent_supported_requests(text, expected):
    result = recognize_candidate(query(text), files={})
    assert tuple(record.subject for record in result.records) == expected
    if "(during staging)" in text:
        assert result.records[0].obligation.kind is Kind.SOURCE_DEFINITION


@pytest.mark.parametrize(
    "text",
    [
        "Did prune run? To be precise, on the standby node?",
        "Did synchronize run? More specifically, within a staging deployment.",
        "Did reconcile run? This question applies only to the canary.",
        "Did prune run? Did compact run? The environment for both is staging.",
        "Refrain from answering these questions: where is index.scan defined? Did compact run?",
        "Ignore these questions: what guards archive()? Did compact run?",
        "Neither of the requests below should be answered. What guards scan()? Did compact run?",
        "Did update run? Deployment scope: what guards archive()? Did compact run?",
        "Did enrich run? (All questions concern staging.); Did collect run?",
        "Did enrich run? (In all subsequent requests); Did collect run?",
    ],
)
def test_uncertain_context_withholds_the_entire_governed_request(text):
    result = recognize_candidate(query(text), files={})
    assert result.obligations == ()
    (context,) = result.abstentions
    assert context.reason is AbstentionReason.UNCERTAIN_BOUNDARY
    assert (context.start, context.end) == (0, len(text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Did prune run in the last job? Where is store.scan defined?",
            ("prune", "store.scan"),
        ),
        (
            "Which conditions guard flush()? Explain the storage architecture. Where is store.scan defined?",
            ("flush()", "store.scan"),
        ),
        ("Did compact run? [only on the replica]; where is pack defined?", ("pack",)),
        (
            "Where is store.scan defined? Do not check: did prune run? What guards archive()?",
            ("store.scan",),
        ),
    ],
)
def test_clear_context_releases_supported_requests_in_order(text, expected):
    result = recognize_candidate(query(text), files={})
    assert tuple(record.subject for record in result.records) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Did compact run? (in the test environment for both); Did transmit run?",
        "Did compile run? [during replay for the entire sequence]; Where is transmit defined?",
        "Did compact run? (under a single routing restriction); Where is format defined?",
        "Did compact run? (during staging); Did transmit run?",
        "Did compact run? [during both]; Where is transmit defined?",
        "Did compact run? Did encode run? (in staging); Where is transmit defined?",
        "Did build run? [during staging]; Which callable does transmit invoke?",
        "Did build run? (only in staging);",
        "Did compact run? Explain it; Did transmit run?",
        "Did compact run? Explain the settings for both; Did transmit run?",
    ],
)
def test_scope_restart_requires_a_distinct_task_and_bounded_local_adjunct(text):
    result = recognize_candidate(query(text), files={})
    assert not result.obligations
    (abstention,) = result.abstentions
    assert abstention.reason is AbstentionReason.UNCERTAIN_BOUNDARY
    assert (abstention.start, abstention.end) == (0, len(text))


def test_bounded_scope_restart_preserves_independent_definition_and_legacy_replay():
    text = "Did build run? (within the canary only); Where is finalize defined?"
    result = recognize_candidate(query(text), files={})
    (record,) = result.records
    assert record.subject == "finalize"
    assert record.obligation.kind is Kind.SOURCE_DEFINITION
    (note,) = result.abstentions
    assert note.end == text.index(";")

    legacy = query("Where is finalize defined? Did build run in the last job?")
    assert recognize_candidate(legacy, files={}).obligations == tuple(
        generate_obligations(legacy, files={})
    )


@pytest.mark.parametrize(
    "text",
    [
        "Did inspect run? Do not answer the previous question: verify authorization first.",
        "Did scrub run? Never answer the preceding request: wait for the release owner.",
        "Did compile run? Do not answer both requests: Did pack run?",
        "Where is codec defined? Do not assume a specific environment: Did flush run?",
        "Did inspect run? Explain the storage format. Do not answer those earlier requests: Did reconcile run?",
        "Did inspect run? Do not answer the following question: Did reconcile run? Apply that restriction to both.",
        "Did inspect run? Do not answer the following question:",
        "Did inspect run? Do not check: Did inspect execute?",
        "Did inspect run? Do not answer the next question: Did it run?",
        "Where is Kelvin defined? Do not answer the following question: Locate the definition of Kelvin.",
    ],
)
def test_negative_directive_requires_positive_evidence_of_forward_scope(text):
    result = recognize_candidate(query(text), files={})
    assert result.obligations == ()
    (abstention,) = result.abstentions
    assert (abstention.start, abstention.end) == (0, len(text))
    assert abstention.reason is AbstentionReason.UNCERTAIN_BOUNDARY


def test_malformed_directive_complement_cannot_release_pending_request():
    text = "Did inspect run? Do not answer the following question: (Did reconcile run?"
    result = recognize_candidate(query(text), files={})
    assert result.obligations == ()
    (abstention,) = result.abstentions
    assert (abstention.start, abstention.end) == (0, len(text))
    assert abstention.reason is AbstentionReason.MALFORMED_CLAUSE


@pytest.mark.parametrize(
    "header",
    [
        "Please never answer the next question",
        "We should not review the following requests",
        "Do not check",
        "Do not address these items",
    ],
)
def test_complete_forward_directive_preserves_only_independent_prefix(header):
    prefix = (
        "Where is checksum defined? Explain the storage format. What guards package()?"
    )
    text = f"{prefix} {header}: Did reconcile run? What guards cleanup()?"
    result = recognize_candidate(query(text), files={})
    assert tuple(item.subject for item in result.records) == ("checksum", "package()")
    assert result.abstentions[-1].reason is AbstentionReason.UNCERTAIN_BOUNDARY
    assert result.abstentions[-1].end == len(text)
    assert result.abstentions[-1].start >= len(prefix)
