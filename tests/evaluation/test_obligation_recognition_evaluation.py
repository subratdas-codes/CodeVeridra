"""Structured scoring and input isolation on development-only records."""

from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType
from uuid import UUID

import pytest

from src.eere.obligation_recognition import (
    RecognitionRecord,
    RecognitionResult,
    recognize_candidate,
    recognize_legacy,
)
from src.evaluation import obligation_recognition as evaluator
from src.evaluation.obligation_recognition import (
    CaseLabels,
    CaseStratum,
    Counts,
    FrozenRecognitionManifest,
    GoldObligation,
    RecognitionCase,
    ReplayInputs,
    Split,
    _threshold_failures,
    accuracy_gate_failures,
    compare_recognition,
    score_recognition,
)
from src.schemas.generation import UserQuery
from src.schemas.recovery import ObligationKind as Kind
from src.schemas.repository import CommitRef, SourceFile, SourceLocation


def _case(index, text):
    return RecognitionCase(
        f"development-{index}",
        f"development-family-{index}",
        Split.DEVELOPMENT,
        UserQuery(
            query_id=UUID(int=index),
            revision=CommitRef(repo_id="development/storage", commit="b" * 40),
            text=text,
        ),
    )


def _gold(case, kind, *subjects, **options):
    return GoldObligation(
        case.query.query_id, case.query.revision, kind, subjects, **options
    )


def _development_examples():
    first = _case(
        1, "Locate the definition of codec.pack; identify the function called by drain."
    )
    second = _case(2, "Explain the storage format without consulting source.")
    third = _case(3, "Where is rotate defined?")
    cases = first, second, third
    labels = (
        CaseLabels(
            first.case_id,
            first.query,
            (
                _gold(first, Kind.SOURCE_DEFINITION, "codec.pack"),
                _gold(first, Kind.CALL_TARGET, "drain"),
            ),
            mixed_intent=True,
        ),
        CaseLabels(second.case_id, second.query, expects_abstention=True),
        CaseLabels(
            third.case_id,
            third.query,
            (_gold(third, Kind.SOURCE_DEFINITION, "rotate"),),
        ),
    )
    return cases, labels


def test_maximum_matching_reassigns_a_broad_match_for_a_narrow_one():
    case = _case(4, "Find the definitions of left and right.")
    result = recognize_candidate(case.query, files={})
    labels = (
        _gold(case, Kind.SOURCE_DEFINITION, "left", "right"),
        _gold(case, Kind.SOURCE_DEFINITION, "left"),
    )
    report = compare_recognition(result, labels)
    assert report.pairs == ((0, 1), (1, 0))
    assert report.counts == Counts(2, 2, 2)
    assert compare_recognition(result, labels) == report


def test_duplicates_are_charged_without_duplicate_credit():
    case = _case(5, "Locate the definition of seal.")
    output = recognize_candidate(case.query, files={})
    (prediction,) = output.records
    first = _gold(case, Kind.SOURCE_DEFINITION, "seal")
    alternative = _gold(case, Kind.SOURCE_DEFINITION, "seal", "other")
    result = compare_recognition(
        replace(output, records=(prediction, prediction)), (first, alternative)
    )
    assert result.counts == Counts(1, 2, 2)
    assert result.counts.precision == result.counts.recall == Fraction(1, 2)
    with pytest.raises(ValueError, match="duplicate gold"):
        compare_recognition(output, (first, first))
    with pytest.raises(ValueError, match="incompatible requirements"):
        compare_recognition(
            replace(output, records=(prediction, replace(prediction, subject="other"))),
            (first,),
        )


def test_unicode_equivalence_is_explicit_and_anchor_accuracy_separate():
    case = _case(6, "Find the definition of cafe\u0301.")
    result = recognize_candidate(case.query, files={})
    location = SourceLocation(
        file_id=case.query.revision.file_id_for("source.py"), start_line=1, end_line=1
    )
    expected = _gold(case, Kind.SOURCE_DEFINITION, "café", anchors=(location,))
    pinned = SourceFile(
        file_id=location.file_id,
        revision=case.query.revision,
        path="source.py",
        line_count=1,
    )
    inputs = ReplayInputs({pinned.file_id: pinned})
    assert compare_recognition(result, (expected,), inputs=inputs).counts.matched == 0
    report = compare_recognition(
        result, (replace(expected, unicode_equivalence=True),), inputs=inputs
    )
    assert report.counts.matched == 1
    assert (report.anchor_checks, report.correct_anchors) == (1, 0)


def test_empty_and_wrong_scope_are_distinct():
    empty = recognize_candidate(_case(8, "Explain the protocol.").query, files={})
    assert compare_recognition(empty, ()).counts.precision is None
    assert compare_recognition(empty, ()).counts.recall is None
    case = _case(7, "Check whether drain executed in the last job.")
    result = recognize_candidate(case.query, files={})
    wrong_scope = _gold(case, Kind.RUNTIME_OBSERVATION, "drain")
    assert compare_recognition(result, (wrong_scope,)).counts == Counts(0, 1, 1)
    foreign = replace(
        wrong_scope, revision=CommitRef(repo_id="foreign", commit="b" * 40)
    )
    with pytest.raises(ValueError, match="one query and revision"):
        compare_recognition(result, (foreign,))


def test_development_report_keeps_complete_populations_and_no_obligations():
    cases, labels = _development_examples()
    before, after = (
        score_recognition(
            cases,
            tuple(recognizer(case.query, files={}) for case in cases),
            labels,
            split=Split.DEVELOPMENT,
        )
        for recognizer in (recognize_legacy, recognize_candidate)
    )
    assert before.counts == Counts(1, 1, 3)
    assert after.counts == Counts(3, 3, 3)
    assert (
        after.total_cases,
        after.complete_cases,
        after.mixed_cases,
        after.complete_mixed_cases,
    ) == (3, 3, 1, 1)
    assert (
        after.negative_controls,
        after.false_trigger_cases,
        after.no_obligations_cases,
        after.abstained_cases,
    ) == (1, 0, 1, 1)


def test_relabeling_changes_scores_without_changing_recognizer_trace():
    cases, labels = _development_examples()
    trace = tuple(recognize_candidate(case.query, files={}) for case in cases)
    first = labels[0]
    changed = replace(
        first, gold=(replace(first.gold[0], subjects=("other",)), first.gold[1])
    )
    rescored = score_recognition(
        cases, trace, (changed, *labels[1:]), split=Split.DEVELOPMENT
    )
    assert rescored.counts == Counts(2, 3, 3)
    assert trace == tuple(recognize_candidate(case.query, files={}) for case in cases)
    assert rescored.complete_mixed_cases == 0


@pytest.mark.parametrize(
    "fault",
    ["missing", "extra", "wrong_query", "mixed_versions", "leakage", "bad_control"],
)
def test_incompatible_inputs_fail_closed(fault):
    cases, labels = _development_examples()
    outputs = tuple(recognize_candidate(case.query, files={}) for case in cases)
    reason = {
        "missing": "exactly the selected split",
        "extra": "duplicate evaluation identity",
        "wrong_query": "do not match the case",
        "mixed_versions": "mixed recognizer versions",
        "leakage": "crosses evaluation splits",
        "bad_control": "do not match the case",
    }[fault]
    if fault == "missing":
        labels = labels[:-1]
    elif fault == "extra":
        outputs = (*outputs, outputs[0])
    elif fault == "wrong_query":
        labels = (
            replace(
                labels[0],
                query=cases[0].query.model_copy(
                    update={"text": "Different public question?"}
                ),
            ),
            *labels[1:],
        )
    elif fault == "mixed_versions":
        outputs = (recognize_legacy(cases[0].query, files={}), *outputs[1:])
    elif fault == "leakage":
        # Misrouting an existing development case must fail before any scoring.
        cases = (*cases[:-1], replace(cases[-1], split=Split.BLIND))
    else:
        labels = (replace(labels[0], expects_abstention=True), *labels[1:])
    with pytest.raises(ValueError, match=reason):
        score_recognition(cases, outputs, labels, split=Split.DEVELOPMENT)


# These synthetic families are development fixtures. The blind reviewer owns a
# separately pinned population which is absent from this checkout.
_DEV_TEMPLATES = {
    Kind.SOURCE_DEFINITION: (
        "Where is {name} defined?",
        "Locate the definition of {name}.",
        "Find the definition of {name}.",
        "Where is {name} defined;\n",
        "Locate the definition of " + chr(96) + "{name}" + chr(96) + ".",
    ),
    Kind.CALL_TARGET: (
        "Which function does {name} call?",
        "Which callable does {name} invoke?",
        "Identify the function called by {name}.",
        "Find the callable invoked by {name}.",
        "Identify the callable invoked by " + chr(96) + "{name}" + chr(96) + ".",
    ),
    Kind.BRANCH_CONDITION: (
        "What guards {name}?",
        "Which conditions guard {name}?",
        "Identify the guards for {name}.",
        "WHAT GUARDS {name}?",
        "Which conditions guard " + chr(96) + "{name}" + chr(96) + "?",
    ),
    Kind.RUNTIME_OBSERVATION: (
        "Did {name} run?",
        "Did {name} execute?",
        "Check whether {name} ran.",
        "Determine whether {name} executed.",
        "Check whether " + chr(96) + "{name}" + chr(96) + " executed.",
    ),
}


def _development_population():
    samples = []
    for kind, templates in _DEV_TEMPLATES.items():
        for identifier in ("codec.seal", "café.blend", "flush_cache", "索引"):
            for template in templates:
                samples.append(
                    (template.format(name=identifier), ((kind, identifier),))
                )
    for identifier in ("codec.seal", "café.blend", "flush_cache", "索引"):
        for template in (
            "Locate the definition of {name}; check whether {name} executed.",
            "Find the definition of {name}, and identify the guards for {name}.",
            "Check whether {name} ran? Identify the callable invoked by {name}.",
            "Identify the guards for {name}; locate the definition of {name}.",
            "Which callable does {name} invoke? What guards {name}?",
        ):
            first, second = {
                "Locate": (Kind.SOURCE_DEFINITION, Kind.RUNTIME_OBSERVATION),
                "Find": (Kind.SOURCE_DEFINITION, Kind.BRANCH_CONDITION),
                "Check": (Kind.RUNTIME_OBSERVATION, Kind.CALL_TARGET),
                "Identify": (Kind.BRANCH_CONDITION, Kind.SOURCE_DEFINITION),
                "Which": (Kind.CALL_TARGET, Kind.BRANCH_CONDITION),
            }[template.split()[0]]
            samples.append(
                (
                    template.format(name=identifier),
                    ((first, identifier), (second, identifier)),
                )
            )
        for template in (
            "Did {name} not run?",
            "Check whether {name} executed in staging.",
            "Identify the guards for {name}(value).",
            "Explain the implementation of {name}.",
            "Locate the definition of {name}[0].",
        ):
            samples.append((template.format(name=identifier), ()))
    cases, labels = [], []
    for index, (text, expected) in enumerate(samples, start=20):
        case = _case(index, text)
        cases.append(case)
        labels.append(
            CaseLabels(
                case.case_id,
                case.query,
                tuple(_gold(case, kind, name) for kind, name in expected),
                expects_abstention=not expected,
                mixed_intent=len(expected) > 1,
            )
        )
    return tuple(cases), tuple(labels)


def test_versioned_development_population_exercises_the_protocol(monkeypatch):
    cases, labels = _development_population()
    assert len(cases) == 120
    baseline, candidate = [
        score_recognition(
            cases,
            tuple(recognizer(case.query, files={}) for case in cases),
            labels,
            split=Split.DEVELOPMENT,
        )
        for recognizer in (recognize_legacy, recognize_candidate)
    ]
    assert baseline.counts.recall < candidate.counts.recall
    assert candidate.counts == Counts(120, 120, 120)
    assert candidate.complete_mixed_cases == candidate.mixed_cases == 20
    assert candidate.negative_controls == candidate.no_obligations_cases == 20
    assert candidate.false_trigger_cases == 0
    assert _threshold_failures(baseline, candidate) == ()
    assert _threshold_failures(baseline, baseline)
    manifest = FrozenRecognitionManifest("development-only", "k1-g2-v1", "1", cases, ())
    _install_synthetic_registration(monkeypatch, manifest)
    with pytest.raises(ValueError, match="20 cases"):
        accuracy_gate_failures(manifest, (), ())


def test_gate_rejects_missing_intent_and_negative_control_measurements():
    cases, labels = _development_examples()
    report = score_recognition(
        cases,
        tuple(recognize_candidate(case.query, files={}) for case in cases),
        labels,
        split=Split.DEVELOPMENT,
    )
    failures = _threshold_failures(
        report,
        replace(
            report,
            counts=Counts(0, 0, 3),
            complete_mixed_cases=0,
            negative_controls=0,
        ),
    )
    assert "micro precision below 95%" in failures
    assert "micro recall gain below 10 percentage points" in failures
    assert "branch_condition precision below 90%" in failures
    assert "runtime_observation recall declined or is unmeasured" in failures
    assert "mixed-intent completeness below 75%" in failures
    assert "negative controls exceed 5% false triggers or are unmeasured" in failures


def test_audit_rejects_a_record_whose_subject_disagrees_with_its_obligation():
    case = _case(201, "Locate the definition of flush_cache.")
    actual = recognize_candidate(case.query, files={})
    (record,) = actual.records
    tampered = replace(actual, records=(replace(record, subject="archive_cache"),))
    with pytest.raises(ValueError, match="differ from replayed obligations"):
        compare_recognition(
            tampered, (_gold(case, Kind.SOURCE_DEFINITION, "archive_cache"),)
        )
    assert compare_recognition(
        actual, (_gold(case, Kind.SOURCE_DEFINITION, "flush_cache"),)
    ).counts == Counts(1, 1, 1)


def test_audit_replays_pinned_anchors_and_rejects_foreign_prediction_and_gold():
    case = _case(202, "Locate the definition of flush_cache.")
    pinned = SourceFile(
        file_id=case.query.revision.file_id_for("cache.py"),
        revision=case.query.revision,
        path="cache.py",
        line_count=4,
    )
    primary = SourceLocation(file_id=pinned.file_id, start_line=2, end_line=2)
    inputs = ReplayInputs(
        {pinned.file_id: pinned},
        {(Kind.SOURCE_DEFINITION, "flush_cache", None): iter((primary,))},
    )
    actual = recognize_candidate(case.query, files=inputs.files, anchors=inputs.anchors)
    expected = _gold(case, Kind.SOURCE_DEFINITION, "flush_cache", anchors=(primary,))
    score = compare_recognition(actual, (expected,), inputs=inputs)
    assert score.counts == Counts(1, 1, 1)
    assert (score.anchor_checks, score.correct_anchors) == (1, 1)
    assert compare_recognition(actual, (expected,), inputs=inputs) == score
    (record,) = actual.records
    foreign_revision = CommitRef(repo_id=pinned.revision.repo_id, commit="c" * 40)
    foreign = primary.model_copy(
        update={"file_id": foreign_revision.file_id_for("cache.py")}
    )
    tampered = replace(
        actual,
        records=(
            replace(
                record,
                obligation=record.obligation.model_copy(update={"anchor": foreign}),
            ),
        ),
    )
    with pytest.raises(ValueError, match="pinned source provenance"):
        compare_recognition(
            tampered, (replace(expected, anchors=(foreign,)),), inputs=inputs
        )
    with pytest.raises(ValueError, match="pinned source provenance"):
        compare_recognition(
            actual, (replace(expected, anchors=(foreign,)),), inputs=inputs
        )
    alternate = primary.model_copy(update={"start_line": 3, "end_line": 3})
    tampered = replace(
        actual,
        records=(
            replace(
                record,
                obligation=record.obligation.model_copy(update={"anchor": alternate}),
            ),
        ),
    )
    with pytest.raises(ValueError, match="differ from replayed obligations"):
        compare_recognition(tampered, (expected,), inputs=inputs)


@pytest.fixture
def synthetic_gate_inputs():
    # Exercise the protocol with synthetic fixtures only. Registration and
    # expected fingerprint are fixed before the scoring call in these tests.
    cases, labels = _development_population()
    registered = []
    for case, label in zip(cases, labels, strict=True):
        if label.mixed_intent:
            stratum = CaseStratum.MIXED_INTENT
        elif label.expects_abstention:
            stratum = CaseStratum.NEGATIVE_CONTROL
        else:
            stratum = CaseStratum(label.gold[0].kind.value)
        registered.append(replace(case, split=Split.BLIND, stratum=stratum))
    manifest = FrozenRecognitionManifest(
        "synthetic-gate-validation-fixture",
        "k1-g2-v1",
        "1",
        tuple(registered),
        labels,
    )
    baseline = tuple(recognize_legacy(case.query, files={}) for case in cases)
    candidate = tuple(recognize_candidate(case.query, files={}) for case in cases)
    return manifest, baseline, candidate


def _install_synthetic_registration(monkeypatch, manifest):
    # Substitute the trusted deployment artifact. This exists only in tests;
    # the request API cannot install or override a registration.
    monkeypatch.setattr(
        evaluator,
        "_REVIEWER_REGISTRATIONS",
        MappingProxyType({manifest.dataset_id: manifest.fingerprint}),
    )


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing_prediction",
        "substituted_prediction",
        "missing_case",
        "relabel",
        "substitute_case",
        "revision",
        "stratum",
        "small_registered",
        "stratum_label_mismatch",
        "label_version",
        "missing_label",
    ],
)
def test_audit_gate_binds_synthetic_manifest(synthetic_gate_inputs, fault, monkeypatch):
    registered, baseline, candidate = synthetic_gate_inputs
    manifest = registered
    case = registered.cases[0]
    if fault == "missing_prediction":
        candidate = candidate[1:]
    elif fault == "substituted_prediction":
        substituted = case.query.model_copy(
            update={"text": "Locate the definition of substitute."}
        )
        candidate = (recognize_candidate(substituted, files={}), *candidate[1:])
    elif fault in {"missing_case", "small_registered"}:
        manifest = replace(
            registered, cases=registered.cases[1:], labels=registered.labels[1:]
        )
    elif fault == "relabel":
        first = registered.labels[0]
        label = replace(first, gold=(replace(first.gold[0], subjects=("substitute",)),))
        manifest = replace(registered, labels=(label, *registered.labels[1:]))
    elif fault == "substitute_case":
        manifest = replace(
            registered,
            cases=(replace(case, case_id="substituted"), *registered.cases[1:]),
        )
    elif fault == "revision":
        query = case.query.model_copy(
            update={
                "revision": case.query.revision.model_copy(update={"commit": "f" * 40})
            }
        )
        manifest = replace(
            registered, cases=(replace(case, query=query), *registered.cases[1:])
        )
    elif fault == "stratum":
        manifest = replace(
            registered,
            cases=(
                replace(case, stratum=CaseStratum.NEGATIVE_CONTROL),
                *registered.cases[1:],
            ),
        )
    elif fault == "stratum_label_mismatch":
        left, right = 0, 20
        cases = list(registered.cases)
        cases[left], cases[right] = (
            replace(cases[left], stratum=cases[right].stratum),
            replace(cases[right], stratum=cases[left].stratum),
        )
        manifest = replace(registered, cases=tuple(cases))
    elif fault == "label_version":
        manifest = replace(registered, label_set_version="revised")
    elif fault == "missing_label":
        manifest = replace(registered, labels=registered.labels[1:])
    if fault in {"small_registered", "stratum_label_mismatch", "missing_label"}:
        # Exercise structural checks on a deliberately invalid synthetic registration.
        _install_synthetic_registration(monkeypatch, manifest)
    else:
        _install_synthetic_registration(monkeypatch, registered)
    reasons = {
        "missing_prediction": "exactly the selected split",
        "substituted_prediction": "do not match the case",
        "small_registered": "20 cases",
        "stratum_label_mismatch": "registered stratum",
        "missing_label": "exactly the frozen blind cases",
    }
    if fault is None:
        assert accuracy_gate_failures(manifest, baseline, candidate) == ()
    else:
        with pytest.raises(
            ValueError, match=reasons.get(fault, "independently frozen fingerprint")
        ):
            accuracy_gate_failures(manifest, baseline, candidate)


def test_diverse_authored_development_controls():
    # Hand-authored clauses and independent expected records, with distinct
    # structures instead of another cross-product of the parser's templates.
    examples = (
        ("Do not ask what guards rotate and what guards purge.", ()),
        ("Did rotate run\nwhere staging was configured?", ()),
        (
            "What guards retain()? Explain archive. Check whether it ran.",
            ((Kind.BRANCH_CONDITION, "retain()"),),
        ),
        (
            "Find the definitions of encode and where.",
            ((Kind.SOURCE_DEFINITION, "encode"), (Kind.SOURCE_DEFINITION, "where")),
        ),
        ("What guards\nwhere()?", ((Kind.BRANCH_CONDITION, "where()"),)),
        (
            'Describe "what guards encode?"; where is decoder.decode defined?',
            ((Kind.SOURCE_DEFINITION, "decoder.decode"),),
        ),
        (
            "Check whether import_queue executed; find the definitions of flush and café.",
            (
                (Kind.RUNTIME_OBSERVATION, "import_queue"),
                (Kind.SOURCE_DEFINITION, "flush"),
                (Kind.SOURCE_DEFINITION, "café"),
            ),
        ),
        ("Locate the definition of persistent.cache) and what guards renew()?", ()),
    )
    cases, labels = [], []
    for index, (question, required) in enumerate(examples, 250):
        base = _case(index, question)
        revision = CommitRef(
            repo_id=f"development/controls-{index % 4}", commit="d" * 40
        )
        case = replace(base, query=base.query.model_copy(update={"revision": revision}))
        cases.append(case)
        labels.append(
            CaseLabels(
                case.case_id,
                case.query,
                tuple(_gold(case, kind, subject) for kind, subject in required),
                expects_abstention=not required,
                mixed_intent=len({kind for kind, _ in required}) > 1,
            )
        )
    results = tuple(recognize_candidate(case.query, files={}) for case in cases)
    report = score_recognition(cases, results, labels, split=Split.DEVELOPMENT)
    assert report.counts == Counts(8, 8, 8)
    assert report.complete_cases == len(examples) and report.false_trigger_cases == 0


def test_gate_requires_registration_from_the_deployed_evaluator(synthetic_gate_inputs):
    manifest, baseline, candidate = synthetic_gate_inputs
    with pytest.raises(ValueError, match="no independent reviewer registration"):
        accuracy_gate_failures(manifest, baseline, candidate)
    with pytest.raises(TypeError, match="expected_fingerprint"):
        accuracy_gate_failures(
            manifest,
            baseline,
            candidate,
            expected_fingerprint=manifest.fingerprint,
        )


@pytest.mark.parametrize("alteration", ["substitution", "relabel", "new_dataset"])
def test_gate_rejects_caller_resealing_an_altered_manifest(
    synthetic_gate_inputs, monkeypatch, alteration
):
    manifest, baseline, candidate = synthetic_gate_inputs
    _install_synthetic_registration(monkeypatch, manifest)
    assert accuracy_gate_failures(manifest, baseline, candidate) == ()

    case, label = manifest.cases[0], manifest.labels[0]
    if alteration == "substitution":
        query = case.query.model_copy(
            update={
                "query_id": UUID(int=6500),
                "text": "Find the definition of fallback_store.",
            }
        )
        replacement = replace(case, case_id="synthetic-substitute", query=query)
        new_label = replace(
            label,
            case_id=replacement.case_id,
            query=query,
            gold=(
                replace(
                    label.gold[0], query_id=query.query_id, subjects=("fallback_store",)
                ),
            ),
        )
        altered = replace(
            manifest,
            cases=(replacement, *manifest.cases[1:]),
            labels=(new_label, *manifest.labels[1:]),
        )
        baseline = (recognize_legacy(query, files={}), *baseline[1:])
        candidate = (recognize_candidate(query, files={}), *candidate[1:])
    elif alteration == "relabel":
        aliases = (*label.gold[0].subjects, "synthetic_extra_alias")
        new_label = replace(label, gold=(replace(label.gold[0], subjects=aliases),))
        altered = replace(manifest, labels=(new_label, *manifest.labels[1:]))
    else:
        altered = replace(manifest, dataset_id="synthetic-caller-resealed")
    newly_computed = altered.fingerprint
    assert newly_computed != manifest.fingerprint
    with pytest.raises(TypeError, match="expected_fingerprint"):
        accuracy_gate_failures(
            altered, baseline, candidate, expected_fingerprint=newly_computed
        )
    reason = (
        "no independent reviewer registration"
        if alteration == "new_dataset"
        else "independently frozen fingerprint"
    )
    with pytest.raises(ValueError, match=reason):
        accuracy_gate_failures(altered, baseline, candidate)
    with pytest.raises(TypeError, match="does not support item assignment"):
        evaluator._REVIEWER_REGISTRATIONS[altered.dataset_id] = newly_computed
    assert (
        evaluator._REVIEWER_REGISTRATIONS[manifest.dataset_id] == manifest.fingerprint
    )


def test_gate_rejects_overridden_fingerprint_before_property_dispatch(
    synthetic_gate_inputs, monkeypatch
):
    manifest, baseline, candidate = synthetic_gate_inputs
    _install_synthetic_registration(monkeypatch, manifest)
    original = manifest.fingerprint
    label = manifest.labels[0]
    different = replace(
        label, gold=(replace(label.gold[0], subjects=("another_subject",)),)
    )
    reads = []

    class ClaimedFingerprint(FrozenRecognitionManifest):
        @property
        def fingerprint(self):
            reads.append(original)
            return original

    spoof = ClaimedFingerprint(
        manifest.dataset_id,
        manifest.protocol_version,
        manifest.label_set_version,
        manifest.cases,
        (different, *manifest.labels[1:]),
    )
    with pytest.raises(ValueError, match="manifest record must be a concrete"):
        accuracy_gate_failures(spoof, baseline, candidate)
    assert reads == []
    assert accuracy_gate_failures(manifest, baseline, candidate) == ()


@pytest.mark.parametrize(
    "spoof",
    [
        "query",
        "revision",
        "case",
        "gold",
        "mutable_labels",
        "invalid_scope_type",
        "invalid_span",
    ],
)
def test_gate_rejects_untrusted_nested_objects(
    synthetic_gate_inputs, monkeypatch, spoof
):
    manifest, baseline, candidate = synthetic_gate_inputs
    _install_synthetic_registration(monkeypatch, manifest)
    case = manifest.cases[0]
    label = manifest.labels[0]
    if spoof == "query":

        class QueryProxy(UserQuery):
            def model_dump(self, *args, **kwargs):
                raise AssertionError("must not serialize a caller subclass")

        case = replace(
            case,
            query=QueryProxy(
                query_id=case.query.query_id,
                revision=case.query.revision,
                text=case.query.text,
            ),
        )
    elif spoof == "revision":

        class RevisionProxy(CommitRef):
            pass

        revision = RevisionProxy(
            repo_id=case.query.revision.repo_id, commit=case.query.revision.commit
        )
        case = replace(case, query=case.query.model_copy(update={"revision": revision}))
    elif spoof == "case":

        class CaseProxy(RecognitionCase):
            pass

        case = CaseProxy(
            case.case_id, case.group_id, case.split, case.query, case.stratum
        )
    elif spoof == "gold":

        class GoldProxy(GoldObligation):
            pass

        gold = label.gold[0]
        label = replace(
            label,
            gold=(GoldProxy(gold.query_id, gold.revision, gold.kind, gold.subjects),),
        )
    elif spoof == "invalid_scope_type":
        label = replace(label, gold=(replace(label.gold[0], scope=1),))
    elif spoof == "invalid_span":
        location = SourceLocation(
            file_id=case.query.revision.file_id_for("source.py"),
            start_line=1,
            end_line=1,
        ).model_copy(update={"end_line": 0})
        label = replace(label, gold=(replace(label.gold[0], anchors=(location,)),))
    altered = replace(
        manifest,
        cases=(case, *manifest.cases[1:]),
        labels=[label, *manifest.labels[1:]]
        if spoof == "mutable_labels"
        else (label, *manifest.labels[1:]),
    )
    reason = (
        "greater than or equal to 1"
        if spoof == "invalid_span"
        else "must be a concrete"
    )
    with pytest.raises(ValueError, match=reason):
        accuracy_gate_failures(altered, baseline, candidate)


def test_gate_hashes_and_scores_same_detached_manifest_snapshot(
    synthetic_gate_inputs, monkeypatch
):
    original, baseline, candidate = synthetic_gate_inputs
    _install_synthetic_registration(monkeypatch, original)
    seen = []
    real_score = evaluator._score_recognition

    def inspect_snapshot(cases, predictions, labels, **options):
        assert cases == original.cases and cases is not original.cases
        assert labels == original.labels and labels is not original.labels
        assert cases[0].query is not original.cases[0].query
        assert labels[0].gold[0].revision is not original.labels[0].gold[0].revision
        seen.append((cases, labels))
        return real_score(cases, predictions, labels, **options)

    def unexpected_fingerprint(_manifest):
        raise AssertionError("gate must compute its own digest")

    monkeypatch.setattr(evaluator, "_score_recognition", inspect_snapshot)
    monkeypatch.setattr(
        FrozenRecognitionManifest, "fingerprint", property(unexpected_fingerprint)
    )
    assert accuracy_gate_failures(original, baseline, candidate) == ()
    assert len(seen) == 2 and seen[0][0] is seen[1][0] and seen[0][1] is seen[1][1]


class _SpoofResult(RecognitionResult):
    def __eq__(self, other):
        raise AssertionError("caller prediction equality was dispatched")

    @property
    def fingerprint(self):
        raise AssertionError("caller prediction fingerprint was dispatched")


class _SpoofRecord(RecognitionRecord):
    def __eq__(self, other):
        raise AssertionError("caller record equality was dispatched")


@pytest.mark.parametrize("entry", ["case", "development", "registered"])
@pytest.mark.parametrize("nested", [False, True])
def test_scorers_reject_equality_override_before_dispatch(
    entry, nested, synthetic_gate_inputs, monkeypatch
):
    manifest, baseline, candidate = synthetic_gate_inputs
    case, label = _development_examples()
    first = case[0]
    honest = (
        candidate[0]
        if entry == "registered"
        else recognize_candidate(first.query, files={})
    )
    record = honest.records[0]
    if nested:
        spoof = replace(
            honest,
            records=(
                _SpoofRecord(
                    record.revision,
                    record.obligation,
                    "wrong_target",
                    record.scope,
                    record.occurrence,
                ),
                *honest.records[1:],
            ),
        )
    else:
        spoof = _SpoofResult(
            honest.version, honest.query, honest.records, honest.abstentions
        )
    reason = "concrete RecognitionRecord" if nested else "concrete RecognitionResult"
    with pytest.raises(ValueError, match=reason):
        if entry == "case":
            compare_recognition(spoof, label[0].gold)
        elif entry == "development":
            score_recognition(case[:1], (spoof,), label[:1], split=Split.DEVELOPMENT)
        else:
            _install_synthetic_registration(monkeypatch, manifest)
            accuracy_gate_failures(manifest, baseline, (spoof, *candidate[1:]))


def test_direct_scoring_cannot_bypass_reviewer_registration(synthetic_gate_inputs):
    manifest, _, candidate = synthetic_gate_inputs
    with pytest.raises(ValueError, match="reviewer registration"):
        score_recognition(manifest.cases, candidate, manifest.labels, split=Split.BLIND)


def test_scoring_uses_replayed_records_and_preserves_interleaved_duplicate_penalty(
    monkeypatch,
):
    case = _case(9701, "Find the definitions of left and right.")
    honest = recognize_candidate(case.query, files={})
    left, right = honest.records
    duplicate = replace(honest, records=(left, left, right, left))
    gold = (
        _gold(case, Kind.SOURCE_DEFINITION, "left"),
        _gold(case, Kind.SOURCE_DEFINITION, "right"),
    )
    actual_replay = evaluator.recognize_candidate
    actual_eligible = evaluator._eligible
    replayed = []
    matched_records = []

    def inspect_replay(*args, **kwargs):
        result = actual_replay(*args, **kwargs)
        replayed.append(result)
        return result

    def inspect_matching(prediction, label):
        matched_records.append(prediction)
        assert any(prediction is record for record in replayed[0].records)
        assert prediction is not left and prediction is not right
        return actual_eligible(prediction, label)

    monkeypatch.setattr(evaluator, "recognize_candidate", inspect_replay)
    monkeypatch.setattr(evaluator, "_eligible", inspect_matching)
    score = compare_recognition(duplicate, gold)
    assert score.counts == Counts(2, 4, 2)
    assert score.pairs == ((0, 0), (2, 1))
    assert len(replayed) == 1 and len(matched_records) == 4


def test_development_aggregate_uses_replay_and_never_dispatches_fingerprint(
    monkeypatch,
):
    (case, *_) = _development_examples()[0]
    honest = recognize_candidate(case.query, files={})
    (left, right) = honest.records
    duplicate = replace(honest, records=(left, left, right))
    label = CaseLabels(
        case.case_id,
        case.query,
        (
            _gold(case, left.obligation.kind, left.subject),
            _gold(case, right.obligation.kind, right.subject),
        ),
        mixed_intent=True,
    )

    def reject_fingerprint(_):
        raise AssertionError("prediction fingerprint was dispatched")

    monkeypatch.setattr(RecognitionResult, "fingerprint", property(reject_fingerprint))
    report = score_recognition(
        [case],
        [duplicate],
        [label],
        split=Split.DEVELOPMENT,
        inputs={case.case_id: ReplayInputs({})},
    )
    assert report.counts == Counts(2, 3, 2)
    assert dict(report.per_intent)[left.obligation.kind] == Counts(1, 2, 1)
    assert dict(report.per_intent)[right.obligation.kind] == Counts(1, 1, 1)
    assert report.mixed_cases == 1 and report.complete_mixed_cases == 0


@pytest.mark.parametrize(
    "invalid, reason",
    [
        ("subject", "concrete str"),
        ("occurrence", "concrete int"),
        ("abstention", "concrete AbstentionReason"),
        ("gold", "concrete GoldObligation"),
        ("case", "concrete RecognitionCase"),
        ("labels", "concrete CaseLabels"),
        ("query", "concrete UserQuery"),
        ("file", "concrete SourceFile"),
        ("anchor", "concrete SourceLocation"),
        ("map", "concrete dict"),
        ("map_proxy", "concrete dict"),
        ("sequence", "concrete tuple or list"),
    ],
)
def test_evaluator_checks_nested_values_before_protocol_dispatch(invalid, reason):
    class Text(str):
        def __eq__(self, other):
            raise AssertionError("caller text equality was dispatched")

    class RogueMap(dict):
        def items(self):
            raise AssertionError("caller mapping was iterated")

    class RogueSequence(tuple):
        def __iter__(self):
            raise AssertionError("caller sequence was iterated")

    class RogueLocation(SourceLocation):
        def model_dump(self, **kwargs):
            raise AssertionError("caller location was serialized")

    class RogueFile(SourceFile):
        def model_dump(self, **kwargs):
            raise AssertionError("caller file was serialized")

    class RogueCase(RecognitionCase):
        pass

    class RogueLabels(CaseLabels):
        pass

    class RogueGold(GoldObligation):
        pass

    class RogueQuery(UserQuery):
        def model_dump(self, **kwargs):
            raise AssertionError("caller query was serialized")

    case = _case(9702, "Find the definition of coder.")
    result = recognize_candidate(case.query, files={})
    (record,) = result.records
    gold = (_gold(case, Kind.SOURCE_DEFINITION, "coder"),)
    label = CaseLabels(case.case_id, case.query, gold)
    inputs = None
    with pytest.raises(ValueError, match=reason):
        if invalid == "subject":
            result = replace(result, records=(replace(record, subject=Text("coder")),))
        elif invalid == "occurrence":
            result = replace(result, records=(replace(record, occurrence=True),))
        elif invalid == "abstention":
            unknown = _case(9703, "What does this project do?")
            result = recognize_candidate(unknown.query, files={})
            (item,) = result.abstentions
            result = replace(
                result, abstentions=(replace(item, reason=item.reason.value),)
            )
        elif invalid == "gold":
            gold = (
                RogueGold(
                    case.query.query_id,
                    case.query.revision,
                    Kind.SOURCE_DEFINITION,
                    ("coder",),
                ),
            )
        elif invalid == "case":
            case = RogueCase(case.case_id, case.group_id, case.split, case.query)
        elif invalid == "labels":
            label = RogueLabels(label.case_id, label.query, label.gold)
        elif invalid == "query":
            result = replace(
                result,
                query=RogueQuery(
                    query_id=case.query.query_id,
                    revision=case.query.revision,
                    text=case.query.text,
                ),
            )
        elif invalid == "file":
            revision = case.query.revision
            key = revision.file_id_for("file.py")
            inputs = ReplayInputs(
                {
                    key: RogueFile(
                        file_id=key, revision=revision, path="file.py", line_count=1
                    )
                }
            )
        elif invalid == "anchor":
            key = case.query.revision.file_id_for("file.py")
            rogue = RogueLocation(file_id=key, start_line=1, end_line=1)
            inputs = ReplayInputs(
                {}, {(Kind.SOURCE_DEFINITION, "coder", None): (rogue,)}
            )
        elif invalid == "map":
            score_recognition(
                (case,), (result,), (label,), split=Split.DEVELOPMENT, inputs=RogueMap()
            )
        elif invalid == "map_proxy":
            ReplayInputs(MappingProxyType(RogueMap()))
        elif invalid == "sequence":
            gold = RogueSequence(gold)

        if invalid in {"case", "labels"}:
            score_recognition((case,), (result,), (label,), split=Split.DEVELOPMENT)
        else:
            compare_recognition(result, gold, inputs=inputs)


def _counterfeit_member(member):
    """Construct a lookalike without touching any real enum member or registry."""
    counterfeit = str.__new__(type(member), member.value)
    counterfeit._name_ = member.name
    counterfeit._value_ = member.value
    assert type(counterfeit) is type(member) and counterfeit is not member
    assert counterfeit == member
    return counterfeit


@pytest.mark.parametrize("field", ["gold kind", "case split", "case stratum"])
def test_counterfeit_manifest_enum_cannot_reuse_registered_digest(
    synthetic_gate_inputs, monkeypatch, field
):
    manifest, baseline, candidate = synthetic_gate_inputs
    _install_synthetic_registration(monkeypatch, manifest)
    original = manifest.fingerprint
    assert accuracy_gate_failures(manifest, baseline, candidate) == ()
    case, label = manifest.cases[0], manifest.labels[0]
    if field == "gold kind":
        gold = label.gold[0]
        label = replace(
            label, gold=(replace(gold, kind=_counterfeit_member(gold.kind)),)
        )
        reason = "canonical ObligationKind member"
    elif field == "case split":
        case = replace(case, split=_counterfeit_member(case.split))
        reason = "canonical Split member"
    else:
        case = replace(case, stratum=_counterfeit_member(case.stratum))
        reason = "canonical CaseStratum member"
    altered = replace(
        manifest,
        cases=(case, *manifest.cases[1:]),
        labels=(label, *manifest.labels[1:]),
    )
    # The low-level serializer deliberately assumes a validated snapshot.
    # Hashing the raw lookalike would keep the reviewer's pin unchanged.
    assert evaluator._manifest_digest(altered) == original
    with pytest.raises(ValueError, match=reason):
        _ = altered.fingerprint
    with pytest.raises(ValueError, match=reason):
        accuracy_gate_failures(altered, baseline, candidate)
    assert accuracy_gate_failures(manifest, baseline, candidate) == ()


def test_registered_manifest_rejects_raw_surrogates_with_same_json_encoding(
    synthetic_gate_inputs, monkeypatch
):
    manifest, baseline, candidate = synthetic_gate_inputs
    case, label = manifest.cases[0], manifest.labels[0]
    scalar_id = "case-\U00010400"
    surrogate_id = "case-\ud801\udc00"
    original = replace(
        manifest,
        cases=(replace(case, case_id=scalar_id), *manifest.cases[1:]),
        labels=(replace(label, case_id=scalar_id), *manifest.labels[1:]),
    )
    altered = replace(
        original, cases=(replace(case, case_id=surrogate_id), *original.cases[1:])
    )
    _install_synthetic_registration(monkeypatch, original)
    assert accuracy_gate_failures(original, baseline, candidate) == ()
    assert evaluator._manifest_digest(altered) == original.fingerprint
    with pytest.raises(ValueError, match="case ID must contain Unicode scalar values"):
        accuracy_gate_failures(altered, baseline, candidate)
    with pytest.raises(ValueError, match="case ID must contain Unicode scalar values"):
        _ = altered.fingerprint


@pytest.mark.parametrize(
    "field, enum",
    [
        ("prediction kind", "ObligationKind"),
        ("prediction abstention", "AbstentionReason"),
        ("anchor kind", "ObligationKind"),
        ("gold kind", "ObligationKind"),
        ("score split", "Split"),
        ("case split", "Split"),
        ("case stratum", "CaseStratum"),
    ],
)
def test_other_evaluator_boundaries_require_canonical_enum_members(field, enum):
    case = _case(9713, "Find the definition of unpack.")
    result = recognize_candidate(case.query, files={})
    (record,) = result.records
    gold = (_gold(case, Kind.SOURCE_DEFINITION, "unpack"),)
    with pytest.raises(ValueError, match=f"canonical {enum} member"):
        if field == "prediction kind":
            kind = _counterfeit_member(record.obligation.kind)
            obligation = record.obligation.model_copy(update={"kind": kind})
            compare_recognition(
                replace(result, records=(replace(record, obligation=obligation),)), gold
            )
        elif field == "prediction abstention":
            unknown = _case(9714, "Describe the storage format.")
            abstained = recognize_candidate(unknown.query, files={})
            (item,) = abstained.abstentions
            counterfeit = replace(item, reason=_counterfeit_member(item.reason))
            compare_recognition(replace(abstained, abstentions=(counterfeit,)), ())
        elif field == "anchor kind":
            revision = case.query.revision
            file_id = revision.file_id_for("store.py")
            pinned = SourceFile(
                file_id=file_id, revision=revision, path="store.py", line_count=1
            )
            span = SourceLocation(file_id=file_id, start_line=1, end_line=1)
            ReplayInputs(
                {file_id: pinned},
                {
                    (_counterfeit_member(Kind.SOURCE_DEFINITION), "unpack", None): (
                        span,
                    )
                },
            )
        elif field == "gold kind":
            compare_recognition(
                result, (replace(gold[0], kind=_counterfeit_member(gold[0].kind)),)
            )
        else:
            split = Split.DEVELOPMENT
            if field == "score split":
                split = _counterfeit_member(split)
            elif field == "case split":
                case = replace(case, split=_counterfeit_member(case.split))
            else:
                case = replace(
                    case, stratum=_counterfeit_member(CaseStratum.SOURCE_DEFINITION)
                )
            score_recognition(
                (case,),
                (result,),
                (CaseLabels(case.case_id, case.query, gold),),
                split=split,
            )
