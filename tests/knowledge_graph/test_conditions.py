"""Independent lexical expectations; synthetic fixture source is never executed."""

import ast
from dataclasses import FrozenInstanceError, replace
from io import StringIO
from unittest.mock import patch

import pytest

from src.ingestion.snapshot import IngestionResult, IngestionStats
from src.knowledge_graph.conditions import (
    ConditionLimitExceeded,
    ConditionPolicy,
    extract_file_conditions,
)
from src.parsing.calls import extract_file_calls
from src.parsing.imports import extract_file_imports
from src.parsing.python_ast import ParseResult, observe_structure
from src.schemas.code import BranchKind
from src.schemas.repository import CommitRef, SourceFile, read_source_span


def inputs(text, path="app.py"):
    revision = CommitRef(repo_id="conditions", commit="a" * 40)
    with StringIO(text, newline="") as stream:
        count = len(stream.readlines())
    file = SourceFile(
        revision=revision,
        path=path,
        file_id=revision.file_id_for(path),
        line_count=count,
    )
    snapshot = IngestionResult(
        revision,
        {file.file_id: file},
        {file.file_id: text},
        (),
        (),
        IngestionStats(1, 1, 0, 0, len(text.encode())),
    )
    # Standard-library parsing/retention is sufficient for small synthetic units.
    # A real pinned Git pipeline test below exercises the S2 worker handoff too.
    observed = observe_structure(ParseResult(file, ast.parse(text)))
    return observed, snapshot


def analyze(text):
    return extract_file_conditions(*inputs(text))


def pairs(guards):
    return [(g.condition.expression, g.condition.branch.value) for g in guards]


def calls(result):
    return [s for s in result.sites if s.call_ordinal is not None]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("if a: first()", [[("a", "if_true")]]),
        ("if a: first()\nelse: second()", [[("a", "if_true")], [("a", "if_false")]]),
        (
            "if a: first()\nelif b: second()\nelse: third()",
            [
                [("a", "if_true")],
                [("a", "if_false"), ("b", "if_true")],
                [("a", "if_false"), ("b", "if_false")],
            ],
        ),
        (
            "if a: first()\nelif b: second()\nelif c: third()\nelse: fourth()",
            [
                [("a", "if_true")],
                [("a", "if_false"), ("b", "if_true")],
                [("a", "if_false"), ("b", "if_false"), ("c", "if_true")],
                [("a", "if_false"), ("b", "if_false"), ("c", "if_false")],
            ],
        ),
        ("if a:\n if b: first()", [[("a", "if_true"), ("b", "if_true")]]),
        (
            "if a: pass\nelse:\n if b: first()\n else: second()",
            [
                [("a", "if_false"), ("b", "if_true")],
                [("a", "if_false"), ("b", "if_false")],
            ],
        ),
        (
            "if a: first()\nif b: second()\nthird()",
            [[("a", "if_true")], [("b", "if_true")], []],
        ),
    ],
)
def test_branch_polarity_order_and_sibling_isolation(text, expected):
    result = analyze(text)
    assert [pairs(s.execution_guards) for s in calls(result)] == expected
    assert [pairs(s.lexical_guards) for s in calls(result)] == expected
    for condition in result.conditions:
        assert condition.if_true.expression == condition.if_false.expression
        assert condition.if_true.location == condition.if_false.location
        assert condition.if_true.branch is BranchKind.IF_TRUE
        assert condition.if_false.branch is BranchKind.IF_FALSE


def test_same_line_occurrences_have_distinct_identity_and_columns():
    result = analyze("if a: first(); first()")
    one, two = calls(result)
    assert one.location == two.location
    assert (one.start_column, two.start_column) == (6, 15)
    assert (one.call_ordinal, two.call_ordinal) == (0, 1)
    assert one.node_ordinal != two.node_ordinal
    assert (
        pairs(one.execution_guards) == pairs(two.execution_guards) == [("a", "if_true")]
    )


def test_multiple_conditional_expressions_on_one_line_are_marked_not_invented():
    result = analyze("x = left() if a else right(); y = up() if b else down()")
    assert result.conditions == ()  # IfExp is not ast.If.
    assert [s.call_ordinal for s in calls(result)] == [0, 1, 2, 3]
    assert len({s.node_ordinal for s in calls(result)}) == 4
    assert all("conditional_expression" in s.limitations for s in calls(result))
    assert all(s.execution_guards == () for s in calls(result))


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_multiline_exact_expression_and_inclusive_lines(newline):
    text = newline.join(
        ["if (", "    ready", "    and approved", "):", "    send()", ""]
    )
    result = analyze(text)
    (condition,) = result.conditions
    assert condition.if_true.expression == "ready" + newline + "    and approved"
    assert (condition.start_column, condition.end_column) == (4, 16)
    assert (
        condition.if_true.location.start_line,
        condition.if_true.location.end_line,
    ) == (2, 3)
    assert pairs(calls(result)[0].execution_guards) == [
        (condition.if_true.expression, "if_true")
    ]


def test_unicode_original_spelling_and_byte_boundaries():
    observed, source = inputs("if \u212aelvin and café:\n    send()\n")
    result = extract_file_conditions(observed, source)
    (condition,) = result.conditions
    assert condition.if_true.expression == "\u212aelvin and café"
    assert condition.start_column == 3
    assert condition.end_column == 21  # Kelvin sign=3 bytes, é=2 bytes.
    assert observed.parsed.outcome.body[0].test.values[0].id == "Kelvin"
    assert (
        read_source_span(
            condition.if_true.location,
            source.revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == "if \u212aelvin and café:\n"
    )


def test_mixed_newline_comments_and_backslash_are_preserved():
    result = analyze(
        "if (a\r\n    and  # original\r    b):\n pass\r\nif x \\\r\n    and y:\r pass"
    )
    assert [c.if_true.expression for c in result.conditions] == [
        "a\r\n    and  # original\r    b",
        "x \\\r\n    and y",
    ]
    assert [
        (c.if_true.location.start_line, c.if_true.location.end_line)
        for c in result.conditions
    ] == [(1, 3), (5, 6)]


@pytest.mark.parametrize("text", ["", "# no code\n", "value = 1\n", "ordinary()"])
def test_empty_and_condition_free_source(text):
    result = analyze(text)
    assert result.conditions == ()
    assert all(s.lexical_guards == s.execution_guards == () for s in result.sites)


def test_function_definition_headers_and_body_have_separate_contexts():
    result = analyze(
        "if enabled:\n @decorate()\n def process(value=default()):\n"
        "  charge()\n  if ready: send()\n"
    )
    definition = next(s for s in result.sites if s.node_kind == "FunctionDef")
    assert pairs(definition.execution_guards) == [("enabled", "if_true")]
    by_line = {s.location.start_line: s for s in calls(result)}
    for line in (2, 3):
        site = by_line[line]
        assert site.lexical_owner.qualified_name == "process"
        assert site.body_owner is None and site.execution_context == "module"
        assert pairs(site.execution_guards) == [("enabled", "if_true")]
        assert site.definition_field in {"args", "decorator_list"}
    assert pairs(by_line[4].lexical_guards) == [("enabled", "if_true")]
    assert by_line[4].execution_guards == ()
    assert by_line[4].execution_context == "function_body"
    assert pairs(by_line[5].execution_guards) == [("ready", "if_true")]
    assert pairs(by_line[5].lexical_guards) == [
        ("enabled", "if_true"),
        ("ready", "if_true"),
    ]


def test_class_body_keeps_current_context_methods_reset_and_nested_classes_keep_it():
    result = analyze(
        "if enabled:\n class C(base()):\n  build()\n  if ready:\n"
        "   def method(self): call()\n   class Nested:\n    nested()\n"
    )
    by_line = {s.location.start_line: s for s in calls(result)}
    assert by_line[2].body_owner is None
    assert by_line[2].definition_field == "bases"
    assert by_line[3].execution_context == "class_body"
    assert pairs(by_line[3].execution_guards) == [("enabled", "if_true")]
    assert by_line[5].execution_context == "function_body"
    assert by_line[5].execution_guards == ()
    assert by_line[5].body_owner.qualified_name == "C.method"
    assert pairs(by_line[7].execution_guards) == [
        ("enabled", "if_true"),
        ("ready", "if_true"),
    ]
    assert by_line[7].body_owner.qualified_name == "C.Nested"


def test_function_local_class_does_not_reintroduce_definition_time_guards():
    result = analyze(
        "if enabled:\n def factory():\n  if local:\n   class C:\n    build()"
    )
    (site,) = calls(result)
    assert site.execution_context == "class_body"
    assert pairs(site.execution_guards) == [("local", "if_true")]
    assert pairs(site.lexical_guards) == [("enabled", "if_true"), ("local", "if_true")]


def test_test_calls_do_not_inherit_own_polarity_and_elif_has_preceding_false():
    observed, source = inputs(
        "if check_a(): first()\nelif check_b(): second()\nelif check_c(): third()"
    )
    result = extract_file_conditions(observed, source)
    assert [pairs(s.execution_guards) for s in calls(result)] == [
        [],
        [("check_a()", "if_true")],
        [("check_a()", "if_false")],
        [("check_a()", "if_false"), ("check_b()", "if_true")],
        [("check_a()", "if_false"), ("check_b()", "if_false")],
        [
            ("check_a()", "if_false"),
            ("check_b()", "if_false"),
            ("check_c()", "if_true"),
        ],
    ]
    assert [s.call_ordinal for s in calls(result)] == list(range(6))


@pytest.mark.parametrize(
    "text,marker",
    [
        ("if outer:\n for x in values:\n  if inner: send()", "loop"),
        ("if outer:\n while flag:\n  if inner: send()", "loop"),
        ("if outer:\n try:\n  if inner: send()\n except Error: pass", "exception"),
        ("if outer:\n match value:\n  case 1:\n   if inner: send()", "match"),
        ("if outer:\n with manager:\n  if inner: send()", "implicit_protocol"),
    ],
)
def test_unsupported_contexts_mark_limits_without_inventing_predicates(text, marker):
    (site,) = calls(analyze(text))
    assert pairs(site.execution_guards) == [("outer", "if_true"), ("inner", "if_true")]
    assert marker in site.limitations


@pytest.mark.parametrize(
    "expression",
    [
        "lambda: later()",
        "[send() for x in values if check()]",
        "(send() for x in values)",
    ],
)
def test_anonymous_scopes_have_no_execution_guard_interpretation(expression):
    result = analyze("if outer:\n value = " + expression)
    assert calls(result)
    for site in calls(result):
        assert pairs(site.lexical_guards) == [("outer", "if_true")]
        assert site.execution_guards is None
        assert site.execution_context == "unsupported_anonymous_scope"
        assert "anonymous_scope" in site.limitations


def test_boolean_evaluation_is_marked_without_synthetic_short_circuit_guards():
    result = analyze("if a() and b(): send()")
    a, b, send = calls(result)
    assert a.execution_guards == b.execution_guards == ()
    assert "short_circuit" in b.limitations
    assert pairs(send.execution_guards) == [("a() and b()", "if_true")]
    assert len(result.conditions) == 1


def test_s4_call_and_import_ordinals_and_owners_are_preserved():
    observed, source = inputs(
        "if ready:\n import a, b as c\n from p import x, y\n def f():\n  same(); same()"
    )
    result = extract_file_conditions(observed, source)
    s4_calls = extract_file_calls(observed)
    assert len(calls(result)) == len(s4_calls) == 2
    for site, call in zip(calls(result), s4_calls):
        assert site.call_ordinal == call.ordinal
        assert site.location == call.location
        assert (site.start_column, site.end_column) == (
            call.start_column,
            call.end_column,
        )
        assert (site.lexical_owner, site.body_owner, site.definition_field) == (
            call.lexical_owner,
            call.body_owner,
            call.definition_field,
        )
    imports = [s for s in result.sites if s.import_ordinals]
    assert [s.import_ordinals for s in imports] == [(0, 1), (2, 3)]
    assert [i.ordinal for i in extract_file_imports(observed)] == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "fault",
    ["revision", "file", "missing_text", "line_count", "wrong_text_type", "mapping"],
)
def test_incompatible_source_pairs_fail_atomically(fault):
    observed, source = inputs("if valid: send()")
    file = observed.parsed.source_file
    if fault == "revision":
        source = replace(source, revision=CommitRef(repo_id="other", commit="b" * 40))
    elif fault == "file":
        _, source = inputs("if valid: send()", "other.py")
    elif fault == "missing_text":
        source = replace(source, source_texts={})
    elif fault == "line_count":
        source = replace(source, source_texts={file.file_id: "two\nlines"})
    elif fault == "wrong_text_type":
        source = replace(source, source_texts={file.file_id: b"bytes"})
    else:
        source = replace(source, files=[])
    with pytest.raises((ValueError, TypeError)):
        extract_file_conditions(observed, source)


@pytest.mark.parametrize(
    "field,value",
    [
        ("lineno", None),
        ("lineno", 0),
        ("end_lineno", 99),
        ("col_offset", True),
        ("col_offset", -1),
        ("end_col_offset", 999),
        ("end_col_offset", 3),
    ],
)
def test_missing_or_malformed_test_coordinates_are_rejected(field, value):
    observed, source = inputs("if valid: send()")
    setattr(observed.parsed.outcome.body[0].test, field, value)
    with pytest.raises(ValueError):
        extract_file_conditions(observed, source)


def test_utf8_split_boundary_and_later_failure_return_no_result():
    observed, source = inputs("if valid: pass\nif café: pass")
    observed.parsed.outcome.body[1].test.end_col_offset = 7  # inside é
    with pytest.raises(ValueError, match="splits UTF-8"):
        extract_file_conditions(observed, source)


@pytest.mark.parametrize("fault", ["empty_body", "non_expression", "bad_orelse"])
def test_malformed_if_structure_is_rejected(fault):
    observed, source = inputs("if a: pass")
    node = observed.parsed.outcome.body[0]
    if fault == "empty_body":
        node.body = []
    elif fault == "non_expression":
        node.test = ast.Pass()
    else:
        node.orelse = (ast.Pass(),)
    # For same-count mutations this check reaches the explicit If-field guard.
    with pytest.raises(ValueError):
        extract_file_conditions(observed, source)


def test_determinism_immutability_and_inputs_preserved_without_reparse():
    observed, source = inputs("if a: first(); second()\nelse: third()")
    before = ast.dump(observed.parsed.outcome, include_attributes=True)
    files, texts = dict(source.files), dict(source.source_texts)
    with (
        patch("ast.parse", side_effect=AssertionError("reparsed")),
        patch("ast.unparse", side_effect=AssertionError("unparsed")),
    ):
        result = extract_file_conditions(observed, source)
        assert result == extract_file_conditions(observed, source)
    assert ast.dump(observed.parsed.outcome, include_attributes=True) == before
    assert (source.files, source.source_texts) == (files, texts)
    assert result.visited_nodes == observed.visited_nodes
    assert [s.node_ordinal for s in result.sites] == sorted(
        s.node_ordinal for s in result.sites
    )
    with pytest.raises(FrozenInstanceError):
        result.sites = ()
    with pytest.raises(FrozenInstanceError):
        result.sites[0].lexical_guards = ()


@pytest.mark.parametrize(
    "budget", ["max_nodes", "max_depth", "max_guard_entries", "max_characters"]
)
def test_resource_limits_reject_atomically(budget):
    observed, source = inputs("if a:\n if b: send()")
    with pytest.raises(ConditionLimitExceeded, match=budget):
        extract_file_conditions(observed, source, policy=ConditionPolicy(**{budget: 1}))


def test_exact_node_limit_and_empty_guard_budget():
    observed, source = inputs("plain()")
    result = extract_file_conditions(
        observed,
        source,
        policy=ConditionPolicy(max_nodes=observed.visited_nodes, max_guard_entries=0),
    )
    assert result.visited_nodes == observed.visited_nodes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_depth": 0},
        {"max_nodes": True},
        {"max_guard_entries": -1},
        {"max_characters": -1},
    ],
)
def test_invalid_policies(kwargs):
    with pytest.raises(ValueError):
        ConditionPolicy(**kwargs)


@pytest.mark.parametrize(
    "fault",
    ["result_type", "snapshot_type", "policy_type", "visit_count", "observations"],
)
def test_invalid_handoffs(fault):
    observed, source = inputs("if a: send()")
    policy = ConditionPolicy()
    if fault == "result_type":
        observed = None
    elif fault == "snapshot_type":
        source = None
    elif fault == "policy_type":
        policy = None
    elif fault == "visit_count":
        observed = replace(observed, visited_nodes=0)
    else:
        observed = replace(observed, outcome=())
    with pytest.raises((ValueError, TypeError)):
        extract_file_conditions(observed, source, policy=policy)


def test_pinned_git_pipeline_keeps_historical_guards_despite_dirty_source(tmp_path):
    # Reuse the existing trusted test pipeline; never load analyzed fixture code.
    from tests.integration.test_dependency_pipeline import commit_fixture, pipeline

    text = "def run():\n if café:\r\n  send()\r\ndef send(): pass\n"
    revision = commit_fixture(tmp_path, {"app.py": text})
    (tmp_path / "app.py").write_text("dirty unrelated()", encoding="utf-8")
    p = pipeline(tmp_path, revision)
    result = extract_file_conditions(p["parsed"].files[0], p["source"])
    (site,) = calls(result)
    assert pairs(site.execution_guards) == [("café", "if_true")]
    (condition,) = result.conditions
    assert condition.if_true.location.file_id == revision.file_id_for("app.py")
    assert (
        condition.if_true.location.start_line
        == condition.if_true.location.end_line
        == 2
    )
    assert p["source"].source_texts[revision.file_id_for("app.py")] == text
    assert p["dependencies"].dependencies[0].location == site.location


def test_repeated_test_text_keeps_condition_occurrence_identity():
    result = analyze("if flag: one()\nif flag: two()")
    assert [c.ordinal for c in result.conditions] == [0, 1]
    assert [s.execution_guards[0].condition_ordinal for s in calls(result)] == [0, 1]
    assert [c.if_true.location.start_line for c in result.conditions] == [1, 2]


def test_async_definition_and_nested_function_reset_execution_context():
    result = analyze(
        "if module_flag:\n async def outer(value=prepare()):\n"
        "  if local_flag:\n   def inner(): later()\n   now()"
    )
    by_line = {s.location.start_line: s for s in calls(result)}
    assert pairs(by_line[2].execution_guards) == [("module_flag", "if_true")]
    assert by_line[4].execution_guards == ()
    assert by_line[4].body_owner.qualified_name == "outer.inner"
    assert pairs(by_line[4].lexical_guards) == [
        ("module_flag", "if_true"),
        ("local_flag", "if_true"),
    ]
    assert pairs(by_line[5].execution_guards) == [("local_flag", "if_true")]


def test_loop_else_and_exception_branches_do_not_invent_guards():
    result = analyze(
        "if outer:\n for x in values: iterate()\n else: done()\n"
        " try: work()\n except Error: recover()\n finally: finish()"
    )
    assert len(result.conditions) == 1
    assert all(
        pairs(s.execution_guards) == [("outer", "if_true")] for s in calls(result)
    )
    assert [s.limitations for s in calls(result)] == [
        ("loop",),
        ("loop",),
        ("exception",),
        ("exception",),
        ("exception",),
    ]


def test_deep_valid_tree_uses_explicit_stack_and_respects_depth_limit():
    text = (
        "".join(" " * level + "if flag:\n" for level in range(60)) + " " * 60 + "send()"
    )
    observed, source = inputs(text)
    result = extract_file_conditions(observed, source)
    assert len(result.conditions) == 60
    assert len(calls(result)[0].execution_guards) == 60
    with pytest.raises(ConditionLimitExceeded, match="max_depth"):
        extract_file_conditions(observed, source, policy=ConditionPolicy(max_depth=30))


def test_invalid_snapshot_revision_type_and_nested_identity_are_rejected():
    observed, source = inputs("if a: pass")
    with pytest.raises(TypeError, match="revision"):
        extract_file_conditions(observed, replace(source, revision=None))
    broken_revision = source.revision.model_copy(update={"commit": "invalid"})
    with pytest.raises(ValueError):
        extract_file_conditions(observed, replace(source, revision=broken_revision))


def test_zero_source_budget_accepts_empty_file():
    observed, source = inputs("")
    result = extract_file_conditions(
        observed,
        source,
        policy=ConditionPolicy(
            max_nodes=1, max_depth=1, max_guard_entries=0, max_characters=0
        ),
    )
    assert result.sites == result.conditions == ()


def test_s2_count_mismatch_and_cyclic_mutation_fail_with_bounded_traversal():
    observed, source = inputs("if a: pass")
    with pytest.raises(ValueError, match="S2"):
        extract_file_conditions(
            replace(observed, visited_nodes=observed.visited_nodes + 1), source
        )
    observed.parsed.outcome.body[0].body.append(observed.parsed.outcome.body[0])
    with pytest.raises(ValueError, match="S2"):
        extract_file_conditions(observed, source)
