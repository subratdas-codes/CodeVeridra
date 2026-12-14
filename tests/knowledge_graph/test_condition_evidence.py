"""Independent expression/header/transition expectations; fixture code stays inert."""

import ast
import copy
import json
import tokenize
import unicodedata
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from io import StringIO

import pytest

from src.knowledge_graph.condition_evidence import (
    _Tokens,
    build_condition_evidence_v1,
    build_context_evidence_v1,
    build_transition_evidence_v1,
)
from src.knowledge_graph.conditions import ConditionPolicy, extract_file_conditions
from src.knowledge_graph.consumer_contract import (
    ByteSpanV1,
    GuardEvidenceV1,
    SourceFragmentV1,
    TransitionEvidenceV1,
    validate_condition_identity_v1,
)
from src.parsing.python_ast import ObservationResult, parse_snapshot
from src.schemas.code import BranchKind
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.integration.test_graph_pipeline import graph_pipeline
from tests.parsing.test_dependency_resolution import snapshot

POLICY = ConditionPolicy()
GROUPED = "def send(): pass\r\nif (\r\n    café\r\n):\r\n    send()\r\n"


def prepared(text):
    source = snapshot([("Café.py", text)])
    (result,) = parse_snapshot(source).files
    native = extract_file_conditions(result, source, policy=POLICY)
    return result, source, native


def syntax(data):
    return build_condition_evidence_v1(*data, policy=POLICY)


def transitions(data):
    return build_transition_evidence_v1(*data, policy=POLICY)


def call_contexts(data):
    return {
        site.call_ordinal: build_context_evidence_v1(*data, site, policy=POLICY)
        for site in data[2].sites
        if site.node_kind == "Call"
    }


def pairs(guards):
    return [(g.condition[1], g.branch.value) for g in guards]


@pytest.fixture(scope="module")
def grouped():
    return prepared(GROUPED)


def test_original_p1_grouped_crlf_unicode_expression_and_header(grouped):
    (condition,) = syntax(grouped)
    assert condition.identity == (grouped[2].source_file.file_id, 0)
    assert condition.node_ordinal == 4
    assert condition.ast_expression.text == "café"
    assert condition.ast_expression.span == ByteSpanV1(
        condition.identity[0], 3, 4, 3, 9
    )
    assert condition.ast_expression.span.to_location().start_line == 3
    assert condition.header_keyword == "if"
    assert condition.header.text == "if (\r\n    café\r\n):"
    assert condition.header.span == ByteSpanV1(condition.identity[0], 2, 0, 4, 2)
    assert (
        condition.header.span.to_location().start_line,
        condition.header.span.to_location().end_line,
    ) == (2, 4)
    assert transitions(grouped) == ()
    context = call_contexts(grouped)[0]
    assert pairs(context.execution_guards) == [(0, "if_true")]
    assert context.execution_guards[0].transition is None
    assert context.verification_limitations == ()
    assert grouped[2].conditions[0].if_true.expression == "café"
    assert grouped[2].conditions[0].if_true.location.start_line == 3


@pytest.mark.parametrize(
    "text,header,expression",
    [
        ("if a: hit()\n", "if a:", "a"),
        ("if café: hit()\n", "if café:", "café"),
        ("if {'a': 1}: hit()\r\n", "if {'a': 1}:", "{'a': 1}"),
        ("if values[1:3]: hit()\n", "if values[1:3]:", "values[1:3]"),
        ("if lambda: True: hit()\n", "if lambda: True:", "lambda: True"),
        (
            "if (lambda: {'x': 1})(): hit()\n",
            "if (lambda: {'x': 1})():",
            "(lambda: {'x': 1})()",
        ),
        (
            "if (a  # else: misleading\n    and b\n): hit()\n",
            "if (a  # else: misleading\n    and b\n):",
            "a  # else: misleading\n    and b",
        ),
        (
            "if a \\\r\n    and b:\r\n hit()\r\n",
            "if a \\\r\n    and b:",
            "a \\\r\n    and b",
        ),
        ("if (\r\n    café\n):\r hit()\n", "if (\r\n    café\n):", "café"),
        ("if a:\r hit()\relse:\r miss()\r", "if a:", "a"),
    ],
)
def test_exact_headers_colons_comments_and_terminators(text, header, expression):
    data = prepared(text)
    (value,) = syntax(data)
    assert value.header.text == header
    assert value.ast_expression.text == expression
    assert value.header.span.start_byte_column == 0
    if (
        expression == "café"
        and value.header.span.start_line == value.header.span.end_line
    ):
        assert value.header.span.end_byte_column == 9
        assert value.ast_expression.span.start_byte_column == 3
        assert value.ast_expression.span.end_byte_column == 8


CHAIN = (
    "if a: first()\n"
    "elif (\r\n    café  # else: not a clause\n): second()\r\n"
    "elif b: third()\n"
    "else:\r\n"
    "    if c: fourth()\n"
    "    else: fifth()\r\n"
)


@pytest.fixture(scope="module")
def chain():
    return prepared(CHAIN)


def test_multiple_elif_else_and_nested_if_clause_ownership(chain):
    values = syntax(chain)
    assert [v.identity[1] for v in values] == [0, 1, 2, 3]
    assert [v.header_keyword for v in values] == ["if", "elif", "elif", "if"]
    assert [v.header.text for v in values] == [
        "if a:",
        "elif (\r\n    café  # else: not a clause\n):",
        "elif b:",
        "if c:",
    ]
    edges = transitions(chain)
    assert [
        (
            t.from_condition[1],
            t.keyword,
            t.next_condition[1] if t.next_condition else None,
        )
        for t in edges
    ] == [
        (0, "elif", 1),
        (1, "elif", 2),
        (2, "else", None),
        (3, "else", None),
    ]
    assert [t.header.text for t in edges] == [
        values[1].header.text,
        "elif b:",
        "else:",
        "else:",
    ]
    assert [t.header.span.start_line for t in edges] == [2, 5, 6, 8]
    contexts = call_contexts(chain)
    assert [pairs(c.execution_guards) for c in contexts.values()] == [
        [(0, "if_true")],
        [(0, "if_false"), (1, "if_true")],
        [(0, "if_false"), (1, "if_false"), (2, "if_true")],
        [(0, "if_false"), (1, "if_false"), (2, "if_false"), (3, "if_true")],
        [(0, "if_false"), (1, "if_false"), (2, "if_false"), (3, "if_false")],
    ]
    assert [g.transition.keyword for g in contexts[4].execution_guards] == [
        "elif",
        "elif",
        "else",
        "else",
    ]


def test_else_nested_if_is_not_elif_and_unrelated_transitions_do_not_leak():
    data = prepared("if a:\n if b: one()\n else: two()\nelse:\n if c: three()\n")
    values = syntax(data)
    assert [v.header_keyword for v in values] == ["if", "if", "if"]
    edges = transitions(data)
    assert [(e.from_condition[1], e.keyword, e.next_condition) for e in edges] == [
        (0, "else", None),
        (1, "else", None),
    ]
    assert [e.header.span.start_line for e in edges] == [4, 3]
    contexts = call_contexts(data)
    assert pairs(contexts[2].execution_guards) == [(0, "if_false"), (2, "if_true")]
    assert contexts[2].execution_guards[0].transition.header.span.start_line == 4


def test_native_simple_ordinals_and_tab_indentation():
    data = prepared("if a: f()\nelse: g()\n")
    (value,) = syntax(data)
    assert (value.identity[1], value.node_ordinal) == (0, 1)
    assert [c.node_ordinal for c in call_contexts(data).values()] == [5, 9]
    tabbed = syntax(prepared("if a:\n\tif café: f()\n"))[1]
    assert tabbed.header.span.start_byte_column == 1
    assert tabbed.header.span.end_byte_column == 10
    assert tabbed.header.text == "if café:"


def test_elif_reference_uses_native_ordinal_after_nested_body_conditions():
    data = prepared("if a:\n if inner: first()\nelif b:\n second()\n")
    (transition,) = transitions(data)
    assert (transition.from_condition[1], transition.next_condition[1]) == (0, 2)
    assert pairs(call_contexts(data)[1].execution_guards) == [
        (0, "if_false"),
        (2, "if_true"),
    ]


def test_generator_expression_retains_unknown_execution_context():
    (context,) = call_contexts(prepared("value = (hidden() for x in data)\n")).values()
    assert context.execution_guards is None
    assert context.execution_context == "unsupported_anonymous_scope"
    assert context.verification_limitations == ("anonymous_scope",)


CONTEXTS = (
    "def target(): pass\n"
    "if outer:\n"
    "    def run(arg=target()):\n"
    "        if local:\n"
    "            body()\n"
    "    class C:\n"
    "        class_body()\n"
    "        def method(self):\n"
    "            method_body()\n"
    "if check():\n"
    "    guarded()\n"
    "value = lambda: hidden()\n"
    "values = [comp() for x in data]\n"
    "assert asserted()\n"
    "0 < compared() < 2\n"
    "if 0 < value < 2:\n"
    "    comparison_guarded()\n"
    "with manager():\n"
    "    with_body()\n"
    "async def task():\n"
    "    async with async_manager():\n"
    "        async_body()\n"
    "with outer_manager():\n"
    "    def deferred():\n"
    "        deferred_body()\n"
)


@pytest.fixture(scope="module")
def context_data():
    data = prepared(CONTEXTS)
    values = call_contexts(data)
    by_line = {c.source_span.start_line: c for c in values.values()}
    return data, by_line


def test_definition_time_function_body_and_lexical_guard_separation(context_data):
    _, values = context_data
    header, body, method = values[3], values[5], values[9]
    assert header.lexical_owner_id is not None and header.body_owner_id is None
    assert header.definition_field == "args" and header.execution_context == "module"
    assert pairs(header.execution_guards) == [(0, "if_true")]
    assert pairs(body.lexical_guards) == [(0, "if_true"), (1, "if_true")]
    assert pairs(body.execution_guards) == [(1, "if_true")]
    assert (
        body.execution_context == "function_body"
        and body.body_owner_id == header.lexical_owner_id
    )
    assert pairs(method.lexical_guards) == [(0, "if_true")]
    assert method.execution_guards == () and method.verification_limitations == ()
    deferred = values[25]
    assert deferred.execution_guards == ()
    assert deferred.producer_limitations == ("implicit_protocol",)
    assert deferred.verification_limitations == ()


def test_initial_context_matrix_preserves_unknown_and_empty(context_data):
    _, values = context_data
    assert values[7].execution_context == "class_body"
    assert values[7].verification_limitations == ("class_body",)
    assert values[10].verification_limitations == ("condition_test",)
    assert values[10].execution_guards == ()
    assert values[11].verification_limitations == ()
    for line in (12, 13):
        assert values[line].execution_guards is None
        assert values[line].execution_context == "unsupported_anonymous_scope"
        assert values[line].verification_limitations == ("anonymous_scope",)
    assert values[14].execution_guards == () and values[
        14
    ].verification_limitations == ("assert_expression",)
    assert values[15].verification_limitations == ("chained_comparison",)
    assert values[17].verification_limitations == ()
    for line in (18, 19, 21, 22, 23):
        assert values[line].execution_guards == ()
        assert values[line].verification_limitations == ("implicit_protocol",)
        assert values[line].execution_context != "unsupported_anonymous_scope"


@pytest.mark.parametrize(
    "text,code",
    [
        ("while ready:\n f()\n", "loop"),
        ("try:\n f()\nexcept Exception:\n pass\n", "exception"),
        ("match value:\n case 1: f()\n", "match"),
        ("a and f()\n", "short_circuit"),
        ("f() if a else g()\n", "conditional_expression"),
    ],
)
def test_other_unsupported_execution_contexts(text, code):
    values = call_contexts(prepared(text))
    assert all(code in c.verification_limitations for c in values.values())
    assert all(c.execution_guards == () for c in values.values())


@pytest.mark.parametrize(
    "fault",
    [
        "ordinal",
        "node_ordinal",
        "missing",
        "byte_column",
        "cross_revision",
        "wrong_file",
        "guard_reference",
        "polarity",
        "ownership",
        "clause_coords",
    ],
)
def test_inconsistent_handoffs_rejected(grouped, fault):
    result, source, native = grouped
    context = next(c for c in native.sites if c.node_kind == "Call")
    if fault == "ordinal":
        native = replace(
            native, conditions=(replace(native.conditions[0], ordinal=True),)
        )
    elif fault == "node_ordinal":
        native = replace(
            native, conditions=(replace(native.conditions[0], node_ordinal=5),)
        )
    elif fault == "missing":
        native = replace(native, conditions=())
    elif fault == "byte_column":
        result = copy.deepcopy(result)
        result.parsed.outcome.body[1].test.col_offset = 8
    elif fault == "cross_revision":
        source = replace(
            source, revision=source.revision.model_copy(update={"commit": "b" * 40})
        )
    elif fault == "wrong_file":
        other = native.source_file.model_copy(
            update={
                "path": "other.py",
                "file_id": source.revision.file_id_for("other.py"),
            }
        )
        native = replace(native, source_file=other)
    elif fault in ("guard_reference", "polarity"):
        guard = context.lexical_guards[0]
        guard = (
            replace(guard, condition_ordinal=99)
            if fault == "guard_reference"
            else replace(guard, condition=native.conditions[0].if_false)
        )
        context = replace(context, lexical_guards=(guard,), execution_guards=(guard,))
        native = replace(
            native,
            sites=tuple(
                context if c.node_ordinal == context.node_ordinal else c
                for c in native.sites
            ),
        )
    elif fault == "ownership":
        context = replace(
            context,
            body_owner=next(
                c.lexical_owner for c in native.sites if c.lexical_owner is not None
            ),
        )
        native = replace(
            native,
            sites=tuple(
                context if c.node_ordinal == context.node_ordinal else c
                for c in native.sites
            ),
        )
    else:
        result = copy.deepcopy(result)
        result.parsed.outcome.body[1].col_offset = 1
        native = extract_file_conditions(result, source, policy=POLICY)
    with pytest.raises((TypeError, ValueError)):
        build_condition_evidence_v1(result, source, native, policy=POLICY)


def test_else_nested_if_contradictory_clause_coordinates_rejected():
    result, source, _ = prepared("if a: f()\nelse:\n if b: g()\n")
    result.parsed.outcome.body[0].orelse[0].col_offset = 0
    native = extract_file_conditions(result, source, policy=POLICY)
    with pytest.raises(ValueError, match="coordinates"):
        build_transition_evidence_v1(result, source, native, policy=POLICY)


def test_context_must_be_present_and_policy_explicit(grouped):
    result, source, native = grouped
    context = next(c for c in native.sites if c.node_kind == "Call")
    with pytest.raises(ValueError, match="absent"):
        build_context_evidence_v1(
            result, source, native, replace(context, node_ordinal=0), policy=POLICY
        )
    with pytest.raises(TypeError):
        build_condition_evidence_v1(result, source, native)


def test_records_detached_and_invalid_shapes_rejected(grouped):
    (condition,) = syntax(grouped)
    original_header = condition.header
    copied = replace(condition)
    assert copied.header == original_header and copied.header is not original_header
    with pytest.raises(FrozenInstanceError):
        copied.header.text = "changed"
    for identity in (
        (condition.identity[0], True),
        (condition.identity[0], -1),
        ("bad", 0),
    ):
        with pytest.raises((TypeError, ValueError)):
            validate_condition_identity_v1(identity)
    with pytest.raises(ValueError):
        replace(condition, header_keyword="else")
    else_header = SourceFragmentV1(
        ByteSpanV1(condition.identity[0], 6, 0, 6, 5), "else:"
    )
    transition = TransitionEvidenceV1(condition.identity, "else", None, else_header)
    with pytest.raises(ValueError):
        GuardEvidenceV1(condition.identity, BranchKind.IF_TRUE, transition)
    with pytest.raises((TypeError, ValueError)):
        TransitionEvidenceV1(condition.identity, "elif", None, condition.header)
    context = call_contexts(grouped)[0]
    with pytest.raises(ValueError):
        replace(context, execution_context="unsupported_anonymous_scope")
    with pytest.raises(ValueError):
        replace(context, verification_limitations=("invented",))
    with pytest.raises(ValueError):
        replace(context, lexical_guards=())


def test_empty_file_has_no_fabricated_conditions_or_transitions():
    data = prepared("")
    assert syntax(data) == transitions(data) == ()


def test_historical_git_p1_condition_evidence_preserves_native_projection(tmp_path):
    text = GROUPED + "else:\r\n    send()\r\n"
    revision = commit_fixture(tmp_path, {"App.py": text})
    write_files(tmp_path, {"App.py": "if changed:\n wrong()\n"})
    git(tmp_path, "add", "App.py")
    git(tmp_path, "commit", "-m", "newer conditions")
    write_files(tmp_path, {"App.py": "dirty_only()\n"})
    graph, p = graph_pipeline(tmp_path, revision)
    before = graph.project_shared()
    result = next(r for r in p["parsed"].files if isinstance(r, ObservationResult))
    (native,) = graph.inventory.node_inventory.associations.conditions
    data = result, p["source"], native
    (condition,) = syntax(data)
    (transition,) = transitions(data)
    contexts = call_contexts(data)
    fid = revision.file_id_for("App.py")
    assert condition.identity == (fid, 0)
    assert (
        condition.ast_expression.text == "café"
        and condition.ast_expression.span.start_line == 3
    )
    assert condition.header.text == "if (\r\n    café\r\n):"
    assert transition.keyword == "else" and transition.header.span.start_line == 6
    assert [pairs(c.execution_guards) for c in contexts.values()] == [
        [(0, "if_true")],
        [(0, "if_false")],
    ]
    assert contexts[1].execution_guards[0].transition == transition
    assert graph.source_texts[fid] == text
    assert graph.project_shared() == before
    assert all(
        e.conditions[0].expression == "café"
        for e in before.relationships
        if e.kind.value == "calls"
    )


@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r"])
def test_decomposed_unicode_exact_expression_header_and_byte_spans(newline):
    text = newline.join(
        ["def send(): pass", "if (", "    cafe\u0301", "):", "    send()", ""]
    )
    data = prepared(text)
    (condition,) = syntax(data)
    fid = data[2].source_file.file_id
    assert condition.identity == (fid, 0) and condition.node_ordinal == 4
    assert condition.ast_expression.text == "cafe\u0301"
    # Four ASCII spaces + four ASCII letters + a two-byte combining acute.
    assert condition.ast_expression.span == ByteSpanV1(fid, 3, 4, 3, 10)
    assert condition.header.text == f"if ({newline}    cafe\u0301{newline}):"
    assert condition.header.span == ByteSpanV1(fid, 2, 0, 4, 2)
    assert condition.header.span.to_location().end_line == 4
    assert ast.parse(text).body[1].test.id == "caf\u00e9"
    assert pairs(call_contexts(data)[0].execution_guards) == [(0, "if_true")]


@pytest.mark.parametrize(
    "identifier,normalized",
    [
        ("caf\u00e9", "caf\u00e9"),
        ("a\u0301\u0327", "\u00e1\u0327"),
        ("a\u0301suffix", "\u00e1suffix"),
        ("a\u203fb", "a\u203fb"),
        ("a\u00b7b", "a\u00b7b"),
        ("\u2118", "\u2118"),
        ("\u1885", "\u1885"),
        ("\u212a\u0301", "\u1e30"),
        ("if\u0301", "if\u0301"),
        ("else\u0301", "els\u00e9"),
    ],
)
def test_python_unicode_identifier_semantics_and_physical_spelling(
    identifier, normalized
):
    text = f"if {identifier}: hit()\n"
    assert identifier.isidentifier()
    assert ast.parse(text).body[0].test.id == normalized
    (condition,) = syntax(prepared(text))
    assert condition.ast_expression.text == identifier
    assert condition.header.text == f"if {identifier}:"
    names = [t.string for t, *_ in _Tokens(text).entries if t.type == tokenize.NAME]
    assert names == ["if", identifier, "hit"]


def test_unicode_names_across_definitions_attributes_calls_and_nested_transitions():
    text = (
        "class Cla\u0301ss: pass\n"
        "def se\u0301nd(ar\u0301g): pass\n"
        "if cafe\u0301 and a\u0301:\n"
        " if obj.at\u0301tr: se\u0301nd(a\u0301)\n"
        " elif b\u0301: se\u0301nd(b\u0301)\n"
        " else: se\u0301nd(cafe\u0301)\n"
        "elif else\u0301: se\u0301nd(a\u0301)\n"
        "else: se\u0301nd(b\u0301)\n"
    )
    data = prepared(text)
    conditions = syntax(data)
    assert [c.ast_expression.text for c in conditions] == [
        "cafe\u0301 and a\u0301",
        "obj.at\u0301tr",
        "b\u0301",
        "else\u0301",
    ]
    assert [c.header_keyword for c in conditions] == ["if", "if", "elif", "elif"]
    assert [
        (t.from_condition[1], t.keyword, t.next_condition and t.next_condition[1])
        for t in transitions(data)
    ] == [(0, "elif", 3), (1, "elif", 2), (2, "else", None), (3, "else", None)]
    assert [pairs(c.execution_guards) for c in call_contexts(data).values()] == [
        [(0, "if_true"), (1, "if_true")],
        [(0, "if_true"), (1, "if_false"), (2, "if_true")],
        [(0, "if_true"), (1, "if_false"), (2, "if_false")],
        [(0, "if_false"), (3, "if_true")],
        [(0, "if_false"), (3, "if_false")],
    ]


@pytest.mark.parametrize(
    "text",
    [
        "if $x: pass\n",
        "if \u0301a: pass\n",
        "if a\u200cb: pass\n",
        "if a\u0378b: pass\n",
        "if a \u0301: pass\n",
        "if 'broken: pass\n",
    ],
)
def test_invalid_unicode_or_other_error_tokens_still_reject(text):
    with pytest.raises(SyntaxError):
        ast.parse(text)
    with pytest.raises(ValueError, match="invalid source tokens"):
        _Tokens(text)


def test_unicode_source_ast_contradiction_still_rejects():
    result, source, native = prepared("if cafe\u0301: hit()\n")
    bad = copy.deepcopy(result)
    bad.parsed.outcome.body[0].test.id = "other"
    with pytest.raises(ValueError):
        syntax((bad, source, native))


def test_identifier_tokens_must_match_physical_source(monkeypatch):
    def wrong_tokens(_):
        yield tokenize.TokenInfo(tokenize.NAME, "other", (1, 0), (1, 5), "valid\n")

    monkeypatch.setattr(tokenize, "generate_tokens", wrong_tokens)
    with pytest.raises(ValueError, match="disagrees with pinned source"):
        _Tokens("valid\n")


@pytest.mark.parametrize("spacing", [" ", "\t", " \t\f "])
def test_tokenizer_fallback_whitespace_only_separates_valid_identifiers(spacing):
    text = f"if{spacing}\u2118: hit()\n"
    assert ast.parse(text).body[0].test.id == "\u2118"
    (condition,) = syntax(prepared(text))
    assert condition.header.text == f"if{spacing}\u2118:"
    assert condition.ast_expression.text == "\u2118"
    with pytest.raises(ValueError, match="invalid source tokens"):
        _Tokens(f"if{spacing}$: hit()\n")


@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r"])
def test_mark_digit_mark_exact_expression_and_header(newline):
    data = prepared(
        newline.join(
            [
                "def send(): pass",
                "if (",
                "    cafe\u03010\u0301",
                "):",
                "    send()",
                "",
            ]
        )
    )
    (condition,) = syntax(data)
    fid = condition.identity[0]
    assert condition.ast_expression.text == "cafe\u03010\u0301"
    assert condition.ast_expression.span == ByteSpanV1(fid, 3, 4, 3, 13)
    assert condition.header.text == f"if ({newline}    cafe\u03010\u0301{newline}):"
    assert condition.header.span == ByteSpanV1(fid, 2, 0, 4, 2)
    assert data[0].parsed.outcome.body[1].test.id == "caf\u00e90\u0301"
    assert pairs(call_contexts(data)[0].execution_guards) == [(0, "if_true")]


@pytest.mark.parametrize(
    "expression,parts",
    [
        ("a\u03010.real", ["a\u03010", ".", "real"]),
        ("a\u03010.e0", ["a\u03010", ".", "e0"]),
        ("a\u03011e+2", ["a\u03011e", "+", "2"]),
        ("a\u03011e-2", ["a\u03011e", "-", "2"]),
        ("a\u03010j.real", ["a\u03010j", ".", "real"]),
        ("a\u0301\u0660\u0301", ["a\u0301\u0660\u0301"]),
    ],
)
def test_physical_identifier_boundary_preserves_swallowed_numeric_suffix(
    expression, parts
):
    text = f"if {expression}: hit()\n"
    (condition,) = syntax(prepared(text))
    assert condition.ast_expression.text == expression
    assert condition.header.text == f"if {expression}:"
    assert [t.string for t, *_ in _Tokens(text).entries] == [
        "if",
        *parts,
        ":",
        "hit",
        "(",
        ")",
    ]


def test_fragmented_names_across_owners_attributes_and_ordered_transitions():
    data = prepared(
        "class Cla\u03010\u0301ss: pass\n"
        "def se\u03010\u0301nd(): pass\n"
        "if a\u03010\u0301 and z\u030112\u0301:\n"
        " if obj.at\u03010\u0301tr: se\u03010\u0301nd()\n"
        " elif b\u0301\u0660\u0301: se\u03010\u0301nd()\n"
        " else: se\u03010\u0301nd()\n"
        "else: se\u03010\u0301nd()\n"
    )
    assert [c.ast_expression.text for c in syntax(data)] == [
        "a\u03010\u0301 and z\u030112\u0301",
        "obj.at\u03010\u0301tr",
        "b\u0301\u0660\u0301",
    ]
    assert [
        (t.from_condition[1], t.keyword, t.next_condition and t.next_condition[1])
        for t in transitions(data)
    ] == [(0, "else", None), (1, "elif", 2), (2, "else", None)]
    assert [pairs(c.execution_guards) for c in call_contexts(data).values()] == [
        [(0, "if_true"), (1, "if_true")],
        [(0, "if_true"), (1, "if_false"), (2, "if_true")],
        [(0, "if_true"), (1, "if_false"), (2, "if_false")],
        [(0, "if_false")],
    ]


def test_compatibility_fragmented_call_source_is_separate_from_semantic_selector():
    from src.knowledge_graph.consumer_contract import build_graph_evidence_v1
    from tests.knowledge_graph.test_graph_evidence_builder import producers

    graph, parsed, config = producers(
        [
            (
                "app.py",
                "def \u212a\u03010\u0301(): pass\nif a\u03010\u0301:\n \u212a\u03010\u0301()\n",
            )
        ]
    )
    evidence = build_graph_evidence_v1(graph, parsed, producer_config=config)
    (call,) = [r.call for r in evidence.content.records if r.call]
    assert call.source.text == "\u212a\u03010\u0301()"
    assert call.callee.text == "\u212a\u03010\u0301"
    assert call.selector.text == "\u1e300\u0301"
    assert call.selector.target_parts == ("\u1e300\u0301",)


def test_deterministic_unicode_identifier_differential(tmp_path):
    """Bounded fixed corpus; ast.parse is the syntax oracle, never execution."""
    candidates = set()
    for start in ("a", "_", "\u00e9", "\u2118", "\u1885", "\u212a"):
        for mark in ("\u0301", "\u0327"):
            for digits in ("0", "12", "\u0660", "\uff10"):
                candidates.update(
                    (
                        start + mark,
                        start + mark + digits,
                        start + mark + digits + mark,
                        start + mark + digits + "34" + mark,
                        start + mark + "b" + mark,
                        start + mark * 2 + digits + mark * 2,
                    )
                )
    candidates.update(
        (
            "a",
            "_",
            "caf\u00e9",
            "cafe\u03010\u0301",
            "match",
            "case",
            "type",
            "a\u00b7b",
            "a\u203fb",
            "a\u03010\u0301b\u03011\u0301",
            "caf\u00e9a\u03010\u0301",
            "\u0301a",
            "\u00b7a",
            "0a",
            "0\u0301",
            "a\u200cb",
            "a\u0378b",
            "$a",
            "a \u0301",
        )
    )
    accepted = rejected = successes = false_acceptances = context_successes = 0
    patterns = Counter()
    for index, candidate in enumerate(sorted(candidates)):
        newline = ("\n", "\r\n", "\r")[index % 3]
        text = newline.join(["if (", "    " + candidate, "):", " pass", ""])
        try:
            tree = ast.parse(text)
        except SyntaxError:
            rejected += 1
            assert not candidate.isidentifier()
            try:
                tokens = _Tokens(text)
            except ValueError:
                continue
            # Token indexing is not a general syntax parser. Even if separate
            # tokens survive, it must never turn invalid spelling into one NAME.
            false_acceptances += any(
                t.type == tokenize.NAME and t.string == candidate
                for t, *_ in tokens.entries
            )
            continue
        accepted += 1
        assert candidate.isidentifier() and isinstance(tree.body[0].test, ast.Name)
        assert tree.body[0].test.id == unicodedata.normalize("NFKC", candidate)
        tokens = _Tokens(text)
        actual = [
            (t, start, end) for t, _, start, end in tokens.entries if t.start == (2, 4)
        ]
        assert len(actual) == 1
        token, start, end = actual[0]
        assert token.type == tokenize.NAME and token.string == candidate
        assert token.end == (2, 4 + len(candidate))
        assert start == (2, 4) and end == (2, 4 + len(candidate.encode("utf-8")))
        assert (tree.body[0].test.col_offset, tree.body[0].test.end_col_offset) == (
            start[1],
            end[1],
        )
        assert tokens.if_header(tree.body[0]) == ("if", (1, 0), (3, 2))
        original = tokenize.generate_tokens(
            StringIO(text.replace("\r\n", "\n").replace("\r", "\n")).readline
        )
        pattern = tuple(
            tokenize.tok_name[t.type]
            for t in original
            if t.start[0] == 2 and t.type not in (tokenize.NL, tokenize.COMMENT)
        )
        patterns[pattern] += 1
        successes += 1
        for suffix in (".real", ".e0", "+2", "-2", "()"):
            expression = candidate + suffix
            oracle = ast.parse(expression, mode="eval")
            indexed = _Tokens(f"if {expression}: pass\n")
            parts = [t.string for t, *_ in indexed.entries][1:-2]
            reconstructed = ast.parse(" ".join(parts), mode="eval")
            assert ast.dump(reconstructed) == ast.dump(oracle)
            context_successes += 1
    assert 200 < accepted < 400 and rejected == 8
    assert successes == accepted and false_acceptances == 0
    assert ("NAME", "ERRORTOKEN", "NUMBER", "ERRORTOKEN") in patterns
    assert ("NAME", "ERRORTOKEN", "OP", "ERRORTOKEN") in patterns
    report = {
        "candidate_count": len(candidates),
        "parser_accepted": accepted,
        "parser_rejected": rejected,
        "reconstruction_successes": successes,
        "context_candidate_count": accepted * 5,
        "context_parser_accepted": context_successes,
        "context_parser_rejected": 0,
        "context_reconstruction_successes": context_successes,
        "false_rejections": accepted - successes,
        "false_acceptances": false_acceptances,
        "patterns": {" + ".join(k): v for k, v in sorted(patterns.items())},
        "sampling": "fixed Cartesian representatives; no random sampling",
        "intentionally_unsupported": [],
    }
    (tmp_path / "unicode-differential-report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def test_numeric_punctuation_keyword_and_opaque_token_negative_controls():
    for expression in (
        "0",
        "1.25",
        "1e+2",
        "2j",
        ".5",
        "a+b",
        "a*b",
        "obj.name",
        "f(a)",
        "match",
        "case",
    ):
        text = f"if {expression}: pass\n"
        ast.parse(text)
        raw = [
            t
            for t in tokenize.generate_tokens(StringIO(text).readline)
            if t.type not in (tokenize.NEWLINE, tokenize.ENDMARKER)
        ]
        actual = [t for t, *_ in _Tokens(text).entries]
        assert [(t.type, t.string, t.start, t.end) for t in actual] == [
            (t.type, t.string, t.start, t.end) for t in raw
        ]
    for text in ("if if: pass\n", "if a b: pass\n", "if a \u03010\u0301: pass\n"):
        with pytest.raises(SyntaxError):
            ast.parse(text)
    text = 'if "a\\u03010": pass # cafe\u03010\u0301\n'
    ast.parse(text)
    assert [
        t.string for t, *_ in _Tokens(text).entries if t.type == tokenize.STRING
    ] == ['"a\\u03010"']


def test_fragmented_identifier_retained_ast_contradiction_rejected():
    result, source, native = prepared("if cafe\u03010\u0301: hit()\n")
    altered = copy.deepcopy(result)
    altered.parsed.outcome.body[0].test.id = "other"
    with pytest.raises(ValueError, match="Retained AST structure"):
        syntax((altered, source, native))
