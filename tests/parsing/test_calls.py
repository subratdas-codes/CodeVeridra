import ast
import os
import subprocess
from dataclasses import FrozenInstanceError, replace

import pytest

from src.ingestion.snapshot import (
    ContentSkip,
    IngestionPolicy,
    IngestionResult,
    IngestionStats,
    PythonEntry,
    SkippedEntry,
    ingest_snapshot,
)
from src.parsing.calls import (
    CallTargetKind,
    extract_file_calls,
    extract_snapshot_calls,
)
from src.parsing.python_ast import (
    SnapshotParsePolicy,
    observe_structure,
    parse_snapshot,
    parse_source_file,
)
from src.parsing.symbols import extract_file_symbols
from src.schemas.repository import CommitRef, SourceFile, read_source_span


def snapshot(entries, *, skips=(), content=()):
    revision = CommitRef(repo_id="calls", commit="a" * 40)
    files, texts = {}, {}
    for path, text in entries:
        lines = text.count("\r") + text.count("\n") - text.count("\r\n")
        lines += bool(text and not text.endswith(("\r", "\n")))
        file = SourceFile(
            revision=revision,
            path=path,
            file_id=revision.file_id_for(path),
            line_count=lines,
        )
        files[file.file_id], texts[file.file_id] = file, text
    return IngestionResult(
        revision,
        files,
        texts,
        skips,
        content,
        IngestionStats(
            len(files) + len(skips) + len(content),
            len(files),
            len(skips),
            len(content),
            sum(map(len, texts.values())),
        ),
    )


def observation(text):
    source = snapshot([("fixture.py", text)])
    file = next(iter(source.files.values()))
    return observe_structure(parse_source_file(file, text))


@pytest.mark.parametrize("text", ["", "# comment\n", "value = 1\n"])
def test_no_calls(text):
    assert extract_file_calls(observation(text)) == ()


@pytest.mark.parametrize(
    "text,parts,kind",
    [
        ("validate(order)", ("validate",), CallTargetKind.NAME),
        ("payment.charge(order)", ("payment", "charge"), CallTargetKind.ATTRIBUTE),
        (
            "services.payment.gateway.charge(order)",
            ("services", "payment", "gateway", "charge"),
            CallTargetKind.ATTRIBUTE,
        ),
        ("self.process()", ("self", "process"), CallTargetKind.ATTRIBUTE),
        ("PaymentService()", ("PaymentService",), CallTargetKind.NAME),
        ("handlers[key]()", (), CallTargetKind.COMPLEX),
        ("(lambda x: x + 1)(2)", (), CallTargetKind.COMPLEX),
    ],
)
def test_target_forms(text, parts, kind):
    (call,) = extract_file_calls(observation(text))
    assert call.target_parts == parts and call.target_kind is kind
    assert call.ordinal == 0
    assert call.lexical_owner is call.body_owner is None
    assert (call.start_column, call.end_column) == (0, len(text.encode()))


def test_nested_same_line_repeated_and_complex_targets():
    result = observation(
        "print(format_order(order)); first(); second()\nsend()\nsend()\nfactory()()\nget_service().process()"
    )
    before = ast.dump(result.parsed.outcome, include_attributes=True)
    calls = extract_file_calls(result)
    assert [c.target_parts for c in calls] == [
        ("print",),
        ("format_order",),
        ("first",),
        ("second",),
        ("send",),
        ("send",),
        (),
        ("factory",),
        (),
        ("get_service",),
    ]
    assert [c.target_node_kind for c in calls[-4:]] == [
        "Call",
        "Name",
        "Attribute",
        "Name",
    ]
    assert len({(c.source_file.file_id, c.ordinal) for c in calls}) == len(calls)
    assert calls == extract_file_calls(result)
    assert before == ast.dump(result.parsed.outcome, include_attributes=True)
    with pytest.raises(FrozenInstanceError):
        calls[0].ordinal = 4


def test_nested_definition_body_ownership_and_sibling_restoration():
    result = observation("""top()
class C:
    class_body()
    async def method(self):
        await fetch_data()
        def inner():
            nested()
        sibling()
    class D:
        deeper()
outside()
""")
    calls = extract_file_calls(result)
    assert [c.body_owner.qualified_name if c.body_owner else None for c in calls] == [
        None,
        "C",
        "C.method",
        "C.method.inner",
        "C.method",
        "C.D",
        None,
    ]
    symbols = {s.symbol_id: s for s in extract_file_symbols(result)}
    assert all(
        c.body_owner == symbols[c.body_owner.symbol_id] for c in calls if c.body_owner
    )


def test_headers_keep_enclosing_body_context():
    calls = extract_file_calls(
        observation("""def outer():
    @decorate()
    def f(x: annotation() = default()) -> returns():
        body()
    class C(base(), metaclass=meta()):
        class_body()
""")
    )
    by_name = {c.target_parts[0]: c for c in calls}
    for name in ("decorate", "annotation", "default", "returns", "base", "meta"):
        assert by_name[name].body_owner.qualified_name == "outer"
        assert by_name[name].lexical_owner.qualified_name in ("outer.f", "outer.C")
        assert by_name[name].definition_field != "body"
    assert by_name["body"].body_owner.qualified_name == "outer.f"
    assert by_name["class_body"].body_owner.qualified_name == "outer.C"
    # AST field order places the body before decorators; this is intentional.
    assert [c.target_parts[0] for c in calls].index("body") < [
        c.target_parts[0] for c in calls
    ].index("decorate")


def test_lambdas_and_comprehensions_mark_special_scopes():
    calls = extract_file_calls(
        observation("""def f():
    fn = lambda x=default(): lambda: inner(x)
    a = [item(x) for x in source() if condition(x)]
    b = {item(x) for x in source()}
    c = {key(x): value(x) for x in source()}
    d = (item(x) for x in source())
""")
    )
    assert all(c.body_owner.qualified_name == "f" for c in calls)
    assert calls[0].special_scopes == ("Lambda",)
    assert calls[1].special_scopes == ("Lambda", "Lambda")
    assert {c.special_scopes[-1] for c in calls} == {
        "Lambda",
        "ListComp",
        "SetComp",
        "DictComp",
        "GeneratorExp",
    }


def test_all_static_branches_and_handlers_visited():
    calls = extract_file_calls(
        observation("""if condition():
    yes()
else:
    no()
for x in source():
    loop()
try:
    risky()
except error_type():
    handler()
finally:
    finish()
with context():
    inside()
""")
    )
    assert [c.target_parts[0] for c in calls] == [
        "condition",
        "yes",
        "no",
        "source",
        "loop",
        "risky",
        "error_type",
        "handler",
        "finish",
        "context",
        "inside",
    ]


def test_unicode_byte_offsets_multiline_and_exact_readback():
    text = "é = 1; Kelvin(\r\n  'é'\r)\n"
    source = snapshot([("fixture.py", text)])
    parsed = parse_snapshot(source)
    (call,) = extract_snapshot_calls(parsed).occurrences
    assert call.target_parts == ("Kelvin",)
    assert (call.location.start_line, call.location.end_line) == (1, 3)
    assert call.start_column == len("é = 1; ".encode())
    assert call.end_column == 1
    assert (
        read_source_span(
            call.location,
            source.revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == text
    )


@pytest.mark.parametrize(
    "change",
    ["visits", "observations", "call_position", "missing_position", "reversed", "file"],
)
def test_invalid_observations_fail_atomically(change):
    result = observation("first(); second()")
    if change == "visits":
        result = replace(result, visited_nodes=result.visited_nodes - 1)
    elif change == "observations":
        result = replace(result, outcome=result.outcome[:-1])
    elif change == "file":
        file = result.parsed.source_file.model_copy(update={"file_id": "invalid"})
        result = replace(result, parsed=replace(result.parsed, source_file=file))
    else:
        call = result.parsed.outcome.body[-1].value
        if change == "call_position":
            call.end_lineno = 90
        elif change == "missing_position":
            call.col_offset = None
        else:
            call.end_col_offset = -1
    with pytest.raises((ValueError, TypeError)):
        extract_file_calls(result)


@pytest.mark.parametrize("value", [None, "rejected", 1])
def test_wrong_input_types(value):
    with pytest.raises(TypeError):
        extract_file_calls(value)


@pytest.mark.parametrize("column", [None, True, -1])
def test_invalid_columns_rejected_even_when_observations_agree(column):
    result = observation("f()")
    result.parsed.outcome.body[0].value.col_offset = column
    result = observe_structure(result.parsed)
    with pytest.raises(ValueError):
        extract_file_calls(result)


def test_rejected_observation_is_not_a_success():
    with pytest.raises(TypeError):
        extract_file_calls(observation("if"))


def test_snapshot_order_inventory_rejections_and_skips():
    discovery = (SkippedEntry(b"link.py", "unsupported"),)
    content = (ContentSkip(PythonEntry("binary.py", "100644", "b" * 40), "binary"),)
    source = snapshot(
        [
            ("z.py", "last()"),
            ("a.py", "first()"),
            ("empty.py", ""),
            ("bad.py", "if"),
            ("big.py", "#" * 41),
            ("deep.py", "x=" + "+" * 15 + "1"),
        ],
        skips=discovery,
        content=content,
    )
    parsed = parse_snapshot(
        source, SnapshotParsePolicy(max_characters=40, max_depth=10)
    )
    result = extract_snapshot_calls(parsed)
    assert result == extract_snapshot_calls(parsed)
    assert [c.source_file.path for c in result.occurrences] == ["a.py", "z.py"]
    assert [f.path for f in result.successful_files] == ["a.py", "empty.py", "z.py"]
    assert {type(r.reason).__name__ for r in result.rejected_files} == {
        "SyntaxDiagnostic",
        "InputSizeExceeded",
        "TraversalLimitExceeded",
    }
    assert result.discovery_skips == discovery and result.content_skips == content


def test_empty_snapshot():
    result = extract_snapshot_calls(parse_snapshot(snapshot([])))
    assert result.occurrences == result.successful_files == result.rejected_files == ()


def test_cross_revision_snapshot_and_source_identity_rejection():
    parsed = parse_snapshot(snapshot([("a.py", "f()")]))
    revision = CommitRef(repo_id="other", commit="a" * 40)
    with pytest.raises(ValueError):
        extract_snapshot_calls(replace(parsed, revision=revision))
    entry = parsed.files[0]
    file = entry.parsed.source_file.model_copy(update={"path": "different.py"})
    changed = replace(entry, parsed=replace(entry.parsed, source_file=file))
    with pytest.raises(ValueError):
        extract_snapshot_calls(replace(parsed, files=(changed,)))


def test_call_record_rejects_invalid_coordinates_and_owner():
    (call,) = extract_file_calls(observation("f()"))
    for changes in (
        {"start_column": True},
        {"end_column": 0},
        {"ordinal": -1},
        {"target_parts": ()},
        {"body_owner": "invalid"},
    ):
        with pytest.raises((TypeError, ValueError)):
            replace(call, **changes)


def test_real_historical_git_call_evidence(tmp_path):
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

    def git(*args):
        return (
            subprocess.run(
                [
                    "git",
                    "-c",
                    "core.autocrlf=false",
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@example.invalid",
                    *args,
                ],
                cwd=tmp_path,
                env=env,
                check=True,
                capture_output=True,
                timeout=10,
            )
            .stdout.decode()
            .strip()
        )

    git("init", "--template=")
    text = "def f():\r\n    Kelvin(\r 'é'\n)\r\n"
    path = tmp_path / "history.py"
    path.write_bytes(text.encode())
    git("add", "history.py")
    git("commit", "-m", "pinned calls")
    revision = CommitRef(repo_id="history", commit=git("rev-parse", "HEAD"))
    path.write_text("dirty()\n", encoding="utf-8")
    source = ingest_snapshot(
        tmp_path, revision, IngestionPolicy(), allowed_root=tmp_path
    )
    parsed = parse_snapshot(source)
    (call,) = extract_snapshot_calls(parsed).occurrences
    assert call.body_owner in extract_file_symbols(parsed.files[0])
    assert call.source_file.revision == revision
    assert call.target_parts == ("Kelvin",)
    assert (
        read_source_span(
            call.location,
            revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == text.split("\r\n", 1)[1]
    )
