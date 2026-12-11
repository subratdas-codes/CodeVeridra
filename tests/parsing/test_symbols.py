import ast
import os
import subprocess
from dataclasses import replace

import pytest
from pydantic import ValidationError

from src.ingestion.snapshot import (
    ContentSkip,
    IngestionPolicy,
    IngestionResult,
    IngestionStats,
    PythonEntry,
    SkippedEntry,
    ingest_snapshot,
)
from src.parsing.python_ast import (
    InputSizeExceeded,
    RejectedFile,
    SnapshotParsePolicy,
    SyntaxDiagnostic,
    TraversalLimitExceeded,
    observe_structure,
    parse_snapshot,
    parse_source_file,
)
from src.parsing.symbols import (
    _make_symbol,
    extract_file_symbols,
    extract_snapshot_symbols,
)
from src.schemas.code import CodeSymbol, SymbolKind, symbol_id_for
from src.schemas.graph import GraphNode, NodeKind, validate_node
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    read_source_span,
)


def batch_fixture(entries):
    revision = CommitRef(repo_id="demo", commit="a" * 40)
    files, texts = {}, {}
    for path, text in entries:
        file = SourceFile(
            revision=revision,
            path=path,
            file_id=revision.file_id_for(path),
            line_count=len(text.splitlines()),
        )
        files[file.file_id] = file
        texts[file.file_id] = text
    return IngestionResult(
        revision,
        files,
        texts,
        (),
        (),
        IngestionStats(len(files), len(files), 0, 0, sum(map(len, texts.values()))),
    )


@pytest.fixture
def file():
    revision = CommitRef(repo_id="demo", commit="a" * 40)
    return SourceFile(
        revision=revision,
        path="billing.py",
        file_id=revision.file_id_for("billing.py"),
        line_count=5,
    )


@pytest.mark.parametrize(
    "source,kind,name,start,end",
    [
        ("def send(): pass", SymbolKind.FUNCTION, "send", 1, 1),
        ("async def send():\n    pass", SymbolKind.FUNCTION, "send", 1, 2),
        ("@decorate\nclass Client:\n    pass", SymbolKind.CLASS, "Client", 2, 3),
        (
            "@decorate\ndef send(\n    arg,\n):\n    pass",
            SymbolKind.FUNCTION,
            "send",
            2,
            5,
        ),
    ],
)
def test_definition_span_and_contract(file, source, kind, name, start, end):
    node = ast.parse(source).body[0]
    result = _make_symbol(node, file, kind, name)
    location = SourceLocation(file_id=file.file_id, start_line=start, end_line=end)
    assert result.location == location
    assert result.kind == kind
    assert result.qualified_name == name
    assert result.symbol_id == symbol_id_for(location, kind, name)
    assert CodeSymbol.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("prefix", ["def", "async def"])
def test_method_kind_supplied_by_caller(file, prefix):
    node = ast.parse(f"class Client:\n    {prefix} send(self): pass").body[0].body[0]
    symbol = _make_symbol(node, file, SymbolKind.METHOD, "Client.send")
    assert (symbol.kind, symbol.qualified_name) == (SymbolKind.METHOD, "Client.send")


def test_repeated_definitions_have_stable_distinct_ids(file):
    first, later = ast.parse("def pay(): pass\ndef pay(): pass").body
    symbol = _make_symbol(first, file, SymbolKind.FUNCTION, "pay")
    assert _make_symbol(first, file, SymbolKind.FUNCTION, "pay") == symbol
    assert (
        _make_symbol(later, file, SymbolKind.FUNCTION, "pay").symbol_id
        != symbol.symbol_id
    )


@pytest.mark.parametrize(
    "source,kind,error",
    [
        ("send()", SymbolKind.FUNCTION, TypeError),
        ("def send(): pass", "function", TypeError),
        ("def send(): pass", SymbolKind.CLASS, ValueError),
        ("async def send(): pass", SymbolKind.CLASS, ValueError),
        ("class C: pass", SymbolKind.METHOD, ValueError),
        ("class C: pass", SymbolKind.FUNCTION, ValueError),
    ],
)
def test_invalid_node_or_kind(file, source, kind, error):
    with pytest.raises(error):
        _make_symbol(ast.parse(source).body[0], file, kind, "name")


@pytest.mark.parametrize(
    "start,end", [(None, 2), (1, None), (0, 1), (2, 1), (1, 6), (True, 1), (1, "2")]
)
def test_invalid_coordinates(file, start, end):
    node = ast.parse("def pay(): pass").body[0]
    if start is None:
        del node.lineno
    else:
        node.lineno = start
    node.end_lineno = end
    with pytest.raises(ValueError):
        _make_symbol(node, file, SymbolKind.FUNCTION, "pay")


def test_shared_name_constraint(file):
    with pytest.raises(ValidationError, match="qualified_name"):
        _make_symbol(ast.parse("class C: pass").body[0], file, SymbolKind.CLASS, " ")


def observed(file, source):
    record = file.model_copy(update={"line_count": len(source.splitlines())})
    return observe_structure(parse_source_file(record, source))


def test_definition_scopes_and_preorder(file):
    result = observed(
        file,
        """\
class Outer:
    @decorate(factory())
    async def run(self, value=default()):
        def helper(): pass
        class Inner:
            def send(self): pass
    if enabled:
        def pick(self): pass
    else:
        async def pick(self): pass
def run(): pass
""",
    )
    symbols = extract_file_symbols(result)
    assert [(s.qualified_name, s.kind.value) for s in symbols] == [
        ("Outer", "class"),
        ("Outer.run", "method"),
        ("Outer.run.helper", "function"),
        ("Outer.run.Inner", "class"),
        ("Outer.run.Inner.send", "method"),
        ("Outer.pick", "method"),
        ("Outer.pick", "method"),
        ("run", "function"),
    ]
    assert symbols[-3].symbol_id != symbols[-2].symbol_id
    assert extract_file_symbols(result) == symbols


def test_compound_statements_preserve_class_scope(file):
    result = observed(
        file,
        """\
class C:
    for item in items:
        def loop(self): pass
    try:
        with context():
            def inside(self): pass
    except Error:
        def recover(self): pass
    finally:
        def finish(self): pass
    match item:
        case 1:
            def one(self): pass
        case _:
            def other(self): pass
""",
    )
    methods = extract_file_symbols(result)[1:]
    assert [s.qualified_name for s in methods] == [
        "C.loop",
        "C.inside",
        "C.recover",
        "C.finish",
        "C.one",
        "C.other",
    ]
    assert all(s.kind == SymbolKind.METHOD for s in methods)


@pytest.mark.parametrize("source", ["", "import ast\nsend()"])
def test_successful_file_without_definitions(file, source):
    assert extract_file_symbols(observed(file, source)) == ()


def test_header_children_use_outer_scope(file):
    # Definitions cannot occur in Python expressions. A synthetic field exercises
    # the scope assigned to a decorator visited after the definition's body.
    result = observed(file, "class C:\n    def inner(self): pass\ndef outer(): pass")
    module = result.parsed.outcome
    module.body[0].decorator_list.append(module.body.pop())
    symbols = extract_file_symbols(observe_structure(result.parsed))
    assert [(s.qualified_name, s.kind.value) for s in symbols] == [
        ("C", "class"),
        ("C.inner", "method"),
        ("outer", "function"),
    ]


def test_failed_observations(file):
    result = observed(file, "if")
    with pytest.raises(TypeError, match="completed"):
        extract_file_symbols(result)
    with pytest.raises(TypeError, match="module"):
        extract_file_symbols(replace(result, outcome=()))
    limited = observe_structure(observed(file, "pass").parsed, max_nodes=1)
    with pytest.raises(TypeError, match="completed"):
        extract_file_symbols(limited)


@pytest.mark.parametrize("count", [False, 0, 1, 100])
def test_inconsistent_visit_count(file, count):
    result = observed(file, "def pay(): pass")
    with pytest.raises(ValueError, match="visit"):
        extract_file_symbols(replace(result, visited_nodes=count))


def test_invalid_file_on_empty_tree(file):
    result = observed(file, "")
    with pytest.raises(TypeError, match="metadata"):
        extract_file_symbols(
            replace(result, parsed=replace(result.parsed, source_file=None))
        )


@pytest.mark.parametrize("change", ["missing", "extra", "coordinate", "order"])
def test_observation_stream_mismatch(file, change):
    result = observed(file, "def pay(): send()")
    definition, call = result.outcome
    altered = {
        "missing": (call,),
        "extra": (definition, call, definition),
        "coordinate": (replace(definition, end_lineno=3), call),
        "order": (call, definition),
    }
    with pytest.raises(ValueError, match="observations"):
        extract_file_symbols(replace(result, outcome=altered[change]))


def test_duplicate_symbol_id_rejected(file):
    result = observed(file, "def pay(): pass")
    module = result.parsed.outcome
    module.body.append(module.body[0])
    with pytest.raises(ValueError, match="Duplicate symbol ID"):
        extract_file_symbols(observe_structure(result.parsed))


@pytest.fixture(scope="module")
def historical_snapshots(tmp_path_factory):
    root = tmp_path_factory.mktemp("symbol-history")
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
                cwd=root,
                env=env,
                check=True,
                capture_output=True,
                timeout=10,
            )
            .stdout.decode("ascii")
            .strip()
        )

    git("init", "--template=")
    # U+212A KELVIN SIGN normalizes to K in the AST. Keep it in the Git blob.
    text = "@decorate\r\ndef \u212aelvin():\r    # pinned\n    return 1\r\ndef Kelvin(): pass"
    path = root / "a.py"
    path.write_bytes(text.encode())
    (root / "b.py").write_bytes(path.read_bytes())
    git("add", "--", "a.py", "b.py")
    git("commit", "-m", "historical definitions")
    first = CommitRef(repo_id="fixture", commit=git("rev-parse", "HEAD"))
    path.write_bytes(text.replace("return 1", "return 2").encode())
    git("commit", "-am", "later definition")
    later = CommitRef(repo_id="fixture", commit=git("rev-parse", "HEAD"))
    path.write_bytes(b"def working_tree_only(): pass\n")
    return tuple(
        ingest_snapshot(root, rev, IngestionPolicy(), allowed_root=root)
        for rev in (first, later)
    )


def test_versioned_symbol_ids_across_lines_paths_and_commits(historical_snapshots):
    ids = set()
    for snapshot in historical_snapshots:
        parsed = parse_snapshot(snapshot)
        assert [entry.parsed.source_file.path for entry in parsed.files] == [
            "a.py",
            "b.py",
        ]
        for entry in parsed.files:
            pair = extract_file_symbols(entry)
            assert pair == extract_file_symbols(entry)
            assert [(s.qualified_name, s.location.start_line) for s in pair] == [
                ("Kelvin", 2),
                ("Kelvin", 5),
            ]
            for symbol in pair:
                expected = SourceLocation(
                    file_id=snapshot.revision.file_id_for(
                        entry.parsed.source_file.path
                    ),
                    start_line=symbol.location.start_line,
                    end_line=symbol.location.end_line,
                )
                assert symbol.symbol_id == symbol_id_for(
                    expected, SymbolKind.FUNCTION, "Kelvin"
                )
                ids.add(symbol.symbol_id)
    assert len(ids) == 8


def test_pinned_graph_node_and_exact_definition_text(historical_snapshots):
    first, later = historical_snapshots
    for snapshot, value in ((first, 1), (later, 2)):
        entry = parse_snapshot(snapshot).files[0]
        symbol, repeated = extract_file_symbols(entry)
        index = {s.symbol_id: s for s in (symbol, repeated)}
        node = GraphNode(node_id=symbol.symbol_id, kind=NodeKind.SYMBOL)
        assert (
            validate_node(node, files=snapshot.files, symbols=index)
            == entry.parsed.source_file
        )
        assert (symbol.location.start_line, symbol.location.end_line) == (2, 4)
        maps = {"files": snapshot.files, "source_texts": snapshot.source_texts}
        assert read_source_span(symbol.location, snapshot.revision, **maps) == (
            f"def \u212aelvin():\r    # pinned\n    return {value}\r\n"
        )
        assert (
            read_source_span(repeated.location, snapshot.revision, **maps)
            == "def Kelvin(): pass"
        )


def test_symbol_handoff_rejects_other_revision_and_invalid_span(historical_snapshots):
    first, later = historical_snapshots
    symbol, _ = extract_file_symbols(parse_snapshot(first).files[0])
    node = GraphNode(node_id=symbol.symbol_id, kind=NodeKind.SYMBOL)
    maps = {"files": first.files, "source_texts": first.source_texts}
    with pytest.raises(ValueError, match="different repository snapshot"):
        read_source_span(symbol.location, later.revision, **maps)
    with pytest.raises(ValueError, match="matching file record"):
        validate_node(node, files=later.files, symbols={symbol.symbol_id: symbol})
    # The shared ID excludes the end line. File bounds are checked at handoff.
    beyond = SourceLocation(file_id=symbol.location.file_id, start_line=2, end_line=6)
    invalid = CodeSymbol(**{**symbol.model_dump(), "location": beyond})
    with pytest.raises(ValueError, match="line_count"):
        validate_node(node, files=first.files, symbols={invalid.symbol_id: invalid})
    with pytest.raises(ValueError, match="line_count"):
        read_source_span(beyond, first.revision, **maps)


@pytest.fixture
def mixed_symbol_batch(file):
    rev = file.revision
    files, texts = {}, {}
    for path, text in (
        ("zero.py", ""),
        ("wide.py", "f(a,b,c,d,e)"),
        ("syntax.py", "if"),
        ("size.py", "#" * 50),
        ("defs.py", "def a(): pass\ndef b(): pass"),
    ):
        record = SourceFile(
            path=path,
            file_id=rev.file_id_for(path),
            revision=rev,
            line_count=len(text.splitlines()),
        )
        files[record.file_id] = record
        texts[record.file_id] = text
    snapshot = IngestionResult(
        rev,
        files,
        texts,
        (SkippedEntry(b"note.txt", "extension"),),
        (ContentSkip(PythonEntry("binary.py", "100644", "b" * 40), "binary"),),
        IngestionStats(6, 5, 1, 1, sum(map(len, texts.values()))),
    )
    return parse_snapshot(snapshot, SnapshotParsePolicy(max_characters=40, max_nodes=8))


def test_snapshot_inventory_and_rejections(mixed_symbol_batch):
    parsed = mixed_symbol_batch
    result = extract_snapshot_symbols(parsed)
    assert result.revision == parsed.revision
    assert [f.path for f in result.successful_files] == ["defs.py", "zero.py"]
    assert [(e.source_file.path, type(e.reason)) for e in result.rejected_files] == [
        ("size.py", InputSizeExceeded),
        ("syntax.py", SyntaxDiagnostic),
        ("wide.py", TraversalLimitExceeded),
    ]
    assert result.rejected_files == parsed.files[1:4]
    assert result.discovery_skips == parsed.discovery_skips
    assert result.content_skips == parsed.content_skips
    assert [s.qualified_name for s in result.symbols.values()] == ["a", "b"]
    with pytest.raises(TypeError):
        result.symbols["other"] = None


@pytest.mark.parametrize(
    "characters,limit",
    [
        (1, 10),
        (10, 10),
        (0, 0),
        (-1, 0),
        (1, -1),
        (True, 0),
        (1, False),
        (11.0, 10),
        (11, 10.0),
    ],
)
def test_invalid_size_rejection_fails_atomically(mixed_symbol_batch, characters, limit):
    batch = mixed_symbol_batch
    success, size, *remaining = batch.files
    before = extract_snapshot_symbols(batch)
    invalid = replace(size, reason=InputSizeExceeded(characters, limit))
    with pytest.raises(ValueError, match="Invalid S2 size rejection"):
        extract_snapshot_symbols(replace(batch, files=(success, invalid, *remaining)))
    assert extract_snapshot_symbols(batch) == before
    assert [s.qualified_name for s in before.symbols.values()] == ["a", "b"]


@pytest.mark.parametrize("characters,limit", [(11, 10), (1, 0)])
def test_genuine_size_rejection_preserved(mixed_symbol_batch, characters, limit):
    batch = mixed_symbol_batch
    success, size, *remaining = batch.files
    valid = replace(size, reason=InputSizeExceeded(characters, limit))
    result = extract_snapshot_symbols(
        replace(batch, files=(success, valid, *remaining))
    )
    assert result.rejected_files[0] == valid


@pytest.mark.parametrize("admitted", [4, 41, 50])
def test_admitted_character_summary_bounds(mixed_symbol_batch, admitted):
    batch = mixed_symbol_batch
    result = extract_snapshot_symbols(
        replace(batch, stats=replace(batch.stats, admitted_characters=admitted))
    )
    assert result.successful_files
    assert result.rejected_files


@pytest.mark.parametrize("admitted", [0, 1, 3])
def test_admitted_summary_below_physical_line_minimum(mixed_symbol_batch, admitted):
    batch = mixed_symbol_batch
    with pytest.raises(ValueError, match="admitted character"):
        extract_snapshot_symbols(
            replace(batch, stats=replace(batch.stats, admitted_characters=admitted))
        )


@pytest.mark.parametrize("value", [True, -1, 1.0, "1"])
def test_invalid_admitted_character_summary(mixed_symbol_batch, value):
    batch = mixed_symbol_batch
    with pytest.raises(ValueError, match="admitted character"):
        extract_snapshot_symbols(
            replace(batch, stats=replace(batch.stats, admitted_characters=value))
        )


def test_zero_minimum_rejects_positive_summary(file):
    text = "#" * 50
    record = file.model_copy(update={"line_count": 1})
    ingestion = IngestionResult(
        file.revision,
        {file.file_id: record},
        {file.file_id: text},
        (),
        (),
        IngestionStats(1, 1, 0, 0, len(text)),
    )
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy(max_characters=10))
    with pytest.raises(ValueError, match="admitted character"):
        extract_snapshot_symbols(
            replace(parsed, stats=replace(parsed.stats, admitted_characters=1))
        )


def test_zero_line_syntax_rejection_fails_atomically(file):
    result = parse_snapshot(batch_fixture([("a.py", "pass"), ("b.py", "if")]))
    good, rejected = result.files
    assert isinstance(rejected, RejectedFile)
    empty = rejected.source_file.model_copy(update={"line_count": 0})
    invalid = replace(rejected, source_file=empty)
    with pytest.raises(ValueError, match="nonempty file"):
        extract_snapshot_symbols(replace(result, files=(good, invalid)))


def test_empty_file_success_and_nonempty_traversal_rejection(file):
    snapshot = batch_fixture([("empty.py", ""), ("too_deep.py", "pass")])
    result = parse_snapshot(snapshot, SnapshotParsePolicy(max_nodes=2, max_depth=1))
    index = extract_snapshot_symbols(result)
    assert [record.path for record in index.successful_files] == ["empty.py"]
    (rejected,) = index.rejected_files
    assert rejected.source_file.path == "too_deep.py"
    assert rejected.reason == TraversalLimitExceeded("max_depth", 1)


def test_empty_file_cannot_have_a_genuine_traversal_rejection(file):
    parsed = parse_snapshot(batch_fixture([("empty.py", "")]))
    successful = parsed.files[0]
    forged = RejectedFile(
        successful.parsed.source_file,
        TraversalLimitExceeded("max_nodes", 1),
        visited_nodes=1,
    )
    invalid_stats = replace(
        parsed.stats,
        successful_files=0,
        traversal_rejections=1,
        retained_nodes=0,
        retained_observations=0,
        rejected_node_visits=1,
    )
    invalid = replace(parsed, files=(forged,), stats=invalid_stats)
    with pytest.raises(ValueError, match="Invalid S2 traversal rejection"):
        extract_snapshot_symbols(invalid)


def test_empty_snapshot_symbols(file):
    snapshot = IngestionResult(
        file.revision, {}, {}, (), (), IngestionStats(0, 0, 0, 0, 0)
    )
    result = extract_snapshot_symbols(parse_snapshot(snapshot))
    assert result.revision == file.revision and not result.symbols
    assert (
        result.successful_files
        == result.rejected_files
        == result.discovery_skips
        == result.content_skips
        == ()
    )


@pytest.mark.parametrize(
    "budget,limit,visits",
    [
        ("max_nodes", 10, 1),
        ("max_nodes", 2, 3),
        ("max_depth", 10, 1),
        ("max_depth", 1, 2),
        ("unknown", 1, 1),
        ("max_nodes", 0, 0),
        ("max_depth", -1, 1),
        ("max_nodes", True, 1),
        ("max_depth", 1.0, 1),
        ("max_nodes", 1, True),
        ("max_depth", 1, 1.0),
        ("max_nodes", 1, -1),
        ("max_depth", 1, 0),
    ],
)
def test_impossible_traversal_fails_atomically(
    mixed_symbol_batch, budget, limit, visits
):
    batch = mixed_symbol_batch
    success, size, syntax, traversal, empty = batch.files
    prior = extract_snapshot_symbols(batch)
    bad = replace(
        traversal, reason=TraversalLimitExceeded(budget, limit), visited_nodes=visits
    )
    altered = replace(batch, files=(success, size, syntax, bad, empty))
    with pytest.raises(ValueError, match="traversal|visit count"):
        extract_snapshot_symbols(altered)
    assert extract_snapshot_symbols(batch) == prior
    assert len(prior.symbols) == 2


@pytest.mark.parametrize(
    "text,nodes,depth,budget,limit,visited",
    [
        ("pass", 1, 1, "max_nodes", 1, 1),
        ("pass", 2, 1, "max_depth", 1, 1),
        ("f()", 10, 2, "max_depth", 2, 2),
        ("pass\nf()", 10, 2, "max_depth", 2, 3),
        ("pass\nf()", 3, 2, "max_nodes", 3, 3),
    ],
)
def test_genuine_s2_traversal_boundaries(
    file, text, nodes, depth, budget, limit, visited
):
    record = file.model_copy(update={"line_count": len(text.splitlines())})
    snapshot = IngestionResult(
        file.revision,
        {file.file_id: record},
        {file.file_id: text},
        (),
        (),
        IngestionStats(1, 1, 0, 0, len(text)),
    )
    batch = parse_snapshot(
        snapshot, SnapshotParsePolicy(max_nodes=nodes, max_depth=depth)
    )
    (rejection,) = batch.files
    assert rejection.reason == TraversalLimitExceeded(budget, limit)
    assert rejection.visited_nodes == visited
    assert extract_snapshot_symbols(batch).rejected_files == (rejection,)


@pytest.mark.parametrize(
    "field,value", [("kind", ""), ("lineno", True), ("offset", "1")]
)
def test_malformed_syntax_diagnostic(mixed_symbol_batch, field, value):
    batch = mixed_symbol_batch
    success, size, syntax, *rest = batch.files
    bad = replace(syntax, reason=replace(syntax.reason, **{field: value}))
    with pytest.raises(ValueError, match="syntax diagnostic"):
        extract_snapshot_symbols(replace(batch, files=(success, size, bad, *rest)))


@pytest.mark.parametrize("index,lines", [(1, 0), (1, 51), (3, 0)])
def test_rejection_inconsistent_with_file_line_count(mixed_symbol_batch, index, lines):
    batch = mixed_symbol_batch
    entries = list(batch.files)
    entry = entries[index]
    entries[index] = replace(
        entry, source_file=entry.source_file.model_copy(update={"line_count": lines})
    )
    with pytest.raises(ValueError, match="size rejection|traversal rejection"):
        extract_snapshot_symbols(replace(batch, files=tuple(entries)))


def test_historical_repository_symbol_index(historical_snapshots):
    versions = []
    for snapshot in historical_snapshots:
        parsed = parse_snapshot(snapshot)
        result = extract_snapshot_symbols(parsed)
        expected = tuple(
            s for entry in parsed.files for s in extract_file_symbols(entry)
        )
        assert len(expected) == 4
        assert tuple(result.symbols.items()) == tuple(
            (s.symbol_id, s) for s in expected
        )
        assert tuple(extract_snapshot_symbols(parsed).symbols.items()) == tuple(
            result.symbols.items()
        )
        assert [f.path for f in result.successful_files] == ["a.py", "b.py"]
        versions.append(result.symbols)
    assert versions[0].keys().isdisjoint(versions[1])


def test_duplicate_repository_id_fails_atomically(historical_snapshots, monkeypatch):
    parsed = parse_snapshot(historical_snapshots[0])
    first = extract_file_symbols(parsed.files[0])[0]
    calls = []

    def collision(entry):
        calls.append(entry.parsed.source_file.path)
        return (first,)

    before = extract_snapshot_symbols(parsed)
    with monkeypatch.context() as context:
        context.setattr("src.parsing.symbols.extract_file_symbols", collision)
        with pytest.raises(ValueError, match="Duplicate repository"):
            extract_snapshot_symbols(parsed)
    assert calls == ["a.py", "b.py"]
    assert extract_snapshot_symbols(parsed) == before


def test_inconsistent_batch_inputs(mixed_symbol_batch):
    p = mixed_symbol_batch
    good, bad, *rest = p.files
    other = CommitRef(repo_id="another", commit=p.revision.commit)
    foreign = SourceFile(
        revision=other,
        path=bad.source_file.path,
        file_id=other.file_id_for(bad.source_file.path),
        line_count=1,
    )
    cases = [
        None,
        replace(p, revision=other),
        replace(p, files=list(p.files)),
        replace(p, files=(good, replace(bad, source_file=foreign), *rest)),
        replace(p, files=(good, good)),
        replace(p, files=tuple(reversed(p.files))),
        replace(p, files=(None,)),
        replace(p, files=(replace(bad, source_file=None),)),
        replace(p, files=(replace(bad, reason=None),)),
        replace(p, files=(replace(bad, visited_nodes=1),)),
        replace(p, files=(replace(good, outcome=None),)),
        replace(p, discovery_skips=(None,)),
        replace(p, content_skips=(None,)),
        replace(p, discovery_skips=p.discovery_skips * 2),
        replace(p, discovery_skips=(SkippedEntry(b"defs.py", "extension"),)),
        replace(p, stats=replace(p.stats, retained_nodes=0)),
        replace(p, stats=replace(p.stats, retained_observations=-1)),
        replace(p, stats=replace(p.stats, successful_files=99)),
    ]
    for invalid in cases:
        with pytest.raises((TypeError, ValueError)):
            extract_snapshot_symbols(invalid)
