import ast
import linecache
import os
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.ingestion.snapshot import (
    IngestionPolicy,
    IngestionResult,
    IngestionStats,
    ingest_snapshot,
)
from src.parsing import _ast_worker
from src.parsing._ast_worker import ParserWorker, ParserWorkerError
from src.parsing.python_ast import (
    ExtractedSourceEvidence,
    InputSizeExceeded,
    NodeObservation,
    ParseResult,
    RejectedFile,
    SnapshotBudgetExceeded,
    SnapshotParsePolicy,
    SnapshotParseStats,
    SyntaxDiagnostic,
    TraversalLimitExceeded,
    extract_source_evidence,
    observe_structure,
    parse_snapshot,
    parse_source_file,
)
from src.schemas.repository import CommitRef, SourceFile


def file_record(lines, path="billing.py"):
    revision = CommitRef(repo_id="demo/payments", commit="a" * 40)
    return SourceFile(
        revision=revision,
        path=path,
        file_id=revision.file_id_for(path),
        line_count=lines,
    )


@pytest.mark.parametrize("winerror", [32, 33])
def test_worker_cleanup_retries_transient_sharing_violation(monkeypatch, winerror):
    worker = ParserWorker()
    with worker:
        worker.parse("pass")
        directory = worker._worker_directory
        path = Path(directory.name)
        cleanup = directory.cleanup
        attempts = []

        def transient():
            attempts.append(1)
            assert worker.process.returncode is not None
            assert worker.executor is None
            assert worker.process.stdin.closed and worker.process.stdout.closed
            if len(attempts) < 3:
                error = PermissionError("private filesystem detail")
                error.winerror = winerror
                raise error
            cleanup()

        monkeypatch.setattr(directory, "cleanup", transient)
        delays = []
        monkeypatch.setattr(_ast_worker, "sleep", delays.append)
    assert len(attempts) == 3 and len(delays) == 2
    assert not path.exists()
    worker._cleanup_worker()


@pytest.mark.parametrize("winerror,expected_attempts", [(32, 4), (5, 1)])
def test_persistent_cleanup_failure_preserves_primary_error(
    monkeypatch, winerror, expected_attempts
):
    worker = ParserWorker()
    worker.parse("pass")
    directory = worker._worker_directory
    cleanup = directory.cleanup
    attempts = []

    def fail():
        attempts.append(1)
        error = PermissionError("private filesystem detail")
        error.winerror = winerror
        raise error

    primary = ParserWorkerError("Parser worker failed")
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(directory, "cleanup", fail)
            patcher.setattr(_ast_worker, "sleep", lambda delay: None)
            with pytest.raises(ParserWorkerError) as caught, worker:
                raise primary
            assert caught.value is primary
            assert primary.__notes__ == [
                "Parser worker cleanup failed; owned resources may remain"
            ]
            assert "private filesystem detail" not in str(primary.__notes__)
            assert worker._worker_directory is directory
            assert len(attempts) == expected_attempts
    finally:
        cleanup()
    worker._cleanup_worker()


def test_normal_exit_reports_permanent_cleanup_failure(monkeypatch):
    worker = ParserWorker()
    worker.parse("pass")
    directory = worker._worker_directory
    cleanup = directory.cleanup
    try:
        with monkeypatch.context() as patcher:

            def fail():
                raise PermissionError("private filesystem detail")

            patcher.setattr(directory, "cleanup", fail)
            with pytest.raises(ParserWorkerError, match="cleanup failed"), worker:
                pass
            assert worker._worker_directory is directory
    finally:
        cleanup()
    worker._cleanup_worker()


@pytest.mark.parametrize(
    "source, lines, kinds",
    [
        ("", 0, []),
        ("# one comment\n", 1, []),
        ("balance = 2", 1, [ast.Assign]),
        ("def charge():\n    pass\n", 2, [ast.FunctionDef]),
        ("async def refund():\n    pass", 2, [ast.AsyncFunctionDef]),
        ("é = (\r\n  1\r)\n", 3, [ast.Assign]),
        ("# unicode separator \u2028 in comment\n", 1, []),
        ("raise RuntimeError('must stay inert')", 1, [ast.Raise]),
    ],
)
def test_parsed_module(source, lines, kinds):
    record = file_record(lines)
    result = parse_source_file(record, source)
    assert result.source_file == record
    assert isinstance(result.outcome, ast.Module)
    assert [type(statement) for statement in result.outcome.body] == kinds


@pytest.mark.parametrize(
    "source,kind",
    [("  pass", "IndentationError"), ("if private_label", "SyntaxError")],
)
def test_syntax_failure_preserves_identity_and_parser_positions(source, kind):
    record = file_record(1, "src/Café.py")
    with pytest.raises(SyntaxError) as original:
        ast.parse(source, filename=record.path)
    result = parse_source_file(record, source)
    error = original.value
    assert result.source_file == record
    assert result.outcome == SyntaxDiagnostic(
        kind, error.lineno, error.offset, error.end_lineno, error.end_offset
    )
    assert source not in repr(result)


def test_filename_grammar_and_redaction():
    record = file_record(1)
    result = parse_source_file(record, "type sensitive = int")
    assert result.source_file == record
    assert isinstance(result.outcome, SyntaxDiagnostic)
    assert result.outcome.kind == "SyntaxError"
    assert "sensitive" not in repr(result)


@pytest.mark.parametrize("policy", ["always", "ignore", "error"])
def test_parser_warning_provenance_and_restoration(tmp_path, monkeypatch, policy):
    monkeypatch.chdir(tmp_path)
    record = file_record(1, "fixture.py")
    (tmp_path / record.path).write_text("# UNPINNED_MARKER\n", encoding="utf-8")
    source = r"value = '\q'"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = ast.dump(ast.parse(source), include_attributes=True)
    with warnings.catch_warnings(record=True) as outside:
        warnings.simplefilter(policy)
        filters = warnings.filters
        showwarning = warnings.showwarning
        with patch("linecache.getlines", wraps=linecache.getlines) as lookup:
            result = parse_source_file(record, source)
        assert all(call.args[0] != record.path for call in lookup.call_args_list)
        assert result.source_file == record
        assert warnings.filters is filters
        assert warnings.showwarning is showwarning
        assert not outside
        assert ast.dump(result.outcome, include_attributes=True) == expected


def test_formatter_cannot_print_working_tree_line(tmp_path, monkeypatch, capsys):
    def display(message, category, filename, lineno, file=None, line=None):
        sys.stderr.write(warnings.formatwarning(message, category, filename, lineno))

    monkeypatch.chdir(tmp_path)
    record = file_record(1, "unpublished.py")
    (tmp_path / record.path).write_text("# UNPINNED_MARKER\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-worker")
    monkeypatch.setenv("PYTHONPATH", "must-not-reach-worker")
    with (
        warnings.catch_warnings(),
        patch.object(subprocess, "Popen", wraps=subprocess.Popen) as launch,
    ):
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", display)
        result = parse_source_file(record, r"value = '\q'")
    args, options = launch.call_args
    assert args[0] == [sys.executable, "-I", "-S", "-B", str(_ast_worker._SCRIPT)]
    worker_cwd = Path(options["cwd"])
    assert worker_cwd != _ast_worker._SCRIPT.parent and worker_cwd != tmp_path
    assert not worker_cwd.exists()
    assert options["shell"] is False
    assert "OPENAI_API_KEY" not in options["env"]
    assert "PYTHONPATH" not in options["env"]
    if os.name == "nt":
        assert set(options["env"]) == {
            "SystemRoot",
            "SystemDrive",
            "ProgramData",
            "TEMP",
            "TMP",
        }
        assert options["env"]["TEMP"] == options["env"]["TMP"] == str(worker_cwd)
    else:
        assert set(options["env"]) <= {"SystemRoot"}
    assert isinstance(result.outcome, ast.Module)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "name,value",
    [
        ("SystemRoot", None),
        ("SystemDrive", None),
        ("ProgramData", None),
        ("SystemRoot", r"%SystemDrive%\Windows"),
        ("SystemDrive", r"%SystemDrive%"),
        ("ProgramData", r"%SystemDrive%\ProgramData"),
    ],
)
def test_windows_worker_environment_rejects_missing_or_unresolved_paths(
    monkeypatch, tmp_path, name, value
):
    for variable, default in (
        ("SystemRoot", r"C:\Windows"),
        ("SystemDrive", "C:"),
        ("ProgramData", r"C:\ProgramData"),
    ):
        monkeypatch.setenv(variable, default)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        _ast_worker._worker_environment(str(tmp_path), windows=True)


def test_windows_worker_environment_is_allowlisted(monkeypatch, tmp_path):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("SystemDrive", "C:")
    monkeypatch.setenv("ProgramData", r"C:\ProgramData")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\user\AppData\Local")
    monkeypatch.setenv("PYTHONHOME", "secret-python-config")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-token")
    env = _ast_worker._worker_environment(str(tmp_path), windows=True)
    assert env == {
        "SystemRoot": r"C:\Windows",
        "SystemDrive": "C:",
        "ProgramData": r"C:\ProgramData",
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
    }


def test_non_windows_worker_environment_remains_minimal(monkeypatch, tmp_path):
    monkeypatch.setenv("SystemRoot", "opaque-system-root")
    monkeypatch.setenv("SystemDrive", "C:")
    monkeypatch.setenv("ProgramData", r"C:\ProgramData")
    monkeypatch.setenv("PYTHONPATH", "must-not-pass")
    assert _ast_worker._worker_environment(str(tmp_path), windows=False) == {
        "SystemRoot": "opaque-system-root"
    }


def test_worker_startup_failure_cleans_private_directory(monkeypatch):
    directories = []
    make_directory = _ast_worker._new_worker_directory

    def track_directory():
        directory = make_directory()
        directories.append(directory.name)
        return directory

    monkeypatch.setattr(_ast_worker, "_new_worker_directory", track_directory)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError())
    )
    worker = ParserWorker()
    with pytest.raises(ParserWorkerError, match="failed"), worker:
        worker.parse("pass")
    assert len(directories) == 1 and not Path(directories[0]).exists()
    assert worker._worker_directory is None


def test_missing_windows_environment_cleans_private_directory(monkeypatch):
    for name in ("SystemRoot", "SystemDrive", "ProgramData"):
        monkeypatch.delenv(name, raising=False)
    directories = []
    make_directory = _ast_worker._new_worker_directory

    def track_directory():
        directory = make_directory()
        directories.append(directory.name)
        return directory

    monkeypatch.setattr(_ast_worker, "_new_worker_directory", track_directory)
    monkeypatch.setattr(_ast_worker.os, "name", "nt")
    worker = ParserWorker()
    with pytest.raises(ParserWorkerError, match="failed"), worker:
        worker.parse("pass")
    assert len(directories) == 1 and not Path(directories[0]).exists()


def test_exact_unicode_and_zero_boundaries():
    assert isinstance(
        parse_source_file(file_record(1), "é", max_characters=1).outcome, ast.Module
    )
    assert isinstance(
        parse_source_file(file_record(0), "", max_characters=0).outcome, ast.Module
    )


def test_unrelated_thread_warning_during_exchange(monkeypatch):
    ready, emitted = Event(), Event()
    original = ParserWorker._exchange

    def exchange(worker, payload):
        ready.set()
        assert emitted.wait(5)
        return original(worker, payload)

    def other_thread():
        if ready.wait(5):
            warnings.warn("unrelated marker", UserWarning, stacklevel=1)
            emitted.set()

    monkeypatch.setattr(ParserWorker, "_exchange", exchange)
    with warnings.catch_warnings(record=True) as caller:
        warnings.simplefilter("always")
        filters, hook = warnings.filters, warnings.showwarning
        thread = Thread(target=other_thread)
        thread.start()
        try:
            result = parse_source_file(file_record(1), r"marker = '\q'")
        finally:
            thread.join(6)
        assert isinstance(result.outcome, ast.Module)
        assert warnings.filters is filters and warnings.showwarning is hook
        assert [str(w.message) for w in caller] == ["unrelated marker"]


def test_worker_literal_and_coordinate_fidelity():
    source = (
        "é = [b'\\x00\\xff', 1e999, 2.5j, ..., None, False, '\\ud800',\r\n"
        + "0x"
        + "f" * 4300
        + "]\r"
        + "def f(a, *, b): return {**a}\n"
    )
    expected = ast.parse(source)
    result = parse_source_file(file_record(3), source).outcome
    for a, b in zip(ast.walk(expected), ast.walk(result), strict=True):
        assert type(a) is type(b)
        assert [getattr(a, k) for k in a._attributes] == [
            getattr(b, k) for k in b._attributes
        ]
        if isinstance(a, ast.Constant):
            assert type(a.value) is type(b.value)
            assert a.value == b.value
    assert result.body[1].args.kw_defaults == [None]
    assert result.body[1].body[0].value.keys == [None]


@pytest.mark.parametrize("source", ["+" * 1200 + "1", "pass;" * 4096])
def test_deep_and_wide_worker_trees(source):
    expected = ast.parse(source)
    result = parse_source_file(file_record(1), source).outcome
    assert [type(n) for n in ast.walk(result)] == [type(n) for n in ast.walk(expected)]


def test_structural_round_trip_and_shared_operators():
    source = """@dec(arg)
async def f(a: T, /, *args, b, **kwargs) -> U:
    async with ctx(a) as data:
        match data:
            case {"k": [first, *rest]} if b:
                return [x + 1 + a for x in rest if x]
"""
    module = parse_source_file(file_record(len(source.splitlines())), source).outcome
    assert ast.dump(module, include_attributes=True) == ast.dump(
        ast.parse(source), include_attributes=True
    )
    first, second = [n for n in ast.walk(module) if isinstance(n, ast.Add)]
    assert first is second


def test_blocked_request_write_times_out_and_closes(tmp_path, monkeypatch):
    script = tmp_path / "idle_worker.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="ascii")
    monkeypatch.setattr(_ast_worker, "_SCRIPT", script)
    monkeypatch.setattr(_ast_worker, "_TIMEOUT", 0.5)
    worker = ParserWorker()
    with pytest.raises(ParserWorkerError, match="timed out"), worker:
        worker.parse("#" * (2 * 1024 * 1024))
    assert worker.process.returncode is not None
    assert worker.process.stdin.closed and worker.process.stdout.closed


def test_snapshot_reuses_one_launched_worker(monkeypatch):
    processes = []
    directories = []
    start = ParserWorker._start

    def track(worker):
        start(worker)
        processes.append(worker.process)
        directories.append(worker._worker_directory.name)

    monkeypatch.setattr(ParserWorker, "_start", track)
    snapshot = batch_fixture([("b.py", "class B: pass"), ("a.py", "def a(): pass")])
    first, second = (parse_snapshot(snapshot) for _ in range(2))
    assert len(processes) == 2 and all(p.returncode == 0 for p in processes)
    assert all(not Path(directory).exists() for directory in directories)
    assert [item.parsed.source_file.path for item in first.files] == ["a.py", "b.py"]
    assert [item.outcome for item in first.files] == [
        item.outcome for item in second.files
    ]


@pytest.mark.parametrize(
    "action",
    [
        "import time; time.sleep(6)",
        "raise SystemExit(7)",
        "send(b'not a reply')",
        "send(b'A\\n[\"NotAnAst\",[],[]]\\n')",
        "send(b'A\\n[\"Module\",[42,[]],[]]\\n')",
        "send(b'S\\n[\"private marker\",1,1,1,1]')",
        "sys.stdout.buffer.write(struct.pack('!4sI', b'CVA1', 2**31)); sys.stdout.buffer.flush()",
    ],
    ids=[
        "timeout",
        "crash",
        "malformed",
        "unknown-type",
        "bad-field",
        "bad-diagnostic",
        "oversize",
    ],
)
def test_worker_fault_is_sanitized_and_reaped(tmp_path, monkeypatch, action):
    script = tmp_path / "fixture_worker.py"
    script.write_text(
        "import struct, sys\n"
        "def send(data):\n"
        "    sys.stdout.buffer.write(struct.pack('!4sI', b'CVA1', len(data)) + data)\n"
        "    sys.stdout.buffer.flush()\n"
        "_, size = struct.unpack('!4sI', sys.stdin.buffer.read(8))\n"
        "sys.stdin.buffer.read(size)\n" + action,
        encoding="utf-8",
    )
    monkeypatch.setattr(_ast_worker, "_SCRIPT", script)
    if "sleep" in action:
        monkeypatch.setattr(_ast_worker, "_TIMEOUT", 0.5)
    worker = ParserWorker()
    worker_directories = []
    original_start = ParserWorker._start

    def track_start(instance):
        original_start(instance)
        worker_directories.append(instance._worker_directory.name)

    monkeypatch.setattr(ParserWorker, "_start", track_start)
    with (
        pytest.raises(
            ParserWorkerError, match="timed out" if "sleep" in action else "failed"
        ),
        worker,
    ):
        worker.parse("private marker")
    assert worker.process.returncode is not None
    assert worker.process.stdin.closed and worker.process.stdout.closed
    assert len(worker_directories) == 1
    assert not Path(worker_directories[0]).exists()


def test_relative_windows_cache_path_stays_outside_repository(tmp_path, monkeypatch):
    script = tmp_path / "cache_fixture_worker.py"
    script.write_text(
        "from pathlib import Path\n"
        "import struct, sys\n"
        "cache = Path('%SystemDrive%') / 'ProgramData' / 'Microsoft' / 'Windows' / 'Caches'\n"
        "cache.mkdir(parents=True)\n"
        "(cache / 'synthetic.db').write_bytes(b'test-only')\n"
        "header = sys.stdin.buffer.read(8)\n"
        "_, size = struct.unpack('!4sI', header)\n"
        "sys.stdin.buffer.read(size)\n"
        'reply = b\'A\\n["Module",[[{"node":1}],[]],[]]\\n["Pass",[],[1,0,1,4]]\\n\'\n'
        "sys.stdout.buffer.write(struct.pack('!4sI', b'CVA1', len(reply)) + reply)\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(_ast_worker, "_SCRIPT", script)
    artifact = (
        _ast_worker._PROJECT_ROOT
        / "src/parsing/%SystemDrive%/ProgramData/Microsoft/Windows/Caches"
    )
    before = (
        tuple(
            sorted(
                (str(path.relative_to(artifact)), path.stat().st_size)
                for path in artifact.rglob("*")
                if path.is_file()
            )
        )
        if artifact.exists()
        else None
    )
    result = parse_source_file(file_record(1), "pass")
    assert isinstance(result.outcome, ast.Module)
    after = (
        tuple(
            sorted(
                (str(path.relative_to(artifact)), path.stat().st_size)
                for path in artifact.rglob("*")
                if path.is_file()
            )
        )
        if artifact.exists()
        else None
    )
    assert after == before


def test_multibyte_transport_limit_precedes_launch(monkeypatch):
    monkeypatch.setattr(_ast_worker, "_REQUEST_LIMIT", 4)
    with (
        patch.object(ParserWorker, "_start") as start,
        pytest.raises(ParserWorkerError, match="transport limit"),
    ):
        parse_source_file(file_record(1), "#💳")
    start.assert_not_called()


def test_size_rejection_precedes_parser():
    record = file_record(1)
    with patch.object(ParserWorker, "_start") as parser:
        result = parse_source_file(record, "é()", max_characters=2)
    parser.assert_not_called()
    assert result.source_file == record
    assert result.outcome == InputSizeExceeded(3, 2)


@pytest.mark.parametrize("limit", [-1, True, 1.5])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="max_characters"):
        parse_source_file(file_record(0), "", max_characters=limit)


@pytest.mark.parametrize("record,text", [(None, ""), (file_record(0), b"")])
def test_wrong_input_types(record, text):
    with pytest.raises(TypeError):
        parse_source_file(record, text)


def test_revalidate_metadata():
    record = file_record(1)
    invalid_revision = record.revision.model_copy(update={"commit": "wrong"})
    for fields in (
        {"revision": invalid_revision},
        {"path": "other.py"},
        {"line_count": True},
    ):
        with pytest.raises(ValidationError):
            parse_source_file(record.model_copy(update=fields), "pass")


def test_line_count_mismatch_precedes_size_policy():
    with pytest.raises(ValueError, match="line count"):
        parse_source_file(file_record(2), "pass\r\n", max_characters=0)


@pytest.mark.parametrize("text", ["a\x00b", "#\ud800"])
def test_invalid_decoded_handoff(text):
    with pytest.raises(ValueError, match="decoded S1 source"):
        parse_source_file(file_record(1), text)


def test_internal_failure_propagates():
    with (
        patch(
            "src.parsing.python_ast.ParserWorker.parse",
            side_effect=RuntimeError("parser failed"),
        ),
        pytest.raises(RuntimeError, match="parser failed"),
    ):
        parse_source_file(file_record(1), "pass")


@pytest.mark.parametrize("source,lines", [("", 0), ("# send()", 1), ('"send()"', 1)])
def test_no_observable_syntax(source, lines):
    parsed = parse_source_file(file_record(lines), source)
    assert observe_structure(parsed).outcome == ()


def test_definitions_imports_and_decorators_in_ast_field_order():
    source = (
        "import a, b\n"
        "from .payments import charge\n"
        "@decorate()\n"
        "class Outer:\n"
        "    class Inner:\n"
        "        async def settle(self):\n"
        "            def helper():\n"
        "                return charge()\n"
        "            return helper()\n"
    )
    parsed = parse_source_file(file_record(9, "src/Wallet.py"), source)
    result = observe_structure(parsed)
    assert result.parsed is parsed
    assert result.parsed.source_file.path == "src/Wallet.py"
    assert result == observe_structure(parsed)
    assert [(item.kind, item.lineno) for item in result.outcome] == [
        ("Import", 1),
        ("ImportFrom", 2),
        ("ClassDef", 4),
        ("ClassDef", 5),
        ("AsyncFunctionDef", 6),
        ("FunctionDef", 7),
        ("Call", 8),
        ("Call", 9),
        ("Call", 3),
    ]


def test_conditional_argument_calls_follow_field_order():
    source = "send(first() if ready() else last())"
    parsed = parse_source_file(file_record(1), source)
    calls = observe_structure(parsed).outcome
    assert [
        (item.kind, source[item.col_offset : item.end_col_offset]) for item in calls
    ] == [
        ("Call", source),
        ("Call", "ready()"),
        ("Call", "first()"),
        ("Call", "last()"),
    ]


def test_same_line_multiplicity_and_multiline_byte_coordinates():
    source = "é = 1; send(); send(\n    é\n)"
    parsed = parse_source_file(file_record(3), source)
    assert observe_structure(parsed).outcome == (
        NodeObservation("Call", 1, 8, 1, 14),
        NodeObservation("Call", 1, 16, 3, 1),
    )


def test_missing_coordinates_are_preserved_independently():
    parsed = parse_source_file(file_record(1), "send()")
    call = parsed.outcome.body[0].value
    del call.col_offset
    call.end_lineno = None
    assert observe_structure(parsed).outcome == (
        NodeObservation("Call", 1, None, None, 6),
    )


def test_budgets_count_all_occurrences_including_shared_contexts():
    # Module; twice Expr -> Call -> Name -> Load. Shared Load counts twice.
    parsed = parse_source_file(file_record(1), "a(); b()")
    assert len(observe_structure(parsed, max_nodes=9, max_depth=5).outcome) == 2
    for limits, reason, cap in [
        ({"max_nodes": 8}, "max_nodes", 8),
        ({"max_depth": 4}, "max_depth", 4),
        ({"max_nodes": 4, "max_depth": 4}, "max_nodes", 4),
    ]:
        result = observe_structure(parsed, **limits)
        assert result.parsed is parsed
        assert result.outcome == TraversalLimitExceeded(reason, cap)


def test_wide_tree_stops_requesting_siblings_at_first_excess_child():
    parsed = parse_source_file(file_record(1), "pass; pass; pass")
    original = ast.iter_child_nodes
    yielded = []

    def children(node):
        for child in original(node):
            yielded.append(child)
            yield child

    with patch("src.parsing.python_ast.ast.iter_child_nodes", children):
        result = observe_structure(parsed, max_nodes=1)
    assert result.outcome == TraversalLimitExceeded("max_nodes", 1)
    assert yielded == [parsed.outcome.body[0]]


def test_deep_tree_uses_explicit_stack():
    value = ast.Constant(value=1)
    for _ in range(1500):
        value = ast.UnaryOp(op=ast.UAdd(), operand=value)
    root = ast.Module(body=[ast.Expr(value=value)], type_ignores=[])
    parsed = ParseResult(file_record(1), root)
    assert observe_structure(parsed, max_depth=1503).outcome == ()


@pytest.mark.parametrize("field", ["max_nodes", "max_depth"])
@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_traversal_limits_require_positive_integers(field, invalid):
    parsed = parse_source_file(file_record(0), "")
    with pytest.raises(ValueError, match=field):
        observe_structure(parsed, **{field: invalid})


@pytest.mark.parametrize("source,limit", [("if", 2), ("pass", 3)])
def test_parse_rejections_pass_through_without_traversal(source, limit):
    parsed = parse_source_file(file_record(1), source, max_characters=limit)
    with patch("src.parsing.python_ast.ast.iter_child_nodes") as children:
        result = observe_structure(parsed)
    children.assert_not_called()
    assert result.outcome is parsed.outcome
    assert result.parsed is parsed


def test_unexpected_traversal_errors_propagate():
    parsed = parse_source_file(file_record(0), "")
    with (
        patch(
            "src.parsing.python_ast.ast.iter_child_nodes",
            side_effect=RuntimeError("fault"),
        ),
        pytest.raises(RuntimeError, match="fault"),
    ):
        observe_structure(parsed)
    with pytest.raises(TypeError, match="module"):
        observe_structure(ParseResult(parsed.source_file, object()))


def evidence_fixture(text, lines):
    file = file_record(lines)
    snapshot = IngestionResult(
        file.revision,
        {file.file_id: file},
        {file.file_id: text},
        (),
        (),
        IngestionStats(1, 1, 0, 0, len(text.encode())),
    )
    return observe_structure(parse_source_file(file, text)), snapshot


def test_unicode_same_line_evidence():
    text = "é(); send(  '💳' )  # payment"
    result, snapshot = evidence_fixture(text, 1)
    first, second = [extract_source_evidence(result, i, snapshot) for i in (0, 1)]
    assert isinstance(second, ExtractedSourceEvidence)
    assert first.fragment == "é()"
    assert second.fragment == "send(  '💳' )"
    assert text.index("send") == 5
    assert second.observation.col_offset == 6
    assert first.whole_lines == second.whole_lines == text
    assert second.source_file == result.parsed.source_file
    assert first.location == second.location
    assert second.location.file_id == second.source_file.file_id


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_nested_definition_preserves_tabs_and_terminators(newline):
    text = newline.join(["def outer():", "\tdef inner():", "\t\tpass", ""])
    result, snapshot = evidence_fixture(text, 3)
    inner = extract_source_evidence(result, 1, snapshot)
    assert inner.fragment == f"def inner():{newline}\t\tpass"
    assert inner.whole_lines == f"\t{inner.fragment}{newline}"
    assert (inner.location.start_line, inner.location.end_line) == (2, 3)


def test_mixed_terminators_in_multiline_call():
    text = "send(\r\n  1,\r  2\n)\r\n"
    result, snapshot = evidence_fixture(text, 4)
    evidence = extract_source_evidence(result, 0, snapshot)
    assert evidence.fragment == text[:-2]
    assert evidence.whole_lines == text


@pytest.mark.parametrize(
    "field,value",
    [
        ("lineno", False),
        ("end_lineno", 1.5),
        ("lineno", 0),
        ("end_lineno", 3),
        ("col_offset", "0"),
        ("end_col_offset", True),
        ("col_offset", -1),
        ("end_col_offset", 5),
        ("col_offset", 1),
        ("end_col_offset", 1),
    ],
)
def test_invalid_positions(field, value):
    result, snapshot = evidence_fixture("é()\r\nx()", 2)
    obs = replace(result.outcome[0], **{field: value})
    with pytest.raises(ValueError):
        extract_source_evidence(replace(result, outcome=(obs,)), 0, snapshot)


@pytest.mark.parametrize(
    "changes",
    [
        {"lineno": 2},
        {"col_offset": 3, "end_col_offset": 2},
        {"end_col_offset": 0},
        {"end_lineno": None, "col_offset": 1},
    ],
)
def test_reversed_empty_and_partially_invalid(changes):
    result, snapshot = evidence_fixture("é()\npass", 2)
    obs = replace(result.outcome[0], **changes)
    with pytest.raises(ValueError):
        extract_source_evidence(replace(result, outcome=(obs,)), 0, snapshot)


@pytest.mark.parametrize(
    "missing", ["col_offset", "end_col_offset", "lineno", "end_lineno"]
)
def test_incomplete_positions_preserve_available_evidence(missing):
    result, snapshot = evidence_fixture("send(  )\n", 1)
    obs = replace(result.outcome[0], **{missing: None})
    with patch("ast.unparse", side_effect=AssertionError("reconstructed evidence")):
        evidence = extract_source_evidence(replace(result, outcome=(obs,)), 0, snapshot)
    assert evidence.observation == obs
    assert evidence.fragment is None
    assert evidence.whole_lines == ("send(  )\n" if "offset" in missing else None)
    assert (evidence.location is None) == ("lineno" in missing)


def test_snapshot_mismatches():
    result, snapshot = evidence_fixture("send()", 1)
    file = result.parsed.source_file
    for invalid in [
        replace(
            snapshot, revision=CommitRef(repo_id="other", commit=file.revision.commit)
        ),
        replace(
            snapshot, revision=CommitRef(repo_id=file.revision.repo_id, commit="b" * 40)
        ),
        replace(snapshot, files={file.file_id: file_record(1, "other.py")}),
        replace(snapshot, source_texts={}),
        replace(snapshot, source_texts={file.file_id: "send()\n\n"}),
    ]:
        with pytest.raises(ValueError):
            extract_source_evidence(result, 0, invalid)


def test_empty_and_failed_results():
    empty, snapshot = evidence_fixture("", 0)
    with pytest.raises(IndexError):
        extract_source_evidence(empty, 0, snapshot)
    failed, snapshot = evidence_fixture("if", 1)
    with pytest.raises(TypeError, match="completed"):
        extract_source_evidence(failed, 0, snapshot)


def test_span_reader_failure_propagates():
    result, snapshot = evidence_fixture("send()", 1)
    with (
        patch(
            "src.parsing.python_ast.read_source_span",
            side_effect=RuntimeError("reader failed"),
        ),
        pytest.raises(RuntimeError, match="reader failed"),
    ):
        extract_source_evidence(result, 0, snapshot)


def batch_fixture(entries):
    revision = file_record(0).revision
    files, texts = {}, {}
    for path, text in entries:
        file = file_record(len(text.splitlines()), path)
        files[file.file_id] = file
        texts[file.file_id] = text
    stats = IngestionStats(
        len(files), len(files), 0, 0, sum(len(t.encode()) for t in texts.values())
    )
    return IngestionResult(revision, files, texts, (), (), stats)


def test_empty_batch():
    policy = SnapshotParsePolicy(
        max_files=0,
        max_total_characters=0,
        max_retained_nodes=0,
        max_retained_observations=0,
    )
    result = parse_snapshot(batch_fixture([]), policy)
    assert result.files == ()
    assert result.stats == SnapshotParseStats(0, 0, 0, 0, 0, 0, 0, 0)


def test_case_sensitive_batch_order_and_stats():
    snapshot = batch_fixture([("é.py", "# comment"), ("a.py", "if"), ("A.py", "")])
    result = parse_snapshot(snapshot)
    first, bad, last = result.files
    assert [
        first.parsed.source_file.path,
        bad.source_file.path,
        last.parsed.source_file.path,
    ] == ["A.py", "a.py", "é.py"]
    assert isinstance(bad.reason, SyntaxDiagnostic)
    assert result.revision == snapshot.revision
    assert isinstance(first.parsed.outcome, ast.Module)
    assert first.outcome == last.outcome == ()
    assert result.stats == SnapshotParseStats(2, 1, 0, 0, 11, 2, 0, 0)


def test_one_file_character_admission_precedes_parser():
    snapshot = batch_fixture([("billing.py", "é()")])
    policy = SnapshotParsePolicy(max_files=1, max_total_characters=3)
    result = parse_snapshot(snapshot, policy)
    assert result.stats == SnapshotParseStats(1, 0, 0, 0, 3, 5, 1, 0)
    assert extract_source_evidence(result.files[0], 0, snapshot).fragment == "é()"
    with patch.object(ParserWorker, "_start") as parser:
        with pytest.raises(SnapshotBudgetExceeded, match="max_total_characters"):
            parse_snapshot(snapshot, replace(policy, max_total_characters=2))
        parser.assert_not_called()


def test_per_file_policy_isolation():
    snapshot = batch_fixture([("a.py", "123456"), ("b.py", "f()"), ("c.py", "pass")])
    result = parse_snapshot(
        snapshot,
        SnapshotParsePolicy(
            max_characters=5, max_nodes=3, max_total_characters=7, max_retained_nodes=2
        ),
    )
    too_big, too_deep, ok = result.files
    assert too_big.reason == InputSizeExceeded(6, 5)
    assert too_deep == RejectedFile(
        snapshot.files[too_deep.source_file.file_id],
        TraversalLimitExceeded("max_nodes", 3),
        3,
    )
    assert ok.outcome == ()
    assert result.stats == SnapshotParseStats(1, 0, 1, 1, 7, 2, 0, 3)


@pytest.mark.parametrize(
    "field",
    [
        "max_files",
        "max_total_characters",
        "max_retained_nodes",
        "max_retained_observations",
    ],
)
def test_exact_and_exceeded_aggregate_limits(field):
    snapshot = batch_fixture([("a.py", "f()"), ("b.py", "g()")])
    policy = SnapshotParsePolicy(
        max_files=2,
        max_total_characters=6,
        max_retained_nodes=10,
        max_retained_observations=2,
    )
    result = parse_snapshot(snapshot, policy)
    assert result.stats == SnapshotParseStats(2, 0, 0, 0, 6, 10, 2, 0)
    with pytest.raises(SnapshotBudgetExceeded, match=field):
        parse_snapshot(snapshot, replace(policy, **{field: getattr(policy, field) - 1}))


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_characters", -1),
        ("max_nodes", 0),
        ("max_depth", True),
        ("max_files", 1.25),
        ("max_total_characters", -1),
        ("max_retained_nodes", False),
        ("max_retained_observations", -1),
    ],
)
def test_invalid_batch_policy(field, value):
    with pytest.raises(ValueError, match=field):
        SnapshotParsePolicy(**{field: value})


def test_preflight_checks_every_pair_before_parsing():
    snapshot = batch_fixture([("a.py", "pass"), ("b.py", "pass")])
    key, file = list(snapshot.files.items())[-1]
    other = CommitRef(repo_id="other", commit=file.revision.commit)
    invalid = [
        replace(snapshot, revision=None),
        replace(snapshot, revision=other.model_copy(update={"commit": "bad"})),
        replace(snapshot, revision=other),
        replace(snapshot, files=[]),
        replace(snapshot, source_texts={}),
        replace(snapshot, source_texts={**snapshot.source_texts, "extra": "pass"}),
        replace(snapshot, files={"wrong": file}, source_texts={"wrong": "pass"}),
        replace(
            snapshot,
            files={**snapshot.files, key: file.model_copy(update={"line_count": -1})},
        ),
        replace(
            snapshot,
            files={
                **snapshot.files,
                key: file.model_copy(update={"revision": file.revision.model_dump()}),
            },
        ),
    ]
    invalid.extend(
        replace(snapshot, source_texts={**snapshot.source_texts, key: text})
        for text in (None, "\n\n", "#\0")
    )
    with patch.object(ParserWorker, "_start") as parser:
        for item in invalid:
            with pytest.raises((ValueError, TypeError)):
                parse_snapshot(item)
        parser.assert_not_called()


def test_unexpected_batch_failure_and_wrong_input():
    snapshot = batch_fixture([("a.py", "pass")])
    with (
        patch(
            "src.parsing.python_ast.observe_structure",
            side_effect=RuntimeError("fault"),
        ),
        pytest.raises(RuntimeError, match="fault"),
    ):
        parse_snapshot(snapshot)
    with pytest.raises(TypeError):
        parse_snapshot(None)


def test_batch_reads_historical_git_and_extracts_evidence(tmp_path):
    def git(*args):
        env = {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "PATH": os.environ["PATH"],
        }
        if "SystemRoot" in os.environ:
            env["SystemRoot"] = os.environ["SystemRoot"]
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
                capture_output=True,
                check=True,
                timeout=10,
            )
            .stdout.decode("ascii")
            .strip()
        )

    git("init", "--template=")
    text = "if ready:\r\n\tsend(\r  'é'\n)  # audit\r\n"
    source = tmp_path / "a.py"
    source.write_bytes(text.encode())
    (tmp_path / "b.py").write_bytes(b"if")
    (tmp_path / "c.py").write_bytes(b"pass")
    (tmp_path / "notes.txt").write_bytes(b"skip")
    (tmp_path / "binary.py").write_bytes(b"a\0b")
    git("add", ".")
    git("commit", "-m", "fixture")
    revision = CommitRef(repo_id="fixture", commit=git("rev-parse", "HEAD"))
    source.write_bytes(b"new_commit()")
    git("commit", "-am", "later")
    source.write_bytes(b"dirty()")
    snapshot = ingest_snapshot(
        tmp_path,
        revision,
        IngestionPolicy(skip_unsupported=True),
        allowed_root=tmp_path,
    )
    result = parse_snapshot(snapshot)
    first, bad, last = result.files
    assert isinstance(bad.reason, SyntaxDiagnostic)
    assert last.parsed.source_file.path == "c.py"
    assert result.revision == revision
    assert result.discovery_skips == snapshot.discovery_skips and result.discovery_skips
    assert result.content_skips == snapshot.content_skips and result.content_skips
    evidence = extract_source_evidence(first, 0, snapshot)
    assert evidence.source_file.revision == revision
    assert evidence.fragment == "send(\r  'é'\n)"
    assert evidence.whole_lines == "\tsend(\r  'é'\n)  # audit\r\n"
