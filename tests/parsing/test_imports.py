import ast
import os
import subprocess
from dataclasses import replace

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
from src.parsing.imports import (
    ImportOccurrence,
    ImportStatementKind,
    SnapshotImportResult,
    extract_file_imports,
    extract_snapshot_imports,
)
from src.parsing.python_ast import (
    NodeObservation,
    RejectedFile,
    SyntaxDiagnostic,
    parse_snapshot,
)
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    read_source_span,
)


def _line_count(text):
    lines = text.count("\r") + text.count("\n") - text.count("\r\n")
    return lines + bool(text and not text.endswith(("\r", "\n")))


def test_p1_d_normalized_import_identifiers_preserve_original_pinned_evidence():
    text = "from \u212aelvin import \u212aall as \u212aall_alias\n"
    source = _snapshot([("\u212aelvin/app.py", text)])
    parsed = parse_snapshot(source)
    result = extract_snapshot_imports(parsed)
    (occurrence,) = result.occurrences
    assert (occurrence.module, occurrence.member, occurrence.alias) == (
        "Kelvin",
        "Kall",
        "Kall_alias",
    )
    assert occurrence.location.file_id == source.revision.file_id_for(
        "\u212aelvin/app.py"
    )
    assert (
        read_source_span(
            occurrence.location,
            source.revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == text
    )


def _snapshot(entries, revision=None, discovery_skips=(), content_skips=()):
    revision = revision or CommitRef(repo_id="imports", commit="a" * 40)
    files, texts = {}, {}
    for path, text in entries:
        file = SourceFile(
            revision=revision,
            path=path,
            file_id=revision.file_id_for(path),
            line_count=_line_count(text),
        )
        files[file.file_id] = file
        texts[file.file_id] = text
    return IngestionResult(
        revision,
        files,
        texts,
        discovery_skips,
        content_skips,
        IngestionStats(
            len(files),
            len(files),
            len(discovery_skips),
            len(content_skips),
            sum(map(len, texts.values())),
        ),
    )


def test_supported_import_forms_and_binding_semantics():
    text = (
        "import os\n"
        "import os, sys\n"
        "import numpy as np\n"
        "import package.submodule\n"
        "import package.submodule as alias\n"
        "from payment import process_payment\n"
        "from package import first, second\n"
        "from package import member as alias\n"
        "from .utils import validate\n"
        "from ..config import settings\n"
        "from . import helpers\n"
        "from .. import config\n"
        "from package import *\n"
    )
    result = extract_snapshot_imports(parse_snapshot(_snapshot([("imports.py", text)])))

    assert isinstance(result, SnapshotImportResult)
    assert [item.ordinal for item in result.occurrences] == list(range(15))
    assert [
        (
            item.statement_kind,
            item.module,
            item.member,
            item.alias,
            item.level,
            item.bound_name,
            item.wildcard,
        )
        for item in result.occurrences
    ] == [
        (ImportStatementKind.IMPORT, "os", None, None, 0, "os", False),
        (ImportStatementKind.IMPORT, "os", None, None, 0, "os", False),
        (ImportStatementKind.IMPORT, "sys", None, None, 0, "sys", False),
        (ImportStatementKind.IMPORT, "numpy", None, "np", 0, "np", False),
        (
            ImportStatementKind.IMPORT,
            "package.submodule",
            None,
            None,
            0,
            "package",
            False,
        ),
        (
            ImportStatementKind.IMPORT,
            "package.submodule",
            None,
            "alias",
            0,
            "alias",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "payment",
            "process_payment",
            None,
            0,
            "process_payment",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "package",
            "first",
            None,
            0,
            "first",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "package",
            "second",
            None,
            0,
            "second",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "package",
            "member",
            "alias",
            0,
            "alias",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "utils",
            "validate",
            None,
            1,
            "validate",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "config",
            "settings",
            None,
            2,
            "settings",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            None,
            "helpers",
            None,
            1,
            "helpers",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            None,
            "config",
            None,
            2,
            "config",
            False,
        ),
        (
            ImportStatementKind.FROM_IMPORT,
            "package",
            "*",
            None,
            0,
            None,
            True,
        ),
    ]


def test_relative_from_import_allows_ast_none_module():
    location = SourceLocation(
        file_id=CommitRef(repo_id="imports", commit="a" * 40).file_id_for("m.py"),
        start_line=1,
        end_line=1,
    )
    record = ImportOccurrence(
        ordinal=0,
        statement_kind=ImportStatementKind.FROM_IMPORT,
        module=None,
        member="helpers",
        alias=None,
        level=1,
        bound_name="helpers",
        wildcard=False,
        location=location,
    )
    assert record.module is None and record.level == 1

    (entry,) = parse_snapshot(_snapshot([("m.py", "from . import helpers\n")])).files
    entry.parsed.outcome.body[0].module = None
    (extracted,) = extract_file_imports(entry)
    assert extracted.module is None and extracted.bound_name == "helpers"


def test_same_line_repetitions_and_multiline_location():
    text = "import os; import os; from package import (\n first,\n second as two,\n)\n"
    (file,) = parse_snapshot(_snapshot([("m.py", text)])).files
    imports = extract_file_imports(file)
    assert [record.ordinal for record in imports] == list(range(4))
    assert [record.location.start_line for record in imports] == [1, 1, 1, 1]
    assert [record.location.end_line for record in imports] == [1, 1, 4, 4]
    assert [record.bound_name for record in imports] == ["os", "os", "first", "two"]


def test_nested_and_conditional_imports_follow_ast_preorder():
    text = (
        "import top\n"
        "def function():\n"
        "    import local\n"
        "    class Nested:\n"
        "        if enabled:\n"
        "            from branch import chosen\n"
        "class Container:\n"
        "    import member\n"
    )
    (file,) = parse_snapshot(_snapshot([("nested.py", text)])).files
    records = extract_file_imports(file)
    assert [(record.module, record.location.start_line) for record in records] == [
        ("top", 1),
        ("local", 3),
        ("branch", 6),
        ("member", 8),
    ]


def test_empty_and_no_import_files_return_empty_tuple():
    parsed = parse_snapshot(_snapshot([("empty.py", ""), ("plain.py", "value = 1\n")]))
    assert all(extract_file_imports(entry) == () for entry in parsed.files)
    result = extract_snapshot_imports(parsed)
    assert result.occurrences == ()
    assert len(result.successful_files) == 2


def test_repeated_extraction_is_deterministic_and_immutable():
    parsed = parse_snapshot(_snapshot([("m.py", "import os, sys\n")]))
    first = extract_snapshot_imports(parsed)
    second = extract_snapshot_imports(parsed)
    assert first == second
    assert isinstance(first.occurrences, tuple)
    assert first.occurrences[0].location.file_id == first.successful_files[0].file_id


def test_snapshot_preserves_rejections_and_both_skip_inventories():
    discovery = (SkippedEntry(b"notes.txt", "extension"),)
    content = (ContentSkip(PythonEntry("binary.py", "100644", "b" * 40), "binary"),)
    source = _snapshot(
        [("good.py", "import os\n"), ("bad.py", "if")],
        discovery_skips=discovery,
        content_skips=content,
    )
    result = extract_snapshot_imports(parse_snapshot(source))
    assert [file.path for file in result.successful_files] == ["good.py"]
    assert [type(item.reason) for item in result.rejected_files] == [SyntaxDiagnostic]
    assert result.discovery_skips == discovery
    assert result.content_skips == content
    assert [item.module for item in result.occurrences] == ["os"]


def test_unsuccessful_s2_file_is_rejected():
    (rejected,) = parse_snapshot(_snapshot([("bad.py", "if")])).files
    assert isinstance(rejected, RejectedFile)
    with pytest.raises(TypeError, match="successful S2"):
        extract_file_imports(rejected)


def test_import_coordinates_must_be_complete_ordered_and_in_bounds():
    (entry,) = parse_snapshot(_snapshot([("m.py", "import os\n")])).files
    module = entry.parsed.outcome
    node = module.body[0]
    original_observation = entry.outcome[0]

    node.end_lineno = None
    updated = replace(
        entry,
        outcome=(
            NodeObservation(
                original_observation.kind,
                original_observation.lineno,
                original_observation.col_offset,
                None,
                original_observation.end_col_offset,
            ),
        ),
    )
    with pytest.raises(ValueError, match="coordinates"):
        extract_file_imports(updated)


@pytest.mark.parametrize(
    "end_line,end_column,match",
    [(1, -1, "reversed"), (2, 0, "line_count")],
)
def test_import_coordinates_reject_reversal_and_out_of_range(
    end_line, end_column, match
):
    (entry,) = parse_snapshot(_snapshot([("m.py", "import os\n")])).files
    node = entry.parsed.outcome.body[0]
    node.end_lineno = end_line
    node.end_col_offset = end_column
    observation = replace(
        entry.outcome[0], end_lineno=end_line, end_col_offset=end_column
    )
    with pytest.raises(ValueError, match=match):
        extract_file_imports(replace(entry, outcome=(observation,)))


def test_inconsistent_observation_and_invalid_source_metadata_rejected():
    (entry,) = parse_snapshot(_snapshot([("m.py", "import os\n")])).files
    wrong_observation = replace(entry.outcome[0], kind="ImportFrom")
    with pytest.raises(ValueError, match="observations disagree"):
        extract_file_imports(replace(entry, outcome=(wrong_observation,)))

    invalid_file = entry.parsed.source_file.model_copy(update={"line_count": 0})
    invalid = replace(entry, parsed=replace(entry.parsed, source_file=invalid_file))
    with pytest.raises(ValueError):
        extract_file_imports(invalid)


def test_invalid_s2_handoff_and_traversal_totals_rejected():
    (entry,) = parse_snapshot(_snapshot([("m.py", "import os\n")])).files
    missing_file = replace(entry, parsed=replace(entry.parsed, source_file=None))
    with pytest.raises(TypeError, match="metadata"):
        extract_file_imports(missing_file)

    wrong_root = replace(entry, parsed=replace(entry.parsed, outcome=ast.Expression()))
    with pytest.raises(TypeError, match="AST module"):
        extract_file_imports(wrong_root)

    for visits in (True, 0):
        with pytest.raises(ValueError, match="visit count"):
            extract_file_imports(replace(entry, visited_nodes=visits))

    with pytest.raises(ValueError, match="visit count"):
        extract_file_imports(replace(entry, visited_nodes=1))
    with pytest.raises(ValueError, match="more observed nodes"):
        extract_file_imports(replace(entry, outcome=()))

    entry.parsed.outcome.body.clear()
    with pytest.raises(ValueError, match="totals disagree"):
        extract_file_imports(entry)


@pytest.mark.parametrize(
    "form,mutation,error",
    [
        ("import os", lambda node: node.names.clear(), "no imported names"),
        (
            "import os",
            lambda node: setattr(node.names[0], "name", "x..y"),
            "module name",
        ),
        (
            "import os",
            lambda node: setattr(node.names[0], "asname", "bad-name"),
            "alias",
        ),
        (
            "import os",
            lambda node: node.names.__setitem__(0, ast.Name()),
            "AST aliases",
        ),
        (
            "from pkg import item",
            lambda node: setattr(node, "module", "x..y"),
            "from-import module",
        ),
        (
            "from pkg import item",
            lambda node: setattr(node, "level", True),
            "level or module",
        ),
        (
            "from pkg import item",
            lambda node: setattr(node.names[0], "name", "x.y"),
            "imported member",
        ),
        ("from pkg import item", lambda node: node.names.clear(), "no imported names"),
        (
            "from pkg import *",
            lambda node: setattr(node.names[0], "asname", "wild"),
            "Wildcard import",
        ),
    ],
)
def test_malformed_import_ast_fields_rejected(form, mutation, error):
    (entry,) = parse_snapshot(_snapshot([("m.py", form + "\n")])).files
    node = entry.parsed.outcome.body[0]
    mutation(node)
    with pytest.raises((TypeError, ValueError), match=error):
        extract_file_imports(entry)


def test_import_snapshot_order_is_path_then_ast_preorder():
    parsed = parse_snapshot(
        _snapshot([("z.py", "import z\n"), ("a.py", "import a, b\n")])
    )
    result = extract_snapshot_imports(parsed)
    assert [
        (item.location.file_id, item.ordinal, item.module)
        for item in result.occurrences
    ] == [
        (parsed.files[0].parsed.source_file.file_id, 0, "a"),
        (parsed.files[0].parsed.source_file.file_id, 1, "b"),
        (parsed.files[1].parsed.source_file.file_id, 0, "z"),
    ]


def test_snapshot_rejects_inconsistent_revision_and_statistics():
    parsed = parse_snapshot(_snapshot([("m.py", "import os\n")]))
    other = CommitRef(repo_id="elsewhere", commit=parsed.revision.commit)
    with pytest.raises((TypeError, ValueError)):
        extract_snapshot_imports(replace(parsed, revision=other))
    with pytest.raises(ValueError, match="statistics"):
        extract_snapshot_imports(
            replace(parsed, stats=replace(parsed.stats, successful_files=0))
        )


@pytest.fixture
def historical_import_snapshot(tmp_path):
    root = tmp_path
    env = {key: os.environ[key] for key in ("PATH", "SystemRoot") if key in os.environ}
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
    text = "from package import \u212aelvin\r\nimport \u212aelvin as alias\rfrom .utils import validate\n"
    source = root / "imports.py"
    source.write_bytes(text.encode("utf-8"))
    git("add", "--", "imports.py")
    git("commit", "-m", "pinned import fixture")
    revision = CommitRef(repo_id="import-history", commit=git("rev-parse", "HEAD"))
    source.write_text("import working_tree_only\n", encoding="utf-8")
    return ingest_snapshot(root, revision, IngestionPolicy(), allowed_root=root), text


def test_historical_git_provenance_unicode_and_mixed_newlines(
    historical_import_snapshot,
):
    snapshot, text = historical_import_snapshot
    parsed = parse_snapshot(snapshot)
    result = extract_snapshot_imports(parsed)
    assert result.revision == snapshot.revision
    assert [
        (record.module, record.member, record.bound_name)
        for record in result.occurrences
    ] == [
        ("package", "Kelvin", "Kelvin"),
        ("Kelvin", None, "alias"),
        ("utils", "validate", "validate"),
    ]
    assert [record.location.start_line for record in result.occurrences] == [1, 2, 3]
    for record in result.occurrences:
        assert (
            read_source_span(
                record.location,
                snapshot.revision,
                files=snapshot.files,
                source_texts=snapshot.source_texts,
            )
            == text.splitlines(keepends=True)[record.location.start_line - 1]
        )


def test_wildcard_and_occurrence_validation():
    location = SourceLocation(
        file_id=CommitRef(repo_id="imports", commit="a" * 40).file_id_for("m.py"),
        start_line=1,
        end_line=1,
    )
    base = {
        "ordinal": 0,
        "statement_kind": ImportStatementKind.FROM_IMPORT,
        "module": "package",
        "member": "item",
        "alias": None,
        "level": 0,
        "bound_name": "item",
        "wildcard": False,
        "location": location,
    }
    invalids = [
        ({"ordinal": True}, "ordinal"),
        ({"statement_kind": "from_import"}, "statement kind"),
        ({"level": True}, "Import level"),
        ({"wildcard": 1}, "wildcard flag"),
        ({"alias": "bad-name"}, "alias"),
        ({"location": None}, "source location"),
        ({"module": None}, "Absolute from-import"),
        ({"module": 2}, "from-import module"),
        ({"member": "bad.name"}, "imported member"),
        ({"member": 7}, "imported member"),
        ({"member": "*", "wildcard": False}, "Wildcard flag"),
        ({"member": "*", "wildcard": True, "bound_name": "package"}, "Bound name"),
        ({"member": "*", "wildcard": True, "alias": "star"}, "Wildcard import"),
    ]
    for updates, error in invalids:
        with pytest.raises((TypeError, ValueError), match=error):
            ImportOccurrence(**(base | updates))
    ordinary = base | {
        "statement_kind": ImportStatementKind.IMPORT,
        "module": "pkg.sub",
        "member": None,
        "bound_name": "pkg",
    }
    for updates, error in (
        ({"module": "pkg..sub"}, "ordinary import"),
        ({"member": "item"}, "ordinary import"),
        ({"level": 1}, "ordinary import"),
        ({"wildcard": True}, "ordinary import"),
        ({"bound_name": "sub"}, "Bound name"),
    ):
        with pytest.raises(ValueError, match=error):
            ImportOccurrence(**(ordinary | updates))
