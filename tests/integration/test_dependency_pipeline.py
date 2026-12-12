"""Pinned Git-to-dependency integration, including release-blocking counterexamples."""

import ast
import os
import subprocess
from dataclasses import replace

import pytest

from src.ingestion.snapshot import IngestionPolicy, ingest_snapshot
from src.parsing.call_resolution import resolve_calls
from src.parsing.calls import extract_snapshot_calls
from src.parsing.dependency_resolution import (
    DependencyCategory,
    consolidate_dependency_resolutions,
)
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    ModuleIndexPolicy,
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import extract_source_evidence, parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.graph import Resolution
from src.schemas.repository import CommitRef, read_source_span


def git(root, *args):
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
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
        .stdout.decode()
        .strip()
    )


def write_files(root, files):
    for path, content in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content if isinstance(content, bytes) else content.encode())


def commit_fixture(root, files):
    git(root, "init", "--template=")
    write_files(root, files)
    git(root, "add", ".")
    git(root, "commit", "-m", "pinned fixture")
    return CommitRef(repo_id="integration", commit=git(root, "rev-parse", "HEAD"))


def pipeline(root, revision, *, source_roots=("",)):
    source = ingest_snapshot(
        root, revision, IngestionPolicy(skip_unsupported=True), allowed_root=root
    )
    original_files, original_texts = dict(source.files), dict(source.source_texts)
    parsed = parse_snapshot(source)
    trees = [
        ast.dump(e.parsed.outcome, include_attributes=True)
        for e in parsed.files
        if hasattr(e, "parsed")
    ]
    symbols = extract_snapshot_symbols(parsed)
    imports = extract_snapshot_imports(parsed)
    index = build_module_index(imports, symbols, ModuleIndexPolicy(source_roots))
    imported = resolve_imports(imports, index)
    calls = extract_snapshot_calls(parsed)
    called = resolve_calls(parsed, calls, symbols, imports, index)
    dependencies = consolidate_dependency_resolutions(
        parsed,
        calls,
        symbols,
        imports,
        index,
        imported,
        called,
    )
    assert original_files == source.files and original_texts == source.source_texts
    assert trees == [
        ast.dump(e.parsed.outcome, include_attributes=True)
        for e in parsed.files
        if hasattr(e, "parsed")
    ]
    return {
        "source": source,
        "parsed": parsed,
        "symbols": symbols,
        "imports": imports,
        "index": index,
        "imported": imported,
        "calls": calls,
        "called": called,
        "dependencies": dependencies,
    }


def handoff(p):
    return (
        p["parsed"],
        p["calls"],
        p["symbols"],
        p["imports"],
        p["index"],
        p["imported"],
        p["called"],
    )


APP = """from shop.payments import charge as pay
import shop.payments as payments
from shop.service import Service
def checkout():
    pay(); pay()
    payments.charge()
    Service()
    def inner(): pass
    inner()
    if ready:
        pay()
    unknown()
    def shadow(pay): pay()
    def late():
        pay()
        pay = replacement
checkout()
"""
EVIDENCE = "from shop.payments import Kelvin\né = 1; Kelvin(\r\n  'é'\r)\n"


@pytest.fixture(scope="module")
def historical(tmp_path_factory):
    root = tmp_path_factory.mktemp("dependency-history")
    files = {
        "app.py": APP,
        "evidence.py": EVIDENCE,
        "blank.py": "value = 1\n",
        "shop/__init__.py": "from .payments import charge\ncharge()\n",
        "shop/payments.py": "def charge(): pass\r\ndef Kelvin(value): pass\n",
        "shop/service.py": "class Service:\n    @staticmethod\n    def process(): pass\n",
        "broken.py": "if",
        "binary.py": b"x\0y",
        "notes.txt": "excluded",
    }
    revision_a = commit_fixture(root, files)
    write_files(
        root,
        {
            "app.py": APP.replace("charge", "refund").replace(
                "unknown()", "revision_b_only()"
            ),
            "shop/payments.py": "def refund(): pass\ndef Kelvin(value): pass\n",
        },
    )
    git(root, "add", "app.py", "shop/payments.py")
    git(root, "commit", "-m", "revision B changed bindings")
    revision_b = CommitRef(repo_id="integration", commit=git(root, "rev-parse", "HEAD"))
    write_files(
        root,
        {"app.py": "dirty_only()\n", "shop/payments.py": "def dirty_only(): pass\n"},
    )
    return root, revision_a, revision_b, files


def test_real_package_pipeline_has_independent_expected_inventory(historical):
    root, revision, _, _files = historical
    p = pipeline(root, revision)
    symbols = p["symbols"].symbols
    assert sorted(s.qualified_name for s in symbols.values()) == [
        "Kelvin",
        "Service",
        "Service.process",
        "charge",
        "checkout",
        "checkout.inner",
        "checkout.late",
        "checkout.shadow",
    ]
    assert {
        (
            p["source"].files[s.location.file_id].path,
            s.qualified_name,
            s.location.start_line,
            s.location.end_line,
        )
        for s in symbols.values()
    } == {
        ("app.py", "checkout", 4, 16),
        ("app.py", "checkout.inner", 8, 8),
        ("app.py", "checkout.shadow", 13, 13),
        ("app.py", "checkout.late", 14, 16),
        ("shop/payments.py", "charge", 1, 1),
        ("shop/payments.py", "Kelvin", 2, 2),
        ("shop/service.py", "Service", 1, 3),
        ("shop/service.py", "Service.process", 3, 3),
    }
    assert [f.path for f in p["dependencies"].successful_files] == [
        "app.py",
        "blank.py",
        "evidence.py",
        "shop/__init__.py",
        "shop/payments.py",
        "shop/service.py",
    ]
    assert [r.source_file.path for r in p["dependencies"].rejected_files] == [
        "broken.py"
    ]
    assert len(p["dependencies"].content_skips) == 1
    assert any(s.path_bytes == b"notes.txt" for s in p["dependencies"].discovery_skips)
    assert len(p["imports"].occurrences) == len(p["imported"]) == 5
    assert len(p["calls"].occurrences) == len(p["called"]) == 12
    stats = p["dependencies"].statistics
    assert (
        stats.total_import_occurrences,
        stats.total_call_occurrences,
        stats.total_dependency_occurrences,
        stats.resolved,
        stats.uncertain,
        stats.unresolved,
    ) == (5, 12, 17, 14, 0, 3)
    calls = [r for r in p["called"] if r.occurrence.source_file.path == "app.py"]
    assert [
        symbols[r.target_id].qualified_name if r.target_id else None for r in calls
    ] == [
        "charge",
        "charge",
        "charge",
        "Service",
        "checkout.inner",
        "charge",
        None,
        None,
        None,
        "checkout",
    ]
    assert len({r.occurrence_identity for r in p["dependencies"].dependencies}) == 17
    for record in p["dependencies"].dependencies:
        for target in (
            *record.candidates,
            *((record.selected,) if record.selected else ()),
        ):
            if target.symbol_id:
                assert target.symbol_id in symbols
            else:
                assert target.module in p["index"].candidates[target.module.module_name]


def test_historical_revisions_dirty_tree_and_source_evidence(historical):
    root, a, b, files = historical
    pa, pb = pipeline(root, a), pipeline(root, b)
    assert a != b
    assert pa["source"].source_texts[a.file_id_for("app.py")] == APP
    assert "revision_b_only" in pb["source"].source_texts[b.file_id_for("app.py")]
    assert "dirty_only" not in repr(pa["symbols"]) + repr(pb["symbols"])
    assert "charge" in [s.qualified_name for s in pa["symbols"].symbols.values()]
    assert "refund" in [s.qualified_name for s in pb["symbols"].symbols.values()]
    assert set(pa["source"].files).isdisjoint(pb["source"].files)
    assert set(pa["symbols"].symbols).isdisjoint(pb["symbols"].symbols)
    for p, revision in ((pa, a), (pb, b)):
        assert p["dependencies"].revision == revision
        assert all(f.revision == revision for f in p["source"].files.values())
    call = next(
        c for c in pa["calls"].occurrences if c.source_file.path == "evidence.py"
    )
    assert call.target_parts == ("Kelvin",)
    assert (
        call.location.start_line,
        call.location.end_line,
        call.start_column,
        call.end_column,
    ) == (2, 4, 8, 1)
    assert (
        read_source_span(
            call.location,
            a,
            files=pa["source"].files,
            source_texts=pa["source"].source_texts,
        )
        == "é = 1; Kelvin(\r\n  'é'\r)\n"
    )
    entry = next(
        e
        for e in pa["parsed"].files
        if hasattr(e, "parsed") and e.parsed.source_file.path == "evidence.py"
    )
    index = next(i for i, o in enumerate(entry.outcome) if o.kind == "Call")
    evidence = extract_source_evidence(entry, index, pa["source"])
    assert evidence.fragment == "Kelvin(\r\n  'é'\r)"
    assert files["evidence.py"] == EVIDENCE


def test_deterministic_complete_s5_handoff(historical):
    root, a, _, _ = historical
    first, second = pipeline(root, a), pipeline(root, a)
    for key in (
        "source",
        "symbols",
        "imports",
        "index",
        "imported",
        "calls",
        "called",
        "dependencies",
    ):
        assert first[key] == second[key]
    deps = first["dependencies"].dependencies
    assert sum(r.category is DependencyCategory.IMPORT for r in deps) == 5
    assert sum(r.category is DependencyCategory.CALL for r in deps) == 12
    assert {
        r.resolution.occurrence for r in deps if r.category is DependencyCategory.CALL
    } == set(first["calls"].occurrences)
    call = next(
        r
        for r in deps
        if r.category is DependencyCategory.CALL and r.resolution.occurrence.body_owner
    )
    assert call.resolution.occurrence.body_owner.symbol_id in first["symbols"].symbols
    assert call.resolution.bindings
    imported = next(r for r in deps if r.category is DependencyCategory.IMPORT)
    assert imported.resolution.occurrence.alias == "pay"
    assert imported.selected.symbol_id


@pytest.mark.parametrize(
    "text,states,names",
    [
        ("def f(): pass\nf()", [Resolution.RESOLVED], ["f"]),
        ("def f(): pass\ndef g(): f()", [Resolution.RESOLVED], ["f"]),
        (
            "def outer():\n def inner(): pass\n inner()",
            [Resolution.RESOLVED],
            ["outer.inner"],
        ),
        ("class C: pass\nC()", [Resolution.RESOLVED], ["C"]),
        ("def f(): pass\ndef g(f): f()", [Resolution.UNRESOLVED], [None]),
        ("def f(): pass\ndef g():\n f()\n f=value", [Resolution.UNRESOLVED], [None]),
        ("def f(): pass\nf=value\nf()", [Resolution.UNCERTAIN], [None]),
        ("if condition:\n def f(): pass\nf()", [Resolution.UNCERTAIN], [None]),
        ("def f(): pass\ndef f(): pass\nf()", [Resolution.UNCERTAIN], [None]),
        ("def f(): pass\nfrom external import *\nf()", [Resolution.UNCERTAIN], [None]),
        ("def g(self): self.process()", [Resolution.UNRESOLVED], [None]),
        ("factory()()", [Resolution.UNRESOLVED, Resolution.UNRESOLVED], [None, None]),
        (
            "print('value'); external()",
            [Resolution.UNRESOLVED, Resolution.UNRESOLVED],
            [None, None],
        ),
        (
            "def f(): pass\nfn=lambda:f()\nxs=[f() for x in values]",
            [Resolution.UNRESOLVED, Resolution.UNRESOLVED],
            [None, None],
        ),
    ],
)
def test_resolution_subset_from_real_git(tmp_path, text, states, names):
    revision = commit_fixture(tmp_path, {"app.py": text})
    p = pipeline(tmp_path, revision)
    assert [r.state for r in p["called"]] == states
    assert [
        p["symbols"].symbols[r.target_id].qualified_name if r.target_id else None
        for r in p["called"]
    ] == names
    for r in p["called"]:
        if r.state is Resolution.UNCERTAIN:
            assert r.candidate_ids and all(
                p["symbols"].symbols[t].qualified_name == "f" for t in r.candidate_ids
            )


def test_ambiguous_module_candidates(tmp_path):
    revision = commit_fixture(
        tmp_path,
        {"app.py": "import payment", "payment.py": "", "payment/__init__.py": ""},
    )
    p = pipeline(tmp_path, revision)
    (dependency,) = p["dependencies"].dependencies
    assert dependency.state is Resolution.UNCERTAIN
    assert [t.module.path for t in dependency.candidates] == [
        "payment.py",
        "payment/__init__.py",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "def target(): pass\ndef caller(): target()\ntarget=replacement\ncaller()",
        "def target(): pass\ntarget=replacement\ndef caller(): target()\ncaller()",
    ],
)
def test_known_global_rebinding_remains_uncertain(tmp_path, text):
    revision = commit_fixture(tmp_path, {"app.py": text})
    p = pipeline(tmp_path, revision)
    target_call = next(
        r for r in p["called"] if r.occurrence.target_parts == ("target",)
    )
    assert target_call.state is Resolution.UNCERTAIN
    assert [
        p["symbols"].symbols[t].qualified_name for t in target_call.candidate_ids
    ] == ["target"]


def test_module_initialization_call_must_not_select_uninitialized_global(tmp_path):
    # Static counterexample only. The analyzed source is never executed.
    revision = commit_fixture(
        tmp_path,
        {"app.py": "def caller():\n    target()\ncaller()\ndef target(): pass\n"},
    )
    p = pipeline(tmp_path, revision)
    target_call = next(
        r for r in p["called"] if r.occurrence.target_parts == ("target",)
    )
    assert target_call.state is not Resolution.RESOLVED, (
        "caller() is invoked before the module establishes target; stable-module initialization assumption does not hold"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "symbols_revision",
        "calls_revision",
        "imports_revision",
        "missing",
        "duplicate",
        "extra",
        "selected",
        "candidate",
        "files",
    ],
)
def test_negative_historical_handoffs(historical, fault):
    root, a, b, _ = historical
    p = pipeline(root, a)
    args = list(handoff(p))
    if fault in ("symbols_revision", "calls_revision", "imports_revision"):
        position = {"symbols_revision": 2, "calls_revision": 1, "imports_revision": 3}[
            fault
        ]
        args[position] = replace(args[position], revision=b)
    elif fault == "missing":
        args[-1] = args[-1][1:]
    elif fault == "duplicate":
        args[-1] = (*args[-1], args[-1][0])
    elif fault == "extra":
        record = args[-1][0]
        args[-1] = (
            *args[-1],
            replace(record, occurrence=replace(record.occurrence, ordinal=999)),
        )
    elif fault in ("selected", "candidate"):
        record = args[-1][0]
        changed = replace(
            record,
            state=Resolution.RESOLVED if fault == "selected" else Resolution.UNCERTAIN,
            target_id="invalid" if fault == "selected" else None,
            candidate_ids=("invalid",) if fault == "candidate" else (),
        )
        args[-1] = (changed, *args[-1][1:])
    else:
        args[1] = replace(args[1], successful_files=())
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args)


def test_excluded_only_git_repository(tmp_path):
    revision = commit_fixture(tmp_path, {"notes.txt": "excluded"})
    p = pipeline(tmp_path, revision)
    assert p["dependencies"].dependencies == ()
    assert p["dependencies"].successful_files == ()
    assert p["dependencies"].statistics.total_dependency_occurrences == 0
    assert p["dependencies"].discovery_skips


@pytest.mark.parametrize(
    "text,state",
    [
        ("def caller(): target()\ndef target(): pass\ncaller()", Resolution.RESOLVED),
        (
            "def caller(): target()\ncaller()\ndef target(): pass\ncaller()",
            Resolution.UNCERTAIN,
        ),
        (
            "def first(): caller()\ndef caller(): target()\nfirst()\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): pay()\ncaller()\nfrom payment import target as pay",
            Resolution.UNCERTAIN,
        ),
    ],
)
def test_initialization_state_survives_consolidation(tmp_path, text, state):
    revision = commit_fixture(
        tmp_path, {"app.py": text, "payment.py": "def target(): pass"}
    )
    p = pipeline(tmp_path, revision)
    result = next(
        r for r in p["called"] if r.occurrence.target_parts in (("target",), ("pay",))
    )
    assert result.state is state
    consolidated = next(
        r
        for r in p["dependencies"].dependencies
        if r.category is DependencyCategory.CALL
        and r.resolution.occurrence == result.occurrence
    )
    assert consolidated.state is state
    assert consolidated.resolution is result
    if state is Resolution.UNCERTAIN:
        assert consolidated.selected is None
        assert [t.symbol_id for t in consolidated.candidates] == list(
            result.candidate_ids
        )


def test_p1_a_conditional_export_candidates_survive_pinned_pipeline(tmp_path):
    revision = commit_fixture(
        tmp_path,
        {
            "app.py": "from payments import charge\ncharge()",
            "payments.py": "if condition:\n def charge(): pass\nelse:\n def charge(): pass",
        },
    )
    p = pipeline(tmp_path, revision)
    expected = {
        s.symbol_id
        for s in p["symbols"].symbols.values()
        if s.qualified_name == "charge"
    }
    assert len(expected) == 2
    assert p["dependencies"].statistics.uncertain == 2
    for record in p["dependencies"].dependencies:
        assert record.state is Resolution.UNCERTAIN and record.selected is None
        assert {target.symbol_id for target in record.candidates} == expected
        assert record.source_file.revision == revision


@pytest.mark.parametrize("module_alias", [False, True])
def test_p1_b_obsolete_export_removed_through_pinned_pipeline(tmp_path, module_alias):
    text = (
        "import payments as p\np.charge()"
        if module_alias
        else "from payments import charge\ncharge()"
    )
    revision = commit_fixture(
        tmp_path, {"app.py": text, "payments.py": "def charge(): pass\ncharge=0"}
    )
    p = pipeline(tmp_path, revision)
    (called,) = p["called"]
    assert called.state is Resolution.UNRESOLVED
    assert called.target_id is None and called.candidate_ids == ()
    stats = p["dependencies"].statistics
    assert stats.total_dependency_occurrences == 2
    assert (stats.resolved, stats.unresolved) == ((1, 1) if module_alias else (0, 2))
    assert p["dependencies"].revision == revision


def test_p1_c_multi_root_missing_relative_import_preserves_pipeline(tmp_path):
    revision = commit_fixture(
        tmp_path,
        {
            "src/__init__.py": "",
            "src/pkg/__init__.py": "",
            "src/pkg/app.py": "from .missing import member",
        },
    )
    p = pipeline(tmp_path, revision, source_roots=("", "src"))
    (dependency,) = p["dependencies"].dependencies
    assert dependency.state is Resolution.UNRESOLVED
    assert dependency.selected is None and dependency.candidates == ()
    assert dependency.resolution.module.reason.value == "relative_context_ambiguous"
    assert p["dependencies"].statistics.total_dependency_occurrences == 1
    assert p["dependencies"].statistics.unresolved == 1


def test_p1_d_distinct_unicode_git_tree_paths_and_dirty_isolation(tmp_path):
    # Build blobs/tree directly: independent of Windows filename equivalence.
    git(tmp_path, "init", "--template=")

    def object_command(*args, data):
        env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                *args,
            ],
            cwd=tmp_path,
            env=env,
            input=data,
            check=True,
            capture_output=True,
            timeout=10,
        ).stdout.strip()

    files = {
        "app.py": "from \u212aelvin import run as invoke\ninvoke()",
        "Kelvin.py": "def run(): pass",
        "\u212aelvin.py": "def different(): pass",
    }
    tree_entries = []
    for path, text in sorted(files.items()):
        blob = object_command("hash-object", "-w", "--stdin", data=text.encode())
        tree_entries.append(b"100644 blob " + blob + b"\t" + path.encode() + b"\0")
    tree = object_command("mktree", "-z", data=b"".join(tree_entries))
    commit = object_command(
        "commit-tree", tree.decode(), data=b"unicode fixture\n"
    ).decode()
    revision = CommitRef(repo_id="integration", commit=commit)
    (tmp_path / "app.py").write_text("dirty unrelated()", encoding="utf-8")
    p = pipeline(tmp_path, revision)
    paths = {f.path for f in p["source"].files.values()}
    assert paths == set(files)
    assert revision.file_id_for("Kelvin.py") != revision.file_id_for("\u212aelvin.py")
    assert len(p["called"]) == 1
    assert p["dependencies"].statistics.resolved == 2
    for record in p["dependencies"].dependencies:
        assert record.state is Resolution.RESOLVED
        symbol = p["symbols"].symbols[record.selected.symbol_id]
        assert symbol.qualified_name == "run"
        assert symbol.location.file_id == revision.file_id_for("Kelvin.py")
        assert record.source_file.revision == revision
    assert p["source"].source_texts[revision.file_id_for("app.py")] == files["app.py"]
    repeated = pipeline(tmp_path, revision)
    assert p["dependencies"] == repeated["dependencies"]
    assert p["index"] == repeated["index"]
    with pytest.raises(ValueError, match="inventor|revision|AST"):
        consolidate_dependency_resolutions(
            p["parsed"],
            p["calls"],
            replace(
                p["symbols"], revision=CommitRef(repo_id="integration", commit="f" * 40)
            ),
            p["imports"],
            p["index"],
            p["imported"],
            p["called"],
        )


@pytest.mark.parametrize(
    "hook",
    [
        "def __getattr__(name): return unknown",
        "if flag:\n def __getattr__(name): return unknown",
    ],
)
def test_p1_e_dynamic_package_candidates_survive_pinned_consolidation(tmp_path, hook):
    revision = commit_fixture(
        tmp_path,
        {
            "app.py": "from pkg import child\nchild.run()",
            "pkg/__init__.py": hook,
            "pkg/child.py": "def run(): pass",
        },
    )
    p = pipeline(tmp_path, revision)
    records = p["dependencies"].dependencies
    imported = next(r for r in records if r.category is DependencyCategory.IMPORT)
    assert imported.state is Resolution.UNCERTAIN and imported.selected is None
    assert len(imported.candidates) == 1
    assert imported.candidates[0].module.path == "pkg/child.py"
    assert imported.candidates[0].module.source_file.file_id == revision.file_id_for(
        "pkg/child.py"
    )
    called = next(r for r in records if r.category is DependencyCategory.CALL)
    assert called.state is Resolution.UNRESOLVED and called.selected is None
    stats = p["dependencies"].statistics
    assert (stats.resolved, stats.uncertain, stats.unresolved) == (0, 1, 1)
    assert stats.total_dependency_occurrences == 2
    assert all(r.source_file.revision == revision for r in records)


@pytest.mark.parametrize("late", [False, True])
def test_p1_f_implicit_callbacks_preserve_source_occurrence_inventory(tmp_path, late):
    declaration = "def target(): pass\n"
    text = "def callback(self): target()\nclass Manager:\n __enter__=callback\nmanager=Manager()\n"
    text += (
        (declaration if late else "")
        + "with manager: pass\n"
        + ("" if late else declaration)
    )
    revision = commit_fixture(tmp_path, {"app.py": text})
    (tmp_path / "app.py").write_text("dirty", encoding="utf-8")
    p = pipeline(tmp_path, revision)
    assert len(p["called"]) == 2  # target() and Manager(), no implicit call records.
    target = next(
        r
        for r in p["dependencies"].dependencies
        if r.resolution.occurrence.target_parts == ("target",)
    )
    assert target.state is (Resolution.RESOLVED if late else Resolution.UNCERTAIN)
    ids = (
        [target.selected.symbol_id]
        if late
        else [c.symbol_id for c in target.candidates]
    )
    assert [p["symbols"].symbols[t].qualified_name for t in ids] == ["target"]
    assert target.source_file.revision == revision
    assert target.location.file_id == revision.file_id_for("app.py")
    stats = p["dependencies"].statistics
    assert stats.total_dependency_occurrences == 2
    assert (stats.resolved, stats.uncertain, stats.unresolved) == (
        (2, 0, 0) if late else (1, 1, 0)
    )
    assert p["source"].source_texts[revision.file_id_for("app.py")] == text
