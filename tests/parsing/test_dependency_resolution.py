import ast
import os
import subprocess
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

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
from src.parsing.call_resolution import resolve_calls
from src.parsing.calls import extract_snapshot_calls
from src.parsing.dependency_resolution import (
    DependencyCategory,
    DependencyTarget,
    consolidate_dependency_resolutions,
)
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.graph import Resolution
from src.schemas.repository import CommitRef, SourceFile, read_source_span


def snapshot(entries, *, discovery=(), content=()):
    revision = CommitRef(repo_id="dependencies", commit="a" * 40)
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
        discovery,
        content,
        IngestionStats(
            len(files) + len(discovery) + len(content),
            len(files),
            len(discovery),
            len(content),
            sum(map(len, texts.values())),
        ),
    )


def inputs(source):
    parsed = parse_snapshot(source)
    calls = extract_snapshot_calls(parsed)
    symbols = extract_snapshot_symbols(parsed)
    imports = extract_snapshot_imports(parsed)
    index = build_module_index(imports, symbols)
    imported = resolve_imports(imports, index)
    called = resolve_calls(parsed, calls, symbols, imports, index)
    return parsed, calls, symbols, imports, index, imported, called


def analyze(entries):
    args = inputs(snapshot(entries))
    return args, consolidate_dependency_resolutions(*args)


@pytest.mark.parametrize("entries", [[], [("empty.py", "")], [("value.py", "x = 1")]])
def test_empty_and_zero_dependency_snapshots(entries):
    _, result = analyze(entries)
    assert result.dependencies == ()
    assert result.statistics.total_dependency_occurrences == 0
    assert len(result.successful_files) == len(entries)


def test_import_only_module_and_symbol_targets():
    _, result = analyze(
        [
            ("app.py", "import payment\nfrom payment import charge"),
            ("payment.py", "def charge(): pass"),
        ]
    )
    module, member = result.dependencies
    assert module.category is member.category is DependencyCategory.IMPORT
    assert module.selected.module.module_name == "payment"
    assert module.selected.symbol_id is None
    assert member.selected.symbol_id and member.selected.module is None
    assert result.statistics.total_import_occurrences == 2
    assert result.statistics.resolved == 2


def test_call_only_repetition_nesting_and_identity():
    args, result = analyze([("app.py", "def f(): pass\nf(f()); f()\nf()")])
    assert result.statistics.total_call_occurrences == 4
    assert result.statistics.resolved == 4
    assert len({r.occurrence_identity for r in result.dependencies}) == 4
    assert len({r.selected for r in result.dependencies}) == 1
    assert [r.resolution for r in result.dependencies] == list(args[-1])


def test_mixed_inventory_stats_order_and_provenance():
    args, result = analyze(
        [
            ("z.py", "unknown()"),
            (
                "app.py",
                "from payment import charge as pay\nimport missing\npay(); unknown()",
            ),
            ("payment.py", "def charge(): pass"),
        ]
    )
    stats = result.statistics
    assert (
        stats.total_import_occurrences,
        stats.total_call_occurrences,
        stats.total_dependency_occurrences,
    ) == (2, 3, 5)
    assert (stats.resolved, stats.uncertain, stats.unresolved) == (2, 0, 3)
    assert (stats.imports.resolved, stats.imports.unresolved) == (1, 1)
    assert (stats.calls.resolved, stats.calls.unresolved) == (1, 2)
    assert [r.source_file.path for r in result.dependencies] == ["app.py"] * 4 + [
        "z.py"
    ]
    assert (
        result.dependencies[0].occurrence_identity
        != result.dependencies[2].occurrence_identity
    )
    assert result.dependencies[0].resolution is args[-2][0]
    assert result.dependencies[2].resolution is args[-1][0]
    assert (
        result.dependencies[2].resolution.bindings[0].import_resolution == args[-2][0]
    )
    assert result.dependencies[2].location == args[-1][0].occurrence.location
    assert result.dependencies[1].resolution.module.reason == args[-2][1].module.reason


def test_uncertain_module_and_symbol_candidates_remain_uncertain():
    _, result = analyze(
        [
            ("app.py", "import payment\nif cond:\n def f(): pass\nf()"),
            ("payment.py", ""),
            ("payment/__init__.py", ""),
        ]
    )
    imported, called = result.dependencies
    assert imported.state is called.state is Resolution.UNCERTAIN
    assert len(imported.candidates) == 2
    assert all(t.module is not None for t in imported.candidates)
    assert len(called.candidates) == 1 and called.candidates[0].symbol_id
    assert result.statistics.uncertain == 2
    assert imported.selected is called.selected is None


def test_submodule_targets_wildcards_and_unknown_members():
    _, result = analyze(
        [
            (
                "app.py",
                "from pkg import child\nfrom pkg import *\nfrom pkg import missing",
            ),
            ("pkg/__init__.py", ""),
            ("pkg/child.py", ""),
        ]
    )
    submodule, wildcard, missing = result.dependencies
    assert submodule.selected.module.module_name == "pkg.child"
    assert wildcard.state is missing.state is Resolution.UNRESOLVED
    assert wildcard.resolution.module.state is Resolution.RESOLVED
    assert wildcard.resolution.member.reason.value == "wildcard_exports_unsupported"


@pytest.fixture
def paired_inputs():
    return inputs(
        snapshot(
            [
                ("app.py", "from payment import charge as pay\npay()"),
                ("payment.py", "def charge(): pass"),
            ]
        )
    )


@pytest.mark.parametrize("category", ["import", "call"])
@pytest.mark.parametrize("fault", ["duplicate", "missing", "extra"])
def test_resolution_coverage_rejects_duplicate_missing_extra(
    paired_inputs, category, fault
):
    args = list(paired_inputs)
    position = -2 if category == "import" else -1
    (record,) = args[position]
    if fault == "duplicate":
        args[position] = (record, record)
    elif fault == "missing":
        args[position] = ()
    else:
        occurrence = replace(record.occurrence, ordinal=9)
        args[position] = (record, replace(record, occurrence=occurrence))
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args)


@pytest.mark.parametrize("position", [1, 2, 3, 4])
def test_cross_revision_inventories_rejected(paired_inputs, position):
    args = list(paired_inputs)
    args[position] = replace(
        args[position], revision=CommitRef(repo_id="other", commit="b" * 40)
    )
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args)


def test_source_file_and_contradictory_inventory_rejection(paired_inputs):
    args = list(paired_inputs)
    args[1] = replace(args[1], successful_files=())
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args)
    args = list(paired_inputs)
    record = args[-1][0]
    other_file = args[2].successful_files[-1]
    occurrence = replace(
        record.occurrence,
        source_file=other_file,
        location=record.occurrence.location.model_copy(
            update={"file_id": other_file.file_id, "start_line": 1, "end_line": 1}
        ),
    )
    args[-1] = (replace(record, occurrence=occurrence),)
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args)


@pytest.mark.parametrize("state", [Resolution.RESOLVED, Resolution.UNCERTAIN])
def test_invalid_symbol_target_membership(paired_inputs, state):
    args = list(paired_inputs)
    record = args[-1][0]
    args[-1] = (
        replace(
            record,
            state=state,
            target_id="invented" if state is Resolution.RESOLVED else None,
            candidate_ids=("invented",) if state is Resolution.UNCERTAIN else (),
        ),
    )
    with pytest.raises(ValueError, match="membership"):
        consolidate_dependency_resolutions(*args)


def test_unknown_module_target_and_duplicate_candidates():
    args, _ = analyze([("app.py", "import payment"), ("payment.py", "")])
    record = args[-2][0]
    candidate = record.module.selected
    invalid = replace(candidate, path="unknown.py")
    decision = replace(record.module, selected=invalid, candidates=(invalid,))
    with pytest.raises(ValueError, match="module index"):
        consolidate_dependency_resolutions(
            *args[:-2], (replace(record, module=decision),), args[-1]
        )
    decision = replace(
        record.module,
        state=Resolution.UNCERTAIN,
        selected=None,
        candidates=(candidate, candidate),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        consolidate_dependency_resolutions(
            *args[:-2], (replace(record, module=decision),), args[-1]
        )


def test_import_member_provenance_rejection(paired_inputs):
    args = list(paired_inputs)
    record = args[-2][0]
    member = record.member.selected
    invalid = replace(member, symbol_id="invented")
    decision = replace(record.member, selected=invalid, candidates=(invalid,))
    args[-2] = (replace(record, member=decision),)
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args)


def test_binding_provenance_must_use_supplied_import_decision(paired_inputs):
    args = list(paired_inputs)
    record = args[-1][0]
    evidence = record.bindings[0]
    changed_import = replace(evidence.import_resolution, target_module="other")
    changed_binding = replace(evidence, import_resolution=changed_import)
    args[-1] = (replace(record, bindings=(changed_binding, *record.bindings[1:])),)
    with pytest.raises(ValueError, match="provenance"):
        consolidate_dependency_resolutions(*args)


def test_relative_import_pipeline_preserves_context():
    _, result = analyze(
        [
            ("pkg/__init__.py", "from .payment import charge\ncharge()"),
            ("pkg/payment.py", "def charge(): pass"),
        ]
    )
    assert result.statistics.resolved == 2
    assert result.dependencies[0].resolution.relative_contexts == ("pkg.payment",)


@pytest.mark.parametrize("fault", ["target_name", "unexpected_member", "wrong_state"])
def test_import_decision_contradictions(fault):
    args, _ = analyze([("app.py", "import broken"), ("broken.py", "if")])
    record = args[-2][0]
    if fault == "target_name":
        changed = replace(record, target_module="different")
    elif fault == "unexpected_member":
        changed = replace(record, member=record.module)
    else:
        candidate = record.module.candidates[0]
        decision = replace(record.module, state=Resolution.RESOLVED, selected=candidate)
        changed = replace(record, module=decision)
    with pytest.raises(ValueError):
        consolidate_dependency_resolutions(*args[:-2], (changed,), args[-1])


def test_uncertain_base_cannot_select_member(paired_inputs):
    args = list(paired_inputs)
    record = args[-2][0]
    module = replace(record.module, state=Resolution.UNCERTAIN, selected=None)
    args[-2] = (replace(record, module=module),)
    with pytest.raises(ValueError, match="Uncertain base"):
        consolidate_dependency_resolutions(*args)


def test_wrong_binding_scope_and_location_rejected(paired_inputs):
    args = list(paired_inputs)
    record = args[-1][0]
    evidence = record.bindings[0]
    target = args[2].symbols[record.target_id]
    evidence = replace(evidence, scope_symbol_id=target.symbol_id)
    args[-1] = (replace(record, bindings=(evidence, *record.bindings[1:])),)
    with pytest.raises(ValueError, match="scope"):
        consolidate_dependency_resolutions(*args)


def test_revalidation_rejects_mutated_duplicate_call_candidates(paired_inputs):
    args = list(paired_inputs)
    record = args[-1][0]
    changed = replace(
        record,
        state=Resolution.UNCERTAIN,
        target_id=None,
        candidate_ids=(record.target_id,),
    )
    object.__setattr__(changed, "candidate_ids", (record.target_id, record.target_id))
    args[-1] = (changed,)
    with pytest.raises(ValueError, match="distinct"):
        consolidate_dependency_resolutions(*args)


def test_candidate_must_have_binding_evidence(paired_inputs):
    args = list(paired_inputs)
    args[-1] = (replace(args[-1][0], bindings=()),)
    with pytest.raises(ValueError, match="provenance"):
        consolidate_dependency_resolutions(*args)


def test_rejections_and_both_skip_inventories_preserved():
    discovery = (SkippedEntry(b"link.py", "unsupported"),)
    content = (ContentSkip(PythonEntry("binary.py", "100644", "b" * 40), "binary"),)
    args = inputs(
        snapshot(
            [("app.py", "import broken\nunknown()"), ("broken.py", "if")],
            discovery=discovery,
            content=content,
        )
    )
    result = consolidate_dependency_resolutions(*args)
    assert result.rejected_files == args[2].rejected_files
    assert len(result.rejected_files) == 1
    assert result.discovery_skips == discovery and result.content_skips == content
    assert len(result.successful_files) == 1
    assert result.dependencies[0].state is Resolution.UNCERTAIN


def test_static_method_binding_provenance():
    _, result = analyze(
        [("app.py", "class C:\n @staticmethod\n def work(): pass\nC.work()")]
    )
    assert result.dependencies[0].state is Resolution.RESOLVED


def test_determinism_immutability_and_input_preservation(paired_inputs):
    before = tuple(
        ast.dump(e.parsed.outcome, include_attributes=True)
        for e in paired_inputs[0].files
    )
    result = consolidate_dependency_resolutions(*paired_inputs)
    assert result == consolidate_dependency_resolutions(*paired_inputs)
    shuffled = (
        *paired_inputs[:-2],
        tuple(reversed(paired_inputs[-2])),
        tuple(reversed(paired_inputs[-1])),
    )
    assert result == consolidate_dependency_resolutions(*shuffled)
    assert before == tuple(
        ast.dump(e.parsed.outcome, include_attributes=True)
        for e in paired_inputs[0].files
    )
    with pytest.raises(FrozenInstanceError):
        result.statistics.imports.resolved = 8
    with pytest.raises(FrozenInstanceError):
        result.dependencies[0].selected = None
    with (
        patch(
            "src.parsing.module_resolution.resolve_imports",
            side_effect=AssertionError("resolver rerun"),
        ),
        patch(
            "src.parsing.call_resolution.resolve_calls",
            side_effect=AssertionError("resolver rerun"),
        ),
    ):
        assert result == consolidate_dependency_resolutions(*paired_inputs)


def test_invalid_input_and_target_representation(paired_inputs):
    with pytest.raises(TypeError):
        consolidate_dependency_resolutions(paired_inputs[0], None, *paired_inputs[2:])
    with pytest.raises(TypeError):
        consolidate_dependency_resolutions(*paired_inputs[:-1], list(paired_inputs[-1]))
    with pytest.raises(ValueError):
        DependencyTarget()


def test_historical_git_dependency_pipeline(tmp_path):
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
    (tmp_path / "app.py").write_bytes(
        b"from payment import charge as pay\r\npay(); pay()\r\n"
    )
    (tmp_path / "payment.py").write_bytes(b"def charge(): pass\r\n")
    git("add", "app.py", "payment.py")
    git("commit", "-m", "pinned dependencies")
    revision = CommitRef(repo_id="history", commit=git("rev-parse", "HEAD"))
    (tmp_path / "payment.py").write_text("charge=dynamic\n", encoding="utf-8")
    source = ingest_snapshot(
        tmp_path, revision, IngestionPolicy(), allowed_root=tmp_path
    )
    result = consolidate_dependency_resolutions(*inputs(source))
    assert result.statistics.resolved == 3
    assert len({r.occurrence_identity for r in result.dependencies}) == 3
    assert all(r.source_file.revision == revision for r in result.dependencies)
    assert (
        read_source_span(
            result.dependencies[-1].location,
            revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == "pay(); pay()\r\n"
    )
