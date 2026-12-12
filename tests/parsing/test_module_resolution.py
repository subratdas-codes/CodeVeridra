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
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    MemberTargetKind,
    ModuleIndexPolicy,
    ModuleKind,
    ResolutionReason,
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.graph import Resolution
from src.schemas.repository import CommitRef, SourceFile, read_source_span


def _line_count(text):
    lines = text.count("\r") + text.count("\n") - text.count("\r\n")
    return lines + bool(text and not text.endswith(("\r", "\n")))


def _snapshot(entries, *, skips=(), content_skips=(), revision=None):
    revision = revision or CommitRef(repo_id="resolution", commit="a" * 40)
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
        skips,
        content_skips,
        IngestionStats(
            len(files) + len(skips) + len(content_skips),
            len(files),
            len(skips),
            len(content_skips),
            sum(map(len, texts.values())),
        ),
    )


def _analyze(entries, *, roots=("",), skips=(), content_skips=(), revision=None):
    source = _snapshot(
        entries,
        skips=skips,
        content_skips=content_skips,
        revision=revision,
    )
    parsed = parse_snapshot(source)
    imports = extract_snapshot_imports(parsed)
    symbols = extract_snapshot_symbols(parsed)
    index = build_module_index(imports, symbols, ModuleIndexPolicy(roots))
    return source, imports, symbols, index, resolve_imports(imports, index)


def _decision_for(results, statement, module):
    return next(
        item
        for item in results
        if item.occurrence.statement_kind.value == statement
        and item.occurrence.module == module
    )


def test_root_and_src_layout_module_package_indexing():
    _, _, _, index, results = _analyze(
        [
            ("app.py", "import payment\nimport services.order\n"),
            ("payment.py", "def process_payment(): pass\n"),
            ("services/__init__.py", ""),
            ("services/order.py", ""),
        ]
    )
    assert index.candidates["payment"][0].kind is ModuleKind.MODULE
    assert index.candidates["services"][0].kind is ModuleKind.PACKAGE
    assert index.candidates["services.order"][0].path == "services/order.py"
    assert [item.module.state for item in results] == [
        Resolution.RESOLVED,
        Resolution.RESOLVED,
    ]

    _, _, _, src_index, _ = _analyze(
        [("src/app.py", "import payment\n"), ("src/payment.py", "")],
        roots=("src",),
    )
    assert set(src_index.candidates) == {"app", "payment"}
    assert src_index.candidates["payment"][0].path == "src/payment.py"


def test_from_import_member_and_submodule_are_separate_resolutions():
    _, imports, _, _, results = _analyze(
        [
            (
                "app.py",
                "from payment import process_payment\nfrom services import order\n",
            ),
            ("payment.py", "def process_payment(): pass\n"),
            ("services/__init__.py", ""),
            ("services/order.py", ""),
        ]
    )
    function = results[0]
    submodule = results[1]
    assert function.module.state is Resolution.RESOLVED
    assert function.member.state is Resolution.RESOLVED
    assert function.member.selected.kind is MemberTargetKind.SYMBOL
    assert function.member.selected.symbol_id
    assert submodule.module.state is Resolution.RESOLVED
    assert submodule.member.state is Resolution.RESOLVED
    assert submodule.member.selected.kind is MemberTargetKind.MODULE
    assert submodule.member.selected.module_name == "services.order"
    assert [item.occurrence for item in results] == list(imports.occurrences)


def test_unknown_member_and_wildcard_do_not_claim_exports():
    _, _, _, _, results = _analyze(
        [
            ("app.py", "from package import missing\nfrom package import *\n"),
            ("package/__init__.py", ""),
        ]
    )
    unknown, wildcard = results
    assert unknown.module.state is Resolution.RESOLVED
    assert unknown.member.state is Resolution.UNRESOLVED
    assert unknown.member.reason is ResolutionReason.UNKNOWN_IMPORTED_MEMBER
    assert wildcard.module.state is Resolution.RESOLVED
    assert wildcard.member.state is Resolution.UNRESOLVED
    assert wildcard.member.reason is ResolutionReason.WILDCARD_EXPORTS_UNSUPPORTED


def test_absolute_missing_module_is_not_asserted_external():
    _, _, _, _, (result,) = _analyze([("app.py", "import an_unindexed_package\n")])
    assert result.module.state is Resolution.UNRESOLVED
    assert result.module.reason is ResolutionReason.MISSING_REPOSITORY_MODULE
    assert result.module.external_possible is True
    assert not result.module.candidates


def test_multiple_roots_and_package_module_collisions_are_uncertain():
    _, _, _, _index, (result,) = _analyze(
        [
            ("app.py", "import payment\n"),
            ("one/payment/__init__.py", ""),
            ("two/payment/__init__.py", ""),
        ],
        roots=("two", "one"),
    )
    assert result.module.state is Resolution.UNCERTAIN
    assert result.module.reason is ResolutionReason.AMBIGUOUS_LOCAL_CANDIDATES
    assert [candidate.source_root for candidate in result.module.candidates] == [
        "one",
        "two",
    ]

    _, _, _, collision_index, (collision,) = _analyze(
        [
            ("app.py", "import payment\n"),
            ("payment.py", ""),
            ("payment/__init__.py", ""),
        ]
    )
    assert len(collision_index.candidates["payment"]) == 2
    assert collision.module.state is Resolution.UNCERTAIN
    assert collision.module.reason is ResolutionReason.MODULE_PACKAGE_COLLISION


def test_namespace_packages_are_indexed_but_never_selected():
    _, _, _, index, results = _analyze(
        [
            ("app.py", "import implicit\nimport implicit.child\n"),
            ("implicit/child.py", ""),
        ]
    )
    assert index.candidates["implicit"][0].kind is ModuleKind.NAMESPACE_PACKAGE
    assert results[0].module.state is Resolution.UNCERTAIN
    assert results[0].module.reason is ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED
    assert results[1].module.state is Resolution.UNCERTAIN
    assert results[1].module.reason is ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED


def test_rejected_and_skipped_modules_remain_distinct_candidates():
    skipped = (ContentSkip(PythonEntry("hidden.py", "100644", "b" * 40), "binary"),)
    discovery = (SkippedEntry(b"other.py", "unsupported"),)
    _, _, _, index, results = _analyze(
        [
            ("app.py", "import broken\nimport hidden\nimport other\n"),
            ("broken.py", "if"),
        ],
        skips=discovery,
        content_skips=skipped,
    )
    assert index.inventory_complete is False
    assert results[0].module.state is Resolution.UNCERTAIN
    assert results[0].module.reason is ResolutionReason.REJECTED_SOURCE
    assert results[1].module.state is Resolution.UNCERTAIN
    assert results[1].module.reason is ResolutionReason.SKIPPED_SOURCE
    assert results[2].module.state is Resolution.UNCERTAIN
    assert results[2].module.reason is ResolutionReason.SKIPPED_SOURCE


def test_incomplete_inventory_weakens_missing_module_confidence():
    _, _, _, index, (result,) = _analyze(
        [("app.py", "import not_here\n"), ("rejected.py", "if")]
    )
    assert not index.inventory_complete
    assert result.module.state is Resolution.UNRESOLVED
    assert result.module.reason is ResolutionReason.INCOMPLETE_INVENTORY
    assert result.module.external_possible


def test_relative_imports_use_package_context_and_detect_root_escape():
    _, _, _, _, results = _analyze(
        [
            (
                "pkg/sub/app.py",
                "from .utils import validate\nfrom ..config import settings\nfrom ...outside import x\n",
            ),
            ("pkg/__init__.py", ""),
            ("pkg/sub/__init__.py", ""),
            ("pkg/sub/utils.py", "def validate(): pass\n"),
            ("pkg/config.py", "settings = 1\n"),
        ]
    )
    assert results[0].target_module == "pkg.sub.utils"
    assert results[0].module.state is Resolution.RESOLVED
    assert results[0].member.state is Resolution.RESOLVED
    assert results[1].target_module == "pkg.config"
    assert results[1].module.state is Resolution.RESOLVED
    assert results[1].member.state is Resolution.UNRESOLVED
    assert results[2].module.state is Resolution.UNRESOLVED
    assert results[2].module.reason is ResolutionReason.RELATIVE_IMPORT_BEYOND_ROOT


def test_empty_module_relative_imports_and_member_submodule_ambiguity():
    _, _, _, _, results = _analyze(
        [
            ("pkg/sub/app.py", "from . import helpers\nfrom .. import config\n"),
            ("pkg/__init__.py", "def config(): pass\n"),
            ("pkg/sub/__init__.py", ""),
            ("pkg/sub/helpers.py", ""),
            ("pkg/config.py", ""),
        ]
    )
    assert [item.target_module for item in results] == ["pkg.sub", "pkg"]
    assert all(item.module.state is Resolution.RESOLVED for item in results)
    assert [item.member.state for item in results] == [
        Resolution.RESOLVED,
        Resolution.UNCERTAIN,
    ]
    assert results[0].member.selected.module_name == "pkg.sub.helpers"
    assert results[1].member.reason is ResolutionReason.AMBIGUOUS_IMPORTED_MEMBER


def test_relative_import_in_root_module_has_unsupported_context():
    _, _, _, _, (result,) = _analyze([("app.py", "from .utils import check\n")])
    assert result.module.state is Resolution.UNRESOLVED
    assert result.module.reason is ResolutionReason.UNSUPPORTED_PACKAGE_CONTEXT


def test_duplicate_occurrences_aliases_and_case_sensitive_names_are_preserved():
    _, imports, _, index, results = _analyze(
        [
            ("app.py", "import pkg; import pkg as alias\nimport Foo\nimport foo\n"),
            ("pkg.py", ""),
            ("Foo.py", ""),
            ("foo.py", ""),
        ]
    )
    assert len(imports.occurrences) == len(results) == 4
    assert [
        (item.occurrence.bound_name, item.occurrence.ordinal) for item in results[:2]
    ] == [
        ("pkg", 0),
        ("alias", 1),
    ]
    assert results[2].module.state is results[3].module.state is Resolution.RESOLVED
    assert results[2].module.selected.path == "Foo.py"
    assert results[3].module.selected.path == "foo.py"
    assert set(index.candidates) >= {"Foo", "foo"}


def test_unicode_module_identity_preserves_physical_lookup_spelling():
    _, _, _, index, (result,) = _analyze(
        [("app.py", "import \u212aelvin\n"), ("\u212aelvin.py", "")]
    )
    assert result.occurrence.module == "Kelvin"
    assert result.module.state is Resolution.UNRESOLVED
    assert result.module.selected is None and result.module.candidates == ()
    assert "Kelvin" not in index.candidates
    assert index.candidates["\u212aelvin"][0].path == "\u212aelvin.py"


def test_cross_revision_s3_and_s4_inputs_are_rejected():
    _, imports, symbols, _, _ = _analyze([("app.py", "import os\n")])
    other_revision = CommitRef(repo_id="other", commit=imports.revision.commit)
    with pytest.raises(ValueError, match="different revisions"):
        build_module_index(imports, replace(symbols, revision=other_revision))
    index = build_module_index(imports, symbols)
    with pytest.raises(ValueError, match="revisions differ"):
        resolve_imports(replace(imports, revision=other_revision), index)


def test_resolution_rejects_inconsistent_inventory_and_invalid_occurrence():
    _, imports, _, index, _ = _analyze([("app.py", "import pkg\n"), ("pkg.py", "")])
    other = _snapshot([("other.py", "")], revision=imports.revision)
    other_parsed = parse_snapshot(other)
    other_imports = extract_snapshot_imports(other_parsed)
    with pytest.raises(ValueError, match="inventories disagree"):
        resolve_imports(other_imports, index)

    bad = replace(imports.occurrences[0], ordinal=2)
    with pytest.raises(ValueError, match="ordinals"):
        resolve_imports(replace(imports, occurrences=(bad,)), index)


@pytest.fixture
def historical_module_snapshot(tmp_path):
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
    (root / "pkg").mkdir()
    source = root / "pkg" / "__init__.py"
    target = root / "pkg" / "utils.py"
    source.write_bytes(b"from .utils import validate\r\n")
    target.write_bytes(b"def validate():\r\n    return 1\n")
    git("add", "--", "pkg")
    git("commit", "-m", "pinned module tree")
    revision = CommitRef(repo_id="history", commit=git("rev-parse", "HEAD"))
    target.write_text("def working_tree_only(): pass\n", encoding="utf-8")
    (root / "pkg" / "extra.py").write_text("", encoding="utf-8")
    return ingest_snapshot(root, revision, IngestionPolicy(), allowed_root=root)


def test_historical_git_resolution_uses_pinned_module_and_symbol(
    historical_module_snapshot,
):
    source = historical_module_snapshot
    parsed = parse_snapshot(source)
    imports = extract_snapshot_imports(parsed)
    symbols = extract_snapshot_symbols(parsed)
    index = build_module_index(imports, symbols)
    (result,) = resolve_imports(imports, index)
    assert result.module.state is Resolution.RESOLVED
    assert result.target_module == "pkg.utils"
    assert result.member.state is Resolution.RESOLVED
    assert result.member.selected.source_file.revision == source.revision
    assert result.member.selected.path == "pkg/utils.py"
    assert (
        read_source_span(
            result.member.selected.symbol_id
            and symbols.symbols[result.member.selected.symbol_id].location,
            source.revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == "def validate():\r\n    return 1\n"
    )


def test_index_policy_validation_and_no_source_roots_is_rejected():
    for roots in ((), ("../src",), ("/absolute",), ("src/",), ("src", "src")):
        with pytest.raises((TypeError, ValueError)):
            ModuleIndexPolicy(roots)


def test_p1_a_conditional_exports_preserve_symbol_candidates():
    _, _, symbols, _, (result,) = _analyze(
        [
            ("app.py", "from payment import charge"),
            (
                "payment.py",
                "if condition:\n def charge(): pass\nelse:\n def charge(): pass",
            ),
        ]
    )
    expected = {
        s.symbol_id for s in symbols.symbols.values() if s.qualified_name == "charge"
    }
    assert len(expected) == 2
    assert result.member.state is Resolution.UNCERTAIN
    assert result.member.selected is None
    assert {c.symbol_id for c in result.member.candidates} == expected


def test_p1_b_definite_export_rebinding_is_unresolved():
    _, _, _, _, (result,) = _analyze(
        [
            ("app.py", "from payment import charge"),
            ("payment.py", "def charge(): pass\ncharge=0"),
        ]
    )
    assert result.member.state is Resolution.UNRESOLVED
    assert result.member.selected is None and result.member.candidates == ()


def test_p1_c_missing_relative_targets_multiple_roots():
    _, _, _, _, (result,) = _analyze(
        [
            ("src/__init__.py", ""),
            ("src/pkg/__init__.py", ""),
            ("src/pkg/app.py", "from .missing import f"),
        ],
        roots=("", "src"),
    )
    assert result.module.state is Resolution.UNRESOLVED
    assert result.module.reason is ResolutionReason.RELATIVE_CONTEXT_AMBIGUOUS
    assert result.module.selected is None and result.module.candidates == ()
    assert result.occurrence.level == 1


def test_p1_a_repeated_references_share_one_target_deterministically():
    source, imports, symbols, index, results = _analyze(
        [
            ("app.py", "from payment import charge\nfrom payment import charge as pay"),
            ("payment.py", "def charge(): pass"),
        ]
    )
    assert len(results) == 2
    assert all(
        r.member.state is Resolution.RESOLVED and len(r.member.candidates) == 1
        for r in results
    )
    assert results[0].member.selected.symbol_id == results[1].member.selected.symbol_id
    assert results == resolve_imports(imports, index)
    assert results[0].member.selected.source_file.revision == source.revision
    assert results[0].member.selected.symbol_id in symbols.symbols


def test_p1_c_supported_multi_root_relative_candidates_preserve_identity():
    _, _, _, _, (result,) = _analyze(
        [
            ("src/__init__.py", ""),
            ("src/pkg/__init__.py", ""),
            ("src/pkg/app.py", "from .utils import validate"),
            ("src/pkg/utils.py", "def validate(): pass"),
        ],
        roots=("", "src"),
    )
    assert result.module.state is Resolution.UNCERTAIN
    assert len(result.module.candidates) == 2
    assert result.member.state is Resolution.UNCERTAIN
    assert len(result.member.candidates) == 1


@pytest.mark.parametrize(
    "body,state",
    [
        ("def charge(): pass", Resolution.RESOLVED),
        ("async def charge(): pass", Resolution.RESOLVED),
        ("class charge: pass", Resolution.RESOLVED),
        ("def charge(): pass\ncharge=0", Resolution.UNRESOLVED),
        ("def charge(): pass\ncharge=[1]", Resolution.UNRESOLVED),
        ("def charge(): pass\ncharge=lambda: 1", Resolution.UNRESOLVED),
        ("def charge(): pass\ncharge=make_value()", Resolution.UNRESOLVED),
        ("def charge(): pass\ncharge: object", Resolution.RESOLVED),
        ("def charge(): pass\ncharge: object=0", Resolution.UNRESOLVED),
        ("def charge(): pass\ncharge+=1", Resolution.UNRESOLVED),
        ("def charge(): pass\ndel charge", Resolution.UNRESOLVED),
        ("def charge(): pass\nimport external as charge", Resolution.UNRESOLVED),
        ("def charge(): pass\nfrom external import charge", Resolution.UNRESOLVED),
        ("def charge(): pass\nif condition: charge=0", Resolution.UNCERTAIN),
        ("def charge(): pass\ndef charge(): pass", Resolution.UNCERTAIN),
        ("def charge(): pass\nfor charge in values: pass", Resolution.UNCERTAIN),
        (
            "def charge(): pass\ntry: pass\nexcept Error as charge: pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def charge(): pass\nmatch value:\n case {**charge}: pass",
            Resolution.UNCERTAIN,
        ),
        ("def charge(): pass\ndef unrelated(): charge=0", Resolution.RESOLVED),
        ("def charge(): pass\ndef unrelated(): (charge:=0)", Resolution.RESOLVED),
        ("def charge(): pass\nclass Other:\n charge=0", Resolution.RESOLVED),
        (
            "def charge(): pass\ndef mutate():\n global charge\n charge=0",
            Resolution.UNCERTAIN,
        ),
        ("def charge(): pass\nfrom external import *", Resolution.UNCERTAIN),
        ("def charge(): pass\nglobals()['charge']=0", Resolution.UNCERTAIN),
        ("def charge(): pass\n(charge:=0)", Resolution.UNRESOLVED),
        (
            "def charge(): pass\nitems=[(charge:=item) for item in values]",
            Resolution.UNCERTAIN,
        ),
    ],
)
def test_p1_b_export_binding_operations(body, state):
    source, imports, _, index, results = _analyze(
        [
            ("app.py", "from payment import charge"),
            ("payment.py", body),
        ]
    )
    result = next(
        r
        for r in results
        if r.occurrence.location.file_id == source.revision.file_id_for("app.py")
    )
    assert result.member.state is state
    if state is Resolution.UNRESOLVED:
        assert result.member.candidates == () and result.member.selected is None
    elif state is Resolution.UNCERTAIN:
        assert result.member.candidates and result.member.selected is None
    else:
        assert result.member.selected.symbol_id
    assert results == resolve_imports(imports, index)


@pytest.mark.parametrize("target", ["rejected", "namespace"])
def test_p1_b_uninspected_package_member_fallback(target):
    entries = [("app.py", "from pkg import child"), ("pkg/__init__.py", "")]
    entries.append(
        ("pkg/child.py", "if") if target == "rejected" else ("pkg/child/leaf.py", "")
    )
    _, _, _, _, (result,) = _analyze(entries)
    assert result.member.state is Resolution.UNCERTAIN
    assert result.member.reason is (
        ResolutionReason.REJECTED_SOURCE
        if target == "rejected"
        else ResolutionReason.NAMESPACE_PACKAGE_UNSUPPORTED
    )


def test_p1_b_bound_non_symbol_blocks_submodule_fallback():
    _, _, _, _, (result,) = _analyze(
        [
            ("app.py", "from pkg import child"),
            ("pkg/__init__.py", "def child(): pass\nchild=0"),
            ("pkg/child.py", ""),
        ]
    )
    assert result.member.state is Resolution.UNRESOLVED
    assert not result.member.candidates


def test_export_evidence_is_immutable_and_malformed_records_rejected():
    _, imports, symbols, _, _ = _analyze(
        [
            ("app.py", "from payment import charge"),
            ("payment.py", "def charge(): pass"),
        ]
    )
    proof = imports.export_bindings[-1]
    operation = proof.operations[0]
    invalid = replace(proof, operations=(replace(operation, symbol_id="invalid"),))
    with pytest.raises(ValueError, match="pinned symbol"):
        build_module_index(
            replace(imports, export_bindings=(*imports.export_bindings[:-1], invalid)),
            symbols,
        )
    legacy = replace(imports, export_bindings=())
    index = build_module_index(legacy, symbols)
    (result,) = resolve_imports(legacy, index)
    assert result.member.state is Resolution.UNCERTAIN
    assert result.member.reason is ResolutionReason.EXPORT_BINDING_UNVERIFIED


def test_p1_d_physical_compatibility_filename_is_not_normalized():
    _, _, _, _, (result,) = _analyze(
        [("app.py", "import \u212aelvin"), ("\u212aelvin.py", "")]
    )
    assert result.occurrence.module == "Kelvin"
    assert result.module.state is Resolution.UNRESOLVED
    assert result.module.selected is None and result.module.candidates == ()


def test_p1_e_dynamic_package_hook_must_not_select_child():
    _, _, _, _, (result,) = _analyze(
        [
            ("app.py", "from pkg import child"),
            ("pkg/__init__.py", "def __getattr__(name): return unknown"),
            ("pkg/child.py", ""),
        ]
    )
    assert result.member.state is Resolution.UNCERTAIN
    assert result.member.selected is None
    assert [c.path for c in result.member.candidates] == ["pkg/child.py"]


@pytest.mark.parametrize("spelling", ["Kelvin", "\u212aelvin"])
@pytest.mark.parametrize(
    "physical", [("Kelvin.py",), ("\u212aelvin.py",), ("Kelvin.py", "\u212aelvin.py")]
)
def test_p1_d_absolute_physical_names(spelling, physical):
    source, imports, _, index, results = _analyze(
        [("app.py", f"import {spelling} as module"), *[(p, "") for p in physical]]
    )
    (result,) = results
    assert result.occurrence.module == "Kelvin"
    assert result.occurrence.bound_name == "module"
    if "Kelvin.py" in physical:
        assert result.module.state is Resolution.RESOLVED
        assert result.module.selected.path == "Kelvin.py"
        assert (
            result.module.selected.source_file.file_id
            == source.revision.file_id_for("Kelvin.py")
        )
    else:
        assert result.module.state is Resolution.UNRESOLVED
        assert not result.module.candidates and result.module.selected is None
    if len(physical) == 2:
        assert (
            index.candidates["Kelvin"][0].source_file.file_id
            != index.candidates["\u212aelvin"][0].source_file.file_id
        )
    assert results == resolve_imports(imports, index)


@pytest.mark.parametrize("package", ["Kelvin", "\u212aelvin"])
@pytest.mark.parametrize("roots", [("",), ("", "src")])
def test_p1_d_relative_parent_is_physical_and_child_is_ast_name(package, roots):
    _, imports, _, index, results = _analyze(
        [
            (f"src/{package}/__init__.py", ""),
            ("src/__init__.py", ""),
            (
                f"src/{package}/app.py",
                "from .Kelvin import run\nfrom .\u212aelvin import run as other",
            ),
            (f"src/{package}/Kelvin.py", "def run(): pass"),
            (f"src/{package}/\u212aelvin.py", "def run(): pass"),
        ],
        roots=roots,
    )
    expected_state = Resolution.RESOLVED if roots == ("",) else Resolution.UNCERTAIN
    for result in results:
        assert result.member.state is expected_state
        assert {c.path for c in result.member.candidates} == {
            f"src/{package}/Kelvin.py"
        }
        assert all(package in c.module_name for c in result.module.candidates)
    assert results == resolve_imports(imports, index)


@pytest.mark.parametrize(
    "physical,expected",
    [("Kelvin", Resolution.RESOLVED), ("\u212aelvin", Resolution.UNRESOLVED)],
)
def test_p1_d_absolute_package_component(physical, expected):
    _, _, _, _, (result,) = _analyze(
        [
            ("app.py", "from \u212aelvin.nested import \u212aall as invoke"),
            (f"{physical}/__init__.py", ""),
            (f"{physical}/nested.py", "def \u212aall(): pass"),
        ]
    )
    assert result.module.state is expected
    if expected is Resolution.RESOLVED:
        assert result.member.state is Resolution.RESOLVED
        assert result.member.selected.path == "Kelvin/nested.py"
        assert result.member.selected.name == "Kall"
    else:
        assert result.member.state is Resolution.UNRESOLVED
        assert result.member.selected is None


@pytest.mark.parametrize(
    "hook,state",
    [
        ("", Resolution.RESOLVED),
        ("def __getattr__(name): return unknown", Resolution.UNCERTAIN),
        ("if flag:\n def __getattr__(name): return unknown", Resolution.UNCERTAIN),
        ("def __getattr__(name): return unknown\ndel __getattr__", Resolution.RESOLVED),
        (
            "def __getattr__(name): return unknown\nif flag: del __getattr__",
            Resolution.UNCERTAIN,
        ),
        ("def __getattr__(name): return unknown\n__getattr__=0", Resolution.UNCERTAIN),
        ("__getattr__=unknown", Resolution.UNCERTAIN),
        ("from external import hook as __getattr__", Resolution.UNCERTAIN),
        ("def hook(name): return unknown\n__getattr__=hook", Resolution.UNCERTAIN),
    ],
)
def test_p1_e_hook_binding_fallback(hook, state):
    source, imports, _, index, results = _analyze(
        [
            ("app.py", "from pkg import child"),
            ("pkg/__init__.py", hook),
            ("pkg/child.py", ""),
        ]
    )
    result = next(
        r
        for r in results
        if r.occurrence.location.file_id == source.revision.file_id_for("app.py")
    )
    assert result.member.state is state
    assert [c.path for c in result.member.candidates] == ["pkg/child.py"]
    assert (result.member.selected is None) == (state is Resolution.UNCERTAIN)
    assert results == resolve_imports(imports, index)


@pytest.mark.parametrize("explicit", [False, True])
def test_p1_e_hook_does_not_invent_targets_or_hide_explicit_exports(explicit):
    _, _, _, _, (result,) = _analyze(
        [
            ("app.py", "from pkg import child"),
            (
                "pkg/__init__.py",
                "def __getattr__(name): return unknown\n"
                + ("def child(): pass" if explicit else ""),
            ),
        ]
    )
    if explicit:
        assert result.member.state is Resolution.RESOLVED
        assert result.member.selected.kind is MemberTargetKind.SYMBOL
    else:
        assert result.member.state is Resolution.UNRESOLVED
        assert result.member.selected is None and result.member.candidates == ()
