"""Condition association uses pinned identities, never source-line guessing."""

import ast
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import pytest

from src.ingestion.snapshot import ContentSkip, PythonEntry, SkippedEntry
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import ConditionPolicy, extract_file_conditions
from src.parsing.dependency_resolution import (
    DependencyCategory,
    DependencyTarget,
    consolidate_dependency_resolutions,
)
from src.parsing.python_ast import ObservationResult
from src.schemas.graph import Resolution
from src.schemas.repository import CommitRef, read_source_span
from tests.parsing.test_dependency_resolution import inputs, snapshot


def assemble(entries, *, discovery=(), content=()):
    source = snapshot(entries, discovery=discovery, content=content)
    upstream = inputs(source)
    dependencies = consolidate_dependency_resolutions(*upstream)
    conditions = tuple(
        extract_file_conditions(entry, source)
        for entry in upstream[0].files
        if isinstance(entry, ObservationResult)
    )
    return upstream[0], source, upstream[4], dependencies, conditions


def pairs(guards):
    return [(g.condition.expression, g.condition.branch.value) for g in guards]


def by_calls(result):
    return [
        a
        for a in result.associations
        if a.dependency.category is DependencyCategory.CALL
    ]


def by_imports(result):
    return [
        a
        for a in result.associations
        if a.dependency.category is DependencyCategory.IMPORT
    ]


def test_nested_elif_calls_and_imports_keep_order_polarity_and_identities():
    args = assemble(
        [
            (
                "app.py",
                "if outer:\n if check():\n  import a, b\n  emit()\n elif alternate():\n  import c\n  other()\n else:\n  import d\n  last()",
            ),
            *[(name + ".py", "") for name in "abcd"],
        ]
    )
    result = associate_dependency_conditions(*args)
    assert [pairs(a.execution_guards) for a in by_calls(result)] == [
        [("outer", "if_true")],
        [("outer", "if_true"), ("check()", "if_true")],
        [("outer", "if_true"), ("check()", "if_false")],
        [("outer", "if_true"), ("check()", "if_false"), ("alternate()", "if_true")],
        [("outer", "if_true"), ("check()", "if_false"), ("alternate()", "if_false")],
    ]
    assert [pairs(a.execution_guards) for a in by_imports(result)] == [
        [("outer", "if_true"), ("check()", "if_true")],
        [("outer", "if_true"), ("check()", "if_true")],
        [("outer", "if_true"), ("check()", "if_false"), ("alternate()", "if_true")],
        [("outer", "if_true"), ("check()", "if_false"), ("alternate()", "if_false")],
    ]
    assert result.dependencies is args[3]
    for association, original in zip(result.associations, args[3].dependencies):
        assert association.dependency is original
        assert association.occurrence_identity == original.occurrence_identity
        assert association.source_owner_id == original.source_file.file_id


def test_same_line_calls_import_aliases_and_statements_are_not_collapsed():
    args = assemble([("app.py", "if ready: import a, b; import c; same(); same()")])
    result = associate_dependency_conditions(*args)
    assert [a.occurrence_identity[2] for a in by_imports(result)] == [0, 1, 2]
    assert [a.occurrence_identity[2] for a in by_calls(result)] == [0, 1]
    one, two, three = by_imports(result)
    assert one.context.node_ordinal == two.context.node_ordinal
    assert three.context.node_ordinal != one.context.node_ordinal
    first, second = by_calls(result)
    assert first.dependency.location == second.dependency.location
    assert first.context.start_column != second.context.start_column
    assert len({a.occurrence_identity for a in result.associations}) == 5
    assert all(
        pairs(a.execution_guards) == [("ready", "if_true")] for a in result.associations
    )


def test_condition_test_calls_have_only_preceding_guards():
    result = associate_dependency_conditions(
        *assemble([("app.py", "if a(): first()\nelif b(): second()\nelse: third()")])
    )
    assert [pairs(a.execution_guards) for a in by_calls(result)] == [
        [],
        [("a()", "if_true")],
        [("a()", "if_false")],
        [("a()", "if_false"), ("b()", "if_true")],
        [("a()", "if_false"), ("b()", "if_false")],
    ]


def test_definition_headers_body_isolation_and_import_ownership():
    args = assemble(
        [
            (
                "app.py",
                "if enabled:\n @decorate()\n def run(value=prepare()):\n  import local\n  charge()\n  if ready: send()",
            )
        ]
    )
    result = associate_dependency_conditions(*args)
    (imported,) = by_imports(result)
    assert imported.context.body_owner.qualified_name == "run"
    assert imported.source_owner_id == imported.context.body_owner.symbol_id
    assert imported.execution_guards == ()
    assert pairs(imported.lexical_guards) == [("enabled", "if_true")]
    by_name = {
        a.dependency.resolution.occurrence.target_parts[0]: a for a in by_calls(result)
    }
    for name in ("prepare", "decorate"):
        assert pairs(by_name[name].execution_guards) == [("enabled", "if_true")]
        assert by_name[name].source_owner_id == args[0].revision.file_id_for("app.py")
        assert by_name[name].context.lexical_owner.qualified_name == "run"
    assert by_name["charge"].execution_guards == ()
    assert pairs(by_name["send"].execution_guards) == [("ready", "if_true")]


def test_class_body_and_method_owners_use_existing_symbols():
    result = associate_dependency_conditions(
        *assemble(
            [
                (
                    "app.py",
                    "if enabled:\n class C:\n  import built\n  build()\n  def method(self):\n   import later\n   work()",
                )
            ]
        )
    )
    built, later = by_imports(result)
    build, work = by_calls(result)
    assert (
        built.context.body_owner.qualified_name
        == build.context.body_owner.qualified_name
        == "C"
    )
    assert (
        pairs(built.execution_guards)
        == pairs(build.execution_guards)
        == [("enabled", "if_true")]
    )
    assert (
        later.context.body_owner.qualified_name
        == work.context.body_owner.qualified_name
        == "C.method"
    )
    assert later.execution_guards == work.execution_guards == ()
    assert built.source_owner_id != later.source_owner_id


@pytest.mark.parametrize(
    "expression",
    [
        "lambda: later()",
        "[send() for x in values if check()]",
        "(send() for x in values)",
    ],
)
def test_unknown_anonymous_execution_context_is_preserved(expression):
    result = associate_dependency_conditions(
        *assemble([("app.py", "if outer:\n value = " + expression)])
    )
    assert by_calls(result)
    for association in by_calls(result):
        assert association.execution_guards is None
        assert pairs(association.lexical_guards) == [("outer", "if_true")]
        assert "anonymous_scope" in association.context.limitations


def test_unicode_multiline_original_source_spans_and_newlines():
    text = "if (\u212aelvin\r\n    and café):\r import pkg\n send()\r\n"
    args = assemble([("app.py", text), ("pkg.py", "")])
    result = associate_dependency_conditions(*args)
    for association in result.associations:
        (guard,) = association.execution_guards
        assert guard.condition.expression == "\u212aelvin\r\n    and café"
        assert guard.condition.location.start_line == 1
        assert guard.condition.location.end_line == 2
        assert (
            read_source_span(
                guard.condition.location,
                args[1].revision,
                files=args[1].files,
                source_texts=args[1].source_texts,
            )
            == "if (\u212aelvin\r\n    and café):\r"
        )


def test_resolution_states_targets_candidates_and_provenance_are_retained():
    args = assemble(
        [
            (
                "app.py",
                "def stable(): pass\nif ready:\n def maybe(): pass\nif gate:\n stable(); maybe(); unknown()",
            )
        ]
    )
    result = associate_dependency_conditions(*args)
    associated = by_calls(result)
    assert [a.dependency.state for a in associated] == [
        Resolution.RESOLVED,
        Resolution.UNCERTAIN,
        Resolution.UNRESOLVED,
    ]
    assert associated[0].dependency.selected.symbol_id
    assert len(associated[1].dependency.candidates) == 1
    assert (
        associated[2].dependency.selected is None
        and associated[2].dependency.candidates == ()
    )
    for a, original in zip(associated, args[3].dependencies):
        assert a.dependency is original
        assert a.dependency.resolution.bindings is original.resolution.bindings


def test_condition_file_order_does_not_change_canonical_dependency_order():
    args = assemble([("z.py", "if z: last()"), ("a.py", "if a: first()")])
    result = associate_dependency_conditions(*args)
    shuffled = (*args[:-1], tuple(reversed(args[-1])))
    assert result == associate_dependency_conditions(*shuffled)
    assert [a.dependency.source_file.path for a in result.associations] == [
        "a.py",
        "z.py",
    ]


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "extra", "cross_file", "cross_revision"]
)
def test_missing_duplicate_extra_or_foreign_condition_files_rejected(fault):
    args = list(assemble([("app.py", "if a: call()")]))
    (file,) = args[-1]
    if fault == "missing":
        args[-1] = ()
    elif fault == "duplicate":
        args[-1] = (file, file)
    else:
        foreign = assemble([("other.py", "if b: call()")])[-1][0]
        if fault == "cross_revision":
            revision = CommitRef(repo_id="other", commit="b" * 40)
            foreign = replace(
                file,
                source_file=file.source_file.model_copy(update={"revision": revision}),
            )
        args[-1] = (file, foreign) if fault == "extra" else (foreign,)
    with pytest.raises(ValueError):
        associate_dependency_conditions(*args)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_site",
        "duplicate_site",
        "extra_site",
        "column",
        "owner",
        "guards",
        "unknown_to_empty",
        "call_ordinal",
        "import_ordinal",
        "kind",
        "boolean_ordinal",
    ],
)
def test_contradictory_contexts_and_association_coverage_are_rejected(fault):
    args = list(
        assemble([("app.py", "if outer:\n value = lambda: call()\n import pkg")])
    )
    (file,) = args[-1]
    call = next(s for s in file.sites if s.call_ordinal is not None)
    imported = next(s for s in file.sites if s.import_ordinals)
    if fault in {"missing_site", "duplicate_site", "extra_site"}:
        sites = (
            tuple(s for s in file.sites if s is not call)
            if fault == "missing_site"
            else (*file.sites, call)
        )
        if fault == "extra_site":
            sites = (*file.sites, replace(call, call_ordinal=99))
    else:
        old = imported if fault == "import_ordinal" else call
        updates = {
            "column": {"start_column": 0},
            "owner": {"definition_field": "bases"},
            "guards": {"lexical_guards": ()},
            "unknown_to_empty": {"execution_guards": ()},
            "call_ordinal": {"call_ordinal": 99},
            "import_ordinal": {"import_ordinals": (99,)},
            "kind": {"node_kind": "Import"},
            "boolean_ordinal": {"call_ordinal": False},
        }[fault]
        sites = tuple(replace(s, **updates) if s is old else s for s in file.sites)
    args[-1] = (replace(file, sites=sites),)
    with pytest.raises(ValueError):
        associate_dependency_conditions(*args)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "extra",
        "wrong_category",
        "span",
        "state",
        "target",
        "statistics",
        "revision",
        "successful_files",
    ],
)
def test_invalid_s4_dependencies_are_not_repaired_or_promoted(fault):
    args = list(assemble([("app.py", "def f(): pass\nif ready: f()")]))
    (dependency,) = args[3].dependencies
    changes = {}
    records = args[3].dependencies
    if fault == "missing":
        records = ()
    elif fault == "duplicate":
        records = (dependency, dependency)
    elif fault == "extra":
        occurrence = replace(dependency.resolution.occurrence, ordinal=8)
        records = (
            *records,
            replace(
                dependency,
                resolution=replace(dependency.resolution, occurrence=occurrence),
            ),
        )
    elif fault == "wrong_category":
        records = (replace(dependency, category=DependencyCategory.IMPORT),)
    elif fault == "span":
        occurrence = replace(dependency.resolution.occurrence, start_column=0)
        records = (
            replace(
                dependency,
                resolution=replace(dependency.resolution, occurrence=occurrence),
            ),
        )
    elif fault == "state":
        records = (replace(dependency, state=Resolution.UNRESOLVED, selected=None),)
    elif fault == "target":
        records = (
            replace(dependency, selected=DependencyTarget(symbol_id="invented")),
        )
    elif fault == "statistics":
        changes["statistics"] = replace(
            args[3].statistics, calls=replace(args[3].statistics.calls, resolved=99)
        )
    elif fault == "revision":
        changes["revision"] = CommitRef(repo_id="other", commit="b" * 40)
    else:
        changes["successful_files"] = ()
    args[3] = replace(args[3], dependencies=records, **changes)
    with pytest.raises(ValueError):
        associate_dependency_conditions(*args)


@pytest.mark.parametrize(
    "entries", [[], [("empty.py", "")], [("plain.py", "value = 1")]]
)
def test_empty_dependency_inventories(entries):
    args = assemble(entries)
    result = associate_dependency_conditions(*args)
    assert result.associations == ()
    assert result.dependencies is args[3]
    assert len(result.conditions) == len(entries)


def test_rejected_and_both_skip_inventories_are_preserved():
    discovery = (SkippedEntry(b"link.py", "unsupported"),)
    content = (ContentSkip(PythonEntry("binary.py", "100644", "b" * 40), "binary"),)
    args = assemble(
        [("app.py", "if ready: unknown()"), ("broken.py", "if")],
        discovery=discovery,
        content=content,
    )
    result = associate_dependency_conditions(*args)
    assert result.dependencies.successful_files == args[3].successful_files
    assert len(result.dependencies.rejected_files) == 1
    assert result.dependencies.rejected_files is args[3].rejected_files
    assert result.dependencies.discovery_skips == discovery
    assert result.dependencies.content_skips == content
    assert len(result.conditions) == 1


def test_determinism_immutability_input_preservation_and_no_resolver_replay():
    args = assemble([("app.py", "if a: import pkg\nelse: unknown()"), ("pkg.py", "")])
    before_trees = [
        ast.dump(e.parsed.outcome, include_attributes=True) for e in args[0].files
    ]
    before_maps = dict(args[1].files), dict(args[1].source_texts)
    with (
        patch(
            "src.parsing.call_resolution.resolve_calls",
            side_effect=AssertionError("resolver rerun"),
        ),
        patch(
            "src.parsing.module_resolution.resolve_imports",
            side_effect=AssertionError("resolver rerun"),
        ),
    ):
        result = associate_dependency_conditions(*args)
        assert result == associate_dependency_conditions(*args)
    assert [
        ast.dump(e.parsed.outcome, include_attributes=True) for e in args[0].files
    ] == before_trees
    assert (args[1].files, args[1].source_texts) == before_maps
    with pytest.raises(FrozenInstanceError):
        result.associations = ()
    with pytest.raises(FrozenInstanceError):
        result.associations[0].context = None


@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_wrong_handoff_types(position):
    args = list(assemble([("app.py", "unknown()")]))
    args[position] = None
    with pytest.raises(TypeError):
        associate_dependency_conditions(*args)


def test_later_file_integrity_failure_is_atomic_and_policy_is_honored():
    args = list(assemble([("a.py", "if a: first()"), ("z.py", "if z: last()")]))
    one, two = args[-1]
    args[-1] = (one, replace(two, sites=()))
    with pytest.raises(ValueError):
        associate_dependency_conditions(*args)
    args[-1] = (one, two)
    with pytest.raises(ValueError, match="max_nodes"):
        associate_dependency_conditions(*args, policy=ConditionPolicy(max_nodes=1))


def test_pinned_historical_git_conditions_attach_to_exact_dependency_records(tmp_path):
    from tests.integration.test_dependency_pipeline import commit_fixture, pipeline

    revision = commit_fixture(
        tmp_path,
        {
            "app.py": "if ready:\n from pkg import send\n send()",
            "pkg.py": "def send(): pass",
        },
    )
    (tmp_path / "app.py").write_text("dirty()", encoding="utf-8")
    p = pipeline(tmp_path, revision)
    conditions = tuple(
        extract_file_conditions(e, p["source"]) for e in p["parsed"].files
    )
    result = associate_dependency_conditions(
        p["parsed"], p["source"], p["index"], p["dependencies"], conditions
    )
    assert len(result.associations) == 2
    for association in result.associations:
        assert pairs(association.execution_guards) == [("ready", "if_true")]
        assert association.dependency.source_file.revision == revision
        if association.dependency.category is DependencyCategory.IMPORT:
            assert association.dependency.state is Resolution.RESOLVED
        else:
            # The import binding is conditional. S4 keeps its call uncertain;
            # adding the same guard must not promote that resolver decision.
            assert association.dependency.state is Resolution.UNCERTAIN
            assert association.dependency.selected is None
            assert len(association.dependency.candidates) == 1
            target = p["symbols"].symbols[
                association.dependency.candidates[0].symbol_id
            ]
            assert target.qualified_name == "send"
            assert target.location.file_id == revision.file_id_for("pkg.py")


@pytest.mark.parametrize(
    "fault",
    [
        "not_tuple",
        "file_type",
        "metadata",
        "visits",
        "sites_type",
        "site_type",
        "imports_type",
        "conditions_type",
        "condition_type",
        "condition_bool",
    ],
)
def test_malformed_condition_inputs_are_rejected(fault):
    args = list(assemble([("app.py", "if ready: call()")]))
    (file,) = args[-1]
    if fault == "not_tuple":
        args[-1] = [file]
    elif fault == "file_type":
        args[-1] = (None,)
    else:
        if fault == "metadata":
            file = replace(file, source_file=None)
        elif fault == "visits":
            file = replace(file, visited_nodes=True)
        elif fault == "sites_type":
            file = replace(file, sites=list(file.sites))
        elif fault == "site_type":
            file = replace(file, sites=(None,))
        elif fault == "imports_type":
            file = replace(file, sites=(replace(file.sites[0], import_ordinals=[]),))
        elif fault == "conditions_type":
            file = replace(file, conditions=list(file.conditions))
        elif fault == "condition_type":
            file = replace(file, conditions=(None,))
        else:
            file = replace(
                file, conditions=(replace(file.conditions[0], ordinal=False),)
            )
        args[-1] = (file,)
    with pytest.raises((TypeError, ValueError)):
        associate_dependency_conditions(*args)


@pytest.mark.parametrize(
    "fault", ["discovery", "content", "file_map", "text_keys", "mapping_type"]
)
def test_source_inventory_contradictions_are_rejected(fault):
    args = list(assemble([("app.py", "call()")]))
    if fault == "discovery":
        source = replace(
            args[1], discovery_skips=(SkippedEntry(b"other.py", "unsupported"),)
        )
    elif fault == "content":
        source = replace(
            args[1],
            content_skips=(
                ContentSkip(PythonEntry("other.py", "100644", "b" * 40), "binary"),
            ),
        )
    elif fault == "file_map":
        source = replace(args[1], files={})
    elif fault == "text_keys":
        source = replace(args[1], source_texts={})
    else:
        source = replace(args[1], files=[])
    args[1] = source
    with pytest.raises((TypeError, ValueError)):
        associate_dependency_conditions(*args)


def test_invalid_policy_is_rejected_even_for_empty_inventory():
    args = assemble([])
    with pytest.raises(TypeError, match="policy"):
        associate_dependency_conditions(*args, policy=None)
