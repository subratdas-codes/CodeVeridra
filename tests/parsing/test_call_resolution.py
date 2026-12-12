import ast
import os
import subprocess
from dataclasses import FrozenInstanceError, replace
from types import MappingProxyType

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
from src.parsing.call_resolution import CallResolution, resolve_calls
from src.parsing.calls import extract_snapshot_calls
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import build_module_index
from src.parsing.python_ast import parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.graph import Resolution
from src.schemas.repository import CommitRef, SourceFile, read_source_span


def snapshot(entries, *, skips=(), content=()):
    revision = CommitRef(repo_id="resolution", commit="a" * 40)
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


def inputs(source):
    parsed = parse_snapshot(source)
    calls = extract_snapshot_calls(parsed)
    symbols = extract_snapshot_symbols(parsed)
    imports = extract_snapshot_imports(parsed)
    index = build_module_index(imports, symbols)
    return parsed, calls, symbols, imports, index


def analyze(text, others=()):
    args = inputs(snapshot([("app.py", text), *others]))
    return args, resolve_calls(*args)


def names(results, symbols):
    return [
        symbols.symbols[r.target_id].qualified_name if r.target_id else None
        for r in results
    ]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("def validate(): pass\nvalidate()", ["validate"]),
        ("def validate(): pass\ndef checkout(): validate()", ["validate"]),
        ("def outer():\n def inner(): pass\n inner()", ["outer.inner"]),
        ("class Service: pass\nService()", ["Service"]),
        ("def Kelvin(): pass\nKelvin()", ["Kelvin"]),
        ("async def fetch(): pass\nasync def work(): await fetch()", ["fetch"]),
        ("def recurse(): recurse()", ["recurse"]),
    ],
)
def test_stable_definitions(text, expected):
    args, results = analyze(text)
    assert names(results, args[2]) == expected
    assert all(r.state is Resolution.RESOLVED and r.bindings for r in results)


@pytest.mark.parametrize(
    "statement,call",
    [
        ("from payments import charge", "charge()"),
        ("from payments import charge as pay", "pay()"),
        ("import payments as p", "p.charge()"),
        ("import payments", "payments.charge()"),
    ],
)
def test_cross_file_import_binding(statement, call):
    args, results = analyze(
        statement + "\n" + call, [("payments.py", "def charge(): pass")]
    )
    assert names(results, args[2]) == ["charge"]
    evidence = results[0].bindings[0]
    assert evidence.import_resolution.occurrence.alias in (None, "pay", "p")
    assert (
        evidence.import_resolution.occurrence.bound_name
        == call.split("(")[0].split(".")[0]
    )
    assert results[0].occurrence.source_file.path == "app.py"
    assert (
        args[2].symbols[results[0].target_id].location.file_id
        != results[0].occurrence.location.file_id
    )


@pytest.mark.parametrize(
    "body,state",
    [
        ("def charge(): pass\ncharge = runtime_value", Resolution.UNRESOLVED),
        ("if condition:\n def charge(): pass", Resolution.UNCERTAIN),
        ("def charge(): pass\ndef charge(): pass", Resolution.UNCERTAIN),
        ("@decorate\ndef charge(): pass", Resolution.UNCERTAIN),
    ],
)
def test_imported_symbol_stability_checked_against_target_ast(body, state):
    _, results = analyze(
        "from payments import charge\ncharge()", [("payments.py", body)]
    )
    assert results[0].state is state
    assert bool(results[0].candidate_ids) is (state is Resolution.UNCERTAIN)


@pytest.mark.parametrize(
    "body",
    [
        "def work(validate): validate()",
        "def work():\n validate()\n validate = runtime_value",
        "def work():\n validate = runtime_value\n validate()",
        "def work():\n del validate\n validate()",
        "def work():\n for validate in values:\n  validate()",
        "def work():\n try: pass\n except Error as validate: validate()",
        "def work():\n match value:\n  case {'x': validate}: validate()",
    ],
)
def test_whole_function_locals_block_global_fallback(body):
    _, results = analyze("def validate(): pass\n" + body)
    assert all(
        r.state is Resolution.UNRESOLVED and not r.candidate_ids for r in results
    )


@pytest.mark.parametrize(
    "text",
    [
        "def target(): pass\ntarget = runtime_value\ntarget()",
        "def target(): pass\ndel target\ntarget()",
        "if condition:\n def target(): pass\ntarget()",
        "def target(): pass\ndef target(): pass\ntarget()",
        "from payments import target\ntarget = runtime_value\ntarget()",
        "if condition:\n from payments import target\ntarget()",
    ],
)
def test_conditional_repeated_and_rebound_targets(text):
    _, results = analyze(text, [("payments.py", "def target(): pass")])
    assert results[-1].state is Resolution.UNCERTAIN
    assert results[-1].target_id is None and results[-1].candidate_ids


@pytest.mark.parametrize("declaration", ["global target", "nonlocal target"])
def test_namespace_declarations_fall_back(declaration):
    text = (
        "def outer():\n def target(): pass\n def inner():\n  "
        + declaration
        + "\n  target()"
    )
    _, results = analyze(text)
    assert results[-1].state is not Resolution.RESOLVED
    assert results[-1].reason == "global_or_nonlocal_interaction"


def test_methods_skip_class_namespace_but_class_body_sees_it():
    args, results = analyze("""def target(): pass
class C:
 def target(): pass
 target()
 def work(self): target()
""")
    assert names(results, args[2]) == ["C.target", "target"]


def test_class_qualified_static_method_and_dynamic_receivers():
    args, results = analyze("""class C:
 @staticmethod
 def process(): pass
 def work(self, cls):
  self.process()
  cls.process()
C.process()
""")
    assert names(results, args[2]) == [None, None, "C.process"]
    assert results[-1].reason == "explicit_static_method"


@pytest.mark.parametrize(
    "class_body",
    [
        "def process(self): pass",
        "@classmethod\ndef process(cls): pass",
        "staticmethod = custom\n@staticmethod\ndef process(): pass",
    ],
)
def test_descriptors_and_shadowed_decorators_are_uncertain(class_body):
    text = (
        "class C:\n"
        + "\n".join(" " + line for line in class_body.splitlines())
        + "\nC.process()"
    )
    _, results = analyze(text)
    assert results[-1].state is Resolution.UNCERTAIN


def test_inherited_methods_and_external_monkey_patch_syntax_fall_back():
    _, results = analyze("""class Base:
 @staticmethod
 def process(): pass
class C(Base): pass
C.process()
""")
    assert results[-1].state is Resolution.UNRESOLVED
    _, results = analyze("def target(): pass\ntarget.attr = dynamic\ntarget()")
    assert results[-1].state is Resolution.UNCERTAIN
    assert results[-1].reason == "dynamic_attribute_or_container_write"


def test_wildcard_import_uncertainty():
    _, results = analyze("def target(): pass\nfrom unknown import *\ntarget()")
    assert results[-1].state is Resolution.UNCERTAIN
    assert results[-1].reason == "wildcard_binding_uncertainty"


def test_complex_unknown_builtin_and_special_scopes():
    _, results = analyze("""def target(): pass
print('x')
unknown()
getattr(obj, 'target')()
handlers[key]()
fn = lambda: target()
items = [target() for x in source()]
""")
    assert all(r.state is Resolution.UNRESOLVED for r in results)
    assert {r.reason for r in results} >= {
        "complex_target",
        "anonymous_scope_unsupported",
        "unknown_or_builtin_target",
    }


def test_headers_use_enclosing_bindings_and_definition_order():
    args, results = analyze("""def target(): pass
def work(target=target()):
 target()
@target()
def decorated(): pass
""")
    assert names(results, args[2]) == ["target", None, "target"]
    _, results = analyze("target()\ndef target(): pass")
    assert results[0].state is Resolution.UNCERTAIN
    assert results[0].reason == "binding_not_established_at_site"


def test_imported_module_member_rebinding_and_submodule_alias():
    _, results = analyze(
        "import payments as p\np.charge()",
        [("payments.py", "def charge(): pass\ncharge=dynamic")],
    )
    assert results[0].state is Resolution.UNRESOLVED
    assert results[0].candidate_ids == ()
    args, results = analyze(
        "from pkg import payments as p\np.charge()",
        [("pkg/__init__.py", ""), ("pkg/payments.py", "def charge(): pass")],
    )
    assert names(results, args[2]) == ["charge"]


def test_missing_rejected_and_skipped_import_targets():
    source = snapshot(
        [
            ("app.py", "from broken import f\nfrom hidden import g\nf(); g()"),
            ("broken.py", "if"),
        ],
        skips=(SkippedEntry(b"other.py", "unsupported"),),
        content=(ContentSkip(PythonEntry("hidden.py", "100644", "b" * 40), "binary"),),
    )
    results = resolve_calls(*inputs(source))
    assert all(
        r.state is Resolution.UNRESOLVED and not r.candidate_ids for r in results
    )
    _, results = analyze("from external import f\nf()")
    assert results[0].state is Resolution.UNRESOLVED


def test_dotted_module_alias_and_bare_dotted_import_binding():
    others = [("pkg/__init__.py", ""), ("pkg/payments.py", "def charge(): pass")]
    args, results = analyze("import pkg.payments as p\np.charge()", others)
    assert names(results, args[2]) == ["charge"]
    _, results = analyze(
        "import pkg.payments\npkg.charge()\npkg.payments.charge()", others
    )
    assert all(r.state is Resolution.UNRESOLVED for r in results)


def test_dynamic_namespace_and_comprehension_assignment_fallback():
    _, results = analyze("def target(): pass\nsetattr(obj, 'name', target)\ntarget()")
    assert results[-1].state is Resolution.UNCERTAIN
    assert results[-1].reason == "dynamic_namespace_operation"
    _, results = analyze(
        "def target(): pass\nitems=[(target:=value) for value in values]\ntarget()"
    )
    assert results[-1].reason == "special_scope_assignment"
    assert results[-1].state is Resolution.UNCERTAIN


def test_repeated_class_members_produce_only_member_candidates():
    args, results = analyze("""class C:
 def process(): pass
 def process(): pass
C.process()
""")
    result = results[-1]
    assert result.state is Resolution.UNCERTAIN
    assert len(result.candidate_ids) == 2
    assert all(
        args[2].symbols[target].qualified_name == "C.process"
        for target in result.candidate_ids
    )


def test_importer_parameter_prevents_module_alias_resolution():
    _, results = analyze(
        "import payments as p\ndef work(p): p.charge()",
        [("payments.py", "def charge(): pass")],
    )
    assert results[-1].state is Resolution.UNRESOLVED
    assert results[-1].target_id is None


def test_results_deterministic_and_ast_preserved():
    args, results = analyze("def target(): pass\ntarget(); target()")
    before = ast.dump(args[0].files[0].parsed.outcome, include_attributes=True)
    assert results == resolve_calls(*args)
    assert before == ast.dump(args[0].files[0].parsed.outcome, include_attributes=True)
    assert results[0].occurrence.ordinal != results[1].occurrence.ordinal
    with pytest.raises(FrozenInstanceError):
        results[0].reason = "changed"


@pytest.mark.parametrize(
    "inventory", ["calls", "symbols", "imports", "index", "revision"]
)
def test_inconsistent_handoffs_rejected(inventory):
    args, _results = analyze(
        "from payments import target\ntarget()", [("payments.py", "def target(): pass")]
    )
    parsed, calls, symbols, imports, index = args
    if inventory == "calls":
        calls = replace(calls, occurrences=calls.occurrences * 2)
    elif inventory == "symbols":
        symbols = replace(symbols, symbols=MappingProxyType({}))
    elif inventory == "imports":
        imports = replace(imports, occurrences=())
    elif inventory == "index":
        index = replace(index, candidates=MappingProxyType({}))
    else:
        calls = replace(calls, revision=CommitRef(repo_id="other", commit="b" * 40))
    with pytest.raises(ValueError):
        resolve_calls(parsed, calls, symbols, imports, index)


def test_empty_snapshot_and_result_state_invariants():
    assert resolve_calls(*inputs(snapshot([]))) == ()
    args, results = analyze("unknown()")
    with pytest.raises(ValueError):
        replace(results[0], state=Resolution.RESOLVED)
    with pytest.raises(ValueError):
        CallResolution(
            results[0].occurrence, Resolution.UNRESOLVED, "invented", (), "invalid", ()
        )
    with pytest.raises(TypeError):
        resolve_calls(args[0], None, *args[2:])


def test_historical_git_cross_file_resolution(tmp_path):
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
        b"from payments import charge as pay\r\npay()\r\n"
    )
    (tmp_path / "payments.py").write_bytes(b"def charge():\r\n pass\n")
    git("add", "app.py", "payments.py")
    git("commit", "-m", "pinned binding")
    revision = CommitRef(repo_id="history", commit=git("rev-parse", "HEAD"))
    (tmp_path / "payments.py").write_text("charge = dynamic\n", encoding="utf-8")
    source = ingest_snapshot(
        tmp_path, revision, IngestionPolicy(), allowed_root=tmp_path
    )
    args = inputs(source)
    (result,) = resolve_calls(*args)
    assert result.state is Resolution.RESOLVED
    symbol = args[2].symbols[result.target_id]
    assert (
        read_source_span(
            symbol.location,
            revision,
            files=source.files,
            source_texts=source.source_texts,
        )
        == "def charge():\r\n pass\n"
    )


@pytest.mark.parametrize(
    "text,state",
    [
        ("def caller(): target()\ncaller()\ndef target(): pass", Resolution.UNCERTAIN),
        ("def caller(): target()\ndef target(): pass\ncaller()", Resolution.RESOLVED),
        (
            "def caller(): target()\ncaller()\ndef target(): pass\ncaller()",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\nif condition: caller()\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\ndef target(): pass\nif condition: caller()",
            Resolution.RESOLVED,
        ),
        (
            "def first(): second()\ndef second(): target()\nfirst()\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def first(): second()\ndef second(): target()\ndef target(): pass\nfirst()",
            Resolution.RESOLVED,
        ),
        (
            "def first(): second()\ndef second(): first(); target()\nfirst()\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def first(): second()\ndef second(): first(); target()\ndef target(): pass\nfirst()",
            Resolution.RESOLVED,
        ),
        (
            "def caller(): caller(); target()\ncaller()\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\nregister(caller)\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\nalias=caller\nalias()\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\ndef bridge(callback): callback()\nbridge(caller)\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\ndef declared(value=caller()): pass\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
        (
            "def caller(): target()\ndef target(): pass\ndef declared(value=caller()): pass",
            Resolution.RESOLVED,
        ),
        (
            "def caller(): target()\n@caller\ndef decorated(): pass\ndef target(): pass",
            Resolution.UNCERTAIN,
        ),
    ],
)
def test_initialization_invocation_contexts(text, state):
    args, results = analyze(text)
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is state
    if state is Resolution.UNCERTAIN:
        assert result.target_id is None
        assert result.reason == "binding_unavailable_during_initialization"
        assert [args[2].symbols[t].qualified_name for t in result.candidate_ids] == [
            "target"
        ]
    else:
        assert args[2].symbols[result.target_id].qualified_name == "target"
    assert results == resolve_calls(*args)


@pytest.mark.parametrize("module_alias", [False, True])
def test_import_binding_after_early_invocation(module_alias):
    expression = "p.charge()" if module_alias else "pay()"
    statement = (
        "import payments as p" if module_alias else "from payments import charge as pay"
    )
    args, results = analyze(
        f"def caller(): {expression}\ncaller()\n{statement}",
        [("payments.py", "def charge(): pass")],
    )
    result = next(
        r
        for r in results
        if r.occurrence.target_parts == (("p", "charge") if module_alias else ("pay",))
    )
    assert result.state is Resolution.UNCERTAIN
    assert [args[2].symbols[t].qualified_name for t in result.candidate_ids] == [
        "charge"
    ]
    assert result.bindings[0].import_resolution is not None


@pytest.mark.parametrize(
    "text",
    [
        "def target(): pass\ndef caller(): target()\ncaller()\ntarget=value",
        "def target(): pass\ndef caller(): target()\ntarget=value\ncaller()",
    ],
)
def test_rebinding_stays_uncertain_with_invocation_context(text):
    _, results = analyze(text)
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is Resolution.UNCERTAIN
    assert result.reason == "shadowed_conditional_or_rebound"


def test_circular_import_initialization_is_conservative():
    args, results = analyze(
        "def caller(): target()\nimport other\ndef target(): pass",
        [("other.py", "from app import caller\ncaller()")],
    )
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is Resolution.UNCERTAIN
    assert result.reason == "circular_import_initialization_unsupported"
    assert all(r.state is not Resolution.RESOLVED for r in results)
    assert result.candidate_ids[0] in args[2].symbols


def test_package_initializer_cycle_is_conservative():
    _, results = analyze(
        "def caller(): target()\nimport pkg.child\ndef target(): pass",
        [("pkg/__init__.py", "from app import caller\ncaller()"), ("pkg/child.py", "")],
    )
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is Resolution.UNCERTAIN
    assert result.reason == "circular_import_initialization_unsupported"


def test_initialization_budget_exhaustion_has_candidates(monkeypatch):
    from src.parsing import call_resolution

    monkeypatch.setattr(call_resolution, "_INITIALIZATION_ANALYSIS_LIMIT", 0)
    args, results = analyze("def target(): pass\ntarget()")
    assert results[0].state is Resolution.UNCERTAIN
    assert results[0].reason == "initialization_analysis_limit"
    assert [args[2].symbols[t].qualified_name for t in results[0].candidate_ids] == [
        "target"
    ]


def test_unknown_global_has_no_invented_candidate():
    _, results = analyze("def caller(): missing()\ncaller()")
    result = next(r for r in results if r.occurrence.target_parts == ("missing",))
    assert result.state is Resolution.UNRESOLVED
    assert not result.candidate_ids


def test_p1_b_module_alias_definite_overwrite_has_no_old_target():
    _, results = analyze(
        "import payments as p\np.charge()",
        [
            ("payments.py", "def charge(): pass\ncharge=0"),
        ],
    )
    assert results[0].state is Resolution.UNRESOLVED
    assert results[0].target_id is None and results[0].candidate_ids == ()


def test_p1_a_imported_calls_retain_both_conditional_symbol_ids():
    args, results = analyze(
        "from payments import charge\ncharge()",
        [
            (
                "payments.py",
                "if condition:\n def charge(): pass\nelse:\n def charge(): pass",
            ),
        ],
    )
    expected = {
        s.symbol_id for s in args[2].symbols.values() if s.qualified_name == "charge"
    }
    assert len(expected) == 2
    assert results[0].state is Resolution.UNCERTAIN
    assert set(results[0].candidate_ids) == expected
    assert results[0].target_id is None


def test_p1_f_aliased_enter_invokes_before_target_binding():
    args, results = analyze(
        "def enter(self): target()\n"
        "class Manager:\n __enter__=enter\n def __exit__(self, *args): pass\n"
        "manager=Manager()\nwith manager: pass\ndef target(): pass"
    )
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is Resolution.UNCERTAIN
    assert result.target_id is None
    assert [args[2].symbols[t].qualified_name for t in result.candidate_ids] == [
        "target"
    ]


@pytest.mark.parametrize(
    "physical", [("Kelvin.py",), ("\u212aelvin.py",), ("Kelvin.py", "\u212aelvin.py")]
)
@pytest.mark.parametrize(
    "statement,expression",
    [
        ("import \u212aelvin as service", "service.run()"),
        ("from \u212aelvin import run as \u212aall", "\u212aall()"),
    ],
)
def test_p1_d_unicode_imported_calls_select_only_physical_match(
    physical, statement, expression
):
    args, results = analyze(
        statement + "\n" + expression, [(p, "def run(): pass") for p in physical]
    )
    (result,) = results
    if "Kelvin.py" in physical:
        assert result.state is Resolution.RESOLVED
        assert args[2].symbols[result.target_id].location.file_id == args[
            0
        ].revision.file_id_for("Kelvin.py")
    else:
        assert result.state is Resolution.UNRESOLVED
        assert result.target_id is None and result.candidate_ids == ()
    assert results == resolve_calls(*args)


@pytest.mark.parametrize(
    "statement,expression,state",
    [
        ("from pkg import child", "child.run()", Resolution.UNRESOLVED),
        ("import pkg as p", "p.stable()", Resolution.RESOLVED),
        ("import pkg as p", "p.missing()", Resolution.UNRESOLVED),
    ],
)
def test_p1_e_dynamic_package_downstream_calls(statement, expression, state):
    args, results = analyze(
        statement + "\n" + expression,
        [
            (
                "pkg/__init__.py",
                "def __getattr__(name): return unknown\ndef stable(): pass",
            ),
            ("pkg/child.py", "def run(): pass"),
        ],
    )
    result = next(r for r in results if r.occurrence.source_file.path == "app.py")
    assert result.state is state
    if state is Resolution.RESOLVED:
        assert args[2].symbols[result.target_id].qualified_name == "stable"
    else:
        assert result.target_id is None and result.candidate_ids == ()


@pytest.mark.parametrize("method", ["__enter__", "__exit__", "__aenter__", "__aexit__"])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_p1_f_callback_binding_and_invocation_order(method, alias, late):
    asynchronous = method.startswith("__a")
    prefix = "async " if asynchronous else ""
    definitions = (
        f"{prefix}def callback(self, *args): target()\nclass Manager:\n {method}=callback\n"
        if alias
        else f"class Manager:\n {prefix}def {method}(self, *args): target()\n"
    )
    declaration = "def target(): pass\n"
    invocation = (
        "async def boot():\n async with manager: pass\nboot()\n"
        if asynchronous
        else "with manager: pass\n"
    )
    text = (
        definitions
        + "manager=Manager()\n"
        + (declaration if late else "")
        + invocation
        + ("" if late else declaration)
    )
    args, results = analyze(text)
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is (Resolution.RESOLVED if late else Resolution.UNCERTAIN)
    if late:
        assert args[2].symbols[result.target_id].qualified_name == "target"
    else:
        assert result.target_id is None
        assert [args[2].symbols[t].qualified_name for t in result.candidate_ids] == [
            "target"
        ]
    assert len(results) == (3 if asynchronous else 2)
    assert results == resolve_calls(*args)


@pytest.mark.parametrize(
    "invocation",
    [
        "with manager: pass\ndef target(): pass\nwith manager: pass",
        "with manager, manager: pass\ndef target(): pass",
        "with manager:\n with manager: pass\ndef target(): pass",
        "def boot():\n with manager: pass\nboot()\ndef target(): pass",
        "def boot():\n with manager: pass\ndef bridge(): boot()\nbridge()\ndef target(): pass\nboot()",
    ],
)
def test_p1_f_multiple_nested_indirect_and_earliest_contexts(invocation):
    args, results = analyze(
        "def callback(self): bridge_target()\n"
        "alias=callback\nclass Manager:\n __enter__=alias\n"
        "def bridge_target(): target()\nmanager=Manager()\n" + invocation
    )
    target = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert target.state is Resolution.UNCERTAIN
    assert target.target_id is None and len(target.candidate_ids) == 1
    assert args[2].symbols[target.candidate_ids[0]].qualified_name == "target"
    assert results == resolve_calls(*args)


@pytest.mark.parametrize("expression", ["unknown", "choose()", "managers[0]"])
def test_p1_f_unknown_manager_conservatively_exposes_possible_callbacks(expression):
    _, results = analyze(
        "class Manager:\n def __enter__(self): target()\n"
        f"with {expression}: pass\ndef target(): pass"
    )
    target = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert target.state is Resolution.UNCERTAIN
    assert target.target_id is None and target.candidate_ids


def test_p1_f_known_manager_does_not_invoke_unrelated_body():
    _, results = analyze(
        "def unrelated(): later()\nclass Manager:\n def __enter__(self): stable()\n"
        "def stable(): pass\nmanager=Manager()\nwith manager: pass\ndef later(): pass"
    )
    targets = {r.occurrence.target_parts: r for r in results}
    assert targets[("later",)].state is Resolution.RESOLVED
    assert targets[("stable",)].state is Resolution.RESOLVED


@pytest.mark.parametrize(
    "binding",
    [
        "__enter__=unknown",
        "__enter__=callback\n __enter__=unknown",
        "if flag: __enter__=callback",
        "__enter__=Other.enter",
    ],
)
def test_p1_f_uncertain_or_indirect_method_binding_is_conservative(binding):
    _, results = analyze(
        "def callback(self): target()\nclass Other:\n def enter(self): target()\n"
        "class Manager:\n "
        + binding
        + "\nmanager=Manager()\nwith manager: pass\ndef target(): pass"
    )
    targets = [r for r in results if r.occurrence.target_parts == ("target",)]
    assert targets
    # The syntactically available callback is either linked directly or exposed
    # by the unknown-callback fallback; neither may claim completed initialization.
    for result in targets:
        if result.occurrence.body_owner.qualified_name == "callback":
            if binding == "__enter__=Other.enter":
                continue
            assert result.state is Resolution.UNCERTAIN
        if (
            result.occurrence.body_owner.qualified_name == "Other.enter"
            and binding == "__enter__=Other.enter"
        ):
            assert result.state is Resolution.UNCERTAIN


def test_p1_f_context_budget_exhaustion_keeps_candidates(monkeypatch):
    from src.parsing import call_resolution

    monkeypatch.setattr(call_resolution, "_INITIALIZATION_ANALYSIS_LIMIT", 1)
    _, results = analyze(
        "def target(): pass\nclass Manager:\n def __enter__(self): target()\nwith Manager(): pass"
    )
    assert all(r.state is not Resolution.RESOLVED for r in results)
    assert all(
        r.reason == "initialization_analysis_limit" for r in results if r.candidate_ids
    )


@pytest.mark.parametrize(
    "binding", ["__enter__=factory()", "@decorate\n def __enter__(self): pass"]
)
def test_p1_f_unknown_factory_or_decorator_return_uses_fallback(binding):
    _, results = analyze(
        "def callback(self): target()\ndef factory(): return callback\n"
        "class Manager:\n "
        + binding
        + "\nmanager=Manager()\nwith manager: pass\ndef target(): pass"
    )
    target = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert target.state is Resolution.UNCERTAIN and target.target_id is None


def test_p1_f_alias_cycle_terminates_without_resolution_claim():
    _, results = analyze(
        "def callback(self): target()\na=b\nb=a\nclass Manager:\n __enter__=a\n"
        "manager=Manager()\nwith manager: pass\ndef target(): pass"
    )
    target = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert target.state is Resolution.UNCERTAIN and target.target_id is None


@pytest.mark.parametrize("method", ["__enter__", "__init__"])
def test_p1_f_unknown_factory_can_return_nested_callback(method):
    _, results = analyze(
        "def factory():\n def nested(self): target()\n return nested\n"
        f"class Manager:\n {method}=factory()\nmanager=Manager()\n"
        "with manager: pass\ndef target(): pass"
    )
    result = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert result.state is Resolution.UNCERTAIN
    assert result.target_id is None and result.candidate_ids


def test_p1_f_custom_new_may_return_different_manager_type():
    _, results = analyze(
        "def callback(self): target()\nclass Other:\n __enter__=callback\nother=Other()\n"
        "class Manager:\n def __new__(cls): return other\n def __enter__(self): pass\n"
        "with Manager(): pass\ndef target(): pass"
    )
    target = next(r for r in results if r.occurrence.target_parts == ("target",))
    assert target.state is Resolution.UNCERTAIN
    assert target.target_id is None and target.candidate_ids
