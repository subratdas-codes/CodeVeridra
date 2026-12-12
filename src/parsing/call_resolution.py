"""Conservative binding-based call resolution over paired pinned inventories."""

import ast
from collections import defaultdict, deque
from dataclasses import dataclass, field

from src.parsing.calls import (
    CallOccurrence,
    CallTargetKind,
    SnapshotCalls,
    extract_snapshot_calls,
)
from src.parsing.imports import SnapshotImportResult, extract_snapshot_imports
from src.parsing.module_resolution import (
    ImportResolution,
    ModuleIndex,
    ModuleIndexPolicy,
    SourceState,
    _export_status,
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import ObservationResult, SnapshotParseResult
from src.parsing.symbols import (
    SnapshotSymbols,
    extract_file_symbols,
    extract_snapshot_symbols,
)
from src.schemas.code import CodeSymbol
from src.schemas.graph import Resolution
from src.schemas.repository import SourceID, SourceLocation

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_SPECIAL = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_CONTROL = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Match,
    ast.IfExp,
    ast.BoolOp,
)
_INITIALIZATION_ANALYSIS_LIMIT = 100_000


@dataclass(frozen=True)
class BindingEvidence:
    name: str
    scope_symbol_id: SourceID | None
    location: SourceLocation
    kind: str
    import_resolution: ImportResolution | None = None


@dataclass(frozen=True)
class CallResolution:
    occurrence: CallOccurrence
    state: Resolution
    target_id: SourceID | None
    candidate_ids: tuple[SourceID, ...]
    reason: str
    bindings: tuple[BindingEvidence, ...]

    def __post_init__(self):
        if not isinstance(self.occurrence, CallOccurrence) or not isinstance(
            self.state, Resolution
        ):
            raise TypeError("Expected call occurrence and shared resolution state")
        if type(self.candidate_ids) is not tuple or len(set(self.candidate_ids)) != len(
            self.candidate_ids
        ):
            raise ValueError("Candidate IDs must be an immutable distinct tuple")
        if self.state is Resolution.RESOLVED:
            valid = self.target_id is not None and not self.candidate_ids
        elif self.state is Resolution.UNCERTAIN:
            valid = self.target_id is None and bool(self.candidate_ids)
        else:
            valid = self.target_id is None and not self.candidate_ids
        if not valid:
            raise ValueError("Call resolution state and targets disagree")
        if type(self.bindings) is not tuple or not self.reason:
            raise ValueError("Expected immutable binding provenance and reason")


@dataclass
class _Binding:
    evidence: BindingEvidence
    ready: tuple[int, int]
    conditional: bool
    symbol: CodeSymbol | None = None
    node: ast.AST | None = None


@dataclass
class _Scope:
    parent: "_Scope | None"
    kind: str
    symbol: CodeSymbol | None = None
    bindings: dict[str, list[_Binding]] = field(
        default_factory=lambda: defaultdict(list)
    )
    wildcard: bool = False
    aliases: dict[str, list[ast.AST]] = field(default_factory=lambda: defaultdict(list))


@dataclass
class _File:
    module: _Scope
    scopes: dict[SourceID, _Scope]
    unsupported: str | None = None
    initialization_effects: list[tuple[int, int]] = field(default_factory=list)
    context_managers: list[tuple[ast.AST, _Scope]] = field(default_factory=list)


def _position(node):
    return node.end_lineno, node.end_col_offset


def _bind(scope, name, node, file, conditional, kind, symbol=None, imported=None):
    evidence = BindingEvidence(
        name,
        scope.symbol.symbol_id if scope.symbol else None,
        SourceLocation(
            file_id=file.file_id, start_line=node.lineno, end_line=node.end_lineno
        ),
        kind,
        imported,
    )
    scope.bindings[name].append(
        _Binding(evidence, _position(node), conditional, symbol, node)
    )


def _file_bindings(entry, imports):
    file = entry.parsed.source_file
    module = _Scope(None, "module")
    result = _File(module, {})
    definitions = iter(extract_file_symbols(entry))
    imported = iter(imports)
    stack = [iter(((entry.parsed.outcome, module, False, False),))]
    visits = 0
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        visits += 1
        if visits > entry.visited_nodes:
            raise ValueError("Binding traversal exceeds S2 visit ceiling")
        node, scope, conditional, special = item
        body_scope = scope
        if isinstance(node, (ast.With, ast.AsyncWith)):
            result.context_managers.append((node, scope))
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                if isinstance(target, ast.Name):
                    scope.aliases[target.id].append(node.value)
        if _enclosing_function(scope) is None and (
            isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, _DEFS)
            and bool(node.decorator_list)
            or isinstance(node, ast.ClassDef)
            and bool(node.bases or node.keywords)
        ):
            result.initialization_effects.append((node.lineno, node.col_offset))
        if isinstance(node, _DEFS):
            symbol = next(definitions)
            _bind(scope, node.name, node, file, conditional, "definition", symbol)
            body_scope = _Scope(
                scope, "class" if isinstance(node, ast.ClassDef) else "function", symbol
            )
            result.scopes[symbol.symbol_id] = body_scope
            if not isinstance(node, ast.ClassDef):
                args = node.args
                for arg in (
                    *args.posonlyargs,
                    *args.args,
                    *args.kwonlyargs,
                    *((args.vararg,) if args.vararg else ()),
                    *((args.kwarg,) if args.kwarg else ()),
                ):
                    _bind(body_scope, arg.arg, arg, file, False, "parameter")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for _alias in node.names:
                resolved = next(imported)
                occurrence = resolved.occurrence
                if occurrence.wildcard:
                    scope.wildcard = True
                else:
                    _bind(
                        scope,
                        occurrence.bound_name,
                        node,
                        file,
                        conditional,
                        "import",
                        imported=resolved,
                    )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if special:
                # Comprehension iteration variables are local to that expression.
                pass
            else:
                _bind(scope, node.id, node, file, conditional, "assignment_or_deletion")
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _bind(scope, node.name, node, file, True, "exception_binding")
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            _bind(scope, node.name, node, file, True, "pattern_binding")
        elif isinstance(node, ast.MatchMapping) and node.rest:
            _bind(scope, node.rest, node, file, True, "pattern_binding")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            result.unsupported = "global_or_nonlocal_interaction"
        if isinstance(node, ast.NamedExpr) and special:
            result.unsupported = "special_scope_assignment"
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            result.unsupported = "dynamic_attribute_or_container_write"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id
            in {"exec", "eval", "globals", "locals", "setattr", "delattr", "__import__"}
        ):
            result.unsupported = "dynamic_namespace_operation"

        def children(
            node=node,
            scope=scope,
            body_scope=body_scope,
            conditional=conditional,
            special=special,
        ):
            for name, value in ast.iter_fields(node):
                in_body = isinstance(node, _DEFS) and name == "body"
                child_scope = body_scope if in_body else scope
                child_conditional = (
                    False if in_body else conditional or isinstance(node, _CONTROL)
                )
                child_special = (
                    False if in_body else special or isinstance(node, _SPECIAL)
                )
                values = value if isinstance(value, list) else (value,)
                for child in values:
                    if isinstance(child, ast.AST):
                        yield child, child_scope, child_conditional, child_special

        stack.append(children())
    if visits != entry.visited_nodes:
        raise ValueError("Binding traversal disagrees with S2 visit count")
    return result


def _enclosing_function(scope):
    while scope is not None:
        if scope.kind == "function":
            return scope.symbol.symbol_id
        scope = scope.parent
    return None


def _lookup(scope, name):
    """Whole-body locals shadow outer bindings; enclosing classes are skipped."""
    path = []
    while scope is not None:
        path.append(scope)
        if name in scope.bindings:
            return scope, scope.bindings[name], path
        scope = scope.parent
        while scope is not None and scope.kind == "class":
            scope = scope.parent
    return None, (), path


def _stable(bindings):
    return (
        len(bindings) == 1
        and not bindings[0].conditional
        and bindings[0].evidence.kind in {"definition", "import"}
    )


def _answer(call, candidates, reason, evidence=(), selected=None):
    ids = tuple(dict.fromkeys(candidates))
    state = (
        Resolution.RESOLVED
        if selected
        else Resolution.UNCERTAIN
        if ids
        else Resolution.UNRESOLVED
    )
    return CallResolution(
        call, state, selected, () if selected else ids, reason, tuple(evidence)
    )


def _definition_targets(bindings):
    return tuple(binding.symbol.symbol_id for binding in bindings if binding.symbol)


def _import_targets(binding):
    resolved = binding.evidence.import_resolution
    if resolved is None or resolved.member is None:
        return ()
    return tuple(
        candidate.symbol_id
        for candidate in resolved.member.candidates
        if candidate.symbol_id
    )


def _symbol_binding(symbol_id, files, symbols):
    symbol = symbols[symbol_id]
    file = files[symbol.location.file_id]
    for scope in (file.module, *file.scopes.values()):
        for bindings in scope.bindings.values():
            for binding in bindings:
                if binding.symbol and binding.symbol.symbol_id == symbol_id:
                    return file, scope, bindings, binding
    raise ValueError("Candidate has no AST definition binding")


def _known_symbol(symbol_id, files, symbols):
    file, scope, bindings, binding = _symbol_binding(symbol_id, files, symbols)
    stable = (
        _stable(bindings)
        and not binding.node.decorator_list
        and not file.unsupported
        and not scope.wildcard
    )
    return stable, binding.evidence


def _static_method(class_binding, member, file):
    node = class_binding.node
    if not isinstance(node, ast.ClassDef):
        return (), False
    scope = file.scopes[class_binding.symbol.symbol_id]
    bindings = scope.bindings.get(member, ())
    targets = _definition_targets(bindings)
    safe = _stable(bindings) and not (
        node.bases or node.keywords or node.decorator_list
    )
    if safe:
        method = bindings[0].node
        safe = (
            isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
            and len(method.decorator_list) == 1
        )
        if safe:
            decorator = method.decorator_list[0]
            _owner, shadowing, path = _lookup(scope, "staticmethod")
            safe = (
                isinstance(decorator, ast.Name)
                and decorator.id == "staticmethod"
                and not shadowing
                and not any(s.wildcard for s in path)
            )
    return targets, safe


def _resolve_one(call, files, symbols, module_index):
    file = files[call.source_file.file_id]
    scope = file.scopes[call.body_owner.symbol_id] if call.body_owner else file.module
    if call.special_scopes:
        return _answer(call, (), "anonymous_scope_unsupported")
    if call.target_kind is CallTargetKind.COMPLEX:
        return _answer(call, (), "complex_target")
    owner, bindings, path = _lookup(scope, call.target_parts[0])
    evidence = tuple(binding.evidence for binding in bindings)
    candidates = (
        *_definition_targets(bindings),
        *(target for binding in bindings for target in _import_targets(binding)),
    )
    if len(call.target_parts) > 1:
        candidates = tuple(
            target
            for binding in bindings
            if binding.symbol and len(call.target_parts) == 2
            for target in _static_method(binding, call.target_parts[1], file)[0]
        )
    if file.unsupported:
        return _answer(call, candidates, file.unsupported, evidence)
    if not bindings:
        return _answer(call, (), "unknown_or_builtin_target")
    if any(s.wildcard for s in path):
        return _answer(call, candidates, "wildcard_binding_uncertainty", evidence)
    if not _stable(bindings):
        return _answer(call, candidates, "shadowed_conditional_or_rebound", evidence)
    binding = bindings[0]
    # Direct execution uses source order. Deferred lookups get binding candidates
    # here; the final initialization guard checks their invocation contexts.
    deferred_global = owner.kind == "module" and any(s.kind == "function" for s in path)
    if not deferred_global and binding.ready >= (
        call.location.start_line,
        call.start_column,
    ):
        return _answer(call, candidates, "binding_not_established_at_site", evidence)
    if len(call.target_parts) == 1:
        if binding.symbol:
            safe, _ = _known_symbol(binding.symbol.symbol_id, files, symbols)
        else:
            imported = binding.evidence.import_resolution
            safe = (
                imported.member is not None
                and imported.member.state is Resolution.RESOLVED
            )
            if safe and len(candidates) == 1:
                safe, target_evidence = _known_symbol(candidates[0], files, symbols)
                evidence += (target_evidence,)
        if safe and len(candidates) == 1:
            return _answer(call, candidates, "stable_binding", evidence, candidates[0])
        return _answer(call, candidates, "import_or_decorator_uncertainty", evidence)
    # Class-qualified method calls require an explicit supported staticmethod.
    if binding.symbol and len(call.target_parts) == 2:
        targets, safe = _static_method(binding, call.target_parts[1], file)
        if safe:
            return _answer(
                call, targets, "explicit_static_method", evidence, targets[0]
            )
        return _answer(call, targets, "dynamic_receiver_or_descriptor", evidence)
    imported = binding.evidence.import_resolution
    if imported is None:
        return _answer(call, (), "dynamic_receiver")
    # Only one module attribute is supported. Bare dotted imports bind their
    # leading package, so import a.b cannot be treated as an alias for a.b.
    occurrence = imported.occurrence
    if len(call.target_parts) != 2 or imported.module.state is not Resolution.RESOLVED:
        return _answer(call, (), "module_receiver_not_supported", evidence)
    if (
        occurrence.member is None
        and occurrence.alias is None
        and "." in (occurrence.module or "")
    ):
        return _answer(call, (), "dotted_import_binding_unsupported", evidence)
    module_target = imported.module.selected
    if imported.member is not None:
        if (
            imported.member.state is not Resolution.RESOLVED
            or imported.member.selected.symbol_id
        ):
            return _answer(call, (), "dynamic_receiver", evidence)
        module_target = imported.member.selected
    if (
        module_target.source_file is None
        or module_target.state is not SourceState.PARSED
    ):
        return _answer(call, (), "uninspected_module_receiver", evidence)
    target_file = files[module_target.source_file.file_id]
    target_bindings = target_file.module.bindings.get(call.target_parts[1], ())
    targets = _definition_targets(target_bindings)
    export = _export_status(
        module_index, module_target.source_file.file_id, call.target_parts[1]
    )
    if export.symbol_ids is not None:
        targets = tuple(target for target in targets if target in export.symbol_ids)
    evidence += tuple(b.evidence for b in target_bindings)
    safe = (
        _stable(target_bindings)
        and not target_file.module.wildcard
        and not export.uncertain
    )
    if safe and len(targets) == 1:
        safe, _ = _known_symbol(targets[0], files, symbols)
        if safe:
            return _answer(call, targets, "stable_module_member", evidence, targets[0])
    reason = export.reason.value if not targets else "unknown_or_rebound_module_member"
    return _answer(call, targets, reason, evidence)


class _InitializationLimit(RuntimeError):
    """Internal bounded-analysis exhaustion; results must use fallback."""


def _guard_initialization(results, files, symbols, imported, module_index):
    """Propagate earliest possible intra-file initialization invocation points.

    This finite syntactic analysis visits every branch. Unknown calls/effects
    may invoke exposed local functions. Cross-module cycles use fallback rather
    than trying to execute or simulate Python import initialization.
    """
    steps = 0

    def tick():
        nonlocal steps
        steps += 1
        if steps > _INITIALIZATION_ANALYSIS_LIMIT:
            raise _InitializationLimit

    def uncertain(result, reason):
        return _answer(result.occurrence, (result.target_id,), reason, result.bindings)

    try:
        dependencies = {file_id: set() for file_id in files}
        for resolution in imported:
            tick()
            source = resolution.occurrence.location.file_id
            targets = list(resolution.module.candidates)
            if resolution.member is not None:
                targets.extend(resolution.member.candidates)
            for target in targets:
                tick()
                if (
                    target.source_file is not None
                    and target.source_file.file_id in files
                ):
                    dependencies[source].add(target.source_file.file_id)
                # Child imports can run regular parent package initializers.
                parts = target.module_name.split(".")
                for depth in range(1, len(parts)):
                    for parent in module_index.candidates.get(
                        ".".join(parts[:depth]), ()
                    ):
                        tick()
                        if (
                            parent.kind.value == "package"
                            and parent.source_file is not None
                        ):
                            parent_id = parent.source_file.file_id
                            if parent_id != source and parent_id in files:
                                dependencies[source].add(parent_id)
        cyclic = set()
        for source in files:
            pending = sorted(dependencies[source])
            seen = set()
            while pending:
                tick()
                target = pending.pop()
                if target == source:
                    cyclic.add(source)
                    break
                if target not in seen:
                    seen.add(target)
                    pending.extend(sorted(dependencies[target]))

        scopes = {}
        declarations = {}
        callable_scopes = defaultdict(set)
        for file_id, file in files.items():
            for scope in (file.module, *file.scopes.values()):
                for bindings in scope.bindings.values():
                    for binding in bindings:
                        tick()
                        if binding.symbol:
                            declarations[binding.symbol.symbol_id] = (
                                file_id,
                                scope,
                                binding,
                            )
                if scope.kind == "function":
                    function_id = scope.symbol.symbol_id
                    scopes[function_id] = file_id
                    callable_scopes[function_id].add(function_id)
                    parent = scope.parent
                    while parent is not None:
                        tick()
                        if parent.kind == "class":
                            callable_scopes[parent.symbol.symbol_id].add(function_id)
                        parent = parent.parent

        edges = defaultdict(set)
        unknown = set()
        earliest = {}
        queue = deque()

        def seed(function_id, position):
            tick()
            if function_id not in earliest or position < earliest[function_id]:
                earliest[function_id] = position
                queue.append(function_id)

        def expose(file_id, position, module_only):
            for symbol_id, (declared_file, owner, binding) in declarations.items():
                tick()
                if (
                    declared_file == file_id
                    and binding.ready < position
                    and (not module_only or owner.kind == "module")
                ):
                    for function_id in sorted(callable_scopes[symbol_id]):
                        seed(function_id, position)

        all_scopes = {
            symbol_id: scope
            for file in files.values()
            for symbol_id, scope in file.scopes.items()
        }

        def references(expression, scope):
            """Possible declarations through simple aliases, never value evaluation.

            Used only for implicit initialization edges. Public binding and call
            records retain their existing semantics. Cycles use finite worklists.
            """
            pending = [(expression, scope, False)]
            seen = set()
            found = set()
            unsupported = False
            while pending:
                tick()
                value, owner, constructed = pending.pop()
                identity = (
                    ("name", value.id) if isinstance(value, ast.Name) else id(value)
                )
                key = (identity, id(owner), constructed)
                if key in seen:
                    continue
                seen.add(key)
                if isinstance(value, ast.Call):
                    # Only class construction is accepted by the caller. A
                    # factory function's return type is deliberately unknown.
                    pending.append((value.func, owner, True))
                elif isinstance(value, ast.Name):
                    bound_owner, bindings, _ = _lookup(owner, value.id)
                    if not bindings:
                        unsupported = True
                    for binding in bindings:
                        tick()
                        if binding.symbol:
                            found.add(binding.symbol.symbol_id)
                            unsupported |= bool(binding.node.decorator_list) or (
                                constructed
                                and not isinstance(binding.node, ast.ClassDef)
                            )
                        elif binding.evidence.kind == "import":
                            targets = _import_targets(binding)
                            found.update(targets)
                            unsupported |= not bool(targets)
                            if constructed:
                                unsupported |= any(
                                    all_scopes[t].kind != "class" for t in targets
                                )
                        elif bound_owner.aliases.get(value.id):
                            pending.extend(
                                (alias, bound_owner, constructed)
                                for alias in bound_owner.aliases[value.id]
                            )
                        else:
                            unsupported = True
                elif isinstance(value, ast.Attribute) and isinstance(
                    value.value, ast.Name
                ):
                    _, bindings, _ = _lookup(owner, value.value.id)
                    matched = False
                    for binding in bindings:
                        tick()
                        if binding.symbol and binding.symbol.symbol_id in all_scopes:
                            member_scope = all_scopes[binding.symbol.symbol_id]
                            if (
                                member_scope.kind == "class"
                                and value.attr in member_scope.bindings
                            ):
                                pending.append(
                                    (ast.Name(id=value.attr), member_scope, constructed)
                                )
                                matched = True
                    unsupported |= not matched
                else:
                    unsupported = True
            return found, unsupported or not found

        def methods(class_id, names):
            owner = all_scopes.get(class_id)
            if owner is None or owner.kind != "class":
                return set(), True
            declaration = declarations[class_id][2].node
            unsupported = bool(
                declaration.bases or declaration.keywords or declaration.decorator_list
            )
            if names != ("__new__", "__init__") and "__new__" in owner.bindings:
                # __new__ can return another type; do not infer an instance's
                # context protocol solely from the class named in a Call.
                unsupported = True
            targets = set()
            for name in names:
                tick()
                if name not in owner.bindings:
                    continue
                refs, unknown_binding = references(ast.Name(id=name), owner)
                unsupported |= unknown_binding
                for target in refs:
                    tick()
                    if target in scopes:
                        targets.add(target)
                    else:
                        unsupported = True
            return targets, unsupported

        # With/async-with invoke methods even without an explicit source Call.
        # These edges remain private; extraction and occurrence counts do not change.
        for file_id, file in files.items():
            for node, scope in file.context_managers:
                function_id = _enclosing_function(scope)
                position = (node.lineno, node.col_offset)
                names = (
                    ("__aenter__", "__aexit__")
                    if isinstance(node, ast.AsyncWith)
                    else ("__enter__", "__exit__")
                )
                for item in node.items:
                    tick()
                    refs, unsupported = references(item.context_expr, scope)
                    callbacks = set()
                    for target in sorted(refs):
                        targets, unknown_methods = methods(target, names)
                        callbacks.update(targets)
                        unsupported |= unknown_methods
                    for target in sorted(callbacks):
                        if function_id is None:
                            seed(
                                target,
                                position if scopes[target] == file_id else (0, 0),
                            )
                        else:
                            edges[function_id].add(target)
                    if unsupported:
                        if function_id is None:
                            # An unknown factory/decorator can return a closure,
                            # so include available nested declarations as well.
                            expose(file_id, position, False)
                        else:
                            unknown.add(function_id)

        for result in results:
            tick()
            call = result.occurrence
            file_id = call.source_file.file_id
            file = files[file_id]
            scope = (
                file.scopes[call.body_owner.symbol_id]
                if call.body_owner
                else file.module
            )
            function_id = _enclosing_function(scope)
            targets = (result.target_id,) if result.target_id else result.candidate_ids
            local_targets = set()
            known_constructor = False
            unknown_constructor = False
            for target in targets:
                tick()
                if symbols[target].location.file_id == file_id:
                    if all_scopes[target].kind == "class":
                        constructors, unsupported = methods(
                            target, ("__new__", "__init__")
                        )
                        local_targets.update(constructors)
                        known_constructor = True
                        unknown_constructor |= unsupported
                    else:
                        local_targets.update(callable_scopes[target])
            if function_id is None:
                position = (call.location.start_line, call.start_column)
                for target in sorted(local_targets):
                    seed(target, position if scopes[target] == file_id else (0, 0))
                if (
                    (not local_targets and not known_constructor)
                    or unknown_constructor
                    or call.special_scopes
                ):
                    expose(file_id, position, not unknown_constructor)
            else:
                edges[function_id].update(local_targets)
                if (
                    (not local_targets and not known_constructor)
                    or unknown_constructor
                    or call.special_scopes
                ):
                    unknown.add(function_id)
        for file_id, file in files.items():
            for position in file.initialization_effects:
                expose(file_id, position, True)
        while queue:
            tick()
            function_id = queue.popleft()
            position = earliest[function_id]
            for target in sorted(edges[function_id]):
                seed(
                    target,
                    position if scopes[target] == scopes[function_id] else (0, 0),
                )
            if function_id in unknown:
                expose(scopes[function_id], position, False)

        guarded = []
        for result in results:
            tick()
            if result.state is not Resolution.RESOLVED:
                guarded.append(result)
                continue
            call = result.occurrence
            file_id = call.source_file.file_id
            file = files[file_id]
            scope = (
                file.scopes[call.body_owner.symbol_id]
                if call.body_owner
                else file.module
            )
            function_id = _enclosing_function(scope)
            owner, bindings, _path = _lookup(scope, call.target_parts[0])
            deferred = function_id is not None and owner is file.module
            target_file = symbols[result.target_id].location.file_id
            if (
                deferred
                and file_id in cyclic
                or target_file != file_id
                and target_file in cyclic
            ):
                guarded.append(
                    uncertain(result, "circular_import_initialization_unsupported")
                )
            elif (
                deferred
                and function_id in earliest
                and bindings[0].ready >= earliest[function_id]
            ):
                guarded.append(
                    uncertain(result, "binding_unavailable_during_initialization")
                )
            else:
                guarded.append(result)
        return tuple(guarded)
    except _InitializationLimit:
        return tuple(
            uncertain(result, "initialization_analysis_limit")
            if result.state is Resolution.RESOLVED
            else result
            for result in results
        )


def resolve_calls(
    parsed: SnapshotParseResult,
    calls: SnapshotCalls,
    symbols: SnapshotSymbols,
    imports: SnapshotImportResult,
    module_index: ModuleIndex,
) -> tuple[CallResolution, ...]:
    """Resolve a static subset using the original paired S1/S2/S3/S4 records.

    Rebuild and compare inventories before returning any results. This checks
    structural consistency, while trusting original source maps and unmodified
    ASTs. Visible initialization invocations receive a bounded availability
    analysis. Other deferred uses assume completed stable module initialization.
    External monkey patching, import hooks and asynchronous mutation remain
    unsupported; cross-module initialization cycles use conservative fallback.
    Anonymous scopes, dynamic receivers and namespace operations use fallback.
    """
    if (
        not isinstance(calls, SnapshotCalls)
        or not isinstance(symbols, SnapshotSymbols)
        or not isinstance(imports, SnapshotImportResult)
        or not isinstance(module_index, ModuleIndex)
    ):
        raise TypeError("Expected paired call, symbol, import and module inventories")
    if (
        calls != extract_snapshot_calls(parsed)
        or symbols != extract_snapshot_symbols(parsed)
        or imports != extract_snapshot_imports(parsed)
    ):
        raise ValueError("Call, symbol or import inventory disagrees with retained AST")
    rebuilt = build_module_index(
        imports, symbols, ModuleIndexPolicy(module_index.source_roots)
    )
    if module_index != rebuilt:
        raise ValueError("Module index disagrees with pinned inventories")
    resolved_imports = resolve_imports(imports, module_index)
    by_file = defaultdict(list)
    for resolved in resolved_imports:
        by_file[resolved.occurrence.location.file_id].append(resolved)
    files = {
        entry.parsed.source_file.file_id: _file_bindings(
            entry, by_file[entry.parsed.source_file.file_id]
        )
        for entry in parsed.files
        if isinstance(entry, ObservationResult)
    }
    results = tuple(
        _resolve_one(call, files, symbols.symbols, module_index)
        for call in calls.occurrences
    )
    results = _guard_initialization(
        results, files, symbols.symbols, resolved_imports, module_index
    )
    for result in results:
        for target in (
            *result.candidate_ids,
            *((result.target_id,) if result.target_id else ()),
        ):
            if target not in symbols.symbols:
                raise ValueError("Call target absent from pinned symbol inventory")
    return results
