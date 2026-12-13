"""Detached graph-evidence/1 records and public producer/encoding entry points.

Configuration validates explicit declarations, not historical invocation or
semantic authenticity. Shared validators remain authoritative at conversions.
"""

import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from functools import cache
from typing import (
    ClassVar,
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
    get_type_hints,
)

from pydantic import BaseModel

from src.ingestion.snapshot import BlobLimits, DiscoveryPolicy, IngestionPolicy
from src.knowledge_graph.conditions import ConditionPolicy
from src.knowledge_graph.graph_snapshot import GraphSnapshot
from src.parsing._ast_worker import _TYPES, _field_specs
from src.parsing.calls import CallTargetKind
from src.parsing.module_resolution import (
    MemberTargetKind,
    ModuleIndexPolicy,
    ModuleKind,
    ResolutionDecision,
    ResolutionReason,
    SourceState,
)
from src.parsing.python_ast import SnapshotParsePolicy, SnapshotParseResult
from src.schemas.code import BranchKind, CodeSymbol, ExecutionCondition, SymbolKind
from src.schemas.graph import (
    GraphNode,
    GraphRelationship,
    NodeKind,
    RelationKind,
    Resolution,
)
from src.schemas.repository import CommitRef, SourceFile, SourceID, SourceLocation

K = TypeVar("K", bound=str)
V = TypeVar("V")


def _text(value):
    if type(value) is not str:
        raise TypeError("Expected an exact string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("Expected Unicode scalar values") from error


def _tuple(value, size=None):
    if type(value) is not tuple or (size is not None and len(value) != size):
        raise TypeError("Expected an exact tuple with the required length")


@cache
def _hints(cls):
    return get_type_hints(cls)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class FrozenMap(Mapping[K, V], Generic[K, V]):
    """Owning immutable string-key mapping, iterated in UTF-8 key order.

    Copies nested mappings and list/tuple boundaries. Only scalar values, the
    approved enums and this module's validated records are admitted. Lookup is
    linear; these foundation/configuration maps are small, not graph indexes.
    """

    _items: tuple[tuple[str, V], ...]

    def __init__(self, values: Mapping[str, V]):
        if not isinstance(values, Mapping):
            raise TypeError("Expected a mapping")
        copied = _freeze_mapping(values, set())
        object.__setattr__(self, "_items", copied)

    def __getitem__(self, key: str) -> V:
        for name, value in self._items:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self):
        return hash(self._items)


def _freeze_mapping(value, active):
    if id(value) in active:
        raise ValueError("Cyclic containers are unsupported")
    active.add(id(value))
    try:
        items = []
        seen = set()
        for key in value:
            _text(key)
            if key in seen:
                raise ValueError("Duplicate mapping key")
            seen.add(key)
            items.append((key, _freeze(value[key], active)))
        return tuple(sorted(items, key=lambda item: item[0].encode("utf-8")))
    finally:
        active.remove(id(value))


def _freeze(value, active):
    if type(value) is str:
        _text(value)
        return value
    if value is None or type(value) in (
        bool,
        int,
        SymbolKind,
        NodeKind,
        BranchKind,
        CallTargetKind,
        RelationKind,
        ModuleKind,
        MemberTargetKind,
        SourceState,
        Resolution,
        ResolutionReason,
    ):
        return value
    # Already validated structural nodes contain only immutable owned fields.
    # Sharing them avoids recursively rebuilding every subtree at every parent.
    if type(value) is ASTNodeV1:
        return value
    if isinstance(value, Mapping):
        result = object.__new__(FrozenMap)
        object.__setattr__(result, "_items", _freeze_mapping(value, active))
        return result
    if type(value) in (tuple, list):
        if id(value) in active:
            raise ValueError("Cyclic containers are unsupported")
        active.add(id(value))
        try:
            return tuple(_freeze(item, active) for item in value)
        finally:
            active.remove(id(value))
    if type(value) in _RECORD_TYPES:
        return _copy(value)
    raise TypeError("Unsupported immutable foundation value")


def _copy(value):
    return type(value)(**{f.name: getattr(value, f.name) for f in fields(value)})


def _strict_scalar(value, expected):
    if type(value) is not expected:
        raise TypeError(f"Expected exact {expected.__name__}")
    if expected is str:
        _text(value)


class _SharedValue:
    __slots__ = ()
    _shared_type: ClassVar[type[BaseModel]]

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            expected = _hints(type(self))[field.name]
            # SourceID is Annotated[str, ...]; its validator is the shared model.
            if field.name in {"file_id", "symbol_id", "node_id"}:
                expected = str
            _strict_scalar(value, expected)
            if isinstance(value, _SharedValue):
                object.__setattr__(self, field.name, _copy(value))
        _make_shared(self)

    @classmethod
    def from_shared(cls, value):
        """Revalidate declared fields, rejecting model_construct/copy bypasses."""
        if type(value) is not cls._shared_type:
            raise TypeError(f"Expected exact {cls._shared_type.__name__}")
        args = {}
        for field in fields(cls):
            item = getattr(value, field.name)
            expected = _hints(cls)[field.name]
            if isinstance(expected, type) and issubclass(expected, _SharedValue):
                item = expected.from_shared(item)
            args[field.name] = item
        return cls(**args)

    def to_shared(self):
        """Return fresh shared models, including fresh nested shared records."""
        return _make_shared(_copy(self))


def _make_shared(value):
    return value._shared_type(
        **{
            field.name: (_make_shared(item) if isinstance(item, _SharedValue) else item)
            for field in fields(value)
            for item in (getattr(value, field.name),)
        }
    )


@dataclass(frozen=True, slots=True)
class RevisionV1(_SharedValue):
    repo_id: str
    commit: str
    _shared_type = CommitRef


@dataclass(frozen=True, slots=True)
class LocationV1(_SharedValue):
    file_id: SourceID
    start_line: int
    end_line: int
    _shared_type = SourceLocation


@dataclass(frozen=True, slots=True)
class FileV1(_SharedValue):
    file_id: SourceID
    revision: RevisionV1
    path: str
    line_count: int
    _shared_type = SourceFile


@dataclass(frozen=True, slots=True)
class SymbolV1(_SharedValue):
    symbol_id: SourceID
    qualified_name: str
    kind: SymbolKind
    location: LocationV1
    _shared_type = CodeSymbol


@dataclass(frozen=True, slots=True)
class NodeV1(_SharedValue):
    node_id: SourceID
    kind: NodeKind
    _shared_type = GraphNode


@dataclass(frozen=True, slots=True)
class ExecutionConditionV1(_SharedValue):
    expression: str
    branch: BranchKind
    location: LocationV1
    _shared_type = ExecutionCondition


def _strings(value, *, nonempty=False):
    _tuple(value)
    for item in value:
        _text(item)
    if len(set(value)) != len(value) or (nonempty and not value):
        raise ValueError("Expected distinct strings and required membership")
    return tuple(sorted(value, key=lambda item: item.encode("utf-8")))


class _PolicyValue:
    __slots__ = ()

    def __post_init__(self):
        for field in fields(self):
            if field.name == "excluded_directories":
                object.__setattr__(
                    self, field.name, _strings(self.excluded_directories)
                )
            else:
                _strict_scalar(
                    getattr(self, field.name), _hints(type(self))[field.name]
                )
        self.to_policy()


@dataclass(frozen=True, slots=True)
class IngestionConfigV1(_PolicyValue):
    excluded_directories: tuple[str, ...]
    discovery_max_output_bytes: int
    discovery_max_entries: int
    blob_max_bytes: int
    max_eligible_files: int
    max_source_bytes: int
    skip_unsupported: bool

    def to_policy(self) -> IngestionPolicy:
        return IngestionPolicy(
            DiscoveryPolicy(
                frozenset(self.excluded_directories),
                self.discovery_max_output_bytes,
                self.discovery_max_entries,
            ),
            BlobLimits(self.blob_max_bytes),
            self.max_eligible_files,
            self.max_source_bytes,
            self.skip_unsupported,
        )

    @classmethod
    def from_policy(cls, policy: IngestionPolicy):
        if type(policy) is not IngestionPolicy:
            raise TypeError("Expected exact IngestionPolicy")
        if (
            type(policy.discovery) is not DiscoveryPolicy
            or type(policy.blob_limits) is not BlobLimits
        ):
            raise TypeError("Expected declared nested ingestion policies")
        if type(policy.discovery.excluded_directories) is not frozenset:
            raise TypeError("Expected frozen directory exclusions")
        return cls(
            tuple(policy.discovery.excluded_directories),
            policy.discovery.max_output_bytes,
            policy.discovery.max_entries,
            policy.blob_limits.max_bytes,
            policy.max_eligible_files,
            policy.max_source_bytes,
            policy.skip_unsupported,
        )


@dataclass(frozen=True, slots=True)
class ParsingConfigV1(_PolicyValue):
    max_characters: int
    max_nodes: int
    max_depth: int
    max_files: int
    max_total_characters: int
    max_retained_nodes: int
    max_retained_observations: int

    def to_policy(self) -> SnapshotParsePolicy:
        return SnapshotParsePolicy(
            **{f.name: getattr(self, f.name) for f in fields(self)}
        )

    @classmethod
    def from_policy(cls, policy: SnapshotParsePolicy):
        if type(policy) is not SnapshotParsePolicy:
            raise TypeError("Expected exact SnapshotParsePolicy")
        return cls(**{f.name: getattr(policy, f.name) for f in fields(cls)})


@dataclass(frozen=True, slots=True)
class ConditionConfigV1(_PolicyValue):
    max_nodes: int
    max_depth: int
    max_guard_entries: int
    max_characters: int

    def to_policy(self) -> ConditionPolicy:
        return ConditionPolicy(**{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def from_policy(cls, policy: ConditionPolicy):
        if type(policy) is not ConditionPolicy:
            raise TypeError("Expected exact ConditionPolicy")
        return cls(**{f.name: getattr(policy, f.name) for f in fields(cls)})


@dataclass(frozen=True, slots=True)
class ParserRuntimeV1:
    implementation: str
    version: tuple[int, int, int]
    feature_version: tuple[int, int]
    worker_protocol: str

    def __post_init__(self):
        _text(self.implementation)
        _text(self.worker_protocol)
        _tuple(self.version, 3)
        _tuple(self.feature_version, 2)
        for item in (*self.version, *self.feature_version):
            _strict_scalar(item, int)
            if item < 0:
                raise ValueError("Invalid runtime version component")
        if (
            self.implementation != "cpython"
            or self.version[:2] != (3, 11)
            or self.feature_version != (3, 11)
            or self.worker_protocol != "CVA1"
        ):
            raise ValueError("Unsupported parser runtime/profile or worker protocol")


# Accepted policy names are pinned here; no retrieval/chunker/EERE versions belong
# in the producer. These identify a contract profile, not implemented extraction.
SUPPORTED_PRODUCER_VERSIONS = FrozenMap(
    {
        "graph_producer": "codeveridra.graph-evidence/1",
        "callee_selector": "python311-callee-ast/1",
        "condition_evidence": "python311-if-header-evidence/1",
        "context_policy": "graph-evidence-initial-contexts/1",
        "python_ast_profile": "cpython-3.11-ast/1",
    }
)


@dataclass(frozen=True, slots=True)
class ProducerConfigV1:
    """Explicit effective settings; validation cannot authenticate their history."""

    versions: FrozenMap[str, str]
    implementation_commit: str
    runtime: ParserRuntimeV1
    ingestion: IngestionConfigV1
    parsing: ParsingConfigV1
    conditions: ConditionConfigV1
    module_source_roots: tuple[str, ...]

    def __post_init__(self):
        versions = FrozenMap(self.versions)
        if versions != SUPPORTED_PRODUCER_VERSIONS:
            raise ValueError("Missing, unknown or unsupported producer policy version")
        object.__setattr__(self, "versions", versions)
        _text(self.implementation_commit)
        CommitRef(repo_id="graph-producer", commit=self.implementation_commit)
        for name, cls in (
            ("runtime", ParserRuntimeV1),
            ("ingestion", IngestionConfigV1),
            ("parsing", ParsingConfigV1),
            ("conditions", ConditionConfigV1),
        ):
            value = getattr(self, name)
            _strict_scalar(value, cls)
            object.__setattr__(self, name, _copy(value))
        roots = _strings(self.module_source_roots, nonempty=True)
        ModuleIndexPolicy(roots)
        object.__setattr__(self, "module_source_roots", roots)


RelationshipIdentity: TypeAlias = tuple[RelationKind, SourceID, int | SourceID]


def validate_relationship_identity_v1(value: RelationshipIdentity) -> None:
    _tuple(value, 3)
    kind, file_id, occurrence = value
    _strict_scalar(kind, RelationKind)
    LocationV1(file_id, 1, 1)
    if kind is RelationKind.DEFINES:
        NodeV1(occurrence, NodeKind.SYMBOL)
    else:
        _strict_scalar(occurrence, int)
        if occurrence < 0:
            raise ValueError("Negative native occurrence ordinal")


@dataclass(frozen=True, slots=True)
class ByteSpanV1:
    file_id: SourceID
    start_line: int
    start_byte_column: int
    end_line: int
    end_byte_column: int

    def __post_init__(self):
        for name in ("start_line", "start_byte_column", "end_line", "end_byte_column"):
            _strict_scalar(getattr(self, name), int)
        if self.start_byte_column < 0 or self.end_byte_column < 0:
            raise ValueError("Negative byte column")
        if (self.end_line, self.end_byte_column) <= (
            self.start_line,
            self.start_byte_column,
        ):
            raise ValueError("Empty or reversed byte span")
        self.to_location()

    def to_location(self) -> LocationV1:
        end = self.end_line - int(
            self.end_line > self.start_line and self.end_byte_column == 0
        )
        return LocationV1(self.file_id, self.start_line, end)


@dataclass(frozen=True, slots=True)
class SourceFragmentV1:
    span: ByteSpanV1
    text: str

    def __post_init__(self):
        from io import StringIO

        _strict_scalar(self.span, ByteSpanV1)
        object.__setattr__(self, "span", _copy(self.span))
        _text(self.text)
        if not self.text or "\x00" in self.text:
            raise ValueError("Empty or invalid source fragment")
        with StringIO(self.text, newline="") as stream:
            lines = stream.readlines()
        breaks = self.text.count("\r") + self.text.count("\n") - self.text.count("\r\n")
        if self.text.endswith(("\r", "\n")):
            column = 0
        else:
            column = len(lines[-1].encode("utf-8"))
            if breaks == 0:
                column += self.span.start_byte_column
        if (self.span.start_line + breaks, column) != (
            self.span.end_line,
            self.span.end_byte_column,
        ):
            raise ValueError("Fragment extent disagrees with byte span")


def _ast_field_value(value, spec):
    """Apply the worker's CPython ASDL type conventions to immutable values."""
    import ast

    from src.knowledge_graph.consumer_serialization import decode_atom_v1

    if value is None and spec.endswith("?"):
        return
    spec = spec.removesuffix("?")
    if spec in ("constant", "identifier", "string", "int"):
        decoded = decode_atom_v1(value)
        if spec == "constant":
            return
        if type(decoded) is not (int if spec == "int" else str):
            raise TypeError("AST primitive field type disagrees with profile")
    elif type(value) is not ASTNodeV1 or not issubclass(
        _TYPES[value.node], getattr(ast, spec)
    ):
        raise TypeError("AST child field type disagrees with profile")


@dataclass(frozen=True, slots=True)
class ASTNodeV1:
    node: str
    fields: "FrozenMap[str, ASTValueV1]"

    def __post_init__(self):
        _text(self.node)
        if sys.version_info[:2] != (3, 11) or self.node not in _TYPES:
            raise ValueError("Unsupported Python 3.11 AST node")
        values = FrozenMap(self.fields)
        specs = _field_specs(_TYPES[self.node])
        if set(values) != {name for _, name in specs}:
            raise ValueError("Missing or unknown structural AST fields")
        for spec, name in specs:
            value = values[name]
            if spec.endswith("*"):
                _tuple(value)
                item_spec = spec[:-1]
                if (self.node, name) in (
                    ("Dict", "keys"),
                    ("arguments", "kw_defaults"),
                ):
                    item_spec += "?"
                for item in value:
                    _ast_field_value(item, item_spec)
            else:
                _ast_field_value(value, spec)
        object.__setattr__(self, "fields", values)

    def to_value(self) -> FrozenMap[str, object]:
        """Typed projection for the unchanged foundational canonical writer."""

        def project(value):
            if type(value) is ASTNodeV1:
                return _owned_map(
                    (
                        ("node", value.node),
                        (
                            "fields",
                            _owned_map(
                                (key, project(item))
                                for key, item in value.fields.items()
                            ),
                        ),
                    )
                )
            if type(value) is tuple:
                return tuple(project(item) for item in value)
            return value

        try:
            return project(self)
        except RecursionError as error:
            raise ValueError(
                "Structural AST projection exceeds recursion limits"
            ) from error


ASTValueV1: TypeAlias = (
    ASTNodeV1 | None | bool | FrozenMap[str, object] | tuple["ASTValueV1", ...]
)


def _owned_map(items):
    """Internal projection of already validated immutable keys/values only."""
    value = object.__new__(FrozenMap)
    object.__setattr__(
        value, "_items", tuple(sorted(items, key=lambda item: item[0].encode("utf-8")))
    )
    return value


def structural_target_v1(node: ASTNodeV1) -> tuple[CallTargetKind, tuple[str, ...]]:
    from src.knowledge_graph.consumer_serialization import decode_atom_v1

    parts = []
    while node.node == "Attribute":
        parts.append(decode_atom_v1(node.fields["attr"]))
        node = node.fields["value"]
    if node.node == "Name":
        parts.append(decode_atom_v1(node.fields["id"]))
        return (
            CallTargetKind.ATTRIBUTE if len(parts) > 1 else CallTargetKind.NAME,
            tuple(reversed(parts)),
        )
    return CallTargetKind.COMPLEX, ()


@dataclass(frozen=True, slots=True)
class CalleeSelectorV1:
    policy: str
    text: str
    target_kind: CallTargetKind
    target_parts: tuple[str, ...]
    target_node_kind: str
    structural_ast: ASTNodeV1

    def __post_init__(self):
        _text(self.policy)
        _text(self.text)
        _text(self.target_node_kind)
        _strict_scalar(self.target_kind, CallTargetKind)
        _tuple(self.target_parts)
        for part in self.target_parts:
            _text(part)
            if not part.isidentifier():
                raise ValueError("Invalid semantic identifier part")
        _strict_scalar(self.structural_ast, ASTNodeV1)
        object.__setattr__(self, "structural_ast", _copy(self.structural_ast))
        if self.policy != "python311-callee-ast/1" or not self.text.strip():
            raise ValueError("Unsupported selector policy or empty selector")
        if self.structural_ast.node != self.target_node_kind or structural_target_v1(
            self.structural_ast
        ) != (self.target_kind, self.target_parts):
            raise ValueError("Selector category or parts contradict AST structure")


@dataclass(frozen=True, slots=True)
class CallEvidenceV1:
    identity: RelationshipIdentity
    source: SourceFragmentV1
    callee: SourceFragmentV1
    selector: CalleeSelectorV1

    def __post_init__(self):
        validate_relationship_identity_v1(self.identity)
        if self.identity[0] is not RelationKind.CALLS:
            raise ValueError("Call evidence requires a native CALLS identity")
        for name, cls in (
            ("source", SourceFragmentV1),
            ("callee", SourceFragmentV1),
            ("selector", CalleeSelectorV1),
        ):
            _strict_scalar(getattr(self, name), cls)
            object.__setattr__(self, name, _copy(getattr(self, name)))
        call, callee = self.source.span, self.callee.span
        if (
            self.identity[1] != call.file_id
            or callee.file_id != call.file_id
            or not (
                (call.start_line, call.start_byte_column)
                <= (callee.start_line, callee.start_byte_column)
                and (callee.end_line, callee.end_byte_column)
                <= (call.end_line, call.end_byte_column)
            )
        ):
            raise ValueError("Callee span or native identity disagrees with call")
        from io import StringIO

        with StringIO(self.source.text, newline="") as stream:
            lines = tuple(line.encode("utf-8") for line in stream.readlines())

        def offset(line, column):
            index = line - call.start_line
            adjusted = column - (call.start_byte_column if index == 0 else 0)
            if index == len(lines) and column == 0:
                return sum(map(len, lines))
            if not 0 <= index < len(lines) or not 0 <= adjusted <= len(
                lines[index].rstrip(b"\r\n")
            ):
                raise ValueError("Callee byte columns exceed call fragment")
            return sum(map(len, lines[:index])) + adjusted

        first = offset(callee.start_line, callee.start_byte_column)
        last = offset(callee.end_line, callee.end_byte_column)
        if b"".join(lines)[first:last].decode("utf-8") != self.callee.text:
            raise ValueError("Callee fragment differs from complete call source")


ConditionIdentity: TypeAlias = tuple[SourceID, int]


def validate_condition_identity_v1(value: ConditionIdentity) -> None:
    _tuple(value, 2)
    LocationV1(value[0], 1, 1)
    _strict_scalar(value[1], int)
    if value[1] < 0:
        raise ValueError("Negative native condition ordinal")


def _header_fragment(header, keyword):
    _strict_scalar(header, SourceFragmentV1)
    checked = _copy(header)
    if not checked.text.startswith(keyword) or not checked.text.endswith(":"):
        raise ValueError("Header must span the declared keyword through colon")
    suffix = checked.text[len(keyword) :]
    if not suffix or ("a" + suffix[0]).isidentifier():
        raise ValueError("Header keyword has no lexical boundary")
    return checked


@dataclass(frozen=True, slots=True)
class ConditionSyntaxV1:
    identity: ConditionIdentity
    node_ordinal: int
    ast_expression: SourceFragmentV1
    header_keyword: str
    header: SourceFragmentV1

    def __post_init__(self):
        validate_condition_identity_v1(self.identity)
        _strict_scalar(self.node_ordinal, int)
        _text(self.header_keyword)
        if self.node_ordinal < 0 or self.header_keyword not in ("if", "elif"):
            raise ValueError("Invalid condition node ordinal or header keyword")
        _strict_scalar(self.ast_expression, SourceFragmentV1)
        expression = _copy(self.ast_expression)
        header = _header_fragment(self.header, self.header_keyword)
        a, b = expression.span, header.span
        if (
            self.identity[0] != a.file_id
            or a.file_id != b.file_id
            or not (
                (b.start_line, b.start_byte_column)
                <= (a.start_line, a.start_byte_column)
                and (a.end_line, a.end_byte_column) < (b.end_line, b.end_byte_column)
            )
        ):
            raise ValueError(
                "Condition expression/header ownership or containment disagrees"
            )
        object.__setattr__(self, "ast_expression", expression)
        object.__setattr__(self, "header", header)


@dataclass(frozen=True, slots=True)
class TransitionEvidenceV1:
    from_condition: ConditionIdentity
    keyword: str
    next_condition: ConditionIdentity | None
    header: SourceFragmentV1

    def __post_init__(self):
        validate_condition_identity_v1(self.from_condition)
        _text(self.keyword)
        if self.keyword not in ("elif", "else"):
            raise ValueError("Unsupported branch transition keyword")
        header = _header_fragment(self.header, self.keyword)
        if header.span.file_id != self.from_condition[0]:
            raise ValueError("Cross-file transition header")
        if self.keyword == "elif":
            validate_condition_identity_v1(self.next_condition)
            if (
                self.next_condition[0] != self.from_condition[0]
                or self.next_condition[1] <= self.from_condition[1]
            ):
                raise ValueError("Invalid elif next-condition identity")
        elif self.next_condition is not None:
            raise ValueError("Else transition cannot reference a next condition")
        object.__setattr__(self, "header", header)


@dataclass(frozen=True, slots=True)
class GuardEvidenceV1:
    condition: ConditionIdentity
    branch: BranchKind
    transition: TransitionEvidenceV1 | None

    def __post_init__(self):
        validate_condition_identity_v1(self.condition)
        _strict_scalar(self.branch, BranchKind)
        if self.transition is not None:
            _strict_scalar(self.transition, TransitionEvidenceV1)
            if (
                self.branch is not BranchKind.IF_FALSE
                or self.transition.from_condition != self.condition
            ):
                raise ValueError("Transition contradicts guard condition/polarity")
            object.__setattr__(self, "transition", _copy(self.transition))


_PRODUCER_LIMITATIONS = frozenset(
    {
        "anonymous_scope",
        "loop",
        "exception",
        "match",
        "short_circuit",
        "conditional_expression",
        "implicit_protocol",
    }
)
_VERIFICATION_LIMITATIONS = _PRODUCER_LIMITATIONS | {
    "condition_test",
    "class_body",
    "assert_expression",
    "chained_comparison",
}


@dataclass(frozen=True, slots=True)
class ContextEvidenceV1:
    node_ordinal: int
    node_kind: str
    source_span: ByteSpanV1
    lexical_owner_id: SourceID | None
    body_owner_id: SourceID | None
    definition_field: str | None
    execution_context: str
    lexical_guards: tuple[GuardEvidenceV1, ...]
    execution_guards: tuple[GuardEvidenceV1, ...] | None
    producer_limitations: tuple[str, ...]
    verification_limitations: tuple[str, ...]

    def __post_init__(self):
        import ast

        _strict_scalar(self.node_ordinal, int)
        _text(self.node_kind)
        _text(self.execution_context)
        if (
            self.node_ordinal < 0
            or self.node_kind not in _TYPES
            or not issubclass(_TYPES[self.node_kind], (ast.stmt, ast.expr))
        ):
            raise ValueError("Invalid context node kind/ordinal")
        _strict_scalar(self.source_span, ByteSpanV1)
        object.__setattr__(self, "source_span", _copy(self.source_span))
        for owner in (self.lexical_owner_id, self.body_owner_id):
            if owner is not None:
                NodeV1(owner, NodeKind.SYMBOL)
        if self.definition_field is not None:
            _text(self.definition_field)
        for name in ("lexical_guards", "execution_guards"):
            guards = getattr(self, name)
            if guards is None and name == "execution_guards":
                continue
            _tuple(guards)
            previous = -1
            for guard in guards:
                _strict_scalar(guard, GuardEvidenceV1)
                if (
                    guard.condition[0] != self.source_span.file_id
                    or guard.condition[1] <= previous
                ):
                    raise ValueError(
                        "Cross-file, duplicate or unordered context guards"
                    )
                previous = guard.condition[1]
            object.__setattr__(self, name, tuple(_copy(g) for g in guards))
        if self.execution_guards is not None and any(
            g not in self.lexical_guards for g in self.execution_guards
        ):
            raise ValueError(
                "Execution guards must retain their lexical guard references"
            )
        for name, allowed in (
            ("producer_limitations", _PRODUCER_LIMITATIONS),
            ("verification_limitations", _VERIFICATION_LIMITATIONS),
        ):
            codes = _strings(getattr(self, name))
            if set(codes) - allowed:
                raise ValueError("Unknown context limitation code")
            object.__setattr__(self, name, codes)
        if self.execution_context not in {
            "module",
            "function_body",
            "class_body",
            "unsupported_anonymous_scope",
        }:
            raise ValueError("Unknown execution context")
        if (self.execution_guards is None) != (
            self.execution_context == "unsupported_anonymous_scope"
        ):
            raise ValueError("Unknown-versus-empty execution context mismatch")
        if self.execution_context == "module" and self.body_owner_id is not None:
            raise ValueError("Module context cannot have a body symbol owner")
        if (
            self.execution_context in {"function_body", "class_body"}
            and self.body_owner_id is None
        ):
            raise ValueError("Definition body context requires an owner")
        needed = {
            "class_body": "class_body",
            "unsupported_anonymous_scope": "anonymous_scope",
        }.get(self.execution_context)
        if needed is not None and needed not in self.verification_limitations:
            raise ValueError(
                "Unsupported execution context requires an explicit limitation"
            )


def _source_id(value):
    NodeV1(value, NodeKind.FILE)


def _optional_text(value):
    if value is not None:
        _text(value)


def _candidate_path(module_name, root, path):
    _text(module_name)
    _text(root)
    _text(path)
    if not module_name or any(
        not part.isidentifier() for part in module_name.split(".")
    ):
        raise ValueError("Invalid semantic module name")
    ModuleIndexPolicy((root,))
    SourceFile.check_path(path)
    if root and not path.startswith(root + "/"):
        raise ValueError("Module path is outside its source root")


@dataclass(frozen=True, slots=True)
class ModuleCandidateV1:
    module_name: str
    kind: ModuleKind
    source_root: str
    path: str
    source_file_id: SourceID | None
    state: SourceState
    reason_code: str | None
    package_chain_complete: bool

    def __post_init__(self):
        _candidate_path(self.module_name, self.source_root, self.path)
        _strict_scalar(self.kind, ModuleKind)
        _strict_scalar(self.state, SourceState)
        _strict_scalar(self.package_chain_complete, bool)
        _optional_text(self.reason_code)
        if self.source_file_id is not None:
            _source_id(self.source_file_id)
        if (self.source_file_id is not None) != (
            self.state in (SourceState.PARSED, SourceState.REJECTED)
        ):
            raise ValueError("Module source availability disagrees with state")
        if (self.kind is ModuleKind.NAMESPACE_PACKAGE) != (
            self.state is SourceState.NAMESPACE_UNSUPPORTED
        ):
            raise ValueError("Namespace module kind/state disagreement")


@dataclass(frozen=True, slots=True)
class MemberCandidateV1:
    name: str
    kind: MemberTargetKind
    module_name: str
    source_root: str
    path: str
    source_file_id: SourceID | None
    symbol_id: SourceID | None
    state: SourceState

    def __post_init__(self):
        _text(self.name)
        if not self.name.isidentifier():
            raise ValueError("Invalid imported member name")
        _candidate_path(self.module_name, self.source_root, self.path)
        _strict_scalar(self.kind, MemberTargetKind)
        _strict_scalar(self.state, SourceState)
        for value in (self.source_file_id, self.symbol_id):
            if value is not None:
                _source_id(value)
        if (self.source_file_id is not None) != (
            self.state in (SourceState.PARSED, SourceState.REJECTED)
        ):
            raise ValueError("Member source availability disagrees with state")
        if (self.symbol_id is not None) != (self.kind is MemberTargetKind.SYMBOL):
            raise ValueError("Member kind disagrees with symbol identity")
        if (
            self.kind is MemberTargetKind.SYMBOL
            and self.state is not SourceState.PARSED
        ):
            raise ValueError("Member symbol requires parsed source")
        if (self.kind is MemberTargetKind.NAMESPACE_PACKAGE) != (
            self.state is SourceState.NAMESPACE_UNSUPPORTED
        ):
            raise ValueError("Namespace member kind/state disagreement")


T = TypeVar("T", ModuleCandidateV1, MemberCandidateV1)


@dataclass(frozen=True, slots=True)
class NativeImportDecisionV1(Generic[T]):
    state: Resolution
    selected: T | None
    candidates: tuple[T, ...]
    reason: ResolutionReason
    external_possible: bool

    def __post_init__(self):
        _strict_scalar(self.state, Resolution)
        _strict_scalar(self.reason, ResolutionReason)
        _strict_scalar(self.external_possible, bool)
        _tuple(self.candidates)
        for value in (
            *self.candidates,
            *((self.selected,) if self.selected is not None else ()),
        ):
            if type(value) not in (ModuleCandidateV1, MemberCandidateV1):
                raise TypeError("Expected native module/member candidates")
        types = {type(value) for value in self.candidates}
        if len(types) > 1 or (
            self.selected is not None and types and type(self.selected) not in types
        ):
            raise TypeError("Mixed native candidate types")
        ResolutionDecision(
            self.state,
            self.selected,
            self.candidates,
            self.reason,
            self.external_possible,
        )
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Duplicate native import candidates")
        object.__setattr__(
            self,
            "selected",
            _copy(self.selected) if self.selected is not None else None,
        )
        object.__setattr__(self, "candidates", tuple(_copy(v) for v in self.candidates))


@dataclass(frozen=True, slots=True)
class NativeImportResolutionV1:
    target_module: str | None
    module: NativeImportDecisionV1[ModuleCandidateV1]
    member: NativeImportDecisionV1[MemberCandidateV1] | None
    relative_contexts: tuple[str, ...]

    def __post_init__(self):
        _optional_text(self.target_module)
        for name, expected in (
            ("module", ModuleCandidateV1),
            ("member", MemberCandidateV1),
        ):
            decision = getattr(self, name)
            if decision is None and name == "member":
                continue
            _strict_scalar(decision, NativeImportDecisionV1)
            if any(type(c) is not expected for c in decision.candidates) or (
                decision.selected is not None
                and type(decision.selected) is not expected
            ):
                raise TypeError("Import module/member candidate domain mismatch")
            object.__setattr__(self, name, _copy(decision))
        _tuple(self.relative_contexts)
        for context in self.relative_contexts:
            _text(context)
        if self.member is not None and (
            (
                self.module.state is Resolution.UNRESOLVED
                and self.member.state is not Resolution.UNRESOLVED
            )
            or (
                self.member.state is Resolution.RESOLVED
                and self.module.state is not Resolution.RESOLVED
            )
        ):
            raise ValueError(
                "Uncertain/unresolved base cannot establish selected import member"
            )


_BINDING_KINDS = frozenset(
    {
        "definition",
        "import",
        "parameter",
        "assignment_or_deletion",
        "exception_binding",
        "pattern_binding",
    }
)


@dataclass(frozen=True, slots=True)
class BindingEvidenceV1:
    name: str
    scope_symbol_id: SourceID | None
    location: LocationV1
    kind: str
    import_identity: RelationshipIdentity | None

    def __post_init__(self):
        _text(self.name)
        _text(self.kind)
        if not self.name.isidentifier() or self.kind not in _BINDING_KINDS:
            raise ValueError("Invalid native binding name/kind")
        if self.scope_symbol_id is not None:
            _source_id(self.scope_symbol_id)
        _strict_scalar(self.location, LocationV1)
        object.__setattr__(self, "location", _copy(self.location))
        if (self.kind == "import") != (self.import_identity is not None):
            raise ValueError("Import binding requires original import identity")
        if self.import_identity is not None:
            validate_relationship_identity_v1(self.import_identity)
            if (
                self.import_identity[0] is not RelationKind.IMPORTS
                or self.import_identity[1] != self.location.file_id
            ):
                raise ValueError("Binding import identity kind/file disagreement")


def _resolution_state(state, selected, candidates):
    _strict_scalar(state, Resolution)
    _tuple(candidates)
    valid = (
        selected is not None and not candidates
        if state is Resolution.RESOLVED
        else selected is None and bool(candidates)
        if state is Resolution.UNCERTAIN
        else selected is None and not candidates
    )
    if not valid or len(set(candidates)) != len(candidates):
        raise ValueError("Resolution state/selection/alternatives disagree")


@dataclass(frozen=True, slots=True)
class NativeCallResolutionV1:
    state: Resolution
    target_id: SourceID | None
    candidate_ids: tuple[SourceID, ...]
    reason: str
    bindings: tuple[BindingEvidenceV1, ...]

    def __post_init__(self):
        _resolution_state(self.state, self.target_id, self.candidate_ids)
        for value in (
            *self.candidate_ids,
            *((self.target_id,) if self.target_id is not None else ()),
        ):
            _source_id(value)
        _text(self.reason)
        if not self.reason:
            raise ValueError("Missing native call reason")
        _tuple(self.bindings)
        for binding in self.bindings:
            _strict_scalar(binding, BindingEvidenceV1)
        object.__setattr__(self, "bindings", tuple(_copy(b) for b in self.bindings))


@dataclass(frozen=True, slots=True)
class TargetAlternativeV1:
    symbol_id: SourceID | None
    module: ModuleCandidateV1 | None

    def __post_init__(self):
        if (self.symbol_id is None) == (self.module is None):
            raise ValueError("Expected exactly one symbol or module alternative")
        if self.symbol_id is not None:
            _source_id(self.symbol_id)
        else:
            _strict_scalar(self.module, ModuleCandidateV1)
            object.__setattr__(self, "module", _copy(self.module))


@dataclass(frozen=True, slots=True)
class ConsolidatedResolutionV1:
    state: Resolution
    selected: TargetAlternativeV1 | None
    candidates: tuple[TargetAlternativeV1, ...]

    def __post_init__(self):
        _resolution_state(self.state, self.selected, self.candidates)
        for value in (
            *self.candidates,
            *((self.selected,) if self.selected is not None else ()),
        ):
            _strict_scalar(value, TargetAlternativeV1)
        object.__setattr__(
            self,
            "selected",
            _copy(self.selected) if self.selected is not None else None,
        )
        object.__setattr__(self, "candidates", tuple(_copy(c) for c in self.candidates))


@dataclass(frozen=True, slots=True)
class SharedRelationshipValueV1:
    source_id: SourceID
    kind: RelationKind
    site: LocationV1
    target_text: str
    resolution: Resolution
    target_id: SourceID | None
    candidate_ids: tuple[SourceID, ...]
    conditions: tuple[ExecutionConditionV1, ...]

    def __post_init__(self):
        _source_id(self.source_id)
        _strict_scalar(self.kind, RelationKind)
        _strict_scalar(self.site, LocationV1)
        _text(self.target_text)
        _resolution_state(self.resolution, self.target_id, self.candidate_ids)
        for value in (
            *self.candidate_ids,
            *((self.target_id,) if self.target_id is not None else ()),
        ):
            _source_id(value)
        _tuple(self.conditions)
        for condition in self.conditions:
            _strict_scalar(condition, ExecutionConditionV1)
        object.__setattr__(self, "site", _copy(self.site))
        object.__setattr__(self, "conditions", tuple(_copy(c) for c in self.conditions))
        self.to_shared()

    def to_shared(self) -> GraphRelationship:
        return GraphRelationship(
            source_id=self.source_id,
            kind=self.kind,
            site=self.site.to_shared(),
            target_text=self.target_text,
            resolution=self.resolution,
            target_id=self.target_id,
            candidate_ids=list(self.candidate_ids),
            conditions=[c.to_shared() for c in self.conditions],
        )

    @classmethod
    def from_shared(cls, value: GraphRelationship):
        if (
            type(value) is not GraphRelationship
            or type(value.candidate_ids) is not list
            or type(value.conditions) is not list
        ):
            raise TypeError("Expected exact shared relationship and list fields")
        return cls(
            value.source_id,
            value.kind,
            LocationV1.from_shared(value.site),
            value.target_text,
            value.resolution,
            value.target_id,
            tuple(value.candidate_ids),
            tuple(ExecutionConditionV1.from_shared(c) for c in value.conditions),
        )


@dataclass(frozen=True, slots=True)
class SyntaxDiagnosticV1:
    kind: str
    lineno: int | None
    offset: int | None
    end_lineno: int | None
    end_offset: int | None

    def __post_init__(self):
        _text(self.kind)
        if self.kind not in {"SyntaxError", "IndentationError", "TabError"}:
            raise ValueError("Unsupported parser syntax diagnostic kind")
        for value in (self.lineno, self.offset, self.end_lineno, self.end_offset):
            if value is not None:
                _strict_scalar(value, int)


@dataclass(frozen=True, slots=True)
class InputSizeExceededV1:
    characters: int
    max_characters: int

    def __post_init__(self):
        _strict_scalar(self.characters, int)
        _strict_scalar(self.max_characters, int)
        if not 0 <= self.max_characters < self.characters:
            raise ValueError("Invalid input-size rejection boundary")


@dataclass(frozen=True, slots=True)
class TraversalLimitExceededV1:
    budget: str
    limit: int

    def __post_init__(self):
        _text(self.budget)
        _strict_scalar(self.limit, int)
        if self.budget not in ("max_nodes", "max_depth") or self.limit < 1:
            raise ValueError("Unknown traversal budget or invalid limit")


@dataclass(frozen=True, slots=True)
class RejectedFileV1:
    source_file_id: SourceID
    reason: SyntaxDiagnosticV1 | InputSizeExceededV1 | TraversalLimitExceededV1
    visited_nodes: int

    def __post_init__(self):
        _source_id(self.source_file_id)
        _strict_scalar(self.visited_nodes, int)
        if type(self.reason) not in (
            SyntaxDiagnosticV1,
            InputSizeExceededV1,
            TraversalLimitExceededV1,
        ):
            raise TypeError("Unsupported parser rejection reason")
        object.__setattr__(self, "reason", _copy(self.reason))
        if type(self.reason) is TraversalLimitExceededV1:
            r = self.reason
            valid = (
                self.visited_nodes == r.limit
                if r.budget == "max_nodes"
                else self.visited_nodes >= r.limit
                and (r.limit != 1 or self.visited_nodes == 1)
            )
        else:
            valid = self.visited_nodes == 0
        if not valid:
            raise ValueError("Rejected visit count contradicts reason")


@dataclass(frozen=True, slots=True)
class PythonEntryV1:
    path: str
    mode: str
    blob_id: str

    def __post_init__(self):
        _text(self.path)
        _text(self.mode)
        _text(self.blob_id)
        SourceFile.check_path(self.path)
        CommitRef(repo_id="blob-format", commit=self.blob_id)
        if (
            not self.path.endswith(".py")
            or self.mode not in ("100644", "100755")
            or not self.blob_id.strip("0")
        ):
            raise ValueError("Invalid eligible Python tree entry")


DISCOVERY_SKIP_REASONS = frozenset(
    {
        "invalid_utf8",
        "unsupported_path",
        "symlink",
        "submodule",
        "excluded_directory",
        "extension",
    }
)
CONTENT_SKIP_REASONS = frozenset(
    {"blob_too_large", "binary_content", "invalid_encoding", "unsupported_codec"}
)


@dataclass(frozen=True, slots=True)
class DiscoverySkipV1:
    path_bytes: bytes
    reason: str

    def __post_init__(self):
        _strict_scalar(self.path_bytes, bytes)
        _text(self.reason)
        if (
            self.reason not in DISCOVERY_SKIP_REASONS
            or not self.path_bytes
            or b"\x00" in self.path_bytes
            or any(p in (b"", b".", b"..") for p in self.path_bytes.split(b"/"))
        ):
            raise ValueError("Unknown skip reason or malformed raw tree path")
        try:
            path = self.path_bytes.decode("utf-8")
        except UnicodeDecodeError:
            if self.reason != "invalid_utf8":
                raise ValueError(
                    "Invalid UTF-8 path has contradictory skip reason"
                ) from None
            return
        if self.reason == "invalid_utf8":
            raise ValueError("Valid UTF-8 path cannot claim invalid encoding")
        try:
            SourceFile.check_path(path)
        except ValueError:
            if self.reason != "unsupported_path":
                raise ValueError(
                    "Unsupported path has contradictory skip reason"
                ) from None
            return
        if self.reason == "unsupported_path" or (
            self.reason == "extension" and path.endswith(".py")
        ):
            raise ValueError("Discovery skip reason contradicts path")


@dataclass(frozen=True, slots=True)
class ContentSkipV1:
    entry: PythonEntryV1
    reason_code: str

    def __post_init__(self):
        _strict_scalar(self.entry, PythonEntryV1)
        _text(self.reason_code)
        if self.reason_code not in CONTENT_SKIP_REASONS:
            raise ValueError("Unknown content skip reason")
        object.__setattr__(self, "entry", _copy(self.entry))


@dataclass(frozen=True, slots=True)
class InventoryStatusV1:
    successful_file_ids: tuple[SourceID, ...]
    rejected_files: tuple[RejectedFileV1, ...]
    discovery_skips: tuple[DiscoverySkipV1, ...]
    content_skips: tuple[ContentSkipV1, ...]

    def __post_init__(self):
        _tuple(self.successful_file_ids)
        for fid in self.successful_file_ids:
            _source_id(fid)
        for name, cls in (
            ("rejected_files", RejectedFileV1),
            ("discovery_skips", DiscoverySkipV1),
            ("content_skips", ContentSkipV1),
        ):
            items = getattr(self, name)
            _tuple(items)
            for item in items:
                _strict_scalar(item, cls)
            object.__setattr__(self, name, tuple(_copy(v) for v in items))
        ids = self.successful_file_ids + tuple(
            r.source_file_id for r in self.rejected_files
        )
        paths = tuple(r.path_bytes for r in self.discovery_skips) + tuple(
            r.entry.path.encode("utf-8") for r in self.content_skips
        )
        if len(set(ids)) != len(ids) or len(set(paths)) != len(paths):
            raise ValueError("Duplicate or contradictory inventory membership")


def _detach_fields(value, specifications):
    for name, cls, optional in specifications:
        item = getattr(value, name)
        if item is None and optional:
            continue
        _strict_scalar(item, cls)
        object.__setattr__(value, name, _copy(item))


def _import_target_agrees(candidate, target):
    if type(candidate) is ModuleCandidateV1:
        return target.module == candidate
    if candidate.symbol_id is not None:
        return target.symbol_id == candidate.symbol_id
    module = target.module
    return module is not None and (
        module.module_name,
        module.kind.value,
        module.source_root,
        module.path,
        module.source_file_id,
        module.state,
    ) == (
        candidate.module_name,
        candidate.kind.value,
        candidate.source_root,
        candidate.path,
        candidate.source_file_id,
        candidate.state,
    )


@dataclass(frozen=True, slots=True)
class OccurrenceEvidenceV1:
    """Local composition checks only; no independent producer authentication."""

    identity: RelationshipIdentity
    source_owner_id: SourceID
    site: LocationV1
    native_target_text: str
    definition_symbol_id: SourceID | None
    call: CallEvidenceV1 | None
    context: ContextEvidenceV1
    native_resolution: NativeImportResolutionV1 | NativeCallResolutionV1 | None
    consolidated_resolution: ConsolidatedResolutionV1 | None
    shared_value: SharedRelationshipValueV1 | None
    representable_target_id: SourceID | None
    representable_candidate_ids: tuple[SourceID, ...]
    unrepresented_targets: tuple[TargetAlternativeV1, ...]
    nonrepresentable_reasons: tuple[str, ...]

    def __post_init__(self):
        validate_relationship_identity_v1(self.identity)
        _source_id(self.source_owner_id)
        _text(self.native_target_text)
        for target_id in (self.definition_symbol_id, self.representable_target_id):
            if target_id is not None:
                _source_id(target_id)
        _tuple(self.representable_candidate_ids)
        for target_id in self.representable_candidate_ids:
            _source_id(target_id)
        _detach_fields(
            self,
            (
                ("site", LocationV1, False),
                ("context", ContextEvidenceV1, False),
                ("call", CallEvidenceV1, True),
                ("consolidated_resolution", ConsolidatedResolutionV1, True),
                ("shared_value", SharedRelationshipValueV1, True),
            ),
        )
        kind, fid, ordinal = self.identity
        if (
            self.site.file_id != fid
            or self.context.source_span.to_location() != self.site
        ):
            raise ValueError("Occurrence identity, site and context disagree")
        if kind is RelationKind.DEFINES:
            if (
                self.definition_symbol_id != ordinal
                or self.call is not None
                or self.native_resolution is not None
                or self.consolidated_resolution is not None
                or self.context.node_kind
                not in {"FunctionDef", "AsyncFunctionDef", "ClassDef"}
                or self.source_owner_id != fid
            ):
                raise ValueError("Invalid definition occurrence fields")
            state, selected, alternatives = Resolution.RESOLVED, ordinal, ()
        else:
            if (
                self.definition_symbol_id is not None
                or self.consolidated_resolution is None
            ):
                raise ValueError(
                    "Dependency requires resolution, not definition fields"
                )
            expected = (
                NativeCallResolutionV1
                if kind is RelationKind.CALLS
                else NativeImportResolutionV1
            )
            _detach_fields(self, (("native_resolution", expected, False),))
            if self.source_owner_id != (self.context.body_owner_id or fid):
                raise ValueError(
                    "Dependency source must retain evaluation-body ownership"
                )
            native, consolidated = self.native_resolution, self.consolidated_resolution
            if kind is RelationKind.CALLS:
                if (
                    self.call is None
                    or self.call.identity != self.identity
                    or self.call.source.span != self.context.source_span
                    or self.call.source.text != self.native_target_text
                    or self.context.node_kind != "Call"
                ):
                    raise ValueError("Call evidence disagrees with native occurrence")
                if (
                    native.target_id
                    != (
                        consolidated.selected.symbol_id
                        if consolidated.selected
                        else None
                    )
                    or tuple(TargetAlternativeV1(c, None) for c in native.candidate_ids)
                    != consolidated.candidates
                    or (
                        consolidated.selected is not None
                        and consolidated.selected.module is not None
                    )
                ):
                    raise ValueError("Native call and consolidated targets disagree")
                decision = native
            else:
                if self.call is not None or self.context.node_kind not in {
                    "Import",
                    "ImportFrom",
                }:
                    raise ValueError("Import cannot contain call evidence")
                if (self.context.node_kind == "Import") != (native.member is None):
                    raise ValueError("Import statement/member decision mismatch")
                decision = native.member if native.member is not None else native.module
                pairs = (
                    ((decision.selected, consolidated.selected),)
                    if decision.selected is not None
                    else tuple(zip(decision.candidates, consolidated.candidates))
                )
                if len(decision.candidates) != (
                    1 if consolidated.selected else len(consolidated.candidates)
                ) or any(
                    target is None or not _import_target_agrees(candidate, target)
                    for candidate, target in pairs
                ):
                    raise ValueError("Native import and consolidated targets disagree")
            if decision.state is not consolidated.state:
                raise ValueError("Native and consolidated states disagree")
            state = consolidated.state
            selected = None
            alternatives = (
                (consolidated.selected,)
                if consolidated.selected
                else consolidated.candidates
            )

        # Compute only the representability implied by already supplied values.
        ids, fileless = [], []
        for target in alternatives:
            node = (
                target.symbol_id
                if target.symbol_id is not None
                else target.module.source_file_id
            )
            if node is None:
                fileless.append(target)
            else:
                ids.append(node)
        unique = tuple(dict.fromkeys(ids))
        if kind is not RelationKind.DEFINES and state is Resolution.RESOLVED:
            selected = unique[0] if unique else None
        candidates = unique if state is Resolution.UNCERTAIN else ()
        _tuple(self.unrepresented_targets)
        for target in self.unrepresented_targets:
            _strict_scalar(target, TargetAlternativeV1)
        object.__setattr__(
            self,
            "unrepresented_targets",
            tuple(_copy(t) for t in self.unrepresented_targets),
        )
        _tuple(self.nonrepresentable_reasons)
        for reason in self.nonrepresentable_reasons:
            _text(reason)
        reasons = tuple(
            code
            for applies, code in (
                (self.context.execution_guards is None, "unknown_execution_guards"),
                (bool(fileless), "fileless_targets"),
                (len(unique) != len(ids), "distinct_targets_share_node"),
            )
            if applies
        )
        if (
            self.representable_target_id != selected
            or self.representable_candidate_ids != candidates
            or self.unrepresented_targets != tuple(fileless)
            or self.nonrepresentable_reasons != reasons
        ):
            raise ValueError("Contradictory representability or omission accounting")
        if (self.shared_value is None) != bool(reasons):
            raise ValueError("Shared value presence contradicts omissions")
        if self.shared_value is not None:
            shared = self.shared_value
            if (
                shared.source_id,
                shared.kind,
                shared.site,
                shared.target_text,
                shared.resolution,
                shared.target_id,
                shared.candidate_ids,
            ) != (
                self.source_owner_id,
                kind,
                self.site,
                self.native_target_text,
                state,
                selected,
                candidates,
            ):
                raise ValueError("Shared value contradicts original occurrence")
            if tuple(c.branch for c in shared.conditions) != tuple(
                g.branch for g in self.context.execution_guards
            ):
                raise ValueError(
                    "Shared condition polarity/order disagrees with guards"
                )


def _unique_records(values, key):
    identities = tuple(key(value) for value in values)
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate content identity")
    return identities


@dataclass(frozen=True, slots=True)
class GraphEvidenceContentV1:
    """Immutable structural inventory; source/native corroboration is separate."""

    contract: Literal["codeveridra.graph-evidence/1"]
    revision: RevisionV1
    producer_config: ProducerConfigV1
    files: tuple[FileV1, ...]
    source_texts: FrozenMap[SourceID, str]
    symbols: tuple[SymbolV1, ...]
    nodes: tuple[NodeV1, ...]
    inventory: InventoryStatusV1
    conditions: tuple[ConditionSyntaxV1, ...]
    records: tuple[OccurrenceEvidenceV1, ...]
    projected_identities: tuple[RelationshipIdentity, ...]
    omitted_identities: tuple[RelationshipIdentity, ...]
    control_flow_complete: Literal[False]

    def __post_init__(self):
        _text(self.contract)
        _strict_scalar(self.control_flow_complete, bool)
        if (
            self.contract != "codeveridra.graph-evidence/1"
            or self.control_flow_complete
        ):
            raise ValueError("Unsupported contract or complete-control-flow claim")
        _detach_fields(
            self,
            (
                ("revision", RevisionV1, False),
                ("producer_config", ProducerConfigV1, False),
                ("inventory", InventoryStatusV1, False),
            ),
        )
        for name, cls in (
            ("files", FileV1),
            ("symbols", SymbolV1),
            ("nodes", NodeV1),
            ("conditions", ConditionSyntaxV1),
            ("records", OccurrenceEvidenceV1),
        ):
            items = getattr(self, name)
            _tuple(items)
            for item in items:
                _strict_scalar(item, cls)
            object.__setattr__(self, name, tuple(_copy(item) for item in items))
        file_ids = _unique_records(self.files, lambda f: f.file_id)
        symbol_ids = _unique_records(self.symbols, lambda s: s.symbol_id)
        _unique_records(self.nodes, lambda n: n.node_id)
        _unique_records(self.conditions, lambda c: c.identity)
        _unique_records(self.records, lambda r: r.identity)
        files = {f.file_id: f for f in self.files}
        if any(f.revision != self.revision for f in self.files):
            raise ValueError("Cross-revision content file")
        if self.files != tuple(
            sorted(self.files, key=lambda f: f.path.encode("utf-8"))
        ):
            raise ValueError("Files must retain canonical path order")
        texts = FrozenMap(self.source_texts)
        if set(texts) != set(file_ids):
            raise ValueError("Source text/file identity inventory mismatch")
        for text in texts.values():
            _text(text)
        object.__setattr__(self, "source_texts", texts)
        admitted = (
            *self.inventory.successful_file_ids,
            *(r.source_file_id for r in self.inventory.rejected_files),
        )
        if set(admitted) != set(file_ids):
            raise ValueError("Processing inventory/file identity mismatch")
        successful = set(self.inventory.successful_file_ids)
        if (
            any(s.location.file_id not in successful for s in self.symbols)
            or any(c.identity[0] not in successful for c in self.conditions)
            or any(r.identity[1] not in successful for r in self.records)
        ):
            raise ValueError("Evidence requires an admitted successful file")
        symbol_order = tuple(
            sorted(
                self.symbols,
                key=lambda s: (
                    files[s.location.file_id].path,
                    s.location.start_line,
                    s.location.end_line,
                    s.kind.value,
                    s.qualified_name,
                    s.symbol_id,
                ),
            )
        )
        if self.symbols != symbol_order:
            raise ValueError("Symbols must retain native S5 order")
        if tuple((n.node_id, n.kind) for n in self.nodes) != tuple(
            (fid, NodeKind.FILE) for fid in file_ids
        ) + tuple((sid, NodeKind.SYMBOL) for sid in symbol_ids):
            raise ValueError("Nodes must retain native S5 identity/order")
        file_rank = {fid: i for i, fid in enumerate(file_ids)}
        if self.conditions != tuple(
            sorted(
                self.conditions, key=lambda c: (file_rank[c.identity[0]], c.identity[1])
            )
        ):
            raise ValueError("Conditions must retain native ordinal order")
        symbol_rank = {sid: i for i, sid in enumerate(symbol_ids)}

        def record_order(record):
            kind, fid, ordinal = record.identity
            if kind is RelationKind.DEFINES:
                if ordinal not in symbol_rank:
                    raise ValueError("Definition references unknown symbol")
                return (0, symbol_rank[ordinal], 0, 0)
            return (1, file_rank[fid], int(kind is RelationKind.CALLS), ordinal)

        if self.records != tuple(sorted(self.records, key=record_order)):
            raise ValueError(
                "Records must retain definitions then native dependency order"
            )
        for name, represented in (
            ("projected_identities", True),
            ("omitted_identities", False),
        ):
            identities = getattr(self, name)
            _tuple(identities)
            for identity in identities:
                validate_relationship_identity_v1(identity)
            expected = tuple(
                r.identity
                for r in self.records
                if (r.shared_value is not None) is represented
            )
            if identities != expected:
                raise ValueError(
                    "Projected/omitted identities must partition records in order"
                )


@dataclass(frozen=True, slots=True)
class GraphEvidenceV1:
    """Envelope shape only: fingerprint/content equality is NOT checked here.

    Construction grants neither semantic authenticity nor verified integrity.
    """

    content: GraphEvidenceContentV1
    fingerprint_policy: Literal["codeveridra.graph-evidence.sha256/1"]
    fingerprint: str

    def __post_init__(self):
        _detach_fields(self, (("content", GraphEvidenceContentV1, False),))
        _text(self.fingerprint_policy)
        _text(self.fingerprint)
        if self.fingerprint_policy != "codeveridra.graph-evidence.sha256/1":
            raise ValueError("Unsupported fingerprint policy")
        if len(self.fingerprint) != 64 or any(
            c not in "0123456789abcdef" for c in self.fingerprint
        ):
            raise ValueError("Expected lowercase full SHA-256 representation")


_RECORD_TYPES = (
    RevisionV1,
    LocationV1,
    FileV1,
    SymbolV1,
    NodeV1,
    ExecutionConditionV1,
    ParserRuntimeV1,
    IngestionConfigV1,
    ParsingConfigV1,
    ConditionConfigV1,
    ProducerConfigV1,
    ByteSpanV1,
    SourceFragmentV1,
    ASTNodeV1,
    CalleeSelectorV1,
    CallEvidenceV1,
    ConditionSyntaxV1,
    TransitionEvidenceV1,
    GuardEvidenceV1,
    ContextEvidenceV1,
    ModuleCandidateV1,
    MemberCandidateV1,
    NativeImportDecisionV1,
    NativeImportResolutionV1,
    BindingEvidenceV1,
    NativeCallResolutionV1,
    TargetAlternativeV1,
    ConsolidatedResolutionV1,
    SharedRelationshipValueV1,
    SyntaxDiagnosticV1,
    InputSizeExceededV1,
    TraversalLimitExceededV1,
    RejectedFileV1,
    PythonEntryV1,
    DiscoverySkipV1,
    ContentSkipV1,
    InventoryStatusV1,
    OccurrenceEvidenceV1,
    GraphEvidenceContentV1,
    GraphEvidenceV1,
)


@dataclass(frozen=True, slots=True)
class UntrustedGraphEvidenceV1:
    """Detached decoded claims, never a trusted producer/replay result.

    These are the existing envelope values, not additional wire fields. There
    is deliberately no conversion or trust-promotion method.
    """

    content: GraphEvidenceContentV1
    fingerprint_policy: Literal["codeveridra.graph-evidence.sha256/1"]
    fingerprint: str

    def __post_init__(self):
        checked = GraphEvidenceV1(
            self.content, self.fingerprint_policy, self.fingerprint
        )
        object.__setattr__(self, "content", checked.content)


def decode_graph_evidence_v1(payload: bytes) -> UntrustedGraphEvidenceV1:
    """Strict canonical decoding; successful results remain untrusted."""
    from src.knowledge_graph.graph_evidence_decoder import _decode_graph_evidence_v1

    return _decode_graph_evidence_v1(payload)


def validate_replayed_graph_evidence_v1(
    candidate: UntrustedGraphEvidenceV1,
    *,
    independently_rebuilt: GraphEvidenceV1,
) -> GraphEvidenceV1:
    """Compare complete content with a caller-authorized independent rebuild.

    The caller must obtain independently_rebuilt from a fresh authorized pinned
    S1-S5 invocation with independently approved configuration, not candidate
    ASTs, maps or resolver claims. This function cannot establish that provenance.
    A type/digest match proves neither universal analysis correctness nor runtime
    execution. Success returns the rebuilt object, never a promoted candidate.
    """
    from src.knowledge_graph.graph_evidence_replay import _validate_replayed

    return _validate_replayed(candidate, independently_rebuilt=independently_rebuilt)


def build_graph_evidence_v1(
    snapshot: GraphSnapshot,
    parsed: SnapshotParseResult,
    *,
    producer_config: ProducerConfigV1,
) -> GraphEvidenceV1:
    """Compose trusted paired producers, not independently authenticate them."""
    from src.knowledge_graph.graph_evidence_builder import _build_graph_evidence_v1

    return _build_graph_evidence_v1(snapshot, parsed, producer_config=producer_config)


def canonical_graph_evidence_v1(evidence: GraphEvidenceV1) -> bytes:
    """Validate references/digest and encode the envelope; not semantic replay."""
    from src.knowledge_graph.consumer_serialization import (
        canonical_graph_evidence_v1 as encode,
    )

    return encode(evidence)
