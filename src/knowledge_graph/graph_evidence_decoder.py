"""Closed, data-only external decoding. No source execution or semantic replay.

No normative byte/depth limits are added. Python's JSON parser, recursive typed
reconstruction and existing AST validation impose practical recursion/memory
limits; expected RecursionError is rejected atomically. MemoryError and other
unexpected implementation failures are not disguised as validation errors.
"""

import json

from src.knowledge_graph import consumer_contract as c
from src.knowledge_graph.consumer_serialization import (
    _RECORD_FIELDS,
    canonical_graph_evidence_v1,
    decode_atom_v1,
)
from src.knowledge_graph.inventory_evidence import (
    INVENTORY_RECORD_FIELDS,
    INVENTORY_WIRE_TAGS,
)
from src.parsing.calls import CallTargetKind
from src.parsing.module_resolution import (
    MemberTargetKind,
    ModuleKind,
    ResolutionReason,
    SourceState,
)
from src.schemas.code import BranchKind, SymbolKind
from src.schemas.graph import NodeKind, RelationKind, Resolution

# Explicit schema operators: sequence, optional, mapping, native decision, atom
# and identity. Scalar fields pass unchanged into strict approved constructors.
S, O, M, D = "sequence", "optional", "mapping", "decision"
_CHILDREN = {
    c.FileV1: {"revision": c.RevisionV1},
    c.SymbolV1: {"kind": SymbolKind, "location": c.LocationV1},
    c.NodeV1: {"kind": NodeKind},
    c.ExecutionConditionV1: {"branch": BranchKind, "location": c.LocationV1},
    c.ParserRuntimeV1: {
        "version": (S, "integer_atom"),
        "feature_version": (S, "integer_atom"),
    },
    c.IngestionConfigV1: {"excluded_directories": (S, str)},
    c.ParsingConfigV1: {},
    c.ConditionConfigV1: {},
    c.ProducerConfigV1: {
        "versions": (M, str),
        "runtime": c.ParserRuntimeV1,
        "ingestion": c.IngestionConfigV1,
        "parsing": c.ParsingConfigV1,
        "conditions": c.ConditionConfigV1,
        "module_source_roots": (S, str),
    },
    c.SourceFragmentV1: {"span": c.ByteSpanV1},
    c.CalleeSelectorV1: {
        "target_kind": CallTargetKind,
        "target_parts": (S, str),
        "structural_ast": c.ASTNodeV1,
    },
    c.CallEvidenceV1: {
        "identity": "relationship",
        "source": c.SourceFragmentV1,
        "callee": c.SourceFragmentV1,
        "selector": c.CalleeSelectorV1,
    },
    c.ConditionSyntaxV1: {
        "identity": "condition",
        "ast_expression": c.SourceFragmentV1,
        "header": c.SourceFragmentV1,
    },
    c.TransitionEvidenceV1: {
        "from_condition": "condition",
        "next_condition": (O, "condition"),
        "header": c.SourceFragmentV1,
    },
    c.GuardEvidenceV1: {
        "condition": "condition",
        "branch": BranchKind,
        "transition": (O, c.TransitionEvidenceV1),
    },
    c.ContextEvidenceV1: {
        "source_span": c.ByteSpanV1,
        "lexical_guards": (S, c.GuardEvidenceV1),
        "execution_guards": (O, (S, c.GuardEvidenceV1)),
        "producer_limitations": (S, str),
        "verification_limitations": (S, str),
    },
    c.ModuleCandidateV1: {"kind": ModuleKind, "state": SourceState},
    c.MemberCandidateV1: {"kind": MemberTargetKind, "state": SourceState},
    c.NativeImportResolutionV1: {
        "module": (D, c.ModuleCandidateV1),
        "member": (O, (D, c.MemberCandidateV1)),
        "relative_contexts": (S, str),
    },
    c.BindingEvidenceV1: {
        "location": c.LocationV1,
        "import_identity": (O, "relationship"),
    },
    c.NativeCallResolutionV1: {
        "state": Resolution,
        "candidate_ids": (S, str),
        "bindings": (S, c.BindingEvidenceV1),
    },
    c.TargetAlternativeV1: {"module": (O, c.ModuleCandidateV1)},
    c.ConsolidatedResolutionV1: {
        "state": Resolution,
        "selected": (O, c.TargetAlternativeV1),
        "candidates": (S, c.TargetAlternativeV1),
    },
    c.SharedRelationshipValueV1: {
        "kind": RelationKind,
        "site": c.LocationV1,
        "resolution": Resolution,
        "candidate_ids": (S, str),
        "conditions": (S, c.ExecutionConditionV1),
    },
    c.RejectedFileV1: {"reason": "inventory"},
    c.DiscoverySkipV1: {"path_bytes": "bytes_atom"},
    c.ContentSkipV1: {"entry": c.PythonEntryV1},
    c.InventoryStatusV1: {
        "successful_file_ids": (S, str),
        "rejected_files": (S, c.RejectedFileV1),
        "discovery_skips": (S, c.DiscoverySkipV1),
        "content_skips": (S, c.ContentSkipV1),
    },
    c.OccurrenceEvidenceV1: {
        "identity": "relationship",
        "site": c.LocationV1,
        "call": (O, c.CallEvidenceV1),
        "context": c.ContextEvidenceV1,
        "native_resolution": (O, "native_resolution"),
        "consolidated_resolution": (O, c.ConsolidatedResolutionV1),
        "shared_value": (O, c.SharedRelationshipValueV1),
        "representable_candidate_ids": (S, str),
        "unrepresented_targets": (S, c.TargetAlternativeV1),
        "nonrepresentable_reasons": (S, str),
    },
    c.GraphEvidenceContentV1: {
        "revision": c.RevisionV1,
        "producer_config": c.ProducerConfigV1,
        "files": (S, c.FileV1),
        "source_texts": (M, str),
        "symbols": (S, c.SymbolV1),
        "nodes": (S, c.NodeV1),
        "inventory": c.InventoryStatusV1,
        "conditions": (S, c.ConditionSyntaxV1),
        "records": (S, c.OccurrenceEvidenceV1),
        "projected_identities": (S, "relationship"),
        "omitted_identities": (S, "relationship"),
    },
    c.GraphEvidenceV1: {"content": c.GraphEvidenceContentV1},
}
for _cls in (c.IngestionConfigV1, c.ParsingConfigV1, c.ConditionConfigV1):
    _CHILDREN[_cls].update(
        {
            name: "integer_atom"
            for name in _RECORD_FIELDS[_cls]
            if name not in ("excluded_directories", "skip_unsupported")
        }
    )
_ENUMS = (
    RelationKind,
    SymbolKind,
    NodeKind,
    BranchKind,
    CallTargetKind,
    ModuleKind,
    MemberTargetKind,
    Resolution,
    ResolutionReason,
    SourceState,
)
_TAGS = {tag: cls for cls, tag in INVENTORY_WIRE_TAGS.items()}


def _object(value, names):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError("Missing/unknown record fields or invalid object type")


def _array(value):
    if type(value) is not list:
        raise TypeError("Expected JSON array")
    return value


def _ast(value):
    if type(value) is list:
        return tuple(_ast(item) for item in value)
    if type(value) is dict and set(value) == {"node", "fields"}:
        return _record(c.ASTNodeV1, value)
    atom = c.FrozenMap(value) if type(value) is dict else value
    decode_atom_v1(atom)
    return atom


def _decision(value, candidate):
    _object(value, _RECORD_FIELDS[c.NativeImportDecisionV1])
    return c.NativeImportDecisionV1(
        _decode(Resolution, value["state"]),
        _decode((O, candidate), value["selected"]),
        _decode((S, candidate), value["candidates"]),
        _decode(ResolutionReason, value["reason"]),
        value["external_possible"],
    )


def _decode(schema, value):
    if type(schema) is tuple:
        op, child = schema
        if op == O:
            return None if value is None else _decode(child, value)
        if op == S:
            return tuple(_decode(child, item) for item in _array(value))
        if op == M:
            if type(value) is not dict:
                raise TypeError("Expected mapping object")
            return c.FrozenMap(
                {key: _decode(child, item) for key, item in value.items()}
            )
        if op == D:
            return _decision(value, child)
        raise ValueError("Unknown internal schema operator")
    if schema in _ENUMS:
        if type(value) is not str:
            raise TypeError("Expected declared enum string")
        return schema(value)
    if schema == "relationship":
        items = _array(value)
        if len(items) != 3:
            raise ValueError("Invalid native relationship identity")
        identity = (_decode(RelationKind, items[0]), items[1], items[2])
        c.validate_relationship_identity_v1(identity)
        return identity
    if schema == "condition":
        identity = tuple(_array(value))
        c.validate_condition_identity_v1(identity)
        return identity
    if schema in ("integer_atom", "bytes_atom"):
        if type(value) is not dict:
            raise TypeError("Expected tagged atom object")
        result = decode_atom_v1(c.FrozenMap(value))
        if type(result) is not (int if schema == "integer_atom" else bytes):
            raise TypeError("Wrong tagged atom type")
        return result
    if schema == "inventory":
        if type(value) is not dict or value.get("tag") not in _TAGS:
            raise ValueError("Unknown inventory tag")
        return _record(_TAGS[value["tag"]], value)
    if schema == "native_resolution":
        if type(value) is not dict:
            raise TypeError("Expected native resolution object")
        # Exact closed field sets distinguish the two untagged normative unions.
        if set(value) == set(_RECORD_FIELDS[c.NativeImportResolutionV1]):
            return _record(c.NativeImportResolutionV1, value)
        if set(value) == set(_RECORD_FIELDS[c.NativeCallResolutionV1]):
            return _record(c.NativeCallResolutionV1, value)
        raise ValueError("Invalid native resolution union")
    if schema is str:
        if type(value) is not str:
            raise TypeError("Expected exact string")
        return value
    return _record(schema, value)


def _record(cls, value):
    names = _RECORD_FIELDS[cls]
    _object(value, (*names, "tag") if cls in INVENTORY_RECORD_FIELDS else names)
    if cls in INVENTORY_WIRE_TAGS and value["tag"] != INVENTORY_WIRE_TAGS[cls]:
        raise ValueError("Incorrect inventory tag")
    if cls is c.ASTNodeV1:
        if type(value["fields"]) is not dict:
            raise TypeError("Expected structural AST field mapping")
        return c.ASTNodeV1(
            value["node"], c.FrozenMap({k: _ast(v) for k, v in value["fields"].items()})
        )
    descriptors = _CHILDREN.get(cls, {})
    ordered_fields = {
        c.ProducerConfigV1: ("module_source_roots",),
        c.IngestionConfigV1: ("excluded_directories",),
        c.ContextEvidenceV1: ("producer_limitations", "verification_limitations"),
    }
    for name in ordered_fields.get(cls, ()):
        incoming = _array(value[name])
        if any(type(item) is not str for item in incoming) or incoming != sorted(
            incoming, key=lambda item: item.encode("utf-8")
        ):
            raise ValueError("Noncanonical ordered string collection")
    return cls(
        **{
            name: _decode(descriptors[name], value[name])
            if name in descriptors
            else value[name]
            for name in names
        }
    )


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        key.encode("utf-8")
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _integer(token):
    if len(token.lstrip("-")) > 16:
        raise ValueError("Ordinary integer exceeds safe range")
    value = int(token)
    if not -(2**53 - 1) <= value <= 2**53 - 1:
        raise ValueError("Ordinary integer exceeds safe range")
    return value


def _number(token):
    raise ValueError("Ordinary floats/non-finite JSON numbers are forbidden")


def _scalars(value):
    if type(value) is str:
        value.encode("utf-8")
    elif type(value) is dict:
        for item in value.values():
            _scalars(item)
    elif type(value) is list:
        for item in value:
            _scalars(item)


def _decode_graph_evidence_v1(payload: bytes) -> c.UntrustedGraphEvidenceV1:
    if type(payload) is not bytes:
        raise TypeError("Expected exact UTF-8 bytes")
    try:
        text = payload.decode("utf-8")
        if text.startswith("\ufeff"):
            raise ValueError("Unexpected UTF-8 BOM")
        wire = json.loads(
            text,
            object_pairs_hook=_pairs,
            parse_int=_integer,
            parse_float=_number,
            parse_constant=_number,
        )
        _scalars(wire)
        candidate = _record(c.GraphEvidenceV1, wire)
        if canonical_graph_evidence_v1(candidate) != payload:
            raise ValueError("Noncanonical graph evidence bytes")
        return c.UntrustedGraphEvidenceV1(
            candidate.content, candidate.fingerprint_policy, candidate.fingerprint
        )
    except UnicodeError as error:
        raise ValueError("Invalid UTF-8 or ordinary Unicode scalar string") from error
    except RecursionError as error:
        raise ValueError(
            "Graph evidence exceeds supported recursion resources"
        ) from error
