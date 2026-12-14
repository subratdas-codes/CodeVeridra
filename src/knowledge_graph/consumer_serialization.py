"""Explicit canonical graph-evidence/1 encoding and lossless atom foundations.

Ordinary JSON values and typed AST atoms have separate boundaries. A general
object key named 'int' does not by itself assert an integer-atom schema; use
decode_atom_v1 to validate atoms. No executable AST reconstruction or replay is provided.
"""

import hashlib
import json
import math
import re
import struct
from types import MappingProxyType

from src.knowledge_graph.consumer_contract import (
    ASTNodeV1,
    BindingEvidenceV1,
    ByteSpanV1,
    CalleeSelectorV1,
    CallEvidenceV1,
    ConditionConfigV1,
    ConditionSyntaxV1,
    ConsolidatedResolutionV1,
    ContextEvidenceV1,
    DiscoverySkipV1,
    ExecutionConditionV1,
    FileV1,
    FrozenMap,
    GraphEvidenceContentV1,
    GraphEvidenceV1,
    GuardEvidenceV1,
    IngestionConfigV1,
    InventoryStatusV1,
    LocationV1,
    MemberCandidateV1,
    ModuleCandidateV1,
    NativeCallResolutionV1,
    NativeImportDecisionV1,
    NativeImportResolutionV1,
    NodeV1,
    OccurrenceEvidenceV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    RevisionV1,
    SharedRelationshipValueV1,
    SourceFragmentV1,
    SymbolV1,
    TargetAlternativeV1,
    TransitionEvidenceV1,
    UntrustedGraphEvidenceV1,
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

_SAFE_INTEGER = 2**53 - 1
_FINGERPRINT_DOMAIN = b"codeveridra.graph-evidence.sha256/1\x00"
_ENUM_TYPES = (
    CallTargetKind,
    SymbolKind,
    BranchKind,
    NodeKind,
    RelationKind,
    Resolution,
    ModuleKind,
    MemberTargetKind,
    SourceState,
    ResolutionReason,
)

# Only declared fields on exact approved types are inspected. No generic
# dataclass, Pydantic, __dict__, repr or arbitrary object serialization.
_RECORD_FIELDS = MappingProxyType(
    {
        RevisionV1: ("repo_id", "commit"),
        LocationV1: ("file_id", "start_line", "end_line"),
        FileV1: ("file_id", "revision", "path", "line_count"),
        SymbolV1: ("symbol_id", "qualified_name", "kind", "location"),
        NodeV1: ("node_id", "kind"),
        ExecutionConditionV1: ("expression", "branch", "location"),
        ParserRuntimeV1: (
            "implementation",
            "version",
            "feature_version",
            "worker_protocol",
        ),
        IngestionConfigV1: (
            "excluded_directories",
            "discovery_max_output_bytes",
            "discovery_max_entries",
            "blob_max_bytes",
            "max_eligible_files",
            "max_source_bytes",
            "skip_unsupported",
        ),
        ParsingConfigV1: (
            "max_characters",
            "max_nodes",
            "max_depth",
            "max_files",
            "max_total_characters",
            "max_retained_nodes",
            "max_retained_observations",
        ),
        ConditionConfigV1: (
            "max_nodes",
            "max_depth",
            "max_guard_entries",
            "max_characters",
        ),
        ProducerConfigV1: (
            "versions",
            "implementation_commit",
            "runtime",
            "ingestion",
            "parsing",
            "conditions",
            "module_source_roots",
        ),
        ModuleCandidateV1: (
            "module_name",
            "kind",
            "source_root",
            "path",
            "source_file_id",
            "state",
            "reason_code",
            "package_chain_complete",
        ),
        MemberCandidateV1: (
            "name",
            "kind",
            "module_name",
            "source_root",
            "path",
            "source_file_id",
            "symbol_id",
            "state",
        ),
        NativeImportDecisionV1: (
            "state",
            "selected",
            "candidates",
            "reason",
            "external_possible",
        ),
        NativeImportResolutionV1: (
            "target_module",
            "module",
            "member",
            "relative_contexts",
        ),
        BindingEvidenceV1: (
            "name",
            "scope_symbol_id",
            "location",
            "kind",
            "import_identity",
        ),
        NativeCallResolutionV1: (
            "state",
            "target_id",
            "candidate_ids",
            "reason",
            "bindings",
        ),
        TargetAlternativeV1: ("symbol_id", "module"),
        ConsolidatedResolutionV1: ("state", "selected", "candidates"),
        SharedRelationshipValueV1: (
            "source_id",
            "kind",
            "site",
            "target_text",
            "resolution",
            "target_id",
            "candidate_ids",
            "conditions",
        ),
        InventoryStatusV1: (
            "successful_file_ids",
            "rejected_files",
            "discovery_skips",
            "content_skips",
        ),
        ByteSpanV1: (
            "file_id",
            "start_line",
            "start_byte_column",
            "end_line",
            "end_byte_column",
        ),
        SourceFragmentV1: ("span", "text"),
        ASTNodeV1: ("node", "fields"),
        CalleeSelectorV1: (
            "policy",
            "text",
            "target_kind",
            "target_parts",
            "target_node_kind",
            "structural_ast",
        ),
        CallEvidenceV1: ("identity", "source", "callee", "selector"),
        ConditionSyntaxV1: (
            "identity",
            "node_ordinal",
            "ast_expression",
            "header_keyword",
            "header",
        ),
        TransitionEvidenceV1: ("from_condition", "keyword", "next_condition", "header"),
        GuardEvidenceV1: ("condition", "branch", "transition"),
        ContextEvidenceV1: (
            "node_ordinal",
            "node_kind",
            "source_span",
            "lexical_owner_id",
            "body_owner_id",
            "definition_field",
            "execution_context",
            "lexical_guards",
            "execution_guards",
            "producer_limitations",
            "verification_limitations",
        ),
        OccurrenceEvidenceV1: (
            "identity",
            "source_owner_id",
            "site",
            "native_target_text",
            "definition_symbol_id",
            "call",
            "context",
            "native_resolution",
            "consolidated_resolution",
            "shared_value",
            "representable_target_id",
            "representable_candidate_ids",
            "unrepresented_targets",
            "nonrepresentable_reasons",
        ),
        GraphEvidenceContentV1: (
            "contract",
            "revision",
            "producer_config",
            "files",
            "source_texts",
            "symbols",
            "nodes",
            "inventory",
            "conditions",
            "records",
            "projected_identities",
            "omitted_identities",
            "control_flow_complete",
        ),
        GraphEvidenceV1: ("content", "fingerprint_policy", "fingerprint"),
        **INVENTORY_RECORD_FIELDS,
    }
)
_CONFIGURATION_TYPES = (
    ParserRuntimeV1,
    IngestionConfigV1,
    ParsingConfigV1,
    ConditionConfigV1,
)


def _quote(value: str) -> str:
    if type(value) is not str:
        raise TypeError("Expected an exact string")
    value.encode("utf-8")  # Reject ordinary unpaired surrogates; never normalize.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _configuration_value(value):
    if type(value) is int:
        return encode_atom_v1(value)
    if type(value) is tuple:
        return tuple(_configuration_value(item) for item in value)
    return value


def _record_value(value):
    names = _RECORD_FIELDS[type(value)]
    # Reconstruct to revalidate identities, nested records, versions and policies.
    checked = type(value)(**{name: getattr(value, name) for name in names})
    values = {
        name: (
            _configuration_value(getattr(checked, name))
            if type(checked) in _CONFIGURATION_TYPES
            else getattr(checked, name)
        )
        for name in names
    }
    if type(checked) is DiscoverySkipV1:
        values["path_bytes"] = encode_atom_v1(checked.path_bytes)
    if type(checked) in INVENTORY_WIRE_TAGS:
        values["tag"] = INVENTORY_WIRE_TAGS[type(checked)]
    return FrozenMap(values)


def _write(value) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        if not -_SAFE_INTEGER <= value <= _SAFE_INTEGER:
            raise ValueError("Ordinary integer exceeds canonical JSON range")
        return str(value)
    if type(value) is str:
        return _quote(value)
    if type(value) in _ENUM_TYPES:
        return _quote(value.value)
    if type(value) is tuple:
        return "[" + ",".join(_write(item) for item in value) + "]"
    if type(value) is FrozenMap:
        pairs = []
        for key in value:
            pairs.append((key.encode("utf-8"), _quote(key), _write(value[key])))
        return "{" + ",".join(k + ":" + v for _, k, v in sorted(pairs)) + "}"
    if type(value) in _RECORD_FIELDS:
        return _write(_record_value(value))
    raise TypeError("Unsupported canonical value; use immutable/typed boundaries")


def canonical_value_bytes(value: object) -> bytes:
    """Encode accepted immutable values/registered records, without an envelope.

    Atom schema validation is separate (decode_atom_v1). Configuration integer
    fields, including runtime version tuples, are tagged; ordinary integers are
    safe-range JSON numbers. Unsupported/mutable objects are rejected.
    """
    return _write(value).encode("utf-8")


def _float_atom(value: float) -> FrozenMap[str, object]:
    if math.isfinite(value):
        payload = {"hex": value.hex()}
    else:
        payload = {"bits": struct.pack(">d", value).hex()}
    return FrozenMap({"float": payload})


def encode_atom_v1(value: object) -> object:
    """Encode one AST primitive atom; no recursive AST or source interpretation.

    Return only ordinary immutable canonical values. Float bits preserve NaN
    payload/sign without arithmetic. AST strings allow surrogatepass in their
    tagged byte representation, never in ordinary canonical strings.
    """
    if value is None or type(value) is bool:
        return value
    if value is Ellipsis:
        return FrozenMap({"ellipsis": None})
    if type(value) is int:
        return FrozenMap({"int": hex(value)})
    if type(value) is bytes:
        return FrozenMap({"bytes": value.hex()})
    if type(value) is str:
        return FrozenMap({"str": value.encode("utf-8", "surrogatepass").hex()})
    if type(value) is float:
        return _float_atom(value)
    if type(value) is complex:
        return FrozenMap(
            {"complex": (_float_atom(value.real), _float_atom(value.imag))}
        )
    raise TypeError("Unsupported AST atom type")


def _hex_bytes(text):
    if type(text) is not str:
        raise TypeError("Expected hexadecimal text")
    if len(text) % 2 or re.fullmatch("[0-9a-f]*", text) is None:
        raise ValueError("Expected canonical lowercase byte hexadecimal")
    return bytes.fromhex(text)


def _one_field(value):
    if type(value) is not FrozenMap:
        raise TypeError("Expected an immutable tagged atom")
    if len(value) != 1:
        raise ValueError("Expected exactly one atom field")
    key = next(iter(value))
    return key, value[key]


def _decode_float(atom):
    tag, payload = _one_field(atom)
    if tag != "float":
        raise ValueError("Complex components require float atoms")
    form, text = _one_field(payload)
    if type(text) is not str:
        raise TypeError("Expected float representation text")
    if form == "hex":
        try:
            value = float.fromhex(text)
        except (ValueError, OverflowError) as error:
            raise ValueError("Invalid finite binary64 hexadecimal") from error
        if not math.isfinite(value) or value.hex() != text:
            raise ValueError("Expected canonical finite float.hex representation")
        return value
    if form == "bits":
        raw = _hex_bytes(text)
        if len(raw) != 8:
            raise ValueError("Binary64 requires exactly sixteen hexadecimal digits")
        value = struct.unpack(">d", raw)[0]
        if math.isfinite(value):
            raise ValueError("Finite floats must use the hex form")
        if struct.pack(">d", value) != raw:
            raise ValueError("Runtime cannot preserve this binary64 payload")
        return value
    raise ValueError("Unknown float representation")


def decode_atom_v1(atom: object) -> object:
    """Strictly validate/decode one atom, not JSON bytes or a graph envelope.

    Accept frozen canonical atom objects only. This does not confer provenance
    or semantic trust and must not be mistaken for external graph replay.
    """
    if atom is None or type(atom) is bool:
        return atom
    tag, payload = _one_field(atom)
    if tag == "int":
        if type(payload) is not str:
            raise TypeError("Expected hexadecimal integer text")
        value = int(payload, 16)
        if hex(value) != payload:
            raise ValueError("Expected canonical hex(integer)")
        return value
    if tag == "bytes":
        return _hex_bytes(payload)
    if tag == "ellipsis":
        if payload is not None:
            raise ValueError("Ellipsis payload must be null")
        return Ellipsis
    if tag == "str":
        raw = _hex_bytes(payload)
        value = raw.decode("utf-8", "surrogatepass")
        if value.encode("utf-8", "surrogatepass") != raw:
            raise ValueError("Noncanonical AST string bytes")
        return value
    if tag == "float":
        return _decode_float(atom)
    if tag == "complex":
        if type(payload) is not tuple or len(payload) != 2:
            raise ValueError("Complex atoms require two float components")
        real, imag = (_decode_float(item) for item in payload)
        value = complex(real, imag)
        if (struct.pack(">d", value.real), struct.pack(">d", value.imag)) != (
            struct.pack(">d", real),
            struct.pack(">d", imag),
        ):
            raise ValueError("Runtime cannot preserve these complex components")
        return value
    raise ValueError("Unknown atom tag")


def fingerprint_content_bytes(canonical_content_bytes: bytes) -> str:
    """Hash already-canonical content using graph-evidence.sha256/1's domain.

    This low-level function checks bytes type, not the future content schema or
    canonical JSON grammar. Call the typed encoder first. The future envelope
    remains separate; no digest is inserted into its own preimage. Equality
    establishes neither semantic authenticity nor author identity.
    """
    if type(canonical_content_bytes) is not bytes:
        raise TypeError("Expected exact canonical content bytes")
    return hashlib.sha256(_FINGERPRINT_DOMAIN + canonical_content_bytes).hexdigest()


def canonical_graph_evidence_v1(evidence: GraphEvidenceV1) -> bytes:
    """Canonical envelope with local reference and content/digest integrity checks.

    Reconstructed external content still requires independent semantic replay;
    matching hashes establish content identity, not authenticity or authorship.
    """
    from src.knowledge_graph.graph_evidence_builder import _validate_content

    if type(evidence) is not GraphEvidenceV1:
        raise TypeError("Expected exact graph-evidence/1 envelope")
    checked = GraphEvidenceV1(
        evidence.content, evidence.fingerprint_policy, evidence.fingerprint
    )
    _validate_content(checked.content)
    payload = canonical_value_bytes(checked.content)
    if fingerprint_content_bytes(payload) != checked.fingerprint:
        raise ValueError("Graph evidence fingerprint/content mismatch")
    return canonical_value_bytes(checked)


def decode_graph_evidence_v1(payload: bytes) -> UntrustedGraphEvidenceV1:
    """Decode canonical bytes into explicitly untrusted, immutable claims."""
    from src.knowledge_graph.graph_evidence_decoder import _decode_graph_evidence_v1

    return _decode_graph_evidence_v1(payload)
