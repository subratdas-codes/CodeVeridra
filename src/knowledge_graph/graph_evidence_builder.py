"""Internal graph-evidence composition and reference checks, not external replay.

The supported public entry point lives in consumer_contract. Original pinned S1,
unmodified retained S2 and direct S4 producer decisions remain trusted inputs.
"""

import sys
from bisect import bisect_right
from codecs import lookup
from collections import defaultdict
from io import StringIO
from math import gcd
from tokenize import _get_normal_name, cookie_re

from src.knowledge_graph.call_evidence import (
    build_call_evidence_v1,
    encode_structural_ast_v1,
)
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.condition_evidence import _analyze, _span, _verification_limits
from src.knowledge_graph.consumer_contract import (
    ContextEvidenceV1,
    ExecutionConditionV1,
    FileV1,
    FrozenMap,
    GraphEvidenceContentV1,
    GraphEvidenceV1,
    GuardEvidenceV1,
    NativeCallResolutionV1,
    NativeImportResolutionV1,
    NodeV1,
    OccurrenceEvidenceV1,
    ProducerConfigV1,
    RevisionV1,
    SymbolV1,
)
from src.knowledge_graph.graph_snapshot import GraphSnapshot
from src.knowledge_graph.inventory_evidence import build_inventory_status_v1
from src.knowledge_graph.relationships import (
    RepresentedRelationship,
    build_graph_relationships,
)
from src.knowledge_graph.resolution_evidence import _Scope, _shared_value
from src.parsing._ast_worker import ParserWorker
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    ModuleIndexPolicy,
    SourceState,
    build_module_index,
)
from src.parsing.python_ast import (
    ObservationResult,
    ParseResult,
    RejectedFile,
    SnapshotParseResult,
    _observe_file,
    observe_structure,
)
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.code import BranchKind, SymbolKind
from src.schemas.graph import NodeKind, RelationKind
from src.schemas.repository import validate_location


class _TextIndex:
    def __init__(self, files, source_texts):
        self.files = {f.file_id: f for f in files}
        self.lines, self.offsets = {}, {}
        for fid, text in source_texts.items():
            if "\x00" in text:
                raise ValueError("NUL in pinned source")
            with StringIO(text, newline="") as stream:
                lines = tuple(line.encode("utf-8") for line in stream.readlines())
            if len(lines) != self.files[fid].line_count:
                raise ValueError("Pinned source physical line count mismatch")
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(line))
            self.lines[fid], self.offsets[fid] = lines, offsets

    def location(self, location):
        file = self.files.get(location.file_id)
        if file is None:
            raise ValueError("Dangling source location")
        validate_location(location.to_shared(), file.to_shared())

    def fragment(self, span, *, materialize=True):
        self.location(span.to_location())
        lines, offsets = self.lines[span.file_id], self.offsets[span.file_id]

        def endpoint(line, column, end=False):
            if (
                end
                and line == len(lines) + 1
                and column == 0
                and lines
                and lines[-1].endswith((b"\r", b"\n"))
            ):
                return offsets[-1]
            if not 1 <= line <= len(lines):
                raise ValueError("Byte span exceeds source")
            physical = lines[line - 1].rstrip(b"\r\n")
            if column > len(physical) or (
                column < len(physical) and physical[column] & 0xC0 == 0x80
            ):
                raise ValueError("Invalid UTF-8 byte boundary")
            return offsets[line - 1] + column

        first = endpoint(span.start_line, span.start_byte_column)
        last = endpoint(span.end_line, span.end_byte_column, True)
        if not materialize:
            return ""
        # A fragment joins only the covered physical lines, not the entire file.
        start = offsets[span.start_line - 1]
        return b"".join(lines[span.start_line - 1 : span.end_line])[
            first - start : last - start
        ].decode("utf-8")

    def check(self, fragment):
        if self.fragment(fragment.span) != fragment.text:
            raise ValueError("Evidence fragment differs from pinned source")


def _validate_content(content: GraphEvidenceContentV1) -> None:
    """Check complete detached references/spans, not producer semantic authenticity."""
    if type(content) is not GraphEvidenceContentV1:
        raise TypeError("Expected graph-evidence/1 content")
    text = _TextIndex(content.files, content.source_texts)
    files = text.files
    symbols = {s.symbol_id: s for s in content.symbols}
    nodes = {n.node_id: n for n in content.nodes}
    conditions = {c.identity: c for c in content.conditions}
    records = {r.identity: r for r in content.records}
    successful = set(content.inventory.successful_file_ids)
    skipped = {s.path_bytes for s in content.inventory.discovery_skips} | {
        s.entry.path.encode("utf-8") for s in content.inventory.content_skips
    }
    skip_reasons = {s.path_bytes: s.reason for s in content.inventory.discovery_skips}
    skip_reasons.update(
        {
            s.entry.path.encode("utf-8"): s.reason_code
            for s in content.inventory.content_skips
        }
    )
    if any(f.path.encode("utf-8") in skipped for f in files.values()):
        raise ValueError("Admitted/skipped source overlap")
    for symbol in symbols.values():
        text.location(symbol.location)

    def node(node_id, *, fid=None, kind=None):
        value = nodes.get(node_id)
        if value is None or (kind is not None and value.kind is not kind):
            raise ValueError("Dangling or wrong-kind graph endpoint")
        owner = (
            node_id
            if value.kind is NodeKind.FILE
            else symbols[node_id].location.file_id
        )
        if fid is not None and owner != fid:
            raise ValueError("Graph owner belongs to another file")

    def module(value):
        if value.source_root not in content.producer_config.module_source_roots:
            raise ValueError("Module source root outside declared configuration")
        if value.source_file_id is not None:
            file = files.get(value.source_file_id)
            if file is None or file.path != value.path:
                raise ValueError("Dangling or contradictory module source")
            if (value.state is SourceState.PARSED) != (file.file_id in successful):
                raise ValueError(
                    "Module source state disagrees with processing inventory"
                )
        elif (
            value.state is SourceState.SKIPPED
            and skip_reasons.get(value.path.encode("utf-8")) != value.reason_code
        ):
            raise ValueError("Skipped module lacks original inventory/reason")

    for condition in conditions.values():
        text.check(condition.ast_expression)
        text.check(condition.header)
    transitions = {}

    def guards(sequence):
        if sequence is None:
            return
        for guard in sequence:
            if guard.condition not in conditions:
                raise ValueError("Dangling condition guard")
            transition = guard.transition
            if guard.branch is BranchKind.IF_FALSE and transition is None:
                raise ValueError("False guard lacks required transition evidence")
            if transition is not None:
                text.check(transition.header)
                prior = transitions.setdefault(guard.condition, transition)
                if prior != transition:
                    raise ValueError("Contradictory transition evidence")
                if transition.next_condition is not None:
                    following = conditions.get(transition.next_condition)
                    if (
                        following is None
                        or following.header_keyword != "elif"
                        or following.header != transition.header
                    ):
                        raise ValueError("Dangling or contradictory elif transition")

    definitions, ordinals = [], defaultdict(list)
    for record in content.records:
        kind, fid, ordinal = record.identity
        text.location(record.site)
        text.fragment(record.context.source_span, materialize=False)
        node(record.source_owner_id, fid=fid)
        for owner in (record.context.lexical_owner_id, record.context.body_owner_id):
            if owner is not None:
                node(owner, fid=fid, kind=NodeKind.SYMBOL)
        if record.context.body_owner_id is not None:
            owner = symbols[record.context.body_owner_id]
            expected_kinds = (
                {SymbolKind.CLASS}
                if record.context.execution_context == "class_body"
                else {SymbolKind.FUNCTION, SymbolKind.METHOD}
            )
            if owner.kind not in expected_kinds or not (
                owner.location.start_line
                <= record.site.start_line
                <= record.site.end_line
                <= owner.location.end_line
            ):
                raise ValueError("Execution-body ownership kind/range disagrees")
        guards(record.context.lexical_guards)
        guards(record.context.execution_guards)
        if kind is RelationKind.DEFINES:
            symbol = symbols[record.definition_symbol_id]
            if (
                symbol.location != record.site
                or symbol.qualified_name != record.native_target_text
            ):
                raise ValueError("Definition location/name disagrees with symbol")
            definitions.append(record.definition_symbol_id)
        else:
            ordinals[kind, fid].append(ordinal)
            if kind is RelationKind.CALLS:
                text.check(record.call.source)
                text.check(record.call.callee)
            elif text.fragment(record.context.source_span) != record.native_target_text:
                raise ValueError("Import text differs from source span")
            resolution = record.native_resolution
            if type(resolution) is NativeImportResolutionV1:
                for candidate in resolution.module.candidates:
                    module(candidate)
                if resolution.member is not None:
                    for candidate in resolution.member.candidates:
                        if (
                            candidate.source_root
                            not in content.producer_config.module_source_roots
                        ):
                            raise ValueError("Member source root outside configuration")
                        if candidate.source_file_id is not None:
                            file = files.get(candidate.source_file_id)
                            if (
                                file is None
                                or file.path != candidate.path
                                or (candidate.state is SourceState.PARSED)
                                != (file.file_id in successful)
                            ):
                                raise ValueError(
                                    "Dangling or contradictory member source"
                                )
                        elif (
                            candidate.state is SourceState.SKIPPED
                            and candidate.path.encode("utf-8") not in skipped
                        ):
                            raise ValueError(
                                "Skipped member absent from source inventory"
                            )
                        if candidate.symbol_id is not None:
                            node(
                                candidate.symbol_id,
                                fid=candidate.source_file_id,
                                kind=NodeKind.SYMBOL,
                            )
            elif type(resolution) is NativeCallResolutionV1:
                for binding in resolution.bindings:
                    text.location(binding.location)
                    if binding.scope_symbol_id is not None:
                        node(
                            binding.scope_symbol_id,
                            fid=binding.location.file_id,
                            kind=NodeKind.SYMBOL,
                        )
                    if binding.import_identity is not None:
                        imported = records.get(binding.import_identity)
                        if (
                            imported is None
                            or imported.identity[0] is not RelationKind.IMPORTS
                            or imported.site != binding.location
                        ):
                            raise ValueError(
                                "Dangling or contradictory native import binding"
                            )
            consolidated = record.consolidated_resolution
            for target in (
                (consolidated.selected,)
                if consolidated.selected
                else consolidated.candidates
            ):
                if target.module is not None:
                    module(target.module)
                else:
                    node(target.symbol_id, kind=NodeKind.SYMBOL)
        endpoints = (
            (record.representable_target_id,)
            if record.representable_target_id is not None
            else record.representable_candidate_ids
        )
        for endpoint in endpoints:
            node(
                endpoint,
                kind=NodeKind.SYMBOL
                if kind in (RelationKind.CALLS, RelationKind.DEFINES)
                else None,
            )
        if record.shared_value is not None:
            expected = tuple(
                ExecutionConditionV1(
                    conditions[g.condition].ast_expression.text,
                    g.branch,
                    conditions[g.condition].ast_expression.span.to_location(),
                )
                for g in record.context.execution_guards
            )
            if record.shared_value.conditions != expected:
                raise ValueError("Shared guards disagree with condition evidence")
    if definitions != list(symbols):
        raise ValueError("Missing or extra native symbol definition")
    for values in ordinals.values():
        if values != list(range(len(values))):
            raise ValueError("Incomplete native dependency ordinal accounting")


def _source_byte_lengths(text: str, limit: int) -> tuple[int, ...]:
    """Conservative size alternatives, never an inferred historical encoding.

    S1 allows only ASCII, Latin-1, UTF-8 and UTF-8-SIG. The first two use one
    byte per representable character; UTF-8 uses scalar widths and SIG may add
    three BOM bytes. The retained declaration restricts the alternatives, using
    the pinned Python 3.11 detector's ASCII syntax and alias normalization. ASCII
    syntax is unchanged by every supported decoder, even in non-ASCII comments.
    No source bytes are reconstructed and no source text is re-encoded.
    """
    if len(text) > limit:
        raise ValueError("Decoded source length exceeds declared blob byte limit")
    utf8_width = 0
    latin1_possible = True
    for character in text:
        scalar = ord(character)
        utf8_width += 1 + (scalar > 0x7F) + (scalar > 0x7FF) + (scalar > 0xFFFF)
        latin1_possible = latin1_possible and scalar <= 0xFF
    with StringIO(text, newline="") as stream:
        first = stream.readline()
        declaration = cookie_re.match(first)
        index = 0
        while index < len(first) and first[index] in " \t\f":
            index += 1
        # Native blank_re: only a blank/comment first line admits a line-2 cookie.
        if declaration is None and (index == len(first) or first[index] in "#\r\n"):
            declaration = cookie_re.match(stream.readline())
    normalized = _get_normal_name(declaration.group(1)) if declaration else "utf-8"
    try:
        codec = lookup(normalized).name
    except LookupError as error:
        raise ValueError("Unknown accepted source encoding declaration") from error
    if (codec == "ascii" and text.isascii()) or (
        codec == "iso8859-1" and latin1_possible
    ):
        sizes = {len(text)}
    elif codec in {"utf-8", "utf-8-sig"}:
        sizes = set()
        # A leading decoded FEFF requires another original BOM: S1 always
        # consumes the first UTF-8 BOM. Native cookies permit a BOM only when
        # their normalized spelling is exactly 'utf-8', not merely an alias.
        if not text.startswith("\ufeff"):
            sizes.add(utf8_width)
        if normalized == "utf-8":
            sizes.add(utf8_width + 3)
    else:
        raise ValueError("Accepted source contradicts supported codec declaration")
    bounded = tuple(sorted(size for size in sizes if size <= limit))
    if not bounded:
        raise ValueError("Supported source codecs exceed declared blob byte limit")
    return bounded


def _configuration(source, parsed, config):
    """Check retained facts; declarations do not prove historical invocation."""
    if (
        tuple(sys.version_info[:3]) != config.runtime.version
        or sys.implementation.name != config.runtime.implementation
    ):
        raise ValueError(
            "Declared parser runtime differs from current producer runtime"
        )
    ip, pp = config.ingestion, config.parsing
    stats = source.stats
    if (
        stats.eligible_files > ip.max_eligible_files
        or stats.accepted_bytes > ip.max_source_bytes
        or stats.accepted_bytes > stats.accepted_files * ip.blob_max_bytes
        or stats.eligible_files + stats.discovery_skips > ip.discovery_max_entries
        or (source.content_skips and not ip.skip_unsupported)
    ):
        raise ValueError("Ingestion inventory/statistics contradict declared policy")
    sizes = {
        fid: _source_byte_lengths(text, ip.blob_max_bytes)
        for fid, text in source.source_texts.items()
    }
    minimum_bytes = sum(values[0] for values in sizes.values())
    maximum_bytes = sum(values[-1] for values in sizes.values())
    if not minimum_bytes <= stats.accepted_bytes <= maximum_bytes:
        raise ValueError(
            "Accepted byte total contradicts supported source codec bounds"
        )
    # Every feasible sum differs from its minimum by a multiple of this gcd.
    # This is only a necessary test, not a combinatorial encoding reconstruction.
    step = 0
    for values in sizes.values():
        for value in values[1:]:
            step = gcd(step, value - values[0])
    if step and (stats.accepted_bytes - minimum_bytes) % step:
        raise ValueError("Accepted byte total contradicts source codec size increments")
    paths = [f.path for f in source.files.values()] + [
        s.entry.path for s in source.content_skips
    ]
    excluded = set(ip.excluded_directories)
    if any(excluded.intersection(path.split("/")[:-1]) for path in paths):
        raise ValueError("Admitted path contradicts directory exclusion policy")
    # S1 validates six-byte modes and full-width object IDs in every -r -z
    # ls-tree record: MODE SP blob SP OID TAB PATH NUL. Missing modes/IDs are
    # not reconstructed. Their widths give a necessary lower bound; known
    # submodule records use "commit", two bytes longer than "blob".
    header_bytes = len(source.revision.commit) + 14
    minimum_listing_bytes = sum(
        header_bytes + len(path.encode("utf-8")) for path in paths
    )
    for skip in source.discovery_skips:
        minimum_listing_bytes += (
            header_bytes
            + len(skip.path_bytes)
            + (2 if skip.reason == "submodule" else 0)
        )
        # Invalid/unsupported paths, symlinks and submodules take precedence
        # over exclusions. Only these two later outcomes constrain the policy.
        if skip.reason in {"excluded_directory", "extension"}:
            matches = bool(
                excluded.intersection(skip.path_bytes.decode("utf-8").split("/")[:-1])
            )
            if matches != (skip.reason == "excluded_directory"):
                raise ValueError(
                    "Discovery skip contradicts directory exclusion policy"
                )
    if minimum_listing_bytes > ip.discovery_max_output_bytes:
        raise ValueError("Discovery listing exceeds declared byte policy lower bound")
    # Decode failures need a nonempty blob to pass BOTH earlier size checks.
    # Discovery reads entries in raw path order. Use both retained earlier
    # lower bounds and the aggregate less later capacity, never exact sizes.
    accepted = sorted(
        (f.path.encode("utf-8"), sizes[f.file_id]) for f in source.files.values()
    )
    accepted_paths = [path for path, _ in accepted]
    lower_prefix, upper_prefix = [0], [0]
    for _, values in accepted:
        lower_prefix.append(lower_prefix[-1] + values[0])
        upper_prefix.append(upper_prefix[-1] + values[-1])
    for skip in source.content_skips:
        if skip.reason_code == "blob_too_large":
            continue  # This size rejection precedes the collection-byte check.
        index = bisect_right(accepted_paths, skip.entry.path.encode("utf-8"))
        later_capacity = upper_prefix[-1] - upper_prefix[index]
        earlier_minimum = max(
            lower_prefix[index], stats.accepted_bytes - later_capacity
        )
        if ip.blob_max_bytes == 0 or earlier_minimum >= ip.max_source_bytes:
            raise ValueError("Content skip contradicts declared byte policy")
    admitted = sum(
        len(t) for t in source.source_texts.values() if len(t) <= pp.max_characters
    )
    if (
        len(parsed.files) > pp.max_files
        or admitted != parsed.stats.admitted_characters
        or admitted > pp.max_total_characters
        or parsed.stats.retained_nodes > pp.max_retained_nodes
        or parsed.stats.retained_observations > pp.max_retained_observations
    ):
        raise ValueError("Parse inventory/statistics contradict declared policy")
    for entry in parsed.files:
        if type(entry) is ObservationResult:
            if (
                len(source.source_texts[entry.parsed.source_file.file_id])
                > pp.max_characters
            ):
                raise ValueError("Successful parse exceeds declared size policy")
            observed = observe_structure(
                entry.parsed, max_nodes=pp.max_nodes, max_depth=pp.max_depth
            )
            if observed != entry:
                raise ValueError(
                    "Retained AST observations/counts contradict parsing policy"
                )
    rejected = [e for e in parsed.files if type(e) is RejectedFile]
    if rejected:
        with ParserWorker() as worker:
            for entry in rejected:
                replayed = _observe_file(
                    worker,
                    entry.source_file,
                    source.source_texts[entry.source_file.file_id],
                    pp.to_policy(),
                )
                if replayed != entry:
                    raise ValueError(
                        "Rejection contradicts pinned source/declared parsing policy"
                    )


def _context(context, analysis, text):
    file, rows, syntax, transitions = analysis
    indexed = {c.identity: c for c in syntax}

    def guards(sequence):
        if sequence is None:
            return None
        result = []
        for guard in sequence:
            identity = file.file_id, guard.condition_ordinal
            if identity not in indexed:
                raise ValueError("Dangling native condition reference")
            transition = (
                transitions.get(identity)
                if guard.condition.branch is BranchKind.IF_FALSE
                else None
            )
            if guard.condition.branch is BranchKind.IF_FALSE and transition is None:
                raise ValueError("False guard lacks owned transition")
            result.append(GuardEvidenceV1(identity, guard.condition.branch, transition))
        return tuple(result)

    span = _span(file.file_id, rows[context.node_ordinal][0])
    text.fragment(span, materialize=False)
    if span.to_location().to_shared() != context.location:
        raise ValueError("Native context span/location disagreement")
    return ContextEvidenceV1(
        context.node_ordinal,
        context.node_kind,
        span,
        context.lexical_owner.symbol_id if context.lexical_owner else None,
        context.body_owner.symbol_id if context.body_owner else None,
        context.definition_field,
        context.execution_context,
        guards(context.lexical_guards),
        guards(context.execution_guards),
        context.limitations,
        _verification_limits(rows, context.node_ordinal, context),
    )


def _build_graph_evidence_v1(snapshot, parsed, *, producer_config):
    from src.knowledge_graph.consumer_serialization import (
        canonical_value_bytes,
        fingerprint_content_bytes,
    )

    if (
        type(snapshot) is not GraphSnapshot
        or type(parsed) is not SnapshotParseResult
        or type(producer_config) is not ProducerConfigV1
    ):
        raise TypeError(
            "Expected trusted graph, parse result and explicit producer configuration"
        )
    # Owning copy/revalidation, preserving the approved exact field boundary.
    producer_config = ProducerConfigV1(
        producer_config.versions,
        producer_config.implementation_commit,
        producer_config.runtime,
        producer_config.ingestion,
        producer_config.parsing,
        producer_config.conditions,
        producer_config.module_source_roots,
    )
    source = snapshot.ingestion  # Exactly once: preserves actual original bytes.
    if type(parsed.files) is not tuple:
        raise TypeError("Expected immutable retained parse inventory")
    for entry in parsed.files:
        if type(entry) is ObservationResult:
            if (
                type(entry.parsed) is not ParseResult
                or type(entry.visited_nodes) is not int
                or entry.visited_nodes < 1
            ):
                raise TypeError(
                    "Expected typed retained AST and exact positive visit count"
                )
            # Bound/validate malformed structures before native symbol walkers.
            encode_structural_ast_v1(
                entry.parsed.outcome,
                max_nodes=min(producer_config.parsing.max_nodes, 100_000),
            )
        elif type(entry) is not RejectedFile:
            raise TypeError("Unknown retained parse inventory entry")
    status = build_inventory_status_v1(source, parsed)
    _configuration(source, parsed, producer_config)
    symbols = extract_snapshot_symbols(parsed)
    ni = snapshot.inventory.node_inventory
    if (
        symbols.symbols != ni.symbols
        or symbols.successful_files != ni.successful_files
        or symbols.rejected_files != ni.rejected_files
    ):
        raise ValueError("Native symbols/parse inventories disagree")
    index = build_module_index(
        extract_snapshot_imports(parsed),
        symbols,
        ModuleIndexPolicy(producer_config.module_source_roots),
    )
    policy = producer_config.conditions.to_policy()
    associations = associate_dependency_conditions(
        parsed,
        source,
        index,
        ni.associations.dependencies,
        ni.associations.conditions,
        policy=policy,
    )
    if associations != ni.associations:
        raise ValueError("Native dependency/condition associations disagree")
    canonical = build_graph_relationships(ni, source)
    if snapshot.records != canonical.records or dict(snapshot.by_identity) != {
        r.identity: r for r in canonical.records
    }:
        raise ValueError("Incomplete/contradictory native relationship accounting")
    files = tuple(
        FileV1.from_shared(f)
        for f in sorted(ni.files.values(), key=lambda f: f.path.encode("utf-8"))
    )

    text = _TextIndex(files, source.source_texts)
    successful = {
        entry.parsed.source_file.file_id: entry
        for entry in parsed.files
        if type(entry) is ObservationResult
    }
    required_contexts = defaultdict(set)
    for record in snapshot.records:
        required_contexts[record.identity[1]].add(record.context.node_ordinal)
    contexts, conditions = {}, []
    for native in associations.conditions:
        fid = native.source_file.file_id
        analysis = _analyze(successful[fid], source, native, policy)
        conditions.extend(analysis[2])
        contexts[fid] = {
            site.node_ordinal: _context(site, analysis, text)
            for site in native.sites
            if site.node_ordinal in required_contexts[fid]
        }
    scope, records = _Scope(ni), []
    for original in snapshot.records:
        kind, fid, _ = original.identity
        represented = type(original) is RepresentedRelationship
        value = original.value if represented else original
        context = contexts[fid][original.context.node_ordinal]
        dep = original.association.dependency if original.association else None
        native = scope.native(dep) if dep is not None else None
        consolidated = scope.consolidated(dep) if dep is not None else None
        call = (
            build_call_evidence_v1(
                successful[fid],
                source,
                dep.resolution.occurrence,
                relationship=original,
            )
            if kind is RelationKind.CALLS
            else None
        )
        records.append(
            OccurrenceEvidenceV1(
                original.identity,
                value.source_id,
                context.source_span.to_location(),
                value.target_text,
                original.definition.symbol_id
                if original.definition is not None
                else None,
                call,
                context,
                native,
                consolidated,
                _shared_value(original) if represented else None,
                value.target_id if represented else value.representable_target_id,
                value.candidate_ids
                if represented
                else value.representable_candidate_ids,
                ()
                if represented
                else tuple(scope.target(t) for t in value.unrepresented_targets),
                () if represented else value.reasons,
            )
        )
    content = GraphEvidenceContentV1(
        "codeveridra.graph-evidence/1",
        RevisionV1.from_shared(source.revision),
        producer_config,
        files,
        FrozenMap(source.source_texts),
        tuple(
            SymbolV1.from_shared(s) for s in canonical.node_inventory.symbols.values()
        ),
        tuple(NodeV1.from_shared(n) for n in canonical.node_inventory.nodes.values()),
        status,
        tuple(conditions),
        tuple(records),
        tuple(r.identity for r in records if r.shared_value is not None),
        tuple(r.identity for r in records if r.shared_value is None),
        False,
    )
    _validate_content(content)
    return GraphEvidenceV1(
        content,
        "codeveridra.graph-evidence.sha256/1",
        fingerprint_content_bytes(canonical_value_bytes(content)),
    )
