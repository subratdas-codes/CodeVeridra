"""Authorized, pinned S1-S5 composition using the existing evidence contract.

The trusted caller supplies the plan and owns any subsequent S6 admission.
This runner returns validated data, never an admission credential or a file export.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.snapshot import ingest_snapshot
from src.knowledge_graph.admission import (
    AuthorizedProducerPlanV1,
    AuthorizedProducerRunnerV1,
)
from src.knowledge_graph.condition_association import associate_dependency_conditions
from src.knowledge_graph.conditions import extract_file_conditions
from src.knowledge_graph.consumer_contract import (
    GraphEvidenceV1,
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
)
from src.knowledge_graph.graph_snapshot import build_graph_snapshot
from src.knowledge_graph.nodes import build_graph_nodes
from src.knowledge_graph.relationships import build_graph_relationships
from src.parsing.call_resolution import resolve_calls
from src.parsing.calls import extract_snapshot_calls
from src.parsing.dependency_resolution import consolidate_dependency_resolutions
from src.parsing.imports import extract_snapshot_imports
from src.parsing.module_resolution import (
    ModuleIndexPolicy,
    build_module_index,
    resolve_imports,
)
from src.parsing.python_ast import ObservationResult, parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols


@dataclass(frozen=True, slots=True)
class _AuthorizedRunnerV1:
    _allowed_root: Path

    def __call__(self, *, plan: AuthorizedProducerPlanV1) -> GraphEvidenceV1:
        if type(plan) is not AuthorizedProducerPlanV1:
            raise TypeError("Expected an exact AuthorizedProducerPlanV1")
        # Revalidate and detach even a frozen record altered through bypass APIs.
        plan = AuthorizedProducerPlanV1(
            plan.repository_path, plan.revision, plan.producer_config
        )
        config = plan.producer_config
        if (
            config.runtime.implementation != sys.implementation.name
            or config.runtime.version != tuple(sys.version_info[:3])
        ):
            raise ValueError("Authorized runtime differs from the running producer")

        source = ingest_snapshot(
            plan.repository_path,
            plan.revision.to_shared(),
            config.ingestion.to_policy(),
            allowed_root=self._allowed_root,
        )
        parsed = parse_snapshot(source, config.parsing.to_policy())
        symbols = extract_snapshot_symbols(parsed)
        imports = extract_snapshot_imports(parsed)
        calls = extract_snapshot_calls(parsed)
        modules = build_module_index(
            imports, symbols, ModuleIndexPolicy(config.module_source_roots)
        )
        dependencies = consolidate_dependency_resolutions(
            parsed,
            calls,
            symbols,
            imports,
            modules,
            resolve_imports(imports, modules),
            resolve_calls(parsed, calls, symbols, imports, modules),
        )
        policy = config.conditions.to_policy()
        conditions = tuple(
            extract_file_conditions(entry, source, policy=policy)
            for entry in parsed.files
            if type(entry) is ObservationResult
        )
        associations = associate_dependency_conditions(
            parsed, source, modules, dependencies, conditions, policy=policy
        )
        relationships = build_graph_relationships(
            build_graph_nodes(symbols, associations), source
        )
        snapshot = build_graph_snapshot(relationships, source)
        graph = build_graph_evidence_v1(snapshot, parsed, producer_config=config)
        # Finish existing reference/digest/encoding checks before returning data.
        # Failures propagate; there is no cache, partial result or live admission.
        canonical_graph_evidence_v1(graph)
        return graph


def make_authorized_runner_v1(*, allowed_root: str) -> AuthorizedProducerRunnerV1:
    """Capture an existing trusted directory independently of future plans.

    S1 enforces that the plan names this exact ordinary Git checkout, not a child
    repository or a different root. Filesystem/Git administration must remain
    trusted and stable, as required by the existing ingestion boundary.
    """
    if type(allowed_root) is not str:
        raise TypeError("Expected allowed_root as a string")
    if not allowed_root.strip():
        raise ValueError("Expected a nonempty allowed_root")
    root = Path(allowed_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected allowed_root to name a directory")
    return _AuthorizedRunnerV1(root)
