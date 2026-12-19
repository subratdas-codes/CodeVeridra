"""Fixed test-only worker; its argv plan is independent of received evidence.

Reports are assertion diagnostics, not a new graph wire format or credentials.
The script imports only the trusted implementation beside this file, never code
from the analyzed repository. It is not a production CLI or isolation boundary.
"""

# The fixed test script must also work with isolated Python and an unrelated cwd.
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion.snapshot import IngestionPolicy
from src.knowledge_graph import admission as s6
from src.knowledge_graph.adjacency import (
    IndexLimitsV1,
    build_adjacency_index_v1,
    release_adjacency_index_v1,
)
from src.knowledge_graph.conditions import ConditionPolicy
from src.knowledge_graph.consumer_contract import (
    SUPPORTED_PRODUCER_VERSIONS,
    ConditionConfigV1,
    IngestionConfigV1,
    ParserRuntimeV1,
    ParsingConfigV1,
    ProducerConfigV1,
    RevisionV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
    validate_replayed_graph_evidence_v1,
)
from src.knowledge_graph.export import make_authorized_runner_v1
from src.knowledge_graph.traversal import (
    TraversalBudgetV1,
    TraversalPolicyV1,
    expand_neighborhood_v1,
)
from src.parsing.python_ast import SnapshotParsePolicy
from src.schemas.graph import RelationKind

IMPLEMENTATION = "7e454ae08da8ce7f0809b257952c155e44e52796"


def bounded_read(path, limit):
    if limit <= 0:
        raise ValueError("Expected positive test artifact limit")
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Test artifact size limit exceeded")
    return raw


def trusted_plan(args):
    """Only trusted controller arguments and this fixed profile select a plan."""
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 11, 9):
        raise RuntimeError("Test harness requires approved CPython 3.11.9")
    config = ProducerConfigV1(
        SUPPORTED_PRODUCER_VERSIONS,
        IMPLEMENTATION,
        ParserRuntimeV1("cpython", (3, 11, 9), (3, 11), "CVA1"),
        IngestionConfigV1.from_policy(
            IngestionPolicy(skip_unsupported=args.profile != "strict")
        ),
        ParsingConfigV1.from_policy(SnapshotParsePolicy()),
        ConditionConfigV1.from_policy(ConditionPolicy()),
        ("one", "two") if args.profile == "alternatives" else ("",),
    )
    return s6.AuthorizedProducerPlanV1(
        args.root, RevisionV1(args.repo_id, args.commit), config
    )


def span(value):
    return [
        value.start_line,
        value.start_byte_column,
        value.end_line,
        value.end_byte_column,
    ]


def describe(graph):
    content = graph.content
    conditions = {c.identity: c for c in content.conditions}
    rows = []
    for record in content.records:
        guards = record.context.execution_guards
        rows.append(
            {
                "identity": record.identity,
                "owner": record.source_owner_id,
                "site": record.site.to_shared().model_dump(mode="json"),
                "definition_symbol": record.definition_symbol_id,
                "target": record.representable_target_id,
                "candidate_ids": record.representable_candidate_ids,
                "omissions": record.nonrepresentable_reasons,
                "call": None
                if record.call is None
                else {
                    "text": record.call.source.text,
                    "span": span(record.call.source.span),
                },
                "guards": None
                if guards is None
                else [
                    {
                        "condition": guard.condition,
                        "branch": guard.branch,
                        "header": conditions[guard.condition].header.text,
                        "header_span": span(conditions[guard.condition].header.span),
                        "transition": None
                        if guard.transition is None
                        else {
                            "text": guard.transition.header.text,
                            "span": span(guard.transition.header.span),
                            "next_condition": guard.transition.next_condition,
                        },
                    }
                    for guard in guards
                ],
            }
        )
    return {
        "revision": content.revision.to_shared().model_dump(mode="json"),
        "fingerprint": graph.fingerprint,
        "files": [f.to_shared().model_dump(mode="json") for f in content.files],
        "symbols": [s.to_shared().model_dump(mode="json") for s in content.symbols],
        "sources": dict(content.source_texts),
        "occurrences": rows,
        "control_flow_complete": content.control_flow_complete,
    }


def receive(args, raw, plan, producer, report):
    owner = receipt = scope = handle = index = trace = None
    try:
        report["phase"] = "decode"
        candidate = decode_graph_evidence_v1(raw)
        report["decoded"] = True
        report["phase"] = "independent_producer"
        owner = s6.create_admission_authority_v1(
            plan=plan, producer=producer, limits=s6.AuthorityLimitsV1()
        )
        receipt = s6.run_authorized_producer_v1(owner)
        fresh = s6.get_producer_output_v1(owner, receipt)
        report["phase"] = "full_replay"
        checked = validate_replayed_graph_evidence_v1(
            candidate, independently_rebuilt=fresh
        )
        assert checked is fresh
        report["canonical_equal"] = canonical_graph_evidence_v1(fresh) == raw
        assert report["canonical_equal"]
        scope = s6.open_admission_scope_v1(owner, limits=s6.AdmissionScopeLimitsV1())
        rejected = []
        for name, value in (
            ("bytes", raw),
            ("decoded", candidate),
            ("fingerprint", candidate.fingerprint),
            ("graph", fresh),
            ("metadata", {"fingerprint": candidate.fingerprint}),
        ):
            try:
                s6.lookup_issued_admission_v1(scope, value)
            except (s6.AdmissionError, TypeError):
                rejected.append(name)
            else:
                raise AssertionError("Transported value accepted as admission")
        report["credential_values_rejected"] = rejected
        report["phase"] = "replay_admission"
        handle = s6.admit_replayed_graph_evidence_v1(
            owner, scope, candidate, produced=receipt
        )
        info = s6.lookup_issued_admission_v1(scope, handle)
        report["admission_basis"] = info.basis
        if args.fault == "after-admission":
            raise RuntimeError("Intentional test failure after replay admission")
        index = build_adjacency_index_v1(scope, handle, limits=IndexLimitsV1())
        if args.seed_symbol:
            seed = next(
                s.symbol_id
                for s in fresh.content.symbols
                if s.qualified_name == args.seed_symbol
            )
        else:
            seed = plan.revision.to_shared().file_id_for("app.py")
        policy = TraversalPolicyV1(
            kinds=(RelationKind.IMPORTS,)
            if args.profile == "alternatives"
            else (RelationKind.CALLS,),
            uncertainty="explore_candidates"
            if args.profile == "alternatives"
            else "resolved_only",
        )
        trace = expand_neighborhood_v1(
            scope,
            handle,
            index,
            (seed,),
            policy=policy,
            budget=TraversalBudgetV1(2, 32, 128, 128, 8),
        )
        events = []
        for ordinal, step in enumerate(trace.steps):
            event = s6.TraversalEventRefV1(trace, ordinal)
            site = s6.get_traversal_event_site_v1(
                scope, handle, event, expected_binding=info.binding
            )
            joined = s6.get_traversal_event_evidence_v1(
                scope, handle, event, expected_binding=info.binding
            )
            assert site.site.site == joined.occurrence.site
            assert step.identity == joined.occurrence.identity
            events.append(
                {
                    "ordinal": ordinal,
                    "identity": step.identity,
                    "candidate_ordinal": step.candidate_ordinal,
                    "outcome": step.outcome,
                    "site": site.site.site.to_shared().model_dump(mode="json"),
                    "native_source": step.native_source_id,
                    "native_target": step.native_target_id,
                    "call_anchor": None
                    if joined.occurrence.call is None
                    else span(joined.occurrence.call.source.span),
                }
            )
        report.update(describe(fresh))
        report["events"] = events
        report["trace_termination"] = trace.termination
        report["phase"] = "complete"
    finally:
        if trace is not None:
            s6.release_traversal_result_v1(scope, handle, trace)
        if index is not None:
            release_adjacency_index_v1(scope, handle, index)
        if handle is not None:
            s6.invalidate_admission_v1(scope, handle)
        if scope is not None:
            s6.close_admission_scope_v1(owner, scope)
        if receipt is not None:
            s6.release_producer_run_v1(owner, receipt)
        if owner is not None:
            s6.close_admission_authority_v1(owner)
        if handle is not None:
            try:
                s6.lookup_issued_admission_v1(scope, handle)
            except s6.AdmissionError:
                report["closed_admission_rejected"] = True
            else:
                raise AssertionError("Receiver admission survived closure")
        report["cleaned_up"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("produce", "receive"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--allowed-root", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument(
        "--profile", choices=("default", "strict", "alternatives"), default="default"
    )
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--limit", type=int, default=524288)
    parser.add_argument("--seed-symbol", default="")
    parser.add_argument(
        "--fault",
        choices=("none", "sleep", "after-write", "after-admission"),
        default="none",
    )
    args = parser.parse_args()
    report = {
        "pid": os.getpid(),
        "action": args.action,
        "phase": "plan",
        "producer_invocations": 0,
    }
    code = 0
    try:
        if args.fault == "sleep":
            ready = Path(args.report).with_suffix(".ready")
            ready.write_text(json.dumps(report | {"phase": "sleep"}), encoding="utf-8")
            ready.replace(args.report)
            time.sleep(60)  # Controlled timeout probe before any parser is launched.
        plan = trusted_plan(args)
        report["trusted_revision"] = plan.revision.to_shared().model_dump(mode="json")
        report["trusted_profile"] = args.profile
        runner = make_authorized_runner_v1(allowed_root=args.allowed_root)

        def producer(*, plan):
            report["producer_invocations"] += 1
            return runner(plan=plan)

        if args.action == "produce":
            report["phase"] = "produce"
            graph = producer(plan=plan)
            raw = canonical_graph_evidence_v1(graph)
            if args.limit <= 0 or len(raw) > args.limit:
                raise ValueError("Test artifact size limit exceeded")
            with Path(args.artifact).open("xb") as stream:
                stream.write(raw)
            if args.fault == "after-write":
                raise RuntimeError("Intentional test failure after artifact write")
            report.update(describe(graph))
            report["cleaned_up"] = True  # No live S6 objects were created here.
        else:
            raw = bounded_read(args.artifact, args.limit)
            receive(args, raw, plan, producer, report)
        report["artifact_bytes"] = len(raw)
        report["canonical_sha256"] = hashlib.sha256(raw).hexdigest()
        report["status"] = "ok"
    except (ValueError, TypeError, RuntimeError, OSError, AssertionError) as exc:
        report.update(
            status="rejected", error_type=type(exc).__name__, error=str(exc)[:2000]
        )
        code = 20
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(encoded) > 262144:
        raise ValueError("Test report size limit exceeded")
    Path(args.report).write_bytes(encoded)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
