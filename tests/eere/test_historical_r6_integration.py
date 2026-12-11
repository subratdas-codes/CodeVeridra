"""Historical S1→S2→S3→K2 regression for Unicode identifiers."""

import ast
import subprocess
from pathlib import Path
from uuid import UUID

import pytest

from src.eere.obligations import generate_obligations
from src.eere.verification import (
    Decision,
    Proposition,
    trace_claim_provenance,
    verify_proposition,
)
from src.ingestion.snapshot import IngestionPolicy, ingest_snapshot
from src.parsing.python_ast import extract_source_evidence, parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.schemas.evidence import SourceEvidence, evidence_id_for
from src.schemas.generation import AnswerClaim, GeneratedAnswer, UserQuery
from src.schemas.graph import GraphNode, GraphRelationship
from src.schemas.recovery import (
    EvidenceStatus,
    ObligationKind,
    RecoveryResult,
    validate_recovery_result,
)
from src.schemas.repository import CommitRef


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(root, message):
    _git(root, "add", "--", "src/thermal.py")
    _git(
        root,
        "-c",
        "user.name=R6 Test",
        "-c",
        "user.email=r6@example.invalid",
        "commit",
        "--quiet",
        "-m",
        message,
    )
    return _git(root, "rev-parse", "HEAD")


def _handoff(repo, revision, answer_text, answer_id):
    snapshot = ingest_snapshot(repo, revision, IngestionPolicy(), allowed_root=repo)
    parsed = parse_snapshot(snapshot)
    symbols = extract_snapshot_symbols(parsed)
    assert symbols.revision == revision
    assert len(symbols.symbols) == 1
    (symbol,) = symbols.symbols.values()
    source_file = snapshot.files[symbol.location.file_id]
    assert source_file.revision == revision

    observation_result = next(
        entry
        for entry in parsed.files
        if getattr(entry, "parsed", None) is not None
        and isinstance(entry.parsed.outcome, ast.Module)
    )
    tree = observation_result.parsed.outcome
    function_index = next(
        index
        for index, observation in enumerate(observation_result.outcome)
        if observation.kind == "FunctionDef"
    )
    extracted = extract_source_evidence(observation_result, function_index, snapshot)
    assert extracted.location == symbol.location
    source_text = snapshot.source_texts[source_file.file_id]
    assert extracted.whole_lines == 'def Kelvin():\r\n    return "A"\r'
    assert extracted.fragment == 'def Kelvin():\r\n    return "A"'
    assert "Kelvin" in extracted.whole_lines
    assert tree.body[0].name == "Kelvin"

    evidence = SourceEvidence(
        evidence_id=evidence_id_for(symbol.location), location=symbol.location
    )
    assert evidence.evidence_id == evidence_id_for(symbol.location)
    assert snapshot.files[source_file.file_id] == source_file
    assert snapshot.source_texts[source_file.file_id] == source_text

    query = UserQuery(
        query_id=UUID(int=101),
        revision=revision,
        text="Where is Kelvin defined?",
    )
    (obligation,) = generate_obligations(query, files=snapshot.files)
    answer = GeneratedAnswer(
        answer_id=answer_id,
        query_id=query.query_id,
        claims=[AnswerClaim(text=answer_text, evidence_ids=[evidence.evidence_id])],
    )
    (trace,) = trace_claim_provenance(
        query,
        answer,
        obligations=(obligation,),
        evidence={evidence.evidence_id: evidence},
        files=snapshot.files,
        source_texts=snapshot.source_texts,
    )
    assert trace.citations[0].text == extracted.whole_lines
    assert trace.citations[0].evidence == evidence

    nodes = {source_file.file_id: GraphNode(node_id=source_file.file_id, kind="file")}
    nodes.update(
        {
            item.symbol_id: GraphNode(node_id=item.symbol_id, kind="symbol")
            for item in symbols.symbols.values()
        }
    )
    relationship = GraphRelationship(
        source_id=source_file.file_id,
        kind="defines",
        site=symbol.location,
        target_text="Kelvin",
        resolution="resolved",
        target_id=symbol.symbol_id,
    )
    association = Proposition(
        answer_id=answer.answer_id,
        claim_index=0,
        obligation_id=obligation.obligation_id,
        fragment=answer_text,
        owner_id=source_file.file_id,
        site=symbol.location,
        claimed_symbol_id=symbol.symbol_id,
        claimed_qualified_name=symbol.qualified_name,
    )
    args = {
        "query": query,
        "obligation": obligation,
        "trace": trace,
        "associations": [association],
        "relationships": [relationship],
        "nodes": nodes,
        "symbols": dict(symbols.symbols),
        "files": dict(snapshot.files),
        "source_texts": dict(snapshot.source_texts),
    }
    return snapshot, parsed, symbols, evidence, args


def test_historical_unicode_definition_survives_s1_s2_s3_and_k2(tmp_path):
    repo = tmp_path / "historical-repo"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    source_a = '# pinned A\r\n@decorate\r\ndef Kelvin():\r\n    return "A"\r# eof\n'
    path = repo / "src" / "thermal.py"
    path.parent.mkdir()
    path.write_bytes(source_a.encode("utf-8"))
    commit_a = _commit(repo, "historical Unicode definition")

    path.write_bytes(b'def Kelvin():\n    return "revision B"\n')
    commit_b = _commit(repo, "change definition")
    path.write_bytes(b'def Dirty():\n    return "working tree only"\n')

    revision_a = CommitRef(repo_id="temporary/r6", commit=commit_a)
    revision_b = CommitRef(repo_id="temporary/r6", commit=commit_b)
    snapshot_a, parsed_a, symbols_a, evidence_a, args = _handoff(
        repo,
        revision_a,
        "Kelvin is defined here.",
        UUID(int=102),
    )
    s2_entry = parsed_a.files[0]
    s2_tree = s2_entry.parsed.outcome
    s2_tree_before_k2 = ast.dump(s2_tree)
    assert s2_entry.parsed.source_file == next(iter(snapshot_a.files.values()))
    definition = verify_proposition(**args)
    assert definition.decision == Decision.SUPPORTED
    assert definition.supporting_ids == (evidence_a.evidence_id,)
    assert ast.dump(s2_tree) == s2_tree_before_k2
    assert symbols_a.symbols[next(iter(symbols_a.symbols))].qualified_name == "Kelvin"
    assert snapshot_a.source_texts[next(iter(snapshot_a.files))] == source_a
    assert parsed_a.revision == revision_a

    snapshot_b = ingest_snapshot(repo, revision_b, IngestionPolicy(), allowed_root=repo)
    (file_a,) = snapshot_a.files.values()
    (file_b,) = snapshot_b.files.values()
    assert file_a.path == file_b.path == "src/thermal.py"
    assert file_a.revision == revision_a and file_b.revision == revision_b
    assert file_a.file_id != file_b.file_id
    assert (
        snapshot_b.source_texts[file_b.file_id]
        == 'def Kelvin():\n    return "revision B"\n'
    )
    assert (repo / "src" / "thermal.py").read_bytes() != source_a.encode("utf-8")
    assert snapshot_a.source_texts[file_a.file_id] == source_a

    wrong_revision_query = args["query"].model_copy(update={"revision": revision_b})
    with pytest.raises(ValueError, match="snapshot|revision"):
        trace_claim_provenance(
            wrong_revision_query,
            GeneratedAnswer(
                answer_id=UUID(int=103),
                query_id=wrong_revision_query.query_id,
                claims=[
                    AnswerClaim(
                        text="Kelvin is defined.", evidence_ids=[evidence_a.evidence_id]
                    )
                ],
            ),
            obligations=(args["obligation"],),
            evidence={evidence_a.evidence_id: evidence_a},
            files=snapshot_a.files,
            source_texts=snapshot_a.source_texts,
        )

    wrong_identifier = args["associations"][0]
    wrong_args = args | {
        "associations": [
            wrong_identifier.__class__(
                **(vars(wrong_identifier) | {"claimed_qualified_name": "Other"})
            )
        ]
    }
    mismatch = verify_proposition(**wrong_args)
    assert mismatch.decision == Decision.MISMATCH
    assert mismatch.diagnostics[0].reason.value == "target_mismatch"

    runtime_query = UserQuery(
        query_id=UUID(int=104), revision=revision_a, text="Did Kelvin run?"
    )
    (runtime_obligation,) = generate_obligations(runtime_query, files=snapshot_a.files)
    assert runtime_obligation.kind == ObligationKind.RUNTIME_OBSERVATION
    open_runtime = RecoveryResult(
        obligation_id=runtime_obligation.obligation_id,
        status=EvidenceStatus.MISSING,
        reason="No independently verified runtime record.",
    )
    validate_recovery_result(
        open_runtime,
        runtime_obligation,
        runtime_query,
        max_recovery_attempts=0,
        evidence={evidence_a.evidence_id: evidence_a},
        files=snapshot_a.files,
        source_texts=snapshot_a.source_texts,
    )
    forged_runtime = RecoveryResult(
        obligation_id=runtime_obligation.obligation_id,
        status=EvidenceStatus.SATISFIED,
        supporting_evidence_ids=[evidence_a.evidence_id],
    )
    with pytest.raises(ValueError, match="runtime observation"):
        validate_recovery_result(
            forged_runtime,
            runtime_obligation,
            runtime_query,
            max_recovery_attempts=0,
            evidence={evidence_a.evidence_id: evidence_a},
            files=snapshot_a.files,
            source_texts=snapshot_a.source_texts,
        )

    checkout = Path(__file__).resolve().parents[2]
    assert not (checkout / "src" / "parsing" / "%SystemDrive%").exists()
