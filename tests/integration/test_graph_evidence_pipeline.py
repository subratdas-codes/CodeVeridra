"""Pinned historical S1-S5 to complete evidence; analyzed source is never executed."""

import hashlib
import json
from dataclasses import replace

import pytest

from src.ingestion.snapshot import ingest_snapshot
from src.knowledge_graph.consumer_contract import (
    build_graph_evidence_v1,
    canonical_graph_evidence_v1,
)
from src.knowledge_graph.consumer_serialization import canonical_value_bytes
from src.schemas.graph import RelationKind, Resolution
from src.schemas.repository import CommitRef
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_graph_evidence_builder import configuration, producers

APP = (
    "# coding: latin-1\r\n"
    "from lib import send\r\n"
    "if (\r\n    caf\u00e9\r\n):\r\n"
    "    send(); send()\r\n"
    "elif fallback:\r\n"
    "    factory()()\r\n"
    "else:\r\n"
    "    missing()\r\n"
    "if flag:\r\n def choose(): pass\r\nelse:\r\n def choose(): pass\r\n"
    "choose()\r\n"
    "anon = lambda: hidden()\r\n"
    "import ns\r\n"
)


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    root = tmp_path_factory.mktemp("graph-evidence-history")
    raw = APP.encode("latin-1")
    revision = commit_fixture(
        root,
        {
            "app.py": raw,
            "lib.py": b"def send(): pass\n",
            "bad.py": b"if :",
            "binary.py": b"x\x00y",
            "ns/leaf.py": b"",
            "notes.txt": b"excluded",
        },
    )
    write_files(root, {"app.py": "newer_only()\n", "lib.py": "def refund(): pass\n"})
    git(root, "add", "app.py", "lib.py")
    git(root, "commit", "-m", "second historical evidence revision")
    newer = CommitRef(repo_id=revision.repo_id, commit=git(root, "rev-parse", "HEAD"))
    write_files(root, {"app.py": "dirty_only()\n", "lib.py": "def dirty(): pass\n"})
    config = configuration()
    # Materialize/capture effective policies before these exact producer calls.
    old_source = ingest_snapshot(
        root, revision, config.ingestion.to_policy(), allowed_root=root
    )
    old_graph, old_parsed, _ = producers(config=config, source=old_source)
    new_source = ingest_snapshot(
        root, newer, config.ingestion.to_policy(), allowed_root=root
    )
    new_graph, new_parsed, _ = producers(config=config, source=new_source)
    old = {"source": old_source, "parsed": old_parsed, "authorized_fixture_root": root}
    new = {"source": new_source, "parsed": new_parsed}
    evidence = build_graph_evidence_v1(old_graph, old["parsed"], producer_config=config)
    return revision, newer, raw, old_graph, old, new_graph, new, config, evidence


def test_historical_source_original_bytes_both_p1_representations(history):
    revision, _, raw, graph, stages, _, _, _, evidence = history
    content = evidence.content
    fid = revision.file_id_for("app.py")
    assert content.revision.to_shared() == revision
    assert content.source_texts[fid] == APP
    assert graph.ingestion.stats.accepted_bytes == len(raw) + 17 + 4
    assert len(APP.encode("utf-8")) == len(raw) + 1
    assert graph.ingestion.stats == stages["source"].stats
    calls = [r for r in content.records if r.identity[0] is RelationKind.CALLS]
    first, second = calls[:2]
    assert first.identity == (RelationKind.CALLS, fid, 0)
    assert second.identity == (RelationKind.CALLS, fid, 1)
    assert first.call.source.text == second.call.source.text == "send()"
    assert first.call.callee.text == first.call.selector.text == "send"
    assert (
        first.call.source.span.start_line,
        first.call.source.span.start_byte_column,
        first.call.source.span.end_byte_column,
    ) == (6, 4, 10)
    assert (
        second.call.source.span.start_line,
        second.call.source.span.start_byte_column,
        second.call.source.span.end_byte_column,
    ) == (6, 12, 18)
    condition = content.conditions[0]
    assert condition.ast_expression.text == "caf\u00e9"
    assert (
        condition.ast_expression.span.start_line,
        condition.ast_expression.span.start_byte_column,
        condition.ast_expression.span.end_byte_column,
    ) == (4, 4, 9)
    assert condition.header.text == "if (\r\n    caf\u00e9\r\n):"
    assert (condition.header.span.start_line, condition.header.span.end_line) == (3, 5)
    assert first.context.execution_guards[0].branch.value == "if_true"


def test_complete_native_layers_guards_transitions_and_inventory(history):
    revision, _, _, graph, _, _, _, _, evidence = history
    content = evidence.content
    fid = revision.file_id_for("app.py")
    calls = [r for r in content.records if r.identity[0] is RelationKind.CALLS]
    assert [r.call.source.text for r in calls] == [
        "send()",
        "send()",
        "factory()()",
        "factory()",
        "missing()",
        "choose()",
        "hidden()",
    ]
    elif_guards = calls[2].context.execution_guards
    assert [(g.condition, g.branch.value) for g in elif_guards] == [
        ((fid, 0), "if_false"),
        ((fid, 1), "if_true"),
    ]
    assert elif_guards[0].transition.header.text == "elif fallback:"
    assert elif_guards[0].transition.next_condition == (fid, 1)
    else_guards = calls[4].context.execution_guards
    assert [(g.condition, g.branch.value) for g in else_guards] == [
        ((fid, 0), "if_false"),
        ((fid, 1), "if_false"),
    ]
    assert [g.transition.header.text for g in else_guards] == [
        "elif fallback:",
        "else:",
    ]
    assert calls[5].native_resolution.state is Resolution.UNCERTAIN
    assert len(calls[5].native_resolution.candidate_ids) == 2
    assert calls[-1].context.execution_guards is None
    assert calls[-1].shared_value is None
    imported = next(
        r for r in content.records if r.native_target_text == "from lib import send"
    )
    assert (
        imported.native_resolution.member.selected
        == imported.native_resolution.member.candidates[0]
    )
    assert (
        imported.consolidated_resolution.candidates
        == imported.shared_value.candidate_ids
        == ()
    )
    assert calls[0].native_resolution.bindings[0].import_identity == imported.identity
    fileless = next(r for r in content.records if r.native_target_text == "import ns")
    assert fileless.nonrepresentable_reasons == ("fileless_targets",)
    assert fileless.unrepresented_targets[0].module.source_file_id is None
    assert tuple(r.identity for r in content.records) == tuple(
        r.identity for r in graph.records
    )
    assert len(content.records) == len(graph.symbols) + len(
        graph.inventory.node_inventory.associations.dependencies.dependencies
    )
    assert set(content.projected_identities).isdisjoint(content.omitted_identities)
    assert set(content.projected_identities) | set(content.omitted_identities) == {
        r.identity for r in content.records
    }
    assert content.inventory.rejected_files[0].source_file_id == revision.file_id_for(
        "bad.py"
    )
    assert content.inventory.content_skips[0].reason_code == "binary_content"
    assert content.inventory.discovery_skips[0].path_bytes == b"notes.txt"
    assert content.control_flow_complete is False


def test_historical_canonical_determinism_integrity_revision_and_isolation(history):
    _, _, _, graph, old, new_graph, new, config, evidence = history
    encoded = canonical_graph_evidence_v1(evidence)
    repeated = build_graph_evidence_v1(graph, old["parsed"], producer_config=config)
    assert canonical_graph_evidence_v1(repeated) == encoded
    payload = canonical_value_bytes(evidence.content)
    assert (
        evidence.fingerprint
        == hashlib.sha256(
            b"codeveridra.graph-evidence.sha256/1\0" + payload
        ).hexdigest()
    )
    assert json.loads(encoded)["fingerprint"] == evidence.fingerprint
    newer = build_graph_evidence_v1(new_graph, new["parsed"], producer_config=config)
    assert newer.fingerprint != evidence.fingerprint
    with pytest.raises(ValueError):
        build_graph_evidence_v1(graph, new["parsed"], producer_config=config)
    with pytest.raises(ValueError, match="fingerprint/content mismatch"):
        canonical_graph_evidence_v1(replace(evidence, fingerprint="0" * 64))
    original = graph.project_shared()
    disposable = graph.project_shared()
    for relationship in disposable.relationships:
        relationship.candidate_ids.clear()
        relationship.conditions.clear()
    source = graph.ingestion
    object.__setattr__(next(iter(source.files.values())), "path", "corrupted.py")
    assert graph.project_shared() == original
    assert canonical_graph_evidence_v1(evidence) == encoded


def test_historical_raw_byte_budget_uses_original_ingestion_statistic(history):
    _, _, _, graph, old, _, _, config, _ = history
    actual_bytes = old["source"].stats.accepted_bytes
    assert (
        sum(len(t.encode("utf-8")) for t in old["source"].source_texts.values())
        == actual_bytes + 1
    )
    exact = replace(
        config, ingestion=replace(config.ingestion, max_source_bytes=actual_bytes)
    )
    evidence = build_graph_evidence_v1(graph, old["parsed"], producer_config=exact)
    assert evidence.content.producer_config.ingestion.max_source_bytes == actual_bytes
    canonical_graph_evidence_v1(evidence)
    too_small = replace(
        exact, ingestion=replace(exact.ingestion, max_source_bytes=actual_bytes - 1)
    )
    with pytest.raises(ValueError, match="Ingestion inventory/statistics"):
        build_graph_evidence_v1(graph, old["parsed"], producer_config=too_small)


def test_historical_canonical_decode_stays_untrusted(history):
    from src.knowledge_graph.consumer_contract import (
        UntrustedGraphEvidenceV1,
        decode_graph_evidence_v1,
    )

    evidence = history[-1]
    result = decode_graph_evidence_v1(canonical_graph_evidence_v1(evidence))
    assert type(result) is UntrustedGraphEvidenceV1
    assert (
        result.content == evidence.content
        and result.fingerprint == evidence.fingerprint
    )
    assert result.content.source_texts == evidence.content.source_texts


@pytest.fixture(scope="module")
def independently_replayed(history):
    revision, _, _, _, old, _, _, _, _ = history
    # Authorization and policy are chosen by this trusted test boundary, NOT
    # taken from the decoded candidate. Fresh Git ingestion and all S1-S5 stages.
    root = old["authorized_fixture_root"]
    approved = configuration()
    source = ingest_snapshot(
        root, revision, approved.ingestion.to_policy(), allowed_root=root
    )
    graph, parsed, _ = producers(source=source, config=approved)
    assert source is not old["source"]
    assert parsed.files[0].parsed.outcome is not old["parsed"].files[0].parsed.outcome
    return build_graph_evidence_v1(graph, parsed, producer_config=approved)


def test_historical_independent_replay_accepts_original_and_keeps_both_p1(
    history, independently_replayed
):
    from src.knowledge_graph.consumer_contract import (
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )

    candidate = decode_graph_evidence_v1(canonical_graph_evidence_v1(history[-1]))
    accepted = validate_replayed_graph_evidence_v1(
        candidate, independently_rebuilt=independently_replayed
    )
    assert accepted is independently_replayed
    first = next(r for r in accepted.content.records if r.call)
    assert first.call.source.text == "send()" and first.call.selector.text == "send"
    assert accepted.content.conditions[0].ast_expression.text == "caf\u00e9"
    assert accepted.content.conditions[0].header.text == "if (\r\n    caf\u00e9\r\n):"
    assert any(
        r.consolidated_resolution
        and r.consolidated_resolution.state is Resolution.UNCERTAIN
        for r in accepted.content.records
    )
    assert accepted.content.omitted_identities == history[-1].content.omitted_identities


@pytest.mark.parametrize("mismatch", ["revision", "configuration"])
def test_historical_replay_wrong_revision_and_configuration(
    history, independently_replayed, mismatch
):
    from src.knowledge_graph.consumer_contract import (
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )

    _, _, _, _graph, old, newer_graph, newer, approved, original = history
    if mismatch == "revision":
        rebuilt = build_graph_evidence_v1(
            newer_graph, newer["parsed"], producer_config=approved
        )
    else:
        changed = replace(
            approved,
            ingestion=replace(
                approved.ingestion,
                max_source_bytes=approved.ingestion.max_source_bytes + 1,
            ),
        )
        root = old["authorized_fixture_root"]
        source = ingest_snapshot(
            root, history[0], changed.ingestion.to_policy(), allowed_root=root
        )
        fresh_graph, fresh_parsed, _ = producers(source=source, config=changed)
        rebuilt = build_graph_evidence_v1(
            fresh_graph, fresh_parsed, producer_config=changed
        )
    with pytest.raises(ValueError, match="canonical content"):
        validate_replayed_graph_evidence_v1(
            decode_graph_evidence_v1(canonical_graph_evidence_v1(original)),
            independently_rebuilt=rebuilt,
        )


def test_historical_replay_rejects_wrong_target_with_matching_digest(
    history, independently_replayed
):
    from src.knowledge_graph.consumer_contract import (
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )
    from tests.knowledge_graph.test_graph_evidence_decoder import seal

    wire = json.loads(canonical_graph_evidence_v1(history[-1]))
    other = next(
        s["symbol_id"]
        for s in wire["content"]["symbols"]
        if s["qualified_name"] == "choose"
    )
    call = next(r for r in wire["content"]["records"] if r["call"])
    call["native_resolution"]["target_id"] = other
    call["consolidated_resolution"]["selected"]["symbol_id"] = other
    call["shared_value"]["target_id"] = other
    call["representable_target_id"] = other
    candidate = decode_graph_evidence_v1(seal(wire))
    with pytest.raises(ValueError, match="canonical content"):
        validate_replayed_graph_evidence_v1(
            candidate, independently_rebuilt=independently_replayed
        )


def test_historical_effective_limits_preserve_original_bytes_and_artifact(history):
    from src.knowledge_graph.consumer_contract import (
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )
    from src.knowledge_graph.consumer_serialization import fingerprint_content_bytes
    from tests.knowledge_graph.test_graph_evidence_builder import _configuration_git

    revision, _, raw, graph, old, _, _, config, original = history
    root = old["authorized_fixture_root"]
    stats = graph.ingestion.stats
    listing = _configuration_git(
        root, "ls-tree", "-r", "-z", "--full-tree", revision.commit
    )
    exact = replace(
        config,
        ingestion=replace(
            config.ingestion,
            blob_max_bytes=len(raw),
            max_source_bytes=stats.accepted_bytes,
            max_eligible_files=stats.eligible_files,
            discovery_max_entries=stats.eligible_files + stats.discovery_skips,
            discovery_max_output_bytes=len(listing),
        ),
    )

    # Effective settings precede BOTH fresh producer invocations. Neither uses
    # candidate source maps/ASTs; the newer commit and dirty checkout stay ignored.
    def fresh():
        source = ingest_snapshot(
            root, revision, exact.ingestion.to_policy(), allowed_root=root
        )
        assert source.stats == stats
        assert (
            len(source.source_texts[revision.file_id_for("app.py")].encode("utf-8"))
            == len(raw) + 1
        )
        fresh_graph, fresh_parsed, _ = producers(source=source, config=exact)
        return build_graph_evidence_v1(fresh_graph, fresh_parsed, producer_config=exact)

    evidence, rebuilt = fresh(), fresh()
    restored = replace(evidence.content, producer_config=config)
    assert restored == original.content
    restored_bytes = canonical_value_bytes(restored)
    assert restored_bytes == canonical_value_bytes(original.content)
    assert fingerprint_content_bytes(restored_bytes) == original.fingerprint
    encoded = canonical_graph_evidence_v1(evidence)
    assert (
        validate_replayed_graph_evidence_v1(
            decode_graph_evidence_v1(encoded), independently_rebuilt=rebuilt
        )
        is rebuilt
    )
    with pytest.raises(ValueError, match="Discovery listing"):
        build_graph_evidence_v1(
            graph,
            old["parsed"],
            producer_config=replace(
                exact,
                ingestion=replace(
                    exact.ingestion, discovery_max_output_bytes=len(listing) - 1
                ),
            ),
        )


def test_historical_source_length_rejects_masked_limit_without_changing_artifact(
    history,
):
    _, _, raw, graph, old, _, _, config, original = history
    before = canonical_graph_evidence_v1(original)
    assert len(APP) == len(raw)  # Latin-1 character lower bound is exact here.
    limit = len(APP) - 1
    assert (
        graph.ingestion.stats.accepted_bytes
        <= graph.ingestion.stats.accepted_files * limit
    )
    changed = replace(config, ingestion=replace(config.ingestion, blob_max_bytes=limit))
    with pytest.raises(ValueError, match="Decoded source length"):
        build_graph_evidence_v1(graph, old["parsed"], producer_config=changed)
    assert (
        canonical_graph_evidence_v1(
            build_graph_evidence_v1(graph, old["parsed"], producer_config=config)
        )
        == before
    )


@pytest.mark.parametrize(
    "identifier,normalized,end_column,header,encoded_spelling",
    [
        (
            "cafe\u0301",
            "caf\u00e9",
            10,
            "if (\r\n    cafe\u0301\r\n):",
            b"cafe\xcc\x81",
        ),
        (
            "cafe\u03010\u0301",
            "caf\u00e90\u0301",
            13,
            "if (\r\n    cafe\u03010\u0301\r\n):",
            b"cafe\xcc\x810\xcc\x81",
        ),
    ],
)
def test_decomposed_unicode_historical_artifact_decode_and_independent_replay(
    tmp_path, identifier, normalized, end_column, header, encoded_spelling
):
    import ast

    from src.knowledge_graph.consumer_contract import (
        ByteSpanV1,
        decode_graph_evidence_v1,
        validate_replayed_graph_evidence_v1,
    )

    raw = (
        f"def send(): pass\r\nif (\r\n    {identifier}\r\n):\r\n    send()\r\n"
    ).encode()
    revision = commit_fixture(tmp_path, {"app.py": raw})
    write_files(tmp_path, {"app.py": b"newer()\n"})
    git(tmp_path, "add", "app.py")
    git(tmp_path, "commit", "-m", "newer revision")
    write_files(tmp_path, {"app.py": b"dirty()\n"})
    config = configuration()

    def fresh():
        # Independent pinned ingestion/AST/resolution, never candidate inputs.
        source = ingest_snapshot(
            tmp_path, revision, config.ingestion.to_policy(), allowed_root=tmp_path
        )
        graph, parsed, _ = producers(source=source, config=config)
        projected = graph.project_shared()
        evidence = build_graph_evidence_v1(graph, parsed, producer_config=config)
        assert graph.project_shared() == projected
        return evidence

    original, rebuilt = fresh(), fresh()
    content = original.content
    fid = revision.file_id_for("app.py")
    assert content.source_texts[fid].encode("utf-8") == raw
    assert ast.parse(raw).body[1].test.id == normalized
    (condition,) = content.conditions
    assert condition.identity == (fid, 0) and condition.node_ordinal == 4
    assert condition.ast_expression.text == identifier
    assert condition.ast_expression.span == ByteSpanV1(fid, 3, 4, 3, end_column)
    assert condition.header.text == header
    assert condition.header.span == ByteSpanV1(fid, 2, 0, 4, 2)
    (call,) = [r for r in content.records if r.call is not None]
    assert call.identity == (RelationKind.CALLS, fid, 0)
    assert call.native_target_text == call.call.source.text == "send()"
    assert call.call.callee.text == call.call.selector.text == "send"
    assert call.call.source.span == ByteSpanV1(fid, 5, 4, 5, 10)
    assert [(g.condition, g.branch.value) for g in call.context.execution_guards] == [
        ((fid, 0), "if_true")
    ]
    encoded = canonical_graph_evidence_v1(original)
    assert encoded_spelling in encoded
    assert canonical_graph_evidence_v1(rebuilt) == encoded
    untrusted = decode_graph_evidence_v1(encoded)
    assert (
        validate_replayed_graph_evidence_v1(untrusted, independently_rebuilt=rebuilt)
        is rebuilt
    )
    assert canonical_graph_evidence_v1(original) == encoded
