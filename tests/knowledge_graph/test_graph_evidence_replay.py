"""Actual producer replay and rehashed semantic tampering, never source execution."""

import json
from dataclasses import replace

import pytest

from src.knowledge_graph.consumer_contract import (
    UntrustedGraphEvidenceV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
    validate_replayed_graph_evidence_v1,
)
from tests.knowledge_graph.test_graph_evidence_builder import build, producers
from tests.knowledge_graph.test_graph_evidence_decoder import seal

ENTRIES = [("app.py", "if flag:\n def target(): pass\ndef other(): pass\ntarget()\n")]


@pytest.fixture(scope="module")
def pair():
    original = build(producers(ENTRIES))
    rebuilt = build(producers(ENTRIES))  # Independent parse/extract/resolve/build.
    return original, rebuilt


def decoded(value):
    return decode_graph_evidence_v1(canonical_graph_evidence_v1(value))


def test_exact_rebuilt_return_and_determinism(pair):
    original, rebuilt = pair
    candidate = decoded(original)
    for _ in range(2):
        assert (
            validate_replayed_graph_evidence_v1(
                candidate, independently_rebuilt=rebuilt
            )
            is rebuilt
        )
    assert candidate.content is not rebuilt.content
    assert type(candidate) is UntrustedGraphEvidenceV1
    assert not hasattr(candidate, "to_trusted")


def test_empty_replay_match():
    original, rebuilt = build(producers()), build(producers())
    assert (
        validate_replayed_graph_evidence_v1(
            decoded(original), independently_rebuilt=rebuilt
        )
        is rebuilt
    )


@pytest.mark.parametrize("value", [None, {}, b"{}", 1])
def test_argument_types(pair, value):
    original, rebuilt = pair
    with pytest.raises(TypeError):
        validate_replayed_graph_evidence_v1(value, independently_rebuilt=rebuilt)
    with pytest.raises(TypeError):
        validate_replayed_graph_evidence_v1(
            decoded(original), independently_rebuilt=value
        )


@pytest.mark.parametrize("side", ["candidate", "rebuilt"])
def test_invalid_fingerprints_rejected(pair, side):
    original, rebuilt = pair
    candidate = decoded(original)
    if side == "candidate":
        candidate = replace(candidate, fingerprint="0" * 64)
    else:
        rebuilt = replace(rebuilt, fingerprint="0" * 64)
    with pytest.raises(ValueError, match="fingerprint/content mismatch"):
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=rebuilt)


def promote_singleton(wire):
    call = next(r for r in wire["content"]["records"] if r["call"])
    assert call["native_resolution"]["state"] == "uncertain"
    (target,) = call["native_resolution"]["candidate_ids"]
    call["native_resolution"].update(
        state="resolved", target_id=target, candidate_ids=[]
    )
    (selected,) = call["consolidated_resolution"]["candidates"]
    call["consolidated_resolution"].update(
        state="resolved", selected=selected, candidates=[]
    )
    call["shared_value"].update(
        resolution="resolved", target_id=target, candidate_ids=[]
    )
    call.update(representable_target_id=target, representable_candidate_ids=[])
    return wire


def test_genuine_singleton_uncertain_cannot_be_rehashed_into_resolved(pair):
    original, rebuilt = pair
    wire = promote_singleton(json.loads(canonical_graph_evidence_v1(original)))
    candidate = decode_graph_evidence_v1(seal(wire))
    assert (
        next(
            r for r in original.content.records if r.call
        ).native_resolution.state.value
        == "uncertain"
    )
    assert (
        next(r for r in rebuilt.content.records if r.call).native_resolution.state.value
        == "uncertain"
    )
    assert (
        next(
            r for r in candidate.content.records if r.call
        ).native_resolution.state.value
        == "resolved"
    )
    with pytest.raises(ValueError, match="canonical content"):
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=rebuilt)


@pytest.mark.parametrize(
    "mode",
    [
        "target",
        "binding",
        "implementation",
        "runtime",
        "configuration",
        "limitation",
        "source",
        "candidate_order",
        "guard",
        "omission",
    ],
)
def test_structural_or_semantic_tampering_is_rejected_at_the_right_boundary(pair, mode):
    original, rebuilt = pair
    wire = json.loads(canonical_graph_evidence_v1(original))
    content = wire["content"]
    call = next(r for r in content["records"] if r["call"])
    if mode == "target":
        wire = promote_singleton(wire)
        other = next(
            s["symbol_id"] for s in content["symbols"] if s["qualified_name"] == "other"
        )
        call["native_resolution"]["target_id"] = other
        call["consolidated_resolution"]["selected"]["symbol_id"] = other
        call["shared_value"]["target_id"] = other
        call["representable_target_id"] = other
    elif mode == "binding":
        call["native_resolution"]["bindings"][0]["name"] = "other"
    elif mode == "implementation":
        content["producer_config"]["implementation_commit"] = "b" * 40
    elif mode == "runtime":
        content["producer_config"]["runtime"]["version"][2] = {"int": "0x64"}
    elif mode == "configuration":
        content["producer_config"]["ingestion"]["max_source_bytes"] = {
            "int": "0x100000000000000000"
        }
    elif mode == "limitation":
        call["context"]["verification_limitations"] = ["assert_expression"]
    elif mode == "source":
        fid = content["files"][0]["file_id"]
        content["source_texts"][fid] += "# external semantic difference\n"
        content["files"][0]["line_count"] += 1
    elif mode == "candidate_order":
        # Separate actual producer with two alternatives to test retained order.
        entries = [("app.py", "if flag:\n def f(): pass\nelse:\n def f(): pass\nf()")]
        original, rebuilt = build(producers(entries)), build(producers(entries))
        wire = json.loads(canonical_graph_evidence_v1(original))
        content = wire["content"]
        call = next(r for r in content["records"] if r["call"])
        for owner, field in [
            (call["native_resolution"], "candidate_ids"),
            (call["consolidated_resolution"], "candidates"),
            (call["shared_value"], "candidate_ids"),
            (call, "representable_candidate_ids"),
        ]:
            owner[field].reverse()
    elif mode == "guard":
        content["conditions"][0]["ast_expression"]["text"] = "fake"
    else:
        content["omitted_identities"] = [call["identity"]]
    payload = seal(wire)
    if mode in ("guard", "omission"):
        with pytest.raises(ValueError):
            decode_graph_evidence_v1(payload)
        return  # Structural rejection, not a replay-only success claim.
    candidate = decode_graph_evidence_v1(payload)
    with pytest.raises(ValueError, match="canonical content"):
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=rebuilt)


def test_no_candidate_mutation_or_wrapper_promotion(pair):
    original, rebuilt = pair
    candidate = decoded(original)
    before = canonical_graph_evidence_v1(rebuilt)
    disposable = dict(candidate.content.source_texts)
    disposable.clear()
    assert (
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=rebuilt)
        is rebuilt
    )
    assert canonical_graph_evidence_v1(rebuilt) == before
    with pytest.raises(TypeError):
        validate_replayed_graph_evidence_v1(original, independently_rebuilt=rebuilt)
    with pytest.raises(TypeError):
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=candidate)


@pytest.mark.parametrize("mode", ["guard_source", "omission_context"])
def test_internally_consistent_guard_and_omission_tampering_requires_replay(mode):
    entries = (
        [("app.py", "if flag:\n def target(): pass\ntarget()")]
        if mode == "guard_source"
        else [("app.py", "f=lambda:missing()")]
    )
    original, rebuilt = build(producers(entries)), build(producers(entries))
    wire = json.loads(canonical_graph_evidence_v1(original))
    content = wire["content"]
    if mode == "guard_source":
        fid = content["files"][0]["file_id"]
        content["source_texts"][fid] = content["source_texts"][fid].replace(
            "if flag:", "if fake:"
        )
        content["conditions"][0]["ast_expression"]["text"] = "fake"
        content["conditions"][0]["header"]["text"] = "if fake:"
        for record in content["records"]:
            if record["shared_value"]:
                for condition in record["shared_value"]["conditions"]:
                    condition["expression"] = "fake"
    else:
        (record,) = content["records"]
        assert record["context"]["execution_guards"] is None
        record["context"]["execution_guards"] = []
        record["context"]["execution_context"] = "module"
        record["nonrepresentable_reasons"] = []
        record["shared_value"] = {
            "source_id": record["source_owner_id"],
            "kind": "calls",
            "site": record["site"],
            "target_text": record["native_target_text"],
            "resolution": "unresolved",
            "target_id": None,
            "candidate_ids": [],
            "conditions": [],
        }
        content["projected_identities"] = [record["identity"]]
        content["omitted_identities"] = []
    candidate = decode_graph_evidence_v1(seal(wire))
    assert type(candidate) is UntrustedGraphEvidenceV1
    with pytest.raises(ValueError, match="canonical content"):
        validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=rebuilt)
