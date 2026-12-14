"""Internal exact replay comparison, not an external repository replay service.

Callers must independently authorize source/configuration and execute S1-S5.
The GraphEvidenceV1 type cannot prove that they did so. No candidate objects are
used as producer inputs here, and no wrapper conversion is exposed as promotion.

Comparison stores canonical bytes for both complete contents. Work includes the
existing structural checks, deep reconstruction and canonical encoding (including
linear FrozenMap lookups, potentially quadratic across wide maps); byte equality
is linear in payload size. Peak memory includes both byte strings and temporary
validated envelopes. No hard CPU, memory or process containment is claimed.
"""

from src.knowledge_graph.consumer_contract import (
    GraphEvidenceV1,
    UntrustedGraphEvidenceV1,
)
from src.knowledge_graph.consumer_serialization import (
    canonical_graph_evidence_v1,
    canonical_value_bytes,
)


def _validate_replayed(candidate, *, independently_rebuilt):
    if type(candidate) is not UntrustedGraphEvidenceV1:
        raise TypeError("Expected untrusted graph-evidence/1 candidate")
    if type(independently_rebuilt) is not GraphEvidenceV1:
        raise TypeError("Expected independently rebuilt graph-evidence/1")
    # This temporary envelope is used ONLY to validate the candidate's existing
    # shape/references/digest. It is never returned or treated as producer output.
    checked = GraphEvidenceV1(
        candidate.content, candidate.fingerprint_policy, candidate.fingerprint
    )
    canonical_graph_evidence_v1(checked)
    canonical_graph_evidence_v1(independently_rebuilt)
    if canonical_value_bytes(checked.content) != canonical_value_bytes(
        independently_rebuilt.content
    ):
        raise ValueError(
            "Graph evidence differs from independently rebuilt canonical content"
        )
    return independently_rebuilt
