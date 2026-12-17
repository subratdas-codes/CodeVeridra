"""Trusted S6 admission and validation of a pinned retrieval corpus."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from io import StringIO
from types import MappingProxyType

from src.knowledge_graph.admission import (
    AdmissionHandleV1,
    AdmissionScopeLimitsV1,
    AdmissionScopeV1,
    ArtifactBindingV1,
    AuthorizedProducerRunV1,
    TrustedAdmissionAuthorityV1,
    admit_local_graph_evidence_v1,
    admit_replayed_graph_evidence_v1,
    close_admission_scope_v1,
    get_producer_output_v1,
    lookup_issued_admission_v1,
    open_admission_scope_v1,
)
from src.knowledge_graph.consumer_contract import (
    FileV1,
    GraphEvidenceV1,
    LocationV1,
    UntrustedGraphEvidenceV1,
)
from src.retrieval.native_contracts import ChunkRecord, Window
from src.schemas.generation import UserQuery
from src.schemas.repository import SourceID
from src.schemas.retrieval import CodeChunk, chunk_id_for, validate_chunk


@dataclass(frozen=True, slots=True)
class ValidatedCorpus:
    """Detached metadata and exact physical source. Construction alone grants no authority."""

    files: tuple[FileV1, ...]
    source_texts: Mapping[SourceID, str]
    file_slots: Mapping[SourceID, int]
    chunks: tuple[ChunkRecord, ...]
    windows_by_slot: tuple[tuple[Window, ...], ...]
    validated_chunks_by_id: Mapping[SourceID, ChunkRecord]

    def __post_init__(self):
        for rows, item_type in (
            (self.files, FileV1),
            (self.chunks, ChunkRecord),
            (self.windows_by_slot, tuple),
        ):
            if type(rows) is not tuple or any(
                type(row) is not item_type for row in rows
            ):
                raise TypeError("Expected an immutable tuple of exact corpus records")
        if any(
            type(w) is not Window for bucket in self.windows_by_slot for w in bucket
        ):
            raise TypeError("Expected Window in slot bucket")
        for field, value_type in (
            ("source_texts", str),
            ("file_slots", int),
            ("validated_chunks_by_id", ChunkRecord),
        ):
            private = dict(getattr(self, field))
            if any(
                type(k) is not str or type(v) is not value_type
                for k, v in private.items()
            ):
                raise TypeError(f"Invalid key or value in {field}")
            object.__setattr__(self, field, MappingProxyType(private))


@dataclass(frozen=True, slots=True)
class AdmissionResources:
    """Issued handle and its scope. Closing this scope releases the admission."""

    scope: AdmissionScopeV1
    handle: AdmissionHandleV1
    # Keep fresh shared models on the live side only. The detached corpus
    # and its metadata mapping must never expose mutable Pydantic values.
    _fresh_chunks: tuple[CodeChunk, ...] = dataclass_field(
        default=(), kw_only=True, repr=False, compare=False
    )


def cleanup_m2_resources(
    resources: AdmissionResources, authority: TrustedAdmissionAuthorityV1
) -> None:
    """Close a successful call's scope once. The authority and receipt belong to the caller."""
    close_admission_scope_v1(authority, resources.scope)


def _validate_corpus(
    graph: GraphEvidenceV1, chunks: tuple[CodeChunk, ...]
) -> tuple[ValidatedCorpus, tuple[CodeChunk, ...]]:
    revision = graph.content.revision.to_shared()
    files = graph.content.files
    source_texts = graph.content.source_texts
    shared_files = {f.file_id: f.to_shared() for f in files}
    if shared_files.keys() != source_texts.keys():
        raise ValueError("File and source text identity sets differ")
    for f in files:
        if (
            f.revision != graph.content.revision
            or revision.file_id_for(f.path) != f.file_id
        ):
            raise ValueError("File revision differs from pinned revision")
        with StringIO(source_texts[f.file_id], newline="") as stream:
            if sum(1 for _ in stream) != f.line_count:
                raise ValueError("Physical line count differs from pinned file")

    file_slots = {f.file_id: i for i, f in enumerate(files)}
    records: dict[SourceID, ChunkRecord] = {}
    fresh_chunks = []
    buckets: list[list[Window]] = [[] for _ in files]
    for chunk in chunks:
        if type(chunk) is not CodeChunk:
            raise TypeError("Expected CodeChunk")
        location = LocationV1.from_shared(chunk.location)
        shared_location = location.to_shared()
        if chunk.chunk_id != chunk_id_for(shared_location, chunk.chunker_version):
            raise ValueError("chunk_id does not match its span and chunker version")
        # Reconstruct to enforce every shared field constraint on bypass-created inputs.
        fresh = CodeChunk(
            chunk_id=chunk.chunk_id,
            location=shared_location,
            text=chunk.text,
            chunker_version=chunk.chunker_version,
        )
        if fresh.chunk_id in records:
            raise ValueError(f"Duplicate chunk ID: {fresh.chunk_id}")
        validate_chunk(fresh, revision, files=shared_files, source_texts=source_texts)
        fresh_chunks.append(fresh)
        records[fresh.chunk_id] = ChunkRecord(
            fresh.chunk_id, location, fresh.chunker_version
        )
        buckets[file_slots[location.file_id]].append(Window(fresh.chunk_id, location))
    for bucket in buckets:
        bucket.sort(
            key=lambda w: (
                w.location.end_line - w.location.start_line,
                w.location.start_line,
                w.chunk_id,
            )
        )
    corpus = ValidatedCorpus(
        files,
        source_texts,
        file_slots,
        tuple(records.values()),
        tuple(tuple(bucket) for bucket in buckets),
        records,
    )
    return corpus, tuple(fresh_chunks)


def validate_admission_and_corpus(
    *,
    authority: TrustedAdmissionAuthorityV1,
    produced: AuthorizedProducerRunV1,
    expected_binding: ArtifactBindingV1,
    candidate: UntrustedGraphEvidenceV1 | None,
    query: UserQuery,
    chunks: tuple[CodeChunk, ...],
    scope_limits: AdmissionScopeLimitsV1,
) -> tuple[ValidatedCorpus, AdmissionResources]:
    """Admit an authorized run and corroborate chunks. Release success via cleanup_m2_resources."""
    if type(expected_binding) is not ArtifactBindingV1 or type(chunks) is not tuple:
        raise TypeError("Expected ArtifactBindingV1 and a tuple of chunks")
    if query.revision != expected_binding.revision.to_shared():
        raise ValueError("Query revision does not match expected binding revision")
    graph = get_producer_output_v1(authority, produced)
    binding = ArtifactBindingV1(
        graph.content.revision,
        graph.content.contract,
        graph.fingerprint_policy,
        graph.fingerprint,
    )
    if binding != expected_binding:
        raise ValueError("Producer output binding differs from expected binding")
    scope = open_admission_scope_v1(authority, limits=scope_limits)
    try:
        if candidate is None:
            handle = admit_local_graph_evidence_v1(authority, scope, produced=produced)
        else:
            handle = admit_replayed_graph_evidence_v1(
                authority, scope, candidate, produced=produced
            )
        lookup_issued_admission_v1(scope, handle, expected_binding=expected_binding)
        corpus, fresh_chunks = _validate_corpus(graph, chunks)
        return corpus, AdmissionResources(scope, handle, _fresh_chunks=fresh_chunks)
    except BaseException as primary:
        try:
            close_admission_scope_v1(authority, scope)
        except BaseException as secondary:  # noqa: BLE001 - preserve the active failure even on interruption
            primary.add_note(f"Admission scope cleanup also failed: {secondary!r}")
        raise
