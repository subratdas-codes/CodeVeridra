"""Exercise the M2 entry point with real, process-local S6 issuance."""

from contextlib import contextmanager
from copy import copy
from dataclasses import FrozenInstanceError, replace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.ingestion.snapshot import ingest_snapshot
from src.knowledge_graph import admission as a
from src.knowledge_graph.consumer_contract import (
    FileV1,
    RevisionV1,
    canonical_graph_evidence_v1,
    decode_graph_evidence_v1,
)
from src.retrieval import native_adapter as adapter
from src.retrieval.native_contracts import ChunkRecord
from src.schemas.generation import UserQuery
from src.schemas.repository import CommitRef, SourceLocation
from src.schemas.retrieval import CodeChunk, chunk_id_for
from tests.integration.test_dependency_pipeline import commit_fixture, git, write_files
from tests.knowledge_graph.test_admission import authority_for
from tests.knowledge_graph.test_graph_evidence_builder import (
    build,
    configuration,
    producers,
)


def arguments(owner, receipt):
    graph = a.get_producer_output_v1(owner, receipt)
    binding = a.ArtifactBindingV1(
        graph.content.revision,
        graph.content.contract,
        graph.fingerprint_policy,
        graph.fingerprint,
    )
    return {
        "authority": owner,
        "produced": receipt,
        "expected_binding": binding,
        "candidate": None,
        "query": UserQuery(
            query_id=uuid4(), revision=binding.revision.to_shared(), text="find x"
        ),
        "chunks": (),
        "scope_limits": a.AdmissionScopeLimitsV1(),
    }


@contextmanager
def issued(graph):
    owner = authority_for(graph, limits=a.AuthorityLimitsV1(max_open_scopes=1))
    try:
        yield arguments(owner, a.run_authorized_producer_v1(owner))
    finally:
        a.close_admission_authority_v1(owner)


@pytest.fixture(scope="module")
def graph():
    return build(
        producers([("a.py", "x=1\ny=2\n"), ("blank.py", ""), ("z.py", "x=1\n")])
    )


@pytest.fixture
def request_args(graph):
    with issued(graph) as args:
        yield args


def chunk(fid, text="x=1\n", start=1, end=1, version="v1"):
    loc = SourceLocation(file_id=fid, start_line=start, end_line=end)
    return CodeChunk(
        chunk_id=chunk_id_for(loc, version),
        text=text,
        location=loc,
        chunker_version=version,
    )


def validate(args, **changes):
    return adapter.validate_admission_and_corpus(**(args | changes))


@contextmanager
def admitted(args, **changes):
    corpus, resources = validate(args, **changes)
    try:
        yield corpus, resources
    finally:
        adapter.cleanup_m2_resources(resources, args["authority"])


def replay(graph):
    return decode_graph_evidence_v1(canonical_graph_evidence_v1(graph))


def test_local_admission_and_window_inventory(request_args, graph):
    """Verify live local basis, exact binding, canonical file slots and complete tie ordering."""
    fid, blank, other = (f.file_id for f in graph.content.files)
    wide = chunk(fid, "x=1\ny=2\n", end=2)
    last = chunk(fid, "y=2\n", start=2, end=2)
    first = [chunk(fid, version=v) for v in ("v1", "v2")]
    other_row = chunk(other)
    rows = (
        last,
        other_row,
        wide,
        *sorted(first, key=lambda c: c.chunk_id, reverse=True),
    )
    with admitted(request_args, chunks=rows) as (corpus, resources):
        info = a.lookup_issued_admission_v1(resources.scope, resources.handle)
        assert info.binding == request_args["expected_binding"]
        assert info.basis == "authorized_local_producer"
        assert corpus.file_slots == {fid: 0, blank: 1, other: 2}
        assert corpus.source_texts == {fid: "x=1\ny=2\n", blank: "", other: "x=1\n"}
        assert tuple(r.chunk_id for r in corpus.chunks) == tuple(
            c.chunk_id for c in rows
        )
        windows, empty, other_windows = corpus.windows_by_slot
        assert [w.chunk_id for w in other_windows] == [other_row.chunk_id]
        assert empty == ()
        assert [w.chunk_id for w in windows] == [
            *sorted(c.chunk_id for c in first),
            last.chunk_id,
            wide.chunk_id,
        ]


def test_valid_replay_admission(request_args):
    """Decode independently built evidence and observe the issued replay basis and pinned record."""
    other = build(
        producers([("a.py", "x=1\ny=2\n"), ("blank.py", ""), ("z.py", "x=1\n")])
    )
    row = chunk(other.content.files[0].file_id)
    with admitted(request_args, candidate=replay(other), chunks=(row,)) as (
        corpus,
        resources,
    ):
        info = a.lookup_issued_admission_v1(resources.scope, resources.handle)
        assert info.basis == "independent_replay"
        assert info.binding == request_args["expected_binding"]
        assert (
            corpus.validated_chunks_by_id[row.chunk_id].location.to_shared()
            == row.location
        )


def test_mismatched_replay_rejected(request_args):
    """A structurally valid independent candidate with different source cannot consume the only scope."""
    other = build(
        producers([("a.py", "x=9\ny=2\n"), ("blank.py", ""), ("z.py", "x=1\n")])
    )
    assert other.content.revision == request_args["expected_binding"].revision
    assert other.fingerprint != request_args["expected_binding"].fingerprint
    with pytest.raises(ValueError, match="(?i)replay|independent|match|differ"):
        validate(request_args, candidate=replay(other))
    assert_reusable(request_args)


def test_empty_corpus():
    """Admit an empty graph and verify all inventories and buckets are empty."""
    with issued(build(producers())) as args, admitted(args) as (corpus, _):
        assert corpus.files == corpus.chunks == corpus.windows_by_slot == ()
        assert (
            dict(corpus.file_slots)
            == dict(corpus.source_texts)
            == dict(corpus.validated_chunks_by_id)
            == {}
        )


def test_query_revision_mismatch(request_args):
    """Reject a valid query for another commit."""
    query = request_args["query"]
    rev = CommitRef(repo_id=query.revision.repo_id, commit="b" * 40)
    with pytest.raises(ValueError, match="Query revision"):
        validate(
            request_args,
            query=UserQuery(query_id=query.query_id, revision=rev, text=query.text),
        )


def test_expected_binding_mismatch(request_args):
    """Reject another well-formed fingerprint for the same query revision."""
    with pytest.raises(ValueError, match="Producer output binding"):
        validate(
            request_args,
            expected_binding=replace(
                request_args["expected_binding"], fingerprint="0" * 64
            ),
        )


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("duplicate", ValueError, "Duplicate chunk ID"),
        ("identity", ValueError, "chunk_id does not match"),
        ("text", ValueError, "text differs"),
        ("bounds", ValueError, "exceeds"),
        ("unknown", ValueError, "unknown source file"),
        ("location", TypeError, "SourceLocation"),
        ("chunk", TypeError, "CodeChunk"),
        ("collection", TypeError, "tuple"),
    ],
)
def test_invalid_chunks_rejected(request_args, graph, fault, error, message):
    """Reject duplicate, forged, substituted, out-of-range and malformed rows at the entry point."""
    fid = graph.content.files[0].file_id
    row = chunk(fid)
    cases = {
        "duplicate": (row, row),
        "identity": (row.model_copy(update={"chunk_id": "0" * 32}),),
        "text": (chunk(fid, "x=7\n"),),
        "bounds": (chunk(fid, end=3),),
        "unknown": (chunk("0" * 32),),
        "location": (row.model_copy(update={"location": object()}),),
        "chunk": (object(),),
        "collection": [row],
    }
    with pytest.raises(error, match=message):
        validate(request_args, chunks=cases[fault])


def test_output_is_deeply_immutable(request_args, graph):
    """Attempt writes at each retained layer and independently mutate the caller's model storage."""
    fid = graph.content.files[0].file_id
    row = chunk(fid)
    with admitted(request_args, chunks=(row,)) as (corpus, _):
        record = corpus.validated_chunks_by_id[row.chunk_id]
        assert type(record) is ChunkRecord and record is corpus.chunks[0]
        assert (
            type(corpus.files[0]) is FileV1
            and type(corpus.files[0].revision) is RevisionV1
        )
        with pytest.raises((TypeError, AttributeError)):
            record.text = "forged"
        with pytest.raises(FrozenInstanceError):
            record.location.start_line = 2
        with pytest.raises(FrozenInstanceError):
            corpus.files[0].path = "changed.py"
        with pytest.raises(FrozenInstanceError):
            corpus.files[0].revision.commit = "f" * 40
        with pytest.raises(FrozenInstanceError):
            corpus.windows_by_slot[0][0].location.end_line = 3
        with pytest.raises(TypeError):
            corpus.source_texts[fid] = "changed"
        with pytest.raises(TypeError):
            corpus.file_slots[fid] = 9
        with pytest.raises(TypeError):
            corpus.validated_chunks_by_id[row.chunk_id] = row
        with pytest.raises(ValidationError):
            row.text = "changed"
        assert row.location.start_line == 1 and row.text == "x=1\n"
        row.__dict__["text"] = "changed"
        row.location.__dict__["start_line"] = 9
        assert record.location.start_line == 1
        assert corpus.source_texts[fid] == "x=1\ny=2\n"
        assert corpus.files[0].path == "a.py"
        assert corpus.files[0].revision == request_args["expected_binding"].revision


def test_corpus_constructor_owns_mapping_storage(request_args, graph):
    """Mutating a supplied mapping cannot change a snapshot, and mutable nested substitutes fail."""
    fid = graph.content.files[0].file_id
    with admitted(request_args) as (corpus, _):
        supplied = dict(corpus.source_texts)
        copied = replace(corpus, source_texts=supplied)
        supplied.clear()
        assert copied.source_texts[fid] == "x=1\ny=2\n"
        for field, value in (
            ("files", [corpus.files[0]]),
            ("windows_by_slot", (([],),)),
            ("validated_chunks_by_id", {fid: chunk(fid)}),
        ):
            with pytest.raises(TypeError):
                replace(corpus, **{field: value})


def assert_reusable(args):
    # The fixture allows only one open scope. A leak or a released caller receipt fails here.
    with admitted(args) as (_, resources):
        info = a.lookup_issued_admission_v1(resources.scope, resources.handle)
        assert info.binding == args["expected_binding"]


def test_cleanup_on_admission_failure(request_args):
    """Exhaust actual S6 admission capacity, then immediately reuse the same receipt and scope slot."""
    with pytest.raises(a.AdmissionError, match="Admission capacity"):
        validate(request_args, scope_limits=a.AdmissionScopeLimitsV1(max_admissions=0))
    assert_reusable(request_args)


def test_cleanup_on_corpus_validation_failure(request_args, graph):
    """A shared physical-source validation failure after admission frees the sole scope slot."""
    with pytest.raises(ValueError, match="text differs"):
        validate(request_args, chunks=(chunk(graph.content.files[0].file_id, "wrong"),))
    assert_reusable(request_args)


def test_cleanup_preserves_primary_exception(request_args, monkeypatch, graph):
    """Observe the original physical-span exception, then interrupt the sole cleanup attempt."""
    primary_errors, closed = [], []
    real_validate, real_close = adapter.validate_chunk, a.close_admission_scope_v1

    def observe(*args, **kwargs):
        try:
            real_validate(*args, **kwargs)
        except ValueError as exc:
            primary_errors.append(exc)
            raise

    def fail_to_close(owner, scope):
        assert owner is request_args["authority"]
        closed.append(scope)
        raise KeyboardInterrupt("secondary")

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "validate_chunk", observe)
        patch.setattr(adapter, "close_admission_scope_v1", fail_to_close)
        with pytest.raises(ValueError, match="text differs") as caught:
            validate(
                request_args, chunks=(chunk(graph.content.files[0].file_id, "wrong"),)
            )
    assert primary_errors == [caught.value] and primary_errors[0] is caught.value
    assert len(closed) == 1
    # The injected failure happened before release. Recover the captured real scope.
    real_close(request_args["authority"], closed[0])
    assert caught.value.__notes__ == [
        "Admission scope cleanup also failed: KeyboardInterrupt('secondary')"
    ]
    assert_reusable(request_args)


def test_interrupted_validation_releases_scope(request_args, monkeypatch, graph):
    """Interrupt the chunk validator after real admission and verify identity and capacity recovery."""
    interruption = KeyboardInterrupt("interrupted")

    def interrupt(*args, **kwargs):
        raise interruption

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "validate_chunk", interrupt)
        with pytest.raises(KeyboardInterrupt) as caught:
            validate(request_args, chunks=(chunk(graph.content.files[0].file_id),))
    assert caught.value is interruption
    assert_reusable(request_args)


def test_cleanup_preserves_caller_owned_resources(request_args, graph):
    """Closing the successful result invalidates its handle and preserves receipt and authority."""
    with (
        admitted(request_args) as (_, resources),
        pytest.raises(a.AdmissionError, match="Open-scope capacity"),
    ):
        validate(request_args)
    with pytest.raises(a.AdmissionError):
        a.lookup_issued_admission_v1(resources.scope, resources.handle)
    assert (
        a.get_producer_output_v1(request_args["authority"], request_args["produced"])
        is graph
    )
    assert_reusable(request_args)


def test_foreign_cleanup_preserves_scope(request_args, graph):
    """A foreign authority cannot release the returned scope or revoke the original admission."""
    with issued(graph) as foreign, admitted(request_args) as (_, resources):
        with pytest.raises(a.AdmissionError, match="another authority"):
            adapter.cleanup_m2_resources(resources, foreign["authority"])
        assert (
            a.lookup_issued_admission_v1(resources.scope, resources.handle).binding
            == request_args["expected_binding"]
        )


def test_foreign_and_released_receipts(request_args, graph):
    """The adapter rejects both a live foreign receipt and a released local receipt."""
    with issued(graph) as foreign, pytest.raises(a.AdmissionError, match="receipt"):
        validate(request_args, produced=foreign["produced"])
    a.release_producer_run_v1(request_args["authority"], request_args["produced"])
    with pytest.raises(a.AdmissionError, match="receipt"):
        validate(request_args)


def test_historical_source_and_foreign_revision(tmp_path):
    """Admit pinned Git bytes despite newer HEAD and dirty disk; reject dirty text and newer file ID."""
    text = "# caf\u00e9\u2028inside\r\nx='\u03bb'\ry=2\nz=3"
    pinned = commit_fixture(tmp_path, {"a.py": text.encode()})
    write_files(tmp_path, {"a.py": b"x=8\n"})
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-m", "second fixture revision")
    newer = CommitRef(repo_id=pinned.repo_id, commit=git(tmp_path, "rev-parse", "HEAD"))
    write_files(tmp_path, {"a.py": b"x=9\n"})
    config = configuration()

    def produce(*, plan):
        source = ingest_snapshot(
            tmp_path,
            plan.revision.to_shared(),
            plan.producer_config.ingestion.to_policy(),
            allowed_root=tmp_path,
        )
        return build(producers(source=source, config=plan.producer_config))

    owner = a.create_admission_authority_v1(
        plan=a.AuthorizedProducerPlanV1(
            str(tmp_path), RevisionV1.from_shared(pinned), config
        ),
        producer=produce,
        limits=a.AuthorityLimitsV1(max_open_scopes=1),
    )
    try:
        args = arguments(owner, a.run_authorized_producer_v1(owner))
        fid = pinned.file_id_for("a.py")
        spans = (
            chunk(fid, text, end=4),
            chunk(fid, "x='\u03bb'\ry=2\n", 2, 3),
            chunk(fid, "z=3", 4, 4),
        )
        with admitted(args, chunks=spans) as (corpus, _):
            assert corpus.source_texts[fid].encode() == text.encode()
            assert corpus.files[0].line_count == 4
            assert set(corpus.validated_chunks_by_id) == {c.chunk_id for c in spans}
            assert (tmp_path / "a.py").read_bytes() == b"x=9\n"
        with pytest.raises(ValueError, match="text differs"):
            validate(args, chunks=(chunk(fid, "x=9\n"),))
        with pytest.raises(ValueError, match="unknown source file"):
            validate(args, chunks=(chunk(newer.file_id_for("a.py"), "x=8\n"),))
    finally:
        a.close_admission_authority_v1(owner)


def test_copied_authority_rejected(request_args):
    """Copying the genuine S6 authority cannot authorize the adapter or revoke the original."""
    with pytest.raises(a.AdmissionError, match="Unissued authority"):
        validate(request_args, authority=copy(request_args["authority"]))
    assert_reusable(request_args)


def test_substituted_source_table_rejected(request_args, graph):
    """No entry-point argument can replace the pinned source to corroborate a matching forged row."""
    fid = graph.content.files[0].file_id
    row = chunk(fid, "substituted")
    with pytest.raises(TypeError, match="unexpected keyword argument 'source_texts'"):
        validate(request_args, chunks=(row,), source_texts={fid: row.text})
    with pytest.raises(ValueError, match="text differs"):
        validate(request_args, chunks=(row,))
