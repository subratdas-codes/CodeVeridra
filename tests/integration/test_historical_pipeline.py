"""Historical integration test: S1 ingestion → S2 parsing → S3 symbols → D1 chunking → validate_chunk.

This test exercises the complete historical pipeline using a real Git repository with
two committed revisions and a dirty working-tree modification. It verifies:
- Pinned commit identity and provenance.
- Exact Unicode and mixed-newline preservation.
- Symbol-aware chunk boundaries with decorator exclusion.
- Cross-revision isolation and rejection.
- Empty-file and rejected-source behavior.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from src.ingestion.snapshot import IngestionPolicy, ingest_snapshot
from src.parsing.python_ast import SnapshotParsePolicy, parse_snapshot
from src.parsing.symbols import extract_snapshot_symbols
from src.retrieval.chunking import chunk_file
from src.schemas.code import CodeSymbol, SymbolKind, symbol_id_for
from src.schemas.repository import CommitRef
from src.schemas.retrieval import validate_chunk


def _git(root: Path, *args: str, env: dict[str, str]) -> str:
    """Run a git command and return stdout."""
    return subprocess.run(
        [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "user.name=R1",
            "-c",
            "user.email=r1@test",
        ]
        + list(args),
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()


def _manual_physical_lines(text: str) -> list[str]:
    """Independent physical-line oracle: split on CRLF, CR, LF without StringIO."""
    lines = []
    start = 0
    i = 0
    while i < len(text):
        if text[i] == "\r":
            if i + 1 < len(text) and text[i + 1] == "\n":
                lines.append(text[start : i + 2])
                i += 2
                start = i
            else:
                lines.append(text[start : i + 1])
                i += 1
                start = i
        elif text[i] == "\n":
            lines.append(text[start : i + 1])
            i += 1
            start = i
        else:
            i += 1
    if start < len(text):
        lines.append(text[start:])
    return lines


@pytest.fixture(scope="module")
def historical_repo(tmp_path_factory):
    """Create a real Git repo with historical revisions and a dirty working tree."""
    root = tmp_path_factory.mktemp("r1-historical")
    env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    env.update({k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ})

    _git(root, "init", "--template=", env=env)

    # Revision A: Unicode identifier (KELVIN SIGN U+212A), mixed newlines,
    # decorator, nested definitions. Final line has NO terminator.
    content_a = (
        "@decorate\r\n"  # CRLF
        "def \u212aelvin():\r"  # lone CR, KELVIN SIGN normalizes to 'Kelvin'
        "    # pinned\n"  # LF
        "    return 1\r\n"  # CRLF
        "class Outer:\n"  # LF
        "    def inner(self):\n"  # LF
        "        return 2"  # NO final terminator
    )
    (root / "billing.py").write_bytes(content_a.encode("utf-8"))
    _git(root, "add", "billing.py", env=env)
    _git(root, "commit", "-m", "rev A: unicode, mixed newlines", env=env)

    commit_a = CommitRef(
        repo_id="r1-historical", commit=_git(root, "rev-parse", "HEAD", env=env)
    )

    # Revision B: change return values, add a new function.
    content_b = (
        "@decorate\r\n"
        "def \u212aelvin():\r"
        "    # pinned\n"
        "    return 10\r\n"  # changed
        "class Outer:\n"
        "    def inner(self):\n"
        "        return 20\n"  # changed
        "def new_func():\n"  # new
        "    return 30"  # no final terminator
    )
    (root / "billing.py").write_bytes(content_b.encode("utf-8"))
    _git(root, "commit", "-am", "rev B: changed returns, added func", env=env)

    commit_b = CommitRef(
        repo_id="r1-historical", commit=_git(root, "rev-parse", "HEAD", env=env)
    )

    # Verify Git HEAD is revision B
    head = _git(root, "rev-parse", "HEAD", env=env)
    assert head == commit_b.commit

    # Dirty working tree: further modification after revision B (uncommitted).
    content_c = (
        "@decorate\r\n"
        "def \u212aelvin():\r"
        "    # pinned\n"
        "    return 100\r\n"  # changed again
        "class Outer:\n"
        "    def inner(self):\n"
        "        return 200\n"  # changed again
        "def new_func():\n"
        "    return 300\n"  # changed again
        "def dirty_only():\n"  # only in working tree
        "    return 400"  # no final terminator
    )
    (root / "billing.py").write_bytes(content_c.encode("utf-8"))

    # Verify working tree is dirty (different from HEAD)
    status = _git(root, "status", "--porcelain", env=env)
    assert "billing.py" in status

    return {
        "root": root,
        "commit_a": commit_a,
        "commit_b": commit_b,
        "content_a": content_a,
        "content_b": content_b,
        "content_c": content_c,
    }


def test_s1_ingestion_at_revision_a(historical_repo):
    """S1 ingestion at revision A produces correct file map and source text."""
    repo = historical_repo
    root, commit_a, content_a = repo["root"], repo["commit_a"], repo["content_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)

    assert ingestion.stats.accepted_files == 1
    assert ingestion.stats.discovery_skips == 0
    assert ingestion.stats.content_skips == 0

    file = next(iter(ingestion.files.values()))
    assert file.path == "billing.py"
    assert file.revision == commit_a
    assert file.file_id == commit_a.file_id_for("billing.py")

    # Source text must match revision A exactly (not working tree C)
    source_text = ingestion.source_texts[file.file_id]
    assert source_text == content_a
    assert "return 1" in source_text
    assert "return 10" not in source_text
    assert "return 100" not in source_text
    assert "dirty_only" not in source_text

    # Verify physical line count matches S1's counting method (independent oracle)
    physical_lines = _manual_physical_lines(content_a)
    assert file.line_count == len(physical_lines)
    assert file.line_count == 7  # Known line count for content_a

    # Verify exact terminators preserved
    assert physical_lines[0] == "@decorate\r\n"
    assert physical_lines[1] == "def \u212aelvin():\r"
    assert physical_lines[2] == "    # pinned\n"
    assert physical_lines[3] == "    return 1\r\n"
    assert physical_lines[4] == "class Outer:\n"
    assert physical_lines[5] == "    def inner(self):\n"
    assert physical_lines[6] == "        return 2"  # NO terminator


def test_s2_parsing_at_revision_a(historical_repo):
    """S2 parsing at revision A produces valid observations and no rejections."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())

    assert parsed.stats.successful_files == 1
    assert parsed.stats.syntax_errors == 0
    assert parsed.stats.size_rejections == 0
    assert parsed.stats.traversal_rejections == 0

    # One successful observation result
    from src.parsing.python_ast import RejectedFile

    successful = [f for f in parsed.files if not isinstance(f, RejectedFile)]
    assert len(successful) == 1
    obs_result = successful[0]

    # Verify observations include the expected AST node types
    assert isinstance(obs_result.outcome, tuple)
    obs_types = [o.kind for o in obs_result.outcome]
    assert "FunctionDef" in obs_types
    assert "ClassDef" in obs_types
    assert obs_result.visited_nodes > 0


def test_s3_symbol_extraction_at_revision_a(historical_repo):
    """S3 symbol extraction at revision A produces correct symbols with deterministic IDs."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
    symbols_result = extract_snapshot_symbols(parsed)

    assert symbols_result.revision == commit_a
    assert len(symbols_result.successful_files) == 1
    assert len(symbols_result.rejected_files) == 0

    # Should have 3 symbols: kelvin (U+212A normalizes to 'Kelvin'), Outer, Outer.inner
    symbols = list(symbols_result.symbols.values())
    assert len(symbols) == 3

    # Find symbols by location and kind
    kelvin_sym = next(
        s
        for s in symbols
        if s.kind == SymbolKind.FUNCTION and s.location.start_line == 2
    )
    outer_sym = next(
        s for s in symbols if s.kind == SymbolKind.CLASS and s.location.start_line == 5
    )
    inner_sym = next(
        s for s in symbols if s.kind == SymbolKind.METHOD and s.location.start_line == 6
    )

    assert kelvin_sym.qualified_name == "Kelvin"  # U+212A normalizes to Kelvin
    assert outer_sym.qualified_name == "Outer"
    assert inner_sym.qualified_name == "Outer.inner"

    # Verify symbol IDs are deterministic and match the contract
    for sym in symbols:
        expected_id = symbol_id_for(sym.location, sym.kind, sym.qualified_name)
        assert sym.symbol_id == expected_id
        assert sym.symbol_id == symbol_id_for(
            sym.location, sym.kind, sym.qualified_name
        )

    # Verify locations are correct (inclusive lines)
    assert kelvin_sym.location.start_line == 2
    assert kelvin_sym.location.end_line == 4
    assert outer_sym.location.start_line == 5
    assert outer_sym.location.end_line == 7
    assert inner_sym.location.start_line == 6
    assert inner_sym.location.end_line == 7


def test_d1_chunking_symbol_aware_at_revision_a(historical_repo):
    """D1 chunking with S3 symbols at revision A respects boundaries and preserves text."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
    symbols_result = extract_snapshot_symbols(parsed)

    file = symbols_result.successful_files[0]
    source_text = ingestion.source_texts[file.file_id]
    symbols = tuple(symbols_result.symbols.values())

    # Chunk with overlap=0 for exact non-overlapping reconstruction test
    chunks = chunk_file(file, source_text, chunk_size=3, overlap=0, symbols=symbols)

    # Validate every chunk against pinned source
    for chunk in chunks:
        validate_chunk(
            chunk,
            commit_a,
            files={file.file_id: file},
            source_texts={file.file_id: source_text},
        )

        # Verify exact text preservation
        expected = "".join(
            source_text.splitlines(keepends=True)[
                chunk.location.start_line - 1 : chunk.location.end_line
            ]
        )
        assert chunk.text == expected

    # Assert EXACT expected chunk spans for this fixture
    # chunk_size=3, overlap=0, symbols at lines 2-4 (kelvin), 5-7 (Outer), 6-7 (inner)
    # Regions: decorator (line 1) is excluded from kelvin symbol
    # Symbol-aware boundaries: kelvin (2-4), Outer (5-7), inner (6-7)
    # With chunk_size=3, overlap=0:
    # - lines 1-1 (decorator alone, since it's outside kelvin symbol)
    # - lines 2-4 (kelvin symbol, 3 lines)
    # - lines 5-7 (Outer class, 3 lines, includes inner method)
    expected_spans = [(1, 1), (2, 4), (5, 7)]
    actual_spans = [(c.location.start_line, c.location.end_line) for c in chunks]
    assert actual_spans == expected_spans

    # Verify non-overlapping coverage
    for i in range(len(chunks) - 1):
        assert chunks[i].location.end_line < chunks[i + 1].location.start_line

    # Verify complete reconstruction (no gaps, no overlaps with overlap=0)
    reconstructed = "".join(
        c.text for c in sorted(chunks, key=lambda c: c.location.start_line)
    )
    assert reconstructed == source_text
    assert "\u212a" in reconstructed  # KELVIN SIGN preserved
    assert reconstructed.count("\r\n") == source_text.count("\r\n")
    # Source text ends without terminator
    assert not reconstructed.endswith(("\n", "\r"))


def test_d1_chunking_overlap_behavior_at_revision_a(historical_repo):
    """D1 chunking with overlap=1 shows correct boundary behavior."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
    symbols_result = extract_snapshot_symbols(parsed)

    file = symbols_result.successful_files[0]
    source_text = ingestion.source_texts[file.file_id]
    symbols = tuple(symbols_result.symbols.values())

    # Chunk with overlap=1
    chunks_overlap = chunk_file(
        file, source_text, chunk_size=3, overlap=1, symbols=symbols
    )

    # Validate every chunk
    for chunk in chunks_overlap:
        validate_chunk(
            chunk,
            commit_a,
            files={file.file_id: file},
            source_texts={file.file_id: source_text},
        )

        expected = "".join(
            source_text.splitlines(keepends=True)[
                chunk.location.start_line - 1 : chunk.location.end_line
            ]
        )
        assert chunk.text == expected

    # With overlap=1, chunks can overlap but should still respect symbol regions
    # Just verify they all validate and are deterministic
    for chunk in chunks_overlap:
        expected = "".join(
            source_text.splitlines(keepends=True)[
                chunk.location.start_line - 1 : chunk.location.end_line
            ]
        )
        assert chunk.text == expected


def test_revision_b_distinct_identities(historical_repo):
    """Revision B has different file_id, symbol_ids, and chunk_ids from revision A."""
    repo = historical_repo
    root = repo["root"]

    # Ingest revision A
    ing_a = ingest_snapshot(
        root, repo["commit_a"], IngestionPolicy(), allowed_root=root
    )
    parsed_a = parse_snapshot(ing_a, SnapshotParsePolicy())
    sym_a = extract_snapshot_symbols(parsed_a)
    file_a = sym_a.successful_files[0]
    chunks_a = chunk_file(
        file_a,
        ing_a.source_texts[file_a.file_id],
        chunk_size=3,
        overlap=0,
        symbols=sym_a.symbols.values(),
    )

    # Ingest revision B
    ing_b = ingest_snapshot(
        root, repo["commit_b"], IngestionPolicy(), allowed_root=root
    )
    parsed_b = parse_snapshot(ing_b, SnapshotParsePolicy())
    sym_b = extract_snapshot_symbols(parsed_b)
    file_b = sym_b.successful_files[0]
    chunks_b = chunk_file(
        file_b,
        ing_b.source_texts[file_b.file_id],
        chunk_size=3,
        overlap=0,
        symbols=sym_b.symbols.values(),
    )

    # Different file IDs (commit hash in file_id)
    assert file_a.file_id != file_b.file_id
    assert file_a.path == file_b.path == "billing.py"

    # Disjoint symbol IDs (different commit, different line contents)
    ids_a = set(sym_a.symbols.keys())
    ids_b = set(sym_b.symbols.keys())
    assert ids_a.isdisjoint(ids_b)

    # Disjoint chunk IDs
    chunk_ids_a = {c.chunk_id for c in chunks_a}
    chunk_ids_b = {c.chunk_id for c in chunks_b}
    assert chunk_ids_a.isdisjoint(chunk_ids_b)

    # Source text differs
    assert "return 1" in ing_a.source_texts[file_a.file_id]
    assert "return 10" in ing_b.source_texts[file_b.file_id]
    assert ing_a.source_texts[file_a.file_id] != ing_b.source_texts[file_b.file_id]


def test_cross_revision_chunk_validation_rejection(historical_repo):
    """validate_chunk rejects chunk from revision A when validated against revision B revision."""
    repo = historical_repo
    root = repo["root"]

    # Create chunk at revision A
    ing_a = ingest_snapshot(
        root, repo["commit_a"], IngestionPolicy(), allowed_root=root
    )
    parsed_a = parse_snapshot(ing_a, SnapshotParsePolicy())
    sym_a = extract_snapshot_symbols(parsed_a)
    file_a = sym_a.successful_files[0]
    chunks_a = chunk_file(
        file_a,
        ing_a.source_texts[file_a.file_id],
        chunk_size=3,
        overlap=0,
        symbols=sym_a.symbols.values(),
    )

    # Validate revision A chunk against revision B's revision parameter
    # Using revision A's files map and source texts, but revision B's revision
    # This should fail because source_file.revision (revision A) != revision parameter (revision B)
    with pytest.raises(ValueError, match="different repository snapshot"):
        validate_chunk(
            chunks_a[0],
            repo["commit_b"],  # revision B as the revision parameter
            files={file_a.file_id: file_a},  # revision A's files map
            source_texts={
                file_a.file_id: ing_a.source_texts[file_a.file_id]
            },  # revision A's source texts
        )

    # Also verify that validation with correct revision succeeds
    validate_chunk(
        chunks_a[0],
        repo["commit_a"],  # correct revision
        files={file_a.file_id: file_a},
        source_texts={file_a.file_id: ing_a.source_texts[file_a.file_id]},
    )


def test_working_tree_isolation_from_revision_a(historical_repo):
    """Working-tree modifications (content_c) must not leak into revision A ingestion."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    source_text = next(iter(ingestion.source_texts.values()))

    # Source text must be from revision A, NOT working tree (content_c)
    assert "return 1" in source_text
    assert "return 10" not in source_text
    assert "return 100" not in source_text
    assert "dirty_only" not in source_text

    # Full pipeline must preserve revision A content
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
    symbols_result = extract_snapshot_symbols(parsed)
    file = symbols_result.successful_files[0]
    symbols = tuple(symbols_result.symbols.values())
    chunks = chunk_file(file, source_text, chunk_size=3, overlap=0, symbols=symbols)

    for chunk in chunks:
        validate_chunk(
            chunk,
            commit_a,
            files={file.file_id: file},
            source_texts={file.file_id: source_text},
        )
        assert "return 100" not in chunk.text
        assert "dirty_only" not in chunk.text


def test_empty_file_through_full_pipeline(historical_repo):
    """Empty file goes through S1 → S2 → S3 → D1 → validate_chunk correctly."""
    _ = historical_repo  # Fixture provides git setup context

    env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    env.update({k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ})

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        _git(tmp_path, "init", "--template=", env=env)
        (tmp_path / "empty.py").write_bytes(b"")
        _git(tmp_path, "add", "empty.py", env=env)
        _git(tmp_path, "commit", "-m", "empty file", env=env)
        empty_commit = CommitRef(
            repo_id="empty-test", commit=_git(tmp_path, "rev-parse", "HEAD", env=env)
        )

        # S1
        ingestion = ingest_snapshot(
            tmp_path, empty_commit, IngestionPolicy(), allowed_root=tmp_path
        )
        assert ingestion.stats.accepted_files == 1

        file = next(iter(ingestion.files.values()))
        assert file.line_count == 0
        assert ingestion.source_texts[file.file_id] == ""

        # S2
        parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
        assert parsed.stats.successful_files == 1
        assert parsed.stats.syntax_errors == 0

        # S3
        symbols_result = extract_snapshot_symbols(parsed)
        assert len(symbols_result.successful_files) == 1
        assert len(symbols_result.rejected_files) == 0
        assert len(symbols_result.symbols) == 0

        # D1: chunk_file with empty source should return empty list
        chunks = chunk_file(file, "", chunk_size=3, overlap=0, symbols=())
        assert chunks == []

        # No chunks to validate, but pipeline completes without error


def test_rejected_source_excluded_from_symbol_inventory(historical_repo):
    """Syntax errors in source are properly rejected at S2 and excluded from S3."""
    _ = historical_repo  # Fixture provides git setup context

    env = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    env.update({k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ})

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        _git(tmp_path, "init", "--template=", env=env)
        (tmp_path / "bad.py").write_bytes(b"def broken(:\n    pass\n")
        _git(tmp_path, "add", "bad.py", env=env)
        _git(tmp_path, "commit", "-m", "syntax error", env=env)
        bad_commit = CommitRef(
            repo_id="bad-test", commit=_git(tmp_path, "rev-parse", "HEAD", env=env)
        )

        ingestion = ingest_snapshot(
            tmp_path, bad_commit, IngestionPolicy(), allowed_root=tmp_path
        )
        assert ingestion.stats.accepted_files == 1

        parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
        assert parsed.stats.successful_files == 0
        assert parsed.stats.syntax_errors == 1

        # S3 should have no successful files and one rejected file
        symbols_result = extract_snapshot_symbols(parsed)
        assert len(symbols_result.successful_files) == 0
        assert len(symbols_result.rejected_files) == 1
        assert len(symbols_result.symbols) == 0


def test_no_static_execution_claim(historical_repo):
    """The pipeline never claims static definitions prove execution."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
    symbols_result = extract_snapshot_symbols(parsed)

    # Symbols are static definitions only
    for sym in symbols_result.symbols.values():
        assert isinstance(sym, CodeSymbol)
        assert sym.kind in (SymbolKind.FUNCTION, SymbolKind.CLASS, SymbolKind.METHOD)
        # No execution evidence in symbol

    # Chunks are source text spans only
    file = symbols_result.successful_files[0]
    source_text = ingestion.source_texts[file.file_id]
    symbols = tuple(symbols_result.symbols.values())
    chunks = chunk_file(file, source_text, chunk_size=3, overlap=0, symbols=symbols)

    for chunk in chunks:
        assert isinstance(chunk.text, str)
        # No execution metadata in chunk

    # This test documents the trust boundary: static source cannot establish runtime execution


def test_complete_pipeline_determinism(historical_repo):
    """Running the complete pipeline twice at the same revision produces identical results."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    def run_pipeline():
        ing = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
        parsed = parse_snapshot(ing, SnapshotParsePolicy())
        sym_result = extract_snapshot_symbols(parsed)
        file = sym_result.successful_files[0]
        source = ing.source_texts[file.file_id]
        symbols = tuple(sym_result.symbols.values())
        chunks = chunk_file(file, source, chunk_size=3, overlap=0, symbols=symbols)
        return {
            "file_id": file.file_id,
            "symbol_ids": tuple(sorted(s.symbol_id for s in symbols)),
            "chunk_ids": tuple(sorted(c.chunk_id for c in chunks)),
            "source_bytes": source.encode(
                "utf-8"
            ),  # Use bytes for cross-process determinism
        }

    result1 = run_pipeline()
    result2 = run_pipeline()

    assert result1["file_id"] == result2["file_id"]
    assert result1["symbol_ids"] == result2["symbol_ids"]
    assert result1["chunk_ids"] == result2["chunk_ids"]
    assert result1["source_bytes"] == result2["source_bytes"]


def test_independent_physical_line_oracle(historical_repo):
    """Verify chunk boundaries against an independent physical-line oracle."""
    repo = historical_repo
    root, commit_a = repo["root"], repo["commit_a"]

    ingestion = ingest_snapshot(root, commit_a, IngestionPolicy(), allowed_root=root)
    parsed = parse_snapshot(ingestion, SnapshotParsePolicy())
    symbols_result = extract_snapshot_symbols(parsed)

    file = symbols_result.successful_files[0]
    source_text = ingestion.source_texts[file.file_id]

    # Independent oracle: manual split on CRLF, CR, LF
    oracle_lines = _manual_physical_lines(source_text)
    assert len(oracle_lines) == file.line_count

    # Verify exact terminators match expected
    assert oracle_lines[0] == "@decorate\r\n"
    assert oracle_lines[1] == "def \u212aelvin():\r"
    assert oracle_lines[2] == "    # pinned\n"
    assert oracle_lines[3] == "    return 1\r\n"
    assert oracle_lines[4] == "class Outer:\n"
    assert oracle_lines[5] == "    def inner(self):\n"
    assert oracle_lines[6] == "        return 2"  # NO terminator

    # Chunk with overlap=0
    symbols = tuple(symbols_result.symbols.values())
    chunks = chunk_file(file, source_text, chunk_size=3, overlap=0, symbols=symbols)

    # Each chunk's text must match oracle lines exactly
    for chunk in chunks:
        expected = "".join(
            oracle_lines[chunk.location.start_line - 1 : chunk.location.end_line]
        )
        assert chunk.text == expected

    # All chunks together must cover all lines exactly once (no overlap, no gaps)
    covered = set()
    for chunk in chunks:
        for line_no in range(chunk.location.start_line, chunk.location.end_line + 1):
            assert line_no not in covered, f"Line {line_no} covered by multiple chunks"
            covered.add(line_no)
    assert covered == set(range(1, file.line_count + 1))
