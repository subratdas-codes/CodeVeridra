"""Member 2 chunking against synthetic pinned files and shared handoff validators."""

import pytest

from src.retrieval.chunking import chunk_file
from src.schemas.code import CodeSymbol, SymbolKind, symbol_id_for
from src.schemas.repository import CommitRef, SourceFile, SourceLocation
from src.schemas.retrieval import CodeChunk, chunk_id_for, validate_chunk


def pinned_file(
    line_count: int,
    *,
    repo_id: str = "synthetic/billing",
    commit: str = "1" * 40,
    path: str = "billing.py",
) -> SourceFile:
    revision = CommitRef(repo_id=repo_id, commit=commit)
    return SourceFile(
        file_id=revision.file_id_for(path),
        revision=revision,
        path=path,
        line_count=line_count,
    )


def symbol(
    file: SourceFile, name: str, start: int, end: int, kind: SymbolKind
) -> CodeSymbol:
    location = SourceLocation(file_id=file.file_id, start_line=start, end_line=end)
    return CodeSymbol(
        symbol_id=symbol_id_for(location, kind, name),
        qualified_name=name,
        kind=kind,
        location=location,
    )


def spans(chunks: list[CodeChunk]) -> list[tuple[int, int]]:
    return [(chunk.location.start_line, chunk.location.end_line) for chunk in chunks]


@pytest.mark.parametrize(
    ("size", "overlap", "expected"),
    [
        (1, 0, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]),
        (2, 0, [(1, 2), (3, 4), (5, 5)]),
        (3, 1, [(1, 3), (3, 5)]),
        (3, 2, [(1, 3), (2, 4), (3, 5)]),
        (8, 7, [(1, 5)]),
    ],
)
def test_fixed_windows_preserve_text_and_survive_handoff(size, overlap, expected):
    lines = ["# α\u2028β\r\n", "\tif ready:\r", "\t\tsend()  \n", "\n", "# EOF  "]
    text = "".join(lines)
    file = pinned_file(5)
    chunks = chunk_file(file, text, chunk_size=size, overlap=overlap)
    # A singleton blank window is skipped; its original line number still counts.
    assert spans(chunks) == [span for span in expected if span != (4, 4)]
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert chunks == chunk_file(file, text, chunk_size=size, overlap=overlap)
    for chunk in chunks:
        location = chunk.location
        assert location.file_id == file.file_id
        assert chunk.text == "".join(lines[location.start_line - 1 : location.end_line])
        assert chunk.chunk_id == chunk_id_for(location, chunk.chunker_version)
        validate_chunk(
            CodeChunk.model_validate_json(chunk.model_dump_json()),
            file.revision,
            files={file.file_id: file},
            source_texts={file.file_id: text},
        )


@pytest.mark.parametrize(("text", "count"), [("", 0), (" \t", 1), ("\r\n \n\t\r", 3)])
def test_blank_files(text, count):
    assert chunk_file(pinned_file(count), text, chunk_size=2, overlap=1) == []


def test_skip_blank_window_then_resume_on_original_lines():
    chunks = chunk_file(
        pinned_file(5), "A\r\n\r\n \t\r\nB\r\nC\r\n", chunk_size=2, overlap=1
    )
    assert spans(chunks) == [(1, 2), (3, 4), (4, 5)]
    assert [c.text for c in chunks] == ["A\r\n\r\n", " \t\r\nB\r\n", "B\r\nC\r\n"]


@pytest.mark.parametrize(
    ("size", "overlap", "message"),
    [
        (0, 0, "chunk_size"),
        (-1, 0, "chunk_size"),
        (True, 0, "chunk_size"),
        (1.0, 0, "chunk_size"),
        ("2", 0, "chunk_size"),
        (2, -1, "overlap"),
        (2, 2, "overlap"),
        (2, 3, "overlap"),
        (2, False, "overlap"),
        (2, 0.0, "overlap"),
    ],
)
def test_bad_configuration_even_on_empty_file(size, overlap, message):
    with pytest.raises(ValueError, match=message):
        chunk_file(pinned_file(0), "", chunk_size=size, overlap=overlap)


@pytest.mark.parametrize(("count", "text"), [(1, ""), (0, " "), (2, "a\n")])
def test_line_count_checked_even_for_skipped_windows(count, text):
    with pytest.raises(ValueError, match="line count"):
        chunk_file(pinned_file(count), text, chunk_size=2, overlap=0)


@pytest.mark.parametrize("text", [None, b""])
def test_requires_decoded_source(text):
    with pytest.raises(TypeError, match="decoded text"):
        chunk_file(pinned_file(0), text, chunk_size=1, overlap=0)


CLASS_TEXT = (
    "# module\n"
    "class C:\n"
    "    def first(self):\n"
    "        def inner():\n"
    "            return 1\n"
    "        return inner()\n"
    "    a = 1\n"
    "    b = 2\n"
    "    c = 3\n"
    "    def last(self):\n"
    "        return 2\n"
    "result = C()"
)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (10, [(1, 1), (2, 11), (12, 12)]),
        (4, [(1, 1), (2, 2), (3, 6), (7, 9), (10, 11), (12, 12)]),
        (
            2,
            [
                (1, 1),
                (2, 2),
                (3, 3),
                (4, 5),
                (6, 6),
                (7, 8),
                (8, 9),
                (10, 11),
                (12, 12),
            ],
        ),
    ],
)
def test_nested_symbols_and_oversized_fallback(size, expected):
    file = pinned_file(12)
    symbols = [
        symbol(file, "C", 2, 11, SymbolKind.CLASS),
        symbol(file, "C.first", 3, 6, SymbolKind.METHOD),
        symbol(file, "C.first.inner", 4, 5, SymbolKind.FUNCTION),
        symbol(file, "C.last", 10, 11, SymbolKind.METHOD),
    ]
    chunks = chunk_file(file, CLASS_TEXT, chunk_size=size, overlap=1, symbols=symbols)
    assert spans(chunks) == expected
    assert chunks == chunk_file(
        file,
        CLASS_TEXT,
        chunk_size=size,
        overlap=1,
        symbols=reversed(symbols + symbols),
    )


def test_oversized_function_without_child_symbols():
    text = "before = 0\ndef f():\n    a = 1\n    b = 2\n    return a + b\nafter = f()"
    file = pinned_file(6)
    chunks = chunk_file(
        file,
        text,
        chunk_size=3,
        overlap=2,
        symbols=[symbol(file, "f", 2, 5, SymbolKind.FUNCTION)],
    )
    assert spans(chunks) == [(1, 1), (2, 4), (3, 5), (6, 6)]


def test_reject_crossing_symbols_even_inside_intact_parent():
    file = pinned_file(12)
    symbols = [
        symbol(file, "C", 2, 11, SymbolKind.CLASS),
        symbol(file, "C.f", 3, 7, SymbolKind.METHOD),
        symbol(file, "C.g", 6, 9, SymbolKind.METHOD),
    ]
    with pytest.raises(ValueError, match="disjoint or nested"):
        chunk_file(file, CLASS_TEXT, chunk_size=12, overlap=0, symbols=symbols)


def test_reject_out_of_bounds_symbol():
    file = pinned_file(2)
    with pytest.raises(ValueError, match="line_count"):
        chunk_file(
            file,
            "def f():\n    pass",
            chunk_size=2,
            overlap=0,
            symbols=[symbol(file, "f", 1, 3, SymbolKind.FUNCTION)],
        )


@pytest.mark.parametrize(
    "different_identity",
    [{"repo_id": "other/billing"}, {"commit": "2" * 40}, {"path": "Billing.py"}],
)
def test_identical_text_isolated_by_file_identity(different_identity):
    file, other = pinned_file(1), pinned_file(1, **different_identity)
    text = "def f(): pass"
    (first,) = chunk_file(file, text, chunk_size=2, overlap=0)
    (second,) = chunk_file(other, text, chunk_size=2, overlap=0)
    assert first.chunk_id != second.chunk_id
    with pytest.raises(ValueError, match="different file_id"):
        chunk_file(
            file,
            text,
            chunk_size=2,
            overlap=0,
            symbols=[symbol(other, "f", 1, 1, SymbolKind.FUNCTION)],
        )


def test_configuration_is_versioned_even_for_same_span():
    file = pinned_file(1)
    chunks = [
        chunk_file(file, "pass", chunk_size=size, overlap=overlap)[0]
        for size, overlap in [(1, 0), (2, 0), (2, 1)]
    ]
    assert len({chunk.chunker_version for chunk in chunks}) == 3
    assert len({chunk.chunk_id for chunk in chunks}) == 3
