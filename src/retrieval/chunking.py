"""Deterministic, line-based chunks of one decoded repository file."""

from collections.abc import Iterable, Iterator
from io import StringIO
from itertools import pairwise

from src.schemas.code import CodeSymbol
from src.schemas.repository import SourceFile, SourceLocation, validate_location
from src.schemas.retrieval import CodeChunk, chunk_id_for, validate_chunk


def _region_boundaries(
    source_file: SourceFile, symbols: Iterable[CodeSymbol], chunk_size: int
) -> list[int]:
    """Return one-based region starts and the exclusive end of the file."""
    spans = set()
    for symbol in symbols:
        validate_location(symbol.location, source_file)
        spans.add((symbol.location.start_line, symbol.location.end_line))

    boundaries = {1, source_file.line_count + 1}
    enclosing_ends: list[int] = []
    intact_through = 0
    # Visit parents before children, including when they start on the same line.
    for start, end in sorted(spans, key=lambda span: (span[0], -span[1])):
        while enclosing_ends and start > enclosing_ends[-1]:
            enclosing_ends.pop()
        if enclosing_ends and end > enclosing_ends[-1]:
            raise ValueError("symbol ranges must be disjoint or nested")
        enclosing_ends.append(end)
        if start > intact_through:
            boundaries.update((start, end + 1))
            if end - start + 1 <= chunk_size:
                intact_through = end
    return sorted(boundaries)


def _windows(
    boundaries: list[int], chunk_size: int, overlap: int
) -> Iterator[tuple[int, int]]:
    """Yield one-based inclusive windows without crossing a region boundary."""
    for start, stop in pairwise(boundaries):
        while start < stop:
            end = min(start + chunk_size, stop) - 1
            yield start, end
            if end == stop - 1:
                break
            start += chunk_size - overlap


def chunk_file(
    source_file: SourceFile,
    source_text: str,
    *,
    chunk_size: int,
    overlap: int,
    symbols: Iterable[CodeSymbol] = (),
) -> list[CodeChunk]:
    """Chunk decoded text supplied by ingestion for this exact source file.

    Both sizes count physical lines. With no symbols, windows span the whole
    file. A fitting outer symbol stays intact, including its nested symbols.
    An oversized symbol is split at available child boundaries and its remaining
    regions use fixed windows. Gaps outside symbols use the same window rule.
    Overlap applies within a region. Whitespace-only windows emit no record.
    """
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be an integer from 0 to chunk_size - 1")
    if not isinstance(source_text, str):
        raise TypeError("source_text must be decoded text")

    # Match read_source_span: LF, CRLF and CR are the only line delimiters.
    with StringIO(source_text, newline="") as stream:
        lines = stream.readlines()
    if len(lines) != source_file.line_count:
        raise ValueError("source text line count does not match the pinned file")

    boundaries = _region_boundaries(source_file, symbols, chunk_size)
    version = f"code-lines-v1/size={chunk_size}/overlap={overlap}"
    files = {source_file.file_id: source_file}
    source_texts = {source_file.file_id: source_text}
    chunks = []
    for start, end in _windows(boundaries, chunk_size, overlap):
        text = "".join(lines[start - 1 : end])
        if text.isspace():
            continue
        location = SourceLocation(
            file_id=source_file.file_id, start_line=start, end_line=end
        )
        chunk = CodeChunk(
            chunk_id=chunk_id_for(location, version),
            location=location,
            text=text,
            chunker_version=version,
        )
        validate_chunk(
            chunk, source_file.revision, files=files, source_texts=source_texts
        )
        chunks.append(chunk)
    return chunks
