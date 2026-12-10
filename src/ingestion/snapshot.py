"""Verify local commits, discover Python entries and read their pinned source."""

import codecs
import hashlib
import os
import re
import subprocess
import tokenize
from bisect import bisect_left
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from io import BufferedIOBase, BytesIO, StringIO
from pathlib import Path
from time import monotonic
from types import MappingProxyType

from src.schemas.repository import CommitRef, SourceFile, SourceID

# Deployment-owned locations. Never search the checkout or the caller's PATH.
# Use the native binary directly so a timeout terminates the metadata producer.
_GIT = Path(
    r"C:\Program Files\Git\mingw64\bin\git.exe" if os.name == "nt" else "/usr/bin/git"
)
_GIT_FLAGS = ("--no-replace-objects", "--no-lazy-fetch")
_TIMEOUT_SECONDS = 10


class IngestionError(ValueError):
    """A known ingestion failure with a stable code and bounded diagnostic."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class UnsupportedSourceError(IngestionError):
    """Source rejected by the configured size, binary or encoding policy."""


class SnapshotIntegrityError(IngestionError):
    """The requested evidence could not be verified against its snapshot."""


def _directory(path: str | Path) -> Path:
    """Resolve an existing directory on the caller's trusted local filesystem."""
    if path == "":
        raise IngestionError("invalid_root", "Expected an explicit directory path")
    try:
        candidate = Path(path)
        if candidate.drive.startswith("\\\\"):
            raise IngestionError(
                "invalid_root", "Network and device paths are unsupported"
            )
        resolved = candidate.resolve(strict=True)
        if resolved.is_dir():
            return resolved
    except (OSError, RuntimeError, TypeError):
        pass
    raise IngestionError("invalid_root", "Expected an existing local directory")


def _check_layout(root: Path) -> None:
    """Reject common layouts that redirect Git beyond an ordinary checkout."""
    git_dir = root / ".git"
    objects = git_dir / "objects"
    if not git_dir.is_dir():
        raise IngestionError(
            "unsupported_layout",
            "Expected a checkout root with an ordinary .git directory",
        )
    for directory in (git_dir, objects, objects / "info"):
        if directory.resolve() != directory:
            raise IngestionError(
                "unsupported_layout", "Redirected Git metadata is unsupported"
            )
    for marker in (git_dir / "commondir", objects / "info" / "alternates"):
        if os.path.lexists(marker):
            raise IngestionError(
                "unsupported_layout",
                "Shared Git directories and alternate stores are unsupported",
            )


def _git_environment(root: Path) -> dict[str, str]:
    """Construct the same isolated environment for every Git metadata query."""
    env = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CEILING_DIRECTORIES": str(root.parent),
        "LC_ALL": "C",
    }
    if os.name == "nt":
        env["SystemRoot"] = os.environ["SystemRoot"]
    return env


def _git(root: Path, *arguments: str, data: bytes = b"") -> bytes:
    """Capture one metadata answer. Bulk output needs a bounded reader."""
    try:
        result = subprocess.run(
            [str(_GIT), *_GIT_FLAGS, *arguments],
            cwd=root,
            env=_git_environment(root),
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise IngestionError(
            "git_timeout", "Git snapshot verification timed out"
        ) from None
    except OSError:
        raise IngestionError(
            "git_unavailable", "Unable to start the configured Git executable"
        ) from None
    if result.returncode:
        raise IngestionError(
            "git_failed", f"Git {arguments[0]} failed (exit {result.returncode})"
        )
    return result.stdout.removesuffix(b"\n")


def verify_snapshot(
    local_root: str | Path, revision: CommitRef, *, allowed_root: str | Path
) -> CommitRef:
    """Verify one local commit using a caller-authorized repo_id/root binding.

    Requires stable, trusted Git administration files and local storage. Checks
    the named object's identity and type only. Worktree contents are never read.
    """
    if not isinstance(revision, CommitRef):
        raise TypeError("Expected a CommitRef")
    # A caller can bypass Pydantic validation through model_copy(update=...).
    try:
        CommitRef(repo_id=revision.repo_id, commit=revision.commit)
    except (AttributeError, ValueError):
        raise IngestionError("invalid_revision", "Invalid CommitRef fields") from None
    root = _directory(local_root)
    authorized = _directory(allowed_root)
    try:
        if not root.samefile(authorized):
            raise IngestionError(
                "unauthorized_root", "Repository root is not authorized"
            )
        _check_layout(root)
        top = _git(root, "rev-parse", "--show-toplevel")
        if not root.samefile(os.fsdecode(top)):
            raise SnapshotIntegrityError(
                "root_mismatch", "Directory differs from the Git checkout root"
            )
    except (OSError, RuntimeError):
        raise IngestionError(
            "layout_unavailable", "Unable to verify the local checkout layout"
        ) from None

    # Batch metadata reports the resolved full ID as well as the unpeeled type.
    oid = revision.commit.encode("ascii")
    info = _git(
        root, "cat-file", "--batch-check=%(objectname) %(objecttype)", data=oid + b"\n"
    )
    if info == oid + b" missing":
        raise SnapshotIntegrityError(
            "missing_object", "Git object is unavailable locally"
        )
    fields = info.split()
    if len(fields) != 2 or fields[0] != oid:
        raise SnapshotIntegrityError(
            "object_id_mismatch", "Git did not return the exact requested object ID"
        )
    if fields[1] != b"commit":
        raise SnapshotIntegrityError(
            "wrong_object_type", "Requested Git object must have type commit"
        )
    return revision


@dataclass(frozen=True)
class DiscoveryPolicy:
    """Case-sensitive directory components and whole-command resource budgets."""

    excluded_directories: frozenset[str] = frozenset({"vendor", "generated"})
    max_output_bytes: int = 8 * 1024 * 1024
    max_entries: int = 50_000

    def __post_init__(self) -> None:
        for limit in (self.max_output_bytes, self.max_entries):
            if type(limit) is not int or limit < 1:
                raise ValueError("Discovery limits must be positive integers")
        if not isinstance(self.excluded_directories, frozenset):
            raise TypeError("Expected a frozenset of excluded directory components")
        for name in self.excluded_directories:
            if not isinstance(name, str) or "/" in name:
                raise ValueError("Expected one directory component per exclusion")
            SourceFile.check_path(name)


@dataclass(frozen=True)
class PythonEntry:
    path: str
    mode: str
    blob_id: str


@dataclass(frozen=True)
class SkippedEntry:
    # Bytes identify even names that cannot be represented by our UTF-8 policy.
    path_bytes: bytes
    reason: str


@dataclass(frozen=True)
class DiscoveryResult:
    revision: CommitRef
    entries: tuple[PythonEntry, ...]
    skipped: tuple[SkippedEntry, ...]


def _read_limited(
    stream: BufferedIOBase, max_bytes: int, max_entries: int | None = None
) -> bytearray:
    """Buffer at most max_bytes. Only NUL-delimited listings have a record budget."""
    output = bytearray()
    count = 0
    while True:
        remaining = max_bytes - len(output)
        chunk = stream.read1(min(65536, remaining + 1))
        if not chunk:
            return output
        if len(chunk) > remaining:
            if max_entries is not None:
                raise IngestionError(
                    "discovery_byte_limit",
                    "Git tree output exceeds discovery byte limit",
                )
            raise SnapshotIntegrityError(
                "size_mismatch", "Git output exceeds byte limit"
            )
        if max_entries is not None:
            count += chunk.count(b"\0")
            if count > max_entries:
                raise IngestionError(
                    "discovery_entry_limit",
                    "Git tree output exceeds discovery entry limit",
                )
        output.extend(chunk)


def _read_listing(stream: BufferedIOBase, policy: DiscoveryPolicy) -> bytearray:
    return _read_limited(stream, policy.max_output_bytes, policy.max_entries)


def _bounded_git_output(
    root: Path,
    arguments: list[str],
    read: Callable[[BufferedIOBase], bytearray],
    operation: str,
) -> bytearray:
    """Drain the pipe under one deadline, including a stalled read or Git exit."""
    command = [str(_GIT), *_GIT_FLAGS, *arguments]
    label = "tree discovery" if operation == "ls-tree" else operation
    deadline = monotonic() + _TIMEOUT_SECONDS
    try:
        with (
            subprocess.Popen(
                command,
                cwd=root,
                env=_git_environment(root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as process,
            ThreadPoolExecutor(max_workers=1) as reader,
        ):
            try:
                future = reader.submit(read, process.stdout)
                output = future.result(timeout=max(0, deadline - monotonic()))
                code = process.wait(timeout=max(0, deadline - monotonic()))
                if code:
                    raise IngestionError(
                        "git_failed", f"Git {operation} failed (exit {code})"
                    )
                return output
            finally:
                # Closing the producer unblocks a worker waiting for pipe data.
                if process.poll() is None:
                    process.kill()
    except (TimeoutError, subprocess.TimeoutExpired):
        raise IngestionError("git_timeout", f"Git {label} timed out") from None
    except OSError:
        raise IngestionError(
            "git_unavailable", f"Unable to run local Git {label}"
        ) from None


def _tree_output(root: Path, revision: CommitRef, policy: DiscoveryPolicy) -> bytearray:
    return _bounded_git_output(
        root,
        ["ls-tree", "-r", "-z", "--full-tree", revision.commit],
        partial(_read_listing, policy=policy),
        "ls-tree",
    )


_TREE_HEADER = re.compile(
    rb"(100644 blob|100755 blob|120000 blob|160000 commit) ([0-9a-f]+)"
)


def _parse_listing(
    listing: bytearray, revision: CommitRef, policy: DiscoveryPolicy
) -> DiscoveryResult:
    """Validate the complete listing and classify each unique leaf path."""
    leaves: dict[bytes, tuple[bytes, bytes]] = {}
    start = 0
    while start < len(listing):
        end = listing.find(b"\0", start)
        if end < 0:
            raise SnapshotIntegrityError(
                "malformed_tree_listing", "Unterminated Git tree record"
            )
        header, _, raw = bytes(listing[start:end]).partition(b"\t")
        match = _TREE_HEADER.fullmatch(header)
        if match is None or not raw:
            raise SnapshotIntegrityError(
                "malformed_tree_listing", "Malformed Git tree record"
            )
        mode_type, oid = match.groups()
        if len(oid) != len(revision.commit) or not oid.strip(b"0"):
            raise SnapshotIntegrityError(
                "malformed_tree_listing", "Invalid Git tree object ID"
            )
        if any(part in (b"", b".", b"..") for part in raw.split(b"/")):
            raise SnapshotIntegrityError(
                "malformed_tree_listing", "Malformed Git tree path"
            )
        if raw in leaves:
            raise SnapshotIntegrityError(
                "malformed_tree_listing", "Duplicate Git tree path"
            )
        leaves[raw] = mode_type[:6], oid
        start = end + 1

    entries = []
    skipped = []
    paths = sorted(leaves)
    for raw in paths:
        child_prefix = raw + b"/"
        child = bisect_left(paths, child_prefix)
        if child < len(paths) and paths[child].startswith(child_prefix):
            raise SnapshotIntegrityError(
                "malformed_tree_listing", "Git tree path is both a leaf and a directory"
            )
        mode, oid = leaves[raw]
        try:
            path = raw.decode("utf-8")
            SourceFile.check_path(path)
        except UnicodeDecodeError:
            skipped.append(SkippedEntry(raw, "invalid_utf8"))
            continue
        except ValueError:
            skipped.append(SkippedEntry(raw, "unsupported_path"))
            continue
        if mode == b"120000":
            reason = "symlink"
        elif mode == b"160000":
            reason = "submodule"
        elif policy.excluded_directories.intersection(path.split("/")[:-1]):
            reason = "excluded_directory"
        elif not path.endswith(".py"):
            reason = "extension"
        else:
            entries.append(PythonEntry(path, mode.decode("ascii"), oid.decode("ascii")))
            continue
        skipped.append(SkippedEntry(raw, reason))
    return DiscoveryResult(revision, tuple(entries), tuple(skipped))


def discover_python_entries(
    local_root: str | Path,
    revision: CommitRef,
    policy: DiscoveryPolicy,
    *,
    allowed_root: str | Path,
) -> DiscoveryResult:
    """List eligible Python blobs and all skipped leaves in one authorized commit."""
    if not isinstance(policy, DiscoveryPolicy):
        raise TypeError("Expected a DiscoveryPolicy")
    root = _directory(local_root)
    verified = verify_snapshot(root, revision, allowed_root=allowed_root)
    listing = _tree_output(root, verified, policy)
    return _parse_listing(listing, verified, policy)


@dataclass(frozen=True)
class BlobLimits:
    """Maximum uncompressed bytes in one Python source blob."""

    max_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        if type(self.max_bytes) is not int or self.max_bytes < 0:
            raise IngestionError(
                "invalid_limit", "Blob byte limit must be a nonnegative integer"
            )


@dataclass(frozen=True)
class DecodedBlob:
    revision: CommitRef
    entry: PythonEntry
    encoding: str
    byte_count: int
    text: str
    line_count: int


def _verify_tree_entry(root: Path, revision: CommitRef, entry: PythonEntry) -> None:
    """Bind even a caller-constructed entry to one exact committed tree record."""
    if not isinstance(entry, PythonEntry):
        raise TypeError("Expected a PythonEntry")
    if not isinstance(entry.path, str) or not entry.path.endswith(".py"):
        raise IngestionError(
            "invalid_entry", "Expected a repository-relative Python path"
        )
    try:
        SourceFile.check_path(entry.path)
    except ValueError as exc:
        raise IngestionError("invalid_entry", str(exc)) from None
    if entry.mode not in ("100644", "100755"):
        raise IngestionError("invalid_entry", "Expected a regular Python file mode")
    if (
        not isinstance(entry.blob_id, str)
        or len(entry.blob_id) != len(revision.commit)
        or not re.fullmatch("[0-9a-f]+", entry.blob_id)
        or not entry.blob_id.strip("0")
    ):
        raise IngestionError("invalid_entry", "Invalid blob ID")
    try:
        expected = f"{entry.mode} blob {entry.blob_id}\t{entry.path}\0".encode()
    except UnicodeEncodeError:
        raise IngestionError(
            "invalid_entry", "Python entry path is outside the UTF-8 policy"
        ) from None
    record = _bounded_git_output(
        root,
        [
            "--literal-pathspecs",
            "ls-tree",
            "-z",
            "--full-tree",
            revision.commit,
            "--",
            entry.path,
        ],
        partial(_read_limited, max_bytes=len(expected)),
        "ls-tree",
    )
    if record != expected:
        raise SnapshotIntegrityError(
            "entry_mismatch", "Python entry does not match the pinned Git tree"
        )


def _blob_size(root: Path, entry: PythonEntry) -> int:
    """Check availability and storage type before requesting any content."""
    oid = entry.blob_id.encode("ascii")
    info = _git(
        root,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        data=oid + b"\n",
    )
    if info == oid + b" missing":
        raise SnapshotIntegrityError(
            "missing_object", "Source blob is unavailable locally"
        )
    fields = info.split(b" ")
    if (
        len(fields) == 3
        and fields[0] == oid
        and fields[1] in (b"tree", b"commit", b"tag")
    ):
        raise SnapshotIntegrityError(
            "wrong_object_type", "Git returned inconsistent source blob metadata"
        )
    if (
        len(fields) != 3
        or fields[:2] != [oid, b"blob"]
        or not re.fullmatch(rb"[0-9]{1,20}", fields[2])
    ):
        raise SnapshotIntegrityError(
            "invalid_blob_metadata", "Git returned inconsistent source blob metadata"
        )
    return int(fields[2])


def _source_line_count(text: str) -> int:
    """Use the physical lines recognized by read_source_span."""
    with StringIO(text, newline="") as lines:
        return sum(1 for _ in lines)


def _decode_source(raw: bytearray) -> tuple[str, str, int]:
    """Decode strictly while preserving the shared span reader's physical lines."""
    if b"\0" in raw:
        raise UnsupportedSourceError(
            "binary_content", "Source contains a binary NUL byte"
        )
    # The detector needs physical lines. Normalize only its input copy so CR-only
    # sources can declare an encoding; decode the untouched original below.
    header = BytesIO(raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
    try:
        detected, _ = tokenize.detect_encoding(header.readline)
        encoding = codecs.lookup(detected).name
    except (SyntaxError, UnicodeError):
        raise UnsupportedSourceError(
            "invalid_encoding", "Invalid Python source encoding declaration or header"
        ) from None
    if encoding not in ("utf-8", "utf-8-sig", "ascii", "iso8859-1"):
        raise UnsupportedSourceError(
            "unsupported_codec", "Unsupported Python source encoding"
        )
    try:
        text = raw.decode(encoding, errors="strict")
    except UnicodeDecodeError:
        raise UnsupportedSourceError(
            "invalid_encoding", "Source bytes are invalid for the detected encoding"
        ) from None
    return encoding, text, _source_line_count(text)


def read_python_blob(
    local_root: str | Path,
    revision: CommitRef,
    entry: PythonEntry,
    limits: BlobLimits,
    *,
    allowed_root: str | Path,
    remaining_source_bytes: int | None = None,
) -> DecodedBlob:
    """Read one authorized, tree-bound Python blob without importing its source."""
    if not isinstance(limits, BlobLimits):
        raise TypeError("Expected BlobLimits")
    if remaining_source_bytes is not None and (
        type(remaining_source_bytes) is not int or remaining_source_bytes < 0
    ):
        raise IngestionError(
            "invalid_limit", "Expected a nonnegative remaining byte allowance"
        )
    root = _directory(local_root)
    revision = verify_snapshot(root, revision, allowed_root=allowed_root)
    _verify_tree_entry(root, revision, entry)
    size = _blob_size(root, entry)
    if size > limits.max_bytes:
        raise UnsupportedSourceError("blob_too_large", "Source blob exceeds byte limit")
    if remaining_source_bytes is not None and size > remaining_source_bytes:
        raise IngestionError(
            "collection_byte_limit",
            "Source blob exceeds remaining collection allowance",
        )
    raw = _bounded_git_output(
        root,
        ["cat-file", "blob", entry.blob_id],
        partial(_read_limited, max_bytes=size),
        "cat-file",
    )
    if len(raw) != size:
        raise SnapshotIntegrityError(
            "size_mismatch", "Source blob length differs from Git metadata"
        )
    algorithm = "sha1" if len(entry.blob_id) == 40 else "sha256"
    digest = hashlib.new(
        algorithm, f"blob {size}\0".encode("ascii"), usedforsecurity=False
    )
    digest.update(raw)
    if digest.hexdigest() != entry.blob_id:
        raise SnapshotIntegrityError(
            "digest_mismatch", "Source bytes differ from the pinned blob ID"
        )
    encoding, text, lines = _decode_source(raw)
    return DecodedBlob(revision, entry, encoding, size, text, lines)


def add_source_file(
    files: dict[SourceID, SourceFile],
    source_texts: dict[SourceID, str],
    decoded_blob: DecodedBlob,
) -> SourceFile:
    """Insert or replay one entry from the trusted read_python_blob producer.

    The caller owns two distinct, single-writer dictionaries. Only the incoming
    key is checked. Git provenance, byte count and codec belong to the producer.
    """
    if type(files) is not dict or type(source_texts) is not dict:
        raise TypeError("Expected two plain source-map dictionaries")
    if files is source_texts:
        raise IngestionError("invalid_maps", "Expected distinct source maps")
    if not isinstance(decoded_blob, DecodedBlob):
        raise TypeError("Expected a DecodedBlob")
    revision, entry, text = decoded_blob.revision, decoded_blob.entry, decoded_blob.text
    if not isinstance(revision, CommitRef) or not isinstance(entry, PythonEntry):
        raise IngestionError("invalid_decoded_blob", "Invalid decoded blob identity")
    if not isinstance(text, str) or not isinstance(entry.path, str):
        raise IngestionError(
            "invalid_decoded_blob", "Expected decoded text and a string path"
        )
    try:
        # Revalidate fields even if the input revision came from model_copy(update=...).
        revision = CommitRef(repo_id=revision.repo_id, commit=revision.commit)
        file_id = revision.file_id_for(entry.path)
        candidate = SourceFile(
            file_id=file_id,
            revision=revision,
            path=entry.path,
            line_count=decoded_blob.line_count,
        )
    except (ValueError, AttributeError):
        raise IngestionError(
            "invalid_decoded_blob", "Invalid decoded source metadata"
        ) from None
    if _source_line_count(text) != candidate.line_count:
        raise SnapshotIntegrityError(
            "line_count_mismatch", "Decoded text disagrees with its line count"
        )

    if (file_id in files) != (file_id in source_texts):
        raise SnapshotIntegrityError(
            "inconsistent_source_maps", "File ID occurs in only one source map"
        )
    if file_id in files:
        previous = files[file_id]
        if not isinstance(previous, SourceFile) or previous.file_id != file_id:
            raise SnapshotIntegrityError(
                "metadata_conflict", "Invalid existing file record"
            )
        if previous.revision != revision or previous.path != candidate.path:
            raise SnapshotIntegrityError(
                "file_id_collision", "One file ID names different versioned paths"
            )
        if type(previous.line_count) is not int or previous != candidate:
            raise SnapshotIntegrityError(
                "metadata_conflict", "Existing file metadata differs"
            )
        if source_texts[file_id] != text:
            raise SnapshotIntegrityError(
                "text_conflict", "Existing decoded source differs"
            )
        return previous

    files[file_id] = candidate
    source_texts[file_id] = text
    return candidate


@dataclass(frozen=True)
class IngestionPolicy:
    discovery: DiscoveryPolicy = DiscoveryPolicy()
    blob_limits: BlobLimits = BlobLimits()
    max_eligible_files: int = 5_000
    max_source_bytes: int = 64 * 1024 * 1024
    skip_unsupported: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.discovery, DiscoveryPolicy) or not isinstance(
            self.blob_limits, BlobLimits
        ):
            raise TypeError("Expected DiscoveryPolicy and BlobLimits")
        if type(self.skip_unsupported) is not bool:
            raise TypeError("Expected boolean skip_unsupported")
        for limit in (self.max_eligible_files, self.max_source_bytes):
            if type(limit) is not int or limit < 0:
                raise IngestionError(
                    "invalid_limit", "Collection limits must be nonnegative integers"
                )


@dataclass(frozen=True)
class ContentSkip:
    entry: PythonEntry
    reason_code: str


@dataclass(frozen=True)
class IngestionStats:
    eligible_files: int
    accepted_files: int
    discovery_skips: int
    content_skips: int
    accepted_bytes: int


@dataclass(frozen=True)
class IngestionResult:
    revision: CommitRef
    files: Mapping[SourceID, SourceFile]
    source_texts: Mapping[SourceID, str]
    discovery_skips: tuple[SkippedEntry, ...]
    content_skips: tuple[ContentSkip, ...]
    stats: IngestionStats


def ingest_snapshot(
    local_root: str | Path,
    revision: CommitRef,
    policy: IngestionPolicy,
    *,
    allowed_root: str | Path,
) -> IngestionResult:
    """Ingest one pinned tree with private single-writer maps and per-command deadlines.

    After the per-blob size check, a blob larger than the remaining collection
    byte budget aborts ingestion before transfer or decoding. This also applies
    with skip_unsupported=True, even if decoding would have rejected the blob.
    """
    if not isinstance(policy, IngestionPolicy):
        raise TypeError("Expected an IngestionPolicy")
    root = _directory(local_root)
    listing = discover_python_entries(
        root, revision, policy.discovery, allowed_root=allowed_root
    )
    eligible = len(listing.entries)
    if eligible > policy.max_eligible_files:
        raise IngestionError(
            "collection_file_limit", "Eligible files exceed collection limit"
        )

    files: dict[SourceID, SourceFile] = {}
    texts: dict[SourceID, str] = {}
    skipped: list[ContentSkip] = []
    accepted_bytes = 0
    for entry in listing.entries:
        remaining = policy.max_source_bytes - accepted_bytes
        try:
            blob = read_python_blob(
                root,
                revision,
                entry,
                policy.blob_limits,
                allowed_root=allowed_root,
                remaining_source_bytes=remaining,
            )
        except UnsupportedSourceError as exc:
            if not policy.skip_unsupported:
                raise
            skipped.append(ContentSkip(entry, exc.reason_code))
            continue
        if blob.revision != revision or blob.entry != entry:
            raise SnapshotIntegrityError(
                "entry_mismatch", "Decoded blob differs from discovered entry"
            )
        add_source_file(files, texts, blob)
        accepted_bytes += blob.byte_count

    stats = IngestionStats(
        eligible, len(files), len(listing.skipped), len(skipped), accepted_bytes
    )
    return IngestionResult(
        revision,
        MappingProxyType(files),
        MappingProxyType(texts),
        listing.skipped,
        tuple(skipped),
        stats,
    )
