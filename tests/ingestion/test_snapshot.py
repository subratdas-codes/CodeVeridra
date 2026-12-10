"""Local-only snapshot checks using synthetic repositories and metadata."""

import os
import subprocess
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.ingestion import snapshot
from src.schemas.evidence import SourceEvidence, evidence_id_for, validate_evidence
from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    read_source_span,
)


@pytest.fixture
def git():
    env = {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ALLOW_PROTOCOL": "",
        "GIT_AUTHOR_NAME": "Fixture",
        "GIT_COMMITTER_NAME": "Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
        "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00Z",
    }
    if os.name == "nt":
        env["SystemRoot"] = os.environ["SystemRoot"]

    def run(root, *args, data=b""):
        result = subprocess.run(
            [str(snapshot._GIT), *args],
            cwd=root,
            env=env,
            input=data,
            capture_output=True,
            check=True,
            timeout=10,
        )
        return result.stdout.decode("ascii").strip()

    return run


@pytest.fixture
def create_checkout(git, tmp_path):
    def create(name="repo with spaces", object_format="sha1"):
        root = tmp_path / name
        root.mkdir()
        git(
            root,
            "init",
            "--template=",
            "-b",
            "main",
            f"--object-format={object_format}",
        )
        (root / "sample.txt").write_bytes(b"fixture\n")
        git(root, "add", "--", "sample.txt")
        git(root, "commit", "-m", "fixture")
        revision = CommitRef(
            repo_id="synthetic/demo", commit=git(root, "rev-parse", "HEAD")
        )
        return root, revision

    return create


@pytest.fixture
def checkout(create_checkout):
    return create_checkout()


def test_existing_commit_in_checkout_with_spaces(checkout):
    root, revision = checkout
    assert " " in root.name
    assert snapshot.verify_snapshot(str(root), revision, allowed_root=root) is revision


def test_sha256_requires_full_storage_id(create_checkout):
    root, revision = create_checkout(object_format="sha256")
    assert snapshot.verify_snapshot(root, revision, allowed_root=root) == revision
    prefix = CommitRef(repo_id=revision.repo_id, commit=revision.commit[:40])
    with pytest.raises(ValueError, match="exact requested object ID"):
        snapshot.verify_snapshot(root, prefix, allowed_root=root)


def test_missing_commit_in_partial_repository(checkout, git):
    root, revision = checkout
    git(root, "config", "remote.fixture.promisor", "true")
    missing = CommitRef(repo_id=revision.repo_id, commit="1" * 40)
    with pytest.raises(ValueError, match="unavailable locally"):
        snapshot.verify_snapshot(root, missing, allowed_root=root)


@pytest.mark.parametrize(
    "reference", ["HEAD:sample.txt", "HEAD^{tree}", "refs/tags/v1"]
)
def test_wrong_object_type(checkout, git, reference):
    root, revision = checkout
    if reference == "refs/tags/v1":
        git(root, "tag", "-a", "v1", "-m", "fixture tag")
    wrong = CommitRef(
        repo_id=revision.repo_id, commit=git(root, "rev-parse", reference)
    )
    with pytest.raises(ValueError, match="type commit"):
        snapshot.verify_snapshot(root, wrong, allowed_root=root)


@pytest.mark.parametrize("name", ["plain", "missing", "nested", "gitfile", "file"])
def test_invalid_checkout_directory(checkout, tmp_path, name):
    root, revision = checkout
    candidate = (root if name == "nested" else tmp_path) / name
    if name == "file":
        candidate.touch()
    elif name != "missing":
        candidate.mkdir()
        if name == "gitfile":
            (candidate / ".git").write_text(f"gitdir: {root / '.git'}\n")
    with pytest.raises(
        ValueError, match="existing local directory|ordinary .git directory"
    ):
        snapshot.verify_snapshot(candidate, revision, allowed_root=candidate)


def test_other_checkout_is_unauthorized(checkout, create_checkout):
    root, revision = checkout
    other, _ = create_checkout("other")
    with patch.object(snapshot, "_git") as command:
        with pytest.raises(ValueError, match="not authorized"):
            snapshot.verify_snapshot(other, revision, allowed_root=root)
        command.assert_not_called()


def test_empty_authorization_cannot_default_to_working_directory(checkout, monkeypatch):
    root, revision = checkout
    monkeypatch.chdir(root)
    with pytest.raises(ValueError, match="explicit directory path"):
        snapshot.verify_snapshot(root, revision, allowed_root="")


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_windows_device_path_rejected_before_resolution():
    with patch.object(Path, "resolve") as resolve:
        with pytest.raises(ValueError, match="Network and device paths"):
            snapshot._directory(r"\\?\C:\fixture")
        resolve.assert_not_called()


def test_redirected_git_directory(checkout):
    root, revision = checkout
    metadata = root / ".git"
    target = root / "fixture-metadata"
    metadata.rename(target)
    if os.name == "nt":
        # CPython's Windows junction helper needs no symlink-creation privilege.
        from _winapi import CreateJunction

        CreateJunction(str(target), str(metadata))
    else:
        metadata.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="Redirected Git metadata"):
        snapshot.verify_snapshot(root, revision, allowed_root=root)


def test_git_reported_root_must_match(checkout, tmp_path, git):
    root, revision = checkout
    git(root, "config", "core.worktree", str(tmp_path))
    with pytest.raises(ValueError, match="differs from the Git checkout root"):
        snapshot.verify_snapshot(root, revision, allowed_root=root)


@pytest.mark.parametrize("marker", ["commondir", "objects/info/alternates"])
def test_shared_store_rejected(checkout, marker):
    root, revision = checkout
    path = root / ".git" / marker
    path.parent.mkdir(exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="unsupported"):
        snapshot.verify_snapshot(root, revision, allowed_root=root)


@pytest.mark.parametrize("value", ["1234abc", "main"])
def test_commitref_rejects_unpinned_revisions(value):
    with pytest.raises(ValidationError):
        CommitRef(repo_id="synthetic/demo", commit=value)


def test_unvalidated_model_copy_rejected(checkout):
    root, revision = checkout
    invalid = revision.model_copy(update={"commit": "main"})
    with pytest.raises(ValueError, match="Invalid CommitRef fields"):
        snapshot.verify_snapshot(root, invalid, allowed_root=root)


def test_wrong_revision_input(tmp_path):
    with pytest.raises(TypeError, match="Expected a CommitRef"):
        snapshot.verify_snapshot(tmp_path, "main", allowed_root=tmp_path)


def test_layout_access_failure_is_bounded(checkout):
    root, revision = checkout
    with (
        patch.object(snapshot, "_check_layout", side_effect=PermissionError("private")),
        pytest.raises(ValueError, match="Unable to verify the local checkout layout"),
    ):
        snapshot.verify_snapshot(root, revision, allowed_root=root)


def test_dirty_tree_and_moving_head(checkout, git):
    root, revision = checkout
    git(root, "commit", "--allow-empty", "-m", "advance the branch")
    (root / "sample.txt").write_bytes(b"dirty\n")
    assert git(root, "rev-parse", "HEAD") != revision.commit
    assert git(root, "status", "--porcelain").endswith("M sample.txt")
    assert snapshot.verify_snapshot(root, revision, allowed_root=root) == revision


def test_inherited_overrides_ignored(checkout, monkeypatch, tmp_path):
    root, revision = checkout
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG_GLOBAL",
        "PATH",
    ):
        monkeypatch.setenv(name, str(tmp_path / "unrelated"))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.bare")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
    assert snapshot.verify_snapshot(root, revision, allowed_root=root) == revision


def test_replacement_lookup_disabled(checkout, git):
    root, revision = checkout
    blob = git(root, "rev-parse", "HEAD:sample.txt")
    git(root, "update-ref", f"refs/replace/{blob}", revision.commit)
    assert git(root, "cat-file", "-t", blob) == "commit"
    original = CommitRef(repo_id=revision.repo_id, commit=blob)
    with pytest.raises(ValueError, match="type commit"):
        snapshot.verify_snapshot(root, original, allowed_root=root)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (subprocess.CompletedProcess([], 42, b"", b"private"), "exit 42"),
        (subprocess.TimeoutExpired("private", 10), "timed out"),
        (OSError("private"), "Unable to start"),
    ],
)
def test_git_failure_is_bounded(checkout, failure, message):
    root, revision = checkout
    with patch.object(subprocess, "run") as run:
        if isinstance(failure, Exception):
            run.side_effect = failure
        else:
            run.return_value = failure
        with pytest.raises(ValueError, match=message) as caught:
            snapshot.verify_snapshot(root, revision, allowed_root=root)
    args, kwargs = run.call_args
    assert Path(args[0][0]).is_absolute()
    assert "--no-lazy-fetch" in args[0]
    assert "--no-replace-objects" in args[0]
    assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
    assert kwargs["timeout"] == 10
    assert kwargs["stderr"] == subprocess.DEVNULL
    assert "private" not in str(caught.value)


def tree_record(name, header=b"100644 blob", oid=b"1" * 40):
    return header + b" " + oid + b"\t" + name + b"\0"


def discover(root, revision, **settings):
    return snapshot.discover_python_entries(
        root, revision, snapshot.DiscoveryPolicy(**settings), allowed_root=root
    )


@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
def test_discover_committed_tree_with_exact_paths(create_checkout, git, object_format):
    root, base = create_checkout(object_format=object_format)
    blob_id = git(root, "rev-parse", "HEAD:sample.txt")
    blob = blob_id.encode("ascii")

    def tree(*records):
        return git(root, "mktree", "-z", data=b"".join(records)).encode("ascii")

    names = ["a\tb\nc.py", "two words.py", "Café.py", "Cafe\u0301.py"]
    nested = tree(*(tree_record(name.encode(), oid=blob) for name in names))
    test_dir = tree(tree_record(b"test_charge.py", oid=blob))
    top = tree(
        *(
            tree_record(name, b"040000 tree", nested)
            for name in (b"src", b"vendor", b"generated", b"vendor_extra")
        ),
        tree_record(b"tests", b"040000 tree", test_dir),
        tree_record(b"run.py", b"100755 blob", blob),
        tree_record(b"link.py", b"120000 blob", blob),
        tree_record(b"module.py", b"160000 commit", base.commit.encode()),
        tree_record(b"README", oid=blob),
        tree_record(b"upper.PY", oid=blob),
        tree_record(b"\xff.py", oid=blob),
    )
    commit = git(root, "commit-tree", top.decode(), "-m", "tree fixture")
    revision = CommitRef(repo_id=base.repo_id, commit=commit)
    result = discover(root, revision)
    paths = sorted(
        [
            f"{directory}/{name}"
            for directory in ("src", "vendor_extra")
            for name in names
        ]
        + ["run.py", "tests/test_charge.py"]
    )
    assert result.revision == revision
    assert result.entries == tuple(
        snapshot.PythonEntry(path, "100755" if path == "run.py" else "100644", blob_id)
        for path in paths
    )
    reasons = {
        **{
            f"{directory}/{name}".encode(): "excluded_directory"
            for directory in ("vendor", "generated")
            for name in names
        },
        b"link.py": "symlink",
        b"module.py": "submodule",
        b"README": "extension",
        b"upper.PY": "extension",
        b"\xff.py": "invalid_utf8",
    }
    assert result.skipped == tuple(
        snapshot.SkippedEntry(p, reasons[p]) for p in sorted(reasons)
    )
    assert discover(root, revision) == result
    custom = discover(root, revision, excluded_directories=frozenset({"src"}))
    assert {e.path for e in custom.entries} == (
        set(paths) - {f"src/{name}" for name in names}
        | {f"{d}/{name}" for d in ("vendor", "generated") for name in names}
    )


def test_discover_historical_commit_excludes_worktree_and_index(checkout, git):
    root, first = checkout
    (root / "later.py").write_bytes(b"# fixture\n")
    git(root, "add", "--", "later.py")
    git(root, "commit", "-m", "advance")
    later = CommitRef(repo_id=first.repo_id, commit=git(root, "rev-parse", "HEAD"))
    (root / "staged.py").touch()
    git(root, "add", "--", "staged.py")
    (root / "untracked.py").touch()
    (root / "later.py").unlink()
    assert [e.path for e in discover(root, later).entries] == ["later.py"]
    original = discover(root, first)
    assert original.entries == ()
    assert original.skipped == (snapshot.SkippedEntry(b"sample.txt", "extension"),)


def test_empty_tree(checkout, git):
    root, base = checkout
    tree = git(root, "mktree")
    revision = CommitRef(
        repo_id=base.repo_id, commit=git(root, "commit-tree", tree, "-m", "empty")
    )
    assert discover(root, revision) == snapshot.DiscoveryResult(revision, (), ())


@pytest.mark.parametrize("missing_kind", ["blob", "tree"])
def test_discovery_requires_trees_but_only_names_blobs(checkout, git, missing_kind):
    root, base = checkout
    known = git(root, "rev-parse", "HEAD:sample.txt").encode()
    absent = b"d" * 40
    record = (
        tree_record(b"z.py", oid=absent)
        if missing_kind == "blob"
        else tree_record(b"z", b"040000 tree", absent)
    )
    tree = git(
        root,
        "mktree",
        "-z",
        "--missing",
        data=tree_record(b"README", oid=known) + record,
    )
    revision = CommitRef(
        repo_id=base.repo_id, commit=git(root, "commit-tree", tree, "-m", "incomplete")
    )
    if missing_kind == "tree":
        with pytest.raises(ValueError, match="Git ls-tree failed"):
            discover(root, revision)
    else:
        assert discover(root, revision) == snapshot.DiscoveryResult(
            revision,
            (snapshot.PythonEntry("z.py", "100644", absent.decode()),),
            (snapshot.SkippedEntry(b"README", "extension"),),
        )


@pytest.mark.parametrize("issue", ["unauthorized", "missing"])
def test_discovery_requires_verified_snapshot(checkout, tmp_path, issue):
    root, revision = checkout
    allowed = tmp_path if issue == "unauthorized" else root
    if issue == "missing":
        revision = CommitRef(repo_id=revision.repo_id, commit="1" * 40)
    with patch.object(snapshot, "_tree_output") as run:
        with pytest.raises(ValueError, match="not authorized|unavailable locally"):
            snapshot.discover_python_entries(
                root, revision, snapshot.DiscoveryPolicy(), allowed_root=allowed
            )
        run.assert_not_called()


@pytest.mark.parametrize(
    "data",
    [
        b"\0",
        tree_record(b""),
        tree_record(b"a.py")[:-1],
        tree_record(b"a.py").replace(b"\t", b" ", 1),
        tree_record(b"a.py", b"100644 commit"),
        tree_record(b"a.py", b"040000 tree"),
        tree_record(b"a.py", b"100600 blob"),
        tree_record(b"a.py", b"100644  blob"),
        *(
            tree_record(b"a.py", oid=oid)
            for oid in (b"a" * 39, b"a" * 64, b"X" * 40, b"0" * 40)
        ),
        *(tree_record(path) for path in (b"/a", b"a//b", b"../a", b"./a")),
        tree_record(b"x.txt") * 2,
        tree_record(b"a") + tree_record(b"a-other") + tree_record(b"a/b"),
    ],
)
def test_malformed_listing_aborts_even_after_valid_entry(data):
    revision = CommitRef(repo_id="demo", commit="1" * 40)
    with pytest.raises(snapshot.SnapshotIntegrityError) as caught:
        snapshot._parse_listing(
            bytearray(tree_record(b"valid.py") + data),
            revision,
            snapshot.DiscoveryPolicy(),
        )
    assert caught.value.reason_code == "malformed_tree_listing"
    assert isinstance(caught.value, ValueError)
    assert not isinstance(caught.value, snapshot.UnsupportedSourceError)


def test_parser_preserves_or_skips_paths_without_normalizing():
    revision = CommitRef(repo_id="demo", commit="1" * 40)
    records = [
        tree_record(name)
        for name in (
            b"Vendor/keep.py",
            b"src/vendor/skip.py",
            b"a\\b.py",
            b"C:bad.py",
            b"a.Py",
            b"Z.py",
        )
    ]
    policy = snapshot.DiscoveryPolicy()

    def parse(parts):
        return snapshot._parse_listing(bytearray(b"".join(parts)), revision, policy)

    result = parse(records)
    assert parse(reversed(records)) == result
    assert [e.path for e in result.entries] == ["Vendor/keep.py", "Z.py"]
    assert [(e.path_bytes, e.reason) for e in result.skipped] == [
        (b"C:bad.py", "unsupported_path"),
        (b"a.Py", "extension"),
        (b"a\\b.py", "unsupported_path"),
        (b"src/vendor/skip.py", "excluded_directory"),
    ]


@pytest.mark.parametrize(
    "settings",
    [
        {"max_entries": True},
        {"max_entries": 0},
        {"max_output_bytes": -1},
        {"excluded_directories": "vendor"},
        {"excluded_directories": frozenset({"a/b"})},
        {"excluded_directories": frozenset({".."})},
    ],
)
def test_invalid_discovery_policy(settings):
    with pytest.raises((TypeError, ValueError)):
        snapshot.DiscoveryPolicy(**settings)


def test_discovery_requires_policy(tmp_path):
    revision = CommitRef(repo_id="demo", commit="1" * 40)
    with pytest.raises(TypeError, match="DiscoveryPolicy"):
        snapshot.discover_python_entries(tmp_path, revision, {}, allowed_root=tmp_path)


def test_effective_byte_and_entry_limits(checkout, git):
    root, base = checkout
    # This listing consists entirely of policy skips. They still consume budgets.
    one = len(tree_record(b"sample.txt"))
    assert discover(root, base, max_output_bytes=one, max_entries=1).skipped
    with pytest.raises(snapshot.IngestionError, match="byte limit") as caught:
        discover(root, base, max_output_bytes=one - 1)
    assert caught.value.reason_code == "discovery_byte_limit"
    assert not isinstance(caught.value, snapshot.UnsupportedSourceError)
    (root / "more.txt").touch()
    git(root, "add", "--", "more.txt")
    git(root, "commit", "-m", "two entries")
    revision = CommitRef(repo_id=base.repo_id, commit=git(root, "rev-parse", "HEAD"))
    with pytest.raises(snapshot.IngestionError, match="entry limit") as caught:
        discover(root, revision, max_entries=1)
    assert caught.value.reason_code == "discovery_entry_limit"
    assert not isinstance(caught.value, snapshot.UnsupportedSourceError)


def test_reader_stops_at_first_excess_byte():
    stream = BytesIO(b"x" * 100_000)
    with pytest.raises(ValueError, match="byte limit"):
        snapshot._read_listing(
            stream, snapshot.DiscoveryPolicy(max_output_bytes=70_000)
        )
    assert stream.tell() == 70_001


@pytest.mark.parametrize("failure", ["launch", "exit", "blocked_read", "exit_timeout"])
def test_tree_command_failures_are_bounded(tmp_path, monkeypatch, failure):
    revision = CommitRef(repo_id="demo", commit="1" * 40)
    end_read = Event()
    with patch.object(subprocess, "Popen") as launch:
        process = launch.return_value.__enter__.return_value
        process.stdout = BytesIO(tree_record(b"a.py"))
        process.wait.return_value = 1
        process.poll.return_value = None
        if failure == "launch":
            launch.side_effect = OSError("private")
        elif failure == "blocked_read":
            monkeypatch.setattr(snapshot, "_TIMEOUT_SECONDS", 0.1)
            process.stdout = launch.return_value.stdout

            def stalled_read(size):
                assert end_read.wait(3)
                return b""

            process.stdout.read1.side_effect = stalled_read
            process.kill.side_effect = end_read.set
        elif failure == "exit_timeout":
            process.wait.side_effect = subprocess.TimeoutExpired("private", 10)
        with pytest.raises(
            ValueError, match="timed out|Unable to run|exit 1"
        ) as caught:
            snapshot._tree_output(tmp_path, revision, snapshot.DiscoveryPolicy())
        assert "private" not in str(caught.value)
        if failure in ("blocked_read", "exit_timeout"):
            process.kill.assert_called_once()
        args, kwargs = launch.call_args
        assert args[0] == [
            str(snapshot._GIT),
            "--no-replace-objects",
            "--no-lazy-fetch",
            "ls-tree",
            "-r",
            "-z",
            "--full-tree",
            revision.commit,
        ]
        assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
        assert kwargs["stderr"] == subprocess.DEVNULL


@pytest.fixture
def pin_blob(checkout, git):
    root, base = checkout

    def pin(raw, name="source.py", mode="100644", oid=None):
        if oid is None:
            oid = git(root, "hash-object", "-w", "--stdin", data=raw)
        tree = git(
            root,
            "mktree",
            "-z",
            "--missing",
            data=tree_record(name.encode(), f"{mode} blob".encode(), oid.encode()),
        )
        revision = CommitRef(
            repo_id=base.repo_id, commit=git(root, "commit-tree", tree, "-m", "source")
        )
        return root, revision, snapshot.PythonEntry(name, mode, oid)

    return pin


def read_blob(root, revision, entry, **settings):
    return snapshot.read_python_blob(
        root, revision, entry, snapshot.BlobLimits(**settings), allowed_root=root
    )


@pytest.mark.parametrize(
    ("raw", "encoding", "text", "lines"),
    [
        (b"", "utf-8", "", 0),
        (b"\n", "utf-8", "\n", 1),
        (b"one\n\n", "utf-8", "one\n\n", 2),
        (b"a\r\nb\nc\rd", "utf-8", "a\r\nb\nc\rd", 4),
        (
            b"\xef\xbb\xbf# coding: utf-8\n# \xce\x94\n",
            "utf-8-sig",
            "# coding: utf-8\n# Δ\n",
            2,
        ),
        (b"# coding: US-ASCII\npass", "ascii", "# coding: US-ASCII\npass", 2),
        (
            b"#!/usr/bin/python\r# coding: latin-1\r# caf\xe9\r",
            "iso8859-1",
            "#!/usr/bin/python\r# coding: latin-1\r# café\r",
            3,
        ),
        (
            "# left\u2028right\vstill one line".encode(),
            "utf-8",
            "# left\u2028right\vstill one line",
            1,
        ),
    ],
)
def test_read_blob_matches_shared_span_semantics(pin_blob, raw, encoding, text, lines):
    root, revision, entry = pin_blob(raw, mode="100755")
    result = read_blob(root, revision, entry, max_bytes=len(raw))
    assert result == snapshot.DecodedBlob(
        revision, entry, encoding, len(raw), text, lines
    )
    source = SourceFile(
        file_id=revision.file_id_for(entry.path),
        revision=revision,
        path=entry.path,
        line_count=lines,
    )
    if lines:
        location = SourceLocation(file_id=source.file_id, start_line=1, end_line=lines)
        assert (
            read_source_span(
                location,
                revision,
                files={source.file_id: source},
                source_texts={source.file_id: result.text},
            )
            == text
        )


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"# \0\n", "binary NUL"),
        (b"\xff\n", "encoding declaration or header"),
        (b"# coding: unknown_fixture_codec\n", "encoding declaration or header"),
        (b"\xef\xbb\xbf# coding: latin-1\n", "encoding declaration or header"),
        (b"# coding: cp1252\n# \x80\n", "Unsupported"),
        (b"# coding: ASCII\npass\n#\xff", "invalid for"),
        (b"# ok\n# ok\n#\xc3", "invalid for"),
    ],
)
def test_reject_unreadable_source(pin_blob, raw, message):
    with pytest.raises(ValueError, match=message):
        read_blob(*pin_blob(raw))


def test_size_limit_rejects_before_reading_contents(pin_blob):
    root, rev, entry = pin_blob(b"12345")
    with patch.object(
        snapshot, "_bounded_git_output", wraps=snapshot._bounded_git_output
    ) as run:
        with pytest.raises(ValueError, match="exceeds byte limit"):
            read_blob(root, rev, entry, max_bytes=4)
        assert all(call.args[-1] != "cat-file" for call in run.call_args_list)


def test_missing_source_blob_is_local_error(pin_blob):
    with pytest.raises(ValueError, match="unavailable locally"):
        read_blob(*pin_blob(None, oid="d" * 40))


def test_replacement_cannot_change_guard_citation(pin_blob, git):
    raw = b"def run():\r\n    if ready:\n        if approved:\r            send()"
    root, rev, entry = pin_blob(raw)
    replacement = git(root, "hash-object", "-w", "--stdin", data=b"pass\n")
    git(root, "update-ref", f"refs/replace/{entry.blob_id}", replacement)
    result = read_blob(root, rev, entry)
    file = SourceFile(
        file_id=rev.file_id_for(entry.path),
        revision=rev,
        path=entry.path,
        line_count=result.line_count,
    )
    location = SourceLocation(file_id=file.file_id, start_line=2, end_line=4)
    assert read_source_span(
        location,
        rev,
        files={file.file_id: file},
        source_texts={file.file_id: result.text},
    ) == ("    if ready:\n        if approved:\r            send()")


def test_raw_blob_transfer_stops_at_size_plus_one():
    stream = BytesIO(b"raw\n\0" * 40_000)
    with pytest.raises(ValueError, match="Git output exceeds byte limit"):
        snapshot._read_limited(stream, 70_000)
    assert stream.tell() == 70_001


@pytest.mark.parametrize("field", ["path", "mode", "blob_id"])
def test_substituted_tree_entry_rejected_even_with_real_object(pin_blob, field):
    root, rev, entry = pin_blob(b"pass\n")
    _, other_rev, other = pin_blob(b"# other\n")
    fake = snapshot.PythonEntry(
        "absent.py" if field == "path" else entry.path,
        "100755" if field == "mode" else entry.mode,
        other.blob_id if field == "blob_id" else entry.blob_id,
    )
    with patch.object(snapshot, "_blob_size") as metadata:
        with pytest.raises(ValueError, match="pinned Git tree"):
            read_blob(root, rev, fake)
        with pytest.raises(ValueError, match="pinned Git tree"):
            read_blob(root, other_rev, entry)
        metadata.assert_not_called()


def test_symlink_cannot_be_read_as_regular_blob(pin_blob):
    root, rev, link = pin_blob(b"target.py", mode="120000")
    fake = snapshot.PythonEntry(link.path, "100644", link.blob_id)
    with pytest.raises(ValueError, match="pinned Git tree"):
        read_blob(root, rev, fake)


def test_sha256_nested_historical_source_despite_checkout_edits(create_checkout, git):
    root, _ = create_checkout(object_format="sha256")
    folder = root / "src"
    folder.mkdir()
    path = folder / "a b.py"
    path.write_bytes(b"raise AssertionError('fixture text only')\n")
    git(root, "add", "--", "src/a b.py")
    git(root, "commit", "-m", "pin")
    rev = CommitRef(repo_id="synthetic/demo", commit=git(root, "rev-parse", "HEAD"))
    (entry,) = discover(root, rev).entries
    path.write_bytes(b"# staged instead")
    git(root, "add", "--", "src/a b.py")
    path.write_bytes(b"# uncommitted")
    result = read_blob(root, rev, entry)
    assert result.entry.path == "src/a b.py"
    assert result.text == "raise AssertionError('fixture text only')\n"


@pytest.mark.parametrize(
    "name", ["-leading.py", "a\tb\nc.py", "Café[1].py", ":(glob)*.py"]
)
def test_path_lookup_is_literal_and_byte_exact(pin_blob, name):
    root, rev, entry = pin_blob(b"pass", name=name)
    assert read_blob(root, rev, entry).text == "pass"


def test_read_requires_verified_root_and_commit(pin_blob, tmp_path):
    root, rev, entry = pin_blob(b"pass")
    with patch.object(snapshot, "_verify_tree_entry") as lookup:
        with pytest.raises(ValueError, match="not authorized"):
            snapshot.read_python_blob(
                root, rev, entry, snapshot.BlobLimits(), allowed_root=tmp_path
            )
        missing = CommitRef(repo_id=rev.repo_id, commit="1" * 40)
        with pytest.raises(ValueError, match="unavailable locally"):
            read_blob(root, missing, entry)
        lookup.assert_not_called()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("bad", "PythonEntry"),
        (snapshot.PythonEntry("a.txt", "100644", "a" * 40), "Python path"),
        (snapshot.PythonEntry("../a.py", "100644", "a" * 40), "component"),
        (snapshot.PythonEntry("a.py", "160000", "a" * 40), "regular"),
        (snapshot.PythonEntry("a.py", "100644", "HEAD"), "blob ID"),
        (snapshot.PythonEntry("\ud800.py", "100644", "a" * 40), "UTF-8"),
    ],
)
def test_invalid_blob_entry_never_reaches_git(tmp_path, entry, message):
    with patch.object(snapshot, "_bounded_git_output") as command:
        with pytest.raises((ValueError, TypeError), match=message):
            snapshot._verify_tree_entry(
                tmp_path, CommitRef(repo_id="demo", commit="1" * 40), entry
            )
        command.assert_not_called()


def test_invalid_blob_limits(tmp_path):
    for bad in (True, -1, 2.0):
        with pytest.raises(ValueError, match="nonnegative integer"):
            snapshot.BlobLimits(max_bytes=bad)
    with pytest.raises(TypeError, match="BlobLimits"):
        snapshot.read_python_blob(tmp_path, None, None, {}, allowed_root=tmp_path)


@pytest.mark.parametrize("info", [b"tree 0", b"blob -1", b"blob 123 garbage"])
def test_invalid_git_blob_metadata(tmp_path, info):
    entry = snapshot.PythonEntry("a.py", "100644", "a" * 40)
    with (
        patch.object(
            snapshot, "_git", return_value=entry.blob_id.encode() + b" " + info
        ),
        pytest.raises(ValueError, match="inconsistent source blob metadata"),
    ):
        snapshot._blob_size(tmp_path, entry)


@pytest.mark.parametrize(
    ("substitute", "message"), [(b"", "length differs"), (b"n", "pinned blob ID")]
)
def test_corrupt_blob_output_rejected(pin_blob, substitute, message):
    root, rev, entry = pin_blob(b"x")
    original = snapshot._bounded_git_output

    def answer(root, arguments, read, operation):
        if operation == "cat-file":
            return bytearray(substitute)
        return original(root, arguments, read, operation)

    with (
        patch.object(snapshot, "_bounded_git_output", side_effect=answer),
        pytest.raises(ValueError, match=message),
    ):
        read_blob(root, rev, entry)


@pytest.mark.parametrize(
    ("raw", "limit", "reason"),
    [
        (b"# private-marker\0", 100, "binary_content"),
        (b"# coding: cp1252\n# private-marker", 100, "unsupported_codec"),
        (b"# coding: private-marker\n", 100, "invalid_encoding"),
        (b"# coding: ascii\n# private-marker\xff", 100, "invalid_encoding"),
        (b"private-marker", 1, "blob_too_large"),
    ],
)
def test_policy_rejection_contract(pin_blob, raw, limit, reason):
    with pytest.raises(snapshot.UnsupportedSourceError) as caught:
        read_blob(*pin_blob(raw), max_bytes=limit)
    assert isinstance(caught.value, (ValueError,))
    assert isinstance(caught.value, snapshot.IngestionError)
    assert caught.value.reason_code == reason
    assert "private-marker" not in str(caught.value)


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("missing", "missing_object"),
        ("path", "entry_mismatch"),
        ("short", "size_mismatch"),
        ("digest", "digest_mismatch"),
    ],
)
def test_integrity_contract(pin_blob, case, code):
    root, rev, entry = pin_blob(b"x", oid="d" * 40 if case == "missing" else None)
    if case == "path":
        entry = snapshot.PythonEntry("other.py", entry.mode, entry.blob_id)
    original = snapshot._bounded_git_output

    def output(root, arguments, read, operation):
        if operation == "cat-file" and case in ("short", "digest"):
            # Same-length NUL would be a content rejection if decoding ran first.
            return bytearray(b"\0" if case == "digest" else b"")
        return original(root, arguments, read, operation)

    with (
        patch.object(snapshot, "_bounded_git_output", side_effect=output),
        pytest.raises(snapshot.SnapshotIntegrityError) as caught,
    ):
        read_blob(root, rev, entry)
    assert isinstance(caught.value, ValueError)
    assert not isinstance(caught.value, snapshot.UnsupportedSourceError)
    assert caught.value.reason_code == code


def test_authorization_and_git_timeout_are_non_skippable(pin_blob, tmp_path):
    root, rev, entry = pin_blob(b"pass")
    with pytest.raises(snapshot.IngestionError) as denied:
        snapshot.read_python_blob(
            root, rev, entry, snapshot.BlobLimits(), allowed_root=tmp_path
        )
    assert type(denied.value) is snapshot.IngestionError
    assert denied.value.reason_code == "unauthorized_root"
    with (
        patch.object(
            subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired("private-marker", 10),
        ),
        pytest.raises(snapshot.IngestionError) as timeout,
    ):
        read_blob(root, rev, entry)
    assert type(timeout.value) is snapshot.IngestionError
    assert timeout.value.reason_code == "git_timeout"
    assert "private-marker" not in str(timeout.value)


def test_invalid_limits_and_unexpected_failures_are_non_skippable():
    with pytest.raises(snapshot.IngestionError) as invalid:
        snapshot.BlobLimits(max_bytes=-1)
    assert type(invalid.value) is snapshot.IngestionError
    assert invalid.value.reason_code == "invalid_limit"
    with (
        patch.object(
            snapshot.tokenize, "detect_encoding", side_effect=RuntimeError("unexpected")
        ),
        pytest.raises(RuntimeError, match="unexpected"),
    ):
        snapshot._decode_source(bytearray(b"pass"))


@pytest.fixture
def decoded():
    return snapshot.DecodedBlob(
        CommitRef(repo_id="demo", commit="1" * 40),
        snapshot.PythonEntry("src/Café/Δ.py", "100644", "a" * 40),
        "utf-8",
        6,
        "a\r\nb\rc",
        3,
    )


def test_insert_replay_and_pinned_span(pin_blob):
    blob = read_blob(*pin_blob("α\r\nβ\nγ\rδ".encode(), name="Café.py"))
    files, texts = {}, {}
    source = snapshot.add_source_file(files, texts, blob)
    assert snapshot.add_source_file(files, texts, blob) is source
    assert source.path == "Café.py"
    assert files == {blob.revision.file_id_for("Café.py"): source}
    assert texts == {source.file_id: blob.text}
    location = SourceLocation(file_id=source.file_id, start_line=2, end_line=3)
    assert (
        read_source_span(location, blob.revision, files=files, source_texts=texts)
        == "β\nγ\r"
    )


def test_multiple_versioned_files_include_empty_source(decoded):
    files, texts = {}, {}
    empty = replace(decoded, byte_count=0, text="", line_count=0)
    first = snapshot.add_source_file(files, texts, empty)
    assert snapshot.add_source_file(files, texts, empty) is first
    second = snapshot.add_source_file(
        files,
        texts,
        replace(decoded, revision=CommitRef(repo_id="demo", commit="2" * 40)),
    )
    third = snapshot.add_source_file(
        files,
        texts,
        replace(decoded, entry=replace(decoded.entry, path="src/example.py")),
    )
    assert (
        {first.file_id, second.file_id, third.file_id} == files.keys() == texts.keys()
    )
    assert len(files) == 3
    assert texts[first.file_id] == "" and first.line_count == 0


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("path", "invalid_decoded_blob"),
        ("revision", "invalid_decoded_blob"),
        ("entry", "invalid_decoded_blob"),
        ("text_type", "invalid_decoded_blob"),
        ("bool_count", "invalid_decoded_blob"),
        ("count", "line_count_mismatch"),
    ],
)
def test_invalid_decoded_input_preserves_maps(decoded, change, code):
    files, texts = {}, {}
    original = snapshot.add_source_file(files, texts, decoded)
    bad = {
        "path": replace(decoded, entry=replace(decoded.entry, path="../a.py")),
        "revision": replace(
            decoded, revision=decoded.revision.model_copy(update={"commit": "HEAD"})
        ),
        "entry": replace(decoded, entry=None),
        "text_type": replace(decoded, text=b"bad"),
        "bool_count": replace(decoded, line_count=True),
        "count": replace(decoded, line_count=4),
    }[change]
    with pytest.raises(snapshot.IngestionError) as caught:
        snapshot.add_source_file(files, texts, bad)
    assert caught.value.reason_code == code
    assert files == {original.file_id: original}
    assert texts == {original.file_id: decoded.text}


@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("missing_file", "inconsistent_source_maps"),
        ("missing_text", "inconsistent_source_maps"),
        ("wrong_id", "metadata_conflict"),
        ("metadata", "metadata_conflict"),
        ("text", "text_conflict"),
    ],
)
def test_source_map_conflicts_preserve_both_maps(decoded, issue, code):
    files, texts = {}, {}
    source = snapshot.add_source_file(files, texts, decoded)
    key = source.file_id
    if issue == "missing_file":
        del files[key]
    elif issue == "missing_text":
        del texts[key]
    elif issue == "wrong_id":
        files[key] = source.model_copy(update={"file_id": "f" * 32})
    elif issue == "metadata":
        files[key] = source.model_copy(update={"line_count": 2})
    else:
        texts[key] = "x\r\ny\rz"
    before = files.copy(), texts.copy()
    with pytest.raises(snapshot.SnapshotIntegrityError) as caught:
        snapshot.add_source_file(files, texts, decoded)
    assert caught.value.reason_code == code
    assert not isinstance(caught.value, snapshot.UnsupportedSourceError)
    assert (files, texts) == before


@pytest.mark.parametrize("different", ["repository", "commit", "path"])
def test_file_id_collision_preserves_first_identity(decoded, different):
    files, texts = {}, {}
    source = snapshot.add_source_file(files, texts, decoded)
    other = {
        "repository": replace(
            decoded, revision=CommitRef(repo_id="other", commit=decoded.revision.commit)
        ),
        "commit": replace(decoded, revision=CommitRef(repo_id="demo", commit="2" * 40)),
        "path": replace(decoded, entry=replace(decoded.entry, path="src/other.py")),
    }[different]
    with (
        patch.object(CommitRef, "file_id_for", return_value=source.file_id),
        pytest.raises(snapshot.SnapshotIntegrityError) as caught,
    ):
        snapshot.add_source_file(files, texts, other)
    assert caught.value.reason_code == "file_id_collision"
    assert files[source.file_id] is source
    assert texts == {source.file_id: decoded.text}


def test_source_maps_require_distinct_dicts_and_decoded_blob(decoded):
    shared = {}
    with pytest.raises(snapshot.IngestionError, match="distinct"):
        snapshot.add_source_file(shared, shared, decoded)
    with pytest.raises(TypeError, match="dictionaries"):
        snapshot.add_source_file([], shared, decoded)
    with pytest.raises(TypeError, match="DecodedBlob"):
        snapshot.add_source_file({}, shared, None)
    assert shared == {}


@pytest.fixture
def pin_files(checkout, git):
    root, base = checkout

    def pin(contents):
        records = []
        for name, raw in contents.items():
            oid = git(root, "hash-object", "-w", "--stdin", data=raw)
            records.append(tree_record(name.encode(), oid=oid.encode()))
        tree = git(root, "mktree", "-z", data=b"".join(records))
        commit = git(root, "commit-tree", tree, "-m", "ingest")
        return root, CommitRef(repo_id=base.repo_id, commit=commit)

    return pin


def ingest(root, rev, **settings):
    return snapshot.ingest_snapshot(
        root, rev, snapshot.IngestionPolicy(**settings), allowed_root=root
    )


@pytest.fixture
def guarded_history(pin_files, git):
    raw = b"def run():\r\n    if ready:\n        if approved:\r            send()"
    root, rev = pin_files({"z.py": b"", "README": b"ignored", "billing.py": raw})
    # Advance the checked-out branch from the pinned tree in the synthetic repo.
    git(root, "update-ref", "refs/heads/main", rev.commit)
    (root / "billing.py").write_bytes(b"pass\n")
    git(root, "add", "--", "billing.py")
    git(root, "commit", "-m", "change")
    (root / "billing.py").write_bytes(b"# staged")
    git(root, "add", "--", "billing.py")
    (root / "billing.py").write_bytes(b"# dirty")
    (root / "extra.py").touch()
    return root, rev, raw


def test_ingest_historical_guarded_files(guarded_history):
    root, rev, raw = guarded_history
    result = ingest(root, rev, max_source_bytes=len(raw), max_eligible_files=2)
    assert ingest(root, rev) == result
    assert result.revision == rev
    assert result.files.keys() == result.source_texts.keys()
    assert [f.path for f in result.files.values()] == ["billing.py", "z.py"]
    assert all(f.revision == rev for f in result.files.values())
    assert result.source_texts[rev.file_id_for("z.py")] == ""
    assert result.stats == snapshot.IngestionStats(2, 2, 1, 0, len(raw))
    assert result.discovery_skips == (snapshot.SkippedEntry(b"README", "extension"),)
    span = SourceLocation(
        file_id=rev.file_id_for("billing.py"), start_line=2, end_line=4
    )
    assert read_source_span(
        span, rev, files=result.files, source_texts=result.source_texts
    ) == ("    if ready:\n        if approved:\r            send()")
    with pytest.raises(TypeError):
        result.source_texts[span.file_id] = "changed"


def test_historical_ingestion_validates_guarded_evidence(guarded_history, git):
    root, rev, _ = guarded_history
    result = ingest(root, rev)
    location = SourceLocation(
        file_id=rev.file_id_for("billing.py"), start_line=2, end_line=4
    )
    evidence = SourceEvidence(evidence_id=evidence_id_for(location), location=location)
    maps = {"files": result.files, "source_texts": result.source_texts}
    validate_evidence(evidence, result.revision, **maps)
    assert read_source_span(evidence.location, result.revision, **maps) == (
        "    if ready:\n        if approved:\r            send()"
    )
    later = CommitRef(repo_id=rev.repo_id, commit=git(root, "rev-parse", "HEAD"))
    with pytest.raises(ValueError, match="different repository snapshot"):
        validate_evidence(evidence, later, **maps)


def test_content_skips_preserve_categories_and_raw_byte_counts(pin_files):
    good = b"\xef\xbb\xbfpass\n"
    root, rev = pin_files(
        {
            "a.py": good,
            "b.py": b"# coding: cp1252\n",
            "c.py": b"x" * 40,
            "notes.txt": b"",
        }
    )
    limits = snapshot.BlobLimits(20)
    with pytest.raises(snapshot.UnsupportedSourceError) as caught:
        ingest(root, rev, blob_limits=limits)
    assert caught.value.reason_code == "unsupported_codec"
    result = ingest(root, rev, blob_limits=limits, skip_unsupported=True)
    assert [(s.entry.path, s.reason_code) for s in result.content_skips] == [
        ("b.py", "unsupported_codec"),
        ("c.py", "blob_too_large"),
    ]
    assert result.discovery_skips == (snapshot.SkippedEntry(b"notes.txt", "extension"),)
    assert result.stats == snapshot.IngestionStats(3, 1, 1, 2, len(good))
    assert result.source_texts[rev.file_id_for("a.py")] == "pass\n"


@pytest.mark.parametrize("contents", [{}, {"notes.txt": b""}])
def test_empty_ingestion_at_zero_budgets(pin_files, contents):
    root, rev = pin_files(contents)
    result = ingest(root, rev, max_source_bytes=0, max_eligible_files=0)
    assert result.files == result.source_texts == {}
    assert result.stats == snapshot.IngestionStats(0, 0, len(contents), 0, 0)


def test_file_budget_applies_before_content_policy(pin_files):
    root, rev = pin_files({"a.py": b"\0", "b.py": b""})
    with patch.object(snapshot, "read_python_blob") as read:
        with pytest.raises(snapshot.IngestionError) as caught:
            ingest(root, rev, max_eligible_files=1, skip_unsupported=True)
        read.assert_not_called()
    assert caught.value.reason_code == "collection_file_limit"


@pytest.mark.parametrize("second", [b"def", b"\xff\xff\xff"])
def test_collection_byte_overflow_fatal_before_second_transfer(pin_files, second):
    root, rev = pin_files({"a.py": b"abc", "b.py": second})
    with patch.object(
        snapshot, "_bounded_git_output", wraps=snapshot._bounded_git_output
    ) as run:
        with pytest.raises(snapshot.IngestionError) as caught:
            ingest(root, rev, max_source_bytes=5, skip_unsupported=True)
        assert sum(call.args[-1] == "cat-file" for call in run.call_args_list) == 1
    assert caught.value.reason_code == "collection_byte_limit"
    assert not isinstance(caught.value, snapshot.UnsupportedSourceError)


@pytest.mark.parametrize(
    "failure",
    [
        snapshot.SnapshotIntegrityError("missing_object", "absent"),
        snapshot.IngestionError("git_timeout", "timeout"),
        RuntimeError("unexpected"),
    ],
)
def test_pipeline_propagates_fatal_errors_after_first_insert(pin_files, failure):
    root, rev = pin_files({"a.py": b"a", "b.py": b"b"})
    original = snapshot.read_python_blob

    def read(root, revision, entry, limits, **kwargs):
        if entry.path == "b.py":
            raise failure
        return original(root, revision, entry, limits, **kwargs)

    with (
        patch.object(snapshot, "read_python_blob", side_effect=read),
        pytest.raises(type(failure)) as caught,
    ):
        ingest(root, rev, skip_unsupported=True)
    assert caught.value is failure
    assert ingest(root, rev).stats.accepted_files == 2


def test_pipeline_checks_authorization_and_received_blob(pin_blob, tmp_path):
    root, rev, entry = pin_blob(b"pass")
    with pytest.raises(snapshot.IngestionError) as denied:
        snapshot.ingest_snapshot(
            root, rev, snapshot.IngestionPolicy(), allowed_root=tmp_path
        )
    assert denied.value.reason_code == "unauthorized_root"
    blob = read_blob(root, rev, entry)
    with (
        patch.object(
            snapshot,
            "read_python_blob",
            return_value=replace(
                blob, revision=CommitRef(repo_id="other", commit=rev.commit)
            ),
        ),
        pytest.raises(snapshot.SnapshotIntegrityError) as mismatch,
    ):
        ingest(root, rev, skip_unsupported=True)
    assert mismatch.value.reason_code == "entry_mismatch"


@pytest.mark.parametrize(
    "settings",
    [
        {"discovery": None},
        {"blob_limits": None},
        {"skip_unsupported": 1},
        {"max_eligible_files": True},
        {"max_source_bytes": -1},
    ],
)
def test_invalid_ingestion_policy(settings):
    with pytest.raises((TypeError, snapshot.IngestionError)):
        snapshot.IngestionPolicy(**settings)


def test_pipeline_argument_checks(tmp_path):
    with pytest.raises(TypeError, match="IngestionPolicy"):
        snapshot.ingest_snapshot(tmp_path, None, None, allowed_root=tmp_path)
    with pytest.raises(snapshot.IngestionError, match="remaining byte allowance"):
        snapshot.read_python_blob(
            tmp_path,
            None,
            None,
            snapshot.BlobLimits(),
            allowed_root=tmp_path,
            remaining_source_bytes=-1,
        )
