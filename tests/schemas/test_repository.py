import pytest
from pydantic import ValidationError

from src.schemas.repository import (
    CommitRef,
    SourceFile,
    SourceLocation,
    make_source_id,
    validate_location,
)


@pytest.fixture
def revision():
    return CommitRef(repo_id="demo/payments", commit="1" * 40)


def build_file(revision, path="src/billing.py", line_count=3):
    return SourceFile(
        file_id=revision.file_id_for(path),
        revision=revision,
        path=path,
        line_count=line_count,
    )


@pytest.mark.parametrize("commit", ["a0" * 20, "fb" * 32])
def test_full_commit_ids(commit):
    assert CommitRef(repo_id="demo", commit=commit).commit == commit


@pytest.mark.parametrize(
    "commit",
    ["develop", "8975886", "a" * 41, "f" * 63, "g" * 40, "A" * 64, "a" * 40 + "\n"],
)
def test_invalid_commit(commit):
    with pytest.raises(ValidationError, match="commit"):
        CommitRef(repo_id="demo", commit=commit)


@pytest.mark.parametrize("repo_id", ["", " \t\n", "\u2003"])
def test_blank_repository_id(repo_id):
    with pytest.raises(ValidationError, match="repo_id"):
        CommitRef(repo_id=repo_id, commit="1" * 40)


@pytest.mark.parametrize(
    "path", ["README", ".github/workflows/ci.yml", "src/Café/Δ.py"]
)
def test_preserves_valid_path(revision, path):
    assert build_file(revision, path).path == path


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/src/a.py",
        "//server/share",
        "src//a.py",
        "src/",
        ".",
        "./a",
        "src/./a",
        "..",
        "src/../a",
        "C:/src/a",
        "c:a.py",
        r"C:\src\a",
        r"src\a",
        r"\\server\share",
        "bad\x00name",
    ],
)
def test_invalid_path(revision, path):
    with pytest.raises(ValidationError) as error:
        build_file(revision, path)
    assert error.value.errors()[0]["loc"] == ("path",)


def test_fixed_unicode_identity_vector(revision):
    # Independently hashed the literal compact UTF-8 JSON array with .NET SHA256.
    path = "src/Café/Δ.py"
    expected = "b918bbb5ecfb5362948a5ed1e721bcdc"
    assert make_source_id("file", "demo/payments", "1" * 40, path) == expected
    assert build_file(revision, path).file_id == expected
    assert build_file(revision, path, line_count=0).file_id == expected


def test_identity_distinguishes_repository_commit_and_path(revision):
    path = "src/Café/Δ.py"
    other_repo = CommitRef(repo_id="other", commit=revision.commit)
    other_commit = CommitRef(repo_id=revision.repo_id, commit="2" * 40)
    identities = [
        build_file(revision, path).file_id,
        build_file(other_repo, path).file_id,
        build_file(other_commit, path).file_id,
        build_file(revision, path.lower()).file_id,
        build_file(revision, "src/Cafe\u0301/Δ.py").file_id,
    ]
    assert len(set(identities)) == len(identities)


def test_inconsistent_id_on_input(revision):
    data = build_file(revision).model_dump()
    data["path"] = "other.py"
    with pytest.raises(ValidationError, match="file_id does not match"):
        SourceFile.model_validate(data)


@pytest.mark.parametrize("file_id", ["", "a" * 31, "f" * 33, "A" * 32, "z" * 32])
def test_invalid_source_id(revision, file_id):
    with pytest.raises(ValidationError) as error:
        SourceFile(file_id=file_id, revision=revision, path="a", line_count=0)
    assert error.value.errors()[0]["loc"] == ("file_id",)
    with pytest.raises(ValidationError, match="file_id"):
        SourceLocation(file_id=file_id, start_line=1, end_line=1)


@pytest.mark.parametrize("count", [0, 3])
def test_line_count(revision, count):
    assert build_file(revision, line_count=count).line_count == count


@pytest.mark.parametrize("count", [-1, True, False, "1", 1.0])
def test_invalid_line_count(revision, count):
    with pytest.raises(ValidationError, match="line_count"):
        build_file(revision, line_count=count)


@pytest.mark.parametrize(("start", "end"), [(1, 1), (3, 3), (1, 3)])
def test_inclusive_locations(revision, start, end):
    source_file = build_file(revision)
    location = SourceLocation(
        file_id=source_file.file_id, start_line=start, end_line=end
    )
    validate_location(location, source_file)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (2, 1),
        (-1, 1),
        (1, -1),
        (0, 1),
        (1, 0),
        (True, 1),
        (1, True),
        ("1", 1),
        (1, 1.0),
    ],
)
def test_invalid_local_range(revision, start, end):
    with pytest.raises(ValidationError):
        SourceLocation(
            file_id=revision.file_id_for("a"), start_line=start, end_line=end
        )


@pytest.mark.parametrize(("count", "end"), [(3, 4), (0, 1)])
def test_location_beyond_file(revision, count, end):
    source_file = build_file(revision, line_count=count)
    location = SourceLocation(file_id=source_file.file_id, start_line=1, end_line=end)
    with pytest.raises(ValueError, match="line_count"):
        validate_location(location, source_file)


def test_location_for_another_file(revision):
    source_file = build_file(revision)
    location = SourceLocation(
        file_id=revision.file_id_for("other"), start_line=1, end_line=1
    )
    with pytest.raises(ValueError, match="different file_id"):
        validate_location(location, source_file)


def test_json_round_trip_and_unknown_fields(revision):
    source_file = build_file(revision, "src/Café/Δ.py")
    location = SourceLocation(file_id=source_file.file_id, start_line=1, end_line=2)
    for record in (revision, source_file, location):
        model = type(record)
        assert model.model_validate_json(record.model_dump_json()) == record
        with pytest.raises(ValidationError, match="extra_forbidden"):
            model.model_validate({**record.model_dump(), "unexpected": 1})
