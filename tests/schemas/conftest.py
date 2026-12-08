"""A synthetic, four-line snapshot shared by the retrieval and citation tests."""

import pytest

from src.schemas.repository import CommitRef, SourceFile, SourceLocation


@pytest.fixture
def source_file():
    revision = CommitRef(repo_id="demo/payments", commit="1" * 40)
    path = "billing.py"
    return SourceFile(
        file_id=revision.file_id_for(path), revision=revision, path=path, line_count=4
    )


@pytest.fixture
def source_data(source_file):
    return {
        "files": {source_file.file_id: source_file},
        "source_texts": {
            source_file.file_id: "def charge(ready):\r\n\tif ready:\n\t\tsend()  \r# EOF"
        },
    }


@pytest.fixture
def full_span(source_file):
    return SourceLocation(file_id=source_file.file_id, start_line=1, end_line=4)
