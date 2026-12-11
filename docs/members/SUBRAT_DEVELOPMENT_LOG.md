# Subrat Das development log

Session `pjrag` · Knowledge Graph Engineer · `feature/knowledge-graph`

Subrat explicitly selected `docs/members/SUBRAT_DEVELOPMENT_LOG.md`. This takes precedence over the shorter `SUBRAT_DEV_LOG.md` proposed in the master prompt and team workflow. Shared project memory is maintained separately by the integration editor.

## 2026-12-08 · S1.0 · Read-only initialization

- **Prompt and scope.** “Subrat Individual Development — S1.0” requested a local audit, source-contract lesson, five-stage ingestion plan and a pause for approval. Delivered in chat.
- **Git observations.** The checkout at `D:\RAG_PROJECT\CodeVeridra` was clean. The branch and cached `origin/feature/knowledge-graph` both pointed to `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The configured origin matched the project URL.
- **Environment.** Project Python 3.11.9, uv 0.13.10 and Git 2.54.0.windows.1. Installed direct distributions were pydantic 2.14.4, pydantic-settings 2.16.4, python-dotenv 1.2.4, pytest 9.2.0, pytest-cov 7.1.0 and Ruff 0.17.6. Each assigned package contained one empty initializer.
- **Commands and reading.** Used `git branch --show-current`, `git rev-parse HEAD`, `git rev-parse --show-toplevel`, `git rev-parse --verify refs/remotes/origin/feature/knowledge-graph`, `git --no-optional-locks status --short --branch --untracked-files=all`, a local origin URL comparison, version queries, and PowerShell/rg reads of the instructions, memory, manifest, settings, schemas, tests and installed distribution metadata.
- **Environment issue.** Bare `python` was unavailable in the shell and the sandbox could not open the virtual environment's base interpreter. The version-only host invocation of `.venv\Scripts\python.exe -I -S -B --version` reported Python 3.11.9.
- **Learning.** File identity comes from the repository ID, full commit and exact tree path. A same-line-count substitution can pass span checks. The producer must bind the text to the correct blob. In the seven-line billing fixture, lines 2–4 show the enclosing guards. Execution in the last job remains unknown.
- **Baseline.** Project memory records 338 passing tests, 428/428 configuration and schema statements and passing Ruff checks. S1.0 read that record. It created no files and ran no tests.

## 2026-12-08 · S1.1 · Local Git snapshot verification

**Approval and starting state.** The “S1.1: Local Git Snapshot Verification” prompt authorized the verifier, temporary synthetic Git commits, scoped tests, offline verification and this log. Subrat later asked to continue the same step. The working tree was clean on the same branch and foundation commit at the start. The project interpreter and six installed direct distributions matched S1.0.

**Files created.** `src/ingestion/snapshot.py`, `tests/ingestion/test_snapshot.py`, and this log. The only public function added is `verify_snapshot(local_root, revision, *, allowed_root) -> CommitRef`.

### Theory and implementation decisions

| Function | Operation and reason |
| --- | --- |
| `_directory(path)` | Accept a string or Path, reject an empty string and Windows network/device paths, resolve an existing directory and report a short error for inaccessible paths. Strict resolution makes the filesystem identity comparable. |
| `_check_layout(root)` | Require an ordinary in-place Git directory. Check the metadata root, object directory and object-info directory for redirection. Reject common-directory and alternate-store markers. These layouts can share data with another authorization domain. |
| `_git(root, *arguments, data=b"")` | Run the fixed metadata command in the selected working directory using an absolute host Git executable. Pass positional arguments separately and send optional bytes on standard input. Discard stderr, collect the purpose-specific stdout and apply a ten-second per-command timeout. |
| `verify_snapshot(local_root, revision, *, allowed_root)` | Revalidate the two fields of the existing CommitRef, compare resolved directory identities, check the layout and confirm Git's reported top level. Ask for the unpeeled object ID and type. Return the supplied CommitRef only when both match. |

The trusted caller binds `revision.repo_id` to `allowed_root`. This root authorizes one directory. The program never derives a repository ID from a drive or folder name. A filesystem walk could observe uncommitted edits. A branch name could move between calls. A type-only query could accept a resolvable prefix in a SHA-256 repository. A query that peels tags could verify a different object. A single local `cat-file --batch-check=%(objectname) %(objecttype)` query reports both values explicitly.

The Git environment starts empty of inherited Git overrides. It disables system and global configuration, interactive prompting and Git transports, limits parent discovery, and sets the diagnostic locale. On Windows, it carries through the host's SystemRoot. Both Git commands use `--no-replace-objects` and `--no-lazy-fetch`. A missing object yields a local availability error. Child failure, timeout, unsupported input type and mismatched repository each have a distinct error path.

### Scope and security limits

This design assumes a trusted host Git installation at the configured absolute path, a locally mounted checkout, and stable, trusted Git administrative files, including repository-local configuration. Filesystem paths can change between checks. Checking selected layout markers does not audit every config include, object-store entry, mount or hard link. Operating-system isolation would be needed to process hostile administrative files or concurrent tampering. The tested platform is Windows. Other Git installation locations require a reviewed deployment change.

S1.1 verifies a local object's Git-reported ID and type at verification time. Tree and blob availability, reachability from a branch, object integrity audits, signatures and runtime execution require separate evidence. The verifier reads metadata only. The fixture writes a synthetic text file and makes commits only inside temporary test repositories.

### Worked examples and tests

- **Success.** The fixture creates `repo with spaces`, commits `sample.txt` and obtains the full commit with `git rev-parse HEAD`. Supplying that directory for both roots and that commit in `CommitRef` returns the original model. A separate test advances the branch and edits the file, then verifies the original commit again.
- **Rejection.** The fixture resolves `HEAD:sample.txt` to a full blob ID. A CommitRef accepts its spelling. The verifier reads the object's type and raises `ValueError("Requested Git object must have type commit")`. The same reasoning applies to a directory tree or an annotated tag.
- **Fixture mechanics.** The test module uses `os` and `subprocess` for isolated local Git calls, `Path` for path checks, `unittest.mock.patch` for controlled errors, `pytest` for fixtures, parameterization and exception assertions, and Pydantic's `ValidationError` to check the shared contract. It imports the ingestion module and the shared CommitRef. Windows CPython's `_winapi.CreateJunction` builds one temporary filesystem fixture.
- **Test helpers.** The `git` fixture returns `run(root, *args, data=b"")`, which runs Git inside the given temporary root with fixed author, committer, timestamps and disabled system/global configuration. The `create_checkout(git, tmp_path)` fixture returns `create(name, object_format)`, which initializes a named SHA-1 or SHA-256 repository and creates its first commit. The `checkout(create_checkout)` fixture supplies a fresh default checkout and revision to a test.
- **Boundary cases.** Tests distinguish wrong root, wrong directory type, missing path, empty authorization, linked metadata, alternate stores, root disagreement, non-commit types, full SHA-256 IDs, hash prefixes and missing objects. Other cases cover inherited Git settings, replacements, an invalid model copy, process startup, nonzero exit, timeout and inaccessible metadata. The failure tests inspect the child arguments, environment, timeout and diagnostic handling.

### Commands, errors and fixes

- Rechecked the Git root, status, branch, HEAD, interpreter, installed distributions and tool versions. Read `AGENTS.md`, the member prompt, repository schema and project-memory checkpoint. Two exploratory test paths were absent. `rg --files tests` located `tests/test_settings.py`; its fixture disables the real environment file.
- The sandbox could not open the base interpreter or acquire uv's cache lock. The approved host checks used the existing interpreter with offline/no-sync settings. Dependencies were already installed.
- Ran the focused suite during implementation. The first 24 cases passed. The object query was then narrowed to two fields, with added handling for malformed model copies and metadata access failures.
- A subsequent run passed 26 focused cases and 364 full-suite cases. Ruff reported TRY004 on the exception for an unsupported revision type and SIM117 on nested test contexts. Switched to TypeError for that type error and combined the contexts. Added explicit empty-path handling and regression cases for device paths and redirected metadata.
- Used `.venv\Scripts\ruff.exe format src/ingestion/snapshot.py tests/ingestion/test_snapshot.py` to format only the two approved Python files. Final verification commands and results are recorded below.
- The Windows host could not create an ordinary directory symlink in the optional redirection test. The first 29-case run had 28 passes and one skip, with 70/71 ingestion statements covered. Switched the Windows fixture to a local directory junction so the real redirection check could run on this host. The verifier stayed unchanged.

### Final verification on Windows

The uv commands used `UV_NO_SYNC=1`, `UV_OFFLINE=1` and `UV_NO_ENV_FILE=1`.

| Command | Observed result |
| --- | --- |
| `uv run --no-sync pytest tests/ingestion/test_snapshot.py -v` | 29 passed in 9.71 s |
| `uv run --no-sync pytest -v` | 367 passed in 9.69 s |
| `uv run --no-sync pytest --cov=src.ingestion --cov-report=term-missing` | 367 passed in 10.61 s. Statement coverage was 71/71 (100%) for src.ingestion, with zero missing statements. |
| `uv run --no-sync pytest tests/integration/test_shared_contracts.py -v` | 19 passed in 0.28 s |
| `uv run --no-sync ruff check src tests` | All checks passed |
| `uv run --no-sync ruff format --check src tests` | 33 files already formatted |
| `git diff --check` | Exit 0, no output. The three deliverables are untracked and therefore outside this tracked-diff check. |
| `git status --short` | Only the member log, ingestion module and ingestion test directory appeared as untracked. Expanded status identifies a single test file in that directory. |

S1.1 meets its acceptance checks. All final tests ran with zero skips. Statement coverage measures executed statements in this package on this host. The security assumptions above still apply.

### Interview practice

| Question | Answer | Follow-up |
| --- | --- | --- |
| Why pin a full commit? | It identifies one snapshot while a branch can advance. | How can an old commit still verify after HEAD moves? |
| Why pass a list to subprocess? | The executable and each argument are supplied separately. The shell does not interpret spaces or metacharacters. | Which inherited process settings could still redirect Git? |
| Who authorizes the repository? | The caller supplies a trusted repo_id/root binding. The verifier checks the candidate against that root and Git's top level. | What happens if the caller accepts both values directly from an untrusted request? |
| Why compare both ID and type? | A syntactically valid ID can name a tree, blob or tag. A shorter ID can resolve to a longer storage ID. | Why would peeling a tag be the wrong check here? |
| Which evidence does this provide for a citation? | It establishes that the named commit is locally recognizable in the authorized checkout. | Which tree, blob and line checks would establish the text at a cited path? |

**Pending work.** S1.2 would enumerate eligible entries from the pinned tree and document its selection policy. It requires Subrat's separate approval. The CodeVeridra branch still has the foundation commit; this milestone has no project commit ID.

## 2026-12-08 · S1.2 · Discover eligible Python entries

**Prompt and approval.** “S1.2: Discover Eligible Python Entries” authorized tree metadata discovery, its tests and this log entry. The three existing S1.1 deliverables were the only untracked files at entry. The branch was `feature/knowledge-graph`. HEAD and its cached upstream both pointed to `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. Python 3.11.9, Git 2.54.0.windows.1, uv 0.13.10 and the installed direct distributions matched the existing environment.

### S1.1 review and scope decision

The verifier revalidates CommitRef, resolves directories, compares filesystem identity, checks ordinary Git administration and confirms Git's reported checkout root. It compares both the exact local object ID and its unpeeled type. Its fixed executable, explicit argument list, clean child environment, transport restrictions, disabled replacements and lazy fetches, timeout and fixed diagnostics fit the documented trust assumptions. Its single-answer `_git()` uses `subprocess.run(stdout=PIPE)` **without a byte cap** and removes a trailing newline. S1.2 therefore has a separate bounded binary reader. The original authorization and metadata verification still run before discovery.

The shared child environment and Git flags now have one definition. On Windows the executable is the installed native `C:\Program Files\Git\mingw64\bin\git.exe`. S1.1 used the installation's `cmd\git.exe` launcher. Using the native executable lets the discovery timeout target the process writing the pipe. The other configured path is `/usr/bin/git`. Installation, local administrative metadata, local storage and stable filesystem identity remain caller/host trust assumptions.

### Theory and manual example

A commit names a root tree. Each tree lists a mode, object ID and name. A child tree represents a directory. A regular file entry names a blob. `ls-tree -r -z --full-tree` visits nested trees, ends each leaf record at a zero byte, and returns root-relative paths. Ordinary files use mode 100644, executable files 100755, symlinks 120000, and submodules 160000. A submodule entry names a commit in a separate repository. A checkout walk or `Path.rglob()` sees the files currently on disk, which can differ from the pinned tree.

```python
record = b"100755 blob " + b"a" * 40 + b"\tsrc/a\tb.py\0"
header, path = record.removesuffix(b"\0").split(b"\t", 1)
mode, kind, oid = header.split(b" ")
assert path == b"src/a\tb.py"
```

Only the first tab separates the header. Spaces, tabs and newlines inside the remaining bytes belong to the name.

### Changes and execution flow

| File | Change |
| --- | --- |
| `src/ingestion/snapshot.py` | Added discovery policy, output records, bounded Git listing, validation and classification. Factored the existing Git environment and flags for reuse. |
| `tests/ingestion/test_snapshot.py` | Preserved all 29 S1.1 cases. Added real SHA-1/SHA-256 tree fixtures, historical and resource checks, and controlled parser and process failures. |
| `docs/members/SUBRAT_DEVELOPMENT_LOG.md` | Appended the review, theory, execution flow, verification and next approval. |

**New imports.** `re` validates the byte header. `bisect_left` finds the first possible descendant of a leaf in sorted paths. `ThreadPoolExecutor` lets a blocking pipe read run under a wall-clock timeout on Windows and POSIX. `dataclass` defines frozen local records. `BufferedIOBase` describes the binary pipe reader. `monotonic` measures one deadline across reading and exit. The existing shared `SourceFile.check_path` supplies the repository-relative path rules.

| New name | Inputs, output and purpose |
| --- | --- |
| `DiscoveryPolicy` | Frozen configuration. `__post_init__() -> None` validates the limits as positive integers and the exclusions as a frozen set of single directory components. Defaults are 8 MiB, 50,000 leaf records, and exact components `vendor` and `generated`. A caller may pass its own trusted limits and exclusion set. |
| `PythonEntry` | Immutable eligible record with exact decoded `path`, six-digit `mode`, and full Git `blob_id`. |
| `SkippedEntry` | Immutable record with original `path_bytes` and a reason. Bytes preserve the identity of invalid UTF-8 names. |
| `DiscoveryResult` | Verified `revision` plus ordered tuples `entries` and `skipped`. Both use raw path byte order. |
| `_git_environment(root) -> dict[str, str]` | Builds the controlled child environment for the resolved checkout, also used by S1.1. |
| `_read_listing(stream, policy) -> bytearray` | Reads chunks up to 64 KiB, limited by the remaining byte budget plus one byte to detect overflow. Counts NULs before retaining the chunk. Excluded paths consume both budgets. |
| `_tree_output(root, revision, policy) -> bytearray` | Runs the trusted binary with `--no-replace-objects --no-lazy-fetch ls-tree -r -z --full-tree <full-commit>`. A worker drains stdout. One ten-second deadline covers the pipe and process exit. A live process is killed during error cleanup and the context managers join the worker and reap Git. Nonzero exit invalidates any prior output. |
| `_parse_listing(listing, revision, policy) -> DiscoveryResult` | Scans complete NUL records, splits once on a tab, checks mode/type, lowercase nonzero ID of snapshot width, path structure, duplicates and leaf/directory conflicts. Decodes strictly, checks the shared path contract, and classifies each sorted leaf. |
| `discover_python_entries(local_root, revision, policy, *, allowed_root) -> DiscoveryResult` | Resolves the candidate, calls `verify_snapshot` with the independently authorized root, and returns the classified result only after the complete Git command and parsing succeed. |

**Classification.** Structural corruption fails the whole call. For a structurally valid leaf the first applicable skip reason wins, in this order: `invalid_utf8`, `unsupported_path`, `symlink`, `submodule`, `excluded_directory`, `extension`. Remaining leaves have a regular blob mode and an exact `.py` suffix. `tests/test_charge.py` qualifies. `vendor_extra/a.py` qualifies under the default policy. Its similarly named directory is distinct from `vendor`. No case folding, Unicode normalization, or path rewriting occurs.

**Limits and complexity.** For B bytes and N leaves, scanning takes O(B) time. Sorting and the prefix-conflict checks take O(N log N) path comparisons, with cost up to the path length per comparison. Working memory, including the retained result, is O(B + N). The byte limit bounds retained listing bytes, not total Python memory. Directory traversal still happens inside Git for excluded directories. Command time, output bytes and emitted leaf count do not impose a hard OS memory limit on Git or bound its decompression work. Names, modes and IDs describe the tree. Binary content checks, source decoding and line counts belong to later milestones.

### Test strategy, commands and engineering notes

- Real local Git plumbing uses `mktree -z` and `commit-tree` in temporary repositories. Byte-oriented tree construction exercises tabs, newlines, invalid UTF-8, distinct Unicode compositions, executable bits, symlink and submodule modes on Windows, without creating those names on the filesystem.
- The history fixture advances HEAD, stages one file, leaves another untracked and removes a tracked working-tree file. Results correspond to each requested commit. Other fixtures cover empty trees, custom exclusions, authorization, missing commits, exact limits and missing objects.
- Synthetic byte records cover malformed headers and IDs, missing terminators, traversal components, duplicate paths and leaf/directory conflicts. Process doubles exercise launch failure, nonzero exit, a stalled read and an exit timeout.
- Initial checks included `git branch --show-current`, `git rev-parse HEAD`, root and upstream queries, `git --no-optional-locks status --short --branch --untracked-files=all`, version checks, installed distribution metadata and local file reads. The sandbox could not open the base interpreter or uv cache lock. Approved host invocations used the existing environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1` and `UV_NO_ENV_FILE=1`.
- Formatted only the two approved Python files with `.venv\Scripts\ruff.exe format src/ingestion/snapshot.py tests/ingestion/test_snapshot.py`. The first completed verification had 67 focused and 405 full-suite passes, 199/199 ingestion statements, 19 integration passes and clean Ruff results. Added two incomplete-store cases to directly exercise the boundary between tree discovery and blob availability.

### Final S1.2 verification

| Command or check | Observed result |
| --- | --- |
| `uv run --no-sync pytest tests/ingestion/test_snapshot.py -v` | 69 passed in 11.71 s, comprising all 29 S1.1 cases and 40 S1.2 cases |
| `uv run --no-sync pytest -v` | 407 passed in 11.30 s, zero skips |
| `uv run --no-sync pytest --cov=src.ingestion --cov-report=term-missing` | 407 passed in 12.17 s. Ingestion coverage 199/199 statements (100%), zero missing |
| `uv run --no-sync pytest tests/integration/test_shared_contracts.py -v` | 19 passed in 0.22 s |
| `uv run --no-sync ruff check src tests` | All checks passed |
| `uv run --no-sync ruff format --check src tests` | All 33 files already formatted |
| `git diff --check` | Exit 0, no output. Separately checked all three untracked files for trailing whitespace and a single final newline. |
| `git status --short` and expanded status | Only the same three approved deliverables appeared, all untracked. |

The incomplete-store fixture returned the verified revision, one eligible `PythonEntry("z.py", "100644", "d" * 40)` and one `SkippedEntry(b"README", "extension")`. The named blob was deliberately absent. A second fixture referenced a missing subtree after a valid README entry. Git failed and discovery returned no inventory. These results define the handoff to the future blob reader.

### Interview preparation

| Question | Answer | Follow-up |
| --- | --- | --- |
| What does a tree establish about a file? | Its name, mode and object identity at that position in the snapshot. | Can two names share one blob? |
| Why enumerate a commit? | The commit fixes the tree despite later branch, index or worktree changes. | Which version would a filesystem walk return after an unstaged rename? |
| Why use NUL termination? | A Git name cannot contain NUL. Tabs and newlines can occur in names. | Why split the record on the first tab only? |
| What does 100755 tell you? | The tree marks a regular file executable. Discovery records the bit. | Can it qualify as Python source without running it? |
| Why skip symlinks and submodules? | One stores link-target text and the other refers to a different repository commit. | Which new authorization would submodule traversal require? |
| Why sort original path bytes? | Every run uses the same comparison without depending on host filesystem rules. | How could Unicode normalization merge two names? |
| Why exclude exact directory components? | It avoids excluding unrelated names such as vendor_extra and makes coverage explainable. | How would you explicitly include vendor sources for a reviewed run? |
| Why count skipped entries and bytes? | Git and the parser must handle those records before reporting them. | What should the caller receive if the last entry exceeds a limit? |

**Next approval.** S1.3 would consume an eligible entry's blob ID under its verified revision, enforce blob read limits and decode Python source. This session is limited to S1.2. There is no S1.2 project commit.

## 2026-12-08 · S1.3 · Read, decode and count one source blob

**Prompt and scope.** Subrat approved S1.3, named the implementation and test files, and requested a review and lesson before coding. The message ended partway through the keyword-only root parameter. The implementation follows the approved S1 roadmap and the existing `allowed_root` convention. This entry records the choices made for the unfinished signature. Changes are confined to `src/ingestion/snapshot.py`, `tests/ingestion/test_snapshot.py` and this member log.

**Starting state.** Branch `feature/knowledge-graph`, HEAD and cached upstream at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`, with exactly the three approved untracked files. Git 2.54.0.windows.1, uv 0.13.10, Python 3.11.9 and the existing direct distributions were present. Before implementation, `uv run --no-sync pytest tests/ingestion/test_snapshot.py -q` verified all 69 existing cases in 9.47 s.

### Review and lesson

S1.1 authorizes the actual checkout root and verifies the commit locally. S1.2 bounds a recursive listing and returns immutable PythonEntry records with path, mode and object ID. A caller can also construct these records, and an S1.2 test demonstrates that the tree can name an absent blob. Therefore the reader checks the entry's membership in the requested commit and the object's local availability. The metadata helper captures stdout and strips a trailing LF. Reusing it to read source content would change evidence. The discovery reader also counts NUL terminators, which is specific to tree records.

A Git blob identifies raw bytes. Its object digest includes the Git header `blob <byte length>` followed by a zero byte and the original content. The tree associates those bytes with a path and file mode. A decoded string holds Unicode characters. UTF-8 encodes café's final character with two bytes, Latin-1 uses one and ASCII cannot encode it. Python defaults to UTF-8 and recognizes source declarations on the first or eligible second physical line. A UTF-8 BOM is a signature. Both an unknown declaration and a BOM/cookie conflict must be reported. Discarding or replacing malformed bytes could alter a quoted identifier, string or guard.

```python
from io import BytesIO, StringIO
from tokenize import detect_encoding

raw = b"# coding: latin-1\r\n# caf\xe9\r\npass"
encoding, _ = detect_encoding(BytesIO(raw).readline)
text = raw.decode(encoding, errors="strict")
assert list(StringIO(text, newline="")) == ["# coding: latin-1\r\n", "# café\r\n", "pass"]
```

An empty file has zero physical lines. A trailing LF terminates the last line. CRLF counts as one terminator and lone CR also ends a line. `StringIO(text, newline="")` preserves all three. The contract does not count Unicode line separators or vertical tabs as new lines. This keeps future AST locations and EERE guard citations aligned with the evidence reader.

### Public contract and decisions

| Name | What it does |
| --- | --- |
| `BlobLimits(max_bytes=1048576)` | Frozen local policy with a configurable nonnegative integer limit in uncompressed bytes. Zero admits an empty blob. |
| `DecodedBlob` | Frozen result carrying the verified revision, entry, canonical encoding, original byte count, decoded text and physical line count. |
| `read_python_blob(local_root, revision, entry, limits, *, allowed_root)` | Authorizes the root and revision, verifies the exact entry, checks type and advertised size, reads bounded bytes, validates length and Git digest, then decodes and counts. |
| `_verify_tree_entry` | Validates Python path, mode and full ID. Uses a literal pathspec, the exact commit, NUL-delimited output and a byte limit equal to the expected tree record. Compares the whole record, including exact path spelling and mode. |
| `_blob_size` | Requests one fixed-field Git metadata answer. Requires the exact object ID, type blob and a decimal uncompressed size. A missing blob gets an explicit local-availability error. |
| `_read_limited`, `_bounded_git_output` | Share the existing bounded subprocess lifecycle between tree and blob operations. The reader requests at most the remaining budget plus one byte. The worker and Git exit share a monotonic deadline. Error cleanup kills a live producer and reaps it. |
| `_decode_source` | Rejects NUL, detects the encoding from physical header lines, resolves codec aliases, strictly decodes the untouched original bytes and counts using the shared reader's convention. |

The initial supported set is UTF-8, UTF-8 with signature, ASCII and Latin-1. Other valid Python encodings receive an explicit unsupported-encoding error. A temporary copy with normalized physical terminators lets the detector see a second-line cookie in CR-only source. Decoding always uses the original blob. Raw Git commands disable replacements, lazy fetch and transports, and use the existing native executable and isolated environment. The result verifies correspondence to the Git object; it establishes neither authorship nor execution. NUL detection is a heuristic. Input size bounds per-file work and memory to O(B) for B bytes, with additional bounded decoding and line-iteration allocations. Limits on trusted Git internals and the local-administration assumptions from S1.2 still apply.

### Development and verification notes

Read the project instructions, member prompt and log, both ingestion files, repository schema and its tests, shared integration suite and project memory. Used read-only Git status, branch, root and ref queries, version checks, and distribution metadata. The sandbox could not access the base interpreter or uv cache lock. Host verification used the existing environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1` and `UV_NO_ENV_FILE=1`. Ruff initially flagged a redundant encoding argument, ungrouped imports and two nested test contexts. Corrected them and formatted the two approved Python files.

The new standard-library imports are `hashlib` for the Git object digest, `tokenize` for Python encoding detection, `codecs` for canonical encoding names, `BytesIO` for byte-line input and `StringIO` for decoded physical lines. `Callable` describes the reader passed to the shared Git runner; `functools.partial` binds the operation-specific limits.

The synthetic fixtures use `hash-object`, `mktree` and `commit-tree` in temporary repositories. They cover SHA-1 and SHA-256, historical files with staged and unstaged changes, .py paths containing pathspec syntax and delimiters, unavailable objects, substituted paths/modes/blobs, symlinks, exact byte thresholds, empty input, header and payload decoding failures, UTF-8 BOM conflicts and exact span recovery. Content is never imported. A replacement-ref case checks the committed outer guard, inner guard and call as one inclusive span, preserving their mixed line endings and absent final newline. A byte-overrun case checks that the raw reader stops at the first excess byte. The previous test function bodies were preserved.

**Interview practice.** Why check a blob ID against a tree path? Anyone can pass a valid ID for a different file in the same object database. What else must match? The authorized repository, full commit, exact path and regular file mode. Why check size twice? Metadata can reject oversized input before reading, and a streaming cap still protects the actual transfer. Why preserve CRLF? A later evidence read must reproduce the committed terminator. Can a valid encoding prove a file is Python? Syntax and runtime behavior require separate evidence.

**Pending work.** S1.4 would use the verified revision, path, decoded text and line count to construct collision-checked file and text maps. It requires a separate approval.

### Final S1.3 verification on Windows

| Command | Observed result |
| --- | --- |
| `uv run --no-sync pytest tests/ingestion/test_snapshot.py -v` | 110 passed in 29.90 s, including the 69 existing cases and 41 new cases |
| `uv run --no-sync pytest -v` | 448 passed in 30.12 s, zero skips |
| `uv run --no-sync pytest --cov=src.ingestion --cov-report=term-missing` | 448 passed in 31.38 s. Ingestion statement coverage 289/289 (100%), zero missing |
| `uv run --no-sync pytest tests/integration/test_shared_contracts.py -v` | 19 passed in 0.28 s |
| `uv run --no-sync ruff check src tests` | All checks passed |
| `uv run --no-sync ruff format --check src tests` | All 33 files already formatted |
| `git diff --check` and direct untracked-file whitespace checks | Passed |
| `git status --short` and expanded status | Same three approved untracked deliverables. HEAD remains at the foundation commit. |

## 2026-12-08 · S1.3B · Structured blob-reader failures

**Scope.** S1.3A found that source selection policy and evidence-integrity failures both raised ValueError with different English messages. Subrat approved a blob-reader correction before S1.4. The branch, foundation HEAD and three expected untracked files matched at entry. Read the project instructions, member prompt, this log, implementation and tests. Changes are confined to this log, `src/ingestion/snapshot.py` and `tests/ingestion/test_snapshot.py`.

**Interface.** `IngestionError(reason_code, message)` derives from ValueError. Its initializer passes the diagnostic to ValueError and exposes the independent string `reason_code`. `UnsupportedSourceError` and `SnapshotIntegrityError` inherit that initializer. The classes identify the caller's decision; codes identify the cause within that decision. Existing ValueError catches still apply. Passing a wrong model or limits type can still raise TypeError. Arbitrary system or programming errors have no promised code.

| Blob-reader path | Category and codes |
| --- | --- |
| Validated size above caller limit, NUL, unusable declaration or undecodable payload, known disallowed codec | UnsupportedSourceError: `blob_too_large`, `binary_content`, `invalid_encoding`, `unsupported_codec` |
| Root/tree mismatch, unavailable object, inconsistent resolved ID, wrong Git type, malformed blob metadata | SnapshotIntegrityError: `root_mismatch`, `entry_mismatch`, `missing_object`, `object_id_mismatch`, `wrong_object_type`, `invalid_blob_metadata` |
| Metadata-bounded transfer overrun or short read, digest disagreement | SnapshotIntegrityError: `size_mismatch`, `digest_mismatch` |
| Invalid root, unsupported layout, inaccessible layout, unauthorized root, invalid revision/entry/limit | IngestionError: `invalid_root`, `unsupported_layout`, `layout_unavailable`, `unauthorized_root`, `invalid_revision`, `invalid_entry`, `invalid_limit`. Wrong argument types retain their existing TypeError behavior. |
| Git launch/read failure, timeout, unsuccessful exit | IngestionError: `git_unavailable`, `git_timeout`, `git_failed` |

**Walkthrough.** Authorization, verification, bounded Git reading, object-size checks, hashing and decoding run in their existing order. Raise sites now assign codes when the cause is known. Shared path validation supplies bounded messages for invalid entry paths. Detector syntax/Unicode errors and strict payload decoding errors translate to `invalid_encoding` with suppressed diagnostic chaining. The detector handles unknown declared codec names as syntax errors. A codec registry or other unexpected implementation failure can propagate. A non-blob Git type has a distinct code from a malformed metadata reply. Integrity checks precede content interpretation even if substituted bytes contain a NUL.

**Examples and future use.** A verified UTF-8 file still returns DecodedBlob. A verified CP1252 declaration raises UnsupportedSourceError with `unsupported_codec`. A changed same-length payload raises SnapshotIntegrityError with `digest_mismatch`. S1.5 can catch only UnsupportedSourceError and record its code alongside the entry. Catching ValueError or IngestionError as a general skip would hide failures. S1.3B implements no collection handling. Discovery-only errors outside the blob call path keep their prior interface. Host trust and resource assumptions from S1.3 still apply.

**New test helpers and checks.** `test_policy_rejection_contract(pin_blob, raw, limit, reason)` checks classification, exact codes, compatibility and safe messages. `test_integrity_contract(pin_blob, case, code)` uses the local `output(root, arguments, read, operation)` double to replace only the content response for short-read and corruption cases. `test_authorization_and_git_timeout_are_non_skippable(pin_blob, tmp_path)` checks operational outcomes. `test_invalid_limits_and_unexpected_failures_are_non_skippable()` checks invalid input and an unexpected detector exception. The original tests still exercise successful reads and actual Git protections.

**Interview practice.** Why give a code separately from the diagnostic? A wording change should not change behavior. Which field can be logged as a stable cause? Why subclass ValueError? Existing callers retain their broad catch. Which subclass is safe for S1.5 to catch as a skip? Why use `from None` when translating a decoding error? It suppresses the source-bearing original diagnostic in a standard traceback. Does it sanitize arbitrary logging of exception context? Why check the digest first? Substituted bytes cannot establish the file's encoding or binary status. What if they contain NUL? Why are two size failures different? A configured limit describes policy; disagreement with Git metadata challenges the evidence. Which should halt assembly?

**Final verification.** Offline uv used the existing environment with no synchronization and no environment file. Focused pytest passed 121 cases in 38.62 s (110 preserved plus 11 new). Full pytest passed 459 in 49.61 s. The full coverage run passed 459 in 53.08 s with 300/300 ingestion statements covered. All 19 integration cases passed in 0.41 s. Ruff lint passed and all 33 files passed the format check. No test failures or skips occurred. An initial patch application failed its context check before changing files; the edit was reapplied against the actual source. Git diff and direct untracked-file whitespace checks passed. Only the three approved files remain untracked. S1.3A's failure-classification gap is addressed; S1.4 and S1.5 await separate approval.

## 2026-12-08 · S1.4 · Collision-checked source maps

**Approval and starting state.** Subrat approved S1.4 only. The branch was feature/knowledge-graph at c9e55619e6480bcc00702a2ef5294c9da194f2d6. The three approved untracked deliverables were present. Reviewed AGENTS.md, the member prompt, project memory, this log, the snapshot implementation and tests, repository contracts and tests, and the synthetic integration handoff. Prior verified baseline was 121 ingestion cases, 459 project cases, 300/300 ingestion statements, and 19 integration cases.

**Theory.** A dictionary associates a key with a value. Both consumer indexes use the same SourceID: one dictionary stores frozen SourceFile metadata and the other stores exact decoded text. The schema computes an ID from compact UTF-8 JSON containing the file tag, repository ID, full commit and exact path, taking the first 32 hex digits of SHA-256. Identical input gives the same key. Even identical bytes at a different revision describe a different versioned path. Two identities claiming the same key must be checked before replacement. A frozen record protects its fields under normal use; its owning dictionary still permits replacement.

**Code and decisions.** Modified src/ingestion/snapshot.py, tests/ingestion/test_snapshot.py and this log. Added the existing SourceID annotation to the production imports. No new production classes. The private _source_line_count(text) helper factors the physical-line count used by both decoding and insertion. StringIO with newline="" recognizes LF, CR and CRLF and retains original terminators. The public add_source_file(files, source_texts, decoded_blob) returns a SourceFile. It requires two separate built-in dictionaries owned by one writer. It revalidates the CommitRef fields, uses revision.file_id_for(path), constructs strict SourceFile metadata, and compares the declared count with the decoded text. Invalid map arguments and malformed inputs fail before insertion.

**Conflict rules.** For the incoming ID, check membership in both dictionaries, including an empty text value. An asymmetric pair raises inconsistent_source_maps. For a present pair, verify the stored key, compare repository/commit/path, compare the full SourceFile metadata and then compare exact text. file_id_collision, metadata_conflict, text_conflict and line_count_mismatch are non-skippable SnapshotIntegrityError reasons. An identical replay returns the stored object. Only a new, validated pair reaches the two assignments. Validation failures leave both dictionaries as supplied.

**Boundaries and alternatives.** Source maps retain only fields needed by the shared consumer interface. Git authorization, regular mode, blob ID, encoding, raw size and byte digest are the trusted read_python_blob producer's responsibility. A caller-created DecodedBlob with internally consistent text cannot prove provenance. The operation checks the affected key only; it does not audit unrelated preexisting entries. Ordinary single-writer dictionary operations are the supported model. Validation-before-write gives no durability, locking or rollback for interruption or allocation failure between writes. Copying both dictionaries on every insertion would add work proportional to the collection size. A single combined map or transactional store would require a different consumer interface. Per call the expected dictionary work is constant; text counting and worst-case equality take O(T), with O(T) temporary text-stream space, plus hashing/validation proportional to identity length.

**Tests.** The decoded fixture builds lightweight synthetic producer records. dataclasses.replace varies one field at a time. One handoff test uses real temporary Git, the S1.3 reader, both maps, SourceLocation and read_source_span. It checks the Unicode path and exact interior lines. Others verify empty text, multiple files/commits, invalid data, map asymmetry, replay, and conflicts. A scoped mock of CommitRef.file_id_for forces the same key separately for differing repository, commit and path. Each rejection checks that earlier data survives.

**Interview practice.**

| Question | Answer | Cross-question |
| --- | --- | --- |
| Why index by versioned ID? | It identifies a path in a particular repository snapshot. | What changes after another commit? |
| Why reuse the schema helper? | Every producer must agree on serialization and field order. | Could normalizing Unicode change an ID? |
| Can hashes collide? | A finite output space permits two distinct identities to share a key. | What fields resolve that ambiguity? |
| Why use membership tests? | Empty text is a legitimate stored value. | What would a truthiness check do? |
| Why compare text on replay? | Different text can have the same line count and versioned ID. | Why is the file ID insufficient as a content digest? |
| Why compare the two maps before writing? | A one-sided entry is already inconsistent. | What evidence would silent repair discard? |
| What establishes provenance? | The trusted reader checks the pinned tree, blob type, size and digest. | Can a manually constructed record pass local map checks? |
| Does replay safety imply concurrency safety? | A single-writer replay checks existing state before mutation. | What could happen between writes with another writer? |

**Next milestone.** S1.5 would assemble verification, discovery, decoding and insertion with collection-level policy. It remains subject to separate approval.

**Commands and observed results.** The existing Python 3.11.9 environment used UV_NO_SYNC=1, UV_OFFLINE=1 and UV_NO_ENV_FILE=1. The two approved Python files were formatted with the installed Ruff executable before verification.

| Command | Result |
| --- | --- |
| uv run --no-sync pytest tests/ingestion/test_snapshot.py -q | 138 passed in 28.26 s (121 existing, 17 new) |
| uv run --no-sync pytest -q | 476 passed in 27.51 s |
| uv run --no-sync pytest -q --cov=src.ingestion --cov-report=term-missing | 476 passed in 28.76 s; 337/337 ingestion statements covered |
| uv run --no-sync pytest tests/integration/test_shared_contracts.py -q | 19 passed in 0.29 s |
| uv run --no-sync ruff check src tests | All checks passed |
| uv run --no-sync ruff format --check src tests | 33 files already formatted |
| git diff --check and direct whitespace checks on the three untracked files | Passed |
| git status --short --branch --untracked-files=all | Only the three approved untracked files |

No intermediate test or lint failures and no skips. S1.4 meets its acceptance checks. No project commit was created.

## 2026-12-08 · S1.5 · Complete repository ingestion

**Scope and review.** Subrat approved one orchestration step on feature/knowledge-graph at c9e55619e6480bcc00702a2ef5294c9da194f2d6. Status showed only the three expected untracked files. Reviewed AGENTS.md, the member prompt, project and member memory, repository schema, snapshot implementation, ingestion tests and shared integration handoff. S1.4 baseline: 138 ingestion tests, 476 project tests, 337/337 ingestion statements, 19 integration cases.

**Theory.** Orchestration connects producers and consumers while retaining their validation boundaries. Discovery fixes the eligible sequence by original path bytes. Each verified read feeds a collision-checked insertion into two fresh dictionaries. The caller sees a result only after every eligible entry has an accepted record or an explicitly allowed content-policy skip. A deterministic sequence also fixes which entry encounters a collection limit first.

**Changes.** Modified src/ingestion/snapshot.py, tests/ingestion/test_snapshot.py and this log. The new Mapping annotation describes consumer lookups; MappingProxyType exposes read-only views of privately owned dictionaries. IngestionPolicy holds the existing frozen discovery and per-blob policies, max_eligible_files (5,000), max_source_bytes (64 MiB), and skip_unsupported (false). Counts must be nonnegative integers, and the switch must be a boolean. ContentSkip pairs a discovered PythonEntry with a stable reason_code. IngestionStats records eligible and accepted file counts, counts of both skip types, and accepted uncompressed source bytes. IngestionResult carries the pinned revision, both maps, the original discovery skip tuple, content skips in processing order and final statistics.

**Flow.** ingest_snapshot(local_root, revision, policy, *, allowed_root) calls authorized discovery, checks the entire eligible count before any blob read, and walks discovery order. Only the read call catches UnsupportedSourceError. Strict mode re-raises it; permissive mode records the entry and reason. A returned blob must agree with the requested revision and discovered entry. add_source_file checks the paired key and content before insertion. Starting from two empty maps, every successful insert therefore preserves identical key sets. Each unique eligible entry is accounted for exactly once. Collision, timeout, authorization and unexpected failures propagate. No successful partial result is published.

**Budget precedence.** read_python_blob gained an optional keyword-only remaining_source_bytes. Its previous callers retain their original behavior. After verifying the exact tree entry and object size, it first applies the per-file policy. A file already too large under that policy can be skipped even with zero collection allowance. An individually admissible file that will not fit the remaining allowance raises non-skippable collection_byte_limit before any content transfer. This can stop before finding an unsupported encoding because decoding needs the bytes. A full collection can still accept empty files. The total increases only after successful insertion and counts original bytes (including any BOM), not decoded characters. collection_file_limit counts all eligible paths, including future content rejections. Discovery and per-blob streaming limits remain independently active.

**Costs and limits.** An ordinary successful call starts three Git queries for verified discovery plus five per accepted file (root, commit, tree entry, blob metadata and content). This rechecks authorization and provenance on every read. Content exclusions and Git traversal also cost work. The accepted-byte budget is neither a total I/O counter nor a process memory limit: rejected inputs may be read, decoded text and metadata have overhead, and Git may decompress objects. Ten-second deadlines apply to individual Git commands, not the complete ingestion. Accumulation is single-writer and in memory. The published maps have no mutating interface, records are frozen, and skip collections are tuples. Trusted local Git administration and stable local storage remain prerequisites. A committed empty tree yields a successful empty result; an unborn repository has no commit to verify.

**Fixtures and checks.** Local temporary Git trees cover multiple sources, exact nested guard spans, mixed terminators, older commits with staged and dirty changes, strict/permissive behavior, separate skip records, BOM byte accounting, empty sources/inventories, exact budgets and overflow before transfer. Mocks check propagation after an accepted entry and wrong-revision rejection. No analyzed source is executed. Ruff initially reported SIM117 on nested test contexts; combined the contexts before running the full checks. The verification environment uses UV_OFFLINE=1, UV_NO_SYNC=1 and UV_NO_ENV_FILE=1.

**Interview practice.** Why count eligible files before content skips? Each eligible file can require work. What if all files fail decoding? Why charge raw accepted bytes? The original blob size is deterministic across hosts. Does the total equal Python heap usage? Why keep discovery skips separate? They arise before reading content. Can a symlink be a decoding failure? Why abort on collection overflow? Returning a prefix would misrepresent inventory completeness. What happens to an empty file at exactly zero remaining bytes? Why verify each entry again? The public blob reader must bind the exact entry to the authorized snapshot. Which Git checks would a proposed optimization need to preserve?

| Final offline command | Observed result |
| --- | --- |
| uv run --no-sync pytest tests/ingestion/test_snapshot.py -q | 154 passed in 32.34 s (138 existing, 16 new) |
| uv run --no-sync pytest -q | 492 passed in 31.52 s |
| uv run --no-sync pytest -q --cov=src.ingestion --cov-report=term-missing | 492 passed in 32.84 s; 403/403 ingestion statements |
| uv run --no-sync pytest tests/integration/test_shared_contracts.py -q | 19 passed in 0.23 s |
| uv run --no-sync ruff check src tests | All checks passed |
| uv run --no-sync ruff format --check src tests | 33 files already formatted |
| git diff --check and direct whitespace checks on all three untracked files | Passed |

S1.5 acceptance checks passed, with no skipped tests. Final Git status shows only the three approved untracked deliverables on feature/knowledge-graph at the foundation commit. Further milestones require separate approval.

## S2.1 · Single-file AST parser

**Publication and branch.** S1 was published at `d7eb0d30169a69aad9168378371e72471a7d5647`. Its verified baseline was 492 passing tests, including 154 ingestion and 19 shared integration cases, with 403/403 ingestion statements covered. Verified the repository root, clean S1 branch, expected HEAD and absence of the proposed local branch. Subrat approved creating `feature/knowledge-graph-s2` from that exact commit for local work. PR #1 remains pending team integration per Subrat's checkpoint. Dinesh completed the retrieval compatibility review. His two non-blocking recommendations await consolidated integration work. Kamlesh's review is deferred.

**S2.0 learning.** Tokens expose individual pieces of source. An AST records their grammatical roles and nesting. In a guarded payment, the condition and branch body are different children of the same If. A call in that body is static evidence. A claim about a particular job needs run evidence. Python AST node columns are UTF-8 byte offsets. S2.1 keeps the separate position convention reported by syntax exceptions.

**S2.1 implementation.** Pass the matching SourceFile and decoded string from S1's files and source_texts mappings to parse_source_file. Revalidate the metadata from its fields, including the nested revision. Count physical lines using LF, CR and CRLF, including an unterminated final line. Matching metadata and counts cannot detect a substituted string with the same number of lines. S1's verified pinned blob read establishes provenance.

The configurable ceiling defaults to 1,048,576 decoded Unicode code points. This permits a constant-time size comparison without encoding a second copy. S1 measures the original blob in bytes. For example, a decoded é occupies one code point and takes two bytes in UTF-8. Line-count validation precedes size rejection. For admitted input, reject NUL and lone surrogate characters outside S1's decoded-text contract. Pass the original string and case-preserved path to ast.parse in module mode with feature_version=(3, 11). An empty file yields an empty Module. A synthetic top-level raise yields a Raise statement without running it.

ParseResult pairs the validated file with exactly one outcome. A Module holds the successful parse. SyntaxDiagnostic retains the exception class and available start/end positions. Both the source line and the interpreter message may contain source text, so the diagnostic omits them. InputSizeExceeded carries the measured and allowed character counts. Invalid types, metadata, counts and limits raise caller-visible exceptions. Unexpected parser failures propagate. Counting lines scans the string in linear time with constant auxiliary space. The returned AST takes space proportional to the nodes produced. The admission limit provides no hard bound on parser memory, CPU or elapsed time. Parsing alone establishes neither compilability nor runtime behavior.


**Verification and fixes.** Used the installed Python 3.11.9 virtual environment with UV_OFFLINE=1, UV_NO_SYNC=1 and UV_NO_ENV_FILE=1. The focused parser run passed on its first run. Ruff initially flagged SIM117 on nested context managers in the unexpected-failure test. Combined those contexts and formatted the file. An interrupted verification command returned Ruff results but no full-suite result. The resumed run produced the following observed results.

| Command in the existing environment | Result |
| --- | --- |
| python -m pytest tests/parsing/test_python_ast.py -q --cov=src.parsing --cov-report=term-missing | 23 passed in 1.32 s, 40/40 statements |
| python -m pytest -q --cov=src.parsing --cov-report=term-missing | 515 passed in 41.90 s, zero skipped, 40/40 parsing statements |
| python -m pytest -q tests/integration/test_shared_contracts.py | 19 passed in 0.22 s |
| ruff check src tests | All checks passed |
| ruff format --check src tests | 35 files already formatted |

S2.1 is complete locally. The changed paths are src/parsing/python_ast.py, tests/parsing/test_python_ast.py and this log. S2.2 requires separate approval.

## S2.2 · AST structure observation

Subrat approved observation of one parsed file. Before edits, HEAD and the original S1 branch both resolved to `d7eb0d30169a69aad9168378371e72471a7d5647`. The S2 branch contained the expected two new parser files and this modified log. S2.1 supplied the pinned SourceFile, Module or rejection, and the 515-test baseline.

**Interface and order.** observe_structure accepts a ParseResult and retains that object in ObservationResult, so S3 can reuse its AST and exact file identity. A completed traversal yields a tuple of NodeObservation values for FunctionDef, AsyncFunctionDef, ClassDef, Import, ImportFrom and Call. Each has its kind and independently optional start/end coordinates. Lines are one-based, and columns are zero-based UTF-8 byte offsets with an exclusive end. Keep observations together with their containing result for provenance. A syntax or input-size rejection passes through unchanged. Unexpected traversal failures propagate.

**Manual walk.** For two standalone calls on one line, visit Module at depth 1, then Expr, Call, Name and Load for each statement. Nine visits yield two observations. A depth-first traversal enters each child before resuming its siblings. A list of lazy child iterators remembers that path. Children follow ast.iter_child_nodes field order and the order of entries in each field. A decorated class can therefore yield its body calls before its decorator calls. Traversal describes structure, independent of runtime evaluation.

**Budgets.** The proposed defaults of 100,000 node occurrences and 256 levels are configurable engineering starting points. The first bounds work and potential output for wide files. The second bounds simultaneously active ancestry. Neither is calibrated against a production corpus. Every admitted AST occurrence counts, including shared contexts and operators encountered more than once. A one-candidate lookahead distinguishes a complete tree exactly at its limit from an incomplete one. Check node count first and depth second, before recording or expanding that candidate. An exceeded budget returns its name and limit and discards accumulated observations. The iterator stack stores one frame per active level plus constant lookahead. Working memory including output is O(depth + observed occurrences). Time is linear in node occurrences and field/list entries inspected. These budgets apply after Python has allocated the AST and provide no hard containment of parser CPU, memory or time.

**Verification.** Added synthetic fixtures for nested definitions, decorators, conditional arguments, Unicode byte columns, missing coordinates, multiplicity, stable field order, S2.1 rejections and both exact and exceeded budgets. A wide fixture checks lazy sibling requests and a 1,500-level synthetic expression exercises iteration beyond ordinary recursive visitor depth. The focused offline run passed 44 parser tests with 82/82 statements covered. Ruff lint passed and formatting passed for 35 files.

The full offline suite passed 536 tests in 30.48 s, including the 515 prior tests and 21 new cases, with zero skips. The separate shared integration run passed 19 tests in 0.18 s. Commands used the existing virtual environment: python -m pytest -q tests/parsing/test_python_ast.py --cov=src.parsing --cov-report=term-missing, python -m pytest -q, python -m pytest -q tests/integration/test_shared_contracts.py, ruff check src tests, and ruff format --check src tests. No test or lint failures occurred. S2.2 is complete locally. Further parsing milestones and S1 team integration await their respective approvals.


## S2.3 · Source position verification

Subrat approved S2.3 on feature/knowledge-graph-s2. HEAD and the original feature/knowledge-graph branch were at d7eb0d30169a69aad9168378371e72471a7d5647. The starting inventory contained the two untracked parser files and this modified log. The S2.2 baseline was 536 project tests, 44 focused tests, 82/82 parser statements, and 19 shared integration tests.

**Theory and experiment.** For é(); send(), the second Call begins at character index 5 and byte offset 6, and ends at exclusive byte offset 12. A Python string holds Unicode code points. AST columns index UTF-8 encoded line content, even for original blobs decoded from a different encoding. SyntaxError offsets remain separate diagnostic fields. A synthetic Python 3.11.9 experiment with ast.get_source_segment returned None for a missing end line, clipped an oversized end column, raised UnicodeDecodeError on a split multibyte character, and raised IndexError for a nonexistent start line. A four-line call retained its interior CRLF, CR and LF. Reconstructed syntax from ast.unparse is unsuitable for quotations.

**Interface and handoff.** extract_source_evidence(result, index, snapshot) selects one occurrence from a completed S2.2 result and matches its SourceFile and revision to the S1 maps. Use the exact original S1 snapshot. Equal metadata and line counts cannot authenticate substituted text, and valid positions cannot authenticate a manually constructed AST observation. No file is reopened. SourceEvidence keeps the file, original observation, optional inclusive SourceLocation, original whole lines and exact fragment. Two calls on one line keep different observations even when their whole-line citations coincide. A validated line range can later support a symbol, call site, retrieval citation or EERE recovery request. This step establishes source evidence only.

**Algorithm and limits.** StringIO with newline="" preserves physical terminators and supplies the same line list semantics as read_source_span. Check the file line count, then validate each available endpoint. A line must be an in-range integer and a column a nonnegative integer; booleans are invalid. When the endpoint has a line and column, encode its content without the terminator, reject overflow and UTF-8 continuation-byte boundaries, and decode the prefix to measure its character index. The exclusive end may equal the content length. Known lines form a shared SourceLocation checked by validate_location. read_source_span supplies whole-line evidence even if a column is missing. Missing lines preclude the whole-line range. A column without its line cannot be verified against a particular line. Valid partial coordinates stay attached to the result; unavailable evidence remains None. Reversed ranges and zero-length same-line fragments are invalid for the six observed kinds, which all occupy source. Multiline extraction joins the first-line suffix, interior lines and final-line prefix. Unexpected internal failures propagate.

**Cost.** Extraction is on demand per occurrence. Each request can scan and allocate O(N) space and time for N decoded characters, including a second physical-line scan by the shared reader when both lines are known. Endpoints can encode the same line twice. The S2.2 collection stores no snippets. Repeated extraction over K observations can take O(KN); retaining returned evidence also retains its text. This baseline adds no index, cache or hard resource containment.

**Verification and repair.** Added 26 synthetic parser cases. The first focused run passed. Ruff reported TRY004 for extracting from an unsuccessful observation result. Used TypeError for that incompatible outcome and updated its assertion. Tests also exercise exact-source formatting, missing positions and unexpected reader failures.

Final offline checks used the existing Python 3.11.9 environment. The focused pytest run with --cov=src.parsing --cov-report=term-missing passed 70 tests in 0.63 s, covering 136/136 statements. The full pytest run passed 562 tests in 30.25 s with zero skips. The separate shared integration suite passed 19 tests in 0.21 s. Ruff check passed; Ruff format --check reported 35 formatted files. Checked the tracked diff and checked both untracked Python files directly for whitespace. S2.3 is complete locally on feature/knowledge-graph-s2. S2.4 and team integration await approval.


## S2.4 · Repository-level parsing integration

**Checkpoint and naming.** Subrat approved batch parsing on feature/knowledge-graph-s2 at d7eb0d30169a69aad9168378371e72471a7d5647. The original S1 branch pointed to the same commit. The two new parser files and modified member log matched the expected uncommitted inventory. Baseline: 562 project tests, 70 parser tests, 136/136 parser statements, 19 shared integration tests. A repository consumer search found generation, recovery and shared tests importing the schema SourceEvidence. That record binds an evidence ID to an inclusive location. The unpublished parser-local record carries the selected observation, pinned file and extracted text. Its callers stay within the parser scope. Renamed it ExtractedSourceEvidence and preserved the existing extraction behavior.

**Theory and architecture.** For a.py with pay(), b.py with invalid syntax, and c.py with refund(), the batch retains two ASTs and one diagnostic in path order. parse_snapshot coordinates validation, parsing, traversal and accounting. After the file-count gate, validate the entire pair of maps before the first parse. Reuse CommitRef and SourceFile validation, including nested metadata, versioned ID/path consistency, key equality, physical line counts and decoded text type. Reject unexpected NULs and surrogates. Source provenance still depends on trusted S1; matching records alone cannot authenticate a substituted string. The input is expected to be S1's stable maps. Original discovery and content skips pass through separately. No working-tree reads or eager evidence extraction occur.

Sort paths by Python's case-sensitive Unicode code-point order, without normalization. _observe_file returns an existing ObservationResult for success or a RejectedFile containing file, reason and visited count. Syntax failures and per-file size/traversal rejections stay local. Invalid handoffs and unexpected implementation failures propagate. Rejected ASTs and partial observations are omitted from batch records. S3 can inspect the original Module; extraction for retrieval or recovery uses the corresponding successful observation result and S1 snapshot. An empty successful module still consumes one node occurrence.

**Budgets and costs.** Per-file defaults remain 1,048,576 decoded characters, 100,000 node occurrences and depth 256. The aggregate default of 5,000 candidate files aligns with S1's default eligible-file cap. The 16,777,216-code-point allowance bounds cumulative parser input; 1,000,000 retained node occurrences and 100,000 retained observations separately cap retained structure and location records. These are configurable starting values without corpus calibration. Aggregate limits accept zero and equality. Exceeding one raises SnapshotBudgetExceeded without publishing a prefix. Size-rejected inputs consume a file slot but zero parser characters. Syntax and traversal failures consume their admitted characters. Retained counts only include completed traversals. ObservationResult exposes the existing traversal's visited_nodes counter with a backwards-compatible default; shared contexts count per occurrence, and the overflow candidate is excluded. Traversal-rejected visits are reported separately.

Sorting F paths uses O(F log F) comparisons; validation scans all decoded text before processing. Single-file checks run again at that public boundary. Traversal scales with AST fields and occurrences inspected. Retained objects include one file outcome per entry plus successful ASTs and observations. Counting occurs before admission to the accumulated result, after constructing the current file's AST and observations. Per-file temporary allocations, S1 source maps and CPython object sizes are additional. Limits do not provide hard in-process CPU, heap or wall-clock containment. There is no index of source snippets.

**Interview preparation.** Why preflight all files? A broken later pairing should abort before parsing earlier files. Which check catches same-path/different-commit input? Why keep syntax failures local? They describe one file. Can a malformed ID be treated the same way? Why sort original paths? Ordering must survive different map insertion orders while preserving case. What happens with differently normalized Unicode paths? Why count nodes and observations separately? A call includes multiple unselected nodes. What is the node count of an empty module? Why discard rejected ASTs? Otherwise retained statistics understate retained structure. What can still allocate before traversal? Why keep skips distinct? S1 can exclude files before S2 sees source. Can S2 infer original Git byte counts from decoded characters? Why require a pinned historical fixture? A clean checkout can hide accidental working-tree reads. Which exact evidence would a later commit change?

**Team integration.** PR #1 remains separate. Dinesh's two non-blocking recommendations await consolidated integration. Kamlesh's review remains deferred. S2.5 final audit needs separate approval.


Further interview prompts: How does aggregate character admission handle syntax errors? The parser received the text, so charge it. What about an oversized file? When may retention limits be zero? When no successful record needs the resource. Can an empty module fit a zero node budget? What makes the limits inclusive? Only strictly greater totals raise. Which budget wins if a completed file exceeds both retention caps? What does the AST root give S3? Definitions in their enclosing syntax context. Which record keeps the pinned path? What can a line citation establish? The source at the pinned site. What evidence can establish execution in a job? Why retain extracted evidence lazily? Callers pay only for the selected sites. What cost repeats across many selections? What distinguishes an internal error? It falls outside expected per-file rejection types and propagates. Why would treating it as syntax mislead retrieval? What distinguishes a valid empty repository from incomplete processing? The first returns a complete zero-file inventory; aggregate exhaustion raises. How would a silent prefix damage evaluation?

**Actual verification.** Used the installed offline Python 3.11.9 virtual environment. The temporary Git fixture committed the mixed-newline Unicode source, made a later commit, dirtied the checkout, then ingested the historical revision through ingest_snapshot. Exact fragment and whole-line assertions passed. An initial run passed 87 focused and 579 total cases. Added a direct single-file test proving that admission at equality succeeds and an excess character rejects before ast.parse. Final results: pytest -q tests/parsing/test_python_ast.py --cov=src.parsing --cov-report=term-missing passed 88 in 2.49 s and covered 236/236 parser statements. pytest -q passed 580 in 31.14 s with zero skips. pytest -q tests/integration/test_shared_contracts.py passed 19 in 0.18 s. Ruff check passed and format --check reported 35 formatted files. Checked the tracked diff and both untracked Python files for whitespace. No test or lint failures occurred. S2.4 is complete locally. No project commit, push or PR change.

## S1 · PR #1 review corrections

Dinesh and Kamlesh each submitted a static COMMENT review with no blocking findings. Neither review was a formal GitHub approval. The local S1 branch, fetched origin branch and published PR #1 head all matched `d7eb0d30169a69aad9168378371e72471a7d5647` before edits.

| Recommendation | Decision and verification |
| --- | --- |
| R1 · Pending | Consolidated integration must pass actual ingestion output to Dinesh’s `chunk_file()` and `validate_chunk()`. This handoff remains unverified. |
| R2 · Complete | Documented the order of checks in `ingest_snapshot()`. After the per-blob size check, a blob exceeding the remaining collection byte budget aborts ingestion before transfer or decoding, including with `skip_unsupported=True`. A regression case uses invalid UTF-8 in the second blob and verifies the fatal code and a single content transfer. |
| R3 · Complete | Discovery budget failures raise `IngestionError` with `discovery_byte_limit` or `discovery_entry_limit`. Invalid listing structure raises `SnapshotIntegrityError` with `malformed_tree_listing`. All three are fatal and remain compatible with `ValueError` handlers. Tests check the codes and distinguish these failures from skippable source errors. |
| R4 · Complete | Ingested a historical Git commit after advancing the branch and changing the index and working tree. The integration test builds shared `SourceEvidence` for billing.py lines 2–4, calls `validate_evidence()` with the returned maps, checks the exact mixed-newline guard and call text, and verifies rejection with the later commit. This establishes static source provenance only. |

**Verification.** The recorded S2 baseline was 580 passing tests. Before the local S2 checkpoint at `d99e01b6497eb6cff3232b3bec13d04e60ee3216`, all 88 parser tests passed with 236/236 parser statements covered. Ruff lint, formatting and staged whitespace checks passed. A secret-pattern scan found no matches in the three checkpoint files. The S2 tree was clean after the commit.

On S1, the full offline suite with ingestion coverage passed all 494 cases in 29.14 s, including the 492 existing cases and two additional regression cases. Coverage was 403/403 ingestion statements. Ruff lint passed, all 33 files passed the format check, and the Git whitespace check passed. The three S1 correction files remain unstaged and uncommitted.

**Consolidated integration check (2026-12-10).** PR #1 was open against `develop`. Its head and the remote feature branch still pointed to `d7eb0d30169a69aad9168378371e72471a7d5647`. The three correction files were unstaged. GitHub reported a clean merge state for that original head, no develop protection, zero check runs and zero commit statuses. The reviews endpoint returned one Copilot COMMENTED record. The two team reviews documented above carry no formal approval. Local and remote `develop` matched `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The corrected working tree passed 494 tests in 33.61 s with 403/403 ingestion statements covered, Ruff lint, format (33 files) and whitespace checks. S1 integration stopped before merge because the corrected head was unpublished. S2 remains on local checkpoint `d99e01b6497eb6cff3232b3bec13d04e60ee3216`. Combined validation and R1 remain pending.

**S1 integration verification.** PR #1 merged as `2d06489e0aa1fdd4252b7d29a4ee242822b7f4f8`, preserving corrected commit `2f5143dc00c3338326d82f84c10bc257c4ac489c`. Local develop matched the remote merge. The full offline suite passed 494 tests in 36.88 s with 403/403 ingestion statements covered. Ruff lint passed and all 33 files passed formatting.

## S2.5 · Parser warning provenance and release verification

The 582-test merged baseline passed, but a separate warnings-enabled probe printed a line from a same-named working-directory file. The formatter received the repository path as a local filename. S2.5 passes a virtual filename to the parser and captures emitted warnings for the duration of the AST call. The returned SourceFile still identifies the pinned repository, commit and path. Normal syntax failures and warnings promoted to syntax errors retain their parser coordinates. Filename-specific warning filters now see the virtual filename.

Python 3.11 warning capture is process-wide. A reentrant lock serializes these parser calls. Other threads emitting warnings during a parse can have them captured, and overlapping external changes to warning configuration require coordination. No linecache entries are installed by S2. Character and traversal limits do not impose hard interpreter CPU or memory bounds.

The consolidated offline suite passed all 585 cases in 40.96 s (582 existing and three regressions). Tests checked a same-named local file, absence of repository-path linecache lookup and stderr output, pinned identity, promoted-warning diagnostic coordinates and restoration of caller warning configuration. Ingestion covered 403/403 statements and parsing covered 240/240. Ruff lint passed, all 35 files passed formatting and whitespace checks passed. The release review covered traversal, source spans, rejection isolation, batch budgets and the historical Git handoff. R1 still requires actual integration with Dinesh. S3 awaits approval.

## S3.1 · Basic symbol extraction

Implemented the private _make_symbol helper in src/parsing/symbols.py on feature/knowledge-graph at 1f812ab84a4127a41199d09be7492d26499e8687. It takes one definition from a trusted S2 tree and its matching SourceFile. ClassDef accepts CLASS. FunctionDef and AsyncFunctionDef accept FUNCTION or METHOD. The caller supplies the lexical classification and qualified name. SourceLocation validates the inclusive definition lines, and validate_location checks the file bound. Starting at the definition keyword excludes preceding decorators. The shared symbol_id_for and CodeSymbol contracts derive and validate identity. The helper uses only in-memory records.

The caller owns the node-to-file pairing. Valid line numbers alone cannot prove that an AST belongs to a snapshot. Scope traversal, parent discovery and repository completeness remain for later milestones. S3.2 awaits approval.

Added tests/parsing/test_symbols.py. The focused offline run passed 21 cases in 0.23 s. The full offline run passed 606 cases in 52.56 s, including all 585 existing cases. Statement coverage was 16/16 for symbols, 240/240 for the AST parser and 403/403 for ingestion. Ruff lint passed and all 37 files passed formatting. Whitespace checks covered the tracked log and both new Python files. Verification used the existing Python 3.11.9 environment with uv offline, synchronization disabled and environment-file loading disabled.

## S3.2 · Scope-aware extraction from one observed file

On feature/knowledge-graph at 1f812ab84a4127a41199d09be7492d26499e8687, extended the uncommitted S3.1 symbol module and tests. extract_file_symbols consumes a successful S2 ObservationResult. A stack of lazy child iterators follows AST field/list preorder. A definition passes its symbol as the lexical parent only through its body field. Other children retain the enclosing parent, including decorators visited after a body. Compound statements preserve scope through every branch. Functions directly inside class scope become methods. A local function inside a method takes FUNCTION and the method's dotted name as its prefix.

The walk checks its visit ceiling before processing each node. Observed kinds and coordinates must match S2 in order, with exact final visit and observation counts. Each matched definition yields one validated symbol through _make_symbol. Duplicate IDs or integrity failures raise before the caller receives a tuple. Source files are never reopened. Inputs must come from a trusted S2 producer and the retained AST must remain unmodified. For example, S2 observations lack names, so a name-only mutation can pass structural checks. The output describes static definitions within one file.

Focused symbol tests passed 37 cases in 0.32 s. The full offline pytest run passed all 622 cases in 53.91 s, including the 606 existing cases and 16 new ones. Coverage reached 75/75 symbol, 240/240 AST parser and 403/403 ingestion statements. Ruff initially flagged an extra blank line in the import block. Applied its scoped fix, then lint passed and format verified all 37 files. Whitespace checks covered the tracked log and both untracked Python files. S3.3 awaits approval.

## S3.3 · Symbol identity and historical source provenance

Added three regressions in tests/parsing/test_symbols.py. The existing extractor and shared contracts satisfied the milestone. A temporary Git repository contains two files with the same two Python-normalized definition names at different lines. After a second commit and a dirty working-tree edit, real S1 ingestion and S2 parsing fed S3 the two pinned revisions. Extraction replay produced stable IDs and all eight combinations of line, path and revision were distinct.

The shared graph validator resolved each tested symbol node to its pinned file. Source readback preserved the original U+212A Kelvin sign, lone CR, LF and CRLF, excluded the preceding decorator, and preserved an unterminated final line. The later revision returned its own changed literal. Wrong-revision span reads, graph lookups in another revision's file map, and out-of-bounds end lines at both handoffs raised as expected. The symbol ID excludes the end line, so validating location against the file remains necessary. These checks assume trusted S1 maps and an unmodified S2 AST. S2 observations omit definition names and cannot detect a name-only AST mutation.

The single full offline pytest run passed 625 cases in 54.82 s, preserving all 622 prior tests. Coverage was 75/75 symbol, 240/240 AST parser and 403/403 ingestion statements. Ruff initially flagged two test dictionary constructors. Replaced them with literals. Final lint passed, all 37 files passed formatting, and whitespace checks passed for the tracked log and untracked Python files. S3.4 awaits approval.

## S3.4 · Repository-level symbol extraction

extract_snapshot_symbols consumes one trusted S2 batch. It validates pinned revision and file identity, reconciles successful and rejected inventories with S2 counts, and checks for duplicate or overlapping paths and symbol IDs. Successful files reuse extract_file_symbols in S2 path order. Its preorder determines each file's index order. A frozen SnapshotSymbols exposes the finished index through a read-only mapping and preserves successful zero-symbol files, rejected records and both categories of skip. An integrity failure raises before a result is returned.

S3 traverses only retained successful trees within their recorded visit counts. Symbols are bounded in number by retained observations. Besides the S2 input, storage grows with file and skip counts, indexed symbols, total qualified-name length and active traversal depth. These counts do not impose a hard memory ceiling. The original S2 policy and source texts are absent from SnapshotParseResult, so S3 cannot independently replay character admission or authenticate the retained AST. Name-only mutations can escape the structural checks. Extraction describes definitions in successfully observed files.

Added five tests covering historical Git ingestion through repository extraction, order and replay, read-only access, mixed successes/rejections/skips, empty input, collision failure and malformed batches. The consolidated offline run passed 630 tests in 49.59 s, preserving the 625-test baseline. Coverage was 156/156 symbol, 240/240 AST parser and 403/403 ingestion statements. Ruff initially flagged import order and the exception type for an unsupported rejection record. Corrected both. Final Ruff lint and formatting passed across 37 files. Whitespace checks passed for the tracked log and both untracked Python files.

## S3.5A.1 · Size-rejection integrity correction

The S3 batch check accepted InputSizeExceeded based on the record type and visit count alone. The correction requires strict integer fields and 0 <= max_characters < characters. A contradiction raises ValueError before the batch result is returned. This check uses only the supplied record. Eleven regression cases cover below-limit, equal-limit, above-limit and zero-limit boundaries, negative and non-integer values including booleans, preservation of valid rejections, and failure after an earlier successful file.

The single offline suite passed 641 tests in 33.30 s, including the 630 existing cases. Coverage was 159/159 symbol, 240/240 AST parser and 403/403 ingestion statements. Ruff lint and formatting passed for 37 files.

A separate in-memory probe found an adjacent traversal-rejection blocker. S3 accepted max_nodes=10 after one visit, max_depth=10 after one visit, and an unknown budget name. S2 produces a node-limit rejection at exactly the limit and a depth-limit rejection only after visiting at least the allowed depth. Its budget names are max_nodes and max_depth and its limits are positive integers. Traversal validation remains outside this correction. S3 publication is pending.

## S3.5A.2 · Traversal rejection integrity

The previous batch check validated the rejection class and a nonnegative visit count, then accepted the supplied budget name, limit and visit relationship. The parser-local rejection check now mirrors S2. The module is depth one. S2 examines a candidate before counting it and checks the node limit first. A node rejection requires exactly limit counted visits. A depth rejection requires at least limit counted visits because its ancestors were visited. Earlier sibling subtrees can increase that count. At depth limit one only the root can have been visited. Limits must be positive strict integers, and visits must be strict integers. An empty file has only a module and cannot cause traversal rejection.

Syntax and size rejections require zero visits. Size counts retain their strict inequality and must be compatible with the physical line count. Syntax diagnostics require a nonempty string kind and integer or absent coordinates, preserving the parser's reported positions verbatim. Validation and counting use the same rejection category. All validation precedes returning the batch. These checks establish internal consistency only. The rejected tree, source text and companion traversal limit are unavailable at this handoff.

The offline focused symbol suite passed 80 tests in 1.86 s. The single consolidated run passed 665 in 31.29 s, preserving the 641-test baseline and adding 24 regression cases. Coverage was 179/179 symbols, 240/240 AST parser and 403/403 ingestion. Cases included genuine S2 node/depth rejections, exact boundaries, sibling visits, node-limit precedence, malformed records and atomic failure after successful files. Ruff lint and formatting passed for all 37 files. Publication awaits separate approval.

## S3.5D.2A · R5 isolated parser worker

Baseline was a clean feature/knowledge-graph at 97e1be6ddc7804708f8b340eb401f400b41a8a34. R5 replaces the parent warning context and parser lock with a standard-library worker. The standalone and snapshot interfaces and result types are unchanged. Source metadata, physical lines, admission, and admitted-text checks precede dispatch. Each standalone admitted parse owns a worker. A snapshot opens a worker lazily and reuses it sequentially. The worker launches via sys.executable with -I -S -B, an absolute trusted script, shell=False, the trusted script directory as cwd, and an allowlisted environment (SystemRoot on Windows). No repository path or source is supplied on the command line. Compiler warnings are suppressed only inside the worker. It parses pinned text with a virtual filename and the 3.11 grammar. Genuine syntax errors return only the class and parser coordinates. Prior tests that expected a caller error filter to change the result were updated to require a stable AST and unchanged caller warning routing.

Protocol CVA1 uses an eight-byte version/length header. Requests carry at most 4 MiB of UTF-8 source; replies carry at most 32 MiB, with declared lengths checked before pipe reads. A flat table of JSON node records avoids recursive tree serialization. Reverse-order reconstruction validates builtin concrete AST types, field arity and ASDL field types, positions, child references and the module root. Tagged hexadecimal values preserve bytes, large integers, floats and complex components; Ellipsis has its own tag. Shared operator/context instances are retained within the reconstructed module. No source is regenerated, imported or executed. A dedicated pipe I/O thread permits the caller to time out blocked reads and writes. The per-request deadline is 15 seconds, also checked during reconstruction. Successful shutdown closes stdin and waits up to 2 seconds; failure cleanup kills a live worker and waits up to 5 seconds before closing pipes. Stderr is discarded. Crash, malformed protocol, overflow and timeout are operational failures. OS process creation, individual decoding operations and memory use do not have hard real-time or memory guarantees. Isolation is a warning and import boundary, not a security sandbox. The additional transport ceilings can reject otherwise character-admissible files.

On Windows CPython 3.11.9, final focused parser tests passed 107/107 in 13.01 s; focused symbol tests passed 80/80 in 11.04 s. Tests covered all three caller warning filters, a synchronized unrelated thread, safe launch settings, same-named local source, redacted syntax diagnostics, byte coordinates, Unicode and mixed newlines, unusual constants, a 1,200-unary-operator expression, 4,096 statements, worker reuse, malformed/oversized replies, crash, read and blocked-write timeouts and cleanup. An independent Windows process-handle probe observed the underlying interpreter exit after its venv launcher was killed. Ruff initially flagged an unbounded-cache spelling and a broad exception handler; both were corrected. Final lint and format checks passed across 38 files.

Timing used one warm-up and the median of five measured calls per configuration, on synthetic text with 10 functions, 20 lines, 370 ASCII characters and 91 AST occurrences per file. A standalone call including startup and shutdown took 134.143 ms; an eight-file snapshot with one worker took 138.183 ms. The same workload with direct in-process ast.parse substituted at the worker boundary took 0.065 ms and 1.201 ms respectively. These are local wall-clock observations, not throughput guarantees. R7 and the consolidated suite remain deferred.

## S3.5D.2B · Summary integrity and S1/S2 trust boundary

S3 now derives the minimum admitted decoded-character count from successful files and syntax/traversal rejections by summing their physical line counts. It excludes size rejections and discovery/content skips. The summary must be a strict nonnegative integer at least this large. If the minimum is zero, only zero is valid. A syntax rejection requires a nonempty file. A successful empty file remains valid. Under S2 traversal semantics the empty AST has only its module root, so with positive limits it cannot be traversal-rejected; S3 rejects a contradictory empty-file traversal record. This lower bound does not authenticate the exact character total because S3 receives no source text.

Parser, evidence and symbol extractor docstrings now tell callers to retain original S1 maps with the unmodified S2 result. Matching metadata cannot detect same-line-count source substitution. S2 observations omit names, so name-only AST mutation can pass structural checks. Independently transported records need content binding, and static symbols do not establish runtime execution.

R7 regression tests cover under-count, exact minimum, plausible greater count, zero minimum, invalid types including booleans, empty successes, size-only content, syntax rejection on an empty file, impossible traversal rejection of an empty file, and atomic failure with a prior successful entry. The focused offline symbol suite passed 94 tests; `symbols.py` coverage was 190/190 (100%). Ruff lint, formatting and whitespace checks passed. The consolidated suite and larger performance benchmark remain deferred to S3.5D.2C. R5 worker and parser tests were preserved and not rerun in this milestone. Remaining limitation: absent original source text prevents exact admission-total verification; matching metadata also cannot bind independently transported AST and source records.

## S3.5D.2C · Consolidated regression and performance verification

At HEAD 97e1be6ddc7804708f8b340eb401f400b41a8a34, the single offline repository run passed 695/695 tests (no failures, skips, xfails or deselections). Shared contract integration tests were included and passed. Coverage: ingestion 403/403 (100%), `python_ast.py` 241/241 (100%), symbols 190/190 (100%), measured aggregate 998/1058 (94%); the worker module reported 164/224 (73%) in the parent process. The isolated child process was not coverage-instrumented, so this module percentage is not subprocess execution coverage. Ruff lint and format checks passed; `git diff --check` passed.

Windows 10, CPython 3.11.9 performance measurements used the median of three timed calls after one warmup, temporary synthetic source, and equivalent in-process references that retained source validation, AST parse, traversal, and batch aggregation while replacing worker IPC with direct `ast.parse`. Small file: 449 characters, 29 lines, 91 AST nodes; standalone isolated 148.670 ms versus reference 0.130 ms (1143.62x). Snapshot 1 file: 449 characters/91 nodes, 143.904 versus 0.204 ms (705.41x). Snapshot 10 files: 4,490 characters/910 nodes, 150.650 versus 1.744 ms (86.38x). Snapshot 100 files: 44,900 characters/9,100 nodes, 362.678 versus 42.235 ms (8.59x). Snapshot parsing starts one worker and reuses it sequentially. Larger standalone file: 48,779 characters, 2,999 lines, 9,001 AST nodes; isolated 325.009 ms versus reference 19.467 ms (16.70x). Every workload stayed within configured file, character, node and aggregate budgets. These local timings are not resource guarantees. No analyzed source was executed.

The consolidated suite covered historical pinned Git provenance, Unicode and mixed line endings, caller warning-filter independence, unrelated-thread warning routing, worker crash/timeout/malformed and oversized protocol cases, deterministic AST reconstruction, symbol scopes and duplicate rejection, R7 summary boundaries, and documented R8 trust limits. No implementation or limit changes were made for the benchmark. Child-worker coverage, hard CPU/memory guarantees, exact admission authentication without source text, and stronger binding for independently transported AST/source records remain limitations.

## S3.5D.3 · Final audit and conditional publication

Final audit began on feature/knowledge-graph at 97e1be6ddc7804708f8b340eb401f400b41a8a34 with an empty index and only the six approved working-tree paths. The production and test files match the accepted S3.5D.2C state; only this audit entry was added afterward. R5 remains on the dedicated isolated worker path; R7 enforces the strict admitted-character lower bound and zero-line syntax rejection; R8 continues to state the source/AST trust boundary and that static symbols do not prove execution. Reported worker and aggregate coverage explicitly exclude subprocess execution. No schema or dependency paths changed. The scoped credential-pattern scan over all six approved files, including the untracked worker, found no matches; `.env` was not read. PR #2 was verified open with `develop` as base. Ruff lint, formatting and staged whitespace checks are recorded at publication.


## S2-HF1 · Windows AST worker filesystem isolation

A Windows team member reproduced five cache files (1,039,108 bytes total) under a literal %SystemDrive% directory with the previous worker environment. Six local probes produced no files. Verification of the exact artifact on the reporting machine remains pending.

Each worker now uses a private temporary working directory outside the project. Snapshot parsing reuses the directory and process sequentially. Windows children receive SystemRoot, SystemDrive and ProgramData plus private TEMP and TMP paths. The absolute script path, isolated interpreter flags, warning policy, protocol and deadlines are preserved. Cleanup follows worker termination and reaping. This change addresses relative writes and does not provide OS-level containment.

Regression tests exercise the launch allowlist, startup and exchange failures, cleanup, snapshot reuse and a synthetic relative cache write. On the reporting machine, repeat the original disposable-directory reproduction and the corrected launch, comparing filenames, sizes and checkout status without opening cache databases.


## S2-HF1.4A Exceptional cleanup correction

The reported Windows WinError 32 did not reproduce locally. All seven original fault variants passed before correction. Inspection confirmed that failed directory removal lost its retained owner reference and exceptional exit suppressed the secondary error. The outstanding handle owner remains unknown.

Cleanup now terminates and reaps the process, joins the executor, closes owned pipes, and then removes the private directory. Successful removal clears the directory reference. Failed removal retains it for a later explicit cleanup attempt. Windows sharing and lock violations (32 and 33) receive up to four attempts with delays of 0.05, 0.10 and 0.15 seconds, totaling 0.30 seconds. Other filesystem errors fail immediately. This retry happens after resource release and outside the request deadline. Persistent failure is sanitized. An active primary exception receives a sanitized secondary-cleanup note, including startup errors subsequently translated to ParserWorkerError. Normal exit raises ParserWorkerError on permanent cleanup failure.

Five new deterministic cases cover transient sharing/lock failures, persistent sharing failure, immediate failure for another permission error, primary exception identity and secondary notes, retained ownership and repeat cleanup, and normal-exit failure reporting. Mocks do not establish the actual Windows handle owner.

Python 3.11.9 imported the worker from this isolated worktree. Focused parser/worker tests passed 123, the full isolated suite passed 711 (706 plus five new cases), and shared integration passed 19. Every verification command exited 0. Ruff lint, formatting (38 files) and whitespace checks passed. Coverage measured ingestion 403/403, parser 241/241, symbols 190/190 and worker parent process 237/308 (77%), totaling 1071/1142 (94%). Worker subprocess execution coverage was not measured. No reported cache artifact directory was present in either checkout. All seven original development worktree hashes matched their recorded pre-task values. Kamlesh must rerun the previously failing fault variants and confirm directory removal on the affected Windows host.


## S2-HF1.4C Test teardown correction

The persistent-cleanup fault test now calls the worker's bounded cleanup from its finally block after the cleanup mock is restored. The retained directory owner is preserved, along with primary exception identity, sanitized secondary reporting and exact mocked attempt counts. Production files are unchanged.

Python 3.11.9 verification passed both affected variants (2), all worker fault variants (7), the parser file (123), the full isolated offline suite (711) and shared integration (19). All processes exited 0. Ruff lint, formatting (38 files) and whitespace checks passed. No reported cache artifact directory appeared. All seven original development file SHA-256 hashes match their recorded values. Kamlesh's rerun of this commit on the reporting machine remains pending.
