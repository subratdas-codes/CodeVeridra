# CodeVeridra AI — Project Memory

## Project Identity

- Session reference: pjrag
- Project: CodeVeridra AI
- Domain: AI Engineering, LLM, Advanced Graph RAG
- Objective: Condition-Aware, Evidence-Verified and Self-Correcting Graph RAG for Software Repository Intelligence.1
- Core innovation: Execution Evidence Recovery Engine (EERE).
- Repository: https://github.com/subratdas-codes/CodeVeridra

## Team and Branch Ownership

- Subrat Das — Member 1 — feature/knowledge-graph
- Dinesh Behera — Member 2 — feature/retrieval-pipeline
- Kamlesh Nayak — Member 3 — feature/eere-evaluation
- develop — Shared foundation and integration
- main — Stable releases

## Development Environment

- Operating system: Windows
- Editor: VS Code
- Language: Python 3.11.9
- Package manager: uv
- Version control: Git and GitHub
- AI coding assistant: Codex

## Checkpoint — 7 December 2026

### Completed and verified

- GitHub repository created.
- Five branches created.
- Python virtual environment configured.
- Project directory structure initialized.
- Initial foundation committed and pushed.
- Initial repository commit: 56ca862.
- First foundation commit: 8975886.
- Runtime dependencies installed: Pydantic, Pydantic Settings, Python dotenv.
- Development dependencies installed: Pytest, Pytest-cov, Ruff.
- Python version pinned to 3.11.9.
- uv synchronization successful.
- .env and .venv confirmed ignored by Git.
- .env.example confirmed not ignored.

### Pending verification

- Additional project-specific .gitignore rules.
- Contents of .env.example.
- Central configuration module: src/config/settings.py.
- Newly installed dependencies not yet committed.

### Next tasks

1. Codex read-only foundation audit.
2. Central configuration implementation.
3. Shared Pydantic schemas.
4. Foundation tests.
5. AGENTS.md.
6. Individual member master prompts.
7. Foundation commit and push.
8. Synchronize all feature branches.
9. Start individual module development.

## Development Rules

- Learn theory before implementation.
- Understand every generated code module.
- Use free resources and avoid unnecessary full-stack development.
- Never commit API keys.
- Test before committing.
- Document engineering decisions and errors.
- Record Codex prompts and verified results.
- Clearly distinguish planned capabilities from implemented capabilities.
- Update this file after every verified milestone.
- Explicitly confirm the correct Git branch before starting individual member tasks.

## Foundation Audit 01 — 7 December 2026

The read-only audit found `develop` and the local `origin/develop` reference at `8975886`. The repository began at `56ca862`, where `main` and all three feature branches still pointed. The earlier checkpoint records progress as it stood before the audit.

- The shared source packages and project directories existed. The virtual environment ran Python 3.11.9, matching `.python-version`. The three runtime and three development dependencies matched their versions in `uv.lock`.
- `pyproject.toml` and `uv.lock` had unstaged changes. The template, Python pin, project memory, and settings module were untracked.
- Git ignored `.env` and `.venv/` and allowed `.env.example`. It also allowed sensitive variants such as `.env.local` and `.env.production`.
- The template contained blank Gemini and Groq key fields. Its defaults matched the implementation: Gemini, `sentence-transformers/all-MiniLM-L6-v2`, five retrieval results, three recovery attempts, and INFO logging.
- Central settings already worked. The schemas package was empty, the tests directory contained only a placeholder, and the repository had no `AGENTS.md`.

## Codex Prompt 02 — Configuration security and testing

Subrat Das approved this shared milestone on `develop`. The central settings implementation passed the checks below on 7 December 2026.

### Files and engineering decisions

- Updated `.gitignore` to ignore `.env.*` and allow `.env.example`. Downloaded data under `data/` is ignored except for the tracked `data/.gitkeep`. The root directories `vector_indexes/` and `graph_artifacts/` cover generated outputs of any format. The `*.faiss` and `*.graphml` rules also cover those formats outside the output directories. Existing rules already covered Python caches, virtual environments, pytest, Ruff, coverage output, and log files.
- Created `tests/test_settings.py`. Before each test, pytest removes environment variables matching settings fields and disables the configured dotenv file. It restores those settings afterward. Each test starts and ends with an empty settings cache so results are independent of order. The file-loading case uses a temporary file and synthetic environment values. The masking case uses invented credentials.
- Updated `pyproject.toml` with pytest's `pythonpath = ["."]`. The first requested pytest command stopped at collection with `ModuleNotFoundError: No module named 'src'`. Adding the repository root lets the pytest command import the existing source tree without installing the project.
- Formatted `src/config/settings.py` after Ruff reported I001 for spacing after imports and identified additional formatting differences. The change affected blank lines and wrapping only. The tests found no settings behavior requiring correction.
- Updated `docs/PROJECT_MEMORY.md` with the audit, commit history correction, verification results, and outstanding work.

### Commands and verified results

The uv commands used the existing environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1`, and `UV_NO_ENV_FILE=1` to prevent dependency installation, network access by uv, and dotenv loading by uv.

| Command | Result |
| --- | --- |
| `git branch --show-current` and `git --no-optional-locks status --short --branch` | Confirmed `develop` and recorded the working tree. |
| `git check-ignore --no-index -q -- <path>` | All 18 expected ignored paths and both exceptions passed. The exceptions were `.env.example` and `data/.gitkeep`. |
| `git ls-files -- .env '.env.*' data/.gitkeep` | Only `data/.gitkeep` was tracked among these paths. |
| `uv run pytest tests/test_settings.py -v` | 19 passed in 0.35 seconds on the final run. |
| `uv run pytest --cov=src.config --cov-report=term-missing` | 19 passed in 0.54 seconds. All 18 executable statements in `src.config` ran, with zero missing. |
| `uv run ruff check --fix src/config/settings.py` and `uv run ruff format src/config/settings.py tests/test_settings.py` | Fixed the reported import spacing and formatted the two named files. |
| `uv run ruff check src/config tests` | All checks passed on the final run. |
| `uv run ruff format --check src/config tests` | All three files passed on the final run. |

The 19 cases cover default values, both supported providers and an invalid provider, zero and negative retrieval limits, recovery boundaries 0 and 10 and invalid values -1 and 11, all five supported log levels and one invalid level, masking of both API keys, environment loading and precedence, and cache reuse and refresh. The real `.env` stayed unopened. The tests made no external API calls.

### Remaining work

Review this uncommitted milestone. The next implementation task on `develop` is to agree on shared Pydantic schemas and add tests for them. Repository instructions (`AGENTS.md`), individual member prompts, a reviewed foundation commit and push, feature-branch synchronization, and individual module development remain pending.

## Repository identity and source locations

Subrat approved the eight-file architecture in Codex Design Review 03. The first implementation on `develop` adds `src/schemas/repository.py` and its synthetic contract tests in `tests/schemas/test_repository.py`. The other seven schema modules remain planned.

A `CommitRef` pins a repository to a full lowercase Git commit ID (40 or 64 hex characters). A `SourceFile` preserves the exact relative POSIX path, including case and Unicode. Its ID is the first 32 lowercase hex characters of the SHA-256 digest of the compact UTF-8 JSON array `["file", repo_id, commit, path]`, with Unicode emitted directly. The line count describes the snapshot and is excluded from the identity. All three models reject extra fields and are immutable after validation.

```python
from src.schemas.repository import CommitRef, SourceFile, SourceLocation, validate_location

revision = CommitRef(repo_id="demo/payments", commit="1" * 40)
path = "src/Café/Δ.py"
source = SourceFile(file_id=revision.file_id_for(path), revision=revision, path=path, line_count=3)
location = SourceLocation(file_id=source.file_id, start_line=2, end_line=3)
validate_location(location, source)
```

Ingestion can use `revision.file_id_for(path)` to compute the ID. When another module loads a file record, `SourceFile` independently recomputes the expected ID and rejects a mismatch. A collection storing several records must check for collisions by comparing the repository, commit, and path of records sharing an ID before replacing any entry.

Line ranges are one-based and inclusive. `SourceLocation` checks that both lines are positive integers and in order. At handoff, `validate_location` also checks the file ID and the file's last line. It raises `ValueError` on a mismatch or out-of-bounds range. A zero-line file can be recorded but cannot be cited.

| Verification command | Result |
| --- | --- |
| `uv run pytest tests/schemas/test_repository.py` | 62 repository contract cases passed. The Unicode example above produced `b918bbb5ecfb5362948a5ed1e721bcdc`, matching an independent .NET SHA-256 calculation. |
| `uv run pytest --cov=src.schemas.repository --cov-report=term-missing` | All 81 tests passed, including the 19 existing configuration cases. All 49 executable statements in the repository schema ran. |
| `uv run ruff check src/schemas tests/schemas` | All checks passed. |
| `uv run ruff format --check src/schemas tests/schemas` | All three files passed. |

## Code symbols, execution conditions, and graph relationships

The next shared foundation milestone on `develop` implements `src/schemas/code.py` and `src/schemas/graph.py` from Design Review 03. `symbol_id_for(location, kind, qualified_name)` uses the existing identity helper with `["symbol", file_id, kind, qualified_name, start_line]`. Every `CodeSymbol` verifies its ID on input. Repeated definitions on different lines have different IDs. A condition stores the original expression as text and identifies its true or false branch.

`GraphRelationship` represents one source occurrence. A resolved reference selects one target, an uncertain reference lists one or more distinct candidates, and an unresolved reference retains the original target text. Guards are listed outermost first. An empty list records that no guards were supplied. Source analysis alone cannot establish that a call ran.

### Handoff to graph construction

- Index validated files, symbols, and nodes by their IDs. Check for ID collisions before inserting records into a mapping. Once a duplicate key is overwritten, a handoff check cannot recover the earlier record.
- Call `validate_node(node, files=files, symbols=symbols)` for nodes, including isolated nodes. It verifies the backing record and symbol bounds and returns the containing file.
- Call `validate_relationship(edge, nodes=nodes, files=files, symbols=symbols)` for every occurrence. It checks the source, selected target or every candidate, repository and commit, and the file and bounds of every site and guard. Both file and symbol scopes can define, call, and import in Python. A definition points to a symbol in the same file. Calls point to symbols, including class constructors represented by a class symbol. Imports can point to a module file or an imported symbol.
- The parser supplies lexical ownership, the original expression, and the outermost-first guard order from the AST. Line ranges alone cannot establish lexical nesting or confirm a target binding. The builder must keep a sequence of occurrences and preserve parser traversal order, including repeated identical records for calls on one line. Within that sequence the list position distinguishes them. These line-level contracts do not carry column coordinates.

### Verification

| Command | Result |
| --- | --- |
| `uv run pytest tests/schemas/test_code.py tests/schemas/test_graph.py -q` | 52 passed (14 code and 38 graph cases), including a JSON round trip retaining two identical same-line calls. |
| `uv run pytest --cov=src.schemas --cov-report=term-missing` | 133 passed, including all 81 earlier tests. Schema statement coverage was 153/153, with 29/29 in `code.py` and 75/75 in `graph.py`. |
| `uv run ruff check src tests` and `uv run ruff format --check src tests` | Lint passed and all 19 files passed the format check. |

The remaining proposed schema files cover retrieval, evidence, generation, recovery, and evaluation.

## Codex Prompt 06 — Retrieval, evidence, and generation contracts

Subrat approved these three shared schema modules on `develop`. This milestone implements the records and handoff checks from Design Review 03. All verification used synthetic source text and the existing local environment.

### Contracts and handoffs

- `CodeChunk` covers one inclusive range. `chunk_id_for` hashes `["chunk", file_id, start_line, end_line, chunker_version]` with the shared SHA-256 helper. `validate_chunk` compares the entire string with the selected lines. Changing indentation, trailing spaces, or a line terminator changes the result of that comparison.
- `SourceEvidence` identifies a citable span. `evidence_id_for` hashes `["evidence", file_id, start_line, end_line]`. A second search for those same lines at the same commit produces the same citation ID. Both models recompute their IDs during validation.
- `read_source_span` in `repository.py` serves both contracts. The caller supplies the expected `CommitRef`, files keyed by version-specific ID, and decoded full source texts keyed the same way. It checks the file ID, revision, one-based inclusive bounds, availability, and full line count. LF, CRLF, and CR each delimit a line. The slice keeps the original terminator on every selected line that had one. A terminal newline adds no extra line. Ingestion must preserve original line endings during decoding.
- `RetrievalResult` carries a query UUID, run UUID, chunk ID, method, scorer, rank, and optional raw score. `RetrievalMethod` supports `bm25`, `cosine`, `graph`, `reranker`, and `rrf`. Rank 1 is best in its run. Cosine accepts the full interval from -1 to 1. Only graph results may omit a score. All supplied scores must be finite numbers. Each scorer defines its own scale.
- `validate_retrieval_runs` checks known chunk IDs, unique ranks and chunks per run, and consistent query, method, and scorer. Pass all records to be checked together, including records from different pages of the same run. Allocate a fresh run UUID for each stage, including repeated stages using the same scorer. Raw scores remain attached to their own ranked lists.
- `UserQuery` pins a question to a revision. `GeneratedAnswer` preserves an ordered, nonempty list of `AnswerClaim` records. Each claim may cite distinct evidence IDs or carry an empty list. Empty citations can express uncertainty. `validate_answer` checks the query ID and resolves every citation via `validate_evidence`. Supply `previous_answer` when handing off a revision so the validator can check the same query and a new answer UUID.

### Example serialized records

These JSON objects follow the synthetic integration test from the pinned query through a graph retrieval result to two answer claims. The citation narrows the four-line chunk to the guard and call on lines 2–3. The property names at the top group the examples for reading.

```json
{
  "query": {
    "query_id": "00000000-0000-0000-0000-000000000001",
    "revision": {"repo_id": "demo/payments", "commit": "1111111111111111111111111111111111111111"},
    "text": "What guards send()?"
  },
  "chunk": {
    "chunk_id": "dc5387d680c18bdabf73efb6601897c9",
    "location": {"file_id": "8f2f83a15279ff98a7578b9a66b5a9fc", "start_line": 1, "end_line": 4},
    "text": "def charge(ready):\r\n\tif ready:\n\t\tsend()  \r# EOF",
    "chunker_version": "lines-v1"
  },
  "result": {
    "query_id": "00000000-0000-0000-0000-000000000001",
    "run_id": "00000000-0000-0000-0000-000000000002",
    "chunk_id": "dc5387d680c18bdabf73efb6601897c9",
    "method": "graph", "scorer": "call-site-v1", "rank": 1, "raw_score": null
  },
  "evidence": {
    "evidence_id": "7d3952d4531028dcc30e7d5ef012c57c",
    "location": {"file_id": "8f2f83a15279ff98a7578b9a66b5a9fc", "start_line": 2, "end_line": 3}
  },
  "answer": {
    "answer_id": "00000000-0000-0000-0000-000000000003",
    "query_id": "00000000-0000-0000-0000-000000000001",
    "claims": [
      {"text": "The call is guarded by ready.", "evidence_ids": ["7d3952d4531028dcc30e7d5ef012c57c"]},
      {"text": "Whether the call ran is unknown.", "evidence_ids": []}
    ]
  }
}
```

### Files and verification

Created `src/schemas/retrieval.py`, `src/schemas/evidence.py`, and `src/schemas/generation.py`, plus `tests/schemas/test_retrieval.py`, `tests/schemas/test_evidence.py`, `tests/schemas/test_generation.py`, and their shared synthetic fixture in `tests/schemas/conftest.py`. Updated `src/schemas/repository.py` with the shared span reader and appended this entry to `docs/PROJECT_MEMORY.md`.

Verified the branch with `git branch --show-current` and the working tree with `git --no-optional-locks status --short --branch --untracked-files=all`. Ran `uv run ruff format` on the eight Python files touched above. All uv commands used `UV_NO_SYNC=1`, `UV_OFFLINE=1`, and `UV_NO_ENV_FILE=1`.

| Verification command | Actual result |
| --- | --- |
| `uv run pytest tests/schemas/test_retrieval.py tests/schemas/test_evidence.py tests/schemas/test_generation.py -v` | 87 passed (51 retrieval, 14 evidence, 22 generation). |
| `uv run pytest -v` | 220 passed, including all 133 earlier cases. |
| `uv run pytest --cov=src.config --cov=src.schemas --cov-report=term-missing` | 220 passed. All 310 statements ran, with zero missing. Retrieval covered 65/65, evidence 17/17, and generation 40/40. |
| `uv run ruff check src tests` | All checks passed. |
| `uv run ruff format --check src tests` | All 26 files passed. |

### Known limits and remaining work

The span check trusts ingestion to supply the decoded contents of the pinned Git file. The file ID identifies repository, commit, and path; it is independent of the file bytes. Checking a citation establishes that the lines are available. Claim support still needs review, and a statement about a specific execution needs run evidence. Retrieval runs with identical metadata require distinct IDs from their producer. Persistence must enforce ID uniqueness across the complete answer history.

The next shared schema milestones are recovery/EERE obligations and evaluation. Retrieval algorithms, model calls, evidence verification, and individual member implementations remain pending.

## Codex Prompt 07 — EERE and evaluation contracts

This milestone completes the eight schema modules approved in Design Review 03 on `develop`.

### Recovery records and handoff

- `EvidenceObligation` ties a requirement and optional source anchor to a query. `ObligationKind` covers `source_definition`, `call_target`, `branch_condition`, and `runtime_observation`. An obligation can exist before any evidence is found.
- `RecoveryAttempt` records a target, a strict positive attempt number, and distinct found evidence IDs. `RecoveryAction` permits `read_source`, `follow_graph`, `search_chunks`, and `check_run_record`. Attempts must appear in order, numbered consecutively from one. A later attempt can rediscover the same evidence.
- `RecoveryResult` records the obligation ID, attempt history, supporting IDs, and an optional explanation. `EvidenceStatus` is `satisfied` when the producer reports support and supplies at least one distinct supporting ID. Use `missing` for evidence still sought and `unavailable` when a necessary source cannot be accessed. Both open statuses require a reason and an empty supporting list. Partial finds stay in the attempt history.
- `validate_obligation` checks the query ID and validates anchor identity, bounds, repository, and commit against file metadata. This permits an anchor even when the file text is unavailable. `validate_recovery_result` also checks the obligation ID, revalidates mutable lists, and resolves both found and supporting IDs through the existing source evidence validator. Referenced evidence must be readable at the query's pinned snapshot.
- The caller passes its configured `max_recovery_attempts` explicitly. Settings owns the project range of 0 through 10. The handoff requires a nonnegative integer and checks the number of attempts in this obligation's result. A budget of zero permits an open result or direct satisfaction from existing evidence with no recorded attempts.
- The current evidence type describes static source lines. The handoff rejects a satisfied runtime observation even if an attempt says `check_run_record`. Semantic verification of claim support, detection of repeated attempts that make no progress, and decisions to continue or terminate recovery belong to the future EERE workflow.

### Evaluation records

`EvaluationResult` identifies the answer version, `MetricKind`, and evaluation protocol. For `citation_support_rate`, divide supported cited claims by cited claims assessed. For `obligation_resolution_rate`, divide satisfied obligations by total obligations assessed. Store the protocol identifier and counts so the calculation can be reproduced.

Counts must be supplied together as nonnegative integers, with `passed <= total`. The read-only `rate` property derives a fraction in [0, 1]. Measured counts of 0/3 yield 0.0. Unmeasured counts and a zero denominator both yield `None` and require a reason. JSON keeps the counts and reason; an input score or rate is rejected. The schema records assessments supplied by a reviewer or future evaluator.

### Example serialized records

The examples use the synthetic billing snapshot from Prompt 06. The source span identifies the call site; the run record needed for this obligation is unavailable. The evaluation example records that review has not begun.

```json
{
  "obligation": {
    "obligation_id": "00000000-0000-0000-0000-000000000004",
    "query_id": "00000000-0000-0000-0000-000000000001",
    "requirement": "Establish whether the last job reached send().",
    "kind": "runtime_observation",
    "anchor": {"file_id": "8f2f83a15279ff98a7578b9a66b5a9fc", "start_line": 3, "end_line": 3}
  },
  "result": {
    "obligation_id": "00000000-0000-0000-0000-000000000004",
    "status": "unavailable",
    "attempts": [
      {"attempt_no": 1, "action": "read_source", "target": "Guard and call site", "found_evidence_ids": ["7d3952d4531028dcc30e7d5ef012c57c"]},
      {"attempt_no": 2, "action": "check_run_record", "target": "Last job at the pinned commit", "found_evidence_ids": []}
    ],
    "supporting_evidence_ids": [],
    "reason": "No execution record for this job was supplied."
  },
  "evaluation": {
    "answer_id": "00000000-0000-0000-0000-000000000003",
    "metric": "citation_support_rate",
    "protocol": "manual-source-check-v1",
    "passed": null, "total": null, "reason": "Citation review has not begun."
  }
}
```

### Files, commands, and verified results

Created `src/schemas/recovery.py`, `src/schemas/evaluation.py`, `tests/schemas/test_recovery.py`, and `tests/schemas/test_evaluation.py`. Updated this project memory. Checked the branch with `git branch --show-current` and the working tree with `git --no-optional-locks status --short --branch --untracked-files=all`. Ran `uv run ruff format` on the four new Python files. The uv commands used the existing environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1`, and `UV_NO_ENV_FILE=1`.

| Verification command | Actual result |
| --- | --- |
| `uv run pytest tests/schemas/test_recovery.py tests/schemas/test_evaluation.py -v` | 99 passed, comprising 70 recovery cases and 29 evaluation cases. |
| `uv run pytest -v` | 319 passed, including all 220 earlier cases. |
| `uv run pytest --cov=src.config --cov=src.schemas --cov-report=term-missing` | 319 passed. All 428 executable statements ran, including 89/89 in recovery and 29/29 in evaluation. |
| `uv run ruff check src tests` | All checks passed. |
| `uv run ruff format --check src tests` | All 30 files passed. |

Shared integration contract tests are the next milestone, pending Subrat's approval. Repository instructions, individual member prompts, foundation review and commit, push, and feature-branch synchronization also remain pending.

## Codex Prompt 08 — Three-member shared integration contract tests

On `develop`, Subrat approved a shared test of all eight schema modules. The fixture represents the synthetic repository `synthetic/billing` at commit `1111111111111111111111111111111111111111`. The question is “What guards send(), and did it run in the last job?” The seven-line `billing.py` is an in-memory string with a final LF. The tests never execute it.

```python
def charge(ready, approved):
    if ready:
        if approved:
            send()

def send():
    pass
```

### Data flow and expected decisions

1. **Subrat supplies the graph.** A `CommitRef`, `SourceFile`, `SourceLocation` records, and two `CodeSymbol` records identify the definitions on lines 1–4 and 6–7. File and symbol `GraphNode` records back two `defines` relationships and the resolved `calls` relationship from `charge` to `send` at line 4. Its `ExecutionCondition` list preserves the outer `ready` and inner `approved` true branches. The test runs the node and relationship validators.
2. **Dinesh supplies the first answer.** A pinned `UserQuery`, a line-4 `CodeChunk`, and its `RetrievalResult` lead to `SourceEvidence` that contains only the indented call. The raw BM25 score of 8.2 is a fixture input. The `GeneratedAnswer` contains an `AnswerClaim` about both guards. Its citation resolves and passes structural validation. The predefined reviewer expectation assigns zero supported cited claims out of one because the cited line contains neither guard.
3. **Kamlesh records recovery and Dinesh revises the answer.** Two `EvidenceObligation` records share the query and the call-site anchor. One targeted `read_source` attempt finds lines 2–4. The branch `RecoveryResult` cites that range as support. The runtime result is `unavailable` and explains that the fixture supplies no execution record. The revised answer has a fresh ID and preserves two claims in order: the cited guards followed by an explicit statement of runtime uncertainty.
4. **Evaluation follows the answer version.** Synthetic `EvaluationResult` records assign citation support of 0/1 to the draft and 1/1 to the revised answer under the same fixture protocol. The revised answer has one satisfied obligation among two assessed, giving 1/2 (0.5). A second, unperformed review has absent counts and a `None` rate. These values exercise serialization and arithmetic. Semantic support labels are predefined, and project performance remains unmeasured by this test.

### Successful and rejected handoffs

The main test hands records across the three stages through Pydantic JSON serialization and deserialization, then checks deterministic IDs, citation ranges, endpoints, guard order, claim order, and answer versions. Three additional cases preserve separate same-line occurrences in an ordered collection, allow the same chunk to appear in distinct retrieval runs, and allow previously available source evidence to satisfy an obligation with a zero-attempt budget. The same-line collection is a separate transport case; the billing example itself contains one call.

Fifteen rejection cases cover cross-commit graph targets, unknown source files and graph nodes, out-of-bounds line ranges, mismatched chunk text, unknown retrieved chunks, inconsistent retrieval runs, unknown evidence, cross-commit citations, mismatched query IDs, reused answer IDs, mismatched obligation IDs, attempts over budget, runtime satisfaction from static evidence, and invalid evaluation counts. Each checks for the expected validator error.

### Files, commands, and verification

Created `tests/integration/test_shared_contracts.py` and appended this entry to `docs/PROJECT_MEMORY.md`. The tests use the existing pytest configuration and schema validators. Checked the branch with `git branch --show-current` and the working tree with `git --no-optional-locks status --short --branch --untracked-files=all`. Ran `uv run ruff format tests/integration/test_shared_contracts.py` and corrected import spacing in the new file after the first lint run. All uv commands used the existing environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1`, and `UV_NO_ENV_FILE=1`.

| Verification command | Final result |
| --- | --- |
| `uv run pytest tests/integration/test_shared_contracts.py -v` | 19 passed in 0.26 seconds (4 successful scenarios and 15 expected rejections). |
| `uv run pytest -v` | 338 passed in 0.71 seconds, including all 319 earlier cases. |
| `uv run pytest --cov=src.config --cov=src.schemas --cov-report=term-missing` | 338 passed in 1.31 seconds. Coverage was 428/428 statements, 100%. |
| `uv run ruff check src tests` | All checks passed. |
| `uv run ruff format --check src tests` | All 31 files passed. |

The suite verifies contract compatibility under known inputs. Ingestion, parsing, retrieval quality, semantic verification, and execution observation still require individual module implementations and their own tests. The remaining shared foundation work is `AGENTS.md`, the three individual member master prompts, foundation review and commit, push, and feature-branch synchronization.

## Codex Prompt 09 — Team workflow and individual master prompts

Subrat approved documentation on the shared `develop` branch. Codex inspected the repository, configuration, schema definitions, existing tests, package metadata and local Git references, drafted five Markdown files, and ran the requested checks. The implemented foundation includes eight schema modules and 17 Pydantic models. The three members’ algorithm milestones remain planned. The inspected environment contains Pydantic, pydantic-settings and python-dotenv, plus pytest, pytest-cov and Ruff as direct development dependencies. Python's AST is available in the standard library.

| New document | Purpose and ownership |
| --- | --- |
| [AGENTS.md](../AGENTS.md) | Repository-wide scope, stack status, security, approval rules, contract reuse and verification commands. |
| [Team workflow](TEAM_WORKFLOW.md) | PowerShell setup for new and existing clones, approved synchronization, environment setup, PR review, conflict handling, integration and stable release. |
| [Subrat’s master prompt](members/SUBRAT_MASTER_PROMPT.md) | Subrat Das, `feature/knowledge-graph`. S1–S7 cover ingestion, parsing, symbols, resolution, guarded graphs, traversal and export from `src/ingestion/`, `src/parsing/` and `src/knowledge_graph/`. |
| [Dinesh’s master prompt](members/DINESH_MASTER_PROMPT.md) | Dinesh Behera, `feature/retrieval-pipeline`. D1–D8 cover chunking, embeddings, retrieval, reranking, generation and handoffs in `src/embeddings/`, `src/retrieval/` and `src/generation/`. |
| [Kamlesh’s master prompt](members/KAMLESH_MASTER_PROMPT.md) | Kamlesh Nayak, `feature/eere-evaluation`. K1–K8 cover obligations, verification, diagnosis, targeted recovery, budgets, evaluation, ablations and integration in `src/eere/` and `src/evaluation/`. |

Each prompt starts with read-only branch and environment verification. Teach the first milestone and its purpose, walk through a small example and propose files and tests. Wait for approval, implement only that milestone, explain the code line by line, run tests, discuss errors and fixes, prepare interview answers and follow-ups, update the member log, report Git status and await the next approval. Proposed filenames and library choices are labeled as future work. The manuals preserve provenance, deterministic IDs and semantic verification boundaries. Runtime support requires authentic run records and a separately approved contract extension.

### Decisions and working history

- Keep shared configuration, schemas, integration and common docs on `develop` with team review. Members own only their module trees, scoped tests and documentation. Use `main` for stable releases. Require explicit approval before switching, committing, pushing or merging and a clean tree before branch synchronization.
- Publish and identify the reviewed foundation commit before onboarding the three feature branches. Local `develop` and its cached upstream reference were at `8975886`. Local feature branches and `main` were at `56ca862`. The subsequent foundation work was still uncommitted. The synchronization instructions were reviewed as text.
- Members should maintain separate development logs under `docs/members/` (proposed: `SUBRAT_DEV_LOG.md`, `DINESH_DEV_LOG.md`, `KAMLESH_DEV_LOG.md`). Include the prompt, current commit, changes, commands, outcomes, real failures and fixes. One designated editor summarizes verified shared milestones here during integration.
- During editorial review, clarified that provider/model use belongs in the approved milestone scope and that dependency installation needs explicit approval. The requested pytest and Ruff commands all passed on their first run for this milestone.

### Commands and verified results

Used `git branch --show-current`, `git --no-optional-locks status --short --branch --untracked-files=all`, `git branch -avv` and `git remote get-url origin` for local state. Used `rg --files`, `rg -n`, `Get-ChildItem` and `Get-Content` for repository inspection, including the full prior project memory. Reviewed only package metadata for the installed dependency inventory. The secret environment file stayed unopened.

| Check | Actual result |
| --- | --- |
| Markdown and repository audit | Verified all five new documents, names, branches and module paths. Checked 23 milestone headings and interview sections, all 14 learning steps per member, balanced fences and five local links. Parsed all 13 PowerShell blocks without executing their onboarding commands. A scan of the five documents found no recognized credential patterns. |
| `uv run pytest -v` | 338 passed in 1.11 seconds. |
| `uv run ruff check src tests` | All checks passed. |
| `uv run ruff format --check src tests` | All 31 Python files passed. |

Verification used the existing environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1` and `UV_NO_ENV_FILE=1`. The latest coverage measurement is the Prompt 08 result of 428/428 statements. Prompt 09 changed only Markdown.

### Remaining release steps

Review the uncommitted foundation and documentation, agree on the exact files for the foundation commit, and obtain approval to commit and publish it on `develop`. Record the full approved commit ID before authorizing feature-branch synchronization and baseline verification. Stable release to `main` follows team review. Prompt 10 and individual milestone coding await approval.

## Codex Prompt 10A — Final shared foundation release audit

**Recommendation: READY.** The audit on `develop` at `8975886a3a28b10a9761eb33390e956ef2985be7` verified 338 passing tests, including 19 three-member integration cases. Configuration and schema coverage was 428/428 statements. Ruff lint passed and all 31 Python files passed formatting.

- The approved 31-file inventory comprises three modified files (`.gitignore`, `pyproject.toml`, `uv.lock`) and 28 new files: the environment template, Python pin, root agent instructions, project memory, team workflow, three member prompts, central settings, eight schema modules, and eleven test/fixture files. The audit found zero staged files and zero deletions.
- All 18 Git exclusion checks passed. The template and `data/.gitkeep` remained eligible. Both template credential fields were empty. The audit found no recognized secret indicators in the 49 release-eligible or already tracked files, and no tracked sensitive or generated artifacts. The real `.env` stayed unopened.
- Python 3.11.9 and all six direct dependencies matched the verified environment. The manifest, lockfile, and installed versions agreed for Pydantic, pydantic-settings, python-dotenv, pytest, pytest-cov, and Ruff.
- The synthetic tests establish contract behavior at pinned source locations. Individual algorithms, real-world retrieval performance, semantic verification quality, and observations of runtime execution remain outside these measurements.

Subrat approved Prompt 10B to stage the reviewed paths, commit with `feat: establish shared CodeVeridra engineering foundation`, and publish to `origin/develop` after the required checks. Feature-branch synchronization is a separate milestone requiring approval for Prompt 10C.
