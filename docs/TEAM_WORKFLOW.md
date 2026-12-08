# Working together on CodeVeridra AI

The team is building repository question answering with condition-aware graph retrieval, claim-level source citations, and targeted recovery of missing evidence. Shared contracts are implemented. Member algorithms are planned. The integration fixture in `tests/integration/test_shared_contracts.py` is the executable example of the handoff.

## Responsibilities

| Member | Assigned feature branch | Owned code | Main handoff |
| --- | --- | --- | --- |
| Subrat Das · Knowledge Graph Engineer | `feature/knowledge-graph` | `src/ingestion/`, `src/parsing/`, `src/knowledge_graph/` | Versioned files, symbols, nodes, typed occurrences and ordered guards for Dinesh and Kamlesh. |
| Dinesh Behera · LLM and RAG Engineer | `feature/retrieval-pipeline` | `src/embeddings/`, `src/retrieval/`, `src/generation/` | Ranked chunks, evidence IDs and versioned answers for Kamlesh. |
| Kamlesh Nayak · EERE and Evaluation Engineer | `feature/eere-evaluation` | `src/eere/`, `src/evaluation/` | Evidence obligations, targeted requests, verification outcomes, revision requests and assessment counts. |

All three can add scoped tests and documentation. `develop` owns shared config, schemas, integration and common docs. `main` receives stable releases. Shared contract/config changes need team review and approval. Bring the team a concrete failing example, affected members, a compatibility plan and proposed tests before editing either shared package.

## Start in VS Code PowerShell

These commands are a runbook for an approved setup. At the Prompt 09 checkpoint the foundation was still in the local working tree. **Wait for the team to publish and identify the approved foundation commit on `develop` before syncing a feature branch.** Local edits and untracked files cannot travel through a fetch.

### New clone only

From the parent directory where you keep projects:

```powershell
git clone https://github.com/subratdas-codes/CodeVeridra.git
Set-Location -LiteralPath .\CodeVeridra
code .
```

### Existing clone only

Open the existing repository folder in VS Code. In its terminal, inspect it in place:

```powershell
git rev-parse --show-toplevel
git remote get-url origin
git branch --show-current
git status --short --branch
```

The expected origin is `https://github.com/subratdas-codes/CodeVeridra.git`. If the path or repository is unexpected, stop and identify the correct clone.

### Both setups — fetch, then synchronize

1. Review `git status --porcelain`. **It must print nothing before a branch switch or synchronization.** If it lists changes or untracked files, stop and coordinate their preservation with the owner. Do not discard them.
2. Fetch references and identify the approved commit. Fetch updates remote-tracking references. It does not copy a teammate’s uncommitted work.

```powershell
git fetch origin
git branch -avv
git log -1 --oneline origin/develop
```

3. Set the two variables for **your own row**. The example is Subrat’s:

```powershell
$memberBranch = 'feature/knowledge-graph'
$memberPrompt = 'docs/members/SUBRAT_MASTER_PROMPT.md'
```

| Member | `$memberBranch` | `$memberPrompt` |
| --- | --- | --- |
| Subrat Das | `feature/knowledge-graph` | `docs/members/SUBRAT_MASTER_PROMPT.md` |
| Dinesh Behera | `feature/retrieval-pipeline` | `docs/members/DINESH_MASTER_PROMPT.md` |
| Kamlesh Nayak | `feature/eere-evaluation` | `docs/members/KAMLESH_MASTER_PROMPT.md` |

4. Obtain explicit approval to switch. Check whether your local branch exists with `git branch --list $memberBranch`. If present, run `git switch $memberBranch`. If only its remote-tracking branch exists, run `git switch --track -c $memberBranch "origin/$memberBranch"`. If neither exists, ask the team to confirm ownership. Verify:

```powershell
git branch --show-current
git status --short --branch
git status --porcelain
```

5. Once the branch matches and the tree is clean, obtain explicit approval to merge. First bring the local feature branch up to its own fetched tip, then integrate the exact approved foundation:

```powershell
git merge --ff-only "origin/$memberBranch"
```

If fast-forward fails, stop and review the diverging feature history with the owner. Once the first merge succeeds, inspect `git status --porcelain` again. Use the following only when the team confirms the fetched `origin/develop` tip is the approved foundation. If approval names an earlier commit, use its verified full hash instead of the tip.

```powershell
$foundationCommit = git rev-parse origin/develop
git show --no-patch --oneline $foundationCommit
git merge $foundationCommit
git merge-base --is-ancestor $foundationCommit HEAD
$LASTEXITCODE
git status --short --branch
```

An ancestry exit code of `0` confirms inclusion. A merge may create a merge commit, so approval must cover that operation. If there are conflicts, follow the review procedure below. Push the synchronized feature branch only after explicit push approval.

### Environment, baseline and first lesson

Use a fresh VS Code PowerShell terminal for approved environment setup. Verify the Python pin and uv version, then synchronize with explicit approval because `uv sync` may download packages or change the environment. Review unexpected lockfile changes with the team.

```powershell
Get-Content -LiteralPath .python-version
uv --version
uv sync
.\.venv\Scripts\Activate.ps1
python --version
git --version
git branch --show-current
```

The pin is `3.11.9`. If PowerShell prevents activation, use `.\.venv\Scripts\python.exe --version` and run project commands with `uv run`. Activation is optional for those commands. In a new terminal, reset the member variables for your row before opening the prompt.

```powershell
$env:UV_NO_SYNC = '1'
$env:UV_OFFLINE = '1'
$env:UV_NO_ENV_FILE = '1'
uv run pytest -v
uv run pytest tests/integration/test_shared_contracts.py -v
uv run pytest --cov=src.config --cov=src.schemas --cov-report=term-missing
uv run ruff check src tests
uv run ruff format --check src tests
git status --short --branch
code AGENTS.md $memberPrompt
```

Use the approved foundation's recorded baseline (Prompt 09: 338 tests). Investigate a missing file, failing check, or unexpected change before development. Start a Codex session with the assigned prompt. Its first response should verify the branch/environment read-only, teach S1, D1 or K1, and wait for the member’s approval before editing.

## During a milestone

1. Agree on a small deliverable and a fixture with the teammate who consumes the result. Build inside the owned modules. Unit tests use synthetic source, fake services, and the existing Pydantic models. Run the focused tests, the integration handoff, and Ruff before reporting completion.
2. Keep repository text inert. Preserve commit, path and line ranges. Mask secrets and keep the real `.env` out of commands, logs, diffs and commits. Include any live provider in the approved milestone scope. Guard text and graph edges describe static source. Observed execution requires genuine run evidence.
3. For a dependency proposal, record why the standard library or existing packages fall short, the free option, its scope, and a fallback. Obtain explicit approval before changing manifests or installing packages. Have the team review shared manifest and lockfile changes together.
4. Use a separate **proposed** development log per member: `docs/members/SUBRAT_DEV_LOG.md`, `docs/members/DINESH_DEV_LOG.md` or `docs/members/KAMLESH_DEV_LOG.md`. Record milestone, branch/commit, Codex request, actual edits and commands, observed results, failures/fixes, limitations and next approval. At integration, one designated editor appends verified shared milestones to `docs/PROJECT_MEMORY.md`. This keeps concurrent edits to the shared history small.

## Review, conflicts and release

- **Feature PR:** review `git status --short --branch`, `git diff` and `git diff --cached` locally. Stage only approved paths. Obtain explicit approval for committing and pushing. Open a PR with the member branch as head and `develop` as base, using the approved publication process. Include scope, exact tests/results, handoff example, known limits, dependency decisions and member log reference.
- **Review:** the consuming member checks IDs, provenance and behavior against the existing fixtures. A shared-contract proposal goes through team approval on `develop` before dependent feature work is integrated. After approved contract changes, synchronize feature branches and rerun their tests.
- **Conflict:** use `git status` and `git diff --name-only --diff-filter=U` to find affected files. Review both sets of changes with their owners. Preserve both histories in logs and agree the intended contract behavior before resolving test/code conflicts. Inspect the resolved diff, run the relevant tests, and stage the reviewed paths. Complete the merge only with explicit approval. If the intended resolution is unclear, leave the merge pending for the team.
- **Integration:** merge the reviewed PR into `develop` only with approval. Verify the combined tree with the full pytest, coverage and Ruff commands above. Record the actual results and commit IDs. A green feature branch alone does not establish that the combined tree works.
- **Release:** when the team accepts the integrated foundation, review a `develop` → `main` release PR at the approved commit, confirm the tests and security review, and obtain explicit merge and push approval. Record the release reference and communicate it to all three members. Use the same clean-tree and approval checks for any later synchronization.
