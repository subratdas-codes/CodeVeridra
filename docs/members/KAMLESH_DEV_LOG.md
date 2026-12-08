# Kamlesh Nayak development log

## 8 December 2026 · K1.1 explicit requirement recognition

Branch `feature/eere-evaluation` started at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. Kamlesh approved implementing four explicit recognition rules, testing them offline, and documenting the outcome. Both untracked Python files existed with zero bytes when inspected.

### Worked example

A reviewer reading a billing incident ticket might need both the source that describes a guarded call and a job record that shows whether it ran. Each part of the question creates a separate evidence requirement. Recognition extracts these requests before anyone judges the evidence.

For “What guards send(), and did it run in the last job?”, the fixture expects the following ordered candidates. The focused test observed equality with both tuples.

```python
[
    (ObligationKind.BRANCH_CONDITION, "send()", None),
    (ObligationKind.RUNTIME_OBSERVATION, "it", "last job"),
]
```

The second clause supplies a scope and a pronoun. Verification of the actual job would require authentic runtime evidence. An empty result indicates that the grammar recognized zero candidates.

### Implementation walkthrough

- In `src/eere/obligations.py`, `_TARGET` captures an ASCII identifier, dotted components, and optional empty call parentheses. Raw strings preserve regex escapes. Literal dots separate components. The named group retains the original spelling.
- `_START` accepts the start of the input or a clause following supported punctuation or “and”. `_END` checks for an ending or supported continuation. This prevents a common prefix such as “Did send() run” from silently dropping “in production”. Runtime scope currently accepts “in the last job” and preserves the captured scope text.
- `_RULES` maps the four question forms to the shared enum. `_PATTERNS` compiles them once with ASCII and case-insensitive matching. Compilation keeps pattern preparation out of the per-question loop.
- `_match_requirements` uses each pattern's `finditer` to visit every match. It reads the target, looks up the optional scope, and pairs the tuple with its target offset. Sorting those offsets restores text order across rule passes. Returning the tuples preserves repeated mentions for later processing.
- `tests/eere/test_obligations.py` uses independently specified expected lists for four kinds, the billing example, order, repetition, spelling and dotted names. Negative fixtures include unsupported arguments, partial identifiers, possibility, negation, unknown scopes and unrelated input.

### Commands and observed results

Read-only branch, status, log, file length, version and contract checks preceded edits. The local Python launcher initially failed to start its configured WindowsApps interpreter in the sandbox. The first offline uv import check failed to open the uv cache with Windows error 5. Running with approved cache and interpreter access verified the existing Python 3.11.9 environment. All uv checks used `UV_NO_SYNC=1`, `UV_OFFLINE=1`, `UV_NO_ENV_FILE=1` and `UV_PYTHON_DOWNLOADS=never`.

| Command | Observed result |
| --- | --- |
| `uv run python -c "from src.eere.obligations import ObligationKind; print(list(ObligationKind))"` | All four shared enum members printed |
| `uv run ruff format src/eere/obligations.py tests/eere/test_obligations.py` | One file reformatted, one already formatted |
| `uv run pytest tests/eere/test_obligations.py -v` | 24 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -v` | 19 passed |
| `uv run pytest tests/eere/test_obligations.py --cov=src.eere.obligations --cov-report=term-missing` | 24 passed, 15/15 statements, 100% |
| `uv run pytest -v` | 362 passed, zero skipped or deselected |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check src tests` | All 33 files formatted |

### Limits and interview practice

This baseline handles four English templates. Paraphrases, non-ASCII names, arguments, subscripts, arbitrary job descriptions and general negation need other rules or interpretation. Quoted speech and compound instructions can resemble questions after punctuation or “and”. The matcher has no model of speaker intent. Statement coverage measures exercised code, while independently labeled questions are needed to measure recognition quality.

**Why use positions?** Running each rule separately groups matches by rule. Their offsets recover question order.

**Why retain repeated mentions and pronouns?** Later processing needs the original sequence to determine whether two requests share a target and scope.

Git status at handoff shows the two Python files and this new member log as untracked on the feature branch. The branch shows no divergence against its cached upstream.

**Proposed K1.2, pending explicit approval.** Agree on identity for kind, target and scope, preserve the first occurrence, and resolve simple pronouns only with one clear antecedent. Test ambiguity, different scopes, case-sensitive identifiers and repetition.

## 8 December 2026 · K1.2 requirement deduplication and reference resolution

Kamlesh approved the identity policy, conservative resolution and acceptance plan on `feature/eere-evaluation` starting at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The objective was to preserve distinct evidence requests in first-mention order. In an incident review, asking twice about the same call in the same job creates one verification task. Asking about its guards creates a separate task.

### Implementation and fixture

Added `_distinct_requirements` to `src/eere/obligations.py`, added 12 cases to `tests/eere/test_obligations.py`, and updated this log. The helper reads candidates left to right, tracking previous explicit target spellings and whether a call-target question introduced an unnamed callee. Only bare lowercase runtime “it” with exactly one clear prior target is resolved. An unresolved “it” goes directly into the output on each occurrence. A fresh result list and local variables keep input candidates intact and context scoped to one question.

The comparison key contains obligation kind, exact resolved target and comparison scope. Only a whole ASCII case-insensitive match for “last job” with intervening whitespace is normalized. The first occurrence supplies the output scope. Set membership checks known identities and a list preserves order. Expected time is linear in candidate count for bounded strings with average set lookup. Space is linear in candidate count including output.

The billing test asks “What guards send()? Did it run in the last job? Did send() run in the last job?” The expected and observed output contains a branch-condition tuple for `send()` with scope `None`, then one runtime-observation tuple for `send()` with scope `last job`. The raw matcher output still contains three candidates, including the pronoun. Tests also cover empty input, all kinds, exact spelling, unknown scope IDs, ambiguous and repeated references, an unnamed callee, and fresh state across calls.

### Verification and correction

Branch, status and HEAD were checked before edits. All uv commands used the existing offline environment with synchronization, Python downloads and uv dotenv loading disabled.

| Command | Observed result |
| --- | --- |
| `uv run ruff format src/eere/obligations.py tests/eere/test_obligations.py` | One file reformatted and one already formatted |
| `uv run pytest tests/eere/test_obligations.py -q` | 36 passed |
| `uv run pytest tests/eere/test_obligations.py --cov=src.eere.obligations --cov-report=term-missing -q` | Final run on Python 3.11.9 passed all 36 tests and covered 38/38 module statements |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | Final run passed all 19 tests |
| `uv run pytest -q` | Final run passed all 374 tests, zero skipped or deselected |
| `uv run ruff check src tests` | First run reported FURB167 for the alias `re.I`. Replaced it with `re.IGNORECASE`, reran tests and lint, and all checks passed |
| `uv run ruff format --check src tests` | All 33 files passed |

### Limitations and interview practice

Resolution uses only recognized earlier mentions. An unrecognized clause can hide a potential antecedent. The unnamed-callee flag stays set through the rest of the question. A literal identifier spelled exactly `it` in bare runtime position can look identical to a pronoun. A real execution claim still needs authentic run evidence.

**Why resolve before deduplicating?** A pronoun and an explicit name can identify the same requirement once the antecedent is clear.

**Why retain repeated ambiguous references?** Each occurrence can refer to a different entity. Equal text alone cannot establish identity.

**Why keep the original scope in the output?** The comparison rule can merge equivalent spellings while the output preserves the first wording.

At handoff Git reports the implementation, tests and this log as three untracked files. The feature branch shows no divergence against its cached upstream. Next proposed milestone, pending approval, is K1.3 deterministic obligation construction. Its design must account for distinct unresolved occurrences that have identical tuple values.

## 8 December 2026 · K1.3 deterministic obligation construction

Kamlesh approved the single-record constructor, fixed namespace, v1 templates, canonical JSON, occurrence policy and acceptance tests. Starting branch was `feature/eere-evaluation`, commit `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The implementation, focused tests and this log were the three untracked files at entry and handoff.

### Identity and data flow

Two incident reviewers replaying the same query against the same snapshot should produce the same obligation ID. In `src/eere/obligations.py`, K1.2 and K1.3 now share the existing scope comparison rule. The new helper takes one post-resolution tuple, a validated query, an optional anchor and an optional caller-supplied occurrence. A retained bare “it” requires a positive integer ordinal. Named targets require absence of an ordinal. A local subject string carries uncertainty into the requirement text.

The v1 namespace is UUID5 of the standard URL namespace and `urn:codeveridra:eere:obligation`. The UUID5 name is compact JSON with Unicode emitted directly. Its ordered fields are rule version, query UUID string, exact repository ID, full query commit, kind value, exact target, canonical scope and occurrence. Ordinary candidates use JSON null for occurrence. Absent scope is also JSON null in its own position. Field boundaries and types survive serialization. The shared EvidenceObligation object receives the UUID, original query ID, rendered requirement, enum kind and supplied anchor. For a known scope the text says “in the last job”. Any other supplied scope is quoted exactly using JSON string escaping. The helper takes time and temporary space proportional to the total length of the identity and rendered text.

### Independent fixture and acceptance checks

An independent local Node standard-library crypto calculation streamed network-order namespace bytes and UTF-8 name bytes through SHA-1, truncated to 16 bytes, and set UUID version and variant bits. It produced namespace `939b7d42-940c-5730-96de-9707b460f614`. Using JavaScript JSON.stringify on the ordered array with version `eere-obligation-v1`, query UUID integer 1, repository `synthetic/billing-Δ`, forty “1” commit digits, kind `runtime_observation`, target `send()`, scope `last job` and null occurrence produced `12668e22-131e-551a-9875-4281b8e9a634`. The Python test matched this pinned value, including after reconstructing the query.

In the billing handoff, the observed requirements were “Identify the enclosing conditions guarding send().” and “Establish whether send() ran in the last job.” Both passed the shared validator with absent anchors. Supplied spans 4–4 and 2–4 retained the guard ID. The shared validator rejected an anchor from the other revision. Added 26 focused cases in `tests/eere/test_obligations.py` covering replay, identity fields, scope, unresolved ordinals, templates, serialization, anchors and the handoff.

### Commands, results and correction

Branch, HEAD and working tree were inspected before edits. Used the existing offline Python 3.11.9 environment with uv sync, dotenv loading and interpreter downloads disabled.

| Command | Observed result |
| --- | --- |
| `uv run ruff format src/eere/obligations.py tests/eere/test_obligations.py` | Both files formatted |
| `uv run pytest tests/eere/test_obligations.py -q` | 62 passed |
| `uv run pytest tests/eere/test_obligations.py --cov=src.eere --cov-report=term-missing -q` | Final run passed 62 tests, 63/63 EERE statements, zero missing |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | Final run passed 19 |
| `uv run pytest -q` | Final run passed 400, zero skipped or deselected |
| `uv run ruff check src tests` | First lint reported I001. Grouped the shared model and validator imports in the test file. Final lint passed after rerunning the tests |
| `uv run ruff format --check src tests` | All 33 files passed |

### Limitations and interview practice

The caller must assign ordinals in question order per unresolved kind, target and canonical scope. Reusing an ordinal reproduces the same ID. The constructor accepts a supplied anchor and leaves file bounds and snapshot checks to the existing handoff validator. A runtime requirement still needs authentic run evidence for satisfaction.

**Why pin a UUID from an independent calculation?** Repeated calls can agree even when an implementation consistently uses the wrong field order or encoding.

**Why exclude the anchor?** A better source location can arrive later for the same evidence request.

**What makes an unresolved occurrence distinct?** Its positive ordinal within a particular unresolved identity distinguishes separate mentions while preserving uncertainty about their targets.

Next proposal is K1.4: coordinate recognition, resolution, per-query ordinal counting, supplied anchor selection, draft compatibility and final shared validation. Await Kamlesh’s approval.

## 8 December 2026 · K1.4 public interface and complete K1 review

Kamlesh approved the query-scoped public API and its acceptance tests on feature/eere-evaluation at c9e55619e6480bcc00702a2ef5294c9da194f2d6. The milestone added generate_obligations and a private anchor index in src/eere/obligations.py, added 20 public-interface test cases in tests/eere/test_obligations.py, and updated this log.

### How a question becomes an obligation

| Stage | Responsibility and decision |
| --- | --- |
| K1.1 | Match the four supported question forms against the original text. Sort by source position to restore order across rules. |
| K1.2 | Resolve a bare runtime “it” with one clear earlier target. Retain separate unresolved mentions. Deduplicate resolved candidates by kind, exact target and canonical scope. |
| K1.3 | Construct each shared EvidenceObligation with a v1 template and UUID5 over fixed-order JSON. The identity includes the pinned snapshot and the unresolved mention ordinal. Anchor discovery can change independently of the ID. |
| K1.4 | Check draft/query compatibility before consuming anchor iterables. Validate and group spans, compose recognition and resolution, number unresolved occurrences per canonical identity, select an anchor, construct and validate every record. |

The anchor index consumes each supplied iterable once. It revalidates location fields, looks up the file, applies validate_location, and compares repository revisions. This also catches an invalid location produced by an unchecked model_copy update. Each canonical key stores its sole distinct location or None once conflicting spans occur. It continues checking later spans even when ambiguous. An unresolved mention always receives an absent anchor. The draft contributes only its query ID. All requirements originate in query.text.

### Billing replay and final verification

The public billing fixture supplied the same lines 2–4 twice through a one-pass iterator. Both runs returned “Identify the enclosing conditions guarding send().” with that single anchor, followed by “Establish whether send() ran in the last job.” with no anchor. The runtime ID matched 12668e22-131e-551a-9875-4281b8e9a634. Removing all anchors preserved both IDs. The test called the actual shared validator on both records.

| Offline command using the existing environment | Observed result |
| --- | --- |
| `uv run ruff format src/eere/obligations.py tests/eere/test_obligations.py` | Both files formatted |
| `uv run pytest tests/eere -q` | 82 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | 19 passed |
| `uv run pytest -q` | 420 passed, zero skipped or deselected |
| `uv run pytest tests/eere --cov=src.eere --cov-branch --cov-report=term-missing -q` | 82 passed, 102/102 statements, 44/44 branches, zero partial branches |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check src tests` | All 33 files passed |
| `uv run pytest tests/eere/test_obligations.py::test_public_billing_handoff_and_replay -v` | One selected end-to-end test passed on Python 3.11.9 |

No test or lint failure occurred in K1.4. The full repository count already includes focused and shared integration cases. Final review inspected the complete implementation and public tests, including ambiguity followed by invalid input, canonical-key collisions, per-kind and per-scope numbering, first-mention order, draft independence and fixed UUID replay.

### Complexity, limits and interview review

In addition to regex scanning time, matching sorts m recognized candidates in O(m log m). For bounded-length keys and average mapping operations, subsequent processing takes O(m + k + a + b), where k is the number of supplied anchor keys, a is the number of supplied spans and b is the total constructed identity and requirement text length. Space includes the matched candidates, per-key anchor summaries and counters, output records and their text. Anchor iterators require no list materialization.

Recognition remains limited to four English forms and recognized context. An empty result can indicate unsupported phrasing. A single valid anchor establishes snapshot provenance and line bounds. Relevance, claim support and runtime execution remain open to evidence verification. The public API expects typed query, draft, key and file records. A consumed one-pass iterator needs a fresh equivalent iterator for replay.

**Why inspect unused or ambiguous anchors?** An invalid span exposes a provenance error even if its key supplies no final anchor.

**Why keep counters local to a canonical identity?** Other kinds and scopes can appear between two mentions while their own ordinal sequence remains stable.

**Can the draft remove a requirement?** Its query ID establishes compatibility. The question determines the requirements, including any the draft omitted.

### Pre-commit handoff

The baseline has three untracked K1 deliverables: src/eere/obligations.py, tests/eere/test_obligations.py and this log. The final review found no unexpected tracked or staged changes. Proposed commit message: `feat(eere): generate deterministic query-scoped evidence obligations`. Stage only these three paths after approval. Commit and push require explicit authorization. K2 requires its own milestone approval.

Kamlesh subsequently approved staging these three files and committing K1 locally. The pre-commit rerun passed 82 focused cases with 102/102 statements and 44/44 branches covered, 19 shared integration cases and all 420 repository tests. Ruff lint passed and all 33 files passed formatting. Starting at K1, each verified milestone through K8 gets a separate local commit after explicit approval, with a clean worktree checked afterward. The GitHub push is deferred until K8 is fully verified and Kamlesh explicitly approves publication. K2 is at the teaching and planning stage.
