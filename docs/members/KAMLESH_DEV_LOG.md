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

## 8 December 2026 · K2.1 claim and citation provenance

Kamlesh approved structural provenance only. Started on clean feature/eere-evaluation at local K1 commit 85f6baf9428bd51ec129045ed3c7699b005e242f, one commit ahead of the cached upstream. Created src/eere/verification.py and tests/eere/test_verification.py and updated this log.

An incident reviewer needs to know exactly which excerpt an answer cited for each statement. The function trace_claim_provenance returns one ClaimProvenance per claim, identified by answer UUID and zero-based index. It retains query UUID, pinned revision, claim wording and an ordered tuple of CitedSpan values. Each value carries the existing SourceEvidence and SourceFile records and exact source text. An uncited claim has an empty tuple. These local frozen dataclasses are review outputs.

The function validates K1 obligations separately and passes the answer, query and optional previous answer to validate_answer. That shared validator resolves cited IDs and calls validate_evidence, which reads each distinct cited span at the pinned revision. The trace pass uses read_source_span again to obtain the text because structural validation returns no text. It also rechecks evidence and file model identities to detect unchecked model_copy updates. A per-call dictionary retains the extracted span once per evidence ID. Each claim builds its own citation tuple. There is no semantic score, inferred association between obligations and claims, or recovery action.

The synthetic Billing.py test uses CRLF and a final line without a terminator. The claim “send() ran.” retained only the exact indented call line. The guard claim retained the two cited records in its supplied order. A third uncited claim remained visible. A K1 anchor for the guards did not become a citation for the call-line claim. Other tests exercised misindexed and forged records, wrong answer or obligation query IDs, different commit or repository, bounds, missing or inconsistent source text, revised answer identity and deterministic replay.

| Offline command using the existing Python 3.11.9 environment | Final result |
| --- | --- |
| `uv run pytest tests/eere/test_verification.py -q` | 16 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | 19 passed |
| `uv run pytest -q` | 436 passed, zero skipped or deselected |
| `uv run pytest tests/eere --cov=src.eere --cov-branch --cov-report=term-missing -q` | 98 passed. K2.1 covered 39/39 statements and 8/8 branches. EERE covered 141/141 statements and 52/52 branches. |
| `uv run ruff check src tests` | Passed after correcting I001 import spacing and replacing a dict() fixture construction with a dictionary literal for C408 |
| `uv run ruff format --check src tests` | All 35 files formatted. Initial formatting was scoped to the two new files. |

Both test runs passed. The valid-input path makes two shared source reads per unique cited ID. For O obligations, C claims, L citation links and fixed-width IDs, expected time is proportional to O + C + L plus the total file scanning and extracted text costs. Working memory includes output links, unique excerpts and temporary lines for the largest file read. The caller supplies the pinned snapshot text. The shared reader checks identity, bounds and line count and preserves decoded characters; independent authentication of text against a Git blob is outside this check.

**Why retain an uncited claim?** Dropping it changes the assessed claim population and hides gaps. **Why key claims by answer and index?** Revisions can change wording or reorder claims. **Can the call line establish execution?** It traces what was cited. Actual execution needs authentic run evidence.

The K2.1 files and log are pending local changes for the eventual complete K2 commit. Next proposal is K2.2 definition and call-target verification with explicitly associated claims, obligations and occurrences, pending approval. The K2 commit awaits K2.1–K2.4 verification and explicit approval. Publication awaits K8.

## 8 December 2026 · K2.2 definition and call-target verification

Kamlesh approved review of explicitly associated propositions, Python AST inspection and query-pinned graph validation. Started on feature/eere-evaluation at local K1 commit 85f6baf9428bd51ec129045ed3c7699b005e242f with the existing three pending K2.1 changes. Extended src/eere/verification.py, created tests/eere/test_symbol_verification.py and updated this log.

### Operation and audit trail

The caller provides a K1 obligation, a K2.1 claim trace, reviewed candidate associations and an ordered snapshot graph. Each association names an exact claim fragment, owner, source site and asserted symbol identity. An optional independently supplied call-expression spelling can narrow the site. The immutable judgment records the claim/obligation identity, associations, decision, reason, supporting citation IDs and ordered binding alternatives. The semantic interpretation of free-form wording is a reviewed input. Support is derived by the verifier.

The entry point validates graph indexes and records, nodes, relationships, query revision, claim-local spans and version-specific associations. Invalid handoffs raise ValueError. An absent association, citation or edge leaves the proposition open; competing associations or indistinguishable occurrences produce an ambiguous decision. The AST pass parses supplied Python text and walks lexical bodies. It indexes declaration kind, dotted lexical name and line range, and records calls with their owners and callee expressions. Definition credit requires the cited header, matching owner, symbol and resolved defines edge. Call review first isolates the occurrence using caller, site and optional expression selector, then compares the resolved target and corroborates its declaration. Candidate order and duplicate edges survive in frozen output records.

Synthetic examples include Mailer.send and Auditor.send, nested dispatch.inner, repeated definitions, and same-line calls. In the one-line pair “other(); send()”, independently selecting “send” yielded support; two identical “send()” expressions remained ambiguous. An uncertain edge with one candidate retained that candidate. Cross-file target corroboration added no citation from the target file to the claim. A compound claim included an execution assertion; only its explicitly associated static fragment was assessed.

### Verification

All uv checks used the existing offline environment, with sync, uv dotenv loading and interpreter downloads disabled.

| Command | Final result |
| --- | --- |
| `uv run pytest tests/eere/test_symbol_verification.py -q` | 46 passed |
| `uv run pytest tests/eere -q` | 144 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | 19 passed |
| `uv run pytest -q` | 482 passed, zero skipped or deselected |
| `uv run pytest tests/eere --cov=src.eere --cov-branch --cov-report=term-missing -q` | 144 passed on Python 3.11.9. EERE covered 331/340 statements and 132/142 branches, 96% combined rounded. The verification module covered 229/238 statements and 88/98 branches, 94% combined rounded. |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check src tests` | All 36 files passed |

The first 41 new cases passed. Ruff flagged I001 import spacing and C408 fixture dictionary construction; both were corrected. Review identified that Python permits a continued declaration whose name is absent from the first line. Added a conservative header check and regression, plus four cross-file cases. Formatting was limited to the implementation and its new test file. For exact coverage counts, PowerShell ConvertFrom-Json failed on the coverage report keys. Python's JSON reader successfully parsed the same existing coverage data.

### Limitations and next approval

Tests use synthetic producer data and the real K1 and K2.1 entry points. Actual repository accuracy depends on pinned source ingestion, qualified names, symbol spans, ordered graph occurrences, resolution and accurate claim-local citations. Graph review expects an explicit scoped batch. Python lexical names and line conventions must agree with the producer. Continued declaration name prefixes, decorators/default expressions, lambdas, comprehension scopes, unsupported languages, unparsable files and unresolved runtime bindings have limited or no support. One own citation must cover the required declaration start or entire call site. Structural validation cannot authenticate a Git blob. The verifier has no mechanism to infer which identical same-line occurrence a line-only citation identifies.

**Why select a site before comparing target IDs?** Selecting an edge by the asserted target would let the claim choose its own proof. **Can an uncertain edge support one named callee?** Its candidate list is retained, and the binding stays open. **Why keep the exact claim fragment?** A static call verdict applies only to that proposition within a potentially compound claim.

Next proposed lesson is K2.3 guard verification and runtime limitations. K2.3 awaits separate approval. The branch is one local commit ahead; verification.py and both K2 test files are untracked and this log is modified. The K2 commit still requires all four sub-milestones and explicit approval. Publication remains deferred until K8.

## 8 December 2026 · K2.3 theory and design proposal (not implemented)

Kamlesh reviewed K2.2 and asked for the K2.3 lesson and roadmap first. No source or test file changed in this step.

Verified on feature/eere-evaluation at K1 commit 85f6baf, one ahead of the cached upstream, with the same four pending paths. Observed: 482 repository tests passed, 19 shared integration tests passed, `ruff check` passed, `ruff format --check src tests` passed on 36 files. A wider `ruff format --check .` flags a code block in docs/PROJECT_MEMORY.md, which is outside this scope and was left alone. verification.py coverage: 9 missed statements (205, 258, 331, 338, 360, 366, 378, 389, 392) and 10 partial branches, the tenth being 468->475.

Proposed: `src/eere/guards.py` and `tests/eere/test_guards.py`, reusing K2.1 traces and K2.2 occurrence selection. Open decisions awaiting approval: separate module; ExecutionCondition location and expression convention (to confirm with Subrat); requiring the `else` line for false branches; reporting early exits as a stated limitation.


## 9 December 2026 · K2.3 guard sufficiency aur runtime limits

Billing ticket mein do alag sawaal hain. “Kin conditions ke andar `send()` likha hai?” ka jawab pinned source se mil sakta hai. “Kal ke job mein email gaya tha?” ke liye us job ka authentic execution record chahiye. Negative assertion “email nahi gaya” bhi observation maangta hai. Current interface sirf source records leta hai, isliye dono runtime assertions open rehte hain aur dono ke supporting IDs khaali hote hain.

### Handoff ko haath se trace karo

1. K1 ko billing question aur pinned revision milte hain. Woh guard aur runtime ke liye alag obligation IDs deta hai. Answer producer apna answer ID, claim text aur ordered citation IDs deta hai. K2.1 har ID se wahi file aur inclusive lines padh kar claim trace banata hai.
2. Human reviewer ek claim fragment ko obligation, lexical owner, call site aur spelling se jodta hai. Verifier IDs, exact fragment aur locations check karta hai. Requirement ki natural language aur associated symbol ki semantic equivalence human review par depend karti hai. Misal ke taur par reviewer galti se refund requirement ko charge function se jod sakta hai. Substring check sirf itna batata hai ki fragment claim mein maujood hai.
3. Shared billing source ka chhota AST hai `FunctionDef(charge) → If(Name('ready')).body → If(Name('approved')).body → Expr → Call(Name('send'))`. AST ek syntax tree hai. `body` true suite hai, `orelse` alternative suite hai. Parser file ko text ke roop mein padhta hai. Kisi function ko import ya invoke karne ki zaroorat nahi hoti.
4. Line 4 par exact owner aur spelling ki ek call aur graph ki ek occurrence honi chahiye. Uske baad parent links follow karne par pehle approved, phir ready milta hai. Reverse karne se expected order ready, approved banta hai. Line 4 ki citation se dono guards missing hain. Lines 2–4 ki citation, ya same claim ke compatible alag spans, tino required lines cover karte hain.
5. `if eligible: ... / elif retry: send()` mein expected pairs `eligible, if_false` aur `retry, if_true` hain. Dono headers cite karo. Agar doosri suite explicit `else` se khulti hai to us physical line ki bhi zaroorat hai. Comment mein likha `# else:` transition nahi hai.
6. Compound claim ke static aur runtime fragments ko alag obligations ke saath review karo. Verified guard ka ID runtime judgment mein kabhi transfer nahi hota.

### Implementation ko source order mein padho

Neeche numbers `src/eere/guards.py` ki lines hain. Ek multiline Python statement ko uske opening aur closing line ke saath padha gaya hai.

| Lines | Simple Hinglish walkthrough |
| --- | --- |
| 1–6 | Module ka contract padho. Original expression ke inclusive lines, exact spelling, outer-to-inner order aur existing branch values provisional hain. Subrat ke producer ke saath confirmation pending hai. |
| 8–14 | `ast` syntax nodes deta hai. `io` se string ko line stream banate hain. `tokenize` keywords aur punctuation deta hai. `bisect_left` sorted positions mein khojta hai. Mapping ID lookup aur Sequence ordered input hai. Dataclass fields rakhta hai, replace naya result banata hai, UUID IDs ka type hai. |
| 16–30 | K2.1 trace aur K2.2 ke decision, lexical-owner aur validation helpers reuse hote hain. Baaki imports existing shared symbols, queries, graph, obligations aur versioned source locations hain. |
| 33–45 | Frozen proposition mein pehle answer ID, zero-based claim index aur obligation ID hain. Fragment reviewer ke exact shabd hain. Owner ID, site aur callee spelling occurrence select karte hain. Conditions assertion ka ordered input hain. Constructor ke baad tuple copy caller ki list ki later mutation se bachati hai. |
| 48–56 | Judgment wahi teen IDs rakhta hai. Associations tuple mein bachte hain, decision state batata hai aur reason gap samjhata hai. Empty tuple default hone se failure ke saath supporting evidence leak nahi hota. |
| 59–78 | Function, async function aur class bodies lexical boundaries hain. Loop, context manager, exception suite, pattern match, inline conditional, Boolean evaluation, comparison, lambda, comprehension, generator aur assertion ke andar call ke liye yeh baseline conservative hai. |
| 81–94 | Header reader physical lines unke asli terminators ke saath rakhta hai. Tokenization ke liye doosri copy mein newline normalize hoti hai. Zero-width DEDENT hata kar token aur uska start coordinate parallel lists mein rakhte hain. |
| 95–97 | AST ka column UTF-8 byte offset hai. Line ka byte prefix decode karke character count milta hai. Binary search se token index nikalta hai. Unicode guard mein yeh farq matter karta hai. |
| 99–104 | AST If ke start par keyword milta hai. Agle token se expression shuru karte hain aur leading comment/newline trivia skip karte hain. |
| 105–111 | Test node ke end se suite colon dhoondhte hain. Isse `items[1:3]` ka colon galti se header end nahi banega. Colon ke just pehle se peeche aakar final expression token milta hai. |
| 112–119 | Pehle token ka left aur aakhri token ka right coordinate lo. Original lines ka slice banao. Last line ka suffix aur first line ka prefix hatao. Join se internal whitespace, parentheses aur CRLF bachte hain. Boolean flag branch enum value chunta hai, file ID aur inclusive lines condition ki provenance hain. |
| 120–126 | Required set mein complete header lines aati hain. False suite par true body ke baad agla real elif/else keyword khoj kar uski transition line add karo. Condition aur evidence lines saath lautte hain. |
| 129–142 | Call se parent ki taraf chalo. Pehle guards khaali, owner module-level aur support possible hai. Function/class body milte hi K2.2 declaration se owner lo aur ruk jao. Default/decorator jaise header expressions ko unsupported mark karo. |
| 143–151 | If test ke andar call khud us branch ki body mein nahi hoti. Body ya alternative ke liye parent aur polarity append karo. Unsupported ancestor mile to flag set karo. Next parent tak badho aur end mein reversed chain do. |
| 154–157 | Index zero outer hai, last index inner hai aur beech ke sab middle hain. Individual line numbers multiple middle guards ko alag dikhate hain. |
| 160–173 | Actual chain se bahar ka item milne par expression aur location match karke flipped polarity pehchano. Baaki new items unrelated hain. Source item assertion se absent ho to uska position aur line batao. Same members ki sequence alag ho to order/multiplicity issue hai. |
| 176–190 | Public function query, obligation aur trace leta hai. Star ke baad mappings aur ordered collections keyword se pass hote hain. Shared obligation validator anchor aur query check karta hai. Trace ka query ID aur revision bhi milna chahiye. |
| 191–201 | Sirf guard/runtime kinds accept hote hain. Scoped graph aur trace citations revalidate hote hain. Har association ke answer, claim, obligation, fragment aur site check hote hain. Owner graph mein hona chahiye. Invalid handoff par ValueError milta hai. |
| 202–222 | Pehle insufficient judgment banao. Zero mappings par wahi lautao, multiple par ambiguous copy lautao. Ek runtime mapping ho to authentic record ki kami batao. Is point tak koi support ID add nahi hua. |
| 223–233 | Ek static mapping se site lo. Current claim ki same-file citations chuno. Inclusive ranges ka union `covered` hai. Required call lines uske subset honi chahiye. Ek bhi line chhoote to call-site reason do. |
| 234–246 | File extension check karo. Revalidated snapshot ka text parse karo aur wahi tree K2.2 syntax index ko do. Har child ka parent dictionary mein rakho, kyunki standard AST nodes apna parent store nahi karte. |
| 247–263 | AST calls mein exact start/end aur independently supplied callee spelling dekho. Lexical owner match hone par context candidate rakho. Graph mein calls relation, owner, site aur spelling se ordered candidates lo. Asserted guards aur target resolution selection mein use nahi hote. Unresolved callee ki spelling par lexical statement possible hai, resolved target identity ka verdict K2.2 ka hai. |
| 264–283 | Kisi side par multiple occurrences ka matlab ambiguity hai. Ek side khaali ho to source/graph disagreement hai. Unique unsupported context ko open rakho. Supported context ke headers se asli conditions nikalo. Syntax/token/recursion failure par open reason do. |
| 284–290 | Source sequence ko pehle graph metadata se milao, phir reviewer ke assertion se. Same expression, location, branch aur position chahiye. Empty sequence ka result open hai. |
| 291–299 | Har guard ki required lines jodo. Set difference aur sorting se exact missing lines predictable order mein milti hain. Gaps ko outer/middle/inner naam se saath report karo. |
| 300–312 | Original citation order mein iterate karo. Required line ko touch karne wale evidence records ke existing IDs tuple mein lo. Frozen judgment ki supported copy return karo. Nayi citation ya graph record generate karne ka step nahi hai. |

`verification.py` mein line 169 ke `_syntax` ko optional parsed tree milta hai. Existing caller ko purana parse behavior milta hai. Line 346 par trace ID/revision check, 351 par citation identity/file/text reread aur 365 par association identity/fragment/snapshot/bounds check alag helpers bane. Definition aur call verifier ab bhi apne supported kinds, owners, claimed symbols, AST aur resolution rules check karta hai. Tests mein `Fixture` synthetic file IDs ko revision aur path se derive karta hai, aur citation IDs shared `evidence_id_for(location)` se aate hain. Shared billing handoff original producer fixtures se source, graph, draft aur recovered citation leta hai.

### Cost aur limits

Ek review file ka AST aur token list memory mein rakhta hai. File ke N nodes aur T tokens par tree walks aur token indexing aam taur par O(N + T) hain. Har matching call ke liye parent depth aur suite membership checks extra hain. Guard header lookup O(log T) plus header/transition scan hai. Source slicing aur callee unparsing apne text/subtree ke size ka kaam karte hain. G asserted aur G actual guards mein mismatch diagnosis worst case O(G²) hai. C citations aur R required lines ke liye final ID selection worst case O(C × R) hai. Covered-line set ki memory distinct cited lines ke saath badhti hai. Graph validation aur claim-local span rereads bhi har review mein chalte hain. Shared reader har reread par containing file ke lines check karta hai. Yeh complexity analysis hai, latency measurement nahi.

Early return, pehle uthne waali exception, loop iterations, short-circuit operands aur call tak pahunchne ke doosre raaste model nahi hote. `if ready and approved: send()` mein combined source condition verify ho sakti hai. `ready and send()` mein operand execution open rehta hai. Nested function body apni invocation ka scope hai. Outer function ke declaration-time guards inner body tak carry nahi hote. Same-line identical calls ko alag karne ke liye future producer ko independent occurrence identity chahiye. Source text caller-supplied pinned snapshot hai, Git object ki authenticity yeh verifier establish nahi karta. Tests synthetic records par real verification code chalate hain. Real repository ingestion, retrieval quality, producer convention compatibility aur runtime accuracy abhi unverified hain.

### Debugging aur interview

- Pehle outer workspace par Git status se “not a git repository” mila. Actual checkout `CodeVeridra` mein tha. Sahi root par branch `feature/eere-evaluation` aur HEAD `85f6baf` verify kiye. Direct sandboxed venv launcher Windows Store interpreter start nahi kar paaya. Existing offline uv environment se Python 3.11.9 chala. Koi package install nahi hua.
- Ruff C408 ne test fixture ke keyword-based `dict()` ko flag kiya. Usi fixture ko dict literal mein badla.
- Dedent regression run mein 64 pass aur 1 fail hue. Ek finished suite ke baad naye `if active` par tokenizer ka DEDENT aur keyword same coordinate share kar rahe the. Lookup ek token jaldi ruk gaya aur expression mein keyword aa gaya. Zero-width DEDENT filter karne se original expression mila. Regression suite mein case bacha hai.
- **AST aur tokens dono kyun?** AST nesting aur branch suite batata hai. Tokens original grouping aur explicit transition locate karte hain.
- **Guard assertion se duplicate call choose karna circular kyun hai?** Jis cheez ko prove karna hai wahi occurrence chunne ka criterion ban jaati hai. Same-line alternatives ko ambiguous rakho.
- **Do alag citations kab jod sakte ho?** Dono reviewed claim mein hon, pinned file match kare aur union call aur har required header/transition cover kare. IDs original citation order mein lautte hain.
- **Guard supported aur job status unknown ek saath kaise?** Pehla source structure ka judgment hai. Doosre ke liye usi run ka authentic record chahiye.
- **Kamlesh ke liye cross-question.** Agar line 1 par `if eligible`, line 3 par `else` aur line 4 par `send()` hai, lines 1 aur 4 ki citations se kaunsa transition unverified rahega?

### Final verification, 9 December 2026

Repository root se `UV_NO_SYNC=1`, `UV_OFFLINE=1` aur `UV_NO_ENV_FILE=1` ke saath existing environment use hua.

| Command | Observed result |
| --- | --- |
| `uv run pytest tests/eere/test_guards.py -q` | 66 passed |
| `uv run pytest tests/eere/test_verification.py tests/eere/test_symbol_verification.py -q` | 67 passed |
| `uv run pytest tests/eere -q` | 215 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | 19 passed |
| `uv run pytest -q` | 553 passed |
| `uv run pytest tests/eere --cov=src.eere --cov-branch --cov-report=term-missing -q` | 215 passed. Statements 510/517 (98.65%), branches 210/218 (96.33%), combined 97.96%. Guard module 166/170 statements, combined rounded 97%. |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check src tests` | 38 files already formatted |
| `uv run pytest tests/eere/test_guards.py::test_shared_billing_draft_to_revised_handoff tests/eere/test_guards.py::test_complete_billing_handoff -q` | 3 passed. Original transported graph and fresh revised answer plus separate positive/negative compound cases. |
| `git status --short --branch` | Feature branch one ahead of cached upstream. Member log modified. Guard and verification modules plus three K2 test files untracked. Index empty. |

Coverage ke extra JSON summary par PowerShell ConvertFrom-Json error aaya. Existing coverage data ko `uv run python -m coverage json -o -` se stream karke Python json reader se exact totals nikale. Guard module mein lines 103, 110, 142, 145 uncovered hain. Shared-source format check ka scope src aur tests tha. Prior wider Ruff check mein `docs/PROJECT_MEMORY.md` ke code block ka known formatting issue hai. File is milestone mein untouched hai.

### K2.4 proposal · approval pending

K2.4 ka proposed topic hai **claim aur obligation ke hisaab se verification judgments ka handoff**. Ek answer mein “symbol defined hai”, “yeh call guarded hai” aur “job mein chala” teen independent assertions ho sakte hain. Ek successful fragment se baaki fragments ko success assign karne par answer galat certify ho sakta hai.

1. Pehle aggregation policy approve karo. Input ek validated query, pinned revision, ek answer version, K1 obligations aur human-reviewed associations ho. Output mein har fragment ki identity aur individual verdict bache. Missing association, ambiguity aur conflict explicitly open rahen.
2. K2.1 se ordered traces ek baar lo. Definition/call fragments K2.2 ko aur lexical/runtime fragments K2.3 ko dispatch karo. Supporting IDs sirf successful fragment se usi claim aur obligation ke liye lo.
3. Output ordering aur obligation-level completeness ki decision table likho. Multiple fragments ke disagreement par open reason rakho. Revised answer ko uske naye answer ID se phir review karo.
4. Acceptance cases mein empty input, mixed outcomes, conflicting associations, duplicate citations, same obligation across claims, wrong revision, revised billing answer aur deterministic replay rakho. Existing regressions, full suite, coverage aur Ruff phir chalao.
5. Yeh sirf proposal hai. K2.4 implementation ke liye Kamlesh ki explicit approval pending hai. K2 local commit sab chaar parts verified hone ke baad separate release decision hai. GitHub push K8 tak deferred hai.

## 9 December 2026 · K2.4 Unified Verifier Handoff and Review · design review

Branch `feature/eere-evaluation`, local K1 HEAD `85f6baf9428bd51ec129045ed3c7699b005e242f`, cached upstream `c9e5561`, index empty. K1 commit mein obligations.py, uske tests aur member log hain. Pending K2 paths neeche commit inventory mein diye hain. Shared schemas aur integration tests ka foundation se diff khaali tha. Offline existing Python 3.11.9 environment mein baseline dobara chalaya.

| Observed check | Result |
| --- | --- |
| `uv run pytest -q` | 553 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | 19 passed |
| `uv run pytest tests/eere --cov=src.eere --cov-branch --cov-report=term-missing -q` | 215 passed. Coverage JSON totals 510/517 statements and 210/218 branches |
| `uv run ruff check src tests` and `uv run ruff format --check src tests` | Lint passed, 38 files already formatted |
| Two named billing tests from the K2.3 final checklist | 3 synthetic cases passed |

### Theory aur proposed API

Invoice audit mein teen sawal alag hain. Invoice bana? Manager ki approval required thi? Paisa transfer hua? Invoice ki copy pehle sawal ka evidence ho sakti hai. Bank transaction ke liye alag record chahiye. Ek answer mein multiple assertions hone par har assertion ka result aur uski evidence lineage sambhalna zaroori hai.

Pipeline ka har stage ek specific kaam karta hai. Function composition mein pehle ka output agle ka input banta hai. Orchestrator stages ko order mein chalata hai aur obligation kind se verifier chunta hai. Aggregation verified rows ko claim aur obligation ke hisaab se group karti hai. Same row dono views mein apni identity rakhti hai.

Proposed entry point in `src/eere/review.py`: `review_answer(query, answer, *, obligations=None, propositions, evidence, files, source_texts, nodes, symbols, relationships, previous_answer=None) -> AnswerReview`. Omitted argument par K1 chalao. Explicit empty sequence ko empty hi rakho. Obligations aur ordered inputs ko ek baar materialize karo. Supplied obligation batch ki query/revision provenance verify karo, especially unanchored records jinke shared model mein revision field nahi hai. External producer ke liye query ID, pinned revision aur ordered obligations ka EERE-local batch envelope rakho.

1. Input mein human-declared proposition slots hon. Key: query/revision, answer ID, zero-based claim index aur reviewer ka stable claim-local ordinal. Exact fragment ko disambiguate karne ke liye claim text mein character start/end validate karo. Ek slot ki independent obligation links alag review rows hain. Ek link ke competing site/symbol interpretations candidates hain. Alternative obligation assignments ko reviewer ambiguous group mein de. Inmein se koi candidate khud se mat chuno. Unmapped slot ka bhi record rakho. Human list se hi gaayab proposition automatic discovery ke bahar hai.
2. Pehle IDs, types, candidate ownership, fragment, graph scope, obligation links, answer version aur pinned evidence validate karo. Invalid record milne par whole call fail karo. Zero routed rows par bhi envelope validate ho. K2.1 ke traces ek baar banao. Har routed row ko sirf uska trace do. K2.2 handles definitions/call targets. K2.3 handles guards/runtime. Original leaf decisions, reasons, ordered alternatives aur supporting IDs preserve karo.
3. Claim view answer order mein, slots reviewer ordinal mein, obligation view K1/supplied order mein rakho. Same slot ke links obligation order mein. Evidence ka summary ordered first-use union hai. Har original row ki ordered evidence tuple aur row references intact rakho. Graph occurrences ko deduplicate karne se ambiguity chhup sakti hai.
4. Frozen local report mein trace/claim text, citation IDs, proposition keys, reviewed links, child judgments, obligation kind/requirement/anchor, scope limitations aur aggregate reasons rakho. Mutable input lists retain mat karo. K3 ko gaps, observed reasons aur provenance milte hain. Missing/unavailable classification availability assessment ke baad K3 ka kaam hai.

### Aggregation policy for approval

Har group ke facts alag rakho: supported count, open rows, unassociated slots, omissions, ambiguity aur conflicts. Display precedence conflict, ambiguity, mixed support, open, phir all reviewed supported. Empty groups ke liye explicit scope state pehle check karo. Uncited aur unassociated independent claim flags hain. Natural-language semantic equivalence aur inventory completeness human review par depend karte hain.

| Input | Internal review outcome |
| --- | --- |
| Nonempty group, every required listed row supported | All reviewed supported, scoped to declared inventory |
| Some supported, some open | Partial, with row-local IDs and remaining reasons |
| None supported, missing site/citation or unsupported syntax | Open, preserve individual reasons |
| Missing link on declared proposition | Unassociated proposition, no invented obligation ID |
| Multiple competing interpretations | Ambiguous, retain alternatives |
| Mutually exclusive assertions for the same independently identified occurrence | Conflict, retain both results, never vote |
| Target mismatch or incorrect guard conditions | Open, preserve K2.2 mismatch or K2.3 decision and guard reason |
| Obligation has zero links | Omitted from review, retain obligation ID, kind and requirement |
| Runtime positive or negative | Open, no runtime supporting IDs |
| Guard supported and runtime open in one sentence | Partial claim, distinct obligation results |
| Zero obligations | No obligations assessed; K1 can miss a question form |
| Claims present, zero associations | All claims unassociated, all supplied obligations omitted |
| Zero answer claims | Current shared schema rejects input. A valid answer can still have zero reviewed rows |

A failed citation on one claim and sufficient evidence on another are compatible observations. Conflict requires demonstrably competing assertions on the same subject/site/scope, or a reviewer-declared incompatibility. Natural-language contradiction detection is outside this baseline. Existing shared recovery statuses remain satisfied, missing and unavailable. No recovery record or search action is produced at this stage.

### Acceptance and release plan

- Parameterize four kinds. Assert exact proposition key, leaf decision, reason, occurrence and supporting IDs. Include a supported definition, resolved call, nested guards and open positive/negative runtime.
- Label independent slots, multiple links per slot, competing alternatives, compound claims, several claims per obligation, unsupported syntax, wrong target, wrong guard polarity, zero candidates, unaddressed obligations and unassociated claims. Verify both directions of the membership index, flags and conservative conflict handling.
- Reuse the same citation across valid rows. Check stable first-use union and all original row links. A sibling claim, different file or revision cannot donate support. Test overlapping spans, duplicate citation within a claim, replay, reordered lookup maps and input mutation after return.
- Reject wrong query/version/revision, stale proposition, duplicate keys, wrong candidate kind, dangling IDs and empty answer claims. Test new answer IDs, unchanged coherent K1 obligation IDs, explicit empty obligations, K1 returning empty, no rows, and valid uncited claims.
- Keep original two-obligation billing case. Add an extended K1 billing question asking which function charge calls as well as its guards and last-job runtime. Existing resolved call edge exercises K2.2, original headers exercise K2.3. On revised answer, call and guard support coexist with open runtime. Standalone definition fixture supplies and checks its own defines edge.
- Proposed implementation sequence: local immutable records, batch and slot validation, one trace pass, typed routing, two grouping views and K3-facing report, synthetic replay tests, then full verification. Index/group cost expected linear in records plus evidence uses for already ordered input. Ordinal sorting can add O(P log P). Existing per-row graph, AST and citation rereads are additional. Pairwise conflict comparisons within a group of k rows can cost O(k²).
- Run focused review tests, all EERE tests, shared integration, full suite, EERE statement/branch coverage with meaningful uncovered-path review, Ruff lint and src/tests format, original and extended billing handoff. Audit repeated validation cost, shared helpers, deterministic output and immutable records. Record actual failures/fixes and producer limitations. Review exact diff, cached diff and final Git status.
- Proposed eight paths for the eventual local commit: `src/eere/verification.py`, `src/eere/guards.py`, `src/eere/review.py`, `tests/eere/test_verification.py`, `tests/eere/test_symbol_verification.py`, `tests/eere/test_guards.py`, `tests/eere/test_review.py`, `docs/members/KAMLESH_DEV_LOG.md`. The two review paths are proposed. Suggested message: `feat(eere): verify claim-local evidence and aggregate proposition reviews`.
- Upstream dependencies: Subrat's ordered graph occurrences, guard convention and pinned source; Dinesh's ordered claim-local citations and answer versions; human-reviewed association completeness. Real-repository producer integration and authentic runtime verification remain unverified. Known PROJECT_MEMORY formatting issue is separate. This entry records design only. Implementation approval, eventual local commit approval and K8 publication are distinct gates.


## 9 December 2026 · K2.4 implementation and complete K2 acceptance

Branch `feature/eere-evaluation` par local K1 commit `85f6baf9428bd51ec129045ed3c7699b005e242f` verify hua. Implementation se pehle existing suite ke 553 tests pass hue. Shared contracts aur integration tests ka foundation se diff khaali tha. Existing five untracked K2 Python files aur modified member log preserve kiye. Is step mein `src/eere/review.py`, `tests/eere/test_review.py` aur yeh log change hue.

### Billing example aur public entry point

Invoice audit mein “approval ki policy kya hai?” aur “payment hua tha?” alag questions hain. Source mein policy mil sakti hai. Payment ki observation ko transaction record chahiye. Extended synthetic billing fixture mein query hai “Which function does charge call? What guards send(), and did it run in the last job?” K1 ne teen obligations banaye. K2.1 ne revised answer ki ek claim-local citation ko lines 2–4 tak trace kiya. K2.2 ne resolved send target verify kiya. K2.3 ne ready ke andar approved guard verify kiya. Last job ke execution ka record absent tha. K2.4 ne teen rows preserve ki, answer partial raha aur common citation ID summary mein ek baar aayi. Original fixture mein revised answer ke do claims hain. Guard claim supported aur runtime claim open raha. Dono fixtures mein initial line-4-only citation se outer guard missing raha.

```python
report = review_answer(
    query, revised_answer, previous_answer=draft,
    propositions=reviewed_slots, evidence=evidence,
    files=files, source_texts=source_texts, nodes=nodes,
    symbols=symbols, relationships=call_occurrences,
)
for claim in report.claims:
    for row in claim.summary.rows:
        print(row.key, row.leaf.decision, row.leaf.reason, row.leaf.supporting_ids)
```

Example existing input records ki variable names dikhata hai. `obligations=None` par K1 chalta hai. Explicit empty sequence se caller ka empty assessment scope preserve hota hai. External nonempty inventory ke liye `ObligationBatch(query_id=..., revision=..., obligations=tuple(...))` pass karo. Report mein inventory origin, matching query/revision aur poori ordered obligation records milti hain. Yeh declaration producer authentication nahi hai.

### Source walkthrough · review.py ki har executable statement ko order mein padho

Table mein ek Python statement ki continuation lines saath di gayi hain. Character range Python string indices use karti hai: zero-based start inclusive, end exclusive. Source citation line numbers ka shared one-based inclusive convention alag hai.

| Lines | Simple Hinglish explanation |
| --- | --- |
| 1–5 | Docstring scope batati hai. “All reviewed supported” supplied inventory ka verdict hai. Association ki correctness aur completeness ka independent review chahiye. |
| 7–14 | Counter competing groups ki size ginta hai. defaultdict nayi grouping list banata hai. Iterable ek-pass input, Mapping lookup aur Sequence ordered input ke types hain. dataclass result fields rakhta hai. StrEnum readable state value deta hai. combinations ek group ke har unordered pair ko dekhta hai. UUID aur NonNegativeInt identifiers aur nonnegative indices check karte hain. |
| 16–32 | Guard verifier, K1 generator, symbol verifier, graph validator aur claim tracer existing modules se aate hain. Shared imports query, revision, graph, symbol, evidence aur obligation contracts ko specify karte hain. Yahan source parser ya resolver dobara implement nahi hua. |
| 35–42 | Input base model frozen aur strict hai; unexpected fields reject hote hain. Batch par query ID aur repo/commit pin poori ordered obligation tuple par apply hota hai. Anchor absent ho tab bhi declared batch revision compare kar sakte hain. |
| 45–50 | RowKey mein claim index, reviewer ordinal aur obligation ID hain. Is local key ka enclosing report query, revision aur answer ID deta hai. Ek hi ordinal do alag claims mein valid hai. |
| 53–58 | Link ek obligation select karta hai. Candidates us link ki possible interpretations hain. Empty tuple ka matlab interpretation missing hai. Same alternative_group ke links ek slot ki competing obligation assignments hain. incompatible_with reviewer ke explicit row references hain. |
| 61–70 | Slot par query, revision, answer version aur claim index bind hote hain. Ordinal same claim ki propositions ko alag karta hai. Start, end aur exact fragment milkar repeated wording ko locate karte hain. Zero links wala material fragment bhi inventory mein bachta hai. |
| 73–81 | Local states conflict, ambiguous, partial, open, all reviewed supported, unassociated, omitted aur no obligations assessed hain. Shared recovery statuses ko K2.4 assign nahi karta. |
| 84–94 | Frozen row mein identity, original typed leaf aur optional alternative group hai. Property true tab hoti hai jab link independent ho aur leaf supported ho. Isliye successful conditional interpretation apne aap evidence select nahi karti. |
| 97–108 | Conflict dono row keys aur reason rakhta hai. Summary display state, original rows aur first-use evidence tuple rakhti hai. Kisi parent ka display label original leaf ko overwrite nahi karta. |
| 111–123 | ClaimReview exact K2.1 trace, reviewer slots aur summary deta hai. Citation tuple empty ho to uncited flag hai. Kisi row par actual candidate association na ho to unassociated flag hai. Ek claim cited aur unassociated dono ho sakti hai. |
| 126–142 | ObligationReview requirement ko uske rows se jodta hai. AnswerReview mein current aur previous answer identity, snapshot, inventory source, claims, obligations, conflict pairs aur overall summary hain. Sab returned collections tuples hain. |
| 145–155 | Sirf None par existing K1 generator call hota hai. Supplied envelope ko fields se revalidate karo, query ID aur poora CommitRef match karo, phir original order mein supplied inventory lo. |
| 156–164 | Bare strings/mappings jaise malformed “empty” inputs reject karo. Bare nonempty sequence mein provenance absent hai, isliye envelope maango. Valid empty sequence ko explicit_empty origin do. |
| 167–180 | Kind definition/call hai to Proposition required hai. Guard/runtime ko GuardProposition chahiye. Har candidate ka type aur exact slot fragment check hota hai. Candidate ke remaining IDs aur site ko existing leaf validator check karta hai. |
| 181–188 | Sahi leaf verifier ko query, obligation, sirf us claim ka trace, candidates aur graph do. Output ki decision, reason, supporting IDs aur occurrence alternatives asli leaf mein bachte hain. Key bana kar result ko row mein wrap karo. |
| 191–200 | Incoming slot inventory ek baar consume karo. Wrong input type reject karo. Pydantic JSON round-trip se nested dataclasses aur model_copy se aaye fields bhi reconstruct aur revalidate hote hain. Serialization warnings ko error banaya hai. |
| 201–211 | Query/revision/answer match ke baad claim-index aur ordinal ki key banao. Duplicate identity aur non-existent claim reject karo. Model negative indices pehle hi reject karta hai. |
| 212–220 | Trace se exact claim string lo. Nonempty range bounds aur substring equality check karo. Links ko canonical obligation order mein copy karo. Indexed slots ko claim index aur ordinal se sort karke tuple lautao. |
| 223–234 | Link IDs ki list banao. Duplicate aur unknown ID reject karo. Counter se har competing group ke members gino; singleton alternatives malformed hain. Rank lookup se deterministic link order milta hai. |
| 237–246 | Row key se stable output position ka map banao. Explicit conflict references self-reference ya dangling ho to fail karo. Pair ko row order mein normalize karke human-reviewed reason store karo. |
| 247–256 | Automatic rule sirf independent call_target rows ke supported/target_mismatch verdicts use karta hai. K2.2 in dono tak unique source occurrence, resolved edge aur corroborated declaration ke baad pahunchta hai. Uska original Binding aur obligation ID group key hai. Missing citation ya ambiguous call se occurrence guess nahi karte. |
| 257–270 | Same group ke pairs mein claimed symbol IDs compare karo. Different targets ko incompatible record karo. setdefault existing explicit reason ko preserve karta hai. Final pairs ko row order se sort karke immutable Conflict records banao. |
| 273–278 | Group rows ko tuple mein freeze karo, independently supported rows chuno, phir unke existing evidence IDs se ordered dict banao. Dict ki keys first-seen order rakhti hain. Original row ki evidence tuple untouched hai. |
| 279–294 | Empty group ko uske context ka empty state milta hai. Phir conflict aur ambiguity ko precedence hai. Nonempty group mein sab supported aur zero gaps ho to scoped success. Kuch support ho to partial. Baaki open. IDs yahan supported rows ka index hain; inhein answer-wide truth proof mat padho. |
| 297–315 | Public function keyword inputs aur return type declare karta hai. Query, current answer aur supplied previous answer ke models validate hote hain. Shared answer contract minimum ek claim maangta hai. |
| 316–329 | Obligation IDs index karo. Dictionary mein count ghate to duplicate ID hai. Rank map banao. Relationships ki ordered tuple banao, nodes aur shared graph validate karo. Unreferenced foreign file ya unknown text-map key bhi snapshot se bahar hai. Empty review bhi is check se guzarta hai. |
| 330–345 | Graph arguments ek jagah collect karo. K2.1 ko exactly ek baar call karo. Saare claims ke spans, text aur citation order wapas milte hain. Previous answer supplied ho to existing handoff validator new answer ID aur same query enforce karta hai. |
| 346–354 | Cited IDs ka membership set banao. Supplied evidence map ki keys check karo. Uncited extra evidence ka model aur snapshot readability bhi check karo. Extra evidence valid hone se usko kisi claim mein cite karne ka haq nahi milta. |
| 356–370 | Slots validate aur order karo. Separate lists claim aur obligation membership ke liye hain. Har slot ko preserve karo, har link ko exactly ek row banao, wahi immutable row teen indexes mein rakho. Conflict declarations row keys se jodo. |
| 372–385 | Explicit aur established call conflicts nikaalo. Affected row keys ka set banao. Har trace ke liye slots aur summary banao. Zero-link slot gap hai, aur zero-row claim unassociated display leti hai. |
| 386–396 | Har obligation par iterate karo, chahe koi row na ho. Empty membership omitted hai. Answer-level gaps mein unlinked slots, unassociated claims aur unaddressed obligations aate hain. |
| 397–413 | Final summary mein no obligations assessed aur nonempty inventory ke zero reviews ko alag rakho. Current/previous identity, ordered views, conflicts aur summary frozen AnswerReview mein return karo. Malformed handoff ke liye partial report publish karne ka path nahi hai. |

### Architecture, complexity aur review boundaries

Human-reviewed slots aur links ki zaroorat abhi bhi hai. Requirement ki natural language associated symbol ke semantically equivalent hai ya nahi, yeh automatic check nahi hota. Human inventory se missing material proposition independent labels ke bina undetected reh sakti hai. Isliye supported proposition count aur complete-answer accuracy alag measurements hain. Ek version ka report us version ke scoped keys se padho. Fresh answer par previous slots reject hote hain. Runtime ke positive aur negative fragments ke supporting IDs khaali rahe.

K2.4 mein AST extraction, binding resolution, guard comparison aur runtime proof logic duplicate nahi hain. Orchestrator graph envelope ko zero rows par bhi validate karta hai; existing leaf functions apne public boundary checks repeat karte hain. Yeh repeated work maintenance aur performance ka real trade-off hai. Reviewed slots ka deep snapshot caller mutation se bachata hai aur serialization cost add karta hai. P slots sort karne mein O(P log P), har slot ki L links sort karne mein O(L log L), aur row/evidence views banane mein unki membership aur ID uses ke proportional work hai. Same binding aur obligation wali k rows ki conflict comparison O(k²) hai. F output conflicts ko order karne mein O(F log F) hai. Memory mein traces, slots aur rows ke saath conflict pairs bhi rehte hain. Graph revalidation, span rereads aur leaf AST parsing ka cost is grouping estimate ke upar hai. Latency benchmark nahi chalaya gaya.

### Actual debugging, uncovered paths aur verification

Pehle focused run mein 38 tests pass hue. Initial Ruff run ne implementation aur fixture mein C408 dict-construction aur do unused unpacked test variables (RUF059) report kiye. Dict literals aur unused placeholders se fix hua. Baad mein ek aur unused test binding ko isi tarah correct kiya. Architecture review mein empty-sequence type checks, supplied batch aur answer model revalidation, canonical nested link order, node checks aur same-obligation conflict scope explicit kiye. Original billing revision ko shared fixture ke actual two-claim shape mein rakha. Targeted tests mein guard disagreement, cross-revision unused file, malformed unused evidence, different row-local ID order, a competing supported/mismatched pair aur positive/negative runtime conflict cover kiye. Final checks mein pytest failure nahi aaya.

| Actual command (existing offline environment, Python 3.11.9) | Result |
| --- | --- |
| `uv run pytest tests/eere/test_review.py -q` | 46 passed |
| `uv run pytest tests/eere/test_verification.py tests/eere/test_symbol_verification.py tests/eere/test_guards.py -q` | 133 passed |
| `uv run pytest tests/eere -q` | 261 passed |
| `uv run pytest tests/integration/test_shared_contracts.py -q` | 19 passed |
| `uv run pytest -q` | 599 passed |
| `uv run pytest tests/eere --cov=src.eere --cov-branch --cov-report=term-missing -q` | 261 passed. 737/744 statements (99.06%), 284/292 branches (97.26%). Combined 98.55%. review.py 227/227 statements and 74/74 branches. Counts checked from coverage JSON. |
| `uv run ruff check src tests` | All checks passed |
| `uv run ruff format --check src tests` | 40 files already formatted |
| `uv run pytest tests/eere/test_review.py::test_billing_handoff tests/eere/test_guards.py::test_complete_billing_handoff tests/eere/test_guards.py::test_shared_billing_draft_to_revised_handoff -v` | 5 passed. Two K2.4 cases (original and extended), two K2.3 runtime-polarity cases and one K2.3 revised-answer handoff. |

Remaining EERE misses ka manual review: guards.py 102→103 aur 109→110 token trivia skip paths hain. 138→142 declaration header/default context aur 144→145 if-test context ko unsupported mark karte hain. verification.py 331→332 misindexed file, 338→339 misindexed graph node aur 404→405 unknown owner/claimed symbol ke rejection paths hain. 481→488 zero-line file ke syntax-loader branch ko cover karta hai. In paths ko covered claim nahi kiya gaya. K2.4 ka measured 100% statement/branch result completeness ya real-world accuracy ka estimate nahi hai.

### S1 handoff notes for future K3/K4

Subrat ke published S1 commit `d7eb0d30169a69aad9168378371e72471a7d5647` ki prior **static review** par based dependency: accepted maps pinned repo/commit/path aur exact decoded lines deti hain. Targeted source read ke liye dono maps aur relevant discovery/content skip reasons chahiye. Discovery budget aur malformed listing ke kuch failures plain ValueError hain. Producer/consumer follow-up mein stable reason codes aur actual ingestion output par direct validate_evidence test (including wrong revision) useful hain. Accepted-byte budget total I/O limit nahi hai. Real-repository ingestion → EERE run is milestone mein verify nahi hua. S1 branch integrate nahi hui. Subrat ki graph convention confirmation, Dinesh ki claim-local citations/answer versions aur human labels upstream dependencies hain.

### Interview practice aur handoff

- **Q. Candidate individually supported ho aur group ambiguous kaise ho sakta hai?** Leaf us interpretation ke under evidence assess karta hai. Reviewer ne competing assignment resolve nahi ki, isliye row ka conditional evidence summary ko unconditional support nahi deta.
- **Q. Missing evidence aur conflict mein farq?** Ek claim mein line 4 aur doosre mein lines 2–4 ho sakte hain. Coverage difference disagreement nahi hai. Same resolved occurrence aur scope ke liye do different claimed targets genuine incompatibility hain.
- **Q. Summary deduplication audit ko kaise preserve karti hai?** First-use union display ke liye hai. Original ordered supporting IDs har leaf par rehte hain, aur row key se claim/obligation dono milte hain.
- **Q. Zero obligations par result kya hota hai?** No obligations assessed. Unknown question form ko K1 miss kar sakta hai. Independent labels coverage assess karte hain.
- **Kamlesh ke liye cross-question:** Do identical “send” substrings ek claim mein alag calls refer karte hain. Character range aur ordinal kaunsa ambiguity solve karte hain, aur actual source occurrence uniquely establish karne ke liye phir bhi kaunsa evidence chahiye?

Local commit inventory: `src/eere/verification.py`, `src/eere/guards.py`, `src/eere/review.py`, `tests/eere/test_verification.py`, `tests/eere/test_symbol_verification.py`, `tests/eere/test_guards.py`, `tests/eere/test_review.py`, `docs/members/KAMLESH_DEV_LOG.md`. Proposed message: `feat(eere): verify claim-local evidence and aggregate proposition reviews`. Separate local commit approval pending. GitHub push K8 tak deferred hai. Known PROJECT_MEMORY.md formatting issue unrelated hai; src/tests formatting check ka result upar diya hai.

## 10 December 2026 · K3.1 correction and stabilization review

Branch `feature/eere-evaluation`, HEAD and stable K2 checkpoint `ce211b309fc257ced36d1086db297283c2507f0e`. Pehle working tree mein 5 tracked edits aur 3 new files the. Full pytest run mein 642 pass aur 9 fail hue. Saare failures `tests/eere/test_diagnosis.py` mein the. K2 snapshot mein 599 repository cases, unmein 261 EERE aur 19 shared integration cases the. Correction approval sirf K3.1 ke liye mila.

### Public API ka break kaise hua

K2 ke frozen dataclasses `PropositionJudgment` aur `GuardJudgment` the. Example: `leaf = verify_guard(**data)` ke baad caller seedha `leaf.supporting_ids` padhta tha. OpenCode ne har return ko pair bana diya. Python tuple par judgment ke attributes nahi milte. Us change ko chalane ke liye review router mein `leaf, _ = verifier(...)` aur K2 tests mein unpacking ya `[0]` add hua. Aisa test sirf badla hua calling convention exercise karta hai. Return contract restore karne ke baad original router aur dono test files ka Git diff checkpoint se khaali hai. K2 callers ka behavior ab original tests khud exercise karte hain.

Broken implementation ke extractor alag judgment/detail arrays lete the. `zip` unequal lengths ko silently truncate kar sakta tha. Empty detail par fake zero-line site banane ka path tha. Guard difference mein readable text use ho raha tha. Availability extractor successful source reread par AUTHENTICATED likhta tha, runtime supporting IDs ko job evidence maan sakta tha aur missing observations ki assessment khud karta tha. Report builder error strings ke saath successful object return kar sakta tha. Earlier verification ke against independently repeatable evidence: failures neeche hain, old callers edit hue the, aur provenance test DECLARED aur AUTHENTICATED dono accept karta tha. Kisi unseen OpenCode report ke commands ya counts assume nahi kiye.

### Nau failures ka audit

Line references is table mein pre-correction working copy ke hain. Pytest ka actual exception, test ka intended behavior aur uski current regression protection ek saath diye hain.

| Original test | Expected aur actual | Root cause aur ownership | Correction aur regression |
| --- | --- | --- | --- |
| `test_extract_proposition_diagnostic_facts_missing_citation` | Line 545 par 1 missing-citation fact expected, list length 0. | Setup mein associations aur required lines dono empty. Extractor ka `not supporting_citation_ids and required_lines` false. Association absent ho to required site established nahi thi. | Real call-target fixture, associated site aur zero claim citations se verifier chalta hai. Ek typed gap, exact site, empty evidence IDs aur wording change ke baad same fact assert hote hain. Association hataane par distinct association gap bhi check hota hai. |
| `test_extract_guard_diagnostic_facts_guard_evidence_missing` | Line 804 par at least 1 gap expected, mile 0. | Setup ne line 2 required aur covered dono likhi. Comment data se disagree karta tha. | Real synthetic file mein ek citation hata kar outer, middle, inner aur call-site cases chalaye. Har case exact missing line aur position check karta hai. |
| `test_extract_availability_facts_obligation_not_assessed` | Line 1035 par 2 obligation records expected, count 1. | Extractor ka runtime branch sirf runtime_record emit karta tha. Test ki two-record expectation bhi later automatic assessment maangti thi. | Automatic extractor defer hua. Valid obligation with empty judgment and observation inventories validate hota hai. Test explicit `None` result check karta hai, isliye report generate karne ki regression bhi pakadta hai. |
| `test_generate_diagnostic_report_validation_error_on_mismatch` | Line 1144 par expected ValueError raise nahi hua. | Validator ko IDs milti thi par usne unhe compare nahi kiya. Index upper bound aur duplicate IDs hi check hue. | Validation shared answer/query linkage aur reconstructed traces use karti hai. Wrong query with a genuine versioned answer raises. Wrong revision, answer, claim and scope cases alag hain. |
| `test_verify_proposition_returns_tuple` | Trace banana tha. Verification line 65 par fixture function iterate karte waqt TypeError. | Test ne local generated value ke badle module-level pytest fixture definition pass ki. Question guard/runtime ka tha aur definition select karne ka fallback bhi galat tha. Tuple expectation unauthorized API thi. | `test_verify_proposition_returns_judgment` mein pytest `symbol_data` inject karta hai. Real call-target verifier se exact class aur supported decision assert hote hain. Definition cases alag se live entry point par exercise hote hain. |
| `test_verify_guard_returns_tuple` | Wahi TypeError, verifier tak execution nahi pahuncha. | Generated local obligations unused the, `obligations_fixture` injected value nahi tha. | `guard_data` function-scoped fixture se original guard return type aur real supported guard check hote hain. |
| `test_k2_proposition_judgment_fields_preserved` | Fields check karne se pehle wahi TypeError. | Fixture definition pass hui. Uske baad definition-kind lookup bhi supplied question par fail hota. | Parameterized K2 field regression symbolic case chalata hai. Answer, claim, obligation, association, supporting IDs aur occurrence target ki values compare hoti hain. |
| `test_k2_guard_judgment_fields_preserved` | Fields check karne se pehle wahi TypeError. | Wahi missing injection. Unpacking aur `hasattr` actual values ki preservation verify nahi karte the. | Usi parameterized regression ka guard case independent fresh fixture banata hai, original ordered citation IDs aur judgment equality check karta hai. |
| `test_static_evidence_not_runtime_proof` | Line 1495 par `"job" in "unknown"` false. | Extractor ne missing anchor ko literal unknown scope diya. Source anchor, line number aur “last job” se concrete run identity establish nahi hoti. String mein “job” khojna semantic test nahi tha. | Positive aur negative execution assertions dono ko real guard verifier mein citations milti hain. Dono open rehti hain, supporting IDs empty aur ek runtime-record-missing fact hota hai. Separate tests wrong job, absent catalog entry aur file-as-run reject karte hain. |

### Data ka safar aur file boundaries

1. K1 query aur pinned snapshot se obligations deta hai. K2.1 versioned answer ki har claim aur uski apni ordered citations ka trace banata hai. K2.2/K2.3 site, owner, syntax, graph aur claim-local coverage ke existing checks chalate hain.
2. Jis return branch par decision milta hai, wahi branch typed detail banati hai. Judgment mein `diagnostics` immutable tuple aur `scope` optional keyword-only field hai. Default empty tuple aur None purane constructors ko chalate hain. `compare=False` se additional metadata purani equality/hash comparison mein nahi aata. New K3 handoff ko verifier-produced scope chahiye. Old manually constructed record ko authenticated ya scoped maan lene ka shortcut nahi hai.
3. `diagnostic_types.py` Pydantic aur shared value types par depend karta hai. Verification us module ko import karta hai, guards verification helpers aur types import karta hai. `diagnosis.py` in dono ke public result records consume karta hai. Leaf verifier validator module ko import nahi karta. K2.4 ka router original judgment ko store karta hai, isliye detail naturally usi leaf par available hai.
4. `validate_diagnostic_inputs` supplied inputs check karta hai aur success par None return karta hai. Report generation, gap prioritization, availability search, final availability decision aur recovery lifecycle ka koi entry point yahan nahi hai. K3.2–K3.4 aur K4 deferred hain.

**Hand-worked example.** Lines 1, 2, 3 par nested `if a`, `if b`, `if c` hain. Line 4 par `send()` hai. Claim ne 1, 3, 4 cite kiya. K2 call ko locate karta hai, graph aur source ke three conditions milte hain, claimed conditions bhi same hain. Header 2 minus covered lines se sirf 2 bachta hai. K2 readable reason missing middle guard batata hai. Fact mein position MIDDLE, condition ki versioned location aur missing lines (2,) milti hain. Wahi source “kal job mein send chala” ke liye actual event record supply nahi karta. Approval policy aur payment receipt ki tarah, source aur execution observation alag sawaalon ka jawab dete hain.

### Implementation walkthrough, source lines ke saath

Neeche line numbers stabilization working tree ke hain. Ek multi-line Python expression ko uske poore statement ke saath padhein.

| `diagnostic_types.py` | Line ka kaam |
| --- | --- |
| 14–62, 65–69 | Har enum member ka explicit string value storage aur replay ki vocabulary hai. Purane codes preserve hue. Reserved codes, jaise runtime_record_unavailable, apne aap emit nahi hote. Guard position mein outer/middle/inner/call_site alag hain. |
| 72–81 | Frozen record assignment reject karta hai, strict types aur forbidden extras malformed payload rokate hain. Scope ki teen lines query ID, full revision aur answer version rakhti hain. |
| 84–103 | AssociationGap ko site ki zaroorat nahi. SiteFact versioned source location rakhta hai. CitationGap ka reason teen allowed codes mein se ek, required inclusive range aur original citation IDs tuple hai. |
| 105–117 | Pehla comparison missing-citation aur empty IDs ko jodta hai. Doosra required file aur range ko associated site ke andar check karta hai. Fail ho to ValueError. Valid model return hota hai. |
| 120–142 | TargetMismatch mein asserted ID/name aur observed ID/name/location alag hain. Observed ID unknown ho sakti hai. OpenBinding uncertain/unresolved enum aur ordered candidate IDs leta hai. Candidate presence aur uniqueness resolution se match honi chahiye. |
| 145–169 | Har graph alternative apni site, spelling, resolution, target aur candidates carry karta hai. Resolved edge ko single target, uncertain edge ko distinct candidates chahiye. OccurrenceGap mein source spellings aur graph alternatives ke ordered tuples duplicate occurrences bachate hain. |
| 171–191 | SourceGap missing declaration, edge, source, unsupported syntax/language jaise allowed reasons ke saath construct detail rakhta hai. GuardGap nonempty one-based missing lines, position aur source site rakhta hai. |
| 193–220 | Asserted aur observed conditions mein expression, polarity aur exact location survive karti hai. Difference literal polarity/order/omission/graph disagreement ko encode karta hai. Validator omission positions aur reason-code combination check karta hai. |
| 223–251 | MissingRuntime mein source association ki site hai. Is record mein koi invented run ID nahi hai. Union allowed fact shapes define karta hai. Observation aur provenance independent enums hain. |
| 254–268 | RuntimeResource mein explicit producer, run ID aur record ID chahiye. ObservationReference expected answer scope se inherit karta hai, obligation, resource aur provenance reference ko saath bind karta hai. |
| 270–293 | AvailabilityFact supplied observation, provenance, inventory completeness aur optional limitation record karta hai. Incomplete inventory ya limited search ko unavailable assertion ka basis banana reject hota hai. Independent authentication contract absent hone par AUTHENTICATED label reject hota hai. |

| `verification.py` | Line ka kaam |
| --- | --- |
| 142–155 | Original dataclass slots ke baad optional keyword-only fields aati hain. Positional caller aur original verdict fields ka order preserve hai. |
| 234–250 | Site aur source spellings record karo. Har matching edge se immutable OccurrenceCandidate banao. Tuple comprehension input order aur multiplicity preserve karti hai. |
| 252–269 | Open binding mein actual resolution/candidates copy karo. Target difference mein claim ka ID/name ek side aur established observation doosri side rakho. |
| 271–309 | Declaration entry absent ho to missing definition. Continued header unsupported hai. Owner mismatch graph/source disagreement hai. Har return existing readable reason bhi rakhta hai. |
| 310–331 | File aur declaration identity ek baar compare hoti hai. Body/header mismatch ya wrong claimed name par actual observed declaration name aur range capture hote hain. Symbol ID tabhi attach hoti hai jab inspected declaration se corroborated ho. |
| 332–377 | Defines-edge count zero ho to missing edge, multiple ho to ordered ambiguous alternatives. One open edge se exact resolution milta hai. Different resolved target par us symbol ki identity milti hai. Agreement par original supporting IDs return hote hain. |
| 378–420 | Owner/site/spelling se source occurrences chuno. Multiple matches aur source/graph disagreement ko distinct codes milte hain. Unique unresolved edge par uncertainty aur candidate IDs preserve hote hain. |
| 421–454 | Resolved target ka source declaration corroborate karo. Missing definition aur actual target mismatch ke separate branches hain. Success original support return karta hai. |
| 507–555 | Shared contract checks ke baad base judgment ko query/revision/answer scope milta hai. Zero ya multiple associations ko site guess kiye bina fact milta hai. |
| 556–593 | Definition ko header start chahiye. Call ko poora call span chahiye. Koi single citation sufficient nahi ho to zero citations, no overlap aur partial overlap alag hote hain. Claim-local evidence IDs original order mein copy hote hain. |
| 594–627 | K2 ke relation/owner/site/spelling filters same candidate batch chunte hain. Original Binding tuple judgment par rehta hai. Local cache ek verification call ke liye hai. |
| 629–652 | Loader ko inspected location do, file ID lo. Unsupported language aur missing text ke alag exception types hain. Pinned text ke existing line-count/read checks aur AST cache use hote hain. |
| 653–682 | Defines ya call ki normal K2 branch chalao. Syntax inspection exception par original readable message aur typed code/inspected site dono emit karo. Human-readable message mein substring search nahi hoti. |

| `guards.py` | Line ka kaam |
| --- | --- |
| 52–64 | GuardJudgment ke existing fields ke baad wahi optional immutable diagnostics aur scope. |
| 106–136 | Existing token walk condition ka original expression aur header ki physical lines nikalta hai. False branch par actual elif/else token ki line save hoti hai. Header, required lines aur transition line ek saath return hote hain. |
| 163–190 | Lexical index se position banti hai. Same expression/location aur opposite branch polarity hoti hai. Unrelated condition ke baad omission scan aata hai. Saare omitted indices ek baar collect hote hain. Pehle omitted guard ka readable reason aur sabki typed positions preserve hoti hain. Last case order/multiplicity hai. |
| 191–245 | K2 boundary checks aur association validation pehle chalte hain. Missing/ambiguous association ka separate fact hai. Runtime branch authentic record absent hone ki baat karti hai, job identity assign nahi karti. |
| 246–277 | Isi file ke cited lines ka union aur required call lines compare hote hain. Missing call lines sorted immutable tuple banti hain. Saath hi exact citation gap aur cited IDs milte hain. |
| 278–357 | Existing AST ancestry aur graph selection se source/graph occurrence counts milte hain. Ambiguity mein alternatives preserve hote hain. Disagreement aur unsupported enclosing construct ki branches alag hain. |
| 358–382 | Parse/token error par unsupported fact. Valid chain mein pehle graph ki conditions source se compare hoti hain. Graph disagreement mein dono condition sequences milti hain. |
| 383–406 | Reviewed assertion actual chain se compare hota hai. Correct reason and typed difference same comparison se milte hain. Empty actual chain ka separate code hai. |
| 407–438 | Har condition ke required lines mein se covered lines hatao. Header gaps aur transition gap ko alag records do. Outermost-first traversal aur ascending missing lines deterministic order dete hain. K2 reason sab missing lines ko pehle ki tarah dikhata hai. |
| 439–end | Complete chain par contributing citation IDs claim order mein return hote hain. Supported leaf ka diagnostics tuple empty hai. |

| `diagnosis.py` | Validation ko line-by-line padhein |
| --- | --- |
| 29, 31–36 | Ek baar TypeAdapter banao. Site ko shared SourceLocation se dobara validate karo. File index se source uthao. File missing/stale ho to reject. Inclusive range file bounds mein check karo. |
| 39–50 | Pehle K2 record type, phir query/revision/answer scope check. Claim index integer aur nonnegative hona chahiye. Obligation ID ko explicit input map mein resolve karo. |
| 51–64 | Obligation kind correct verifier family decide karta hai. Claim ke ordered citation IDs nikalo. Har supporting ID isi claim mein hona chahiye. Har association ka type, answer, claim index, obligation, fragment aur site existing K2 helper se check hote hain. |
| 65–77 | Decision enum check karo. Supported claim ko support IDs chahiye aur uspar gap fact contradictory hai. Occurrence sites validate karo. Mutable diagnostics reject karo. Open leaf ko decision-point fact chahiye. |
| 78–87 | Har raw object ka fact type check karo. Strict union validator details recheck karta hai. Site aur required range ko snapshot mein resolve karo. CitationGap mein ID tuple exactly claim ke citation order se milna chahiye. |
| 88–100 | Har occurrence candidate ki site, observed target ki site, asserted/observed condition locations aur maximum missing guard line check hote hain. Invalid reference par handoff fail hota hai. |
| 101–108 | Association gap runtime ya static dono par possible hai. Baaki runtime obligation par runtime detail chahiye. Symbolic obligation par guard assertion aur guard obligation par resolved target mismatch reject hote hain. |
| 111–125 | Signature mein query aur answer positional hain. Baaki inputs named hain. Observations, references aur run catalog absent ho sakte hain. Validator ka return type None hai. |
| 126–135 | Shared model se transported query aur obligations reconstruct karo. Scope construct karo. UUID dictionary banao. Length shrink ho to duplicate obligation tha. |
| 136–146 | Har file ka derived ID, full revision aur mapping key check karo. Har evidence record ka identity check aur pinned span read shared validators karte hain. |
| 147–158 | K2.1 ko supplied answer do. Supplied traces ko complete reconstructed ordered traces se compare karo. Isi se altered answer version, claim text, missing claims, swapped citations aur stale spans pakde jaate hain. Phir har supplied judgment validate karo. |
| 160–167 | Optional producer-supplied runtime catalog padho. Har key ko known runtime obligation hona chahiye. Opaque producer/run/record tuple hi permitted resource hai. |
| 169–191 | Har provenance reference ka scope check karo. Obligation resolve karo. Runtime record expected catalog entry se match hota hai. Static evidence ID supplied evidence map mein resolve hoti hai. Duplicate reference key reject karo. |
| 193–end | Har declared/inferred observation ko revalidate karo. Referenced record ki same identities lazmi hain. Same scoped resource par contradictory observations raise karti hain. Empty input par loop zero times chalta hai. Search, report ya recovery construction nahi hoti. |

**Tests ka data flow.** Focused file mein stable enum values aur return contracts se shuru karte hain. Symbolic, guard aur runtime fixtures actual K1/K2 entry points use karte hain. Each pytest case fresh Fixture, graph maps, answer aur traces leta hai. Parametrization mein input ka ek dimension badalta hai, jaise polarity ya missing line. Handoff tests mein valid envelope se ek ID/span/scope badal kar rejection assert hota hai. Immutable facts aur nested collections ke mutation tests actual exceptions check karte hain. Last regression recovery constructors ko fail-on-call doubles se replace karta hai, phir valid open handoff process karta hai.

**Python concepts.** `dataclasses.replace` existing frozen leaf ki nayi value banata hai. Keyword-only defaults purani constructor calls ko compatible rakhte hain. `Literal` allowed detail/reason pairs ko constrain karta hai. `StrEnum` stable serializable names deta hai. Pydantic ke strict validators runtime payload check karte hain. `model_copy(update=...)` validation bypass kar sakta hai, isliye input boundary par revalidation zaroori hai. Frozen object ke andar Python list phir bhi mutable ho sakti hai, isliye ordered diagnostic collections tuples hain. Set line coverage ke liye hai. Display/evidence ordering ke liye producer order aur explicitly sorted line numbers use hote hain. Pytest fixture parameter value inject karta hai. Module-level identifier fixture function ko refer kar sakta hai.

**Cost.** Ek rejected symbol citation ke liye C claim-local citations ko extra overlap scan aur O(C) ID copy lagti hai. E selected graph occurrences ke saath K candidate IDs ki immutable copy O(E + K) time/space hai. Header gap ke m missing lines sort karne ka cost O(m log m) aur output O(m) hai. G actual aur A asserted guards compare karne ka worst-case membership cost O(GA) hai. K2 ka AST parsing, tokenization, parent map aur graph validation iske alawa hai. Handoff mein file, obligation, evidence, reference aur observation maps ka indexing average linear hai. Support membership tuple mein check hoti hai, isliye S support IDs aur C claim citations ke liye worst case O(SC) hai. Complete trace comparison reconstructed text aur ordered references ke size ke proportional hai. Shared span reader selected file ko line-by-line materialize karta hai, isliye same file ke multiple span validations ka repeated read cost alag se jodna hota hai. Peak extra memory mein reconstructed traces, one materialized file, indices, validation copies aur diagnostic tuples aate hain. Latency ya real-repository throughput benchmark nahi chalaya.

### Offline verification

Python 3.11.9, repository-local `.\.venv\Scripts\python.exe`. Windows Store base interpreter sandbox ke andar launch nahi hua tha. Existing interpreter ko approved access se chalaya. Verification shells mein UV_NO_SYNC=1, UV_OFFLINE=1, UV_NO_ENV_FILE=1, UV_PYTHON_DOWNLOADS=never use hue. Dependencies install/sync nahi hui. Project pytest pythonpath "." hai, imports `src.eere` use karte hain. Coverage invocation `-m pytest -q tests/eere --cov=src.eere --cov-branch --cov-report=term-missing` thi, saath mein separate coverage JSON temporary directory mein likha. Percentages JSON ke covered aur possible counts se nikle. PowerShell ConvertFrom-Json empty-key coverage entries par fail hua, isliye Python standard library JSON reader se wahi report padhi.

| Run on corrected working tree | Passed | Failed | Skipped | Xfailed | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused `tests/eere/test_diagnosis.py` | 68 | 0 | 0 | 0 | 0 |
| Original K2 verification, symbol verification, guards and review files | 179 | 0 | 0 | 0 | 0 |
| All five EERE test files present at K2, including K1 obligations | 261 | 0 | 0 | 0 | 0 |
| All repository test files tracked at K2 (explicit paths from git ls-tree) | 599 | 0 | 0 | 0 | 0 |
| Shared `tests/integration/test_shared_contracts.py` | 19 | 0 | 0 | 0 | 0 |
| Current `tests/eere` with branch coverage | 329 | 0 | 0 | 0 | 0 |
| Current full repository, unfiltered `-m pytest -q` | 667 | 0 | 0 | 0 | 0 |

Har row ka population overlap karta hai. Full suite ka total 667 hai. K2 ke saare 599 original cases ab bhi pass hain. Broken K3.1 ke 52 added cases mein tuple/report/classification assumptions thi. Corrected focused suite 68 cases ka hai. Assertion ka replacement upar individual rows mein documented hai. Test count ka difference apne aap correctness establish nahi karta.

| EERE module | Statements hit/possible | Statement coverage | Branches hit/possible | Branch coverage |
| --- | ---: | ---: | ---: | ---: |
| __init__.py | 0/0 | n/a | 0/0 | n/a |
| diagnosis.py | 103/128 | 80.47% | 69/98 | 70.41% |
| diagnostic_types.py | 141/145 | 97.24% | 12/16 | 75.00% |
| guards.py | 185/189 | 97.88% | 72/76 | 94.74% |
| obligations.py | 102/102 | 100.00% | 44/44 | 100.00% |
| review.py | 227/227 | 100.00% | 74/74 | 100.00% |
| verification.py | 265/268 | 98.88% | 98/102 | 96.08% |
| Total | 1023/1059 | 96.60% | 369/410 | 90.00% |

K2 record 99.06% statements aur 97.26% branches tha. Current difference −2.46 aur −7.26 percentage points hai. Package mein ab do diagnostic modules aur additional defensive paths hain.

**Uncovered-path review.** Diagnosis mein 25 missing statements aur 29 missing branch outcomes hain. Examples: malformed direct Python record type, wrong verifier-family pairing, supported leaf with contradictory gaps, wrong fact class, candidate/observed target/condition sites visited by the validator, some misindexed inputs, unknown reference obligation aur duplicate provenance reference. Producers ke direct tests candidate/target facts exercise karte hain, par validator mein har variant ka round trip measured nahi hai. Diagnostic types ki four missed raises required range outside site, malformed open-binding candidate list, resolved candidate with invalid target, invalid alternatives se related hain. Guards ki four missed statements token trivia aur declaration-header/if-test ancestry paths hain. Verification mein misindexed file, misindexed graph node aur unknown associated owner/symbol rejection uncovered hain, aur empty source-file loader ki branch bhi. Obligations aur review ke saare measured statements/branches execute hue. Coverage exclusions add nahi kiye.

**Tooling aur Git.** Pehle Ruff ne four exception-type diagnostics, unsorted guard imports, test dictionary construction aur two unused unpacked names report kiye. Type mismatch par TypeError use hua, value mismatch par ValueError. Imports, dictionary literal aur unused names correct karne ke baad `ruff check src tests` pass hua. `ruff format --check src tests` mein 43 files formatted thi. Git whitespace check tracked diff aur teen new files par kiya. Stable checkpoint se review.py, test_guards.py aur test_symbol_verification.py ka diff empty hai. Shared schemas/integration fixtures ka bhi diff empty hai.

| Git status | Exact path |
| --- | --- |
| Modified | `docs/members/KAMLESH_DEV_LOG.md` |
| Modified | `src/eere/guards.py` |
| Modified | `src/eere/verification.py` |
| Untracked | `src/eere/diagnosis.py` |
| Untracked | `src/eere/diagnostic_types.py` |
| Untracked | `tests/eere/test_diagnosis.py` |

### Limitations, S1 handoff aur interview

Ye verification synthetic in-memory sources aur graph handoffs ki hai. Earlier S1 notes above remain applicable: pinned repo/commit/path, exact decoded lines, discovery/content skip reasons aur S1 ke plain ValueError paths ab bhi integration dependencies hain. Subrat ke S1 commit se real ingestion-to-EERE execution verify nahi hua. Producer-supplied metadata ek reference ko traceable bana sakta hai. Independent authenticity, real run identity, proof of event/non-event aur all-sources completeness ke liye upstream contracts/data chahiye. K2 ka Python-only lexical scope, ambiguous same-line occurrences, graph conventions aur Dinesh ke claim-local citations/versioned answers ab bhi applicable hain.

- **Q. Ek tuple ke andar purana record mil raha tha. Phir break kyon?** Caller ka contract returned object ki class aur uske attributes se tha. Purani call par attribute access fail hota. Corrected test old caller ko exact same expression use karne deta hai.
- **Q. Assertion order aur evidence coverage mein kya farq hai?** Sahi guard galat order mein assert ho sakta hai jab saari lines cited hon. Aur sahi assertion ke saath middle guard ki line missing ho sakti hai. Dono ke corrective actions future mein alag honge.
- **Q. Do half-spans milkar poora call dikhayen to proposition verifier kya karta hai?** K2 symbolic verifier ek claim-local citation mein poora call maangta hai. Overlap hone se insufficient-span fact milta hai. Guard verifier ka original rule covered lines ka union hai.
- **Q. Ek same-line duplicate ko deduplicate kyun nahi karte?** Do syntactic calls same spelling rakh sakti hain. Distinct alternatives hataane se unique occurrence ka jhootha impression milta hai.
- **Q. Readable text evidence ko authenticated kyon nahi banata?** Supplied bytes, path aur lines internally consistent ho sakte hain. Yeh independent Git blob attestation ya job event record nahi deta.
- **Q. Missing runtime record se unavailable kab declare karoge?** K3.1 koi final classification nahi karta. “Last job” ko producer-bound unique run se resolve karna baaki hai. Empty search, budget stop aur incomplete inventory se availability open rehti hai.
- **Q. New diagnostic code badalne ka consumer par kya asar hai?** Stable string par dependent consumer replay/filter karta hai. Display reason edit safe hai jab code aur structured payload same rahen. Wording-change test isi separation ko exercise karta hai.

K3.1 completion ke liye Kamlesh ki explicit review approval pending hai. K3 local commit chaaron approved sub-milestones ke baad. GitHub publication K8 tak deferred hai.

## K3.1 final coverage and correctness audit · 10 December 2026

Reference HEAD `ce211b309fc257ced36d1086db297283c2507f0e`, branch `feature/eere-evaluation`. Baseline ko current working tree par phir measure kiya: 329 EERE tests, 1,023/1,059 statements, 369/410 branch outcomes. Coverage.py JSON se neeche exact counts aur arcs liye. Ek partially covered branch line mein multiple missing outcomes ho sakte hain. Percentages separate denominators par hain.

### Before this audit

| Module | Stmts | Hit | Miss | Stmt % | Branches | Hit | Miss | Branch % | Missing lines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| __init__.py | 0 | 0 | 0 | — | 0 | 0 | 0 | — | — |
| diagnosis.py | 128 | 103 | 25 | 80.47 | 98 | 69 | 29 | 70.41 | 35, 41, 56, 63, 66, 70, 73, 75, 77, 80, 87, 89, 90, 92, 94, 95, 104, 106, 108, 139, 143, 167, 180, 188, 190 |
| diagnostic_types.py | 145 | 141 | 4 | 97.24 | 16 | 12 | 4 | 75.00 | 116, 141, 154, 158 |
| guards.py | 189 | 185 | 4 | 97.88 | 76 | 72 | 4 | 94.74 | 110, 117, 151, 154 |
| obligations.py | 102 | 102 | 0 | 100.00 | 44 | 44 | 0 | 100.00 | — |
| review.py | 227 | 227 | 0 | 100.00 | 74 | 74 | 0 | 100.00 | — |
| verification.py | 268 | 265 | 3 | 98.88 | 102 | 98 | 4 | 96.08 | 459, 466, 532 |
| Total | 1059 | 1023 | 36 | 96.60 | 410 | 369 | 41 | 90.00 | — |

Baseline missing branch arcs (origin → destination, pre-audit line numbers):

- `diagnosis.py` — 34→35, 40→41, 55→56, 62→63, 65→66, 67→70, 72→73, 74→75, 76→77, 79→80, 82→84, 86→87, 88→89, 89→90, 89→91, 91→92, 93→94, 94→95, 94→96, 101→105, 103→104, 105→106, 107→108, 138→139, 142→143, 163→167, 179→180, 187→188, 189→190.
- `diagnostic_types.py` — 110→116, 138→141, 153→154, 155→158.
- `guards.py` — 109→110, 116→117, 147→151, 153→154.
- `verification.py` — 458→459, 465→466, 531→532, 642→649.

### What the misses meant

| Class | Actual paths and engineering decision |
| --- | --- |
| Important validation and correctness | Diagnosis 35, 56, 63, 70, 77, 87, 100, 104, 106, 108 and inventory 139, 143, 167, 180, 188, 190 check linkage, support, permitted resources, typed facts and provenance. Line 100 already executed in the baseline. Added transport, cross-verifier, malformed inventory and stale nested location cases. Existing tests separately cover wrong query/repository/revision/answer, wrong job, missing provenance, incomplete inventory, conflicting observations and scoped runtime uncertainty. Diagnostic types 116, 141, 154, 158 reject out-of-site citation ranges and contradictory graph resolutions/candidates. Malformed graph maps and association IDs reach verification 459, 466, 532. |
| Defensive error handling | Diagnosis 41, 66, 75, 80 reject a tuple from an old incompatible caller, raw decision string, mutable diagnostic list and raw dictionary respectively. Public handoffs can receive these shapes even if internal verifiers produce well-formed records. Guard 110 and 117 skip token trivia next to header boundaries. No genuinely parsed example exercising either skip was established. |
| Normal execution | Diagnosis 73, 89–90, 92, 94–95 traverse occurrence, target and condition sites. An occurrence or assertion tuple may have multiple elements; normal loop exits are measured outcomes too. AssociationGap needs no site (82→84 and 101→105). Tests transport genuine leaf records before corrupting one nested reference and exercise real zero/multiple-association judgments. Guards 151 and 154 handle valid Python calls inside declaration defaults and if predicates; verifier returns unsupported enclosing flow and an open judgment. |
| Unreachable under the public preconditions | Verification 642→649 would inspect a known zero-line file as either the cited site or a resolved symbol declaration. Entry requires a valid one-based source location within the pinned file. With zero lines there is no such location. Defensive code retained; no fabricated out-of-bounds source or direct private-loader invocation. |

### Decision-point and transport correctness

K2.3 correctly emits an open leaf for runtime. Transport independently accepted a modified copy marked SUPPORTED with static citation IDs and zero diagnostics. Its generic support check accepted this shape and the per-fact runtime check iterated zero times. Two other contradictions also passed: association count could disagree with the verdict/gap, and a MISMATCH verdict could carry an unresolved-target detail. Four regression cases first failed with DID NOT RAISE. The original suite had 68 other focused cases deselected in that reproduction-only run.

Only the K3.1 handoff validator changed implementation during this audit. It rejects source-only runtime support before iterating facts. For zero or multiple associations it checks the exact expected association gap and verdict. A uniquely associated judgment cannot claim an association gap. Non-association runtime detail requires an insufficient runtime verdict. A target-mismatch detail and MISMATCH verdict must agree. K2 decision logic and shared schemas were left at their existing behavior. These are structural checks. Independently authenticating source, a producer, or a real run would require evidence outside this handoff.

35 new focused cases cover the four reproducers, transported leaf shape, real ambiguous/absent associations, inventory foreign keys, genuine and damaged nested records, citation identity/range, invalid graph candidate alternatives, unsupported header/default calls and cross-verifier facts. Existing assertions remain in place. No exclusions or direct calls into unreachable verifier paths.

### Final measurement and verification

| Module | Stmts | Hit | Miss | Stmt % | Branches | Hit | Miss | Branch % | Missing lines |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| __init__.py | 0 | 0 | 0 | — | 0 | 0 | 0 | — | — |
| diagnosis.py | 141 | 141 | 0 | 100.00 | 108 | 108 | 0 | 100.00 | — |
| diagnostic_types.py | 145 | 145 | 0 | 100.00 | 16 | 16 | 0 | 100.00 | — |
| guards.py | 189 | 187 | 2 | 98.94 | 76 | 74 | 2 | 97.37 | 110, 117 |
| obligations.py | 102 | 102 | 0 | 100.00 | 44 | 44 | 0 | 100.00 | — |
| review.py | 227 | 227 | 0 | 100.00 | 74 | 74 | 0 | 100.00 | — |
| verification.py | 268 | 268 | 0 | 100.00 | 102 | 101 | 1 | 99.02 | — |
| Total | 1072 | 1070 | 2 | 99.81 | 420 | 417 | 3 | 99.29 | — |

Only three arcs remain: guards 109→110 and 116→117 (defensive token skips), and verification 642→649 (zero-line precondition above). The two uncovered statements are guards 110 and 117. At the stable K2 checkpoint statement/branch coverage was 99.06%/97.26%. Current coverage is 99.81%/99.29% on a larger implementation. Full measured coverage of diagnosis.py does not authenticate transported data or constitute a proof for every combination of inputs.

| Separate offline run | Passed | Failed | Skipped | Xfailed | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused diagnosis | 103 | 0 | 0 | 0 | 0 |
| Original K2 verifier/review | 179 | 0 | 0 | 0 | 0 |
| All original K1/K2 EERE | 261 | 0 | 0 | 0 | 0 |
| All repository test files in the K2 tree | 599 | 0 | 0 | 0 | 0 |
| Shared integration | 19 | 0 | 0 | 0 | 0 |
| All EERE with coverage | 364 | 0 | 0 | 0 | 0 |
| Full repository | 702 | 0 | 0 | 0 | 0 |

Python 3.11.9 in the existing venv. UV_NO_SYNC=1, UV_OFFLINE=1, UV_NO_ENV_FILE=1, UV_PYTHON_DOWNLOADS=never. No package operations. Reproduce coverage from project root with `.\.venv\Scripts\python.exe -m pytest -q tests/eere --cov=src.eere --cov-branch --cov-report=term-missing`; JSON output during the audit was directed to TEMP. Project pytest pythonpath is ".". Full suite was unfiltered. Ruff lint and format checks target all of src and tests. Git whitespace checks cover tracked diffs and each untracked file. review.py, test_guards.py and test_symbol_verification.py have empty diffs against stable K2.

Final working-tree inventory: modified docs/members/KAMLESH_DEV_LOG.md, src/eere/guards.py, src/eere/verification.py; untracked src/eere/diagnosis.py, src/eere/diagnostic_types.py, tests/eere/test_diagnosis.py. The audit itself edited only the log, diagnosis.py and test_diagnosis.py. Index empty. No local commit. Tests use synthetic billing inputs; real S1 ingestion and independently sourced runtime evidence remain separate integration dependencies. K3.1 completion approval pending.

## K3.2 · Claim and obligation diagnosis · 10 December 2026

Kamlesh approved K3.1 as complete and authorized K3.2 only. Before edits, branch `feature/eere-evaluation`, HEAD `ce211b309fc257ced36d1086db297283c2507f0e`, empty index and existing six-path working tree matched the handoff. Independent offline reruns gave 702 repository, 599 original repository, 103 K3.1, 364 EERE and 19 integration passes. Coverage reproduced at 1,070/1,072 statements and 417/420 branches. Lint passed; format check reported 43 files. The historical K3.1 entries above describe their status at the time.

### Billing example aur architecture

Question hai “What guards send(), and did it run in the last job?” Draft ki claim mein line 4 ka citation hai. K2 syntax aur graph review ne line 2 par outer ready aur line 3 par inner approved establish kiya. Dono headers citation se missing hain. Claim view mein dono typed facts ke references [0, 1] hain. Guard obligation view wahi references use karta hai. Runtime inventory entry ke paas koi row nahi, isliye uska omitted finding sirf original obligation ID carry karta hai. Revised answer mein lines 2–4 ka citation lexical guards support karta hai. Dusri, uncited claim runtime ko address karti hai. Uska MissingRuntime fact aur uncited flag dono milte hain. Report mein original answer ID, revised answer ID aur complete revision alag se trace hote hain.

Real-life analogy: expense auditor ek missing approval ko audit register mein ek baar likhta hai. Employee ki file aur reimbursement requirement dono usi entry ka reference dete hain. Receipt cite hona, particular approval milna aur transaction ka actually settle hona teen distinct observations hain. Isi tarah trace citations, leaf support, alternative-group support aur K2 summary support ko unke respective levels par preserve kiya.

Public entry: `diagnose_review(review, *, query, answer, evidence, files, source_texts)`. Graph nodes, relationship maps aur verifier callbacks is interface ko chahiye hi nahi. Scope ke andar K3.1 handoff validator aur K2 ki existing structural utilities reuse hoti hain. K2.2/K2.3 semantic verification dobara nahi chalti. Output classes diagnosis.py mein hain kyunki ClaimReview, ObligationReview, RowKey, Conflict aur Summary par depend karti hain. Foundational diagnostic_types.py ko review module ka dependency nahi diya. K2 review, leaf verifier implementations aur shared schemas unchanged hain.

### Code ko statement-by-statement padhein

Line numbers current src/eere/diagnosis.py ke hain. Multi-line expression ko ek Python statement ki tarah padhein.

| Lines | Simple Hinglish explanation |
| --- | --- |
| 235–244 | FindingKind ke stable values structural situations identify karte hain. FACT original typed payload ko represent karta hai. Empty inventory, omitted obligation, unlinked slot, unassociated/uncited claim aur competing assignment ke separate kinds hain. |
| 247–255 | Frozen Finding mein row keys ordered tuple hain. Conflict ko do endpoints milte hain. Leaf fact ko ek row milti hai. Structural finding mein sirf applicable claim index, ordinal ya obligation ID set hota hai. Missing identity ke liye None hi rehta hai. |
| 259–269 | finding_refs deterministic integer tuple hai. primary pehla index ya None deta hai. secondary first ke baad ka slice hai. Primary display ki first entry hai. |
| 272–294 | ClaimDiagnosis original claim review ko aur ObligationDiagnosis requirement review ko carry karta hai. Report scope, prior version, inventory origin, answer summary, conflicts, canonical findings aur dono views bundle karta hai. TypeAdapter complete transport type ka schema ek baar banata hai. |
| 298–311 | K2 _summary se expected rows, state aur ordered first-use support reconstruct karo. Copied summary compare karo. Phir har leaf ki scope aur diagnostics explicitly compare karo. K2 equality in optional fields ko intentionally ignore karti hai, isliye ordinary dataclass equality alone yahan insufficient hai. |
| 313–339 | Supported/mismatch call judgment ke paas exactly one resolved Binding hona chahiye. Owner, site aur supplied spelling reviewed association se match karte hain. Supported case mein target ID claimed symbol se match karti hai. Mismatch case mein typed fact ka asserted ID/name/site aur observed ID actual reviewed occurrence se match karna chahiye. Ye supplied records ki consistency check hai. |
| 341–361 | AnswerReview scope aur previous/current self-reference validate karo. Obligation sequence aur ID dictionary banao. Claim trace order aur answer-summary rows se leaf tuple lo. K3.1 validator query, answer, snapshot, evidence, traces aur judgments ki checks chalata hai, including forged static-as-runtime support rejection. |
| 362–371 | Extra source-text keys reject karo. Generated origin par existing K1 function se inventory order/content reproduce karo. Supplied origin ki pinned identities aur membership validate hoti hain. Explicit-empty origin ko zero obligations chahiye. |
| 372–378 | Slots ko canonical claim order mein flatten karo. Obligation ranks inventory se bante hain. K2 _ordered_slots fragment bounds, text, scope, ordinal uniqueness, link membership, alternative groups aur sort order check karta hai. Returned order ko supplied order se compare karo. |
| 379–395 | Har claim ke slots ka owner index check karo. Har link ke liye expected RowKey actual claim index, slot ordinal aur supplied obligation ID se banta hai. Next canonical row ka key match hona chahiye. Isse missing, duplicate aur misordered rows detect hote hain. |
| 396–416 | Leaf ka claim, obligation, candidate sequence, candidate fragment aur alternative_group corresponding slot/link se compare karo. Reviewed call occurrence consistency check karo. Declared conflicts aur do grouping lists mein existing row append karo. Extra unlinked rows reject karo. |
| 418–425 | K2 ke existing conflict rules se transported pair identities validate karo. Exact ordered endpoints chahiye; display reason ko parse nahi karte. Confirmed endpoints ka set summary validation ko milta hai. Output mein original Conflict records rehte hain. |
| 426–449 | Per-claim expected summary ko actual claim rows aur unlinked slot gaps se check karo. Empty claim grouping UNASSOCIATED ho sakti hai. Per-obligation expected summary original inventory order mein check karo; empty group OMITTED hota hai. Global summary mein omitted/unassociated/unlinked gaps aur empty inventory ka existing state preserve hota hai. |
| 452–466 | diagnose_review pehle complete boundary validate karta hai. Typed JSON round trip validated records ko detach karta hai aur nested tuple/frozen types restore karta hai. Snapshot ki cost input size ke saath grow karti hai. |
| 467–476 | rows_by_key canonical row objects index karta hai. canonical_group har group summary ko inhi row references se rebuild karta hai. Isse claim aur obligation views mein leaf ya ordered candidate facts ki independent editable copies nahi banti. |
| 477–490 | emit mein len(findings) next report-local reference deta hai. Finding ek baar append hota hai. Endpoints se claim/obligation IDs collect hote hain. dict.fromkeys same conflict ko same group mein twice list hone se bachata hai. Explicit structural IDs bhi relevant index ko milte hain. |
| 491–502 | Original conflict pairs sabse pehle emit hote hain. Do stable row passes mein competing/ambiguous rows pehle dikhte hain. Har pass original row order preserve karta hai. Har row ke facts original verifier order mein emit hote hain. Supported conditional row par bhi competing-assignment finding milta hai. |
| 503–524 | Claim trace aur slots se uncited, unassociated aur unlinked entries alag emit karo. Requirement view mein omitted state par original ID use karo. Empty inventory ko report-level entry milti hai. Synthetic claim, occurrence, obligation ya run identity nahi banti. |
| 525–end | Answer scope, prior version, Summary aur Conflict sequence preserve karo. Finding list aur reference lists tuplify karo. Views claim/inventory order mein return hote hain. Kisi view ka primary integer isi report ki findings tuple mein resolve hota hai. |

**Python example, actual output ko kaise padhein**

```python
claim = report.claims[0]
for ref in claim.finding_refs:
    finding = report.findings[ref]
    if finding.fact is not None:
        print(finding.fact.reason)
```

Pehli line original claim index 0 select karti hai. Loop primary aur phir har secondary reference padhta hai. Tuple indexing same canonical Finding object return karti hai. Final condition structural entries ko distinguish karti hai, aur last line original stable code padhti hai. Wording translate ya edit hone par bhi code same rehta hai. Puri lineage ke liye finding.row_keys, claim.review.slots ke half-open character offsets, claim.review.trace.citations aur row.leaf.supporting_ids available hain. Competing row par row.supported false reh sakta hai jab leaf ka decision supported ho.

### Algorithm, complexity aur trust boundary

C claims, O obligations, S slots, R reviewed rows, F leaf facts, X conflict pairs, E retained evidence references. Validated records se display projection banane ka expected time O(C + O + S + R + F + X + E) hai, usual average-case dictionary lookups ke saath. Do passes over R linear rehte hain. Har conflict ke sirf do endpoints hain. Output indices ke liye O(C + O + S + R + F + X) entries aur evidence lineage ke liye retained data chahiye. Alternative group ka numeric identifier apne slot ke andar scoped hai. Global integer finding references sirf isi answer report ke andar valid hain.

End-to-end validation mein aur costs hain. K3.1 source spans reread karta hai aur complete traces compare karta hai. K1 generated inventories par query processing dobara hoti hai. K2 slot validation serializes nested candidates, S slots sort karta hai, aur har slot ke L links ko sort karta hai: O(S log S + sum L log L) plus payload size. Structural comparison, nested fact/association validation, hashing a Binding with candidate tuples, and detailed JSON snapshot/equality actual nested payload length par depend karte hain. K2 conflict consistency mein same resolved binding par k comparable rows ke liye O(k²) comparisons ho sakte hain; X pairs order karne mein O(X log X). K3.1 support membership check mein claim ke S_ids supporting aur C_ids cited IDs ke liye O(S_ids × C_ids) lag sakta hai. Peak memory mein normalized review snapshot, serialized bytes, graph alternative tuples, grouped row references aur conflict tables included hain. Koi full-pipeline linear-time ya latency benchmark claim nahi hai.

Trade-off: private K2 structural helpers reuse karne se same summary/conflict definitions maintain rehte hain. Future K2 changes ke saath integration regression suite chalana zaroori hai. Supplied obligation inventories aur reviewed slot interpretations ka external completeness independently certify nahi hota. Supplied previous answer UUID ka actual predecessor prove karne ke liye original version chain chahiye. Local validation coherent records aur exact pinned handoff check karti hai. Real repository truth ya job identity authenticate nahi karti.

### Verification aur actual fixes

First scoped run mein 17 pass, 1 fail. New polarity fixture ne model_copy se branch enum ko plain string bana diya tha. K2 strict slot serializer ne invalid transport reject kiya. Fixture mein real IF_FALSE enum use kiya; validator ko relax nahi kiya. Grouped-row corruption tests specifically optional diagnostics/scope equality ka blind spot exercise karte hain. Other tests cover real billing draft/revision, many-to-one and one-to-many relationships, conditional support, omitted/empty/unlinked situations, both conflict endpoints, candidate multiplicity, typed K3.1 vocabulary, replay, wrong input identities and forged summaries. Replay test mein verifier entry points aur recovery constructors invocation par fail hote hain, isliye accidental reverification/recovery detect hoti hai.

Existing Python 3.11.9, all four offline UV settings retained. No package sync/install. Runs overlap.

| Run | Passed | Failed | Skipped | Xfailed | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused K3.2 TestK32 | 51 | 0 | 0 | 0 | 0 |
| Original K3.1 test functions, explicit node IDs | 103 | 0 | 0 | 0 | 0 |
| Original K1/K2 EERE files | 261 | 0 | 0 | 0 | 0 |
| All original K2-checkpoint repository tests | 599 | 0 | 0 | 0 | 0 |
| Shared integration | 19 | 0 | 0 | 0 | 0 |
| All current EERE with branch coverage | 415 | 0 | 0 | 0 | 0 |
| Full repository | 753 | 0 | 0 | 0 | 0 |

Coverage measurement: `-m pytest -q tests/eere --cov=src.eere --cov-branch --cov-report=term-missing` with separate JSON report under TEMP. Percentages from actual covered line and branch counts.

| Module | Statements | Statement coverage | Branch outcomes | Branch coverage |
| --- | ---: | ---: | ---: | ---: |
| __init__.py | 0/0 | — | 0/0 | — |
| diagnosis.py | 318/318 | 100.00% | 196/196 | 100.00% |
| diagnostic_types.py | 145/145 | 100.00% | 16/16 | 100.00% |
| guards.py | 187/189 | 98.94% | 74/76 | 97.37% |
| obligations.py | 102/102 | 100.00% | 44/44 | 100.00% |
| review.py | 227/227 | 100.00% | 74/74 | 100.00% |
| verification.py | 268/268 | 100.00% | 101/102 | 99.02% |
| Total | 1247/1249 | 99.84% | 505/508 | 99.41% |

K3.1 baseline was 702 full tests, 364 EERE, 99.81% statements and 99.29% branches. Remaining misses are unchanged: guards.py 109→110 and 116→117 skip header token trivia. No genuine parsed input exercising those skips was established. verification.py 642→649 would load a zero-line file through a path requiring an in-bounds one-based site. Synthetic coverage establishes exercised code paths only. Real S1 ingestion, Subrat’s graph conventions, Dinesh’s versioned claim-local citations and independent runtime evidence remain integration dependencies documented above.

Ruff lint passed, formatting check reported all 43 source/test files formatted, Git diff whitespace checks cover tracked and untracked paths. This milestone edited src/eere/diagnosis.py, tests/eere/test_diagnosis.py and this log. Against committed K2 the complete inventory is modified docs/members/KAMLESH_DEV_LOG.md, src/eere/guards.py, src/eere/verification.py and untracked src/eere/diagnosis.py, src/eere/diagnostic_types.py, tests/eere/test_diagnosis.py. Approved guards.py and verification.py SHA-256 hashes match their pre-edit values. Empty staging area. No commit or publication.

### Interview questions

- **Q. Claim aur obligation views ka answer alag kyun ho sakta hai?** Ek supported claim ek requirement cover karti hai; question ki doosri requirement bilkul omitted ho sakti hai. Dono inventories ko preserve karna zaroori hai.
- **Q. Ek hi conflict ki do rows ek hi obligation par hon to kya hota hai?** Finding mein dono endpoints rehte hain. Obligation view mein us finding ka reference ek baar aata hai.
- **Q. Row order preserve karke ambiguity first kaise dikhate hain?** Stable partition mein pehle ambiguous/competing rows traverse karo, phir ordinary rows. K2 summary rows apne original order mein rehti hain.
- **Q. K2 judgments equal hon phir bhi copied summary invalid kaise ho sakti hai?** Backward compatibility ke liye scope aur diagnostics comparison se excluded hain. K3.2 un fields ko separately compare karta hai.
- **Q. Empty search se runtime unavailable kyun nahi?** Search result ke paas producer-bound run identity, complete permitted inventory aur reliable absence observation zaroori nahi hain. MissingRuntime wahi evidentiary limit preserve karta hai.

### K3.3 theory and proposal only

K3.2 ka result batata hai kis requirement ke liye kya evidence gap hai. K3.3 ka proposed unit original obligation hai. Pure classification/projection function ko validated DiagnosisReport, scoped availability observations/references, explicitly permitted resource inventory aur pinned shared handoff do. Fully supported static obligation par established group support IDs use ho sakte hain. Open, partial, conflicted, omitted ya runtime obligation par unresolved detail preserve karo. MISSING ka matlab required support abhi establish nahi hua. UNAVAILABLE ke liye exact scope aur independently justified absence basis chahiye. Current contract mein AUTHENTICATED enum alone rejected hai. Complete-inventory flag ya DECLARED/INFERRED label se proof manufacture nahi karna hai. Propose pehle team ke saath authoritative absence basis define karein; jab tak permitted basis absent hai uncertainty preserve karein.

Shared RecoveryResult projection mein open status par empty supporting_evidence_ids aur meaningful reason required hain. Successful static support par IDs actual evidence map se resolve honi chahiye. validate_recovery_result ko zero attempts aur zero attempt budget ke saath run karna proposed acceptance check hai. Source-only runtime ko SATISFIED dena shared validator reject karta hai. Partial evidence aur diagnostic provenance K3.2 report mein rehte hain. K4 tak actions aur RecoveryAttempt creation deferred hain. Proposed tests: billing draft/revision, partial support, conflict, competing alternatives, missing runtime, wrong job/revision, incomplete inventory, empty search, budget stop, unsupported construct, and bounded absence when an authoritative contract is available. K3.3 implementation awaits explicit approval.

## K3.3 · Availability classification and initial RecoveryResult projection

Kamlesh approved K3.2 as complete. Before edits, local HEAD was ce211b309fc257ced36d1086db297283c2507f0e on feature/eere-evaluation. Index empty. Independently reproduced 753 full, 415 EERE, 51 K3.2, 103 K3.1, 261 original K1/K2 EERE, 599 original repository and 19 shared integration passes. No failed, skipped, xfailed or deselected cases. Coverage was 1,247/1,249 statements and 505/508 branches. Ruff lint passed and all 43 files passed formatting.

### Scope aur authority ka decision

Evidence availability poochhti hai ki particular resource mil sakta hai. Sufficiency poochhti hai ki verified evidence poori obligation establish karta hai. Billing.py mein line 4 readable hone par bhi outer ready aur inner approved ki lines missing ho sakti hain. Is draft ka guard result MISSING hai. Revised citation lines 2–4 verify hone par static guard result SATISFIED hai. Dono cases mein last-job execution MISSING hai. Positive aur negative runtime claims dono source-only boundary ke andar open hain.

Open-world example: ek hospital counter par file absent mili. Archive aur doosre authorized store ki situation unknown hai. Closed-world absence ke liye scope, known complete nonempty inventory, har permitted alternative ka authoritative absence outcome aur producer ki actual authority establish honi chahiye. all([]) true hota hai, par empty inventory evidence nahi deta. Ek producer ke records doosre producer ki coverage establish nahi karte.

Repo inspection mein SourceEvidence pinned source span identify karta hai. ObservationReference query/repo/full commit, answer, obligation, resource aur reference bind karta hai. Iska contract expressly carries no attestation. AvailabilityFact DECLARED/INFERRED observations transport kar sakta hai. Current validator AUTHENTICATED label reject karta hai. RuntimeResource mein producer, run_id aur record_id chahiye. “Last job” ko run ID resolve karne ka mechanism nahi hai. S1 discovery skips/budget errors aur absent text bhi complete permitted inventory ki authoritative global absence certify nahi karte. Isliye K3.3 ke current results SATISFIED ya MISSING hote hain. UNAVAILABLE ke liye approved producer contract ek outstanding integration dependency hai. Koi trusted flag, simulated signer, shared schema change ya artificial positive trust test add nahi hua.

### Entry point aur handoff

```python
projection = project_recovery_results(
    diagnosis_report, review=original_review, query=query, answer=answer,
    evidence=evidence, files=files, source_texts=source_texts,
)
guard_result, runtime_result = projection.results  # two-obligation billing fixture
```

Pehli call mein K3.2 report ke saath independently retained K2 review chahiye. Modified report ke mutually consistent copies ko apni authenticity justify karne dena unsafe hota. Scope, group/leaf support, alternative assignments, conflict endpoints, facts aur canonical reference order validate hote hain. K2 verification ya public K3.2 diagnosis dobara nahi chalti. Byte comparison existing typed review transport ka use karta hai kyunki K2 dataclass equality deliberately diagnostic metadata ignore karti hai. Ye consistency check caller ke original review ko externally authenticate nahi karta. Snapshot and source scope validation shared routines se hoti hai.

Doosri line fixture ki original obligation order use karti hai. Projection retains original DiagnosisReport with all primary and secondary findings. Shared RecoveryResult mein obligation_id, status, attempts, supporting_evidence_ids aur optional reason hain. SATISFIED ko ordered distinct group IDs milte hain. Open result ko empty support list aur meaningful nonblank reason milta hai. Partial/conditional IDs aur irrelevant citations apne internal row/trace par rehte hain. Shared schema frozen model mein list fields hain; new attempt/support lists constructed per result. Caller ko mutated shared results dubara transport karte waqt revalidate karna chahiye.

### Source walkthrough

| src/eere/diagnosis.py | Kaam |
| --- | --- |
| _validate_observations, line 204 | Existing K3.1 checks reuse karke scoped observations/references validate aur retain karo. K3.1 public input apni original single-resource shape rakhta hai. K3.3 catalog per obligation multiple alternatives accept karta hai. Har producer ke records same specified run mein hone chahiye. Do producers ke externally supplied IDs se execution equivalence infer nahi hoti. Unknown references, mismatched jobs, revision errors, contradictory observations aur unsupported authority reject hote hain. |
| _finding_index, line 530 | K3.2 ka original ordered finding/index traversal shared hai. Report verification ke liye wahi deterministic mapping use hoti hai. K3.1 reasons ke readable text ko parse nahi karte. |
| SuppliedHistory / RecoveryProjection, lines 587, 595 | Initial ordered results, report, normalized availability records, provenance references, permitted runtime identities aur optional supplied archival history saath return hote hain. Inventory completeness observation ki original value hi rehti hai. |
| _check_projection_report, line 609 | Immutable report inventories require karo. Original K2 review validate karo. Report ke embedded review records ko independent original se compare karo, including ignored-by-equality fields. Unknown, dropped, reordered, negative ya boolean finding refs accept nahi hote. |
| _missing_reason, line 652 | Structured kind/code aur typed guard position, missing lines ya assertion difference se display reason banta hai. Incomplete inventory aur nonauthoritative absence observations ka context add hota hai. Same display label repeat hone par text compact hota hai; report ke secondary facts intact rehte hain. |
| _initial_result, line 679 | Sirf obligation summary ka all-reviewed-supported state sufficient hai. Summary ke established IDs use karo. Baaki valid open states MISSING rehti hain. K3.1 runtime checks aur shared validator forged static-supported runtime ko reject karte hain. |
| project_recovery_results, line 696 | Inputs validate karo, availability scope bind karo, supplied history validate karo, observations obligation ID se group karo. Already established supporting evidence ko unavailable batane wali contradictory observation reject hoti hai. Har original obligation ke liye independent RecoveryResult banao. Har result par validate_recovery_result with actual query, obligation, evidence, files, texts and max_recovery_attempts=0 chalta hai. Empty obligation tuple zero results deta hai. |

RecoveryAttempt ka attempt_no consecutive 1 se start hota hai, action enum hai, target nonblank hai aur found IDs distinct hain. Found aur sufficient evidence alag hain. New projection kabhi attempt execute ya record nahi karti. Optional SuppliedHistory ka scope same query/revision aur current ya directly linked previous answer se match hona chahiye. Earlier shared records ko stated per-obligation history_budget, ID membership, numbering aur evidence references se validate karke detached copies mein retain karte hain. Historical status ek supplied historical assertion hai; usse current support ya independent absence derive nahi hoti. Initial result ka attempts=[] us history ke presence mein bhi true hai.

**Cost aur limitations.** Classification inventory order mein ek pass, availability observations/reference/catalog aur history par separate passes leti hai, plus open obligations ke finding references, evidence IDs and emitted reason text. Average dictionary lookup constant hai. End-to-end cost mein original review validation (including K2 conflict comparisons), canonical finding/index reconstruction, transport serialization, nested validators, shared span rereads aur optional historical evidence validation bhi aate hain. Temporary storage typed transport comparison aur retained data size par depend karta hai. Real-repository availability truth ya latency benchmark verify nahi hua. Previously recorded S1, graph and versioned-answer dependencies remain applicable.

### Offline verification and inventory

Python 3.11.9 from the existing .venv. UV_NO_SYNC=1, UV_OFFLINE=1, UV_NO_ENV_FILE=1, UV_PYTHON_DOWNLOADS=never. Tests below are separate overlapping runs. K3.3 tests include order/deduplication, billing draft/revision, ordinary semantic gaps, alternative assignments, partially supported groups, conflicts, ambiguous rows, positive/negative runtime claims, multiple resource alternatives, cross-producer uncertainty, forged report fields and runtime support, provenance/identity mismatch, duplicate/inconsistent observations, budget and supplied attempt history. Spy verification checks every shared projection used budget zero and supplied history used its own budget. Reject-on-call doubles check that projection performs no new verification, diagnosis or recovery attempt.

| Run | Passed | Failed | Skipped | Xfailed | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused K3.3 | 61 | 0 | 0 | 0 | 0 |
| K3.2 regressions | 51 | 0 | 0 | 0 | 0 |
| Original K3.1 regressions | 103 | 0 | 0 | 0 | 0 |
| Original K1/K2 EERE | 261 | 0 | 0 | 0 | 0 |
| Original K2-checkpoint repository | 599 | 0 | 0 | 0 | 0 |
| Shared integration | 19 | 0 | 0 | 0 | 0 |
| Current EERE with coverage | 476 | 0 | 0 | 0 | 0 |
| Full repository | 814 | 0 | 0 | 0 | 0 |

| EERE module | Statements | Statement coverage | Branches | Branch coverage |
| --- | ---: | ---: | ---: | ---: |
| __init__.py | 0/0 | — | 0/0 | — |
| diagnosis.py | 421/421 | 100.00% | 239/240 | 99.58% |
| diagnostic_types.py | 145/145 | 100.00% | 16/16 | 100.00% |
| guards.py | 187/189 | 98.94% | 74/76 | 97.37% |
| obligations.py | 102/102 | 100.00% | 44/44 | 100.00% |
| review.py | 227/227 | 100.00% | 74/74 | 100.00% |
| verification.py | 268/268 | 100.00% | 101/102 | 99.02% |
| Total | 1350/1352 | 99.85% | 548/552 | 99.28% |

Coverage used pytest tests/eere --cov=src.eere --cov-branch, with JSON output in TEMP. Remaining branch in diagnosis.py 667→669 is the fallback when describing an open obligation with zero display findings. Current valid K3.2 inventories exercised here give open obligations at least one finding. Retained that defensive fallback. Guards 109→110 and 116→117 are header-token trivia skips. Verification 642→649 is the zero-line path described in the earlier audit. No coverage exclusions added.

Ruff lint and all 43 source/test formatting checks passed. Whitespace checks include tracked and untracked paths. K3.3 changed only src/eere/diagnosis.py, tests/eere/test_diagnosis.py and this member log. Against committed K2: modified docs/members/KAMLESH_DEV_LOG.md, src/eere/guards.py, src/eere/verification.py; untracked src/eere/diagnosis.py, src/eere/diagnostic_types.py, tests/eere/test_diagnosis.py. Protected verifier file hashes match the previous milestone and review.py, existing K2 tests, shared schemas and shared integration remain at the checkpoint. No dependency operations, staging, commit or publication. K3.3 ready for review.

## K3.4 — Handoff replay and final verification

### Replay ka matlab

Invoice audit mein original bill aur corrected bill dono ki apni version ID aur receipt hoti hai. Purane bill ka audit log preserve hota hai, aur corrected bill ka decision uski apni receipt se aata hai. Billing fixture mein draft line 4 cite karta hai. Outer guard line 2 aur inner guard line 3 absent hain, aur runtime requirement omitted hai. Revision lines 2–4 cite karti hai. Correct guard SATISFIED hota hai. Reversed guard order MISSING rehta hai. Positive aur negative last-job assertions MISSING rehte hain. Declared unavailable observation provenance ke saath preserve hoti hai, aur current producer contract usse authoritative absence establish karne ki capability nahi deta.

### Implementation walkthrough

- tests/eere/test_diagnosis.py:2186. Same-line fixture genuine call verifier se AMBIGUOUS_OCCURRENCE nikalti hai. Dono original graph candidates aur dono AST spellings inspect hote hain. Result mein zero support aur zero attempts hain. Fresh replay findings aur result compare karta hai.
- Line 2207. generate_obligations real K1 IDs banata hai. Reviewed slots exact answer fragment aur guard sequence carry karte hain. projection_inputs calls review_answer and diagnose_review. Draft ka RecoveryResult JSON mein serialize aur shared schema se restore hota hai. Revised run original draft ko previous_answer aur restored results ko SuppliedHistory deta hai. Har revised result independently validate_recovery_result se validate hota hai. Attempt constructor par fail-on-call check laga hai. Proposition aur evidence-map insertion order reverse karke fresh pipeline chalti hai.
- Line 2370. Definition aur call-target inputs genuine verifier results produce karte hain. Conditional group, multiple reviewed associations, aur explicit conflict ke variations mein leaf support preserve hota hai aur affected obligation open rehti hai. Reversed input slot order canonical result ko reproduce karta hai.
- Line 2461. Har malformed variation ek valid starting projection se aata hai. Stale answer ID, wrong full commit, misindexed citation, forged group support, and wrong historical answer or revision all reject with targeted errors.

K3.4 uses synthetic producer data shaped like the shared handoff, with production validators and verifier-generated judgments. The initial 13 focused cases passed and the added same-line ambiguity case passed in the final 14-case run. K3.4 only required changes to tests and this log. The session restarted before final verification. The working tree was checked before resuming.

### Complexity and coverage

A two-run replay repeats actual K1–K3 cost twice. Per pass, canonical slot/group sorting, pinned source parsing and rereads, and K2 conflict checks dominate in their respective cases. Projection and history validation also scale with findings, source references and serialized payload size. The replay comparison retains two outputs concurrently and is linear in compared payload size. No throughput or real repository performance claim follows from these fixture tests.

EERE coverage remains 1,350/1,352 statements (99.85%) and 548/552 branches (99.28%). diagnosis.py remains 421/421 statements and 239/240 branches. diagnostic_types.py remains 145/145 and 16/16. The remaining diagnosis.py 667→669 outcome formats an open result with no descriptions. Canonical open groups carry a verifier fact, ambiguity, conflict, or omission, and the projection rejects removed or forged findings. guards.py 110 and 117 are header token-trivia skips. The verification.py branch 642→649 handles an empty file on a syntax path that requires an in-bounds source site. Review existing coverage boundaries rather than fabricating an invalid input to hit a defensive branch.

| Offline run | Passed |
| --- | ---: |
| Focused K3.4 | 14 |
| K3.3 regression | 61 |
| K3.2 regression | 51 |
| Original K3.1 regression | 103 |
| Original K1/K2 EERE | 261 |
| All EERE with coverage | 490 |
| Shared integration | 19 |
| Full repository | 828 |

Every run reported zero failures, skips, xfails and deselections. Runs overlap. Used existing Python 3.11.9, UV_NO_SYNC=1, UV_OFFLINE=1, UV_NO_ENV_FILE=1, and UV_PYTHON_DOWNLOADS=never. Ruff lint and formatting for all 43 files passed. Git whitespace and protected-file checks passed. Branch feature/eere-evaluation, HEAD ce211b309fc257ced36d1086db297283c2507f0e, index empty.

### K4 readiness and roadmap

K3 is ready for review as a synthetic handoff baseline. K4 should turn an open diagnostic into a bounded action at the same pinned snapshot. Start with read_source for an identified guard or definition span. Use follow_graph for unresolved call targets and a mocked search_chunks adapter for broader retrieval. Plan check_run_record only where a producer can supply a concrete job identity and approved runtime contract. Reverify returned evidence before promoting support. Record genuine attempted actions with consecutive numbering and actual evidence IDs within the applicable budget.

S1 integration still needs pinned decoded source maps with exact paths and lines, the producer skip and budget reason conventions, and a real producer-to-EERE replay. Graph occurrence conventions and versioned claim-local citations remain upstream dependencies. Independent runtime evidence and an authoritative absence contract remain open. K4 is roadmap only, pending approval.

### Interview questions

- **What makes replay deterministic?** Stable obligation IDs, canonical ordering, scoped evidence, and structured diagnostics.
- **Why does previous history stay separate?** It belongs to a prior decision. Current results derive support from the current review and its verified evidence.
- **Why can a valid citation keep an obligation open?** Readability and a pinned location establish provenance. Verifiers still have to establish that the cited content supports the assertion.
- **What should recovery do when two same-line calls are indistinguishable?** Preserve both candidates and require more precise occurrence evidence before promoting support.

K3 completion and local commit require Kamlesh's explicit approval.

## K4.1 — Precise source evidence recovery

K3 is approved and committed at 64125f4ac31fad370b8e8a770a2038a5f7fbe3fb on feature/eere-evaluation. Before editing, the working tree was clean. The existing offline environment reproduced 828 repository tests, 490 EERE tests, 19 integration tests, 1,350/1,352 statements and 548/552 branches.

### Theory and billing example

Invoice audit mein missing approval ke liye pehle exact attachment request karte hain. Attachment milna ek recorded event hai. Approval isi invoice ka hai ya nahi, yeh reviewer establish karta hai. EERE mein planned target, executed attempt, found citation aur verified support ki separate records wahi distinction preserve karti hain.

Billing draft ke paas line 4 ki call hai. K3 ke outer aur inner findings lines 2 aur 3 identify karte hain. Planner minimum inclusive hull 2–4 banata hai. Pinned span candidate answer ki correct claim mein jata hai. K2 guard review dono headers aur call verify karta hai. Original draft aur uski citations unchanged rehti hain. Original line 4 aur recovered lines 2–4 dono verified support ban sakti hain. Naye attempt ki found list mein sirf recovered span ka ID hota hai.

### Implementation walkthrough

| src/eere/recovery.py | Hinglish explanation |
| --- | --- |
| 44–55 | RecoveryContext ke fields original query, answer, K2 review, K3 diagnosis aur pinned source/graph maps ko ek handoff mein rakhte hain. |
| 58–77 | Frozen ReadSourcePlan scope aur RowKey store karta hai. Target property ordered JSON array banati hai. Repo, full commit, file ID, case-sensitive path aur inclusive lines deterministic hain. |
| 81–94 | Outcome result ke saath optional plan, candidate record, candidate answer aur its review return karta hai. Snapshot helper existing evidence/file/text maps pass karta hai. |
| 97–141 | Planner single open row aur single reviewed association require karta hai. GuardGap ki exact missing lines call site ke endpoints se union hoti hain, aur min/max bounded span banate hain. Definition citation gap ke required lines direct use hote hain. Unknown locations, known ambiguity, semantic-only findings aur runtime obligations ke paas actionable plan nahi hota. Shared location validator final bounds check karta hai. |
| 143–167 | Obligation UUID inventory mein lookup hota hai. Public planning entry K3 projection validation reuse karke scoped structured findings verify karti hai. |
| 170–210 | Existing review_answer same obligation batch, graph aur files par run hota hai. Candidate mode slot/association answer IDs ko rebind karta hai. RowKeys, claim text, alternatives, conflicts aur previous_answer lineage preserve hoti hain. |
| 213–230 | Candidate answer ke affected claim par recovered citation append aur order-preserving deduplicate hoti hai. UUID5 original answer namespace aur precise plan identity se deterministic candidate version banata hai. |
| 233–252 | Reader ko exactly requested target ek baar diya jata hai. Injected reader result trusted pinned source span se compare hota hai. Read failure, missing text, incomplete ya different text par candidate absent rehta hai. SourceEvidence ID existing helper se derivation hoti hai. |
| 255–301 | Existing history scope, numbering, evidence aur budget K3/shared validators se check hote hain. Prior attempts preserve hote hain. Plan na ho ya budget exhausted ho toh reader call ka path nahi leta. |
| 302–353 | Fresh K2 replay current graph ko original diagnosis se bind karta hai. Successful read candidate version par full existing K2 review chalata hai. Target group supported ho aur recovered ID verified list mein ho tab evidence promoted hota hai. One executed read ke liye len(history)+1 se one new attempt record hota hai, failed read mein found IDs empty rehte hain. |
| 354–361 | Every returned result shared validator se validate hota hai, using candidate-inclusive evidence map and the caller's budget. |

### Complexity and scope

Planning is linear in the bounded obligation lookup and the selected finding and missing-line payload. Snapshot reads use the shared helper, which splits the decoded file, so reading a small span still takes time and temporary space proportional to that file. The injected reader's output is also compared to the exact snapshot bytes represented as decoded text. The original K2 replay plus candidate K2 review inherit graph validation, canonical slot sorting, source rereads and AST parsing, and the existing conflict comparisons. Shared projection and history validation add cost proportional to the transported findings and referenced evidence, including span rereads. No latency measurement was made.

The verified fixture source is already available as pinned decoded text. Missing source, I/O failure, or an incomplete response remains MISSING. The executor handles ValueError and OSError from the read boundary. Real S1 integration still requires pinned decoded source maps, exact repo/commit/path and line identity, discovery/content skip and budget reason conventions, and an actual producer-to-EERE replay. Precise symbol graph provenance and versioned claim-local citations remain integrations with the other members. Current contracts cannot prove runtime execution or authoritative unavailability. A definition whose graph edge is missing needs graph evidence. K4.1 also defers multi-row obligations until there is an explicit policy for selecting among their sites.

### Actual failure and fix

First focused run had 20 passes and one test failure. The test expected only the recovered ID as supporting evidence. K2 legitimately counted the original line-4 citation and the recovered span. The corrected test checks the exact ordered supporting list separately from the new attempt's single found ID. Later regressions added a changed-graph rejection before the action and a missing-defines-edge case that stays open.

| Offline run | Passed |
| --- | ---: |
| Focused K4.1 | 23 |
| Prior EERE regressions | 490 |
| All EERE with coverage | 513 |
| Shared integration | 19 |
| Full repository | 851 |

Runs overlap and had zero failures, skips, xfails and deselections. Python 3.11.9 in existing .venv, UV_NO_SYNC=1, UV_OFFLINE=1, UV_NO_ENV_FILE=1 and UV_PYTHON_DOWNLOADS=never. Ruff lint and format checks passed for 45 source/test files. EERE coverage was 1,486/1,493 statements (99.53%) and 577/586 branches (98.46%). recovery.py covered 136/141 statements and 29/34 branches. Its uncovered paths are planner defenses for multiple open rows, missing association, no guard gap and mismatched file IDs in guard or definition findings. The previous K3 coverage misses remain. Tracked and untracked whitespace checks passed.

### Interview questions

- **Why keep plan, attempt and support separate?** A plan can stop for budget, a real read can fail, and a readable candidate can fail semantic verification.
- **Why bind to full commit and file ID?** The same path can point to different content across revisions. Exact snapshot and inclusive coordinates establish citation provenance.
- **Why replay the original K2 review before execution?** A graph can be internally valid and still disagree with the diagnosis being replayed. A changed graph must not silently choose a source target.
- **What if source lines prove guard order but the answer claims execution?** Static source can establish conditions. Execution remains open until an approved runtime producer supplies job-specific evidence.

### K4.2 proposal only

Follow a precise pinned graph occurrence for an unresolved call target. Input should carry caller and occurrence identity plus K3 typed findings. A graph traversal should return candidate edges with provenance; independently verify the resolved callee and declaration evidence with K2 before granting support. Duplicate same-line occurrences, conditional links, missing edges, wrong revision and unresolved targets remain explicit test cases. Agree on Subrat's actual occurrence and resolution semantics before real integration. Implementation awaits Kamlesh's next approval.


## K4.1 final audit and K4.2 gate

Branch feature/eere-evaluation and HEAD 64125f4ac31fad370b8e8a770a2038a5f7fbe3fb matched the approved baseline. Added four audit cases using the existing real review/diagnosis/recovery functions. Multiple open rows and a reversed guard assertion with sufficient citations stayed open without a reader call. Supplied history with an unknown found evidence ID was rejected before executing a read.

**Blocker reproduced.** An explicitly linked guard obligation with zero reviewed propositions yields a valid GuardJudgment from review_answer. diagnose_review revalidates its detached AnswerReview through an untagged judgment union. An empty associations tuple allows the model loader to choose PropositionJudgment and add an empty occurrences field. The resulting diagnosis differs from the supplied review when projection performs the exact JSON comparison. recover_read_source raises ValueError at diagnosis.py:634 rather than returning MISSING with zero attempts. The reader is never reached. Direct inspection confirmed GuardJudgment before diagnosis and PropositionJudgment after the round trip. The failing test remains as a reproducer. The root fix needs approval to edit diagnosis.py so detachment preserves the concrete K2 type and keeps the exact review comparison.

Hinglish example: reviewer ne form par guard requirement link ki, par abhi koi assertion attach nahi ki. Requirement pending rehni chahiye. Copy banate waqt form ka type badal gaya, isliye pipeline ne valid pending form ko mismatched handoff samajh liya. Recovery mein exception suppress karne se genuine malformed handoffs bhi hide ho sakte hain. Fix original copy boundary par hona chahiye.

| Offline run | Passed | Failed |
| --- | ---: | ---: |
| K4.1 with audit regressions | 26 | 1 |
| Prior EERE tests at committed K3 | 490 | 0 |
| Current EERE with coverage | 516 | 1 |
| Shared integration | 19 | 0 |
| Full repository | 854 | 1 |

No skips, xfails or deselections. Ruff lint and formatting passed for 45 files. Existing Python 3.11.9 and all four offline UV settings were used. EERE is 1,487/1,493 statements (99.60%) and 578/586 branches (98.63%). recovery.py is 137/141 statements (97.16%) and 30/34 branches (88.24%). Exact missing arcs are 103→104 (single open row with absent association, blocked by the valid-report failure), 114→115 (guard gap and call cite different file IDs), 118→127 (definition required span and associated site cite different file IDs), and 123→124 (multiple citation gaps). The last three are defensive checks, and current genuine K2 producers do not emit those combinations on this path. Existing tests exercise zero/exhausted budget, wrong scopes, failed or corrupted reads, verified versus irrelevant candidates, and versioned lineage.

Interview: Why keep typed judgments during transport? K2 leaf subtype says which verifier applied. A valid pending guard result cannot become a proposition result merely because its associations are empty. Approval is needed for the upstream type-preservation fix. The K4.2 gate is closed until the full audit passes. Prior S1, graph occurrence and runtime contract dependencies remain as recorded above.

### K4.1 audit resolution — preserve concrete judgment types

Confirmed the root cause before editing using the existing empty-association K4.1 regression and the actual Pydantic adapter. The genuine canonical row held GuardJudgment. Serializing and deserializing the AnswerReview through its untagged ReviewRow.leaf union inferred PropositionJudgment for the same payload. Both schemas accept the common fields with an empty associations tuple, and the proposition arm supplies a default empty occurrences tuple. The exact projection comparison correctly rejected that changed payload.

Hinglish walkthrough: pehle existing validator original review, claim/obligation row references aur typed facts check karta hai. _detach_review canonical row ka concrete type lekar usi schema se leaf JSON mein serialize aur deserialize karta hai. Empty list se type guess karne ki zaroorat khatam ho jati hai. Baaki review metadata ka JSON round trip rows ke bina hota hai. Phir validated RowKey lookup se har claim aur obligation group ko wahi detached canonical row milti hai. Fields, scope, findings, supporting IDs aur citation lineage preserve hote hain. Projection ki exact validation ab bhi chalti hai. Copy work is linear in the serialized metadata, leaf payloads, and group row references.

The original recovery regression remained in place and passed. A linked guard obligation with zero associations now projects to MISSING with zero attempts; its fail-on-call reader was untouched. Four new K3 cases check GuardJudgment and PropositionJudgment with empty and populated associations, scope and typed facts, detached leaf identity, claim trace equality, canonical row sharing and successful projection. Existing malformed-handoff and source-only runtime tests passed.

| Offline run | Passed |
| --- | ---: |
| K4.1 audit | 27 |
| K3 diagnosis including new round-trip regressions | 233 |
| All prior EERE test files including new round-trip regressions | 494 |
| EERE with coverage | 521 |
| Shared integration | 19 |
| Full repository | 859 |

Runs overlap. All reported zero failures, skips, xfails and deselections. Existing offline Python environment used. EERE coverage is 1,499/1,504 statements (99.67%) and 581/588 branches (98.81%). diagnosis.py is 432/432 statements and 241/242 branches. recovery.py is 138/141 statements (97.87%) and 31/34 branches (91.18%). Remaining recovery arcs are 114→115 (cross-file guard gap), 118→127 (cross-file definition citation), and 123→124 (multiple definition citation gaps). Current genuine K2 routes do not emit those combinations. Existing defenses remain without artificial coverage fixtures.

Ruff lint, formatting for 45 files and tracked/untracked whitespace checks passed. This resolution edited diagnosis.py, test_diagnosis.py and this log. Earlier K4.1 recovery implementation and audit tests were preserved. K4.2 implementation awaits explicit approval.


## K4.2 — Bounded FOLLOW_GRAPH recovery

Verified feature/eere-evaluation at 64125f4ac31fad370b8e8a770a2038a5f7fbe3fb. Before edits, offline verification reproduced 859 repository tests, 521 EERE tests, 19 integration tests, 1,499/1,504 statements and 581/588 branches. The approved diagnosis round-trip fix and its tests were preserved byte-for-byte.

### Theory and worked example

FOLLOW_GRAPH ko parcel tracking ki tarah samjho. Tracking ID aur scan location pehle establish hoti hain. Us scan se recorded destination candidate milta hai. Expected destination bolne se pending scan resolve nahi hota. Idhar K3 ka OpenBinding ek independently observed, exact K2 call site se aata hai. Agar graph edge missing ho, OccurrenceGap se ek source spelling aur zero initial graph candidates chahiye. Pinned repo/full commit, caller symbol ID, file/span aur spelling plan banate hain. Answer ki claimed target ID plan mein supply nahi hoti.

Example mein dispatch() line 8 par send() call karti hai aur existing edge unresolved hai. Default local follow wahi unresolved edge return karta hai. Shared result MISSING hai. Scoped test provider agar worker.py ki send definition ka already-resolved edge return karta hai, K2 call citation aur target declaration reverify karta hai. Assertion agree kare aur group unconditional support establish kare toh SATISFIED. Agar provider wrong declaration return kare, duplicate edges de, ya group competing assignment ho, evidence candidate ki tarah available rehta hai aur result MISSING rehta hai. Source-observed ambiguity mein execution plan nahi banta. Static graph output runtime execution establish nahi karta.

### Source walkthrough

| src/eere/recovery.py | Hinglish explanation |
| --- | --- |
| 245–253 | _replay_original existing review_answer reuse karta hai. Explicit pinned obligation batch se review run hone ke baad original inventory origin aur previous answer ID retain hote hain. READ_SOURCE preflight bhi same helper reuse karta hai. |
| 379–407 | Frozen FollowGraphPlan scope, row, caller, span aur spelling store karta hai. Deterministic JSON target declared callee se independent hai. matches() sirf CALLS edge aur exact caller/site/spelling tuple accept karta hai. |
| 411–424 | FollowGraphBatch provider ki scoped ordered tuple hai. Outcome original edges aur found graph edges alag hold karta hai. Duplicate rows aur ordered candidate IDs preserve hote hain. |
| 427–467 | _follow_plan single diagnosed call-target row check karta hai. OpenBinding se confirmed binding spelling aati hai. Missing-edge case mein unique observed source spelling chahiye. Known ambiguous occurrence ko choose nahi karte. Conditional link ke case mein action possible hai aur candidate support group level par conditional rehta hai. |
| 470–483 | Public planner K3 projection aur actual K2 replay ke through deterministic target return karta hai. |
| 486–519 | Default provider scoped original slice return karta hai. Injected provider same query/revision/answer scope, ordered tuple, exact occurrence aur shared graph integrity follow karta hai. Batch atomic validate hota hai. Invalid response ya I/O failure ek failed attempt hai aur absence establish nahi karta. |
| 522–535 | Ordered overlay requested occurrence ki edges replace karta hai. Unrelated edges aur original graph preserve hote hain. Missing initial edge par observed edges append hote hain. |
| 538–594 | Executor K3/history/budget validation ke baad actual K2 replay se graph bind karta hai. Zero/exhausted budget par provider call nahi hota. One follow run se one consecutive attempt append hota hai. |
| 595–end | Existing answer, citations aur lineage ke saath separate candidate graph review chalta hai. Accept only K2 group-level support. Shared attempt found_evidence_ids empty hai kyunki graph relations source evidence IDs nahi carry karte. Actual graph candidates outcome.found_edges mein hain. Shared validate_recovery_result har returned outcome par chalta hai. |

### Complexity, provenance and boundaries

Traversal scope is one pinned occurrence and one provider invocation. The baseline adapter filters G pinned edges in O(G). Validate and retain R returned edges in O(R + their candidate/condition fields). Candidate overlay is O(G + R) time and space. End-to-end work additionally includes original K2 replay, candidate K2 review, K3 comparison, pinned rereads and existing conflict checks. Tuple order is significant. Duplicate relationship records remain legal. Duplicate candidate IDs within one uncertain edge remain invalid under GraphRelationship. Provider responses may reference existing symbol/file records at the pinned snapshot; the current milestone adds neither actual upstream graph resolution nor runtime authenticity. Scope and semantic source checks establish consistency. S1 exact pinned decoded maps, S4 occurrence and resolution convention alignment, versioned claim-local citations and a real producer replay remain outstanding.

### Actual errors, verification and coverage audit

The first implementation's 48 recovery tests passed. Ruff initially flagged TRY004 for rejecting a response list with ValueError. Corrected the explicit malformed-type path to TypeError and kept it inside the rejected-result boundary. Added two meaningful regressions for the ordered unrelated edge overlay and a valid diagnosed call link with empty reviewed associations. Prior judgement type round-trip regressions still pass.

| Offline run | Passed |
| --- | ---: |
| K4.2 | 23 |
| K4.1 audit | 27 |
| All pre-K4 EERE files including serialization regressions | 494 |
| Shared integration | 19 |
| EERE with coverage | 544 |
| Full repository | 882 |

Runs overlap. Zero failures, skips, xfails and deselections. Python 3.11.9 existing venv and all four offline UV settings. Ruff lint, formatting for 45 files and tracked/untracked whitespace checks passed. EERE coverage 1,607/1,612 statements (99.69%) and 616/624 branches (98.72%). recovery.py 246/249 statements (98.80%) and 66/70 branches (94.29%). There are three unchanged READ_SOURCE defensive checks at 127, 136, 139 for contradictory file/count combinations not emitted by genuine K2 routes. The remaining graph arc 530→527 would skip a second existing matching edge during overlay. Preflight prevents executing a recovery for duplicate original edges. Returned duplicates are covered and remain ambiguous. No coverage exclusions or synthetic calls into that unreachable path.

### Interview questions

- **Do unresolved edges justify a resolved target?** Existing uncertainty remains. An independently supplied resolved edge still needs pinned provenance and K2 semantic support.
- **Why are candidate graph edges stored separately?** GraphRelationship has no shared SourceEvidence ID. The attempt remains auditable and verified citations keep their original IDs.
- **How do duplicates affect determinism?** Preserve producer order and duplicate occurrences. K2 can then report ambiguity rather than accidentally treating one deduplicated edge as a unique call.

### K4.3 proposal only

SEARCH_CHUNKS broadens a typed unresolved gap when exact source or graph recovery cannot supply enough evidence. Start with one bounded local adapter call tied to repo/full commit, query, answer version and obligation. Use typed gap and known lexical identifiers to build a deterministic search request. Validate returned RetrievalResult and chunk IDs against pinned maps and preserve ranked candidates. Bind any candidate citation to exact SourceEvidence, then use K2 before promoting support. Test valid support, irrelevant and duplicate hits, stale revisions, empty and failed search, budget, deterministic replay, and no runtime promotion. Dinesh's actual retrieval convention and real integration remain dependencies. Implementation awaits approval.


## R6 — Unicode definition evidence verification

Branch feature/eere-evaluation at 64125f4ac31fad370b8e8a770a2038a5f7fbe3fb. Approved working-tree changes for K4.1, K4.2 and the K3 serialization correction were preserved. Before edits, offline runs reproduced 882 repository tests, 544 EERE tests, 1,607/1,612 statements and 616/624 branches. PR #2 reference: 97e1be6ddc7804708f8b340eb401f400b41a8a34.

### Theory and the reproduced error

Python identifier kisi function, class ya method ka name hai. Unicode mein ek hi logical name ki visual ya compatibility spellings alag ho sakti hain. Jaise invoice ki original spelling archival receipt par exactly rehni chahiye, compiler lookup ke liye canonical name use kar sakta hai. Python NFKC compatible forms ko normalize aur combining sequences ko compose karta hai. K2 ke pre-fix probe mein pinned def \u212aelvin(): pass ka AST name Kelvin tha. Graph aur shared symbol bhi Kelvin use karte the. Old regex raw source line par literal AST name dhundhti thi aur public verify_proposition ne INSUFFICIENT with continued_header return kiya. Source first-line par hi tha.

```python
import ast
from unicodedata import normalize

raw = "\u212aelvin"
assert normalize("NFKC", raw) == "Kelvin"
assert ast.parse(f"def {raw}(): pass").body[0].name == "Kelvin"
assert raw != "Kelvin"
```

Tokenization Python text ko keywords, names aur punctuation mein divide karti hai. Python 3.11 stdlib tokenizer cafe followed by a combining acute mark ko NAME aur ERRORTOKEN mein split kar sakta hai, even though ast.parse valid identifier accept karta hai. Incomplete header par poora token stream eagerly read karne se TokenError aa sakta hai. Isliye new check lazily sirf header keyword tokens consume karti hai, phir original line se complete identifier leti hai. Source code AST mein parse hua; analyzed code execute nahi hua.

### Implementation walkthrough

| src/eere/verification.py | Hinglish explanation |
| --- | --- |
| 177–183 | AST node kind se exact keyword sequence choose hoti hai: class, def, ya async def. |
| 185–192 | Original physical header ka leading indentation hata kar lazy tokenize generator banate hain. Exact NAME keyword tokens check hote hain. Agar async aur def alag physical lines par hain, conservative first-line check false rehta hai. |
| 194–202 | Last keyword ke end column ke baad spelling ki original slice first header delimiter tak read hoti hai. isidentifier() full identifier validate karta hai. NFKC sirf isi spelling par lagti hai aur normalized name AST name se exact compare hota hai. Case folding aur whole-source normalization ki zaroorat nahi hai. |
| 205–232 | AST parse aur original lexical owner, symbol kind, AST definition range aur declaration indexing reuse hote hain. Existing graph and citation checks same identities compare karte hain. A name genuinely outside the first physical line stays unsupported. |

For D declarations and respective header lengths H, the new work is linear in sum(H), with O(max(H)) transient memory for line/token slices and normalized spelling, in addition to existing source splitting and AST costs. The derived source ID and evidence ID still use pinned file and inclusive lines. SourceEvidence and CitedSpan retain original Unicode spelling, CR/LF/CRLF, and terminating-newline presence. Normalization never substitutes evidence or proves runtime execution.

### Actual failures and regressions

The first focused symbol run had 62 passes and four setup failures. K1's existing question rules did not generate definition obligations for several non-ASCII normalized names. Those test cases now pass explicit shared definition obligations to isolate K2. The Kelvin and ASCII cases continue through the genuine K1 path. K1 grammar remains an existing integration limitation for arbitrary Unicode query names.

Fifteen R6 cases cover ASCII, Kelvin, decomposed café, Other_ID_Start, async functions, classes and methods, continuation where the name stays on the cited line, differently normalized/cased assertions, malformed headers, supported and unsupported continuations, exact line-ending retention and Unicode call-target verification. Negative tests assert MISMATCH or INSUFFICIENT and empty supporting IDs. Positive tests bind the original citation ID, exact raw text, full definition range and symbol target.

### Pending combined historical S1 → S2 → S3 → K2 regression

S1/S2/S3 implementations are absent from the current checked-out branch. Isolated K2 is ready. The historical combined regression is prepared as this fixture and assertion sequence for the authorized integration branch:

1. In a temporary fixture Git repository, commit a decorated Kelvin-sign definition with mixed CR/LF/CRLF and a distinctive original literal. Save commit A. Advance to B with a different literal and leave a third literal in the working tree.
2. Call ingest_snapshot pinned to A, then parse_snapshot and extract_snapshot_symbols using the accepted S1 maps and same retained AST. Assert S3 emits normalized Kelvin, the expected definition range after the decorator, and the file/symbol IDs scoped to A.
3. Use that real S3 symbol plus a shared GraphNode and same-revision DEFINES edge in the K2 fixture. Build SourceEvidence from the exact A header location and run shared validate_evidence, trace_claim_provenance and verify_proposition. Assert SUPPORTED, original Kelvin sign and exact line terminator, expected citation ID, and the same S3 symbol ID and definition range.
4. Reject B or working-tree citations in the A verification. Compare B's own IDs and literal to A and assert different evidence/symbol IDs. Runtime remains open with static source.

Historical producer-to-EERE readiness remains pending until that regression actually runs on a combined integration branch. S1 decoded-source provenance, S3 trusted unmodified AST, graph occurrence conventions and versioned claim-local citation dependencies remain applicable.

### Offline verification

Existing Python 3.11.9. UV_NO_SYNC=1, UV_OFFLINE=1, UV_NO_ENV_FILE=1 and UV_PYTHON_DOWNLOADS=never. Runs overlap.

| Run | Passed | Failed | Skipped | Xfailed | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Focused R6 | 15 | 0 | 0 | 0 | 0 |
| Previous K1–K3, including serialization regressions | 494 | 0 | 0 | 0 | 0 |
| K4.1 audit | 27 | 0 | 0 | 0 | 0 |
| K4.2 | 23 | 0 | 0 | 0 | 0 |
| Shared integration | 19 | 0 | 0 | 0 | 0 |
| All EERE | 559 | 0 | 0 | 0 | 0 |
| Full repository | 897 | 0 | 0 | 0 | 0 |

| EERE module | Statements | Branches |
| --- | ---: | ---: |
| verification.py | 284/284 | 107/108 |
| diagnosis.py | 432/432 | 241/242 |
| diagnostic_types.py | 145/145 | 16/16 |
| guards.py | 187/189 | 74/76 |
| obligations.py | 102/102 | 44/44 |
| recovery.py | 246/249 | 66/70 |
| review.py | 227/227 | 74/74 |
| Total | 1,623/1,628 (99.69%) | 622/630 (98.73%) |

New header logic is covered. Remaining verifier arc 670→677 is unchanged empty-file syntax loading behind a validated source site. Existing misses are the diagnosis reason fallback, guard header trivia skips, READ_SOURCE contradictory diagnostic defenses, and FOLLOW_GRAPH's second existing matching edge, prevented by execution preflight. Ruff, formatting for 45 files, and tracked/untracked whitespace passed.

### Interview questions

- **Why not apply NFKC to the whole file?** It could alter literals, comments, quoteable evidence and coordinates. Normalize only the identifier being compared.
- **Can a tokenizer produce a different token boundary from the AST parser for Unicode?** Yes. The Python 3.11 combining mark probe did. Use exact physical spelling validated as an identifier and compare its normalized semantic value.
- **Why does a case mismatch stay open?** Python uses case-sensitive identifiers. NFKC handles compatibility equivalence, while case folding would incorrectly equate distinct names.

R6 changed only verification.py, test_symbol_verification.py and this member log. R6 completion and K4.3 implementation await explicit approval.


## K4.3 — Bounded SEARCH_CHUNKS recovery

Verified feature/eere-evaluation at 64125f4ac31fad370b8e8a770a2038a5f7fbe3fb. Offline baseline reproduced 897 repository tests, 559 EERE tests, 1,623/1,628 statements and 622/630 branches. R6 isolated K2 acceptance, the K3 serialization correction, and prior K4 work were preserved.

### Theory and example

Library catalogue mein highest-ranked book pehle mil sakti hai, par answer ka proof actual page se aata hai. Billing fixture mein search provider ka highest BM25 score send ki separate definition ko milta hai. Lower-ranked chunk lines 2–4 se outer aur inner guards milte hain. Dono hits original order, score, rank aur run identity ke saath saved hain. K2 guard verifier lower-ranked citation ko support ke liye accept karta hai. Irrelevant result attempt ki found list mein rahta hai. Ek hi chunk different retrieval runs mein appear ho sakta hai. Do chunker versions same location bhi return kar sakte hain. Ranking provenance preserved hai; citation list mein same pinned span ka evidence ID ek baar aata hai.

A RecoveryAttempt counts one real provider invocation. The attempt can succeed with zero hits, fail with an I/O error, or reject a malformed batch. Empty or malformed retrieval keeps a valid open obligation MISSING. Existing authoritative UNAVAILABLE and runtime restrictions still apply. A repeated request requires an explicit invocation with budget; no retries are scheduled here.

### Code walkthrough

| src/eere/recovery.py | Hinglish explanation |
| --- | --- |
| 225–257 | READ_SOURCE ka original deterministic version key preserve karte hue shared answer builder reuse hota hai. Builder selected claim mein candidate IDs append karta hai, dict.fromkeys se order-preserving deduplication karta hai aur UUID5 se separate answer identity banata hai. |
| 646–688 | Frozen plan original query, answer, pinned revision aur row se tied hai. UserQuery request deterministic lexical terms carry karti hai. Target JSON includes scope, row, request text and hit limit. Batch original ranking records and chunk inventory retain karti hai. |
| 691–733 | Positive hit limit validate hota hai. Single open reviewed row chahiye, with CitationGap or GuardGap. Identifier reviewed call spelling se aata hai, ya symbol qualified name se when no spelling is available. Diagnostic reason codes structured tags ke roop mein use hote hain. |
| 736–754 | Public planner pehle K3 projection validate karta hai. Phir original scope se deterministic plan nikalta hai. Planning invokes no provider. |
| 757–794 | One callback returns scoped batch. Echoed scope/request, tuple type, hit limit, shared record models, query identity aur run uniqueness check hote hain. Chunk inventory must exactly back ranked hits. validate_chunk reads exact pinned source text, including physical line endings. A malformed record rejects the whole batch before citations are produced. |
| 797–804 | Ranked hits first-seen location order mein SourceEvidence bante hain through evidence_id_for. Shared ranking records retain duplicates permitted across runs, and same-span chunks may retain distinct chunk IDs. |
| 807–end | K3 history and budget validate karo, then original K2 replay graph/source handoff confirm karta hai. Budget available ho toh one search execute karo. Candidate answer aur review separately run hote hain. Established group support with a retrieved citation is required before SATISFIED. One consecutive attempt records unique found evidence IDs and every returned shared RecoveryResult is validated. |

### Complexity, tests and limits

For H hits and C unique chunks within the caller's cap, ranking/ID validation and candidate deduplication take O(H + C) expected time and O(H + C) storage besides records and text. Pinned span validation uses the existing reader, so it may scan each containing file once per validated chunk; the existing K2 replay and candidate-review parsing and graph costs are additional. No relevance scores are compared across different retrieval methods. One provider call and bounded accepted hits do not impose a provider runtime or byte limit.

The first post-implementation focused file run passed all 72 cases then present. Additional regressions exercised definition support, wrong guard assertion, stale input/changed graph, unordered response, and open findings without a searchable gap. There were no failing test or lint runs during this implementation.

| Offline run | Passed |
| --- | ---: |
| K4.3 | 28 |
| K4.1 audit | 27 |
| K4.2 | 23 |
| Pre-K4 EERE files including R6 and K3 serialization tests | 509 |
| Shared integration | 19 |
| All EERE with coverage | 587 |
| Full repository | 925 |

All runs overlap and reported zero failures, skips, xfails and deselections. Existing offline Python environment used. EERE coverage 1,736/1,741 statements (99.71%) and 656/664 branches (98.80%). recovery.py coverage 359/362 statements (99.17%) and 100/104 branches (96.15%). Its remaining misses are the existing READ_SOURCE defensive paths at 134, 143 and 146 and the FOLLOW_GRAPH overlay arc 542→539 for a second original matching edge prevented by execution preflight. Ruff lint, formatting of 45 files and tracked/untracked whitespace checks passed.

Dinesh's adapter still needs pinned exact-text chunks, stable chunker versions, bounded results, query/run IDs, ordered ranks, method and scorer versions, and raw scores on their respective scales. The approved provider is mocked. Real producer-to-EERE integration remains pending, including S1–S3 historical source replay, graph occurrence conventions and Dinesh's versioned answer/citation handoff. K1 question grammar still does not recognize some Unicode names despite the isolated R6 verifier correction.

### Interview questions

- **Why can rank 1 appear only as found evidence?** Rank measures retrieval preference. K2 verifies whether the pinned source span establishes the particular assertion.
- **Why keep duplicate ranks from different runs?** Rank scope is per run. Separate run IDs preserve independent ranking provenance. The same chunk or rank repeated within one run is invalid.
- **Why generate a candidate answer ID?** Its citations differ from the original answer. Verification needs to preserve both versions and their lineage.
- **What does an empty bounded search establish?** Only that this action returned no candidates. It leaves availability and runtime execution open.

### K4.4 proposal only

CHECK_RUN_RECORD would make one bounded producer lookup for a diagnosed runtime gap when a concrete producer/run identity and approved evidence contract are available. Plan scope from the pinned repository, commit, query, answer and actual job ID. Validate any returned observation and provenance before attributing execution. Wrong-job or stale records, empty results, provider errors and zero budget should remain explicit tests. Preserve MISSING without authoritative support. Implementation requires explicit approval and any necessary producer-contract review.


## K4.4 — CHECK_RUN_RECORD and final K4 replay

Kamlesh approved K4.3 and authorized K4.4. The starting checkout was feature/eere-evaluation at 64125f4ac31fad370b8e8a770a2038a5f7fbe3fb, with an empty index and seven existing changed paths. Baseline replay reproduced 925 repository passes, 1,736/1,741 EERE statements and 656/664 branches. Existing K3 serialization, R6 and K4.1–K4.3 changes were preserved.

### Theory and implementation in Hinglish

Courier ka dispatch rule dekh kar pata lagta hai ki parcel kab bhejna chahiye. Us parcel ki tracking ke liye courier aur exact tracking ID separately chahiye. Billing mein lines 2–4 ka source `ready` aur `approved` guards establish kar sakta hai. Job ka exact ID aur producer independently established hon tabhi runtime record lookup plan banega. "Last job" text se ID guess karna unsafe hai. Provider ka "record available" response record availability ki declaration hai. Current contracts se `send()` ka execution ya non-execution verify nahi hota.

```python
plan = plan_check_run_record(context, obligation_id, known_targets=(known_target,))
if plan is not None:
    outcome = recover_check_run_record(
        context, obligation_id, max_recovery_attempts=1,
        known_targets=(known_target,), provider=mock_provider,
    )
```

Pehli line K3 handoff validate karti hai aur unique exact target return karti hai. Doosri line sirf eligible case run karti hai. Recovery function khud budget, history, scope aur original review fir validate karta hai. Last arguments external identity aur callback ko separate rakhte hain. `(known_target,)` ek tuple hai. Trailing comma single entry ko tuple banata hai.

| Code | Hinglish walkthrough |
| --- | --- |
| recovery.py 918–939 | `RunRecordPlan` pinned query, revision, answer, obligation aur producer/run/record selector carry karta hai. JSON target same input par same rahega. Frozen batch producer facts aur references rakhti hai, frozen outcome shared result ke saath separate batch rakhta hai. |
| recovery.py 942–967 | Har supplied target model aur scope se check hota hai. Set identical target duplicates deduplicate karta hai. Do distinct selectors ambiguous hain, isliye lookup plan nahi banta. Ek selector ke saath K3 ka typed `MissingRuntime` finding bhi chahiye. Omitted runtime obligation bina aise finding ke open rehti hai. |
| recovery.py 970–988 | Public planner K3 projection validate karke obligation view choose karta hai. Planning zero calls aur zero attempts karti hai. |
| recovery.py 991–1014 | Each response tuple ki limit eight hai. Existing K3 validator pinned resource allowlist aur provenance references check karta hai. Wrong scope, contradictory facts aur unsupported authentication reject hote hain. Cross-obligation aur orphan references reject hote hain. Accepted tuple order preserve hota hai. |
| recovery.py 1017–1056 | History aur budget pehle check hote hain. Existing attempts copy hote hain. Budget khatam ho toh provider invoke nahi hota. Invalid callback reject hota hai. |
| recovery.py 1057–1087 | Original K2 review replay hota hai. Callback exactly ek baar invoke hota hai. Callback ke exception ko usi boundary par handle karke actual failed attempt count hota hai. Response validation separately hoti hai. Attempt ke found IDs empty hain kyunki runtime observations source citations nahi hain. |
| recovery.py 1088–1102 | Original result status and support preserve hote hain. Runtime status `MISSING` hai. Final shared result validate hota hai. Batch separately return hoti hai aur answer unchanged rehta hai. |

### Algorithm, regressions and engineering decisions

For T supplied target selectors, F findings on the chosen obligation, and H retained history entries, selector validation and deduplication take expected O(T + F) time and O(T) space. The action copies O(H) attempt references. At most one external callback runs. For B returned facts and P references, response identity, provenance and conflict indexing take expected O(B + P) time and O(B + P) space, with B and P each capped at eight. Existing K3 projection validation, history evidence validation and K2 replay add their own review, graph and pinned source costs. The response bound limits accepted records, not call latency or the size of a producer's internal work. A synchronous mock has no external service or timeout contract.

The first recovery test run reported 78 passes and 27 failures: the new fixture selected the first billing obligation, which is the branch condition. The fixture now selects by `ObligationKind.RUNTIME_OBSERVATION`, after which all 105 cases then present passed. The final replay added the 106th recovery test. It uses an actual incomplete READ_SOURCE attempt as history for SEARCH_CHUNKS, checks the retrieved irrelevant chunk stays only in found IDs, runs FOLLOW_GRAPH with a cross-file target, and checks CHECK_RUN_RECORD keeps a negative runtime assertion open. The four outputs and original answers are checked on replay, including full revision scope. Ruff initially flagged broad exception handling. The exception catch is limited to the external provider call with a documented lint exception so any ordinary provider failure counts as one executed attempt, while internal bugs outside the call and validation boundary still surface. Exception payloads are not returned or logged.

### Offline verification

| Separate run | Passed |
| --- | ---: |
| K4.1 audit | 27 |
| K4.2 | 23 |
| K4.3 | 28 |
| K4.4 and final K4 replay | 28 |
| Pre-K4 EERE regressions, including R6 and the K3 serialization fix | 509 |
| All EERE | 615 |
| Shared integration | 19 |
| Full repository with EERE coverage | 953 |

Runs overlap. Failed 0, skipped 0, xfailed 0, deselected 0. Python 3.11.9 and the existing offline environment with sync, uv dotenv loading and interpreter downloads disabled. Ruff lint, formatting (45 files) and tracked/untracked Git whitespace checks passed. EERE coverage: 1,806/1,811 statements (99.72%) and 676/684 branches (98.83%). recovery.py: 429/432 statements (99.31%) and 120/124 branches (96.77%). New runtime recovery paths were covered. Earlier defensive READ_SOURCE paths at 138, 147 and 150 reject contradictory cross-file or count combinations that genuine K2 routes do not emit. The graph overlay arc 546→543 would encounter a second matching original edge, blocked at execution preflight. Other EERE misses are the diagnosis reason with no descriptions (705→707), token skipping around guard expressions (guards.py 110 and 117), and the verifier's empty-file fast path (670→677).

### Pending integrations and limitations

The mock lookup requires a caller with an independently established exact producer/run/record ID. It validates the declared identity and provenance on the returned facts. It does not authenticate a live producer or establish execution, non-execution or authoritative unavailability. A genuine producer contract would need team approval, including how to bind run and event identity to a pinned revision and how to validate producer authority. Dinesh's real retrieval adapter and versioned answer/citation handoff still need coverage against pinned outputs. Subrat's graph occurrence conventions and the historical S1–S3 pinned-source Unicode test remain pending approved integration. The K1 question grammar still misses some Unicode identifier forms that the isolated R6 verifier supports.

### Interview questions

- **Why require both a producer and a run ID?** Opaque run IDs are meaningful inside a producer namespace. A matching ID from another producer could refer to a completely different execution.
- **Why keep availability observations separate from source evidence IDs?** Shared evidence IDs presently represent static source. A runtime declaration can be preserved for inspection without being promoted to verified execution.
- **Why does an empty response record an attempt?** The callback executed. An unplanned or budget-blocked lookup never calls the provider, so no attempt was made.
- **How can the replay check support separately from discovery?** It checks that both retrieved chunks have found IDs, and that only the useful retrieved citation contributes to the K2 supporting set. Graph and runtime records have their own observed outputs.
- **Why do contradictory facts reject the batch?** Accepting one based on response order would make the result arbitrary. Rejecting the set preserves uncertainty and counts the actual attempt.

### K5 proposal only — budget-aware self-correction

Budget ko prepaid plan samjho. Pehle existing proof check karo. Agar obligation already supported hai toh call ka cost zero hai. Har manual action ke baad history serialize karo. Next orchestration milestone should use the approved per-obligation limit and an ordered action policy over structured gaps. Track obligation, action, target, pinned revision and verified support. An ID newly found but irrelevant is no progress. Stop when established support is reached, applicable authorized unavailability is established, no useful novel step remains, or budget is exhausted. The current runtime capability still leaves runtime gaps open. Ask Dinesh for a fresh version linked to the original when verified evidence warrants a revision. Proposed files are `src/eere/correction.py` and `tests/eere/test_correction.py`. Test zero budget with direct support, exact budget boundary, duplicates, irrelevant new evidence, pinned revision mismatch, consecutive attempt numbers, answer lineage, and explicit stop reasons. Implementation requires a new approval.

## K5.1 — Budget management and stopping conditions

Kamlesh approved K4 and authorized K5.1. Branch feature/eere-evaluation, HEAD f8bc1ed0fddccd95e817d7e22ef9ce8248ada9fd, empty index and clean starting tree were verified. The existing Python 3.11 offline environment reproduced 953 baseline passes.

### Theory in simple Hinglish

Budget prepaid balance jaisa hai. Billing question ke do alag obligations hain. Ek poochta hai kaunse guards `send()` ko control karte hain. Doosra poochta hai kya particular job mein `send()` chala. Dono ka budget alag count hota hai. Direct citations se guard already verified hai toh zero remaining budget par bhi `SATISFIED` milega. Runtime kehne ke liye genuine execution proof chahiye. Static lines ya provider ki declaration se runtime status `MISSING` hi rehta hai.

Ek read execute hui aur incomplete span mila, toh count 1 hai. Plan banane, invalid input reject karne ya skipped action se count 0 rehta hai. Limit 2 par pehli actual read ke baad 1 bachta hai. Doosri actual read bhi fail ho toh result `MISSING`, decision `BUDGET_EXHAUSTED`. Agar pehli read ke baad budget bacha hai lekin kisi action ke liye required identity nahi hai, decision `NO_ELIGIBLE_ACTION`. Defined authoritative absence would be a separate terminal status. Current approved K3 projection does not establish it.

```python
state = assess_recovery_budget(
    context, guard_id, max_recovery_attempts=2,
    action_eligible=plan is not None, history=saved,
)
remaining = state.remaining_attempts
```

Pehli line existing pinned K2/K3 context aur guard obligation leti hai. Agli line total attempt ceiling deti hai. Uske baad strict boolean batata hai ki caller ka plan eligible hai. History mein actual K4 results hote hain. Last line limit se valid attempt count subtract karti hai. Assessment khud koi budget reserve ya provider call nahi karti.

### Code walkthrough and decisions

| Lines in correction.py | Hinglish walkthrough |
| --- | --- |
| 13–23 | Enum decision ko machine-readable banata hai. Mapping sirf current K3 ke terminal status ko terminal budget decision mein translate karti hai. Historical status se existing support ya authority assume nahi hoti. |
| 28–40 | Frozen assessment current scope, selected history scope, shared result, ceiling aur used count hold karti hai. Remaining budget calculation simple subtraction hai. Shared result apne existing mutable list fields rakhta hai. Counts assessment ke time ka snapshot hain. |
| 43–66 | Function ek obligation assess karta hai. Strict integer check `True` ko budget banne se rokta hai. Eligibility boolean hai. `SuppliedHistory` ka scope aur tuple shape pehle check hote hain. |
| 68–84 | Existing K3 projection query, revision, review, obligations, evidence aur history revalidate karti hai. Full history validate hoti hai, including unrelated obligation records. Unknown selected obligation reject hota hai. |
| 85–95 | Only selected obligation ka validated record uthao. `len(attempts)` actual recorded executions count karta hai. Existing shared check consecutive numbering aur ceiling enforce karta hai. |
| 97–104 | Verified terminal status ko first priority do. Open obligation ke liye exact exhaustion check karo. Budget bacha ho toh eligibility se `NO_ELIGIBLE_ACTION` ya `MAY_ATTEMPT` decide karo. |
| 106–122 | Current review ka status, support aur reason use karo. Previous history se attempt records carry karo. Current answer aur selected history scope independently visible hain. Shared result constructor numbering aur status rules preserve karta hai. |

K4 may produce support on a separate revised answer or candidate review. K5.1 needs the reviewed context that actually establishes that support. A historical `SATISFIED` label can carry attempts but cannot upgrade an open original answer on its own. Current review wins even when budget is already spent. Previous-answer history is accepted only through the existing K3 lineage checks. Caller supplies the configured ceiling. The project Settings layer owns its 0–10 policy, while the assessment and shared validation honor a nonnegative integer supplied explicitly.

Per assessment, beyond K3, finding the requested result scans O(O) current obligations and O(H) historical results. Constructing the shared result uses O(A + E) time and space for A selected attempts and E evidence IDs in those attempts and current support. Count arithmetic is O(1). Existing K3 validation for the whole pinned context and history adds its own source and evidence checks. This is accounting for a validated K4 history, not attestation of externally fabricated attempts. The shared attempt target is opaque. The current scope, obligation, referenced evidence, and lineage are checked by existing validators.

### Actual failures and verification

The first focused run returned 28 passes and two failures in negative test expectations. The evidence test used an invalid-format ID, so Pydantic rejected it before the inventory check. A well-formed absent ID now tests the unknown-evidence boundary. The revision test expected different error wording. It now asserts the existing review identity error. No validator was weakened. The final focused suite covers direct support at zero budget, planning and skipped actions, K4 failed execution counting, exact exhaustion, per-obligation isolation, previous-answer lineage, malformed histories and budgets, foreign revisions, and runtime status restrictions.

| Offline run | Passed |
| --- | ---: |
| Focused K5.1 | 30 |
| Previous K1–K4 and R6 EERE files | 615 |
| K4 recovery subset | 106 |
| Shared integration | 19 |
| All EERE | 645 |
| Full repository with EERE coverage | 983 |

Runs overlap. The full suite included all 15 R6 tests. All final runs reported zero failures, skips, xfails, and deselections. Existing Python 3.11 with sync, dotenv loading by uv, downloads and dependency resolution disabled for offline execution. Ruff lint, format check for 47 files, and Git whitespace passed. EERE coverage: 1,854/1,859 statements (99.73%) and 690/698 branches (98.85%). correction.py: 48/48 statements and 14/14 branches. The prior misses in diagnosis, guards, recovery and verification remain. Coverage of the stop decision does not demonstrate authoritative unavailability. Current K3 supplies no such evidence.

Historical S1–S3 Unicode replay, K1 Unicode question grammar, graph occurrence conventions, Dinesh's retrieval and versioned-answer handoff, and an approved runtime producer contract remain open integration dependencies. K5.1 accepts caller-provided eligibility and does not reserve per-call capacity. The caller must reassess updated history after each actual execution. There is no concurrent coordination protocol.

### Interview questions

- **Can a zero-budget obligation still be satisfied?** Haan. If the current K2/K3 review already establishes support, no recovery call is needed.
- **Does a failed provider call consume budget?** Haan. Actual call execute hui. No-plan, skipped, and rejected preflight have no new attempt.
- **Why reject an over-budget history rather than clamp remaining to zero?** Clamp an inconsistent historical record hide karega. Validation should surface it.
- **Can an old success mark the current draft satisfied?** Only current reviewed support establishes satisfaction. Preserve the prior attempt and verify the answer version that uses the recovered evidence.
- **Why separate no eligible action from unavailable?** Pehla describes the current action plan. Doosra would require independent evidence of absence.

### K5.2 proposal only — Detect repeated work and lack of progress

Revisiting the same clerk with the same question and same records burns budget without advancing the case. A different receipt number also gives no benefit if it is irrelevant. Propose a pure progress assessment over a caller-supplied action, canonical target, pinned revision and obligation, before/after K5.1 snapshots, and validated K4 attempts. Track repeated action/target pairs separately from newly verified support. Treat irrelevant finds and repeated evidence IDs as insufficient by themselves. Cover empty and failed results, a novel target, duplicate attempts, new but irrelevant IDs, verified support on a valid new answer, and stale-scope inputs. Define the no-progress policy before wiring automatic action selection or any iterative loop. Implementation requires explicit approval.


## K5.2 — Duplicate attempt prevention and progress detection

Kamlesh approved K5.1 and authorized K5.2. The starting branch was feature/eere-evaluation at f8bc1ed0fddccd95e817d7e22ef9ce8248ada9fd with an empty index and the three approved K5.1 working-tree paths. The existing offline environment reproduced 983 baseline tests.

### Theory in simple Hinglish

Courier counter pe receipt ke chaar parts dekho: kaunse snapshot ka case, kaunsi requirement, kaunsa action, aur exact target kya tha. Same counter aur same tracking ID ki executed receipt history mein hai toh duplicate match milega. Form draft, skipped request aur failed preflight ki execution receipt nahi hoti. Provider tak request gayi aur error mila, toh execution hui, isliye receipt count hoti hai. Source range badal gaya ya search ka hit limit badal gaya toh request different hai.

Progress ke liye nayi receipt aur actual resolution alag check karte hain. Billing ke liye highest retrieval score wala snippet agar lines 6–7 se hai, toh woh naya candidate ho sakta hai. Guards verify karne ke liye K2 ko correct pinned span check karna hoga. Conditional alternative ka support track hota hai, lekin jab tak competition resolve nahi hoti, woh established obligation support nahi ban jata. Ek assertion verify hui aur doosri open hai toh verified partial progress recording hoti hai. Agar pehle verified assertion baad ki answer version mein kho gayi, regression record hoti hai.

```python
repeat = assess_duplicate_attempt(
    context, guard_id, plan, max_recovery_attempts=2, history=saved,
)
delta = compare_recovery_progress(
    before, after, guard_id, max_recovery_attempts=2,
    before_history=old, after_history=new,
)
```

Pehli call caller ka K4 plan leti hai. History validated hone ke baad `matching_attempt_numbers` batata hai kaunse actual calls equivalent the. Yeh retry approval decide nahi karta. Doosri call same pinned obligation par K2/K3 before aur after replay karti hai. Attempt history ka existing prefix exact preserve hona chahiye. `delta.kind` result batata hai, aur candidate IDs aur assertion counts batate hain kya change hua. Dono functions koi recovery action execute nahi karte.

### Code walkthrough

| correction.py lines | Hinglish explanation |
| --- | --- |
| 144–172 | Frozen `ActionTarget` revision, obligation, action aur typed selector rakhta hai. Tuple adapters current K4 target formats decode karte hain. |
| 175–214 | READ validates file path, hash and inclusive range. FOLLOW caller, source location aur spelling rakhta hai. SEARCH actual request text aur hit limit compare karta hai. RUN producer, run aur record ID compare karta hai. Repository and full revision sab ke liye verify hote hain. JSON whitespace/key order aur operationally irrelevant answer/slot wrapper fields match ko affect nahi karte. |
| 217–269 | Budget aur executed history K5.1 se validate hote hain. Proposed plan current query, answer and obligation se match hona chahiye. History scan equivalent attempt numbers recorded order mein return karta hai. Budget evidence status ko original K2 replay se verify kiya jata hai. |
| 272–292 | Progress categories candidate discovery, conditional support, verified support, satisfaction, regression aur unchanged ko separate rakhti hain. Both budget snapshots before/after scope aur validated results retain karti hain. |
| 294–336 | Verified assertion key source owner, site, spelling aur symbol or ordered guards se banti hai. Answer IDs, citation IDs aur display fragment wording key ka part nahi hain. Conflicting rows verified set se bahar rehti hain. Conditional rows alag set mein jati hain. Ordered dictionaries citation/graph IDs discover karte hain. |
| 339–389 | Same pinned question aur exact obligation chahiye. Same answer ID par answer content and parent stable rehta hai. Revised answer directly before version ka child hona chahiye. Budget/history dono sides validate hote hain. No dropped or rewritten attempts. K2 replay checks semantic support so a structurally valid fabricated leaf cannot promote a short citation. |
| 391–439 | Before evidence aur prior found IDs known set banate hain. Newly appended attempts aur linked claim citations candidate IDs de sakte hain. Set differences gained/lost verified assertions calculate karte hain. Loss gets priority, then new satisfaction, verified progress, conditional support, then candidates only. Extra citation IDs, graph candidates or retrieval score khud verified progress nahi banate. |

### Complexity and limitations

For A recorded attempts and T total serialized target bytes, duplicate matching costs O(A + T) time and O(M + t) extra space, where M is the matching attempt count and t is the largest parsed target. The validated K5.1/K3 handoff and K2 replay have separate costs. For progress, beyond those checked handoffs, let A count attempts, T their target bytes, R the rows for the two obligation snapshots, X their review conflicts, and E the evidence inventory entries and candidate, citation, support, and graph references visited. The scans and hash set differences are expected O(A + T + R + X + E), plus hashing structured assertion keys including their guard sequences. The collected sets and output require O(R + X + E) working space, plus the parsed target at a time and output snapshots. K2 replays each pinned context without invoking a provider.

Duplicate identity is a fact about validated history. It is not an automatic veto, a reservation, or evidence that conditions stayed unchanged. Search keys keep query scope validated but deliberately ignore the answer and claim/slot wrapper when the operational request is equivalent. Attempt lifetime and authorization across changed evidence contexts are later policy. Progress describes change between reviewed snapshots. It does not attribute that change to a particular attempt. Candidate-only covers irrelevant and otherwise unverified evidence where K2 does not justify stronger attribution. Current K3 does not establish authoritative unavailability. Runtime execution stays MISSING under the existing contract.

Historical S1–S3 Unicode replay, K1 Unicode grammar, graph occurrence conventions, Dinesh's production retrieval and versioned-answer handoff, and a separately approved authoritative runtime contract remain pending.

### Errors, fixes, and verification

The first focused run showed 47 passes and four failures. The fixture helper was attaching the guard slot to a second, unrelated billing claim. That left an unintended open row, hid the search plan, and masked the expected satisfaction transition. The forged-support test also assumed billing had one claim. The test revision helper now attaches the guard slot only to matching guard text, and the forged fixture retains the other original claim. Ruff flagged an unused test import, which was removed. The final tests also cover a stale read file embedded within an otherwise current plan.

| Offline run | Passed |
| --- | ---: |
| Approved K5.1 baseline, before edits | 983 |
| Focused K5.1 and K5.2 | 52 (30 original, 22 new) |
| Original K5.1 alone | 30 |
| Committed K1–K4 and R6 EERE regressions | 615 |
| All EERE | 667 |
| Shared integration | 19 |
| Full repository with EERE coverage | 1,005 |

Runs overlap. Final runs reported zero failures, skips, xfails, and deselections. EERE coverage was 2,014/2,019 statements (99.75%) and 758/766 branches (98.96%). correction.py was 208/208 statements and 82/82 branches. The previous coverage misses outside correction.py remain. Ruff lint, formatting (47 files), and Git whitespace checks passed. The work used the existing offline Python environment without dependency changes.

### Interview questions

- **Failed lookup ko duplicate match kyun milta hai?** Because the lookup executed and its attempt identity was recorded. A skipped lookup has no such attempt.
- **Why does fixing a graph binding sometimes establish progress with no new source citation ID?** K2 replays the call association with the updated pinned graph and the existing source. The newly verified assertion is the progress.
- **Can a higher score establish the guard?** Nahi. Score ranks candidates. K2 decides whether the source and graph establish the assertion.
- **Why replay the verifier after structural validation?** A caller can make the report internally consistent around a wrong judgment. Replay checks the actual supporting source and pinned graph.
- **Would you block a repeated action after an upstream evidence update?** The matcher can report the duplicate. Authorization to retry in a changed context belongs to an explicit later policy.

### K5.3 proposal only — One caller-selected recovery step

Ek authorized step ko transaction ki tarah socho. First validate scope and budget, then inspect the duplicate match. A caller-provided policy could approve or skip the named action for the current evidence context. Execute at most one already-selected K4 action and preserve the actual attempt in history. Compare the resulting candidate review with the old reviewed state and return its progress and stopping decision. Proposed tests cover direct support and zero budget, skipped duplicates, a justified changed-context retry, provider failure, verified progress and regression, and rejected stale scope before any external call. Automatic action selection and iterative orchestration require separate approval. No K5.3 code was added.


## K5.3 — Controlled recovery execution

Kamlesh approved K5.2 and authorized one caller-selected K4 action per K5.3 call. Verified feature/eere-evaluation, HEAD f8bc1ed0fddccd95e817d7e22ef9ce8248ada9fd, empty index, and three existing local K5 paths. The offline baseline reproduced 1,005 passes before editing.

### Theory in simple Hinglish

Bank counter par ek transfer approve karne se pehle account, balance, transaction details aur duplicate receipt check karte hain. K5.3 mein account ka equivalent pinned query, revision, answer version aur obligation hai. K5.1 budget check karta hai. K5.2 batata hai ki exactly yeh target pehle execute hua tha ya nahi. K4 ek action chalata hai aur attempt record karta hai. Callback fail bhi ho toh call hui thi, isliye ek attempt count hota hai. Planning, invalid request, zero budget aur duplicate skip attempt count nahi badhate.

For billing, read plan ka target lines 2–4 ho sakta hai. EERE re-verification se guards support hote hain aur separate candidate answer accept hota hai. Lines 6–7 ka retrieval sirf candidate ho sakta hai. A graph follow can support the selected call target while invalidating an already verified guard on the same occurrence. In that case K5.3 reports the attempted improvement and the guard regression, keeps the original accepted graph and answer, and retains the actual attempt. A runtime observation remains separate from verified execution evidence.

```python
result = execute_recovery_step(
    context, guard_id, read_plan,
    max_recovery_attempts=2, history=prior_history,
)
```

Pehli line action select nahi karti. Caller already checked `read_plan` deta hai. Keyword arguments total per-obligation ceiling aur previous executed attempts dete hain. Output mein accepted context, updated history/budget, raw K4 observation, before/after verification aur receipt milti hai. Agla action is function ke bahar decide hoga.

### Line-by-line walkthrough

| correction.py lines | Hinglish explanation |
| --- | --- |
| 477–513 | Outcome enum stop, duplicate, rejected authorization, execution, provider failure aur regression ko separate karta hai. Frozen receipt actual K4 attempt ko query/answer scope aur evidence key se link karti hai. Explicit retry object previous receipt aur prior reviewed context carry karta hai. |
| 516–523 | Exact same caller-selected action ka K4 plan regenerate hota hai. Arbitrary file range, request or occurrence callback tak nahi pahunchta. |
| 526–557 | Evidence key reviewed claim citations se banti hai. READ also checks targeted text availability. FOLLOW also records the matching graph occurrence edges. SEARCH uses relevant reviewed citations, so merely wrapping the same claims in a fresh answer ID does not create a change. Runtime lookup ke liye current contract koi verified changed-evidence key support nahi karta. |
| 560–585 | Retry proof latest equivalent executed attempt aur same target se match hona chahiye. Scope verify karo, old and current K2/K3 states compare karo, old plan ka target receipt se match karo, aur old evidence key reproduce karo. Verified difference ke bina retry reject hoti hai. |
| 588–594 | History ko obligation ID se index karo. Selected result update hota hai. Unrelated results aur unka order preserve hota hai. |
| 596–629 | K4 candidates verified inventory mein inspectable rehte hain. READ/SEARCH versioned candidate answer carry karte hain. FOLLOW same answer ke saath candidate graph reconstruct karta hai. K3 diagnosis candidate review se nikalti hai. |
| 632–646 | Har obligation ka established support check hota hai. Selected obligation improve hone par bhi doosri obligation regress ho sakti hai. |
| 649–710 | Validate retry shape, stop conditions, pinned scope, existing history, budget aur duplicate before provider invocation. If no plan is supplied, report the budget stop decision. |
| 712–759 | Exactly one existing K4 action dispatch hota hai. Callable prerequisites pehle check hote hain. Callback exception K4 ke normal failure channel tak jaati hai, isliye legitimate failed attempt record hota hai. Malformed responses retain K4's validation explanation. |
| 762–821 | K4 must return exactly one consecutive attempt with the original prefix intact and the selected action/target. K5.2 candidate progress compare karta hai. Only verified improvement without regressions accepts candidate context. Otherwise keep original answer and graph plus candidate evidence records needed to validate found-ID history. Recalculate accepted budget and retain the observed outcome separately. |

### Complexity and integration boundaries

Let H be the number of history results, A the selected attempt count, O the obligation count, X the before/after conflict records, R the reviewed rows, E the evidence references visited and G the graph edges. Beyond the existing K2/K3 replays and provider cost, this step adds O(H + A) history work, O(E log E + G) worst-case retry-key work including sorted cited IDs and scanning a matching graph occurrence, and O(O × X + R + E) for cross-obligation regression checks using K5.2 summaries. Candidate context assembly adds a shallow evidence map copy and, for FOLLOW, a graph overlay. Working space scales with the copied evidence, retained attempt/history records, and optional graph view. None of this creates another provider call.

Receipts and histories are application records from caller-managed, validated contexts. They are not signed attestations. Same-target runtime retries have no qualifying verified change under the current contract. The accepted budget reports the remaining count and whether the accepted state is terminal. For an open state after execution, no next action has been supplied to the accounting call. A K4 contract violation raises rather than guessing which attempt ran. Current tests exercise the actual four K4 implementations and their provider failure paths.

Still pending: K1 Unicode question grammar, historical S1–S3 Unicode replay after PR #2 integration, Subrat's production graph occurrence conventions, Dinesh's retrieval and answer-version adapters, and an approved authoritative runtime producer contract.

### Errors and offline results

Ruff first rejected an out-of-order test import; sorting fixed it. The initial focused test run passed all 67 cases then present. Final focused tests added malformed/successful SEARCH handling and the full run passed 68. The history update now unconditionally replaces the selected result because both callers reach it only after validating that one attempt was appended. Coverage leaves the defensive invariant error for an inconsistent K4 return unexercised; the real K4 actions return the correct append-only history.

| Offline run | Passed |
| --- | ---: |
| K5.2 baseline before edits | 1,005 |
| Focused K5.1–K5.3 | 68 (52 original and 16 new) |
| Original K5.1–K5.2 | 52 |
| Committed K1–K4 and R6 EERE regressions | 615 |
| All EERE | 683 |
| Shared integration | 19 |
| Full repository with coverage | 1,021 |

Runs overlap. All final runs reported zero failures, skips, xfails, and deselections. Python 3.11 offline, with existing dependencies. EERE coverage: 2,166/2,172 statements (99.72%) and 817/826 branches (98.91%). correction.py: 360/361 statements (99.72%), 141/142 branches (99.30%). Ruff lint, formatting for 47 files, and Git whitespace checks passed.

### Interview questions

- **Why regenerate the plan before dispatch?** Valid JSON and correct scope can still represent the wrong span. K4's planner ties the selected action to the current reviewed gap.
- **When does a failed callback consume budget?** Once invoked. Preflight rejection and skipped duplicates never create an attempt.
- **Why check every obligation for regression?** The same graph occurrence can support several claims. Improving the selected call target can damage another previously verified obligation.
- **Does receipt equality permit reuse across versions?** Only with explicit authorization, matching latest occurrence/target, validated answer lineage, and reproducible changed evidence.
- **Why keep the rejected candidate result?** It explains what the provider returned and K2 observed, while the accepted review and support stay authoritative.

### K5.4 — Deterministic action selection and bounded correction loop

K5.4 ab approved implementation mein pehle K3 ke immutable structured findings dekhe jaate hain. Code readable diagnostic reason strings parse nahi karta. Har unresolved obligation ke liye existing K4 planners safe targets banaate hain. Priority fixed hai: exact `READ_SOURCE` (0), independently planned `FOLLOW_GRAPH` (1), broader `SEARCH_CHUNKS` (2), aur sirf caller se mile known run identity par `CHECK_RUN_RECORD` (3). Equal priority par original obligation inventory order aur serialized target stable tie-break hain.

Real-life example: billing code-review mein pehle exact `if`/`else` source lines padhna ek librarian se exact shelf mangne jaisa hai. Agar isse cited support nahi milta, loop pehle action ko dobara nahi karta; next distinct, broader retrieval target try kar sakta hai. Search ranking candidate dhundhti hai, K2 re-verification hi batati hai ki candidate assertion ko support karti hai ya nahi. Agar ek call support ho jaaye aur runtime fact unknown ho, run wahi stop karta hai: execution ka record invent nahi hota.

```python
run = run_recovery_loop(
    context,
    max_recovery_attempts=2,  # per-obligation K5.1 budget
    max_total_attempts=5,     # this invocation ka hard execution cap
    max_proposals=8,          # rejected/zero-cost proposals ko bhi bound karta hai
    reader=source_reader,
    search_provider=retriever,
)
```

Line by line: `context` pinned query, commit, current answer, K2 review aur K3 diagnosis hai. `max_recovery_attempts` har obligation ka shared K4 attempt ceiling hai. `max_total_attempts` poore loop ke liye hard cap hai. `max_proposals` har selected proposal ko count karta hai, including a retry that K5.3 rejects before calling a provider; isse zero-cost rejection loop nahi ban sakta. Provider arguments existing K4 seams hain; action target aur verification caller se alag nahi banaye jaate.

| K5.4 code region | Hinglish walkthrough |
| --- | --- |
| `select_recovery_proposals()` validation | Budget aur retrieval hit limit strict integer checks se validate hote hain; `True` integer ki tarah accept nahi hota. K3 projection pehle full diagnosis/review handoff validate karta hai. |
| Finding-to-plan mapping | `GuardGap`/`CitationGap` exact read ko, `OccurrenceGap`/`OpenBinding` graph-follow ko, `MissingRuntime` known run identity ke saath runtime lookup ko enable karte hain. Search wahi K4 target hai jo current obligation ke liye plan ho sakta hai. |
| Proposal ordering | `(priority, inventory_order, plan.target)` stable key hai. Dict/set lookup target duplicates ko detect karta hai; K5.2 validated executed-history check karta hai. Retrieval score ya answer assertion kisi target ko select/verify karne ka shortcut nahi hai. |
| Loop preflight | Har round mein K3 projection aur current status rechecked hote hain. Empty inventory aur sab-satisfied inventory zero action mein `SATISFIED` par rukte hain. All-terminal results mein verified `UNAVAILABLE` ho toh alag stop hota hai; existing producer contract filhaal aisi authority nahi deta. |
| Bounded dispatch | Per-obligation budget, global attempt cap aur proposal cap alag checks hain. Chosen target is invocation ke liye block hota hai, taaki rejected authorization same queue head ko baar-baar na chalaaye; next distinct eligible plan ko mauka milta hai. |
| K5.3 handoff | Existing `execute_recovery_step()` ek hi K4 action chalata hai. Sirf returned, consecutive `RecoveryAttempt` `attempts_executed` aur budget consume karta hai. Provider failure bhi actual call ke baad attempt record karti hai. Rejected scope, planning aur duplicate skip attempt nahi hain. |
| Accepted context | K5.3 K2 ko candidate evidence/graph par dobara chalata hai. Naya support bina doosri obligation ko regress kiye verify ho tab candidate context accept hota hai. Regression mein original answer/graph accepted rehte hain; returned history actual attempt append karti hai. |
| Stop result | `SATISFIED`, justified `UNAVAILABLE`, `BUDGET_EXHAUSTED`, `NO_ELIGIBLE_ACTION`, `PROPOSAL_LIMIT`, aur `ATTEMPT_LIMIT` alag hain. Runtime source-only fact MISSING rehta hai; current code `last job` se identity nahi ghadta. |

Python concepts: `dataclass(frozen=True)` proposal/result records ko immutable banata hai; `StrEnum` stop reasons ko typed names aur stable string values deta hai; `set` per-run target lookup ko average O(1) rakhta hai; tuple sorting deterministic output deta hai; `zip(..., strict=True)` inventory aur projection mismatch ko chupne nahi deta; keyword-only caps ko call sites par explicit karte hain. Loop mein progress ka matlab sirf K2-verified support ya satisfaction hai, candidate count nahi.

#### Algorithm and complexity

Let O be obligation count, P candidates in a proposal queue, T executed or considered selected proposals (bounded by `min(max_total_attempts, max_proposals)`), V the cost of K3/review snapshot validation, and K the sum of K4 planner costs for currently unresolved obligations. Each round reprojects the current report, rebuilds proposals from structured facts, filters already tried targets, then executes at most one selected action. Stable sort is O(P log P); target membership is average O(1). Actual total is O(T × (V + K + P log P)) plus provider and K2 re-verification costs. Since K4 plans validate pinned handoffs, V/K must not be silently treated as constant. Extra loop state is O(P + T + history); K4/provider evidence and graph snapshots are additional copied structures. The two independent caps guarantee termination even when an action is rejected without executing.

#### Errors found and regression fixes

Focused tests first caught two test expectation errors. The billing fixture has a separate omitted runtime obligation, so after the guard is supported the correct stop is `NO_ELIGIBLE_ACTION`, with runtime still unresolved. Also, after READ_SOURCE has already executed, a distinct SEARCH_CHUNKS target is valid; expecting zero further attempts would have hidden legitimate broader recovery. Tests now assert both facts and verify original answer version lineage. A retry authorization rejected for unchanged evidence used to remain the highest-ranked candidate every round; K5.4 now blocks each selected target for the rest of that invocation, then advances to another eligible action. A wrong test assumption treated graph target uncertainty as occurrence ambiguity: the K4 planner can follow a uniquely established call occurrence even when its target remains unresolved; the test now uses duplicate/ambiguous edges to prove no occurrence is selected arbitrarily. A malformed K4 return lacking exactly one consecutive attempt now has a regression test for the existing rejection boundary. Empty valid obligation inventory is constructed through real `review_answer()` and `diagnose_review()` and stops without consuming budget.

The remaining uncovered `correction.py` paths were reviewed. The READ branch can safely fall through if no exact source target exists. CHECK_RUN_RECORD proposal creation needs an independently supplied run identity, which current inputs do not establish. Duplicate proposal identity is a defensive guard; the current selector emits at most one plan per action and obligation. The receipt-less regression fallback cannot occur under the K5.3 contract: a regression decision is returned only after execution and carries the attempt receipt. These paths remain defensive or integration-gated; no coverage exclusions or fabricated runtime inputs were added. Unavailable classification remains intentionally unsupported because there is no authoritative producer contract. Other EERE gaps are the pre-existing diagnostic/guard/recovery/verifier defensive edges shown in the coverage report.

#### Final offline verification

All runs used Python 3.11.9, the existing environment, `UV_NO_SYNC=1`, `UV_OFFLINE=1`, `UV_NO_ENV_FILE=1`, `UV_PYTHON_DOWNLOADS=never`; no dependency sync/install was used. The full repository run is the authoritative non-overlapping total; focused runs below overlap it.

| Run | Result |
| --- | ---: |
| Focused K5 correction tests | 82 passed |
| K1–K5 targeted EERE regression modules (K2 guards/symbols, K3 diagnosis, K4 actions, K5 correction) | 553 passed |
| All EERE tests | 697 passed |
| Shared integration tests | 19 passed |
| Full repository with EERE statement/branch coverage | 1,035 passed |

All final test counts: 0 failed, 0 skipped, 0 xfailed, 0 deselected. EERE total: 2,288/2,297 statements (99.61%) and 864/876 branches (98.63%). `correction.py`: 482/486 statements (99.18%) and 188/192 branches (97.92%). Per-module EERE statement/branch coverage: diagnosis 100%/99.59%; diagnostic_types 100%/100%; guards 98.94%/97.37%; obligations 100%/100%; recovery 99.31%/96.77%; review 100%/100%; verification 100%/99.07%. The four remaining partial correction branches and their significance are described above. `ruff check src tests` passed; `ruff format --check src tests` passed for all 47 files. `git diff --check` passed; Git emitted only its existing LF-to-CRLF working-copy notice for the development log. Final branch remained `feature/eere-evaluation`, HEAD remained f8bc1ed0fddccd95e817d7e22ef9ce8248ada9fd, the index was empty, and local/remote-tracking divergence was 0/0. The exact working-tree files are this log, `src/eere/correction.py`, and `tests/eere/test_correction.py`.

Historical S1–S3 R6 integration remains pending approved PR #2 synchronization. K1 Unicode question grammar, independently authoritative runtime evidence, Dinesh's production retrieval and revised-answer callback, and Subrat's production graph occurrence conventions remain limitations. No K6 implementation was started.

#### K5.4 interview questions

- **K5 loop ko terminate kaise karte hain?** Har provider execution global cap aur per-obligation budget consume karta hai; selected proposal cap rejected/zero-cost repeats ko limit karta hai; tried target same invocation mein dobara queue head nahi banta.
- **Proposal aur attempt mein antar kya hai?** Proposal plan hai; attempt tab banta hai jab K4 provider action vastav mein execute karta hai. Preflight rejection proposal limit mein gin sakti hai, attempt budget mein nahi.
- **Kya top retrieval score SATISFIED kar sakta hai?** Nahi. K2 verifier actual source, graph aur assertion recheck karta hai.
- **Ek obligation satisfy ho aur runtime unknown rahe toh?** Satisfied source obligation preserved hota hai; runtime MISSING/omitted rehta hai aur loop unsupported identity/provider ke bina no eligible action par rukta hai.
- **Rejected retry ke baad loop kyun aage badhta hai?** Is invocation ke target block set mein woh target add hota hai; deterministic queue ka agla distinct action eligible ho sakta hai.
- **Kya UNAVAILABLE ab produce hota hai?** Nahi. Stop enum future valid authoritative status ko represent karta hai; existing producer contract caller labels se authority prove nahi karta, isliye present runtime/source uncertainty MISSING hi hai.

### K5.4 final integrity audit — no obligations, terminal status, retry re-evaluation

Final review ne do semantic boundaries expose ki. Pehle empty tuple ko vacuously “all satisfied” samjha ja raha tha. Ab `NO_OBLIGATIONS` alag stop reason hai: iska matlab obligation generator/review ne kuch recognize nahi kiya; isse user ka sawaal ya answer verified nahi hota. Dusra, ek permanent blocked-target set context badalne ke baad bhi explicit retry ko rok sakta tha. Ab executed target invocation bhar blocked rehta hai, lekin rejected preflight target sirf usi K5.3 action-specific evidence key ke liye suppress hota hai. Changed cited evidence ya graph edge par proposal dobara K5.3 retry authorization ke saamne jaata hai. Sirf naya answer ID evidence key nahi badalta.

`_terminal_stop()` empty, all-satisfied, all-terminal-with-unavailability, mixed satisfied/unavailable, aur still-open states ko alag karta hai. Agar sab terminal hon aur ek bhi obligation `UNAVAILABLE` ho, loop `UNAVAILABLE` report karta hai; `SATISFIED` nahi. Tests terminal mapper ko status records se check karte hain, lekin koi fake runtime producer/fact nahi banate. Current K3/producer contract authoritative `UNAVAILABLE` produce nahi kar sakta; yeh behavior future valid authoritative projection ke liye hai. `RunRecordPlan` proposal test mein caller ka exact scoped target sirf lookup plan karta hai, availability ya authentication establish nahi karta.

Coverage audit ne `seen` set wala duplicate-proposal branch redundant prove kiya: ek obligation ke candidate list mein har K4 action ka adhiktam ek planner result hota hai aur action enum identity mein included hai. Woh branch hata di. Ab correction.py ka ek partial branch hi unhit hai: line 652 fall-through jab GuardGap/CitationGap ho lekin K4 exact READ_SOURCE target plan na kar sake. Yeh safe no-plan fallthrough hai; existing K4 unlinked, ambiguous aur malformed-target tests no-read behavior protect karte hain. Naya selector test no-read aur no-follow cases check karta hai, lekin current fixtures us exact conjunction ko nahi banate jahan typed citation/guard gap bhi ho aur planner usi row ke liye location reject kare. Aisa valid review fixture mila toh meaningful coverage test add hoga; abhi branch ko force karne ke liye malformed handoff use nahi kiya. Correction.py ke sabhi statements covered hain.

### Updated K5 integrity verification

Integrity pass ne empty inventory ko `NO_OBLIGATIONS` kiya, mixed satisfied/unavailable terminal result ko `UNAVAILABLE` hi rakha, aur permanent context blocking ko rejected-evidence-key blocking se badla. Tests fresh answer ID par same key aur revised cited evidence par changed key verify karte hain; K5.3 ke existing authorization tests ab bhi final retry permission decide karte hain. Duplicate per-action plan suppression hataya gaya kyunki planner list mein per action/obligation sirf ek target aa sakta hai. Existing Python 3.11.9 interpreter aur offline environment use hua; dependency installation/synchronization nahi hua. Final current-tree results (overlap expected):

| Run | Passed |
| --- | ---: |
| Focused K5 correction tests | 85 |
| Targeted K1–K5 EERE regression modules | 556 |
| All EERE tests | 700 |
| Shared integration tests | 19 |
| Full repository with EERE statement/branch coverage | 1,038 |

All reported zero failed, skipped, xfailed and deselected tests. EERE coverage: 2,306/2,311 statements (99.78%) and 869/878 branches (98.97%). correction.py: 500/500 statements and 193/194 branches (99.48%). Remaining per-module coverage: diagnosis 100%/99.59%; diagnostic_types 100%/100%; guards 98.94%/97.37%; obligations 100%/100%; recovery 99.31%/96.77%; review 100%/100%; verification 100%/99.07% (statements/branches). Only correction.py branch 652->654 remains partial; it is the exact-target planner fallthrough described above. The other module gaps remain defensive edges in their existing coverage report.

Git divergence audit was read-only: local HEAD and live `origin/feature/eere-evaluation` both equal f8bc1ed0fddccd95e817d7e22ef9ce8248ada9fd; current upstream counts are 0 ahead and 0 behind. The earlier four-ahead observation compared local HEAD with a stale tracking ref at c9e5561. The local reflog records `origin/feature/eere-evaluation` updating “by push” to f8bc1ed on 2026-12-11 10:19 +0530, which explains why the current count is zero. No remote update was issued during this audit.

The current branch and working-tree checkpoint remain uncommitted: only this development log, `src/eere/correction.py`, and `tests/eere/test_correction.py` are changed; index is empty. K5.4 is ready for explicit local commit approval. No K6 work was started.

## Historical R6 integration — synchronized S1→S2→S3→K2 regression

Added `tests/eere/test_historical_r6_integration.py` after the approved PR #2 synchronization. The test creates a temporary Git repository, commits revision A with a decorated `Kelvin` definition and mixed CRLF/CR/LF endings, commits changed revision B, and then changes the working tree again without committing. It invokes the real S1 `ingest_snapshot`, S2 `parse_snapshot`, S3 `extract_snapshot_symbols`, and K2 `verify_proposition` APIs. It never imports or executes the analyzed source.

S1 is asked for commit A after the repository has advanced to B and the worktree is dirty. The test checks that A's `SourceFile`, source text, and evidence identity remain bound to A; B has a different file ID and content. S2 retains the original source spelling and the AST's Python-normalized name `Kelvin`. S3 derives the `Kelvin` symbol from that same unmodified AST. `extract_source_evidence` returns the exact original definition span including its CRLF and trailing CR. K2 verifies the normalized claim against that historical source and the S3 symbol. A wrong-revision citation handoff is rejected, an incorrect asserted name yields `MISMATCH`, and source evidence cannot satisfy the runtime obligation.

The historical test runs a byte-for-byte copy of the existing AST worker from a temporary worker directory. This keeps Windows cache initialization outside the checkout while exercising the same S2 worker code. The test explicitly observes the five cache database filenames under that disposable directory. It does not read their contents. This isolation does not fix the production worker's restricted environment or `src/parsing` working directory.

### Hinglish walkthrough

`_git()` runs only Git metadata and commit commands in the temporary repository; it does not run `thermal.py`. `_handoff()` gives one pinned commit to S1, passes the returned file/text maps unchanged into S2, and passes the original S2 result into S3. It selects the observed `FunctionDef` by its structural `kind`, asks S2 for the exact source span, and creates the K2 citation from that span. The file ID includes the commit, so A and B cannot accidentally share citation identity. The test then builds only the minimal defines relationship from the S3 symbol and gives it to K2. K2 decides support from the historical source plus graph relation; the AST's normalized name alone is not treated as evidence.

The `tree.body[0].name == "Kelvin"` assertion checks Python's NFKC identifier normalization. The source-string assertion still contains `Kelvin`, and the span assertion retains the original line ending bytes as decoded text. `verify_proposition()` returns `SUPPORTED` with the exact historical evidence ID. The wrong-revision check exercises the source contract's snapshot validation. The wrong-name case asserts a mismatch rather than weakening K2. Finally, `validate_recovery_result()` accepts runtime `MISSING` and rejects runtime `SATISFIED` backed by this static source citation.

### Errors, fixes, and verification

The first test run exposed harness mistakes, not product defects: the ingestion API requires `allowed_root` to identify the repository itself; S2 names the node field `kind`; and a cross-revision evidence failure reports “different repository snapshot.” The test was corrected to those actual contracts. A later focused run using the unisolated production worker recreated the exact five-file `%SystemDrive%` cache path in the repository. We verified the path, file inventory, absent reparse points, untracked state, and exclusive access, then removed only those files and empty directories. The final historical test now redirects the worker script's working directory to a pytest temporary directory and asserts the cache there.

Final offline verification used the existing Python 3.11.9 environment with `UV_NO_SYNC=1`, `UV_OFFLINE=1`, `UV_NO_ENV_FILE=1`, and `UV_PYTHON_DOWNLOADS=never`; no dependencies were installed or synchronized.

| Check | Actual result |
| --- | ---: |
| Focused historical R6 integration test | 1 passed |
| Full repository suite with EERE statement/branch coverage | 1,396 passed; 0 failed, skipped, xfailed, or deselected |
| EERE statement coverage | 2,306/2,311 (99.78%) |
| EERE branch coverage | 869/878 (98.97%, as reported by the existing baseline convention) |
| Ruff lint | Passed |
| Ruff formatting | 55 source/test files passed |
| Git whitespace check | Passed |

The coverage command warned that `src.evaluation` was never imported; there is no exercised evaluation module in this full test run. EERE coverage was measured and reported for `src.eere`. The full test run also recreated the known cache directory under the production `src/parsing` worker directory. After verifying the same exact five generated files, no reparse points, no tracked files, and exclusive access, those files and their empty directories were removed. The new regression itself confines the worker to pytest's temporary tree. This is not a production correction: Subrat's AST worker environment/working-directory issue remains open and requires his change before the parser side effect can be considered resolved.

### R6 test interview checks

- **How does the test prove historical provenance?** It ingests A after B and a dirty worktree exist, then checks A's commit-bearing file ID and exact source map against A's citation.
- **Why keep the original AST and source map paired?** S2's AST is derived from the S1 bytes; names may be normalized and structural summaries do not authenticate substituted source.
- **Does a static definition prove the function ran?** No. The shared recovery validator leaves the runtime obligation `MISSING` and rejects `SATISFIED` from static citation evidence.
- **Why does the test copy the worker script?** Its current child environment creates a cache below its working directory. A temporary cwd contains that side effect while exercising the unchanged worker implementation; the production issue remains documented separately.

## S2-HF1.5D historical R6 verification on the prepared merge

The approved Windows worker fix `9d259d7979993be152954ee95cb04b408343d478` is in the prepared merge parent `2729411c44089101c25caad59f681b2d9d4f779a`. The EERE merge is still pending approval. Both original R6-related files matched their verified external backup hashes before adaptation.

The historical test now calls the real S2 worker through `parse_snapshot()` and checks that the repository-local `src/parsing/%SystemDrive%` tree is absent. The copied script, worker path override, and five-file cache expectation belonged to the previous worker. A aur B ke pinned commits aur dirty worktree alag checks hi rahe. S2 ka normalized `Kelvin` aur original citation ka `Kelvin` dono verify hue. Exact mixed newline citation, unchanged S2 AST, wrong revision rejection, identifier mismatch, and rejection of static evidence as proof of runtime execution all passed.

| Offline check on Windows with Python 3.11.9 | Passed | Exit |
| --- | ---: | ---: |
| Historical R6 | 1 | 0 |
| AST parser | 123 | 0 |
| Shared integration | 19 | 0 |
| Full suite with EERE coverage | 1,412 | 0 |
| EERE suite with exact coverage totals | 701 | 0 |

EERE covered 2,306/2,311 statements (99.78%) and 869/878 branches (98.97%). The full run completed successfully, but Windows PowerShell could not decode its coverage JSON. The EERE-only run reported the exact totals through Python's JSON reader. Ruff lint, formatting (55 files), and staged and working-tree whitespace checks passed. No repository cache appeared. All six pre-existing temporary worker directories remained, and no new directories were left over. The three staged incoming paths retained their original blob IDs. The R6 test and this log remain outside the index.

## K6.1 — Independent evaluation protocol foundation

Started at `f17b92164ffce7818185b9efb9157bce31c1ebb0` on `feature/eere-evaluation`. The R6 commit was present and the index and working tree were clean. Added only the local evaluation module, its focused tests, and this entry. K6.1 constructs and validates the audit populations. CSR and ORR calculations and shared `EvaluationResult` construction belong to K6.2 and K6.3.

### Code walkthrough in Hinglish

| Lines in `src/evaluation/metrics.py` | Kaam |
| --- | --- |
| 18–32 | Field aliases blank text aur invalid SHA-256 shape reject karte hain. `_digest()` domain tag aur payload ko JSON array mein rakhta hai. Object keys sort hote hain. Claim aur citation lists ka order same rehta hai. JSON string boundaries ki wajah se `["ab","c"]` aur `["a","bc"]` collide nahi karte as concatenated strings. Unicode escapes exact spelling preserve karte hain. `answer_fingerprint()` pehle answer revalidate karke answer ID, query ID, ordered claim text aur citation IDs hash karta hai. |
| 35–74 | `_Record` strict, frozen records banata hai. `ReviewManifest` pinned revision, exact query text, answer fingerprint, reviewer reference, aur required obligations ka snapshot hai. `binding` manifest UUID, complete manifest digest, protocol name/version aur label set ID/version copy karta hai. Ek field change hui toh old label stale hai, even if UUID stays the same. |
| 77–102 | Claim aur obligation verdict enums alag hain. Har assessment apna exact binding, item key, verdict aur nonblank rationale carry karta hai. Claim index zero-based hai. Obligation apne UUID se identify hoti hai. |
| 105–135 | Report cited aur uncited claim indices alag rakhta hai. `obligation_ids` mein `None` ka matlab inventory unknown hai aur `()` confirmed empty hai. Unreviewed properties eligible IDs se reviewed IDs subtract karti hain while preserving original order. Omitted obligation apni assessment aur original UUID ke saath visible rehti hai. |
| 138–181 | `evaluate_answer()` query, answer aur manifest ko revalidate karta hai. Pehle query identity, text aur snapshot match karta hai, phir answer ID aur digest. Independent obligations duplicate UUIDs par reject hoti hain. Anchored file metadata dobara validate hota hai. Existing `trace_claim_provenance()` pinned anchor aur citation spans check karta hai and provides traces. |
| 183–199 | Traces ko cited aur uncited indices mein divide karte hain. Set membership se eligibility check hoti hai. Har submitted claim ka manifest binding validate hota hai. Unknown, uncited, duplicate aur stale claim assessment reject hoti hai. |
| 201–224 | Unknown inventory par obligation labels accept nahi hote. Known inventory mein har assessment exact binding aur obligation UUID match karta hai. Duplicate check assignment se pehle hoti hai, taaki dict purana review overwrite na kare. Runtime `SATISFIED` ke liye approved runtime evidence handoff chahiye, jo abhi is interface mein available nahi hai. |
| 226–235 | Dictionaries se assessments canonical claim/manifest order mein return hote hain. Missing eligible rows unreviewed rehti hain. Report koi pass count, denominator ya rate emit nahi karta. |

Billing mein ek claim ke paas line 4 aur lines 2–4 dono citations ho sakti hain, lekin cited population mein claim index ek baar aata hai. Agar do cited claims mein sirf easy claim assess hua, report doosra index unreviewed dikhata hai. Independent reviewer runtime obligation omit hone par `OMITTED` label rakh sakta hai, even if answer has no corresponding claim. K1–K5 ke generated obligations, recovery verdicts aur stop reasons evaluator inputs hi nahi hain. Structural provenance validate hoti hai, independent verdict overwrite nahi hota.

Manifest aur answer digests content consistency checks hain. Caller trusted, pinned source maps aur independent reviewer labels supply karta hai. Digest reviewer ki identity authenticate nahi karta aur same-length substituted source independently authenticate nahi hota. `UNAVAILABLE` review label ke liye protocol-level reviewer justification chahiye. Runtime execution ko static citation se establish nahi karte. No shared schema or K1–K5 change was needed.

Let C be claims, O obligations, A supplied assessments, and B serialized manifest/answer bytes. Population construction and label indexing take expected O(C + O + A) time and O(C + O + A) working space outside provenance validation. Canonical JSON and hashing add O(B) byte work and space, with sorting over fixed-shape object keys. The reused provenance helper also reads cited source spans. Its cost depends on source text length, not solely the number of citations.

### Interview questions

- **Why store both a manifest ID and a digest?** ID review ko identify karta hai. Digest unchanged ID ke under modified query, population, reviewer reference, ya answer version detect karta hai.
- **How is omitted different from unreviewed?** `OMITTED` independent reviewer ka final verdict hai. Unreviewed item ke paas final verdict abhi nahi hai.
- **Why is an uncited claim still visible?** Eligibility aur audit alag hain. It remains visible for coverage review, even though CSR eligibility requires a citation.
- **Can a K5 result make an evaluation item pass?** Nahi. Review assessment comes from the independent label set. Scoring will use it only after validating the full eligible population.

### Errors and offline verification

The first Ruff check flagged an unnecessary `dict()` call in the fixture. It now uses a dictionary literal. The initial focused run passed 37 tests and showed a Pydantic serializer warning for an intentionally forged verdict. The boundary now dumps with serializer warnings disabled and still rejects that verdict through strict Pydantic validation. Two more tests cover a missing anchor file and forged metadata for an uncited anchor.

All final runs used the existing Windows Python 3.11.9 environment with no dependency synchronization. The full suite includes the focused suites.

| Check | Result | Exit |
| --- | ---: | ---: |
| K6.1 focused | 39 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full regression with branch coverage | 1,451 passed | 0 |
| Evaluation statements / branches | 134/134 and 34/34 | 0 |
| EERE statements / branches | 2,306/2,311 and 869/878 | 0 |
| Ruff lint, formatting, whitespace | Passed | 0 |

No repository-local Windows cache appeared. The worker directory inventory did not change. The index was empty, with only the approved three paths changed in the working tree.

## K6.2 — Citation Support Rate

Started at `f17b92164ffce7818185b9efb9157bce31c1ebb0` with the three approved K6.1 files still outside the index. K6.2 adds claim scoring to the same evaluation module and preserves the 39 existing protocol tests. The shared evaluation schema is unchanged.

### Hinglish code walkthrough

| Code location | Kaam |
| --- | --- |
| `metrics.py:78` | `ClaimVerdict.PARTIAL` ek final reviewer verdict hai. Claim ke kuch material assertions supported hain, par full claim pass nahi hua. |
| `metrics.py:140` | `CitationSupportEvaluation` shared result aur local audit ko saath return karta hai. Consumer ko counts ke saath exact manifest, label versions, assessed claims, uncited claims aur unreviewed indices milte hain. |
| `metrics.py:244` | `evaluate_citation_support()` pinned query, answer, manifest, source maps aur labels leta hai. Caller-supplied denominator ya prebuilt audit input nahi hai. |
| `metrics.py:255` | K6.1 `evaluate_answer()` identity aur citations validate karke eligible cited indices banata hai. Duplicate, stale, foreign aur uncited claim labels wahi reject hote hain. |
| `metrics.py:265` | Shared protocol string JSON mein `[name, version]` store karti hai. Brackets aur escaping field boundaries clear rakhte hain, even if a name contains punctuation. Label-set identity audit mein rehti hai. |
| `metrics.py:269` | Counts ki starting value `None` hai. Agar koi eligible claim unreviewed hai, counts absent rehte hain aur reason explain karta hai ki review incomplete hai. Obligation inventory unknown ho ya obligations unreviewed hon, CSR completion sirf claim review check karti hai. |
| `metrics.py:274` | Complete review mein denominator eligible claim indices ki length hai. Sirf exact `SUPPORTED` verdict ek pass count karta hai. `UNSUPPORTED`, `PARTIAL` aur `AMBIGUOUS` zero credit dete hain. Empty population ke liye `0/0` and a reason store hote hain. |
| `metrics.py:281` | Shared `EvaluationResult` count pair aur reason validate karta hai. Uski derived `rate` property measured zero ke liye `0.0` aur empty/incomplete cases ke liye `None` deti hai. |

Billing draft mein line 4 sirf call dikhati hai, so reviewer ka `UNSUPPORTED` label `0/1` deta hai. Revised answer lines 2–4 se dono guards cover karta hai and independent `SUPPORTED` label `1/1` deta hai. Do alag source spans together ek claim support kar sakte hain. Claim denominator mein ek baar hi count hota hai. Uncited runtime uncertainty visible rehti hai, and this score makes no claim about runtime execution. Semantic labels reviewer input hain. Scorer source provenance validate karta hai, lekin reviewer ke verdict ko K1–K5 outcome se replace nahi karta.

Let C be the number of cited claims and A the number of submitted claim assessments. After K6.1 validation, completeness builds an assessed-index set and walks the cited indices. The CSR pass takes O(C + A) expected time and O(A + C) auxiliary space in the worst case, including the tuple of missing indices. Complete reviews count supported labels in one more linear walk. K6.1 hashing and source-span validation costs apply separately.

### Interview questions

- **Ek claim, do independent citations. Denominator kitna?** Ek. Reviewer dono spans jointly check karta hai.
- **Partial aur unreviewed mein farq?** Partial final adverse verdict hai, so complete review mein zero credit. Unreviewed case mein score publish nahi hota.
- **Kya 100% CSR sab obligations resolved prove karta hai?** Nahi. CSR measured cited claims ki support batata hai. Uncited claims aur obligation inventory audit mein visible hain.
- **Claim order badalne par same labels kyun reject hote hain?** Claim indices ordered answer se tied hain. Answer fingerprint aur manifest binding stale labels detect karte hain.

### Offline verification

All final runs used the existing Windows Python 3.11.9 environment. Fourteen CSR cases cover the billing draft and revision, collective citation support, adverse verdicts, missing reviews, empty populations, unknown and unfinished obligation reviews, rejected label bindings, deterministic ordering, and serialization. Ruff corrected import order and formatting before verification.

| Check | Result | Exit |
| --- | ---: | ---: |
| Evaluation focused, including all 39 K6.1 cases | 53 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full regression with branch coverage | 1,465 passed | 0 |
| Evaluation statements / branches | 151/151 and 38/38 | 0 |
| EERE statements / branches | 2,306/2,311 and 869/878 | 0 |
| Ruff lint, formatting, and whitespace | Passed | 0 |

These runs overlap. The repository-local worker cache remained absent and the six pre-existing worker directories were unchanged. The index remained empty. K6.3 obligation resolution scoring is a separate milestone.

## K6.3 — Obligation Resolution Rate

Started at `f17b92164ffce7818185b9efb9157bce31c1ebb0` with the approved K6.1–K6.2 changes outside the index. ORR uses the independent inventory in the manifest and the reviewer's final obligation labels. K1's generated obligations, K3 projections, and K5 recovery outcomes do not enter the score. The shared schemas and dependencies remain unchanged.

### Hinglish code walkthrough

| Code location | Kaam |
| --- | --- |
| `metrics.py:85` | `ObligationVerdict.PARTIAL` ek final verdict hai. Requirement ka kuch part resolve hua hai, toh obligation denominator mein rehti hai aur pass credit zero hai. |
| `metrics.py:101` | `UnavailabilityJustification` reviewer se nonblank protocol rule aur independent evidence reference leta hai. General rationale like “search mein kuch nahi mila” se unavailable assessment score nahi hota. Fields reviewer ki supplied justification ko record karte hain. Referenced material ko authenticate karna review protocol ki responsibility hai. The optional field preserves existing audit-only K6.1 labels. |
| `metrics.py:154` | `ObligationResolutionEvaluation` shared result aur canonical local audit saath rakhta hai. Protocol name aur version CSR ke same JSON encoding mein jaate hain. |
| `metrics.py:310` | ORR entry point original query, answer, manifest, source maps aur obligation assessments leta hai. Caller se denominator ya precomputed audit nahi leta. |
| `metrics.py:321` | K6.1 `evaluate_answer()` answer fingerprint, pinned revision, evidence provenance, label bindings, duplicate checks aur runtime boundary validate karta hai. CSR labels ki completion ORR ka gate nahi hai. |
| `metrics.py:330` | `UNAVAILABLE` ke liye justification presence check hoti hai before metric projection, even when some other obligations are unreviewed. Failed retrieval se koi status infer nahi hota. |
| `metrics.py:337` | Inventory `None` hai toh counts absent aur reason unknown hai. Known inventory mein koi review missing hai toh counts absent aur reason incomplete hai. Confirmed empty inventory `0/0` aur reason deti hai. |
| `metrics.py:344` | Complete review ka denominator manifest ke obligation IDs ki count hai. Sirf `SATISFIED` numerator badhata hai. All-adverse complete review measured zero produce karti hai. |
| `metrics.py:353` | `EvaluationResult` pair aur reason validate karta hai. Canonical audit manifest order mein all assessed obligations preserve karti hai, including omitted and partial items. |

Billing draft mein line 4 akeli guards establish nahi karti aur runtime obligation omitted hai, so independent review gives `0/2`. Revised evidence lines 2–4 guards support karti hai, lekin last job runtime unverified hai, so `1/2`. Dono answer versions same obligation IDs rakhte hain. Each gets its own binding and labels. Evidence retrieval unsuccessful hona `MISSING` reh sakta hai. `UNAVAILABLE` needs an independent, protocol-grounded determination. Static code cannot establish actual runtime satisfaction, and the K6.1 handoff still rejects that verdict.

Let O be the number of manifest obligations and A the submitted obligation assessments. After K6.1 revalidation, ORR checks unavailability in one assessment pass, checks completeness with an ID set, and counts satisfied verdicts in one more pass. This takes O(O + A) expected time and O(O + A) auxiliary space in the worst case. K6.1 hashing, claim-population construction, and source-span validation costs apply separately.

### Interview questions

- **K1 ne obligation miss ki. ORR denominator se remove hogi?** Nahi. Denominator independent inventory se aata hai. Reviewer us item ko omitted assess kar sakta hai.
- **Unknown aur confirmed empty mein kya farq hai?** Unknown means required population establish nahi hui, so counts absent. Confirmed empty means review found zero required items, so counts `0/0`. Dono ka rate `None` hai.
- **Ek obligation satisfied aur do unreviewed. ORR one-third hai?** Nahi. Review complete hone tak ORR unmeasured hai.
- **Search failed. Unavailable kab use karein?** Jab independent reviewer protocol rule aur supporting evidence reference provide kare. Failed search alone gives no such determination.
- **CSR incomplete, ORR complete. Kya ORR report ho sakti hai?** Haan. Eligibility aur completion rules alag hain. Citation provenance validation still applies.

### Offline verification

Twenty new ORR cases cover the billing drafts, CSR independence, all adverse verdicts, incomplete and unknown reviews, empty inventory, runtime restrictions, failed-retrieval rationale, missing or malformed unavailability justification, rejected bindings, manifest order, and round-trip serialization. One initial test patch missed the Ruff-formatted context and applied no changes. It was reapplied against the actual file. The first focused test run after implementation passed.

| Check on existing Windows Python 3.11.9 | Result | Exit |
| --- | ---: | ---: |
| Evaluation focused, including the 53 existing cases | 73 passed | 0 |
| Existing EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full regression with branch coverage | 1,485 passed | 0 |
| Evaluation statements / branches | 177/177 and 48/48 | 0 |
| EERE statements / branches | 2,306/2,311 and 869/878 | 0 |
| Ruff lint, formatting, and whitespace | Passed | 0 |

These runs overlap. No repository-local Windows cache appeared, and the worker directory inventory was unchanged. Only the three approved evaluation and log paths changed. The index stayed empty.

## K6.4 — Reproducible aggregation and matched populations

Started from `f17b92164ffce7818185b9efb9157bce31c1ebb0` with the K6.1–K6.3 files outside the index. A batch selects one metric. CSR units are cited claims and ORR units are required obligations. Each case score is recomputed through the existing scorer from its pinned inputs and independent labels. The shared `EvaluationResult` remains a per-answer record.

### Hinglish code walkthrough

| Code location | Kaam |
| --- | --- |
| `metrics.py:160` | `ExpectedCase` stable case ID ko exact `ReviewManifest` se bind karta hai. Is manifest mein query ID aur text, repository commit, answer ID/fingerprint, protocol, label versions aur independent obligations already locked hain. |
| `metrics.py:165` | `AggregationManifest` benchmark, system/run identity, one metric, review versions aur ordered expected cases record karta hai. Reviewer results se denominator ki case list generate nahi hoti. |
| `metrics.py:177` | `CaseSubmission` original query, answer, source maps aur labels leta hai. Count ya supplied score ka field nahi hai. `CaseEvaluation` mein recomputed score, audit aur source input digest store hota hai. |
| `metrics.py:198` | Aggregate mein measured, empty, missing aur unmeasured case IDs separately milte hain. Count pair aur rates incomplete batch mein absent hain. Aggregation fingerprint also travels with the report. |
| `metrics.py:430` | `_population()` batch ko revalidate karta hai, exact protocol/label-set pair check karta hai, aur expected cases ko dict mein index karta hai. Duplicate case IDs, answer IDs, pinned query IDs, and duplicate or foreign obligations reject hote hain. |
| `metrics.py:461` | `validate_matched_populations()` dono systems ke benchmark, metric, review versions, case IDs, exact queries, revisions aur obligations compare karta hai. Different answer IDs, fingerprints aur answer-bound reviews allowed hain. Unknown obligation inventory par matched-population claim reject hota hai. |
| `metrics.py:490` | `_score_case()` selected metric ke existing validated scorer ko route karta hai. Other metric ke submitted labels reject hote hain. Submitted source maps aur pinned metadata canonical JSON se hash hote hain. |
| `metrics.py:534` | `aggregate_evaluation()` unexpected, duplicate aur stale submissions reject karta hai. Before JSON serialization, it checks unchecked model-copy fields too, since otherwise serialization could drop a forged count. Manifest binding mismatch se shortened inventories reject hoti hain. |
| `metrics.py:554` | Scores manifest order mein recompute hote hain. Missing case alag record hota hai. Confirmed empty case zero counts carry karta hai, but undefined rate macro sum mein nahi aata. Measured zero ordinary measured case hai. |
| `metrics.py:577` | Missing ya unmeasured case hone par final aggregate counts/rates absent hain. Otherwise micro = exact `Fraction(sum(passed), sum(total))`; macro = exact sum of per-case fractions divided by measured case count. Float conversion sirf output par hota hai. Versioned digest canonical manifest aur scored audit se banta hai. |

Billing draft aur revision separate matched batches hain. Draft CSR `0/1` aur ORR `0/2` hai. Revised CSR `1/1` aur ORR `1/2` hai. Single measured case mein micro aur macro same hote hain. Do CSR cases `2/2` aur `0/1` ho toh micro `2/3` hai, macro `1/2`. In a benchmark comparison, CSR eligible claim counts can legitimately differ across systems. Report the uncited inventory and denominators with the rates. The complete registered case list and obligation inventories must still match.

Let E be expected cases, S submissions, A the total review records across cases, and B serialized input and audit bytes. Case indexing, matching, and aggregation visit O(E + S) case entries with average O(1) lookups. Review validation, source processing, and per-case comparisons add their own work over A and the source data. Hashing is linear in serialized bytes, after JSON key sorting. The wrapper retains O(E + S) case/index entries plus validated submissions, audits, and serialization buffers. Fraction operations are exact, and their integer cost can grow when many denominators have different prime factors.

The manifest must be independently registered. A digest detects a changed input relative to that commitment. It does not prove the original manifest was complete, authenticate reviewer judgments, or prove source maps originated at their declared revisions. System comparisons use the same independent ground truth, plus trusted snapshot inputs.

### Interview questions

- **Ek case `2/2`, doosra `0/1`. Micro aur macro kya hain?** Micro `2/3`, because each item has equal weight. Macro `(1 + 0)/2`, because each case has equal weight.
- **Why does `0/0` not add a macro zero?** Empty case ka rate undefined hai. `0/1` measured zero hai aur average mein include hota hai.
- **Kya same case ID enough hai for comparison?** Nahi. Query text, revision, independent obligation inventory aur review versions match karte hain. System answers aur their labels can differ.
- **Why recompute counts?** A plausible `1/1` could omit a failed required item. Locked manifest and validated labels define the actual population.
- **Missing and incomplete mein farq?** Missing case submit nahi hua. Incomplete case details aayi hain but its measure is undefined. Both block final batch rates and appear separately in the audit.

### Offline verification

Added 31 aggregation regression cases, including matched billing runs with different answer IDs, unequal CSR/ORR weights, empty and missing cases, unknown obligation inventories, shortened inventories, forged counts, stale and incompatible labels, cross-revision submissions, and deterministic replay. The initial focused run passed 102 cases. Before consolidated verification, the boundary was tightened to reject forged fields attached through an unchecked model copy and to reject comparing unknown obligation inventories. The final suite also covers a confirmed empty benchmark.

| Check with existing Windows Python 3.11.9 | Result | Exit |
| --- | ---: | ---: |
| Evaluation focused, including the 73 existing cases | 104 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full regression with branch coverage | 1,516 passed | 0 |
| Evaluation statements / branches | 301/301 and 92/92 | 0 |
| EERE statements / branches | 2,306/2,311 and 869/878 | 0 |
| Ruff lint, formatting, and whitespace | Passed | 0 |

These runs overlap. No repository cache appeared, and the worker directory inventory was unchanged. Only the three approved files changed, and the index remained empty.

## K6.5 — Evaluation reporting and K6 final audit

Started at `f17b92164ffce7818185b9efb9157bce31c1ebb0` with K6.1–K6.4 outside the index. The reporting API rebuilds CSR and ORR from original inputs through the existing K6.4 aggregator. Both JSON and plain text are views of a single report or comparison model.

### Hinglish code walkthrough

| Code location | Kaam |
| --- | --- |
| `metrics.py:600` | `MeasurementKind` synthetic fixture aur caller-declared executed benchmark ko clearly separate karta hai. `EvaluationRunInput` raw submissions leta hai. Shared result, count ya delta input field nahi hai. |
| `metrics.py:613` | Local run report mein format version, measurement kind, both aggregate audits, aur report fingerprint rehte hain. Comparison baseline/candidate reports ke saath metric aur case deltas retain karti hai. |
| `metrics.py:649` | `build_evaluation_report()` checks metric order, benchmark/system/run IDs, protocol and label-set versions, expected case IDs, aur har case ka exact review binding. Binding changed query, revision, answer, reviewer, ya obligation inventory detect karti hai. Dono metrics fir existing aggregation se rebuild hote hain. |
| `metrics.py:687` | Counts ko `Fraction` mein convert karke exact per-case aur aggregate rates nikale jaate hain. Percentage-point difference `100 × (candidate − baseline)` hai. Float conversion subtraction ke baad hoti hai. |
| `metrics.py:721` | Matched population check dono runs ke same case definitions verify karta hai. Agar rate undefined ho ya measured-case IDs differ karein, headline delta absent rehta hai. Case rows baseline manifest order mein align hoti hain. Missing case aur undefined case rate separate reasons dikhate hain. |
| `metrics.py:779` | JSON serializer keys sort karta hai aur undefined fields `null` rakhta hai. Replay validators original run inputs se fresh report banate hain, duplicate JSON keys reject karte hain, phir full canonical content compare karte hain. Forged fingerprint, count, rate, label version, revision, or delta match nahi karta. |
| `metrics.py:828` | Text renderer same model se counts, micro/macro rates, missing cases, uncited claims, unresolved obligations, and provenance print karta hai. Display par percentages aur percentage points round hote hain. |

Billing draft CSR `0/1`, ORR `0/2` hai. Revision CSR `1/1`, ORR `1/2` hai. Synthetic comparison shows **+100 pp CSR** aur **+50 pp ORR**. Missing runtime evidence ORR audit mein `MISSING` rehti hai. Reports safe arithmetic aur traceable labels dikhati hain. These fixture values are not benchmark performance.

Let C be expected cases, A be reported assessment/obligation entries, and B be the serialized report bytes. After scoring, comparison indexes submitted cases and traverses the matched inventories. It takes expected O(C + A) traversal work and O(C) comparison/index space, plus exact fraction arithmetic whose integer cost grows with varied denominators. Rendering takes O(C + A) traversal plus output, fingerprinting, and canonical serialization work, including key sorting. Replay reruns scoring and aggregation and needs O(B) space to hold and compare the parsed and rebuilt reports.

### Interview questions

- **50% se 75% ka change 25% hai?** Report `+25 pp` dikhati hai. It is the difference between two rates in percentage points.
- **Dono rates 100% hon toh headline delta hamesha zero hai?** Nahi. Agar measured cases differ karte hain, comparison headline withhold karti hai.
- **Signed delta JSON mein edit kar diya, kaise pata chalega?** Replay original inputs se exact delta rebuild karta hai. Edited value canonical comparison pass nahi karegi.
- **Can a report fingerprint certify an experiment actually ran?** Nahi. It supports reproducibility for supplied inputs. The execution classification is caller declared.

### Final audit scope, limitations, and K7 handoff

- K6.1 retains reviewed populations and independent labels. K6.2 and K6.3 keep CSR and ORR denominators separate. K6.4 aggregates exact fractions and exposes incomplete coverage. K6.5 projects and replays both metrics together.
- Reports preserve per-answer counts, manifest and label versions, pinned revisions, and source/aggregate/report fingerprints. Replay validates consistency with trusted inputs. It cannot authenticate independent reviewer decisions, prove source maps came from Git, or prove an experiment ran.
- Runtime support boundaries are unchanged. There is no inferred unavailability or runtime satisfaction from static citations. An undefined report delta stays absent. CSR counts and uncited claims should be reviewed when eligible claim populations differ.
- K7 can consume registered manifests, original case submissions, and replayable reports. A real K7 run must additionally capture system/model/retrieval settings, matched budgets, latency, retrieval and model call counts, fixture or benchmark designation, and failure reasons. K6 supplies no fabricated effectiveness or speed results. Retrieval relevance, context precision/recall, and a separate citation coverage rate remain outside the shared metric schema.
- Proposed commit message for separate approval: `feat(evaluation): add reproducible CSR and ORR reporting`.

### Final offline verification

The initial Ruff check caught a type error reported as `ValueError` and two ambiguous-looking adjacent string literals in the text renderer. The boundary now raises `TypeError`, and the string fragments are grouped explicitly. The first focused verification passed.

| Check with existing Windows Python 3.11.9 | Result | Exit |
| --- | ---: | ---: |
| Evaluation focused, including all 104 existing cases | 132 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full regression with branch coverage | 1,544 passed | 0 |
| Evaluation statements / branches | 458/458 and 144/144 | 0 |
| EERE statements / branches | 2,306/2,311 and 869/878 | 0 |
| Ruff lint, formatting, whitespace, and protected-path checks | Passed | 0 |

The runs overlap. The 28 new reporting cases cover synthetic billing replay, exact signed deltas, metadata/binding mismatches, unequal measured populations, incomplete and empty reviews, missing cases, before/after report serialization, forged counts/rates/deltas/provenance, and duplicate JSON keys. The original 104 evaluation tests and shared contracts passed. Final Git scope contains the evaluation module, its tests, and this log only. The index is empty and there are no shared-schema, EERE production, or dependency changes. The checkout had no Windows parser cache before or after verification, and all six pre-existing worker directories matched their initial metadata. No new worker directories remained.

## K7.1 — Benchmark dataset and experimental protocol foundation

Started from the approved K6 commit `4a9aa12a1707a673d2c7a31c0748f459542ddfa1` with a clean working tree and empty index. K7 stays in four phases: dataset and protocol, offline runner, integrated pilot, and controlled experiments with final audit. K7.1 supplies metadata, validation, fixtures, and a K6 bridge.

### Hinglish code walkthrough

| Code location | Kaam |
| --- | --- |
| `benchmark.py:30` | Canonical JSON mein sorted object keys aur explicit domain tag use hote hain. SHA-256 digest stable hai. Manifest ka declared case order meaningful hai, but reviewer label submissions same order mein aana zaroori nahi hai. |
| `benchmark.py:41` | Split aur question category enums allowed values fix karte hain. `BenchmarkCase` public case metadata aur pinned `UserQuery` carry karta hai. System prompt mein sirf query jati hai. Case ID, category, aur group bookkeeping ke liye hain. |
| `benchmark.py:72` | Public manifest benchmark/version, synthetic designation, protocol and label versions, aur cases rakhta hai. `BenchmarkLabels` alag reviewer record hai. Isme answer rubric, required obligations, accepted evidence alternatives, aur relevance judgments hote hain. |
| `benchmark.py:121` | Source-location check pinned revision, correct file ID, aur inclusive line bounds validate karta hai. Ek evidence group mein spans jointly required hain. Multiple groups alternative evidence routes describe karte hain. |
| `benchmark.py:132` | Reviewer labels case fingerprint se bind hote hain. Obligation IDs unique hone chahiye aur query ID match karni chahiye. Runtime expectation mein explicit uncertainty required hai. Static spans ya definitive runtime claims runtime proof ki tarah accept nahi hote. Declared relevance pool mein reviewed negative aur unjudged span distinct rehte hain. |
| `benchmark.py:196` | Batch validator file metadata revalidate karta hai, each question ka registered snapshot check karta hai, duplicate questions reject karta hai, aur group ko ek hi split mein lock karta hai. Reviewer labels canonical case order mein aate hain, then manifest and labels jointly form dataset fingerprint. |
| `benchmark.py:258` | K6 bridge independent obligations ko answer-specific `ReviewManifest` mein project karta hai. Answer fingerprint fresh hai aur reviewer reference dataset fingerprint carry karta hai. Model ko ground truth return karne ka koi prompt path nahi hai. |
| `benchmark.py:290` | Five arm IDs, pinned component versions, decoding profile, seed, retrieval depth, context cap, and call/recovery ceilings are recorded by `ExperimentConfig`. Non-graph arms ke graph hops zero hain, aur recovery budget sirf EERE arm ke liye hai. |
| `benchmark.py:335` | Run states separate hain. `UNAVAILABLE` aur `NOT_RUN` reason require karte hain, answer ya measured cost accept nahi karte. Failed run partial costs retain kar sakta hai. Success mein answer ID aur cost required hain. |
| `benchmark.py:375` | Run validation config/dataset fingerprints, split membership aur budgets check karti hai. Synthetic manifest ko executed benchmark declare nahi kar sakte. Cost records caller-supplied metadata hain. Yeh module calls execute nahi karta. |
| `benchmark.py:412` | Pilot nine deterministic questions across eight categories banata hai. Billing smoke-only hai. Utility name aur paraphrase ek development group hain. Held-out examples cover cross-file call, else polarity, ambiguous name, dynamic callable, runtime uncertainty, and historical Unicode. In-memory revisions and labels are synthetic. |

Example: billing mein `send()` line 4 par hai, aur guards lines 2–3 par. Independent labels require both guards and a separate runtime obligation. The synthetic K6 handoff replays draft CSR `0/1` and ORR `0/2` and revised CSR `1/1` and ORR `1/2`. These are fixture assertions. Dispatch relevance contains one explicitly irrelevant backup span and one unjudged span. An omitted judgment never becomes a negative label.

Let F be source metadata records, C cases, O obligations, and S evidence/relevance span and judgment entries. Validation takes expected O(F + C + O + S) collection work, plus canonical serialization, sorting of object keys, and hashing. In-memory bookkeeping is O(F + C + O + S) plus serialization buffers. The K6 manifest bridge and run-membership check currently scan at most C cases. Validating benchmark source spans checks pinned metadata and bounds. Authentication of corpus bytes and reviewer judgments remains the caller's responsibility. Complete relevance means complete for the declared pool only. Split checks detect declared group leakage and exact duplicate questions in a revision. Human review still has to group near-duplicates and related repositories correctly.

### Integration and interview checks

- **Question split random kyun nahi?** Related paraphrases aur versions tuning aur held-out sets mein chale ja sakte hain. Same task family ko ek split mein keep karo. Billing smoke result ko held-out quality number mein mix mat karo.
- **Unjudged chunk negative hai?** Nahi. Explicit irrelevant label and missing judgment have different meanings. Recall claims require a suitably complete relevance inventory.
- **Can a synthetic run record prove an arm executed?** Nahi. It checks the record's shape and budget. Execution lineage and real measurement still require later runner integration.
- **Why repeat the independent obligations in K6?** K1 omission evaluation denominator ko shrink nahi kar sakti. K6 receives answer-version-bound labels against the registered inventory.

Live `develop` and knowledge-graph tips inspected during planning were `2729411c44089101c25caad59f681b2d9d4f779a`, with S1–S3 present and no production graph producer/exporter visible. Dinesh's live `5faab2861f5e1dfeac54db14cd22ffc4ac165549` has separate vector, hybrid, graph-consumer and generation/revision interfaces, plus fake/mock providers. Its retrieval branch is outside the EERE ancestry. Real comparisons still need approved shared encoder/model adapters, pinned graph production and guard export, and verified retrieval/revision callbacks into EERE. Runtime satisfaction still needs an approved evidence handoff. The pilot makes no real-provider or real-benchmark claims.

### Offline verification

The first focused run passed 53 cases. A final boundary check made every case reference a registered snapshot even when it has no citable answer, and the K6 manifest now retains the dataset fingerprint. Ruff caught the new test's missing `CommitRef` import, which was restored before the consolidated run.

| Check with existing Windows Python 3.11.9 | Result | Exit |
| --- | ---: | ---: |
| K7.1 benchmark focused | 54 passed | 0 |
| Original K6 regression | 132 passed | 0 |
| All evaluation | 186 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full offline suite with coverage | 1,598 passed | 0 |
| Benchmark statements / branches | 287/287 and 88/88 | 0 |
| All evaluation statements / branches | 745/745 and 232/232 | 0 |
| EERE statements / branches | 2,306/2,311 and 869/878 | 0 |
| Ruff lint, formatting, whitespace, and Git scope | Passed | 0 |

The runs overlap. The full suite retained the 1,544-test baseline and added 54 benchmark cases. The repository cache remained absent and all six pre-existing worker directories matched their original metadata. The three approved paths are the only changes, and the index is empty. No real benchmark execution was performed.


## K7.2 — Offline experiment runner

K7.2 exercises the experiment protocol with local Python fixtures. The five configurations are B1 vector, B2 lexical/vector fusion, B3 graph expansion, B4 graph expansion with guard context, and B5 the same guarded draft with bounded EERE. In a billing analogy, B1 finds the invoice by similarity, B2 adds an exact invoice-number search, B3 follows the invoice to its payment record, and B4 also collects the approval rules. B5 starts with the exact B4 packet, reads the missing approval lines when justified, and leaves the question about the last job open. This tests the harness and evidence rules. All quality numbers below are synthetic expectations.

### Code walkthrough in Hinglish

1. **Input records.** `FixtureCorpus` ke file IDs aur source text ek pinned revision par match karte hain. `InitialFixture` aur `RecoveryFixture` ke versions experiment component pins se compare hote hain. Ek unavailable adapter ya unavailable snapshot ke liye execution skip hota hai aur result clearly unavailable mark hota hai.
2. **Run order.** `run_offline_experiment` har requested arm ko index karta hai, duplicate/checkpoint mismatches reject karta hai, aur manifest case order ke andar B1 se B5 tak chalta hai. Same replay mein same IDs milte hain. Run ID labels-bound config aur runner limits record karta hai. Fixture ko diya gaya draft ID public query, public arm config, exact ordered context aur output allowance se banta hai. Independent labels badalne par fixture input nahi badalta.
3. **Retrieval and generation.** `_make_draft` pehle allowlisted `RetrievalRequest` banata hai. B1 mein fusion off, B2 mein on, B3 mein graph hops, aur B4 mein guards enabled hain. Fixture locations return karta hai. `_span` pinned file maps se inclusive lines read karta hai aur shared evidence ID banata hai. Generation ko query, valid spans, output limit, decoding profile, seed aur answer ID milte hain. Returned answer ki query/version aur har citation validate hoti hai.
4. **Budget gate.** `_Meter.call` callback chalane se pehle remaining count aur reserved model units check karta hai. Invocation eligible ho tab counter increment hota hai. `try` controlled callback chalata hai. `finally` receipt likhta hai, exception ho tab bhi. Failed invocation ka cost count hota hai. Unknown clock ya token data ko `None` hi rakhte hain. Usage budget ke liye fixture whitespace units ka exact input aur output cap reserve hota hai. Actual returned usage ko validate karte hain.
5. **Shared prefix.** B4/B5 initial parameters compare hote hain. B4 ek draft banata hai. B5 detached copy leta hai, original B4 ko preserve karta hai, aur usi initial context ka logical cost carry karta hai. B5 ka physical aur incremental ledger sirf recovery invocations rakhta hai. Run-level physical total nikalna ho to each arm ka physical ledger ek baar sum karo. Logical B4 plus logical B5 add karne se same prefix double-count hoga.
6. **Recovery.** `_recover` fixture ke typed slots se K2 review aur K3 diagnosis banata hai. K5 ko remaining retrieval count, per-obligation attempt cap, total attempt cap aur proposal cap milte hain. READ_SOURCE, FOLLOW_GRAPH aur SEARCH_CHUNKS callbacks same gate cross karte hain. Search plan ka hit cap uske target identity ka part hai, isliye woh plan unchanged pass hota hai. Attempt counts K5 aur fixture ledger mein reconcile hote hain. K5 ki accepted answer lineage aur citations revalidate hoti hain. Static text se runtime run ID ya successful execution derive nahi hota.
7. **Outcomes and review.** `_finish` successful, failed, incomplete, skipped aur unavailable outcomes ko K7.1 RunRecord mein map karta hai. Agreement and latency checks se pehle measurement publish nahi hoti. `review_manifest_for_trial` baad mein independent label boundary open karta hai. `build_offline_evaluation` expected case inventory, exact answer aur pinned source se K6 report build karta hai. Labels absent hon to completed answer unreviewed reh sakta hai. Answer absent ho to missing case audit milta hai aur shortened-population rate publish nahi hota.

Simple budget example:

```python
if used >= limit:
    raise BudgetBlocked()
used += 1
try:
    reply = adapter(request)
finally:
    record_invocation()
```

Line 1 cap check karti hai. Line 2 rejection ko executed call banne se rokti hai. Line 3 eligible invocation charge karti hai. Line 5 adapter execute karti hai. Line 7 success ya failure, dono mein invocation record karti hai.

### Errors, complexity and limitations

- Initial focused run mein 9 failures aaye. `model_dump()` strict reviewed slots ke concrete proposition dataclasses ko dictionaries mein flatten kar raha tha. Existing K2 JSON handoff reuse karne se `GuardProposition` type round-trip hua. Malformed output ko reject karne ka assertion retained raha.
- Wrong-scope graph reply initially K4 ke andar reject hua, jab K5 ne callback return ko executed no-progress samjha. Adapter wrapper ab response scope aur pinned relationship validate karta hai, taaki bad reply failed invocation ke roop mein record ho aur B4 safe rahe.
- With C selected cases, A configured arms (at most five), F snapshot metadata records, P accepted initial returned spans, T fixture text inspected, and H controlled recovery calls, runner bookkeeping takes O(F + CA + P + T + H) before downstream K5/K6 work, hashing/serialization, and callback cost. Shared RunRecord membership currently scans the full manifest per outcome. Independent K6 review manifest construction also scans the benchmark per completed case. Source span reads may scan the complete containing file each time, and K5 may re-run review validation per proposal. Retained space is O(F + CA + context and answer bytes + H). Logical telemetry references prefix receipts and final artifacts may duplicate serialized context.
- Fixture adapters are trusted local Python callbacks. Allowlisted arguments prevent ordinary data leakage through the runner boundary. They are not OS isolation against arbitrary callback code. Latency and whitespace-unit counts describe mock calls only. The K7.1 RunRecord requires measured latency for success, so an answer with missing timing remains in the artifact but the trial is incomplete. Controls bound invocation counts and fixture token reservations, not callback wall time or memory. Snapshot maps validate provenance and span consistency; they do not authenticate arbitrary input text against Git on every runner call.
- K6 independent review is supplied separately. EERE judgments, extra citations and retrieval rankings do not manufacture passing scores. If an arm did not produce an eligible answer, the handoff exposes the missing cases instead of inventing answer IDs just to build an aggregate. K5 never performs runtime lookup here without an independently pinned run and approved producer. Real graph/guard export, retrieval, generation and runtime benchmarks remain pending upstream integration. No live providers, model downloads or analyzed code execution were used.

### Interview questions

- **B4/B5 fairness kaise preserve hui?** Ek validated initial draft use hua. B5 recovery hi intended change hai, aur incremental cost separately report hota hai.
- **Why does a failed callback consume budget?** Invocation already occurred. Validation rejection before the callback uses no budget.
- **Unknown usage ko zero kyun nahi?** Zero ek observed number hai. Unknown means the measurement was not made or could not be validated.
- **Fixture labels change, to adapter behavior change hona chahiye?** Nahi. Independent labels audit identity ko change karte hain. Public query/context se bana request same rehta hai.
- **Can a successful trial still have an unresolved obligation?** Haan. Successful execution means an answer artifact was produced. Independent review can mark a runtime obligation missing.


### Offline verification

Runs used the existing Windows Python 3.11.9 with uv offline, no sync, no env-file loading, and Python downloads disabled. The populations below overlap.

| Check | Result | Exit |
| --- | ---: | ---: |
| K7.2 focused | 39 passed | 0 |
| All evaluation, including the original 186 | 225 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |

The focused replay verifies synthetic billing CSR from 0/1 to 1/1 and ORR from 0/2 to 1/2 with independently bound labels. This confirms plumbing; one runtime obligation remains missing. The replay also checks that changing only the registered reviewer metadata changes the run identity without changing adapter inputs, and that changed generation context yields a new answer identity.


The full offline coverage run passed **1,637 tests** in 123.06 seconds with pytest and coverage extraction both exiting 0. Failed, skipped, xfailed and deselected counts were all zero. This retains the 1,598-test baseline and adds 39 K7.2 cases.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| evaluation/experiments.py | 431/447 (96.42%) | 101/114 (88.60%) |
| evaluation/benchmark.py | 287/287 (100%) | 88/88 (100%) |
| evaluation/metrics.py | 458/458 (100%) | 144/144 (100%) |
| All evaluation | 1,176/1,192 (98.66%) | 333/346 (96.24%) |
| EERE | 2,306/2,311 (99.78%) | 869/878 (98.97%) |

The runner report lists missing lines 252–253, 385, 457, 520, 566, 585, 700, 712, 797–798, 897, 900, 915, 946 and 951. These include a raised clock error, malformed corpus/draft/search envelopes, unexpected K5 attempt mismatch, empty split and wrong-mode preflight, and forged or mismatched imports into the K6 handoff. The normal paths for missing timing, wrong revision citations, failed callbacks, duplicate configuration, stale labels and incomplete populations are exercised. Complete reviews for surviving cases in a partially failed arm do not produce a headline report.

Ruff lint, formatting of 61 files, and tracked and untracked whitespace checks passed. The repository-local Windows cache remained absent and all six pre-existing worker directories retained their metadata. K7.1 benchmark and test file hashes matched the start of the turn. The index remained empty. The only K7.2 changes are the runner, its tests and this log. All results are offline synthetic and regression verification. No benchmark performance measurement was made.


### K7.2 final targeted audit

The provisional baseline was 1,637 tests with 431/447 runner statements and 101/114 runner branches. Six new public-handoff regressions initially reproduced acceptance of a forged elapsed cost, reversed invocation order, a replaced B4 claim, a different B5 starting answer, a replaced B5 claim, and removed original B5 citations. The earlier handoff checked the run ID and final source spans, then let K6 score the artifact. It did not reconcile the nested execution ledger or compare the artifact to the starting draft.

- `_validate_trial_ledger` ab declared outcome, measured cost, callback order and budget ceilings ko receipts se compare karta hai. Accepted model receipt hi token usage carry kar sakti hai. The input reservation and output size are checked against the original draft. Invalid nested telemetry is revalidated at import.
- `_validate_final_lineage` B4/B5 ka exact initial artifact aur logical/physical prefix reconcile karta hai. A B5 answer can retain the graph-only version or append citations with a new answer ID. Claim text and the original citation order are preserved. Added context must match the added citations. Initial and final snapshots are detached so a mutable citation list cannot accidentally change the saved draft.
- Recovery accounting ab K5 ke executed action sequence ko physical ledger se compare karta hai. A search response whose outer envelope passes but whose records fail K4 validation is a charged failed receipt. A malformed reviewed slot leaves B4 intact and spends no recovery callback.
- Label-isolation replay changes independent reviewer metadata and gold claim text while keeping public settings fixed. Across B1–B5 the exact retrieval and seeded generation requests, draft IDs, READ_SOURCE and SEARCH_CHUNKS inputs, dispositions, and receipt traces match. A separate FOLLOW_GRAPH replay compares the same properties on the graph path. Audited run IDs change because they deliberately bind the gold dataset fingerprint. Those IDs are kept out of the callback inputs.
- Allowlisting applies at the runner boundary. Fixtures remain trusted local code. These checks establish handoff consistency and detect the tested partial forgeries. They do not cryptographically attest to a self-consistent rewrite of all artifacts and receipts or execute the fixture again during review.

The read-root revision guard cannot fire through an intact K4 path because K4 supplies the pinned plan revision after validating the context. Under present routing B5 cannot make a model call and initial generation requests only one call under a positive cap. A K5 attempt/order disagreement is kept as a fail-closed integration invariant. It would require K5 and the callback ledger to disagree, so the audit exercises the real accounting on successful and failed read, follow, and search paths rather than fabricating a broken K5 return just to cover the exception.


| Final audit check | Result | Exit |
| --- | ---: | ---: |
| K7.2 focused | 66 passed | 0 |
| EERE regression | 701 passed | 0 |
| Shared integration | 19 passed | 0 |
| Full offline suite with coverage | 1,664 passed in 132.62 s | 0 |
| Ruff lint, 61-file format check, Git and untracked whitespace | Passed | 0 |

The runs overlap. The full suite preserved all 1,637 previous tests and added 27 audit cases. Failed, skipped, xfailed and deselected counts were all zero. Separate coverage extraction exited 0.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| evaluation/experiments.py | 512/520 (98.46%) | 147/156 (94.23%) |
| All evaluation | 1,257/1,265 (99.37%) | 379/388 (97.68%) |
| EERE | 2,306/2,311 (99.78%) | 869/878 (98.97%) |

Runner missing statements are 545, 613, 956, 965, 969, 984, 1059 and 1069. Missing arcs are 544→545, 610→613, 955→956, 964→965, 966→969, 977→984, 1058→1059, 1068→1069 and 1160→1165. The first two are defensive checks on validated K4/K5 integration. The remaining imported-record rejects cover invalid recovery phases or incremental receipts, absent successful artifacts, unaccepted receipts marked successful, model telemetry inconsistent with the draft, duplicate configurations, and incompatible B4/B5 configurations at review time. The remaining normal branch represents fully reviewed surviving cases in a partially failed arm. The arm still withholds the aggregate. These are known coverage gaps.

The repository-local cache was absent before and after testing. All six existing worker directories matched their original metadata. No audit coverage temporary files remained. Both K7.1 files retained their recorded hashes. The index stayed empty at 4a9aa12a1707a673d2c7a31c0748f459542ddfa1 on feature/eere-evaluation, one commit ahead of its cached upstream. The only audit changes are experiments.py, test_experiments.py and this log. The audit used no live providers.


## K7.3 — Mock integration pilot

The approved pilot joins the existing K7.1 dataset, K7.2 execution, EERE source and graph verification, and K6 independent evaluation. Its in-memory source snapshots, authored graph edges, scripted answers, and fixed clock are synthetic. The historical Unicode case in this pilot checks revision isolation and exact mixed CRLF/CR readback from those maps. The existing historical R6 regression separately uses a temporary Git repository and the production parser. This milestone used no live providers or production benchmark.

### Code walkthrough in simple Hinglish

1. **Source setup.** Pilot fixture K7.1 ke registered source records ko revision ke hisaab se group karta hai. Mock graph manually banaya gaya hai. Har location original snapshot ke file ID aur inclusive lines carry karti hai. Symbol ID K2 ke existing identity helper se banta hai. Dispatch ke `send()` ka target delivery.py hai; same naam ka backup.py definition bhi alag ID se preserve hota hai.
2. **Adapter calls.** `_run()` public query IDs se scripted responses select karta hai. Retrieval pinned locations deta hai, generation received evidence IDs cite karta hai, aur runner budgets aur receipts manage karta hai. Test clock fixed hai, isliye replay equality meaningful hai. B1–B5 ki initial retrieval scripted hai; yahan retrieval ranking ya model quality measure nahi hoti.
3. **Shared prefix and recovery.** Billing mein B4/B5 ek initial draft share karte hain. Sirf B5 ki physical ledger mein lines 2–4 ka read hai. B5 ka logical cost B4 prefix plus recovery hai. Revised draft ka answer ID change hota hai aur original citation order preserve hota hai. Exact budget boundary par callback execute nahi hota. Failed read aur wrong-scope search actual invocations hain, isliye dono ledger mein charge hote hain.
4. **Verification against source.** `_review_artifact()` held-out trial ka exact answer, citations, graph aur pinned source K2 ko deta hai. Kuch registered questions K1 ke narrow grammar se bahar hain. Isliye held-out verifier checks explicit, query-bound `ObligationBatch` use karte hain. They do not feed reviewer labels into recovery or edit questions to make K1 recognize them. Cross-file follow uses K3 diagnosis and the K4 public callback: same answer and occurrence, new candidate edge, and a fresh source verification. Guard polarity, competing definitions, unresolved dynamic receiver, and missing runtime proof remain distinct.
5. **Independent evaluation.** `_review()` returned answer ke exact review manifest par synthetic assessments bind karta hai. Review verdict table adapter scripts se separate hai. K6 complete population ko score karta hai, replayed report rebuild karta hai, aur mismatched populations/stale assessments reject karta hai. Missing required answer par arm aggregate withheld hota hai. Relabeling se audit run ID badalta hai. Adapter requests, seeds, answer identities aur traces same rehte hain.

### Synthetic assertions and limits

- Billing uses one smoke case. The scripted B4/B5 results assert CSR 0/1 and 1/1, and ORR 0/2 and 1/2. The runtime question stays missing. The held-out B4 report asserts CSR 4/6 and ORR 3/6 against hand-authored verdicts. These exact numbers are fixture expectations and carry no real-world performance inference.
- Matched-arm executions separately cover the smoke, development, and held-out splits. The primary opt-in production dependencies remain the corrected S4 handoff with the consolidation trust boundary, S5 resolved/candidate occurrences and guards, bounded S6 traversal, S7 pinned integration, and approved real retrieval/generation producers. Runtime support needs an authenticated run-record contract.
- For the current fixture setup, R revision groups and F file records take O(RF) grouping work; A arms and C selected cases produce O(AC) trials before EERE, source rereads, canonical hashing, and K6 review costs. Fixed fixture callbacks avoid network and model work. Storing C×A outcomes and their evidence/receipts makes replay assertions explicit.
- The focused pilot passed on its first run. Ruff fixed one import-order issue. An additional cross-file follow regression then verified both accepted and wrong-scope provider responses through K4 using the exact runner artifact. No production correction was required.

### Interview questions and answers

- **Why do B4 and B5 share an initial draft?** Same starting answer se recovery ka effect isolate hota hai. Model ko repeat call karne se output and cost dono confound ho sakte hain.
- **Why can a graph follow satisfy an obligation without a new citation?** A new pinned edge can resolve the original occurrence, and K2 can re-verify existing source citations against it. The graph response itself adds zero citation IDs.
- **Why compare seed, request, answer ID, and receipts after relabeling?** Sirf final text compare karne se hidden label-dependent execution miss ho sakta hai. Full callback trace checks the inputs and observable behavior.
- **What is the difference between measured zero and a missing result?** Zero is a score over an assessed population. Missing case ka answer ya assessment unavailable hai; aggregate withhold karna denominator ko preserve karta hai.
- **Why leave runtime open after verifying a call and both guards?** Static source batata hai code kab call kar sakta hai. Actual last-job execution ke liye scoped runtime evidence chahiye.


### Final offline verification

Existing Windows Python 3.11.9 was used with uv offline, no sync, no environment-file loading, and downloads disabled. The overlapping suites below all exited 0.

| Check | Result |
| --- | ---: |
| K7.3 focused | 20 passed |
| All evaluation | 272 passed |
| EERE regression | 701 passed |
| Shared integration | 19 passed |
| Full suite with statement and branch coverage | 1,684 passed in 77.36 s |
| Ruff lint, formatting for 62 files, and tracked/untracked whitespace | Passed |

The full run preserves all 1,664 baseline tests and adds 20 pilot cases. Failed, skipped, xfailed, and deselected counts were zero. Coverage extraction exited 0.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| evaluation/experiments.py | 512/520 (98.46%) | 148/156 (94.87%) |
| All evaluation | 1,257/1,265 (99.37%) | 380/388 (97.94%) |
| EERE | 2,306/2,311 (99.78%) | 869/878 (98.97%) |

The partially failed arm with all surviving answers reviewed now exercises the previously uncovered aggregate-withholding branch. No production modules changed. The repository-local cache remained absent, all six existing worker directories retained their metadata, and no K7.3 coverage temporary files remained. All four prior K7.1/K7.2 source and test hashes match the preflight. The development log was appended and the pilot test was added. The index remains empty on feature/eere-evaluation at 4a9aa12a1707a673d2c7a31c0748f459542ddfa1. Awaiting final audit approval.


### K7.3 final audit closure

- The matched-population test now asserts that all six registered held-out B5 trials terminate with `NO_OBLIGATIONS`, zero logical recovery attempts, and empty incremental receipts. The held-out callback trace contains no recovery call.
- The runner graph-follow test uses a separate, unscored synthetic interface probe on the existing pinned dispatch snapshot. It derives a supported question form from the pinned caller's symbol name. Registry cases, questions, labels, and K1 grammar are preserved. The accepted response satisfies the generated call obligation. The wrong-answer scope response fails even though the edge itself is otherwise valid. Both paths retain the B4 answer and its citations, charge exactly one B5 graph attempt, and add no generation call. The retrieval cap permits the initial retrieval plus one recovery callback.
- Nested checks verify that the B4 final answer and B5 initial answer have separate claim and citation lists. B5's initial and final lists are also detached in every split. The billing revision additionally checks separation from B4 after recovered evidence is appended. Existing same-answer graph checks preserve answer identity when the graph alone changes.

### Separate pre-production readiness requirement — K1 generalization

The current automatic obligation generator recognized zero of six registered held-out questions in the K7.3 audit. A successful runner disposition establishes that an answer artifact was produced. The separate K2 and K4 checks use explicit, query-bound obligations to verify evidence interfaces. Before a production benchmark can claim automatic EERE recovery coverage, the team needs an approved and versioned K1 generalization change with independent validation.

1. Freeze held-out questions and their reviewer labels. Build a separate, versioned development set with paraphrases and counterexamples grouped by repository and intent. Keep reviewer labels on the evaluation side and reserve a blind set for final acceptance.
2. Evaluate candidate intent recognition from the public question and permitted pinned metadata. Explore generic clause decomposition and intent patterns with explicit abstention for ambiguity or unsupported wording. Benchmark-specific question IDs, full-question lookup tables, and reviewer obligation records must stay outside the generator inputs.
3. Measure automatic obligation recall and precision by intent, false positives and abstention, revision and scope correctness, and the share of cases that terminate with `NO_OBLIGATIONS`. Include multi-intent, ambiguous, unsupported, and runtime questions. Check that runtime recognition retains uncertainty. Compare the frozen baseline and candidate on the same review population and set acceptance thresholds using development data before the blind run.
4. Keep automated EERE, explicitly supplied obligations, and unavailable or abstained cases separately visible in reports. Verify that changing reviewer labels leaves generated obligations, adapter inputs, and execution traces identical. Retain all registered cases in the population so recognition failures remain visible in benchmark results.

This readiness requirement is separate from the approved synthetic K7.3 pilot and the external S4–S7, retrieval, and generation integration work. No production K1 change or production benchmark run occurred.


Closure verification used the existing offline Windows Python 3.11.9. Focused K7.3 passed 22 tests and the full suite passed 1,686 tests in 109.82 s, retaining all 1,684 baseline tests and adding two graph-scope cases. Both test commands and coverage extraction exited 0. No tests failed, skipped, xfailed, or deselected.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| K7.3 pilot test | 387/387 (100%) | 51/52 (98.08%) |
| EERE experiment runner | 512/520 (98.46%) | 148/156 (94.87%) |
| All evaluation production modules | 1,257/1,265 (99.37%) | 380/388 (97.94%) |
| EERE production modules | 2,306/2,311 (99.78%) | 869/878 (98.97%) |

The remaining pilot branch is the final case-selector fallthrough in the six-case parameterized evidence check. Ruff lint, formatting for 62 files, and tracked and untracked whitespace checks passed. The repository-local Windows cache was absent; all six existing worker directories retained their metadata, and no closure coverage files remained. All four K7.1/K7.2 implementation and test hashes match the earlier baseline. Only this append and the K7.3 pilot test changed. HEAD remains 4a9aa12a1707a673d2c7a31c0748f459542ddfa1 and the index remains empty.


## K1-G3 — Opt-in recognition candidate and development evaluation

The candidate is separate from the existing default. `src/eere/obligations.py`, K2/K3 production routing, and the shared schemas retain their existing bytes. No independent blind dataset was created or consulted. The six K7.3 held-out questions were excluded from G3 development and recognition evaluation; their existing tests still belong to the full regression suite.

### Simple Hinglish walkthrough

1. **Clause scanner.** `_clauses()` offsets ke saath text scan karta hai. Backticks, quotes, aur balanced delimiters ke andar punctuation clauses ko split nahi karta. Dotted name ka dot preserve hota hai. Line break ke baad recognized lead ho tab clause split ho sakta hai; unsupported scope on a continuation line cannot disappear.
2. **Full intent matching.** `_parse()` existing complete v1 clause forms pehle try karta hai. Naye bounded templates definition, call target, guard, aur runtime asks cover karte hain. Coordinated identifiers ek full list ki tarah validate hote hain. Malformed expression ya unsupported tail poore clause ko abstain kara sakta hai. A separate supported clause remains in the result.
3. **References and Unicode.** `_References` prior named mentions track karta hai. Unique reference par runtime `it` resolve ho sakta hai. Multiple subjects, an unnamed callee, ya intervening unsupported candidate clause uncertainty preserve karta hai. Python identifier validity aur normalized keyword checks apply hote hain. NFKC optional anchor comparison ke liye use hota hai; raw subject obligation identity mein rehta hai. Conflicting normalized anchors yield no selected span. Anchored file metadata is revalidated before the existing pinned anchor check.
4. **Identity and replay.** Candidate and offline legacy adapter structured records expose karte hain. Existing UUID constructor query, repository/commit, kind, exact target, scope, and occurrence preserve karta hai. Candidate result fingerprint version, query, ordered output, and abstentions bind karta hai. Existing generated K3 reviews still use v1. Candidate integration test explicitly replays its pinned inventory and supplies it through the existing `ObligationBatch` route.
5. **Offline scoring.** `compare_recognition()` eligible pairs banata hai, then deterministic breadth-first augmenting paths maximum one-to-one matching find karte hain. Duplicate emissions denominator mein rehte hain aur extra credit nahi kamate. Scope/subject/revision checks label provenance preserve karte hain. `score_recognition()` exact registered split coverage enforce karta hai. Recall independent required obligations par hai. Completion, abstention, negative controls, anchor correctness, aur per-intent counts report hote hain. Accuracy gate uses exact fractions and is wired for later blind evaluation; the safety and replay gates require independent verification.

**Actual development-only counts.** The development fixture has 120 scripted cases spanning four primary intents, 20 mixed-intent cases, and 20 negative controls. Frozen v1 matched 14/120 required obligations with 14/14 precision. The candidate matched 120/120 required obligations with 120/120 precision, completed 20/20 mixed-intent cases, and triggered zero negative controls. These are development fixture results and carry no blind quality or production readiness claim. Baseline empty inventories and explicit candidate abstention are reported separately.

**Complexity and limitations.** A bounded rule table scans query text, indexes supplied anchor rows, and sorts emitted rows by source position. Let N be query length, A the number of anchor rows, and O the number of obligations. Typical work is O(N + A + O log O), plus emitted text serialization and validation. The scorer builds O(PG) pairings for P predictions and G gold rows and uses bounded iterative augmenting paths in O(P(E + P)) worst-case bookkeeping for E edges. Clause recognition intentionally remains bounded. It abstains from unsupported scope, malformed expressions, and unresolved novel references. Runtime recognition creates an evidence requirement, with no proof of an observed run. Candidate-only diagnostics and version metadata stay outside the production shared schemas.

**Actual implementation issues.** The first combined focus run encountered pytest's duplicate-module collection error for the two approved test basenames. The evaluation regression file was renamed to `test_obligation_recognition_evaluation.py`; no pytest settings changed. Runtime matching initially consumed `execute` as a prefix inside `executed` and mistook the last character for a scope suffix. Complete verb-token boundaries and separate direct/indirect forms fixed the regression. Ruff also flagged two unnecessary `dict()` calls, which were replaced with literals.

### Interview questions

- **Precision aur recall mein difference kya hai?** Precision emitted obligations mein correct ka share hai. Recall independent required inventory mein recognized obligations ka share hai. Abstention on a required request lowers recall.
- **Greedy match se galat score kaise aa sakta hai?** Agar first prediction do labels se match kar sakti hai aur second sirf ek se, greedy choice second ko block kar sakti hai. Augmenting path first match ko move karke dono count karta hai.
- **NFKC ko UUID input mein kyun use nahi kiya?** Legacy raw spelling identity ka part hai. Normalized comparison search mein useful hai; use UUID key mein replace karne se historical replay change ho sakta hai.
- **K3 candidate ko safely kaise replay karta hai?** Candidate repeat se ordered inventory and fingerprint check hota hai. Existing supplied-batch API scope validate karti hai. Default generated reviews v1 se regenerate hote hain.


### Final offline verification

Used existing Windows Python 3.11.9 with uv offline and sync, environment-file loading, and Python downloads disabled. The overlapping suites below all exited 0.

| Check | Result |
| --- | ---: |
| K1-G3 focused | 47 passed |
| EERE | 734 passed |
| All evaluation | 288 passed |
| Shared integration | 19 passed |
| Full suite with statement and branch coverage | 1,733 passed in 88.47 s |
| Ruff lint, formatting for 66 files, tracked/untracked whitespace | Passed |

The full run retained all 1,686 baseline tests and added 47 K1-G3 tests. There were zero failures, skips, xfails, or deselections. Coverage extraction exited 0.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| Candidate recognizer | 220/223 (98.65%) | 73/76 (96.05%) |
| Offline recognition evaluator | 209/216 (96.76%) | 66/72 (91.67%) |
| EERE modules | 2,526/2,534 (99.68%) | 942/954 (98.74%) |
| Evaluation modules | 1,466/1,481 (98.99%) | 446/460 (96.96%) |

Remaining gaps include quote escaping, a malformed closing delimiter path, gold-validation rejection, one alternate matching traversal, and the blind-only scoring wrapper. Gate arithmetic was exercised with development reports. No actual blind gate result was produced. The repository-local Windows cache remained absent, all six prior worker directories retained their metadata, and no audit coverage files remained. The production K1 file, all five pending K7 code/test files, and the previous development log prefix matched their baseline hashes. The new files and this append are unstaged at 4a9aa12a1707a673d2c7a31c0748f459542ddfa1. Awaiting final audit approval.


### K1-G3 audit corrections

The six read-only findings were corrected within the two G3 modules and their tests.

| Finding | Correction and regression |
| --- | --- |
| P1 clause boundaries | A potential newline or coordination boundary is accepted only when every resulting piece is a complete supported request. Keep an already valid whole clause intact. Negated coordination, a wrapped runtime qualifier, a quoted question, and a malformed closing delimiter now abstain. Independent valid asks and wrapped identifiers have positive controls. |
| P1 scoring integrity | Replay each supplied result using its declared recognizer and separate public pinned inputs. Match only after the subject, scope, obligation UUID/wording, order, and diagnostics agree with replay. Identical duplicate records still cost precision and get one matching opportunity. Validate prediction and gold source locations against the case's pinned files. Tests reject a forged subject, a forged same-revision span, and foreign anchors; a genuine anchored replay scores correctly. |
| P1 frozen evaluation | Require an independently supplied SHA-256 of the complete manifest. The canonical payload includes dataset/protocol/label versions, ordered case IDs, groups, strata, queries, revisions and labels including gold and anchor alternatives. Require 20 cases in each of four primary intent strata, one mixed-intent stratum and one negative-control stratum. Check labels against strata and replay both recognizers over the exact registered blind population. Synthetic manifest tests reject missing predictions/cases, substitutions, relabeling, revision/stratum changes, short populations, and inconsistent strata. The expected digest is a trusted reviewer input, supplied independently of the run. |
| P2 references | Use one reference history for equivalent forms. An unsupported clause breaks the antecedent chain. Valid uninterrupted legacy sequences keep their open v1-style entries for ambiguity. Both `Did it run?` and `Check whether it ran.` now abstain after the unsupported interruption and both resolve when the prior context has one safe antecedent. |
| P2 Unicode keys | Validate the exact raw anchor subject before NFKC. Normalize only dotted identifier components and retain the original separators and optional ASCII call parentheses. Fullwidth dot and parenthesis spellings cannot manufacture a lookup match. Valid anchors and conflicting valid Unicode aliases remain covered. |
| P2 development diversity | Add eight individually authored development controls across four synthetic repositories. They test negation, lexical ambiguity, quoting, wrapped qualifiers, malformed syntax, and mixed intents beyond the original template expansion. The candidate matched all eight required obligations and triggered zero negative controls in that authored set. |

The frozen manifest tests use synthetic fixtures only. No actual blind data or existing K7.3 held-out questions entered recognition development or scoring. Production K1 and K3 routing were preserved. The prior G3 implementation remains opt-in and the accuracy gate still requires independent blind evidence before adoption.


### Audit-closure verification

Existing offline Python 3.11.9 passed **78 focused tests** and **1,764 full regression tests** in 79.98 s. The full suite preserves the 1,733-test baseline and adds 31 correction cases. Both test commands and coverage extraction exited 0. There were zero failures, skips, xfails, or deselections.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| Candidate recognizer | 239/239 (100%) | 83/84 (98.81%) |
| Offline recognition evaluator | 291/299 (97.32%) | 101/110 (91.82%) |
| All EERE modules | 2,545/2,550 (99.80%) | 952/962 (98.96%) |
| All evaluation modules | 1,548/1,564 (98.98%) | 481/498 (96.59%) |

Ruff lint, formatting for 66 files, and tracked and untracked whitespace checks passed. The repository-local cache stayed absent, the six pre-existing worker directories retained their metadata, and no closure coverage artifacts remained. The production K1, K2 review and K3 diagnosis hashes match preflight, as do all five pending K7 source/test hashes and the earlier log prefix. Only the authorized four G3 files and this append changed. HEAD remains 4a9aa12a1707a673d2c7a31c0748f459542ddfa1 with an empty index. Awaiting re-audit approval.


### K1-G3 remaining P1 corrections

- **Clause boundary safety.** The candidate now keeps a trailing qualifier or parenthetical annotation attached across top-level punctuation before attempting a complete parse. It also keeps the rest of a negated question list within the scope of its directive. This is conservative for trailing prose. Explicit independent requests retain their own clauses. Regressions cover scope fragments after three separator types, brackets and parentheses, and multiple negated-list phrasings, with independent questions and a supported last-job scope as positive controls.
- **Reviewer registration authority.** The gate API no longer accepts an expected digest, registry, or registration override from the evaluation request. It resolves the dataset ID against the immutable registrations provisioned with the trusted evaluator artifact, then compares the complete manifest fingerprint with the registered digest before scoring. An unknown dataset fails closed. Synthetic tests install a registration within the trusted deployment boundary and verify that relabeling, case substitution with regenerated predictions, and a new dataset ID are rejected even when the caller recomputes a digest. The old digest argument is rejected at the API, and ordinary item assignment cannot modify the registry.
- **Trust model.** Reviewer authorization must occur out of band: independently review the exact manifest and provision the approved dataset ID and digest in a reviewer-controlled evaluator build. Evaluation request callers control manifest and prediction payloads only. They must not control the deployed code, test fixtures, or registry provisioning. An embedding that executes untrusted Python inside the evaluator process does not provide this boundary. The current production registration map is empty. Test monkeypatches simulate an authorized deployment and grant no approval for real blind data.

The four earlier findings remain covered by their existing regressions. Production K1, K3 replay, and K7 fixture populations remain on their existing paths. All registration and recognition tests in this correction use synthetic fixtures.


### Remaining-P1 verification

The existing offline Python 3.11.9 environment passed **98 focused tests** and **1,784 full tests** in 82.78 s. The full run retained the 1,764-test baseline and added 20 cases. Both test commands and coverage extraction exited 0, with zero failures, skips, xfails or deselections. A separate in-memory probe replayed the three reported hard-boundary bypasses and two positive controls successfully.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| Candidate recognizer | 259/260 (99.62%) | 95/98 (96.94%) |
| Offline recognition evaluator | 296/304 (97.37%) | 103/112 (91.96%) |
| All EERE modules | 2,565/2,571 (99.77%) | 964/976 (98.77%) |
| All evaluation modules | 1,553/1,569 (98.98%) | 483/500 (96.60%) |

Ruff lint, formatting for 66 files, and tracked and untracked whitespace checks passed. The repository-local Windows cache stayed absent, all six existing worker directories retained their metadata, and no P1 coverage artifacts remained. The production K1/K2/K3 and pending K7 code/test hashes match the start of the turn. The earlier log content is byte-for-byte preserved. Only the four authorized G3 files and this append changed. HEAD is 4a9aa12a1707a673d2c7a31c0748f459542ddfa1 with an empty index. Awaiting re-audit approval.

### K1-G3 context recognition and concrete manifest validation

- **Clause boundary root cause and correction.** Punctuation was treated as evidence that a request could stand alone. Ek question mark se scope khatam hona prove nahi hota. For example, two questions followed by a shared environment clarification form one governed block. The scanner preserves quote and bracket levels and only splits soft joins when each resulting request is complete. The context pass holds complete requests until it determines whether adjacent text is independent. When a qualifier or directive has uncertain scope, it withholds the pending group and records a boundary abstention. It resumes after a clearly local bracketed adjunct with an explicit semicolon, or handles a separate complete request as a context break. A top-level negative directive with a colon protects the questions in that block. Earlier independent requests are retained. Ye approach false positives kam karti hai, lekin kuch valid paraphrases bhi abstain kar sakti hain. Production K1 and K3 replay code remain unchanged.
- **Manifest root cause and correction.** Subclass caller data could report a trusted fingerprint through an overridden property. Gate ab exact concrete record aur field types check karta hai. It reconstructs frozen records, including fresh validated queries, revisions and locations. It computes the canonical digest directly from that snapshot, compares it with the reviewer's registered pin, and passes the same snapshot's cases and labels to both scoring arms. For example, a substituted label with a recomputed digest still disagrees with the previously registered pin. Copying and hashing use space and time proportional to manifest size, plus the existing canonical serialization and scoring work. Both clause passes keep work over the input and recognized fragments separate from evidence replay and scoring.
- **Trust boundary.** Registrations belong to the reviewer-controlled evaluator deployment. The production registry is empty and fails closed. Synthetic registrations exercised the gate without authorizing any real dataset. This boundary assumes control over deployment and excludes arbitrary Python execution or code modification in that process.
- **Verification.** Python 3.11.9 offline passed 203 focused tests and 1,807 repository tests (1,784 retained plus 23 new) in 76.73 seconds for the full run. Zero failed, skipped, xfailed or deselected. Both test commands and coverage extraction exited 0. A separate in-memory probe passed eight clause controls and six manifest controls, including unsupported directives, shared qualifiers, independent requests, a spoofed fingerprint property, a nested revision subclass, altered labels and an unregistered dataset ID. Ruff lint, formatting for 66 files and whitespace checks passed.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| Candidate recognizer | 293/295 (99.32%) | 107/110 (97.27%) |
| Offline recognition evaluator | 328/336 (97.62%) | 109/118 (92.37%) |
| All EERE modules | 2,599/2,606 (99.73%) | 976/988 (98.79%) |
| All evaluation modules | 1,585/1,601 (99.00%) | 489/506 (96.64%) |

Remaining uncovered recognizer paths include a malformed annotation fallback, equivalent normalized keys sharing the same span and an empty-fragment defensive guard downstream of the context pass. Evaluator gaps include individual invalid gold and replay inputs, unsupported version and split guards, a matching traversal revisit, and guards for an incorrectly provisioned protocol or wrong arm versions. The spoofing and snapshot paths are exercised directly. The protected production and K7 hashes matched, the index remained empty, and the repository had no new cache artifacts or leaked worker directories. Six pre-existing worker directories were preserved. Awaiting re-audit approval.

### K1-G3 scoped restart and full evaluator input validation

- **Context root cause.** A loosely matched parenthetical adjunct followed by a semicolon released later questions even when its scope was shared. Ab punctuation alone se restart nahi hota. The candidate keeps the context pending and allows the narrow restart only after one runtime request, a bracketed local modifier with one named scope, an explicit semicolon, and a distinct complete static definition request. Scope references and attached qualifiers cannot establish a local boundary. The next runtime request may inherit the same environment or timing restriction, so that group abstains. Standalone unsupported speech acts also require a complete bounded object or quotation. Existing v1 routing and known positive replay cases are unchanged. The rule intentionally trades recall for safer abstention on unsupported scopes.
- **Evaluator root cause.** Normal dataclass equality delegated to a prediction subtype, and scoring then read the original caller-owned record. Similar dispatch surfaces existed in nested records and public input collections. Single-case comparison, development aggregation, and registered evaluation now validate concrete cases, labels, predictions, abstentions, revisions, files, locations, identifiers, and container types before invoking the recognizer. Shared objects are rebuilt using their own validators. Replay then compares ordered canonical primitive fields and scores only the records emitted by the replay. Duplicate emissions use the replayed record at the original position. They increase the emitted denominator and yield at most one matching credit. Gold labels stay outside recognizer inputs.
- **Related public entry points.** The general batch scorer reports development results. Registered blind scoring routes through the reviewer-controlled gate, which verifies its immutable manifest pin and scores both arms using the same detached public inputs. A direct caller does not get to select the registered scoring path by choosing the blind split enum. The production registry remains empty. Synthetic tests model a reviewer-controlled deployment. Manifest pins and replay cannot protect a process whose code or deployment is controlled by the caller. Pinned source metadata is validated for consistency. Git snapshot authenticity remains the trusted input producer's responsibility.
- **Compatibility check.** The first focused run exposed a supported anchor call site that supplies a built-in tuple iterator. The constructor now consumes that concrete iterator once into a validated tuple. Arbitrary iterators, mapping subclasses, and mapping proxies over caller-supplied maps are outside the evaluator input contract. No production caller, shared schema, or K1/K3 file changed.
- **Cost.** The added validation, detachment, and canonical duplicate replay comparison are linear in the submitted records, anchors, and input file metadata per call, plus the existing recognizer replay and one-to-one matching costs. The scoring passes do not call a prediction fingerprint or caller equality operator.
- **Verification.** Windows Python 3.11.9 passed 235 focused and 1,839 full offline tests in 75.39 seconds for the full run. The 1,807-test baseline is retained with 32 added regressions. Zero failures, skips, xfails, or deselections. Eight fresh clause probes and ten fresh evaluator probes passed using synthetic in-memory data. Ruff lint, formatting for 66 files, coverage extraction, and Git whitespace checks passed.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| Candidate recognizer | 312/314 | 115/118 |
| Recognition evaluator | 399/409 | 115/126 |
| All EERE | 2,618/2,625 | 984/996 |
| All evaluation | 1,656/1,674 | 495/514 |

Remaining coverage gaps include defensive empty-fragment handling, equivalent normalized anchors, invalid gold and replay metadata, the duplicate row and mismatched arm guards, and a matching revisit branch. The recognized shared-scope escape, dispatch bypass, unauthorized blind scoring path, and retained duplicate penalty are exercised directly. Only the authorized four G3 files and this append changed. The protected K1/K3 files and pending K7 hashes matched, the index remained empty, prior log bytes were preserved, and no new cache, coverage, or worker artifacts remained. Awaiting re-audit approval.

### K1-G3 forward directive scope and canonical evaluator semantics

- **Directive scope.** The prior negative-prefix check released earlier requests whenever a colon appeared. Ab pehle poora header aur uska scope check hota hai. A bounded negative command must have a complete forward complement. The recognizer holds earlier requests through the full context, including otherwise independent speech acts, and releases them only when the complement consists of complete requests with no backward clarification or overlapping intent and subject. The overlap check includes Unicode-equivalent spellings and open same-intent references. Backward directives, reused requests, malformed clauses, and unknown qualifiers result in abstention. Positive controls preserve unrelated earlier requests and the recognized v1 and K3 replay behavior. An initial regression assertion was tightened to expect the existing malformed-clause diagnostic for an unclosed parenthesis.
- **Canonical enum membership.** Concrete type checks already blocked subclasses, but a new string-backed object of the exact enum type could serialize with the registered digest while failing an identity check in scoring. Evaluator inputs now require actual declared enum members by identity. This covers the case split and stratum, public scoring split, gold and predicted obligation kinds, anchor kinds, and abstention reasons. Manifest sealing validates a detached snapshot, and the gate still recomputes the digest without dispatching a caller property. The synthetic controls exercised valid registered scoring and confirmed that a counterfeit member cannot reuse the same pin. Replay, canonical comparison, and duplicate emission penalties remain intact.
- **Adjacent serialization check.** The fresh audit found that ASCII-escaped JSON gives a supplementary Unicode scalar and the corresponding raw surrogate pair the same serialized spelling. They can compare differently as case IDs. The evaluator now validates Unicode scalar strings on ingress and sealing, keeping existing canonical bytes for valid strings. A registered synthetic positive case with a supplementary identifier passed, and a raw surrogate alias with the same low-level digest was rejected before scoring. No real reviewer dataset or registration was used.
- **Boundaries and cost.** The recognizer intentionally abstains where directive, qualifier, or reference scope stays open. Context buffering, the bounded complement scan, and recording preceding subject keys add linear work and storage in query and request size. Unicode validation adds linear work in string bytes. Declared enum membership checks have a fixed bound for each protocol enum. The trusted deployment still owns the evaluator code, registration, and authentic pinned input maps.
- **Acceptance results.** Windows Python 3.11.9 passed 261 focused and 1,865 full offline tests. The full run took 75.35 seconds and retained the 1,839-test baseline with 26 new cases. There were zero failures, skips, xfails, or deselections. Fresh in-memory verification passed 13 clause, 12 evaluator, and four additional Unicode controls. The previously closed identity, anchor, replay, population, matching, and label-isolation regressions remain green. Ruff lint, formatting for 66 files, coverage extraction, and Git whitespace checks passed.

| Coverage scope | Statements | Branches |
| --- | ---: | ---: |
| Candidate recognizer | 342/345 | 134/138 |
| Recognition evaluator | 410/420 | 119/130 |
| All EERE | 2,648/2,656 | 1,003/1,016 |
| All evaluation | 1,667/1,685 | 499/518 |

Same-task acceptance verdict is APPROVED for G3 implementation and synthetic validation. Only the authorized four G3 files and this append changed. Existing log bytes, protected K1/K3 files, pending K7 hashes, HEAD, and the empty index were preserved. No new repository cache, coverage, or worker artifacts remained. No default change or G4 implementation was started.
