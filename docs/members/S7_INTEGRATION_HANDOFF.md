# S7.1 - Integration handoff and fixture specification

Owner: Subrat Das, `feature/knowledge-graph`. Status: documentation milestone complete; ready for centralized review. Consumer review is not claimed by this document.

## Baseline, evidence and scope

Implementation baseline: commit `7e454ae08da8ce7f0809b257952c155e44e52796`, tree `58b2f7ea6b2cad5620ce207569051feda876fc1c`, 185 committed paths. Source anchors and signatures below refer to that commit, not a moving branch. An analyzed repository revision is a separate input; it must never be substituted with this implementation commit automatically.

The existing external S7.0 architecture and approved S7.0A supplement remain unchanged. S7.1 creates this handoff and appends the scoped owner log only. There is no new fixture generator, production API, adapter or executable integration test. Existing source and test modules are inspected as text; analyzed fixture code is never executed or imported.

Reuse JI.1's approved **4,572 distinct passing tests**, including the 12 K2.V2.6 cases. No new test execution or full regression is claimed. The historical 1,261 compatibility/interoperability, 3,130 D5 and 2,566 S6 counts remain separate evidence and are not added to 4,572. Existing tests establish the current component boundaries, not an unimplemented S7 producer runner, a new process transport harness or retrieval-quality measurements.

Existing runtime: CPython 3.11.9. The earlier ENV-01 launcher failure was sandbox-specific; read-only execution outside that sandbox verified the existing interpreter. No environment repair, package installation, lockfile change or model/service is required for this documentation milestone. Keep the real `.env` unopened.

## Requirements and ownership

| Requirement | Handoff commitment | Owner and acceptance boundary |
|---|---|---|
| R1 reconstructible output | Canonical graph evidence, strict decode, independent receiver rebuild | Subrat; future cross-process S7.3 demonstration |
| R2 small versioned export | Existing graph-evidence/1 records, exact source mapping and ordered occurrences | Subrat; no second wire schema or persistence backend |
| R3 retrieval examples | Same native trace with separate B3/B4 selection | Dinesh owns retrieval; Subrat supplies source and event examples; S7.4 owner review |
| R4 source/guard anchors | Exact physical fragments and independent V2 intake | Kamlesh owns judgments; Subrat supplies anchors; S7.5 owner review |
| R5 validate after load | Reference/digest checks plus independently authorized replay | Subrat codec/S6; Kamlesh independently issues EERE admission |
| R6 conditional storage | Propose a backend only against a measured shortfall | No storage/dependency work now; later team approval |
| R7 multi-file handoff | Cross-file definitions stay at the same repository revision | Subrat producer; Dinesh and Kamlesh consumer checks |
| R8 adverse identities | Wrong revision/backing records reject; parallel occurrences and alternatives survive | Every producer/consumer validates its boundary |
| R9 billing recovery | Lines 2-4 supply guards; missing runtime remains explicit | Subrat source, Dinesh retrieval/generation, Kamlesh verification/recovery |
| R10 time/size | Measure named fixtures and separate stage costs | Future S7.6; no new measurement or capacity claim here |
| R11 authorized source | Trusted root chooses repository, full revision, implementation/config and export policy | Subrat orchestration; artifact/request cannot authorize itself |
| R12 reproducible examples | Pin inputs, source anchors, expected values, limits and actual checks | This document and append-only owner log; consumer approval remains external |

Shared schemas, configuration, common integration tests and project memory are team-owned on `develop`. S7.1 does not edit them. Dinesh owns `src/retrieval/`, `src/embeddings/`, `src/generation/`; Kamlesh owns `src/eere/`, `src/evaluation/`. Their implementations remain unchanged.

## Published data flow and contracts

### Historical source reconstruction and S5 production

Use `verify_snapshot`, `discover_python_entries`, `read_python_blob` and `ingest_snapshot` from `src/ingestion/snapshot.py` with the caller-authorized `allowed_root`, full `CommitRef` and explicit policies. These APIs inspect Git tree/blob content at the pin. A later HEAD, staged modification, dirty file or untracked source must not replace it. Discovery/size/encoding/parser skips and rejections remain explicit; a skipped file is not an inferred empty source.

`IngestionResult` retains revision, versioned files, exact decoded source, original byte statistics and skips. Preserve BOM/encoding provenance and physical LF/CRLF/CR terminators; original accepted-byte counts cannot be reconstructed from UTF-8 text length. `read_source_span` uses one-based inclusive lines and keeps the original selected terminators. File IDs preserve repository ID, full commit and exact case-sensitive POSIX path.

The established composition is ingestion -> parse -> symbols/imports/calls -> module index and static resolvers -> dependency consolidation -> condition extraction/association -> nodes/relationships -> graph snapshot -> `build_graph_evidence_v1(snapshot, parsed, producer_config=...)`. Pair the source, parse and graph from the same invocation and effective configuration. Existing composition examples are `tests/integration/test_graph_traversal_pipeline.py::_runner` and the builder test helpers; production must not import test helpers.

`ProducerConfigV1` records supported producer policy versions, implementation commit, actual parser runtime, ingestion/parsing/condition policies and module roots. `AuthorizedProducerPlanV1` fields are `repository_path`, `revision`, `producer_config`. `AuthorizedProducerRunnerV1` is an existing callable protocol; a generic S7 factory implementing it is **not yet published**. Captured root policy must come from the trusted caller, not decoded evidence.

`canonical_graph_evidence_v1` produces canonical bytes. `decode_graph_evidence_v1` returns `UntrustedGraphEvidenceV1`. `validate_replayed_graph_evidence_v1(candidate, independently_rebuilt=...)` compares complete canonical content and returns the independently rebuilt graph. A parseable identity, valid digest or identical fingerprint proves neither source authorization nor semantic support. Preserve the existing graph contract and fingerprint domain; graph fingerprints and SHA-256 of JSON files are different values.

### S6 admission, index, traversal and joins

The root selects the plan/runner and creates a `TrustedAdmissionAuthorityV1`. `run_authorized_producer_v1` invokes the approved runner and returns an owned `AuthorizedProducerRunV1`; `get_producer_output_v1` permits trusted root sharing of the immutable graph, not consumer admission. Open a bounded scope, then use local admission or complete replay admission with a fresh authorized producer receipt.

`ArtifactBindingV1` includes revision, `codeveridra.graph-evidence/1`, `codeveridra.graph-evidence.sha256/1` and fingerprint. Validate that entire binding. Build the native guard-free adjacency index with explicit `IndexLimitsV1`, then call bounded BFS/neighborhood expansion, DFS or minimum-hop search with the published policy/budget. DFS supports shallower reopening; it is not all-path enumeration. A minimum-hop witness is a static, bounded topology result, not observed runtime reachability.

The D5 pair uses one original issued traversal. `TraversalEventRefV1(original_result, step_ordinal)` joins the exact event through `get_traversal_event_site_v1` / `get_traversal_event_evidence_v1`; equal-value copies are not issuance. A structurally compatible `TraversalChoiceV1` alone is not proof that a choice occurred in that trace.

### Native D5 pair

`retrieve_native_pair` consumes borrowed authority/receipt, expected binding, optional decoded candidate, query, native seeds, a tuple of existing `CodeChunk` objects, scope/index limits, traversal policy/budget and nonnegative exact-integer selection budget. It returns `NativeD5Handoff(version="d5.native-pair/2")` only after validation and successful owned-resource cleanup.

The same traversal supplies both selections. B3 receives only the detached common buckets/events; no authority, graph, guard state or evidence callback is part of its selector input. B4 separately obtains authorized exact-event guard evidence and uses its guard input. Never first select guard-directed spans and strip guard fields to call the result B3. Natural guard overlap in a predeclared physical chunk is not evidence of guard-directed selection.

The handoff preserves binding, trace summary, native events, occurrence inventory, detached evidence, files/chunk metadata, separate runs and diagnostics. Scorers are `d5.native-b3/2` and `d5.native-b4/2`; run UUIDs must differ. `shared_results` returns B3 then B4 records, with graph method and `raw_score=None`. Empty arms retain run metadata in the handoff even though no result rows exist.

`serialize_native_handoff` exports declared values as UTF-8 JSON. It does not export an S6 live result or admission. Its chunk metadata has ID/location/chunker version, not the full `CodeChunk.text`; retain the validated chunk inventory and source independently. No public native-handoff deserializer is claimed.

### Independent EERE V2

Construct `ReplayAuthorityV2` with independently selected revision, producer config, local/allowed roots and scope. `admit_replayed_graph_v2` accepts decoded untrusted graph evidence, independently rebuilds the producer, compares full content and issues a fresh `ReplayedGraphEvidenceV2`. This authority does not accept S6 receipts, D5 handoffs, fingerprints or caller-supplied graphs as credentials. Its rebuild retains private replay-local condition AST associations.

`lookup_occurrence_v2` requires the issued handle, native identity, authority, scope and the exact artifact returned by that admission. An absent valid identity returns `None`; malformed identities and invalid controls reject. Equivalent rebuilt artifacts, foreign authorities, expired/revoked handles and wrong scopes cannot substitute for the bound instance.

Provision `AssertionIntakeV2` into `(registrar, reader)`. Trusted orchestration owns the registrar, independently reviewed assertion/obligation scope and identity history; handlers receive the reader/bound verifier method. Register the exact query, answer version, obligation, proposition, citations, native occurrence and semantic scope before verifying. Registration validates the declared interpretation; it does not make that interpretation semantically true.

`CallTargetVerifierV2.verify_proposition_v2` and `GuardVerifierV2.verify_guard_v2` return `JudgmentV2`, including decision, reason, required/missing spans and supporting IDs. Guard verification checks the full ordered sequence and required citations. V2 does not silently fall back to legacy `verify_guard` / `verify_proposition`. Those legacy APIs and the existing recovery path continue to exist separately.

### Recovery provider mapping and budgets

The existing `recover_search_chunks` callback receives `SearchChunksPlan(scope, row, request, max_hits)` and returns `SearchChunksBatch(scope, request, results, chunks)`. `results` is an ordered tuple of shared retrieval records; `chunks` is a keyed exact `CodeChunk` inventory. The K2.V2.6 `single_arm_batch` function is a **test helper**, not a published production provider.

A future owner-approved provider must echo the exact scope/request, choose one D5 arm by its run ID, retain a valid prefix within `max_hits`, and map exactly the chunk IDs in those rows. Reconstruct/revalidate shared records and their pinned text. Both result count and chunk-map count are bounded by `max_hits`; no extra or misindexed chunk is allowed. `validate_retrieval_runs` checks query/run/scorer/method metadata and unique valid ranking; `validate_chunk` checks the complete physical source span. Concatenating both runs without controlling the response can exceed the EERE hit budget.

Three independent budgets remain distinct: S6 graph exploration, D5 distinct-chunk selection, and EERE response/attempt limits. A new candidate ID is not proof of semantic progress. A valid batch supplies candidates; Kamlesh's review decides support and Dinesh owns generation revisions. Invalid batches yield the existing explicit failure/open result, without a silent retry, candidate review or legacy substitution in the specified K2.V2.6 cases.

## Identity, authority and cleanup rules

| Value | Required preservation / rule |
|---|---|
| File, symbol, chunk, evidence IDs | Preserve exact ordered identity fields, full revision, path spelling and inclusive source ranges. IDs identify records; backing bytes still require validation. |
| Native calls/imports | `(RelationKind, file_id, original per-file ordinal)`. Same line, same target and identical text do not merge occurrences. |
| Native definitions | `(DEFINES, file_id, symbol_id)`; do not replace the symbol component with a dependency ordinal. |
| Candidate ordinal | Original alternative position, including fileless and collapsed-node alternatives; never infer it from a target node or projected list position. |
| Event ordinal | Index within one original issued trace; not a durable occurrence ID or portable capability. |
| Native versus walked endpoints | Retain native source/target separately from reverse walked-from/destination. |
| Coordinates | SourceLocation lines are one-based inclusive; AST/native byte columns are zero-based UTF-8 offsets with an exclusive end. Preserve original Unicode spelling independently of normalized AST identifiers. |
| Guard inventory | Ordered outer-to-inner guards and transition headers; `None` unknown differs from `()` observed-empty. Neither establishes full control-flow coverage. |
| Projection omissions | Preserve native occurrence/alternative and explicit omission reasons. A shared omission is not a missing native topology occurrence. |
| Portable values | Canonical graph/handoff bytes can cross processes; authority, scope, receipt, admission, issued index/trace and private AST associations cannot confer authority across that boundary. |

The trusted root owns S6 authority and producer receipt. Direct owner orchestration acquires scope -> admission -> index -> issued result; retain the result until every B3/B4 join is finished. Release result before index, invalidate admission/close scope as appropriate, then release receipt when no future admission is needed and close authority in a `finally` path. Releasing an index invalidates its results. Releasing a receipt prevents new admissions without automatically revoking existing admissions. Scope/authority closure clears dependent live registries. Preserve unrelated admissions when releasing a single owned item.

The public D5 pair owns and releases its internal scope/index/result; its caller must not re-release those hidden resources or close borrowed authority/receipt early. On failure, cleanup must retain the original exception and report secondary release failures rather than publishing a partial handoff.

EERE owns a separate process/scope registry and TTL. Retain live handles during review; invalidate intake entries and revoke replay handles under their issuing authority when done; expiry and reader/registrar cleanup follow published APIs. No shared S6/EERE registry, transferable serialized credentials or OS-isolation guarantee is implied. Arbitrary malicious in-process Python code is outside these application trust boundaries.

## Deterministic fixture acceptance specification

This section specifies existing inputs and independent expected observations; it implements no fixture or new test. Static inspection of stored inputs is not a new runtime replay. Subrat owns producer/transport observations, Dinesh retrieval selection, and Kamlesh EERE decisions; shared tests remain centrally owned.

### F1 - Seven-line billing and readable-but-incomplete evidence

Source: `tests/integration/test_shared_contracts.py::BILLING`, `billing_file`, `call`, `chunk`, `initial_evidence`, `recovered` and the shared-contract scenarios. Synthetic repository `synthetic/billing`, revision `1111111111111111111111111111111111111111`, path `billing.py`; this is a record fixture, not a claim that that commit exists in a Git repository.

```python
"def charge(ready, approved):\n    if ready:\n        if approved:\n            send()\n\ndef send():\n    pass\n"
```

Exact LF and final LF; seven physical lines. `charge` covers 1-4; call 4; guards `ready` then `approved` cover headers 2 and 3 with `if_true`; `send` definition 6-7. The line-4 chunk text is exactly twelve spaces followed by `send()\n`, chunker `fixture-lines-v1`. Line-4 evidence is structurally readable but cannot supply either guard; lines 2-4 supply their text. Preserve an explicit unavailable/open runtime obligation because no job execution record is supplied.

Identity oracle: first 32 lowercase hex characters of SHA-256 over compact UTF-8 JSON with `ensure_ascii=False` and separators `(',', ':')`. Arrays are `['file', repo_id, commit, path]`, `['symbol', file_id, kind, qualified_name, start_line]`, `['chunk', file_id, start_line, end_line, chunker_version]`, `['evidence', file_id, start_line, end_line]`. The following constants were independently calculated with standard-library hashing from those fields, without invoking production ID helpers.

| Identity | Expected ID |
|---|---|
| File billing.py | `14d41c2791e264019d509ed6b52d0009` |
| Symbol charge, function, line 1 | `ce8bad4e5389175303e562214e3ca5c4` |
| Symbol send, function, line 6 | `87cc3a0fd2262c49d897bafba9ab03c9` |
| Chunk line 4, fixture-lines-v1 | `6ecb4afbd8c3c8edebcba87fdecc0b5f` |
| SourceEvidence line 4 | `be31fc0181c652c1abf030b8336935f1` |
| SourceEvidence lines 2-4 | `1a9859a4b7b34bcf899cea3fc1fb4098` |

Method/owner: Subrat documents exact strings/ranges/IDs; existing shared validators check source references and bytes; existing synthetic support labels are not a new semantic-performance measurement. Kamlesh owns any real V2 interpretation; this shared fixture does not itself supply V2 admission.

### F2 - Corrected published native pair, nested headers and CRLF

Inputs: the existing `guarded`, `limited` and `alternatives` directories under `tests/fixtures/native_d5/`, with `input.json`, `evidence.json`, `handoff.json` in each. Match the immutable source manifest below before using them. Revision is the synthetic record pin `dependencies` / `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`. Expected fingerprints below belong to these exact producer configurations and synthetic artifacts, not to a newly created real Git history.

| Case | Query UUID; seed file ID | Policy | Traversal budget (depth, nodes, edges, retained steps, seeds); selection |
|---|---|---|---|
| guarded | `699229c0-0e81-4929-acb3-5e9ecb8b62ce`; `2f53f857b7495dd0c53891b1e7a3be97` | `calls / resolved_only / forward` | `(1, 8, 32, 32, 2)`; `2` |
| limited | `8f39b8b1-9ee1-427b-b805-0838d63fd3f9`; `2f53f857b7495dd0c53891b1e7a3be97` | `calls / resolved_only / forward` | `(1, 8, 32, 4, 2)`; `2` |
| alternatives | `07baeb5d-d5f1-44e2-bf75-bcfe9853465b`; `2f53f857b7495dd0c53891b1e7a3be97` | `imports / explore_candidates / forward` | `(1, 8, 32, 32, 2)`; `2` |

Common input query text is `find x`; topology profile `s6-native-endpoints/1`; scope limits `(max_admissions=8, max_indexes=8, max_results=32)`; index limits `(max_nodes=100000, max_records=250000, max_alternatives=500000)`. Exact chunk inventories and expected shared rows remain in each immutable `input.json`.

`guarded` source comes from `tests/retrieval/test_native_handoff.py::GUARDED`: `app.py` has a multiline composed `caf\u00e9` header on lines 2-4 and calls on 5, 6, 8 and 10; `lib.py` is `def send(): pass\n`; `unvisited.py` is retained in the source inventory. Preserve the CRLF app text and LF lib text independently. For the else-body call, two false guards remain ordered, with transition headers `elif other:` then `else:`. The outer transition points to the inner condition identity. Do not collapse unknown context into a known-empty guard sequence.

| Case | Graph artifact fingerprint | Trace / expected ranking |
|---|---|---|
| guarded | `54ca7766c6a84336b4f00ca1e642cdeae9880d321d5d7bcf9ba8cb05d356605f` | depth_scope_exhausted, scope_exhausted=True, retained_steps=5; B3: 1=463f27d51db76865a336889fea2cda4f, 2=c5dd99bbf3e859d505d321c2ce277d4c; B4: 1=463f27d51db76865a336889fea2cda4f, 2=f4852ac34729e8cd321b1fec86ca3dcd |
| limited | `54ca7766c6a84336b4f00ca1e642cdeae9880d321d5d7bcf9ba8cb05d356605f` | resource_limit, scope_exhausted=False, retained_steps=4; B3: 1=463f27d51db76865a336889fea2cda4f, 2=c5dd99bbf3e859d505d321c2ce277d4c; B4: 1=463f27d51db76865a336889fea2cda4f, 2=f4852ac34729e8cd321b1fec86ca3dcd |
| alternatives | `6665f951cdfeffa5d85236cdc5a52fd4ca211d2d49c6c4844a1e676a1036df6a` | depth_scope_exhausted, scope_exhausted=True, retained_steps=4; B3: 1=1ae8d6b0f0179d2a3352758dd0da1466; B4: 1=1ae8d6b0f0179d2a3352758dd0da1466 |

Method/owner: Dinesh's stored input/expected rows and the published K2.V2.6 `published` fixture specify the pair. A future replay reconstructs the same canonical graph and handoff values, allowing only fresh live B3/B4 run UUIDs to replace saved example UUIDs after first checking they differ. Query, binding, event order, seeds, budgets, diagnostics, chunks and scorers remain exact. Fresh UUIDs mean byte-identical entire handoff JSON is not expected across invocations.

### F3 - Historical Git, same-line parallel calls and exact Unicode bytes

Inputs: `tests/eere/test_k2_v2_6_interoperability.py::historical`, `APP`, `LIB`, `historical_pair`, `independent_admission`; also the S6 history fixture in `tests/integration/test_graph_traversal_pipeline.py`. Use the declared strings unchanged:

```python
APP = "from lib import send\r\nif (\r\n    cafe\u0301\r\n):\r\n    \u00e9 = 0; send(); send()\r\nelif other:\r\n    send()\r\nelse:\r\n    send()\r\n"
LIB = "def send(): pass\r\n"
```

The fixture's first temporary Git commit is the authorized analyzed revision; a second commit replaces `app.py` with `newer_only()\n`, and the dirty checkout contains `dirty_only()\n`. Reconstruct the first committed bytes. Its Git SHA/fingerprint is run-derived: record actual values only when an authorized future run creates them; no fixed Git SHA or artifact fingerprint is invented here.

Expected: the two line-5 `send()` calls have distinct native CALLS ordinals 0/1, byte spans `(5,12)-(5,18)` and `(5,20)-(5,26)`, and the same resolved target. Source expression retains decomposed `cafe\u0301`; source header is exactly `if (\r\n    cafe\u0301\r\n):`, span `(2,0)-(4,2)`. The line-9 else call has condition identities `(file_id,0)`, `(file_id,1)`, both `if_false`, with transition lines 6 and 8. The source's multibyte assignment identifier is why byte columns differ from character indexes.

Method/owner: Subrat preserves pinned reconstruction/native coordinates; EERE independently rebuilds the same canonical graph. Existing `test_t01_t02_t03_historical_occurrences_and_independent_issuance` specifies wrong revision, wrong artifact, foreign authority and revoked-handle rejection. Do not execute `APP`/`LIB`; only the existing trusted parser examines them as inert source.

### F4 - Candidate alternatives, unavailable endpoints and native omissions

Input: the existing `alternatives` case uses `app.py = 'import pkg\nimport missing\n'`, empty `one/pkg.py`, empty `two/pkg/leaf.py`, roots `('one','two')`, import traversal and `explore_candidates`.

Expected events in order: `candidates_opened`, `discovered`, `unavailable_endpoint`, `unresolved`; candidate ordinals `[None, 0, 1, None]`. The first three events share the original import occurrence; the last has a different ordinal. Candidate 1 is retained despite null native/walked target; candidate 0 is represented. The uncertain original occurrence is `shared_omitted` with seen events `(0,1,2)`. Do not interpret filelessness, unresolved binding or projection omission as the same condition. Both arms select the existing line-1 import chunk and retain the uncovered line-2 request.

Method/owner: Subrat's native records and Dinesh's diagnostics are the primary values; the existing K2.V2.6 published-events case specifies acceptance. Same-node collapsed alternatives are separately covered by `test_original_candidates_fileless_and_collapsed_ordinal_joins` in the S6 traversal pipeline; preserve original candidate ordinals even when endpoint IDs coincide. Do not attribute that distinct topology to the saved alternatives JSON.

### F5 - Matched traversal, guard isolation and three shortage meanings

Input: same authorized history/query/seeds/limits and declared chunk inventory, selection cap 2. Observe one `expand_neighborhood_v1` invocation, one retained issued result, and both selectors receiving the same common projection. B3 common input fields are exactly `buckets` and `events`; B4 gets the separately projected guard events. Never prove isolation by merely checking the final output lacks guard fields.

Expected: separate run UUIDs and scorer versions, one common binding/trace. `missing_cover` means no supplied window covers a request; `selection_budget_excluded` means a covering window exists but was not selected within the chunk cap. Neither means S6 resource truncation. The limited case stops at exactly four retained steps with `resource_limit`, `stopped_by=('max_retained_steps',)`, `scope_exhausted=False`, and still retains all three link statuses. The guarded case exhausts the chosen depth scope without a resource stop; it does not claim whole-repository reachability.

Method/owner: Dinesh's `test_t05_common_issued_traversal_and_separate_selection` and published pair cases use spies around real components, not replacement retrieval algorithms. Subrat owns trace authenticity and explicit stop semantics. Existing guard-free common data and authorized guard projection remain unchanged.

### F6 - Independent EERE admission and semantic outcomes

Input: F3 canonical graph bytes, separately configured `ReplayAuthorityV2`, fresh EERE admission and `AssertionIntakeV2` registrations for independently reviewed call-target/guard propositions, evidence maps and obligation scopes. S6 and EERE rebuilt graphs have equal canonical content but different object/authority identity.

Expected cases from `test_t06_t07_retrieval_coverage_and_semantic_judgments_are_independent`:

| Reviewed assertion / citations | Expected reason | Interpretation |
|---|---|---|
| Correct `lib.send` target, call citation | `TARGET_CORROBORATED` | Static target support, not execution |
| Correct complete guard assertion, call only | `REQUIRED_CITATION_MISSING`, `INSUFFICIENT` | Missing header span `(2,0)-(4,2)` |
| Correct guard assertion, call plus header | `GUARDS_CORROBORATED` | Reviewed guard sequence supported |
| Incorrect empty guard assertion, both citations | `GUARD_SEQUENCE_MISMATCH` | Complete readable coverage cannot repair a wrong assertion |

Passing a D5 handoff as V2 `graph` must reject; the legacy guard verifier is not invoked. Replacing the branch-condition obligation with runtime-observation must reject this verifier call. Private EERE derivation does not turn static evidence into a last-job observation. A broader control-flow completeness guarantee is not supplied.

Method/owner: Kamlesh owns reviewed semantics, intake and judgments; Dinesh owns which chunks were selected; Subrat supplies exact source/native identities. Tests are synthetic case evidence, not a general semantic accuracy estimate.

### F7 - Recovery response budgets and invalid evidence

Input: the existing `legacy_context` in K2.V2.6, no initial citations, one allowed recovery attempt, and a provider wrapping a real D5 pair. This deliberately exercises the existing **legacy recovery consumer boundary** alongside V2 checks; it is not a V2 recovery coordinator or fallback from a failed V2 verdict.

Expected valid responses: `(b3, max_hits=1)` and `(b4,1)` produce one validated candidate and remain `MISSING`; `(b3,2)` includes the relevant lib definition and is `SATISFIED`, with supporting IDs restricted to the relevant definition evidence. Every response echoes the plan, contains one run and exactly its returned chunks. Both raw D5 arms together exceed these bounded provider responses.

Invalid variants: an extra chunk mapping, wrong pinned chunk text, or combined run results exceeding `max_hits` must each call the provider once, return no accepted batch/candidates/candidate review, and preserve an explicit failure reason (`Chunk search failed or returned invalid evidence`). Do not retry silently, widen the budget, fabricate evidence, switch to a legacy semantic verifier or report satisfaction.

Method/owner: `test_t08_scoped_recovery_consumes_exact_validated_single_run` has three parameterized cases; `test_t08_invalid_batches_fail_without_retry_or_candidate_review` has three. Kamlesh owns acceptance/recovery status, Dinesh future production mapping. The test-only provider is not promoted to production here.

## Immutable fixture source manifest

Paths below are relative to `tests/fixtures/native_d5/` at the baseline commit. SHA-256 is of exact Git blob/file bytes, not an artifact fingerprint. The nine physical fixture files were inspected without rewriting them.

| Path | Bytes | Git blob | SHA-256 |
|---|---:|---|---|
| `guarded/input.json` | 2450 | `cec7367d4bf4cd47b8ee1f47736e694aa33a055d` | `47f464fea871197c792b709b6bfbe860cf85aad9c1abf9a1e020df27ddfe72ca` |
| `guarded/evidence.json` | 22446 | `a0ecfefbaa5a80dc9814c19e59b7cfe924fb3282` | `26348e17fc65c4a328c9220f6083e1c84209744e183e25e513c745bce440d7c6` |
| `guarded/handoff.json` | 26627 | `cb2d2d9bce55d27b2dc3087ee94626291e2d9c2b` | `ab1a352a3746aadd9998885f0d756921ac1e18ead21fa3055735d3ab65ec1a69` |
| `limited/input.json` | 2086 | `677291614438cab1aa65f021ce4782093b398201` | `25cb667f2a91896811eda580f669e586dcbb870bb6c91c63327596372b639ca3` |
| `limited/evidence.json` | 22446 | `a0ecfefbaa5a80dc9814c19e59b7cfe924fb3282` | `26348e17fc65c4a328c9220f6083e1c84209744e183e25e513c745bce440d7c6` |
| `limited/handoff.json` | 19068 | `26dd3a7f184905650c4874fc6ca521063f10c8e9` | `3c85dff846e7b0535108aaf5c07c99abe24bbba532f6b53984c0f56951e23b29` |
| `alternatives/input.json` | 1269 | `b9970ea5cb10610fc9d5b22be28f096b64c40ab8` | `8789cb4a2656124c16d2fb7f948395740b63ab36f0e95ddbb379b1325ff12365` |
| `alternatives/evidence.json` | 6400 | `c60d14309db24d36a06b137ff8adbb62df4caa49` | `dbb2f32b93a14dcc2d1789882fb1b24c47a06a22b07446476809d139752275b8` |
| `alternatives/handoff.json` | 10383 | `22d4ecc4f02ce3bcf852936b9096b5f897eb0610` | `2c328afd12196a2dbdbe0366c4fbcf726d993a537a7ab7e285c244d2f93190f2` |

## Published API signature reference

The following source declarations were normalized through Python's standard-library AST as text: parameter names/order, positional/keyword-only markers, annotations, defaults and return annotations are preserved. `self`/`cls` remain in method declarations; source comments identify the enclosing class. No project module was imported to obtain signatures. Each declaration is checked against the pinned committed source in this documentation verification. These are definitions for reference, not a runnable orchestration script.

### src/ingestion/snapshot.py

<!-- API src/ingestion/snapshot.py::verify_snapshot -->

```python
# verify_snapshot; source line 129
def verify_snapshot(local_root: str | Path, revision: CommitRef, *, allowed_root: str | Path) -> CommitRef: ...
```

<!-- API src/ingestion/snapshot.py::discover_python_entries -->

```python
# discover_python_entries; source line 384
def discover_python_entries(local_root: str | Path, revision: CommitRef, policy: DiscoveryPolicy, *, allowed_root: str | Path) -> DiscoveryResult: ...
```

<!-- API src/ingestion/snapshot.py::read_python_blob -->

```python
# read_python_blob; source line 538
def read_python_blob(local_root: str | Path, revision: CommitRef, entry: PythonEntry, limits: BlobLimits, *, allowed_root: str | Path, remaining_source_bytes: int | None=None) -> DecodedBlob: ...
```

<!-- API src/ingestion/snapshot.py::ingest_snapshot -->

```python
# ingest_snapshot; source line 708
def ingest_snapshot(local_root: str | Path, revision: CommitRef, policy: IngestionPolicy, *, allowed_root: str | Path) -> IngestionResult: ...
```

### src/schemas/repository.py

<!-- API src/schemas/repository.py::read_source_span -->

```python
# read_source_span; source line 88
def read_source_span(location: SourceLocation, revision: CommitRef, *, files: Mapping[SourceID, SourceFile], source_texts: Mapping[SourceID, str]) -> str: ...
```

### src/knowledge_graph/consumer_contract.py

<!-- API src/knowledge_graph/consumer_contract.py::build_graph_evidence_v1 -->

```python
# build_graph_evidence_v1; source line 1949
def build_graph_evidence_v1(snapshot: GraphSnapshot, parsed: SnapshotParseResult, *, producer_config: ProducerConfigV1) -> GraphEvidenceV1: ...
```

<!-- API src/knowledge_graph/consumer_contract.py::canonical_graph_evidence_v1 -->

```python
# canonical_graph_evidence_v1; source line 1961
def canonical_graph_evidence_v1(evidence: GraphEvidenceV1) -> bytes: ...
```

<!-- API src/knowledge_graph/consumer_contract.py::decode_graph_evidence_v1 -->

```python
# decode_graph_evidence_v1; source line 1924
def decode_graph_evidence_v1(payload: bytes) -> UntrustedGraphEvidenceV1: ...
```

<!-- API src/knowledge_graph/consumer_contract.py::validate_replayed_graph_evidence_v1 -->

```python
# validate_replayed_graph_evidence_v1; source line 1931
def validate_replayed_graph_evidence_v1(candidate: UntrustedGraphEvidenceV1, *, independently_rebuilt: GraphEvidenceV1) -> GraphEvidenceV1: ...
```

### src/knowledge_graph/admission.py

<!-- API src/knowledge_graph/admission.py::AuthorizedProducerRunnerV1.__call__ -->

```python
# AuthorizedProducerRunnerV1.__call__; source line 216
def __call__(self, *, plan: AuthorizedProducerPlanV1) -> GraphEvidenceV1: ...
```

<!-- API src/knowledge_graph/admission.py::create_admission_authority_v1 -->

```python
# create_admission_authority_v1; source line 370
def create_admission_authority_v1(*, plan: AuthorizedProducerPlanV1, producer: AuthorizedProducerRunnerV1, limits: AuthorityLimitsV1) -> TrustedAdmissionAuthorityV1: ...
```

<!-- API src/knowledge_graph/admission.py::run_authorized_producer_v1 -->

```python
# run_authorized_producer_v1; source line 394
def run_authorized_producer_v1(authority: TrustedAdmissionAuthorityV1) -> AuthorizedProducerRunV1: ...
```

<!-- API src/knowledge_graph/admission.py::get_producer_output_v1 -->

```python
# get_producer_output_v1; source line 425
def get_producer_output_v1(authority: TrustedAdmissionAuthorityV1, produced: AuthorizedProducerRunV1) -> GraphEvidenceV1: ...
```

<!-- API src/knowledge_graph/admission.py::open_admission_scope_v1 -->

```python
# open_admission_scope_v1; source line 433
def open_admission_scope_v1(authority: TrustedAdmissionAuthorityV1, *, limits: AdmissionScopeLimitsV1) -> AdmissionScopeV1: ...
```

<!-- API src/knowledge_graph/admission.py::admit_local_graph_evidence_v1 -->

```python
# admit_local_graph_evidence_v1; source line 471
def admit_local_graph_evidence_v1(authority: TrustedAdmissionAuthorityV1, scope: AdmissionScopeV1, *, produced: AuthorizedProducerRunV1) -> AdmissionHandleV1: ...
```

<!-- API src/knowledge_graph/admission.py::admit_replayed_graph_evidence_v1 -->

```python
# admit_replayed_graph_evidence_v1; source line 481
def admit_replayed_graph_evidence_v1(authority: TrustedAdmissionAuthorityV1, scope: AdmissionScopeV1, candidate: UntrustedGraphEvidenceV1, *, produced: AuthorizedProducerRunV1) -> AdmissionHandleV1: ...
```

<!-- API src/knowledge_graph/admission.py::lookup_issued_admission_v1 -->

```python
# lookup_issued_admission_v1; source line 533
def lookup_issued_admission_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1, *, expected_binding: ArtifactBindingV1 | None=None) -> AdmissionInfoV1: ...
```

<!-- API src/knowledge_graph/admission.py::get_occurrence_evidence_v1 -->

```python
# get_occurrence_evidence_v1; source line 560
def get_occurrence_evidence_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1, identity: RelationshipIdentity, *, expected_binding: ArtifactBindingV1) -> OccurrenceEvidenceV1 | None: ...
```

<!-- API src/knowledge_graph/admission.py::get_topology_site_v1 -->

```python
# get_topology_site_v1; source line 578
def get_topology_site_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1, identity: RelationshipIdentity, *, expected_binding: ArtifactBindingV1) -> TopologySiteV1 | None: ...
```

<!-- API src/knowledge_graph/admission.py::get_traversal_event_site_v1 -->

```python
# get_traversal_event_site_v1; source line 913
def get_traversal_event_site_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1, event: TraversalEventRefV1, *, expected_binding: ArtifactBindingV1, expected_choice: TraversalChoiceV1 | None=None) -> TraversalEventSiteV1: ...
```

<!-- API src/knowledge_graph/admission.py::get_traversal_event_evidence_v1 -->

```python
# get_traversal_event_evidence_v1; source line 936
def get_traversal_event_evidence_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1, event: TraversalEventRefV1, *, expected_binding: ArtifactBindingV1, expected_choice: TraversalChoiceV1 | None=None) -> TraversalEventEvidenceV1: ...
```

<!-- API src/knowledge_graph/admission.py::release_traversal_result_v1 -->

```python
# release_traversal_result_v1; source line 693
def release_traversal_result_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1, result: TraversalResultV1) -> None: ...
```

<!-- API src/knowledge_graph/admission.py::invalidate_admission_v1 -->

```python
# invalidate_admission_v1; source line 547
def invalidate_admission_v1(scope: AdmissionScopeV1, admission: AdmissionHandleV1) -> None: ...
```

<!-- API src/knowledge_graph/admission.py::close_admission_scope_v1 -->

```python
# close_admission_scope_v1; source line 510
def close_admission_scope_v1(authority: TrustedAdmissionAuthorityV1, scope: AdmissionScopeV1) -> None: ...
```

<!-- API src/knowledge_graph/admission.py::release_producer_run_v1 -->

```python
# release_producer_run_v1; source line 502
def release_producer_run_v1(authority: TrustedAdmissionAuthorityV1, produced: AuthorizedProducerRunV1) -> None: ...
```

<!-- API src/knowledge_graph/admission.py::close_admission_authority_v1 -->

```python
# close_admission_authority_v1; source line 522
def close_admission_authority_v1(authority: TrustedAdmissionAuthorityV1) -> None: ...
```

### src/knowledge_graph/adjacency.py

<!-- API src/knowledge_graph/adjacency.py::build_adjacency_index_v1 -->

```python
# build_adjacency_index_v1; source line 378
def build_adjacency_index_v1(scope: a.AdmissionScopeV1, admission: a.AdmissionHandleV1, *, limits: IndexLimitsV1) -> AdjacencyIndexV1: ...
```

<!-- API src/knowledge_graph/adjacency.py::release_adjacency_index_v1 -->

```python
# release_adjacency_index_v1; source line 410
def release_adjacency_index_v1(scope: a.AdmissionScopeV1, admission: a.AdmissionHandleV1, index: AdjacencyIndexV1) -> None: ...
```

### src/knowledge_graph/traversal.py

<!-- API src/knowledge_graph/traversal.py::breadth_first_v1 -->

```python
# breadth_first_v1; source line 725
def breadth_first_v1(scope: a.AdmissionScopeV1, admission: a.AdmissionHandleV1, index: AdjacencyIndexV1, start: SourceID, *, policy: TraversalPolicyV1, budget: TraversalBudgetV1) -> TraversalResultV1: ...
```

<!-- API src/knowledge_graph/traversal.py::expand_neighborhood_v1 -->

```python
# expand_neighborhood_v1; source line 740
def expand_neighborhood_v1(scope: a.AdmissionScopeV1, admission: a.AdmissionHandleV1, index: AdjacencyIndexV1, seeds: tuple[SourceID, ...], *, policy: TraversalPolicyV1, budget: TraversalBudgetV1) -> TraversalResultV1: ...
```

<!-- API src/knowledge_graph/traversal.py::depth_first_v1 -->

```python
# depth_first_v1; source line 769
def depth_first_v1(scope: a.AdmissionScopeV1, admission: a.AdmissionHandleV1, index: AdjacencyIndexV1, start: SourceID, *, policy: TraversalPolicyV1, budget: TraversalBudgetV1) -> TraversalResultV1: ...
```

<!-- API src/knowledge_graph/traversal.py::minimum_hop_path_v1 -->

```python
# minimum_hop_path_v1; source line 886
def minimum_hop_path_v1(scope: a.AdmissionScopeV1, admission: a.AdmissionHandleV1, index: AdjacencyIndexV1, source: SourceID, target: SourceID, *, policy: TraversalPolicyV1, budget: TraversalBudgetV1) -> ShortestPathResultV1: ...
```

### src/retrieval/native_handoff.py

<!-- API src/retrieval/native_handoff.py::retrieve_native_pair -->

```python
# retrieve_native_pair; source line 63
def retrieve_native_pair(*, authority: TrustedAdmissionAuthorityV1, produced: AuthorizedProducerRunV1, expected_binding: ArtifactBindingV1, candidate: UntrustedGraphEvidenceV1 | None, query: UserQuery, seeds: tuple[SourceID, ...], chunks: tuple[CodeChunk, ...], scope_limits: AdmissionScopeLimitsV1, index_limits: IndexLimitsV1, policy: TraversalPolicyV1, budget: TraversalBudgetV1, selection_budget: int) -> NativeD5Handoff: ...
```

<!-- API src/retrieval/native_handoff.py::shared_results -->

```python
# shared_results; source line 44
def shared_results(handoff: NativeD5Handoff) -> tuple[RetrievalResult, ...]: ...
```

<!-- API src/retrieval/native_handoff.py::serialize_native_handoff -->

```python
# serialize_native_handoff; source line 200
def serialize_native_handoff(handoff: NativeD5Handoff) -> bytes: ...
```

### src/retrieval/native_b3.py

<!-- API src/retrieval/native_b3.py::select_b3_chunks -->

```python
# select_b3_chunks; source line 11
def select_b3_chunks(common: CommonInput, *, selection_budget: int) -> B3SelectionResult: ...
```

### src/retrieval/native_b4.py

<!-- API src/retrieval/native_b4.py::select_b4_chunks -->

```python
# select_b4_chunks; source line 250
def select_b4_chunks(common: CommonInput, guards: GuardInput, *, selection_budget: int) -> B4SelectionResult: ...
```

<!-- API src/retrieval/native_b4.py::select_matched_chunks -->

```python
# select_matched_chunks; source line 264
def select_matched_chunks(common: CommonInput, guards: GuardInput, *, selection_budget: int) -> tuple[B3SelectionResult, B4SelectionResult]: ...
```

### src/schemas/retrieval.py

<!-- API src/schemas/retrieval.py::validate_chunk -->

```python
# validate_chunk; source line 53
def validate_chunk(chunk: CodeChunk, revision: CommitRef, *, files: Mapping[SourceID, SourceFile], source_texts: Mapping[SourceID, str]) -> None: ...
```

<!-- API src/schemas/retrieval.py::validate_retrieval_runs -->

```python
# validate_retrieval_runs; source line 90
def validate_retrieval_runs(results: Iterable[RetrievalResult], *, chunks: Mapping[SourceID, CodeChunk]) -> None: ...
```

### src/eere/replay_v2.py

<!-- API src/eere/replay_v2.py::ReplayAuthorityV2.rebuild -->

```python
# ReplayAuthorityV2.rebuild; source line 252
def rebuild(self) -> GraphEvidenceV1: ...
```

<!-- API src/eere/replay_v2.py::ReplayAuthorityV2.admit_fresh -->

```python
# ReplayAuthorityV2.admit_fresh; source line 257
def admit_fresh(self) -> ReplayedGraphEvidenceV2: ...
```

<!-- API src/eere/replay_v2.py::ReplayAuthorityV2.revoke -->

```python
# ReplayAuthorityV2.revoke; source line 300
def revoke(self, handle: ReplayedGraphEvidenceV2, *, scope: str) -> None: ...
```

<!-- API src/eere/replay_v2.py::ReplayAuthorityV2.admitted_graph -->

```python
# ReplayAuthorityV2.admitted_graph; source line 307
def admitted_graph(self, handle: ReplayedGraphEvidenceV2, *, scope: str) -> GraphEvidenceV1: ...
```

<!-- API src/eere/replay_v2.py::admit_replayed_graph_v2 -->

```python
# admit_replayed_graph_v2; source line 335
def admit_replayed_graph_v2(candidate: UntrustedGraphEvidenceV1, *, authority: ReplayAuthorityV2) -> ReplayedGraphEvidenceV2: ...
```

<!-- API src/eere/replay_v2.py::lookup_occurrence_v2 -->

```python
# lookup_occurrence_v2; source line 362
def lookup_occurrence_v2(handle: ReplayedGraphEvidenceV2, identity: RelationshipIdentity, *, authority: ReplayAuthorityV2, scope: str, artifact: GraphEvidenceV1) -> OccurrenceEvidenceV1 | None: ...
```

### src/eere/verification_v2.py

<!-- API src/eere/verification_v2.py::AssertionIntakeV2.provision -->

```python
# AssertionIntakeV2.provision; source line 577
def provision(cls, authority: ReplayAuthorityV2, *, scope: str, capacity: int=128, ttl_ns: int=300000000000, clock: Callable[[], int]=monotonic_ns) -> tuple[AssertionIntakeV2, AssertionIntakeV2]: ...
```

<!-- API src/eere/verification_v2.py::AssertionIntakeV2.register_reviewed -->

```python
# AssertionIntakeV2.register_reviewed; source line 890
def register_reviewed(self, query: UserQuery, answer: GeneratedAnswer, obligation: EvidenceObligation, review: ReviewedAssertionV2, *, graph: ReplayedGraphEvidenceV2, evidence: Mapping[SourceID, SourceEvidence], reviewed_scope: ReviewedObligationScopeV2 | None, previous_answer: GeneratedAnswer | None=None) -> None: ...
```

<!-- API src/eere/verification_v2.py::AssertionIntakeV2.invalidate -->

```python
# AssertionIntakeV2.invalidate; source line 639
def invalidate(self, graph: ReplayedGraphEvidenceV2) -> int: ...
```

<!-- API src/eere/verification_v2.py::AssertionIntakeV2.cleanup -->

```python
# AssertionIntakeV2.cleanup; source line 634
def cleanup(self) -> int: ...
```

### src/eere/call_target_v2.py

<!-- API src/eere/call_target_v2.py::CallTargetVerifierV2.verify_proposition_v2 -->

```python
# CallTargetVerifierV2.verify_proposition_v2; source line 207
def verify_proposition_v2(self, query: UserQuery, answer: GeneratedAnswer, obligation: EvidenceObligation, proposition: PropositionV2, *, graph: ReplayedGraphEvidenceV2, evidence: Mapping[SourceID, SourceEvidence], previous_answer: GeneratedAnswer | None=None) -> JudgmentV2: ...
```

### src/eere/guard_verification_v2.py

<!-- API src/eere/guard_verification_v2.py::GuardVerifierV2.verify_guard_v2 -->

```python
# GuardVerifierV2.verify_guard_v2; source line 177
def verify_guard_v2(self, query: UserQuery, answer: GeneratedAnswer, obligation: EvidenceObligation, proposition: GuardPropositionV2, *, graph: ReplayedGraphEvidenceV2, evidence: Mapping[SourceID, SourceEvidence], previous_answer: GeneratedAnswer | None=None) -> JudgmentV2: ...
```

### src/eere/recovery.py

<!-- API src/eere/recovery.py::plan_search_chunks -->

```python
# plan_search_chunks; source line 740
def plan_search_chunks(context: RecoveryContext, obligation_id: UUID, *, max_hits: int=8) -> SearchChunksPlan | None: ...
```

<!-- API src/eere/recovery.py::recover_search_chunks -->

```python
# recover_search_chunks; source line 811
def recover_search_chunks(context: RecoveryContext, obligation_id: UUID, *, max_recovery_attempts: int, provider: Callable[[SearchChunksPlan], SearchChunksBatch], max_hits: int=8, history: SuppliedHistory | None=None) -> SearchChunksOutcome: ...
```

## Acceptance, boundaries and next milestone

S7.1 acceptance is documentary: R1-R12 ownership, all signature references, exact fixture inputs/identity constants/file hashes/fingerprints, negative outcomes and lifecycle limits must agree with the baseline source and approved evidence. Subrat authored this specification; no new Dinesh/Kamlesh approval is claimed. Record centralized review disposition separately. Future executable acceptance belongs to separately authorized S7.2+ work, not new tests in this milestone.

The proposed S7.2 `make_authorized_runner_v1(*, allowed_root: str) -> AuthorizedProducerRunnerV1` factory remains absent. `src/knowledge_graph/export.py` and `tests/knowledge_graph/test_export.py` are future proposal paths. S7.2 would compose actual producer components with independently authorized root/effective config, no test-helper imports or new wire format. This document does not implement or authorize it.

D9 remains Dinesh-owned real-model/provider work: no live API, model download, embedding/vector/scorer change, generation-policy change or dependency installation. K7.4 remains Kamlesh-owned evaluation work: no dataset/label/protocol change, pilot activation, ablation or experiment execution. A future S7 engineering time/size measurement is separately approved and is not retrieval-quality evaluation. No code-level compatibility conflict is resolved by changing a published implementation or validator here.

Verification for this milestone consists of read-only opening identity/runtime checks, static signature/fixture/identity checks, exact two-path Git status, preservation hashes, append-prefix validation and whitespace review. The historical 4,572-test baseline remains reused evidence; zero new pytest cases, test runs or performance measurements are claimed. No staging, commit, merge, push or branch switch is part of S7.1. Stop before S7.2.
