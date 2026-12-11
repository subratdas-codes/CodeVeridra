# Dinesh Behera’s development log

## D2 — Offline embeddings

Dinesh approved the manual embedding baseline on `feature/retrieval-pipeline`, starting from commit `c9e55619e6480bcc00702a2ef5294c9da194f2d6` and the uncommitted D1 files. The implementation is in `src/embeddings/encoder.py`. Synthetic fixtures and handoff tests are in `tests/embeddings/test_encoder.py`.

### Encoding decisions

A vector represents one text in a fixed set of coordinates. Dividing by its Euclidean length produces a unit vector. For example, normalizing `[3, 4]` gives `[0.6, 0.8]`. For unit vectors, the dot product equals cosine similarity. Opposite unit vectors have cosine −1. A zero vector has length zero and no defined direction.

`TextEncoder` batches exact input strings and checks that the provider returned a finite, nonzero vector of the advertised dimension for each input. A provider must preserve input order. The wrapper normalizes its rows and pairs each document vector with the original D1 chunk ID and encoder specification. Query encoding uses the same path. A caller chooses the batch size by passing a sequence of chunks.

`fake-blake2b` revision `v1` uses all UTF-8 bytes, with no tokenizer, token limit, or truncation. The 16 digest bytes map to 16 signed coordinates and the wrapper applies L2 normalization. The fake supports repeatable integration checks. Its cosine values carry no semantic relevance guarantee. A future model adapter needs a pinned revision and an explicit tokenizer and truncation policy.

### Handoff fixture and measurements

The four-line synthetic billing fixture uses CRLF and has no final newline. D1 produces two chunks covering lines 1–2 and 3–4. D2 returns their IDs in input order. Each batch vector matched single-text encoding exactly. Two fresh Python processes with hash seeds 11 and 73 also matched the parent process exactly.

A separate Windows measurement used the existing Python 3.11.18 environment. D1 split 64 synthetic lines of the form `send(i)\n` into 32 two-line chunks with zero overlap, totaling 566 UTF-8 bytes. After one warm-up, 100 fake encoding batches averaged 0.509 ms per batch using `perf_counter`. One separate batch peaked at 34,976 bytes of traced Python allocations using `tracemalloc`. Both measurements exclude D1, imports, and fixture construction. They describe this small fake-encoder run only.

### Verification

Commands ran from the repository root with the existing virtual environment.

| Command | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest tests/embeddings/test_encoder.py -q --cov=src.embeddings.encoder --cov-report=term-missing` | 43 passed, 98/98 D2 statements covered |
| `.\.venv\Scripts\python.exe -m pytest tests/retrieval/test_chunking.py tests/integration/test_shared_contracts.py -v` | 53 passed, including all 34 D1 and 19 shared integration cases |
| `.\.venv\Scripts\python.exe -m pytest -q --cov=src.config --cov=src.schemas --cov=src.retrieval.chunking --cov=src.embeddings.encoder --cov-report=term-missing` | 415 passed, 584/584 statements across the selected modules |
| `.\.venv\Scripts\ruff.exe check --no-cache src tests` | Passed |
| `.\.venv\Scripts\ruff.exe format --check --no-cache src tests` | 35 files passed |

Ruff formatted the two new Python files before verification. All verification commands above passed on their first run. SHA-256 checks of the D1 implementation and its test file matched their values before D2 work. D3 awaits Dinesh’s approval.

## D3 — Exact vector retrieval

Dinesh approved the in-memory D3 baseline on `feature/retrieval-pipeline` at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. Implementation and synthetic tests are in `src/retrieval/vector_search.py` and `tests/retrieval/test_vector_search.py`. The four uncommitted D1/D2 source and test files retained their original SHA-256 hashes.

### Index and retrieval decisions

`ExactVectorIndex` takes one pinned revision, D2 encoder specification, D2 embedding rows, and the complete corresponding D1 chunks with their source mappings. The constructor calls `validate_chunk` for every chunk and joins the two collections by chunk ID. Duplicate IDs, orphan rows, missing embeddings, and foreign source fail construction. The index keeps its own mappings, so clearing the caller’s collections does not affect subsequent searches.

`search(query, encoder, top_k=...)` requires the query repository and commit to match the validated corpus. Model, revision, dimension, and normalization must agree with the indexed encoder. Document and query vectors must be finite and have unit magnitude within a relative tolerance of `1e-12`. The exact scorer uses D2 cosine directly, with no distance conversion. It compares every vector and breaks exact score ties by ascending chunk ID. A nonempty result carries one fresh run UUID, one-based ranks, the original query ID, and a versioned scorer identifying the encoding space. The shared run validator checks the resulting records.

On the two-file fixture, a query pointing along `[1, 0]` gives two aligned hits at 1, followed by `[3, 4]` at 0.6, a perpendicular hit at 0, and an opposite hit at −1. Reversing embedding insertion order gave the same ranking, including when the cutoff selected just one tied hit. A separate D1 → D2 → D3 test used actual chunking and the offline fake encoder to verify row identity and same-text cosine.

### Storage and limitations

`to_json()` emits the versioned format, repository ID and full commit, encoder specification, and vectors labeled by chunk ID. `from_json()` loads a trusted snapshot against the caller’s expected revision, encoder, and independently supplied pinned chunks and source text. A temporary-file round trip preserved the ranks and scores exactly. The caller owns file storage and artifact authenticity. Validation cannot detect a trusted producer assigning two otherwise valid vectors to each other’s chunk IDs.

This baseline makes one full vector scan per query. Ranking uses Python floating-point scores and resolves exact ties; very close scores can differ through rounding. The D2 fake exercises the handoff and provides no measurement of semantic relevance. Backend selection remains open. FAISS would need an explicit row-to-chunk metadata mapping. ChromaDB can store metadata with the collection. Either adapter would need approval and comparison against the controlled exact baseline.

### Verification

Verification used the existing Python 3.11.18 environment from the repository root.

| Command | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q tests/retrieval/test_vector_search.py --cov=src.retrieval.vector_search --cov-report=term-missing` | 40 passed, 80/80 D3 statements covered |
| `.\.venv\Scripts\python.exe -m pytest tests/retrieval/test_chunking.py tests/embeddings/test_encoder.py tests/integration/test_shared_contracts.py --no-header` | 96 passed, comprising 34 D1, 43 D2 and 19 shared integration cases |
| `.\.venv\Scripts\python.exe -m pytest -q --cov=src.config --cov=src.schemas --cov=src.retrieval.chunking --cov=src.embeddings.encoder --cov=src.retrieval.vector_search --cov-report=term-missing` | 455 passed, 664/664 statements in the selected modules |
| `.\.venv\Scripts\ruff.exe check --no-cache src tests` | Passed after marking the test encoder’s shared direction table as a class variable to address RUF012 |
| `.\.venv\Scripts\ruff.exe format --check --no-cache src tests` | 37 files passed |

D3 is complete. Further retrieval milestones and external backend work await separate approval.

## D4 — BM25 and hybrid retrieval

Dinesh approved the offline hybrid baseline on `feature/retrieval-pipeline` at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The implementation is in `src/retrieval/hybrid.py` and its tests are in `tests/retrieval/test_hybrid.py`.

### Tokenization and BM25

The tokenizer keeps the original identifier, its case-folded spelling, and distinct case-folded components from underscores, ASCII case transitions, acronym boundaries, and letter/digit transitions. For example, `sendInvoice` contributes `sendInvoice`, `sendinvoice`, `send`, and `invoice`. Each term counts once per occurrence of that identifier. A later occurrence contributes again. Keywords, numbers, and selected code operators such as `!=`, `->`, and `::` are searchable. This is lexical tokenization over decoded text, including comments and strings. It performs no parsing.

`BM25Index` validates each chunk against the supplied repository and commit and records its token count and term frequencies. A query contributes once per distinct term. For a term occurring in `df` of `N` chunks, inverse document frequency is `log(1 + (N - df + 0.5) / (df + 0.5))`. Document length includes the identifier components. The chosen baseline uses `k1=1.2` for diminishing returns from repeated terms and `b=0.75` for partial length normalization. Both parameters are configurable. The three-chunk fixture verifies the frequency and length factors independently, including a rare term found in just one chunk.

### Hybrid handoff

`hybrid_search` retrieves up to `top_k` hits each from BM25 and the existing D3 exact vector index. It returns both original rankings and up to `top_k` fused results. The default depth of 5 matches shared settings. All three nonempty runs retain the query ID and have distinct run UUIDs. Empty lists carry no per-hit metadata. The shared query contract rejects blank text. A nonblank query with no indexed lexical terms can still receive vector hits.

Reciprocal Rank Fusion adds `1 / (rrf_k + rank)` for each input list containing the chunk. The chosen baseline constant of 60 gives neighboring ranks similar weights and rewards presence in both lists. The hand calculation puts a hit ranked second and first at `1/62 + 1/61`, ahead of a hit appearing only at rank one. Increasing that single-list hit’s BM25 score from 10 to `1e200` left all fused scores unchanged. Equal output scores are ordered by ascending chunk ID.

Standalone fusion accepts one BM25 run and one cosine run, including empty lists and pages with gaps. It uses the declared one-based ranks. Input records must resolve to the validated corpus, match the query and method, and satisfy shared per-run uniqueness and metadata checks. A foreign query snapshot or a foreign chunk ID fails validation. The D1-to-D4 test also compares the vector results with a direct D3 search.

### Verification and limitations

Commands ran from the repository root using the existing Python 3.11.18 virtual environment.

| Check | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q tests/retrieval/test_hybrid.py --cov=src.retrieval.hybrid --cov-report=term-missing` | 50 passed, 97/97 D4 statements covered |
| `.\.venv\Scripts\python.exe -m pytest --no-header tests/retrieval/test_chunking.py tests/embeddings/test_encoder.py tests/retrieval/test_vector_search.py tests/integration/test_shared_contracts.py` | 136 passed, including all 19 shared integration cases |
| `.\.venv\Scripts\python.exe -m pytest -q --cov=src.config --cov=src.schemas --cov=src.retrieval.chunking --cov=src.embeddings.encoder --cov=src.retrieval.vector_search --cov=src.retrieval.hybrid --cov-report=term-missing` | 505 passed, 761/761 statements covered across the selected modules |
| `.\.venv\Scripts\ruff.exe check --no-cache src tests` | Passed after replacing two test-fixture dictionary constructors with literals to resolve C408 |
| `.\.venv\Scripts\ruff.exe format --check --no-cache src tests` | 39 files passed |
| SHA-256 comparison of all six D1–D3 source and test files | All matched their pre-D4 hashes |

The operator vocabulary is selective and the camel-case splitter uses ASCII case boundaries. Hybrid fusion can only return chunks present in its candidate lists. The synthetic fixtures verify ranking arithmetic and contracts; real-repository relevance and the best parameter values require labeled queries. D4 is complete. D5 awaits separate approval.

## D5 — Graph retrieval

Dinesh approved bounded expansion on `feature/retrieval-pipeline` at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The implementation is in `src/retrieval/graph_search.py`. Synthetic contract and handoff tests are in `tests/retrieval/test_graph_search.py`.

### Traversal and provenance

`GraphRetriever` accepts a single pinned revision, existing D1 chunks, decoded source, and Member 1’s node, symbol, and ordered relationship records. It calls the shared chunk, node, and relationship validators. It checks every supplied node’s repository and commit, including disconnected nodes. Seed IDs must resolve in the validated corpus and belong to one run for the supplied query. The query must name the same snapshot.

Seeds enter in rank order. A seed overlapping a call or import site expands that occurrence first. A definition header can also anchor incoming and outgoing relationships. With no direct sites, overlapping symbols are considered shortest span first, then starting line and symbol ID. Breadth-first expansion preserves the producer’s occurrence order within each adjacency list. Traversing an incoming edge leaves the relationship’s source and target intact. Uncertain and unresolved occurrences retain their site, guards, and resolution metadata and terminate that path. Candidate IDs are available for inspection. Only a resolved endpoint permits another hop.

The chosen baseline starts from at most 5 seeds and visits 1 hop by default. Each seed or expanded occurrence can admit 4 new occurrences, with 16 visits allowed overall. These limits are independently configurable. Zero disables the corresponding expansion. The default output limit is 5 chunks. Marking each occurrence position when enqueuing keeps self-calls, cycles, and convergent paths finite. The first discovery supplies the parent occurrence and originating seed. Equal same-line relationship records at different producer positions remain distinct. The output deduplicates chunk IDs across paths.

For each visited occurrence, ranking first considers a single existing chunk covering its guards and site together. Then it considers individual guard spans in producer order, the occurrence site, and the first lines of source and resolved target symbols. The smallest fully covering chunk wins, with ties broken by start line then chunk ID. Missing individual spans are recorded with a null chunk ID. The separate graph run uses the original query ID, a fresh run UUID, one-based ranks, and no numerical score.

### Handoff and limits of the evidence

In the D1-to-D5 test, D4’s fused top hit was the exact line-4 call to `send_invoice()`. D5 returned the existing chunks for outer guard `ready` on line 2, inner guard `approved` on line 3, the call on line 4, then the caller and callee definition headers. A separate overlapping-window test put a chunk spanning lines 2–4 first. This establishes static source context. The fixture supplies no runtime observation.

The shared `RetrievalResult` carries the ranked chunk. D5’s local `GraphExpansion.steps` carries the seed, discovery path, original typed occurrence, and span-to-chunk mappings. Consumers needing direction, uncertainty, or guard order must retain those steps alongside the hits. Line-only records depend on Member 1’s occurrence order to distinguish repeated same-line calls. Traversal limits can exclude useful paths. A single guard split across chunks is reported as unmapped unless an existing chunk covers the whole guard.

Member 1’s ingestion, parsing, and knowledge-graph packages contain only package markers in this checkout. Real-repository integration awaits their pinned, source-backed graph and traversal interface. The manual traversal consumes the shared records directly and trusts Member 1 for lexical ownership, guard expressions and ordering, and static target resolution. Source matching scans the chunks of the relevant file; large-graph performance and retrieval quality remain unmeasured.

### Verification

Commands ran in the existing Python 3.11.18 environment from the repository root.

| Check | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q tests/retrieval/test_graph_search.py --cov=src.retrieval.graph_search --cov-report=term-missing` | 21 passed, 142/142 D5 statements covered |
| `.\.venv\Scripts\python.exe -m pytest -q tests/integration/test_shared_contracts.py` | 19 passed |
| `.\.venv\Scripts\python.exe -m pytest -q --cov=src.config --cov=src.schemas --cov=src.embeddings --cov=src.retrieval --cov-report=term-missing` | 526 passed, 903/903 statements across the selected packages |
| `.\.venv\Scripts\ruff.exe check --no-cache src tests` | Passed after Ruff corrected import-block formatting in the new test module (I001) |
| `.\.venv\Scripts\ruff.exe format --check --no-cache src tests` | 41 files passed |
| SHA-256 comparison of eight D1–D4 source and test files | All matched their pre-D5 hashes |

D5 is complete. D6 awaits Dinesh’s approval.

## D6 — Offline reranking

Dinesh approved reranking on `feature/retrieval-pipeline` at `c9e55619e6480bcc00702a2ef5294c9da194f2d6`. The implementation is in `src/retrieval/rerank.py`. Controlled-score tests and the D1-to-D6 handoff are in `tests/retrieval/test_rerank.py`.

### Selection, scoring and provenance

`Reranker` checks each chunk’s identity and exact text against its pinned repository and commit. For a request, it validates the query and incoming runs, including hits beyond the cutoff. D4’s fused hits and D5’s graph hits enter the pool in upstream rank order, with the fused hit first at equal ranks. The first occurrence of each chunk ID determines its shortlist position. The default of 10 unique candidates gives each source room to contribute while bounding pair scoring. The output limit defaults to 5, matching the shared top-k default.

A replaceable `PairScorer` declares its name and version and returns one finite number for each query–chunk pair, in input order. The fake counts distinct matching D4 tokens. D6 validates the batch size and rejects nonnumeric, boolean, nonfinite, and unrepresentable scores. It accepts negative scores and scores above one. Higher scores rank first and equal scores retain shortlist order. An empty shortlist bypasses the scorer.

Every nonempty output is a new, one-based `reranker` run. `RerankOutcome` retains the original shortlist IDs and references to the complete hybrid and graph outputs. D6 checks graph seed identities, source locations, chunk coverage, and the relationship’s resolution fields. The original graph steps carry the caller, candidates, ordered conditions, and any unmapped spans through the handoff. Static graph interpretation still belongs to D5 and its producer.

Adapters own their deadlines. A reported timeout or operational error (`OSError` or `RuntimeError`) selects the versioned baseline scorer, which assigns `1 / shortlist_position` and preserves the original order. The outcome records the attempted scorer and exception type. A malformed returned score batch raises a validation error before any result is returned.

### Guard fixture and measurement

For the query `ready approved send_invoice`, the offline hybrid index searched single-line D1 chunks. D5 supplied an additional D1 window covering lines 2–4, including both guards and the call. Seven distinct candidates reached D6.

| Candidate | Shortlist position | Reranked position | Fake score |
| --- | ---: | ---: | ---: |
| Line 4, call to `send_invoice()` | 1 | 2 | 3 |
| Lines 2–4, `if ready`, `if approved`, and the call | 2 | 1 | 5 |
| Line 5, definition of `send_invoice` | 5 | 3 | 3 |

The fixture’s relevance criterion is full coverage of both guards and the call. The five matching tokens are `ready`, `approved`, `send_invoice`, `send`, and `invoice`. Separate controlled scores verify the ordering independently of tokenization or embedding quality. After one warm-up, 100 calls to `rerank` on this fixture had a median latency of 0.314 ms using `perf_counter_ns` on Windows with Python 3.11.18. This includes D6 handoff checks and excludes upstream retrieval and corpus construction. Real-repository relevance, human-label comparisons, and cross-encoder latency remain unmeasured.

### Verification

| Command or check | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q tests/retrieval/test_rerank.py --cov=src.retrieval.rerank --cov-report=term-missing` | 48 passed, 115/115 D6 statements covered |
| `.\.venv\Scripts\python.exe -m pytest -q tests/integration/test_shared_contracts.py` | 19 passed |
| `.\.venv\Scripts\python.exe -m pytest -q --cov=src.config --cov=src.schemas --cov=src.embeddings --cov=src.retrieval --cov-report=term-missing` | 574 passed, 1,018/1,018 statements across the selected packages |
| `.\.venv\Scripts\ruff.exe check --no-cache src tests` and `.\.venv\Scripts\ruff.exe format --check --no-cache src tests` | Both passed, 43 files formatted correctly |
| SHA-256 comparison of all ten D1–D5 source and test files | All matched their pre-D6 hashes |

During verification, Ruff flagged a broad exception handler (BLE001). The scorer boundary now catches the documented operational exceptions. A malformed-method fixture initially produced a serialization warning; using the graph method enum exercises the intended mismatch cleanly. A separate unmapped-guard case exercised the remaining uncovered path.

D6 is complete. D7 awaits Dinesh’s approval.

## D7 — Offline answer generation

D7 adds `src/generation/answers.py` and `tests/generation/test_answers.py` on `feature/retrieval-pipeline`. The context assembler visits a single D6 run in ascending rank order. It checks chunk identity, revision and exact text against the pinned source. Each selected entry carries its original retrieval hit, case-sensitive path, inclusive span, exact text and a shared `SourceEvidence` ID.

### Context and provider decisions

The caller sets a positive character budget. The five-source default matches D6’s default result count. The budget measures the complete serialized JSON request, including instructions, query, source, escaping and graph metadata. Selection skips a whole source and its associated graph metadata when they exceed the remaining space, then tries the next rank. A budget too small for the instructions and query raises an error. Empty retrieval or a budget that fits only the envelope yields an explicit uncited abstention without calling the provider.

`AnswerProvider.generate(request)` returns a JSON document using the shared `GeneratedAnswer` schema. Prompt version `grounded-source-v1` puts grounding instructions in a separate field from untrusted repository content. Each generation receives a fresh answer ID. The deterministic mock describes the first guarded call for which the selected spans cover the site and every guard. It preserves branch order, polarity and static target uncertainty. A single graph occurrence can supply several cited spans. The result keeps the request and original D6 outcome, including the full D5 discovery steps and span mappings, for downstream inspection.

The response must match the assigned answer and query IDs. Only evidence supplied in this request enters `validate_answer`. Malformed responses and invalid citations raise validation errors. Operational failures such as timeout or quota exhaustion raise `GenerationProviderError` after one attempt. A live adapter would need provider-specific token accounting and deadlines. The mock demonstrates guarded calls only. Member 3 receives claim-level citations, selected evidence and retrieval provenance for semantic support judgments.

### Observed D1–D7 handoff

In the synthetic `synthetic/d7` fixture at commit `aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`, D6 ranks the combined `Billing.py` lines 2–4 first. With one candidate allowed, the mock produced these ordered claims.

| Claim | Evidence IDs |
| --- | --- |
| The call expression send_invoice is guarded by ready (true) then approved (true). | `1303cfc83cada93b2017a560d2087859` |
| No run record was supplied, so whether the call executed is unknown. | Empty |

A separate fixture supplies only line 4 and the graph metadata. The mock reports insufficient source for the guard claim. Other tests cover citations across three separate source spans, ambiguous and unresolved targets, foreign and omitted citations, stale or missing source, duplicate hits, prompt injection text and provider failures.

### Verification

| Check in the existing local environment | Observed result |
| --- | --- |
| `python -m pytest -q tests/generation/test_answers.py --cov=src.generation.answers --cov-report=term-missing` | 48 passed, 132/132 D7 statements covered |
| `python -m pytest -q tests/integration/test_shared_contracts.py` | 19 passed |
| Full pytest suite with coverage of config, schemas, embeddings, retrieval and generation | 622 passed, 1,150/1,150 statements covered |
| `ruff check --no-cache src tests` and `ruff format --check --no-cache src tests` | Both passed, 45 files formatted correctly |
| Pre-D7 SHA-256 fingerprints for the six D1–D6 modules and their six test files | All twelve matched |

D7 is complete. D8 awaits Dinesh’s approval.

## D8 — Member 2 recovery and answer revision

`src/generation/pipeline.py` provides two callbacks on a pinned chunk corpus. `tests/generation/test_pipeline.py` uses the shared billing fixture and the D1–D7 implementations. The published `feature/eere-evaluation` head was `c9e55619e6480bcc00702a2ef5294c9da194f2d6` at inspection. Its `src/eere/` contains only the package initializer. The shared contracts define obligations, attempts, outcomes and validators. A callable Member 3 adapter and a verifier-selected evidence handoff remain to be agreed with Kamlesh.

### Proposed callback agreement

- `targeted_retrieve(query, obligation, action, *, known_evidence, history, max_recovery_attempts, top_k)` executes at most one action chosen by EERE. The return value carries original query and obligation, ranked exact source spans, graph provenance, a shared numbered attempt when an action ran, and a reason when evidence was unavailable. EERE supplies the complete history for that obligation and the records referenced by it. A found ID records a candidate for verification.
- `read_source` ranks existing chunks covering the anchor by shortest span, breaking ties by chunk ID. The returned bounds describe the actual chunk. An uncovered anchor yields an unavailable response. `search_chunks` uses D4 BM25 with the obligation text, scoped to the anchor file when present. `follow_graph` uses D5 at depth one with its bounded fanout, filters to the anchored occurrence and, for a guard request, selects D5’s individual or combined guard spans. Candidate limits apply after deduplication by evidence ID. Different chunker versions can produce the same citable span. Runtime requests always report the absence of a run record.
- The default attempt budget is three with the settings range of zero through ten. The caller should pass its configured limit. A closed outcome, exhausted budget, or repeated action and target stops before another attempt. An empty search records an attempt with zero new IDs. EERE owns persistence, semantic review and the decision to continue or stop after a partial or irrelevant find.
- `revise_answer(prior, provider, *, recoveries, verified_ids, unresolved, max_chars)` takes Kamlesh’s ordered, explicitly selected IDs from the prior request and new candidates. It deduplicates IDs, checks exact text, path, revision, graph mappings and predecessor identity, and gives the D7 provider a structured `grounded-revision-v1` request. The complete serialized request must fit the character budget. An undersized budget fails before generation. Source IDs mentioned only in the predecessor cannot be cited in the revision. The result retains the prior version, recovery responses and source-to-graph mappings.
- A revision has the same query ID and a fresh answer ID. Each unresolved requirement remains visible as an uncited statement. Empty verified context yields explicit uncertainty without a provider call. Malformed output, foreign citations, and operational provider errors fail explicitly. Readability checks and claim-level citation validation are shared. Semantic support and genuine runtime observations require Member 3 and its evidence producers.

### Observed handoff and verification

The initial index contained just the line-4 call `send()` in `billing.py` at commit `1111111111111111111111111111111111111111`. D2–D6 ranked that chunk and the D7 draft cited `be31fc0181c652c1abf030b8336935f1`, leaving guard and runtime questions open. A synthetic branch-condition obligation anchored at line 4 requested graph recovery. D5 returned the exact lines 2–4 with evidence ID `1a9859a4b7b34bcf899cea3fc1fb4098`. The test explicitly selected that span and retained the old citation in the revision context. The mock cited the combined span for “ready (true) then approved (true)” and reported that execution in the last job was unknown. This exercised the shared outcome validator with a synthetic verifier decision.

| Verification in the existing local environment | Observed result |
| --- | --- |
| `python -m pytest -q tests/generation/test_pipeline.py --cov=src.generation.pipeline --cov-report=term-missing` | 38 passed, 211/211 D8 statements |
| `python -m pytest -q tests/integration` | 19 passed |
| Full pytest suite with coverage of config, schemas, embeddings, retrieval and generation | 660 passed, 1,361/1,361 statements |
| Ruff lint and formatting checks over `src tests` | Passed, 47 files formatted correctly |
| Pre-implementation SHA-256 comparison of seven D1–D7 modules and seven test files | All fourteen matched |

On Windows with Python 3.11.18, one synthetic file, seven chunks and one guarded edge, 100 repetitions after one warm-up gave median times of 0.283 ms for the targeted callback and 0.308 ms for revision. Each iteration made one graph search and one mock provider call. Timings exclude fixture construction, indexing and Member 3 verification. The lexical deduplication test initially overlooked that `approved` also appears in the function header. Marking the already-known header explicitly tests reaching a new span past duplicate chunk versions without assuming semantic BM25 ranking.

D8 is complete on Member 2's side. Real EERE orchestration, verifier decisions, and runtime data remain integration dependencies. Consolidated review awaits Dinesh's approval.

## R1 · Historical pipeline integration

After PR #2 merge (6664c9f → 96223b0), synchronized feature/retrieval-pipeline with origin/develop at c52e3d2. Implemented historical integration test `tests/integration/test_historical_pipeline.py` exercising the complete S1→S2→S3→D1→validate_chunk pipeline on a real Git repository with:

- Two committed revisions (A and B) with differing source content.
- A dirty working-tree modification after revision B.
- Unicode identifier (U+212A KELVIN SIGN, normalizes to 'Kelvin' in AST).
- Mixed CRLF, CR, and LF line endings.
- Decorator exclusion and nested class/method definitions.
- No final terminator on last line.

Verified:
1. Historical chunks come from revision A, not HEAD or dirty working tree.
2. Exact source text, line endings, file IDs, and chunk IDs preserved.
3. Python NFKC identifier normalization (U+212A → 'Kelvin') handled correctly.
4. Overlap=0 reconstruction produces exact non-overlapping coverage.
5. Overlap=1 boundary behavior validated separately.
6. Cross-revision rejection via `validate_chunk` contract (different repository snapshot).
7. Empty-file and syntax-rejection behavior through full pipeline.
8. Static definitions never claimed as execution evidence.

All 13 R1 tests pass. Combined regression suite: 1030 tests pass (post-merge baseline 1017 + 13 R1). Ruff lint and format clean. No new dependencies. No shared-schema changes.

## R1 · Final corrections and publication

Applied Phase 3D corrections:
- **R1-C**: Fixture now has genuinely unterminated final line (`return 2` without LF). Verified exact terminators per line.
- **R1-D**: Asserted explicit chunk spans `[(1,1), (2,4), (5,7)]` for overlap=0; overlap=1 behavior validated separately.
- **R1-E**: Empty file test extended through S1→S2→S3→D1; `chunk_file` returns empty list. Rejected source verified excluded from S3 symbol inventory.
- **R1-G**: Independent `_manual_physical_lines` oracle splits on CRLF/CR/LF without StringIO. Verified exact terminators per line.

Environment findings:
- Python 3.11.18 vs pinned 3.11.9: minor version mismatch, no functional impact.
- pytest exit code 1 was caused by `pytest_cacheprovider` permission warning on Windows temp dir. Disabled via `-p no:cacheprovider`; all 1030 tests pass with exit code 0.
- No unexpected Windows cache artifacts in `src/parsing/`.

Measured test counts:
- Post-merge baseline (after sync): 1017 tests.
- R1 additions: 13 tests.
- Final combined suite: 1030 tests (exit code 0 with cacheprovider disabled).
- Shared integration: 19 tests.
- All D1–D8 production/test files SHA-256 unchanged.

Ruff lint and format: clean (55 files).
No secrets in R1 test file.
All D1–D8 production/test files SHA-256 verified unchanged.
