# Notes

## PostgreSQL full-text search and code identifiers

Observed on 2026-11-11 using the `english` text configuration:

```sql
select to_tsvector('english', 'Set terminationGracePeriodSeconds on the pod. kubectl rollout undo. CrashLoopBackOff.');
```

Output:

```text
'crashloopbackoff':9 'kubectl':6 'pod':5 'rollout':7 'set':1 'terminationgraceperiodsecond':2 'undo':8
```

- `terminationGracePeriodSeconds` becomes the single lowercase, stemmed token
  `terminationgraceperiodsecond`; camelCase boundaries do not split it into words.
- `CrashLoopBackOff` becomes `crashloopbackoff`, and `kubectl` stays intact.
- Stop words `on` and `the` are omitted, but their positions still count.

This supports identifier lookups when the query uses the same text configuration.
However, a query for `grace period` will not match `terminationGracePeriodSeconds`
through that identifier alone: its component words are not separate indexed tokens.
Other words in the document could still provide a match.

When interpreting Step 9 results, distinguish full identifier queries from queries
using their component words. This tokenization behavior may explain keyword-search
misses; it does not by itself establish whether keyword or vector search performs
better overall.

## Step 3.10: reading the stored chunks

Inspected on 2026-11-12 against corpus commit
`64652743292622fd66cfaa75d290f89a18d5beab`. Ran the pod-lifecycle comparison,
five-random-structural-chunks query, and brace-count query against Supabase.
Also inspected code samples and the smallest structural chunks. Saved the sampled
output in `eval/results/chunk-inspection-2026-11-12.json`; the random sample will
not necessarily be the same on another run.

### Heading paths and chunk boundaries

- Pod Lifecycle has **25 fixed chunks** and **46 structural chunks**. Fixed paths
  are just `Pod Lifecycle`. Structural paths read like a table of contents, for
  example `Pod Lifecycle › Container states › Running` (with Markdown backticks
  and anchor attributes still present in the actual stored path).
- The inspected heading paths do not promote shell or YAML comments to headings.
  The `# container restart delays...` comments remain inside the YAML examples
  under `Configurable container restart delay`.
- Fixed chunks visibly cut prose and code: fixed chunk 2 begins `-level summary`,
  and chunk 3 begins with the trailing `2d9h` and closing fence from a command's
  output. Fixed chunk 6 ends halfway through a YAML comment at
  `# Container restarts regardless`.
- Structural samples mostly start and end at paragraph or code-block boundaries.
  The sampled kube-proxy command and DNS examples retain both fences and their
  contents. Pod Lifecycle's YAML examples for restart policies are intact in the
  inspected structural chunks. This is a sample check, not a guarantee that every
  code block is whole: blocks over 500 tokens deliberately use token windows.

### Five random structural samples

| Topic | Tokens | Observation |
| --- | ---: | --- |
| Logging Architecture: sidecar logging agent | 209 | Notes and example-file references remain readable. |
| Reconfiguring a kubeadm cluster: kube-proxy changes | 80 | Complete fenced `kubectl delete po` command. |
| Configuring kubelets using kubeadm | 113 | Identifiers and inline commands survive. |
| DNS for Services and Pods: A/AAAA records | 230 | Four complete fenced DNS examples. |
| StatefulSet Basics: rolling out a canary | 352 | Complete output and command blocks; valid Go-template syntax contains `{{`. |

### Shortcode check: failed, with an important distinction

```sql
select count(*) from chunks where text like '%{{%';
-- 127
```

- **127 chunks** contain `{{`: 69 fixed and 58 structural. These are chunk counts,
  not counts of unique shortcode occurrences; both strategies and overlapping
  fixed windows can repeat content.
- The broad query also matches valid code, such as
  `kubectl get pod web-1 --template '{{range $i, $c := .spec.containers}}{{$c.image}}{{end}}'`,
  Prometheus template annotations, and literal data. Removing all double braces
  would damage code examples.
- However, **62 chunks** contain actual Hugo delimiter strings `{{<` or `{{%`
  (33 fixed, 29 structural). Examples include `{{< param "version" >}}` in package
  repository URLs and `{{< skew currentPatchVersion >}}` in installation commands.
  There are also escaped shortcode demonstrations in `test.md`. The cleaner
  currently preserves fenced code verbatim, including Hugo tags within it.
- Therefore the requested zero-shortcode gate is **not met**. A follow-up must
  distinguish Hugo markup from legitimate code templates while preserving code
  blocks. A zero result for the broad `{{` query is not an appropriate target for
  this corpus because valid Go templates intentionally remain.

### Other surprises and follow-ups

- Glossary tooltips without a `text` attribute lose the term. The Pod Lifecycle
  introduction reads `If a  dies` where the source has
  `{{< glossary_tooltip term_id="node" >}}`. A fallback or glossary lookup is needed.
- Feature-state tags using only `feature_gate_name` become `Feature state:  since `.
  The explicit version/state case works, but this source variant needs handling
  without inventing a version or stability level.
- The source `## {{% heading "whatsnext" %}}` becomes a heading path ending in
  `## Whatsnext`, because the cleaner adds a second heading marker. Anchor
  attributes such as `{#pod-fault-recovery}` also remain in paths.
- The smallest structural chunk is **1 token**, containing only `---`, under
  `Volumes › Types of volumes {#volume-types} › hostPath {#hostpath} › hostPath configuration example`.
  Other small chunks remain at the end of branches or before a different parent;
  the tiny-sibling merge rule does not eliminate every tiny chunk.
- `test.md`, a documentation-format demonstration page, was ingested from the docs
  root. The CLI currently scans all Markdown under that root, rather than only the
  four intended sections (`concepts`, `tasks`, `tutorials`, `setup`). The ingestion
  file selection needs tightening before treating the dataset as section-only.

The inspection is complete, but the content-quality checks are not all passing.
These findings are recorded for follow-up; this inspection did not modify the
cleaner, chunker, or stored rows.

## Step 4.1: embedding input and the Step 6 query convention

Use `rag.embed.embedding_input(heading_path, text)` everywhere a chunk is
embedded. Its output is exactly the heading path, two newlines, and the chunk text;
it preserves the original text, including code and whitespace. Structural chunks
use the complete stored heading path; fixed chunks use only the page title.
This gives embeddings topic context even when the body does not name the topic.
The full-text `tsv` column also indexes the heading path and text.

Example input to the embedding model:

```text
Pod Lifecycle › Container probes › Types of probe

A readinessProbe indicates whether the container is ready to respond to requests.
```

For Step 6, embed the user's query as query text, using the same embedding model
and dimensions as the stored chunk vectors. Queries do not have a document
heading path: do not invent one, prepend a retrieved document's heading, or add
the chunk formatter's blank-line prefix to the query. Consistency means using
the same vector space while retaining this explicit distinction between document
context and query text. There is no embedding API call in Step 4.1; later chunk
embedding and re-embedding code must call the shared formatter.

## Step 4.3: embedding price check

Checked 2026-11-12 on OpenAI's pricing page
(<https://developers.openai.com/api/docs/pricing>, redirected from
`platform.openai.com/docs/pricing`):

| Model | Price | Dimensions |
|---|---|---|
| `text-embedding-3-small` | $0.02 per 1M input tokens (Standard tier) | 1,536 |

This matches the course's $0.02/1M assumption. The page lists no Batch API
price for embeddings, so this project uses the synchronous endpoint at the
standard rate. Cost formula for an embedding run:
`cost_usd = total_tokens / 1_000_000 * 0.02`, where `total_tokens` is the
sum of `response.usage.total_tokens` across all requests (not the local
tiktoken estimate). Re-check this price before any re-embedding run.

## Step 4: embedding run (2026-11-12)

Command: `uv run python -m rag.embed --strategy <s> [--limit N]`. It reads chunks
where `embedding is null`, formats each with `embedding_input()`, groups them with
`batches()` (≤ 100 inputs, ≤ 50,000 tokens), calls `text-embedding-3-small`
(`dimensions=1536`), sorts `response.data` by `index`, and writes each batch in
its own transaction. Re-running skips finished chunks, so an interrupted run resumes.

| Run | Chunks | Batches | Billed tokens | Cost (USD) | Wall time |
|---|---|---|---|---|---|
| trial: structural `--limit 20` | 20 | 1 | 1,986 | 0.000040 | 14 s |
| fixed | 2,272 | 23 | 1,046,373 | 0.020927 | 222 s |
| structural (remaining) | 4,753 | 48 | 983,271 | 0.019665 | 488 s |
| **Total** | **7,045** | **72** | **2,031,630** | **0.040633** | ~12 min |

Price: $0.02 / 1M tokens (checked 2026-11-12, see Step 4.3). Cost is from
`response.usage.total_tokens`, not an estimate.

Observations:
- The local tiktoken count of `embedding_input()` matches the billed tokens exactly
  (fixed 1,046,373; structural 985,257 = 1,986 + 983,271), so `batches()` counts
  tokens the way the API does.
- The course's "roughly $0.03" figure was low. The real cost was about $0.04, because
  the fixed chunks average about 460 tokens each.
- The largest batches came to 47,657 tokens, under the 50,000 cap. No single chunk
  was big enough to go in a batch alone.
- Every stored vector has 1,536 dimensions, and their lengths fall between 0.9994 and 1.0006.
  OpenAI returns unit-length vectors, so cosine distance and inner product give the same
  ranking.
- Batches took about 4–10 s each. I didn't time the API call and the database write
  separately. The write (100 rows of `vector(1536)` through the Supabase session pooler)
  is the likely cost; time it before optimising.

## Step 4.6: cost record and rerun (2026-11-12)

`eval/results/embedding_run.json` is the source for the README's embedding cost.
The top-level fields (`chunks`, `total_tokens`, `cost_usd`, `elapsed_s`) are totals;
`runs` lists each run that embedded something. `rag.embed` appends a run only when
it embedded at least one chunk, so a no-op rerun cannot overwrite the real cost with $0.00.

The three entries dated 2026-11-12 were written after the runs: I passed the numbers
from the CLI output through the same `merge_run()` function, because the code that
writes the report did not exist yet. The tokens are billed tokens from
`response.usage`, and they match the local tiktoken count exactly (Step 4 above).
Elapsed times in those entries include connecting to the database; runs recorded
from now on measure only the select/embed/write loop.

Rerun check: `uv run python -m rag.embed` with no flags → 0 chunks, 0 batches,
0 tokens, $0.000000, 1.6 s; the report was left unchanged.

## Step 4.7: HNSW indexes (2026-11-12)

`migrations/002_vector_indexes.sql` was applied after every chunk had an embedding
(2,272/2,272 fixed, 4,773/4,773 structural). It creates two partial
`hnsw (embedding vector_cosine_ops)` indexes, one per strategy:
`chunks_embedding_fixed_hnsw` (18 MB) and `chunks_embedding_structural_hnsw` (37 MB).

**The guide's `maintenance_work_mem = '256MB'` does not work on this Supabase instance.**
A parallel HNSW build (`max_parallel_maintenance_workers` is 1 here) reserves
`maintenance_work_mem` as one shared-memory segment up front:
- 256MB → `DiskFull: could not resize shared memory segment … No space left on device`
- 128MB (the guide's suggested fix) → `OutOfMemory: … Cannot allocate memory`

The fix was a serial build: `set local max_parallel_maintenance_workers = 0`, keeping
128MB. That allocates memory as it goes and finished in ~14 s for 7,045 vectors (~41 MB).
Both failed attempts rolled back cleanly (no index, no `schema_migrations` row), so the
migration file was edited before it was ever applied. Both settings use `set local`
so they last only for the migration's transaction.

**For Step 6: put the strategy into vector queries as a SQL literal** (`psycopg.sql.Literal`;
safe because `Strategy` has exactly two values), never as a `%s` parameter. I checked this
with `explain` on `order by embedding <=> … limit 10`:
- `where strategy = 'fixed'` → `Index Scan using chunks_embedding_fixed_hnsw`
- `where strategy = 'structural'` → `Index Scan using chunks_embedding_structural_hnsw`
- `where strategy = $1` (prepared, generic plan) → `Seq Scan on chunks` + `Sort`. Postgres
  can't prove `$1` matches either partial index's condition, so it computes the exact distance
  for every row. The results are still correct but slower, and it fails silently. psycopg
  sends `%s` as a server-side parameter, so this is the plan a `%s` strategy can get.

## Step 4.8: HNSW recall vs exact search (2026-11-12)

`uv run python scripts/check_recall.py` (defaults: 20 samples per strategy, k=10, seed 0).
Each sampled chunk's own embedding is the query. Indexed search = normal query with the
strategy as a literal; exact search = same query with `set local enable_indexscan = off`.
Before measuring, the script checks with `explain` that the indexed search uses
`chunks_embedding_<strategy>_hnsw` and the exact search uses no HNSW index, and it stops
if either is wrong.

| Strategy | Chunks | hnsw.ef_search | Mean recall@10 | Min | Perfect |
|---|---|---|---|---|---|
| fixed | 2,272 | 40 (default) | 1.000 | 1.00 | 20/20 |
| structural | 4,773 | 40 (default) | 1.000 | 1.00 | 20/20 |

The default `ef_search = 40` was enough; 100 was not needed. The run took ~1m50s,
mostly the 40 exact searches (seq scan + sort) through the session pooler.

**Gotcha found on the way: `set local` leaks out of a psycopg savepoint.** On a default
(non-autocommit) psycopg connection, the first `execute` opens a transaction that stays
open. Every later `with conn.transaction():` then becomes a *savepoint*, and `set local`
lasts until the outer transaction ends, not the savepoint. So the first exact search's
`enable_indexscan = off` stayed on, and every later "indexed" search was really a seq scan,
which would have reported a meaningless recall of 1.0. The `explain` check caught it.
Fix: connect with `autocommit=True` and check that the connection is idle
(`conn.info.transaction_status`) before each `set local`. The same applies in Step 6 to any
per-query `set local hnsw.ef_search`.

## Step 4.9: smoke test (2026-11-12)

`uv run python scripts/smoke_search.py` → "my pod keeps restarting", structural, top 5
(9 tokens billed). The query was embedded two ways to inform the Step 6 query convention:

| # | `embedding_input("", q)` | dist | bare query | dist |
|---|---|---|---|---|
| 1 | Pod Lifecycle › … › Container restarts | 0.4025 | Pod Lifecycle › … › Container restarts | 0.4282 |
| 2 | Debug Pods › … › My pod stays terminating | 0.4146 | Pod Lifecycle › How Pods handle problems with containers | 0.4580 |
| 3 | Pod Lifecycle › How Pods handle problems with containers | 0.4206 | … › Container restarts and resilience | 0.4583 |
| 4 | … › Container restarts and resilience | 0.4218 | … › Individual container restart policy and rules | 0.4584 |
| 5 | … › Individual container restart policy and rules | 0.4258 | Pod Lifecycle › Pod lifetime › Pods and fault recovery | 0.4638 |

- **Pass.** Both forms return the guide's expected `Pod Lifecycle › … Container restarts`
  first, so queries and chunks share a model and the vectors are on the right rows.
  No CrashLoopBackOff chunk is in the top 5 in either form (11 structural chunks mention it).
- The two query vectors have cosine similarity 0.9313. The `"\n\n"`-prefixed form sits
  ~0.03 closer to every chunk, which is expected because it looks more like the chunk format.
  The rankings share 4 of 5 results. One query can't show which form retrieves better.
  **Still open:** this conflicts with the Step 4.1 note above (bare query).
  Decide before Step 6, or measure both in Step 9.

**Data-quality finding: Hugo heading anchors survive cleaning.** Headings like
`## Container restarts {#restart-policy}` keep the `{#…}` anchor:
- 986 of 4,773 structural chunks (21%) have it in `heading_path`; fixed: 0
  (their heading path is only the page title).
- 529 chunk texts contain `{#…}` (headings inside chunk bodies, both strategies).
- It passes the "no `{{`" check because it has a single brace.
The anchors add noise tokens to both the embeddings and `tsv` (e.g. `restart-policy`),
and they hit structural chunks far more than fixed, which could confound the config 3
vs 4 comparison. A fix belongs in cleaning (strip ` {#id}` from heading lines), then
re-ingest and re-embed both strategies (~$0.04).

## Query embedding decision (2026-11-12, settles the open question in Step 4.9)

**Queries are embedded bare, using `rag.embed.query_input(query)` (the query, stripped).**
Every configuration in Step 6 and Step 9 uses this. Don't change it mid-evaluation.

- Not `embedding_input("", query)`: with an empty heading path it produces `"\n\n" + query`.
  The two leading blank lines are a side effect of that function, not a decision.
- The heading path is context a chunk has and a query doesn't. `text-embedding-3-small`
  is symmetric (no query/passage prefixes), so different query and chunk inputs are normal.
- Decided before Step 6 so that config 1 isn't measured under one format and later
  configs under another.
- Possible extra row for Step 9: query with vs without a heading-style prefix. It's cheap
  because queries aren't stored.

## Heading-anchor fix (2026-11-12/13)

**Hugo heading anchors `{#…}` survive Markdown-level cleaning and leak into heading paths.**
All 713 anchors in the pinned corpus are trailing on a heading line (712 `{#id}`, one
`{#v1.0}`-style). `clean()` now strips ` {#…}` from heading lines only, before section
splitting, so both `heading_path` and chunk text come out clean. Fenced code never reaches
that rule, and prose mentioning `{#id}` is kept. Tests: `test_heading_anchor_removed`,
`test_anchor_text_outside_heading_or_in_code_is_kept`.

Before the fix: 986 of 4,773 structural heading paths (21%) and 529 fixed chunk texts had
anchors, from 182 documents. Re-ingest: `fixed` normal run updated exactly those 182
documents (264 unchanged); `structural` needed `--rebuild` because of the hash bug below.

## Per-strategy source hash (migration 003)

**Idempotency keys must match the granularity of what they protect.** `documents.content_hash`
is one value per document, but chunks belong to a strategy. Re-ingesting `fixed` after the
anchor fix updated the document hash; `structural` then looked `unchanged` and would have
kept its anchored chunks. `chunks.source_hash` (migration 003) now records the hash each
chunk was built from, and `store()` treats a strategy as unchanged only when *all* of its
chunks carry the current hash. The backfill copied the document hash. I checked first that
all 446 document hashes equal `sha256(clean(body))` under the current cleaning, so that was
correct. Tests: scripted-fake tests in the default suite (other strategy re-chunked; partial
match replaced; inserts carry the hash) plus a `TEST_DATABASE_URL` integration test.

## Supabase pooler stalls and the connection helper (2026-11-13)

Symptoms during the re-ingest: one run died with `server closed the connection
unexpectedly`; two restarts and two embed runs hung for 20–40 min in `poll()` on an
ESTABLISHED TCP connection to the pooler, while `pg_stat_activity` showed no session, lock
or blocked query for them. A test of 3 fresh connections: 2 connected in 2.5 s, 1 hung (killed
at 20 s). Postgres uptime was 7 days and status.supabase.com showed no incident. Likely cause:
an undersized instance or the network path to the pooler.

`rag.db.connect()` is now the only way to connect (all CLIs and scripts use it):
- `connect_timeout=10`, TCP keepalives (30 s idle, 10 s interval, 3 probes),
  `tcp_user_timeout=60000` (Linux only; no effect on macOS)
- 3 attempts with full-jitter backoff (`uniform(0, 1 s × 2^attempt)`)
- `statement_timeout = 60s` and `idle_in_transaction_session_timeout = 120s` applied with `SET`
  after connecting. **The Supabase pooler silently drops the `options` startup parameter**:
  `statement_timeout` stayed at the role default (`2min`) and the idle timeout at `0`.

Limitation: these turn a stalled *connect* into a retry, but a query the pooler swallows
mid-session can still hang. The server's `statement_timeout` never starts, and the pooler
answers TCP keepalives. Long runs are therefore driven by a watchdog that kills and resumes
a run when the chunk count stops moving. Both commands resume safely.

Also learned: the free-size instance can't give a parallel HNSW build 128MB of shared
memory. Future index migrations should use `maintenance_work_mem = '64MB'` (and a serial
build). Inserts and embedding updates now maintain the HNSW indexes as they go, which makes
them slower; that is expected, not a fault.

## Heading shortcode fix and dropping "What's next" (2026-11-16)

**Doubled heading marker.** Pages write `## {{% heading "whatsnext" %}}`, and the old rule
replaced the shortcode with `## Whatsnext`, giving `## ## Whatsnext` (463 structural heading
paths across 325 pages showed `› ## Whatsnext`). The shortcode now supplies only the text,
from Hugo's fixed strings: `whatsnext` → "What's next", `prerequisites` → "Before you begin",
`objectives`, `cleanup` → "Clean up", `seealso` → "See also" (plus `synopsis`, `options`);
unknown keys fall back to the key. Corpus usage: whatsnext 297, prerequisites 204,
objectives 32, cleanup 19, seealso 4.

**Decision: drop "What's next" sections (judgement call).** They are navigation: lists of
related page titles with the links already stripped. As chunks they match related queries
without containing the answer, the distractor problem. `clean()` removes each one up to the
next heading at its level or higher, tracking code fences. It matches the shortcode form and
the plain `## What's next` that 2 pages write by hand; "What's next" in prose is kept.
This applies to both strategies, so configs 1–4 see the same cleaned text.

## Structural merge rule (2026-11-16)

Before: tiny sections only merged forward into a same-parent sibling, using `OVERLAP` (50) as
the threshold. 639 of 4,773 structural chunks were < 50 tokens:
parent intro followed by its own child 290, last section of a page 221, last child before the
outline rises 93, tail of a split > 500-token section 35.

Now `MIN_TOKENS = 50` (its own constant), and a section under it is:
1. merged **forward** into the next section if that is a sibling *or its own descendant*,
   keeping the next section's path (a child's path already includes the parent);
2. otherwise merged **backward** into the previous section if the result fits in 500 tokens,
   labelled with the **common ancestor** of the two paths, because the previous section's
   own path would file the text under a heading it doesn't belong to;
3. otherwise kept. Split tails are a natural result of the 500-token cap and stay.

Local preview over the whole corpus (pure functions, before re-ingest):

| | chunks | p10 | median | p90 | < 50 tokens | < 20 tokens |
|---|---|---|---|---|---|---|
| structural before | 4,773 | 36 | 146 | 436 | 639 | 193 |
| structural after | 4,137 | 66 | 176 | 450 | 60 | 12 |

**Follow-up: `source_hash` covers the input, not the chunker.** After the merge-rule change,
a normal structural re-ingest reported 87 documents `unchanged`: their cleaned text has no
heading shortcodes, so its hash didn't change, and `store()` kept structural chunks built by
the *old* merge rule. Result in the database: 4,206 chunks and 136 under 50 tokens, against
4,137 and 60 in the local preview. Fixed was unaffected (its chunker didn't change).
Fixed this time with `--rebuild` for structural (nothing structural was embedded yet, so it
cost only time). Lasting fix to consider: hash the cleaned text together with a per-strategy
chunker version (bumped whenever `chunk.py` changes behaviour), so a chunking change
invalidates exactly the strategy it affects. Until then: **after any `chunk.py` change, re-ingest
that strategy with `--rebuild`.**

## Step 4 final state after the cleaning and merge fixes (2026-11-16)

Re-ingest (both normal runs, then structural `--rebuild` for the chunker change):
fixed 359 documents updated / 87 unchanged → 2,227 chunks; structural 446 rebuilt →
4,137 chunks (p10 66, median 176, p90 450; 60 under 50 tokens, 12 under 20), matching the
local preview exactly. No `## ##`, no `{#…}`, no stale `source_hash`.

| Re-embed run | Chunks | Billed tokens | Cost (USD) |
|---|---|---|---|
| 2026-11-13 fixed (after anchor fix) | 1,309 | 624,201 | 0.012484 |
| 2026-11-16 fixed (after heading/What's-next fix) | 1,952 | 906,554 | 0.018131 |
| 2026-11-16 structural (all, new merge rule) | 4,137 | 955,718 | 0.019114 |

**Reading `embedding_run.json`:** top-level `cost_usd` = **$0.090362** is the total *spent*
across all six runs (4,518,103 tokens), including re-embeds caused by the two cleaning fixes.
It is not the cost of embedding the corpus once. That is ≈ $0.04 (the 2026-11-16 structural
run alone is $0.0191 for 4,137 chunks; fixed is ~2,227 chunks of ≤ 500 tokens). For the README,
report the total spent and say what caused the re-embeds.

Rerun check: `rag.embed` → 0 chunks, $0.000000. Gate SQL: fixed 2,227/2,227, structural
4,137/4,137 embedded; one model (`text-embedding-3-small`); both HNSW indexes present.

Recall rerun (`scripts/check_recall.py`, seed 0, 20 samples, k=10, ef_search 40): fixed
1.000 (20/20), structural 1.000 (20/20); both plans use their HNSW index. HNSW stayed exact
through ~10k incremental deletes and inserts.

Smoke rerun: "my pod keeps restarting" → `Pod Lifecycle › How Pods handle problems with
containers › Container restarts` first under both query forms, now with clean heading paths.

## Step 5: question set v1 (frozen 2026-11-20)

`eval/questions.jsonl` has 20 questions: 7 identifier, 7 paraphrase and 6 multi. They carry 27 path
labels across 24 documents. It is frozen as the annotated tag `questions-v1` on commit `c87c861`.
Every Step 9 result records the tag it ran against. Changing a label after this means a
`questions-v2` tag, a rerun of all configurations, and a line in the README.

- **Provenance.** All 20 `notes` fields record "Drafted with Claude."
- **Labels are document paths, not chunk IDs,** so re-chunking doesn't break them. Three pages
  are labelled in two questions each:
  - `service.md` in q03 and q20
  - `deployment.md` in q04 and q16
  - `job.md` in q07 and q18
- **Four questions are marked hard in `notes`.** Look at these first in Step 9:
  - q01: the field appears on about 8 pages.
  - q03: one number deep in a long page.
  - q10: the answer is one bullet near the end.
  - q17: Docker appears on about 12 unrelated pages.
- **Two label fixes were made before freezing.** No results existed yet.
  1. q01 was first labelled `concepts/workloads/pods/pod-termination.md`, which doesn't exist in
     the pinned corpus. Termination is a section of `pod-lifecycle.md`.
  2. In the ConfigMap/Secret question, the evidence for `secret.md` was ConfigMap's sentence,
     which isn't on that page.

### Validator: `eval/validate_questions.py`

Run it with `uv run python eval/validate_questions.py`. On v1 it reports OK and all evidence
found. Its checks:

- every line parses into the Pydantic model, with extra fields forbidden
- IDs are unique
- the type mix is 7 / 7 / 6
- every labelled page exists and `load()` accepts it
- evidence keys equal `relevant_paths`
- each phrase is in its page's cleaned text
- multi questions have at least 2 distinct paths
- no two questions are the same

Decisions and findings:

- **Evidence is matched in `clean()` output.** Runs of whitespace are ignored because Markdown
  hard-wraps prose; otherwise matching is exact and case-sensitive. On v1 none of the 27 phrases
  needed the whitespace rule, and none exist only in raw markup. So the cleaner removes none of
  the labelled evidence.
- **A missing phrase gets one of two messages:** in the raw page but not after `clean()` (Hugo
  markup, or the cleaner eating text), or not on the page at all (wrong label).
- **Pages that `load()` skips (no title) are flagged.** Ingestion never stores them, so retrieval
  can never return them.
- **The tests found a bug.** An absolute path like `/etc/hosts` passed the "file exists" check,
  because `corpus_dir / "/etc/hosts"` evaluates to `/etc/hosts`. The fix is one guarded helper.
- **`pyproject.toml` changes.** `eval` is added to mypy `files`, so eval scripts (including
  Step 9's `run.py`) get strict checking. pytest gets `pythonpath = ["eval"]` so tests can import
  the script.

## Step 6.7: the vector query uses the partial HNSW indexes (2026-11-20)

`explain` + `build_vector_sql(strategy)`, run with q01's cached vector and `k = 10` (Postgres
17.11, pgvector 0.8.2). Both strategies get an `Index Scan` on their own partial index; neither
shows a `Seq Scan` or a `Sort`. So the four §6.4 rules hold: literal strategy, `<=>`, order by
the distance ascending, and a limit. The 1,536-float literal is shortened to `[…]` here.

Fixed:

```
Limit  (cost=508.24..524.78 rows=10 width=991)
  ->  Nested Loop  (cost=508.24..4192.25 rows=2227 width=991)
        ->  Index Scan using chunks_embedding_fixed_hnsw on chunks c  (cost=507.95..3996.77 rows=2227 width=959)
              Order By: (embedding <=> '[…]'::vector)
        ->  Memoize  (cost=0.28..0.31 rows=1 width=58)
              Cache Key: c.document_id
              Cache Mode: logical
              ->  Index Scan using documents_pkey on documents d  (cost=0.27..0.30 rows=1 width=58)
                    Index Cond: (id = c.document_id)
```

Structural:

```
Limit  (cost=637.40..653.67 rows=10 width=991)
  ->  Nested Loop  (cost=637.40..7368.23 rows=4137 width=991)
        ->  Index Scan using chunks_embedding_structural_hnsw on chunks c  (cost=637.12..7122.30 rows=4137 width=959)
              Order By: (embedding <=> '[…]'::vector)
        ->  Memoize  (cost=0.28..0.31 rows=1 width=58)
              Cache Key: c.document_id
              Cache Mode: logical
              ->  Index Scan using documents_pkey on documents d  (cost=0.27..0.30 rows=1 width=58)
                    Index Cond: (id = c.document_id)
```

- **The `documents` join doesn't get in the way.** The HNSW scan is the outer side of a nested
  loop, so the limit stops it after 10 rows. Each path comes from a memoized primary-key lookup.
- **The generic plan keeps the index too.** psycopg prepares a statement after 5 executions, and
  the eval runs 20 per configuration, so Postgres may switch to a generic plan with `$1` and `$2`
  in place of values. Checked with `prepare` (with `$1`/`$2` for `%(q)s`/`%(k)s`),
  `plan_cache_mode = force_generic_plan` and `explain execute`. For both strategies the same
  `Index Scan using chunks_embedding_<strategy>_hnsw` appears with `Order By: (embedding <=> $1)`.
  The only difference is the `Limit` estimate (223 and 414 rows, 10% of the table, because `$2`
  is unknown). This is the fix for the Step 4.7 trap: there, `strategy = $1` made the generic
  plan a `Seq Scan`; with the strategy as a literal, only `q` and `k` are parameters.
- **`plan_cache_mode` does nothing to a plain `explain` with bound parameters.** psycopg's
  `explain … %(q)s` always shows a custom plan with the values inlined, whatever
  `plan_cache_mode` says. Only `prepare` + `explain execute` shows the generic plan. And
  `explain execute` rejects a bound parameter ("there is no parameter $1"), so its arguments go
  in as literals (`psycopg.ClientCursor`).

## Local Postgres for development and evaluation (2026-11-21)

- 2026-11-21: Supabase session pooler degraded over several hours. A second connection waited
  12.4 s behind a running `pg_sleep(12)`, consistent with an exhausted pool (small pool size,
  or sessions leaked by earlier hung runs). Unconfirmed. Connects slowed to 6–12 s. Moved
  development and evaluation to a local pgvector container; Supabase remains the deployment
  target.
- **A timer signal can't reliably interrupt psycopg's wait.** `setitimer`'s SIGALRM can be
  delivered to another thread, and psycopg's C wait loop never runs the Python handler. A
  watchdog thread that gives up on a stuck call works, but the abandoned connection stays open.
  That's why the peek script no longer has one.

**Rebuild:**
- **The container.** `pgvector/pgvector:pg17` (PostgreSQL 17.12, pgvector 0.8.7; Supabase has
  17.11 and 0.8.2), on port 5433 with volume `prag-data`. `.env` points at it, with the
  Supabase URL kept as a comment.
- **Ingest.** `migrate` → `ingest --strategy fixed` → `ingest --strategy structural` gave 446
  documents, 2,227 fixed and 4,137 structural chunks, identical to the Supabase state in
  "Step 4 final state". About 2 s per strategy.
- **Embedding.** `rag.embed` embedded 6,364 chunks: 1,979,455 tokens, $0.039589, 74 s. It
  appended a run to `eval/results/embedding_run.json`. The query cache carried over unchanged.

**A planner difference, found and fixed before any peek numbers.**
- **The symptom.** `check_recall.py` reported that the indexed query didn't use the HNSW
  index. With stock `random_page_cost = 4`, the planner rates an HNSW scan above an exact sort
  (fixed: 1,802 vs 1,154; structural roughly a tie). So it reads every chunk of the strategy
  through `chunks_strategy_idx` and sorts. That's exact search, which ignores `ef_search`.
- **The cause.** Supabase runs `random_page_cost = 1.1` (checked with `show`), and that's why
  the Step 6.7 plans used HNSW.
- **The fix.** `alter database postgres set random_page_cost = 1.1`, so the local planner
  matches the deployment target. This isn't tuning: exact search would score higher, not
  lower. After it, `check_recall.py` gives fixed 1.000 and structural 1.000 (20/20 each,
  ef_search 40), both through their HNSW index, and the k = 50 `ef_search` test passes.
- **Not in a migration.** The setting lives in the `prag-data` volume, so a fresh container
  needs it again.
- **Left alone.** `effective_cache_size` also differs (Supabase 384MB, local 4GB). It doesn't
  change these plans.

## Step 6.9: first look at vector search (2026-11-21)

`scripts/peek_vector.py` ran with k = 10 on the local database, using cached query vectors (no
API calls). All 40 searches took 0.6 s. This isn't the evaluation, and nothing was changed
because of it.

| | fixed | structural |
|---|---|---|
| hit@1 | 10/20 | 9/20 |
| hit@5 | 15/20 | 16/20 |
| hit@10 | 17/20 | 18/20 |
| MRR | 0.62 | 0.60 |

| By type: hit@5, then MRR (fixed / structural) | hit@5 | MRR |
|---|---|---|
| identifier (7) | 7/7 / 7/7 | 0.93 / 0.82 |
| paraphrase (7) | 3/7 / 4/7 | 0.39 / 0.22 |
| multi (6) | 5/6 / 5/6 | 0.53 / 0.77 |

**The expected pattern didn't appear.** Identifier questions are the *strongest* group: every
one finds its page in the top 5 under both strategies. Paraphrase questions are the weakest.
Step 7 still tests keyword search, but on this set vector search loses ground on paraphrase
and multi questions, not identifier ones.

**Misses.** One line per question that missed a labelled page in the top 10. The ranks come
from a k = 500 diagnostic search.
- **q09** (paraphrase; both strategies miss): "freezes while still running … restart it
  automatically". The top 10 is `pod-lifecycle.md` "Container restarts" sections plus
  `self-healing.md`, so "restart" dominates. `probes.md` describes the symptom as "a deadlock,
  where an application is running, but unable to make progress" and never says "freeze". It's
  first at rank 81 (fixed) and 39 (structural).
- **q10** (paraphrase; both miss): "reserve a group of machines … one team's workloads". The
  wording pulls in `reserve-compute-resources.md` ("Reserve Compute Resources for System
  Daemons") and workload/PodGroup scheduling pages. The answer is the "Dedicated Nodes" use case
  in `taint-and-toleration.md` ("dedicate a set of nodes for exclusive use by a particular set
  of users"). It's first at rank 59 and 112.
- **q18** (multi; fixed gets neither page, structural only `job.md` at 8): "run every night and
  be retried".
  - Fixed's first hit is the CronJob *task* page, `tasks/job/automated-tasks-with-cron-jobs.md`,
    and "retried" pulls in `pod-failure-policy.md`. The labelled concept pages are at 49
    (`cron-jobs.md`) and 23 (`job.md`).
  - Structural has `cron-jobs.md` only at 131.
  - The task page also answers the question but isn't labelled. That's a labelling question for
    a possible v2; v1 stays as it is.
- **q16** (multi; fixed finds half): "difference between a Deployment and a StatefulSet".
  StatefulSet chunks (`statefulset.md` and its tutorial) fill 9 of fixed's 10 slots;
  `deployment.md` is first at 17. Structural has it at 3.
- **q19** (multi; both find half): "low on memory, which pods get evicted first". The rank-1
  page, `node-pressure-eviction.md`, explains the eviction order itself, by requests and by
  `BestEffort`/`Burstable`. Its chunks and `manage-resources-containers.md` fill the top 10, and
  `pod-qos.md` is first at 26 (fixed) and 88 (structural).

**Pattern: two kinds of miss.**
- **Wording.** The question's words match a neighbouring page better than the answering page
  (q09, q10, q18).
- **Crowding.** One strong page takes most of the 10 slots (q16, q19). This is the 6.8 rule
  (k counts chunks, not pages) working as intended.

## Step 7.0: loose ends from Step 6 (2026-11-23)

**The planner setting moved into the code.** `rag.db.connect()` now runs
`set random_page_cost = 1.1` next to the timeouts. It works on a fresh container and on
Supabase, and needs no `ALTER DATABASE` privilege. A fake-connection test checks that the
helper issues it.
- The database-level setting from 2026-11-21 is reset: a plain `psql` session on the container
  now shows the stock 4.
- With only the `connect()` setting, `check_recall.py` still plans both strategies through
  their HNSW index, and recall is fixed 1.000 and structural 1.000 (20/20 each, ef_search 40).

**The integration tests have their own database.** On 2026-11-21 they ran against the dev
database by mistake. They roll back, so nothing changed, but the mistake shouldn't be possible.
- **Setup.** `prag_test` lives in the same container
  (`docker exec prag-db psql -U postgres -c "create database prag_test"`), and `.env` has
  `TEST_DATABASE_URL` pointing at it.
- **The fixture.** A session-scoped fixture, `integration_database_url` in `tests/conftest.py`,
  migrates `prag_test` once per run. The migration logic moved to `rag.migrate`, so the fixture
  and `scripts/migrate.py` share it.
- **The guard.** The fixture refuses to run, before connecting, when `TEST_DATABASE_URL` names
  the `DATABASE_URL` database. Host, port and database name are compared with libpq's defaults
  filled in, so `127.0.0.1` for `localhost`, another user or extra options don't get past it.
  Checked live: pointed at the dev database, all 7 integration tests error with the refusal,
  and the dev data is unchanged.
- **The stale test now runs.** `test_embed_pending_writes_and_resumes` inserted chunks without
  `source_hash`, which migration 003 made NOT NULL. It failed on `prag_test` before the fix and
  passes after.
- **The k = 50 `ef_search` test seeds its own rows.** It used to read the dev database's
  chunks and would always skip on an empty `prag_test`. It now commits 100 fixed chunks,
  deletes them afterwards, and turns off `enable_seqscan` and `enable_sort` so HNSW is the only
  plan left.
  - **Random 1,536-dimensional vectors broke the exact count.** They are nearly orthogonal, and
    HNSW returned 39 rows at ef_search 40. The seeds are now random in 8 dimensions, which gives
    40.
  - **The assertion is "at most ef_search".** pgvector picks HNSW levels at random, so the
    graph isn't deterministic. An exact sort would return all 50, so the assertion still proves
    the index was used.

### Question set v2 (tag `questions-v2`)

From here on, every result uses `questions-v2`. No configuration results existed yet, so there
is nothing to rerun. Two changes from v1:

1. **q02 was reworded after the v1 tag.** "My pod is stuck in ImagePullBackOff. What does that
   status mean?" became "… What does that mean?". The label and evidence are unchanged.
   - The edit went in with the 2026-11-20 docs commit (`2c4a5f7`), after `questions-v1` was
     tagged, so the file and the tag disagreed until now.
   - Reason: not written down when the edit was made.
2. **q18 gains `tasks/job/automated-tasks-with-cron-jobs.md`.** The omission was found through
   the Step 6.9 peek: the page was fixed's first hit for q18 but unlabelled.
   - **Reading it confirmed it answers the scheduling half,** as `cron-jobs.md` does. It says it
     "shows how to run automated tasks using Kubernetes CronJob object", and it walks through
     the CronJob creating Jobs. It says nothing about retries; `job.md` covers that half, as
     before.
   - **This corrects a missing label.** The question text is unchanged.
   - **Effect on q18.** Fixed goes from a miss to rank 1, and structural from rank 8 to rank 2.
     recall@10 now counts three pages: fixed 0.33, structural 0.67. A run that finds both
     concept pages but not the task page now scores 0.67 on q18, not 1.0.

The validator reports OK on v2: all evidence found, 28 labels across 25 documents.

**Peek rerun on v2** (all 20 query vectors from the cache; the cache file is unchanged). The
Step 6.9 tables above used the v1 labels with q02 already reworded. Only q18 differs:

| | fixed | structural |
|---|---|---|
| hit@1 | 11/20 | 9/20 |
| hit@5 | 16/20 | 17/20 |
| hit@10 | 18/20 | 18/20 |
| MRR | 0.67 | 0.61 |

Multi questions now reach hit@5 6/6 under both strategies, with MRR 0.69 / 0.83.

## Step 7.1: predictions before any keyword or hybrid run (2026-11-23)

Drafted by the agent, committed before results (the student didn't edit them). Written before
`keyword.py` or fusion exists, from the Step 6.9 peek alone. Checked after the
runs; a wrong prediction stays here with its result. The baseline is vector search on
`questions-v2`. Under v2 the wording misses are q09 and q10 (q18's label fix took it out of the
miss list), and the crowding cases are q16 (fixed) and q19.

**1. Wording misses: keyword search won't help them, and on q10 it will make things worse.**
- **q09:** `probes.md` never says "freeze", and "restart" is everywhere in the `pod-lifecycle.md`
  sections that already crowd the vector list. The keyword list should share vector's mistake,
  so `probes.md` stays outside the hybrid top 10 under both strategies.
- **q10:** "reserve" stems to the same lexeme as the title of `reserve-compute-resources.md`,
  while `taint-and-toleration.md` says "dedicate", "nodes" and "users", not "reserve",
  "machines" or "team". Keyword search should rank the wrong page even higher, and
  `taint-and-toleration.md` stays outside the top 10.
- Full-text search matches stems, not meaning. Paraphrase questions are the case it is worst
  at, so I expect hybrid hit@5 on paraphrase questions to be no better than vector's 3/7 and 4/7.

**2. Crowding: fusion breaks it up only where the two lists disagree.**
- **q16 (fixed):** the question names both objects, and `deployment.md` says "Deployment" far
  more often than any StatefulSet page. The keyword list should put a `deployment.md` chunk
  high, so the lists disagree and RRF lifts `deployment.md` into the top 10 (it is at 17 now).
  Recall@10 goes from 0.50 to 1.00.
- **q19:** "evict" and "memory" are the vocabulary of `node-pressure-eviction.md`, the page
  that already crowds the vector list. The lists should agree, so fusion reinforces the crowding
  and `pod-qos.md` stays outside the top 10. Recall@10 stays 0.50.
- **The rule being tested:** RRF can only promote a page that one list ranks well. Where both
  lists favour the same page, fusion makes the crowding worse.

**3. Hybrid will make some things worse, mostly where vector is already strong.**
- **Identifier questions have almost no room to improve** (vector hit@5 7/7 under both
  strategies, MRR 0.93 / 0.82), so the only way to move is down. I expect hit@5 to stay 7/7 but
  MRR to drop on at least one question.
- **The likeliest drops are q01 and q17.** Their key term appears on many pages
  (`terminationGracePeriodSeconds` on about 8, Docker on about 12). Postgres keeps a camelCase
  name as one token, so every page that mentions the field matches equally well, and
  `ts_rank_cd` favours pages that repeat it over the one page that explains it.
- **RRF can push a vector rank-1 page down.** A page that is first in vector and absent from
  keyword scores 1/(k+1). A page ranked third in both lists scores 2/(k+3), which is higher for
  any k above 1. I expect at least one question that vector has at rank 1 to drop out of rank
  1 under hybrid.
- **Overall prediction:** hybrid hit@10 is within one question of vector's 18/20, and hybrid MRR
  ends up *lower* than vector MRR on at least one strategy.

## Step 7.2: keyword search and the AND trap (2026-12-01)

**The container moved to port 5434.** `etsy-finance-dev`, another project's Postgres, had
taken 127.0.0.1:5433 while `prag-db` was stopped, so `prag-db` could not start. It was
recreated on 127.0.0.1:5434 with the same `prag-data` volume, and both URLs in `.env` now use
5434. The data survived: 446 documents and all 6,364 chunks embedded. Nothing ran against 5433.

`src/rag/retrieve/keyword.py`: `search_keyword(conn, query, strategy, k=10, mode="or")`
returns `list[Hit]` with `source="keyword"` and `ts_rank_cd` as the score (higher is better).
`ts_rank_cd` is BM25-like, not BM25. It has no inverse document frequency, and at the default
normalisation it ignores chunk length.
- **The OR query.** `websearch_to_tsquery`'s `&` are swapped for `|`, and ranking does the
  rest. Phrases keep their `<->`.
- **A known hole: negation.** A `-word` in the query becomes `| !'word'`, which matches almost
  every chunk. None of the 20 questions has one.
- **Ties.** `c.id` breaks ties in `ts_rank_cd`, so the same query always returns the same list.

**The AND trap, measured** (`scripts/keyword_and_trap.py`, which prints counts only):

| | AND: questions with zero rows | OR: questions with zero rows | OR: median matching chunks |
|---|---|---|---|
| fixed | 10/20 | 0/20 | 1,650 of 2,227 (74%) |
| structural | 13/20 | 0/20 | 2,387 of 4,137 (58%) |

- **In AND mode, keyword search gives up on half the set or more.** It returns nothing for
  q01 and q05, identifier questions with an exact field or term, under both strategies, and
  for q02 under structural. Hybrid with AND would quietly be vector search alone on those.
- **Structural is hit harder** (13 vs 10). Its chunks are smaller, so fewer of a question's
  stems land in the same chunk.
- **OR has the opposite problem.** It never returns zero rows, but it matches most of the
  table, because stems like "run", "default" and "pod" are everywhere. Selection is left
  entirely to `ts_rank_cd`, which can't tell a rare stem from a common one.

**Query plans (`explain analyze`, q01).**
- **AND uses the index:** `Bitmap Index Scan on chunks_tsv_idx`, then a `Bitmap Heap Scan`,
  with the strategy as a filter.
- **OR doesn't use the index, and that is the planner being right.** q01's OR query matches
  1,835 of 2,227 fixed chunks. Reading every chunk of the strategy through
  `chunks_strategy_idx` and filtering is cheaper than a bitmap over most of the table, so the
  GIN index only pays off for selective queries.
- **Not a bug, and not worth forcing.** At this corpus size every plan takes milliseconds.

## Step 7.3: fusion (2026-12-01)

`src/rag/retrieve/fuse.py`: `rrf(lists, k=60, limit=10)` is pure and returns Hits with
`source="rrf"`, ranked 1..limit.
- **Ties break by best single rank, then by `chunk_id`.**
- **Rank is the position in each list,** as in `eval/metrics.py`.
- **Scores add up as exact `Fraction`s** and become floats only on output, so a tie never
  depends on the order the lists are passed in. A chunk that appears twice in one list is
  refused rather than counted twice.

**The guide's tie case never tests the best-rank rule.** In row 1, A and B both have best
rank 1, so `chunk_id` decides it. In a mutation check that broke ties by id alone, row 1 still
passed.
- **A case that does test it:** ranks (3, 24) and (12, 12) tie exactly at k = 60
  (1/63 + 1/84 = 2/72 = 1/36).
- **The new test gives the best-rank-3 chunk the larger id,** so only the best-rank rule puts
  it first. It fails under that mutation.

## Step 7.4: hybrid search (2026-12-01)

`src/rag/retrieve/hybrid.py`: `search_hybrid(conn, client, query, strategy, k=10, candidates=50)`
takes 50 vector and 50 keyword candidates and returns the top 10 after RRF. It returns a
`HybridSearch` with:
- the hits;
- how many candidates each side supplied;
- the time of each part: embedding, the vector database query, keyword search and fusion.

Keyword search runs in OR mode, because in AND mode half the questions get no keyword
candidates (7.2).

**Live check** (`scripts/check_hybrid.py`, every question under both strategies; it prints
counts and times only, no ranks):
- **Vector search returns all 50 candidates for every question,** under both strategies. Step
  6's `ef_search = max(40, 2k)` does its job; at the default 40, fusion would never see
  candidates 41 to 50.
- **Keyword search also returns 50 for every question,** because in OR mode most chunks match
  (7.2).
- **Embedding takes 0 ms:** all 20 query vectors come from the cache, and the cache file is
  unchanged. On a cache miss this part is an OpenAI round trip and dominates.

**Latency baseline for Step 8**, on the local container, warm second run (median / max):

| | vector DB | keyword | fusion |
|---|---|---|---|
| fixed | 5.6 / 12.4 ms | 10.0 / 19.6 ms | 0.3 / 0.8 ms |
| structural | 2.9 / 4.0 ms | 10.4 / 28.8 ms | 0.5 / 0.8 ms |

- **Keyword search is the slow side,** at about twice the HNSW query's time. In OR mode it
  ranks most of the strategy's chunks with `ts_rank_cd` before taking the top 50.
- **The first, cold run was slower on the vector side:** maxima of 77 and 109 ms while the
  HNSW index pages loaded. Keyword and fusion times were about the same.
- **Fusion costs under a millisecond.**
- **These numbers come from the local container,** not Supabase, where each round trip
  measured about 300 ms (Step 6).

## Step 7.5: vector vs keyword vs hybrid (2026-12-01)

`scripts/peek_vector.py` became `scripts/peek_retrieval.py`. It runs three modes, both
strategies and all 20 `questions-v2` questions, with k = 10 for the metrics.
- **Depth.** Each mode is also fetched to depth 50, which is hybrid's candidate count, so a page
  just outside the top 10 shows its rank (`21→miss`).
- **`--show-changes`** prints the hybrid top 10 for each changed question, with every hit's
  vector and keyword rank.
- **No API calls:** all query vectors came from the cache, and the cache file is unchanged.
- **The vector baseline is the k = 10 search,** identical to the 7.0 v2 peek. In 5 of the 40
  searches, its top 10 differs from the first 10 of a k = 50 search, which runs with
  `ef_search` 100 instead of 40, so the order of HNSW results depends a little on `ef_search`.
  Hybrid uses the k = 50 vector list.

| | hit@1 | hit@5 | hit@10 | MRR | recall@10 (multi) |
|---|---|---|---|---|---|
| vector, fixed | 11/20 | 16/20 | 18/20 | 0.67 | 0.72 |
| keyword, fixed | 6/20 | 11/20 | 13/20 | 0.42 | 0.58 |
| hybrid, fixed | 10/20 | 14/20 | 16/20 | 0.59 | 0.72 |
| vector, structural | 9/20 | 17/20 | 18/20 | 0.61 | 0.86 |
| keyword, structural | 8/20 | 12/20 | 12/20 | 0.46 | 0.42 |
| hybrid, structural | 11/20 | 13/20 | 17/20 | 0.62 | 0.64 |

hit@5 and MRR by type:

| | identifier | paraphrase | multi |
|---|---|---|---|
| vector, fixed | 7/7, 0.93 | 3/7, 0.39 | 6/6, 0.69 |
| keyword, fixed | 5/7, 0.57 | 1/7, 0.18 | 5/6, 0.51 |
| hybrid, fixed | 5/7, 0.73 | 4/7, 0.36 | 5/6, 0.69 |
| vector, structural | 7/7, 0.82 | 4/7, 0.22 | 6/6, 0.83 |
| keyword, structural | 5/7, 0.61 | 2/7, 0.19 | 5/6, 0.62 |
| hybrid, structural | 6/7, 0.79 | 2/7, 0.32 | 5/6, 0.77 |

**Noise floor.** One question is 5 points of the 20 overall, 14 points within a type of 7, and
17 points within multi. Only counts are reported below, and a one-question change isn't treated
as a finding.

**Result: on this set, hybrid is worse than vector search alone.**
- **Fixed:** hybrid loses 2 questions at hit@5 and 2 at hit@10.
- **Structural:** hybrid loses 4 questions at hit@5 and 1 at hit@10.
- **MRR:** it drops on fixed (0.67 to 0.59) and is flat on structural (0.61 to 0.62, within
  noise).
- **Multi recall:** the same on fixed (0.72), down on structural (0.86 to 0.64).
- **Rank changes:** 23 of the 40 question-strategy pairs changed rank or recall. 9 improved,
  13 got worse, and 1 was mixed.

### Changes, one line each (vector → hybrid: first relevant rank, then recall for multi)

The same mechanism comes up again and again. A chunk that sits in the middle of *both* lists
beats a chunk that is first in only one: 1/(60+a) + 1/(60+b) beats 1/61 for any a, b up to
about 60. Keyword search often finds no chunk of the answering page in its top 50, either
because the question avoids that page's terms by design, or because `ts_rank_cd` has no IDF,
so a rare word like `ImagePullBackOff` counts no more than "pod". When that happens, vector's
top page has only one vote.

Fixed:
- **q01, worse (2 → 7).** Keyword has no `pod-lifecycle.md` chunk in its top 50. Its top hits
  are generic "default value" chunks (CRDs, namespace CPU defaults, declarative config). Chunks
  ranked moderately by both lists (`probes.md` v1/kw3, `declarative-config.md` v8/kw2) move
  above `pod-lifecycle.md` (v2, kw none).
- **q02, worse (1 → 11, a miss).** `images.md` is absent from keyword's top 50. Keyword ranks
  `pod-lifecycle.md` and `disruptions.md` first on "pod", "stuck" and "mean", and those chunks,
  also in vector's 13–34 range, take the top 10.
- **q08, worse (1 → 4).** `disruptions.md` is not in keyword's top 50: the question avoids
  "disruption budget" by design. `flow-control.md` (v6/kw3), `replicationcontroller.md` and
  `zookeeper.md`, present in both lists, move ahead of it.
- **q11, better (2 → 1).** A `manage-resources-containers.md` chunk at v10/kw8 rises to first,
  above `assign-memory-resource.md` (v1, kw none).
- **q12, better (10 → 4).** The `network-policies.md` chunk is in both lists (v10/kw47). But
  keyword's `disruptions.md` chunks (kw1, 6, 15) take ranks 1–3: noise brought in by keyword
  search.
- **q13, worse (7 → 21, a miss).** No autoscaling page is in keyword's top 50: the question
  avoids "autoscale". "copies", "app" and "traffic" pull `deployment.md`, `scale-intro.md` and
  `management.md` up.
- **q15, better (3 → 1; recall 1.00 → 1.00).** A `secret.md` chunk at v4/kw3 moves to first.
- **q16, better (rank 1 → 1; recall 0.50 → 1.00).** `deployment.md` goes from v17 to second
  because keyword ranks it first. This is the crowding fix predicted in 7.1.
- **q17, worse (rank 2 → 2; recall 1.00 → 0.50).** `container-runtimes.md` (v10, kw none)
  falls to 21. Docker pages present in both lists push it out.
- **q18, worse (1 → 9; recall 0.33 → 0.33).** "Which Kubernetes objects" makes keyword rank
  "Objects In Kubernetes" first, and generic object-management pages from both lists fill the
  top 8. The CronJob task page (v2 in the k = 50 list, kw none) lands at 9.
- **q20, better (3 → 2; recall 1.00 → 1.00).** An `ingress.md` chunk at v3/kw3 moves up.

Structural:
- **q01, better (4 → 3).** A `pod-lifecycle.md` chunk at v7/kw50 picks up a little from
  keyword.
- **q02, worse (1 → 6).** Same cause as on fixed: `images.md` isn't in keyword's top 50.
  Chunks from `pod-lifecycle.md`, `pod-failure-policy.md` and `static-pod.md`, in both lists,
  move above it.
- **q04, better (2 → 1).** `deployment.md`'s "Rolling Back a Deployment" (v2/kw3) moves above
  `update-deployment-rolling.md` (v1/kw38).
- **q08, worse (4 → 9).** Keyword has no `disruptions.md` chunk, as on fixed. Keyword-only
  chunks (kubeadm high availability, init containers) take slots.
- **q11, better (3 → 1).** "How Kubernetes applies resource requests and limits" at v7/kw1.
- **q12, worse (3 → 8).** Keyword's first hit is `disruptions.md` "PodDisruptionBudget
  example", and chunks from both lists (v27–49) move above `network-policies.md` (v3).
- **q13, worse (8 → 19, a miss).** As on fixed: no autoscaling page in keyword's top 50, and
  canary, rolling-update and readiness-probe chunks from both lists fill the top 10.
- **q14, better (2 → 1).** An `init-containers.md` chunk at v3/kw17.
- **q15, worse (rank 1 → 1; recall 1.00 → 0.50).** `configmap.md` (v1; kw 18 at best) falls
  to 16. `secret.md` and encryption pages present in both lists push it out.
- **q17, mixed (2 → 1; recall 1.00 → 0.50).** The dockershim page rises to first (v2/kw1), but
  `container-runtimes.md` (v3, kw none) falls to 13.
- **q18, worse (2 → 8; recall 0.67 → 0.33).** As on fixed, "objects" pages rise.
  `tasks/_index.md` and the CronJob task page are vector-only and fall to 7 and 8.
- **q20, worse by one (1 → 2; recall 1.00 → 1.00).** Keyword's `expose-intro.md` (v20/kw3)
  takes first place.

### The Step 7.1 predictions, checked

1. **Wording misses.**
   - **Right:** keyword search doesn't help them. q09 and q10 stay misses in all three modes;
     keyword finds neither `probes.md` nor `taint-and-toleration.md` in its top 50.
   - **Can't be tested:** "q10 gets worse". It was already outside the top 10.
   - **Wrong for fixed, by one question:** "paraphrase hit@5 no better than vector". Hybrid
     paraphrase hit@5 is 4/7 vs 3/7 on fixed (q12), and 2/7 vs 4/7 on structural.
2. **Crowding.**
   - **Right:** q16 (fixed) went from recall 0.50 to 1.00, with `deployment.md` from 17 to 2,
     because keyword ranked it first.
   - **q19's outcome was right, but the reason was wrong.** `pod-qos.md` stays out, with recall
     unchanged at 0.50 under both strategies. But on fixed the lists *disagreed*: keyword ranks
     `pod-qos.md` 4th, vector 26th. Fusion still left it at 21, because `node-pressure-eviction.md`
     chunks sit high in both lists and outscore it. Disagreement is necessary but not enough.
3. **Hybrid makes things worse.**
   - **Right:** identifier MRR drops (0.93 to 0.73 fixed, 0.82 to 0.79 structural). Vector
     rank-1 pages lose first place (q02 and q08 on fixed; q02, q15's `configmap.md` and q20 on
     structural). Hybrid MRR is lower on fixed.
   - **Wrong:** "identifier hit@5 stays 7/7". It fell to 5/7 (fixed) and 6/7 (structural).
   - **Not the question I picked:** I named q01 and q17. q01 got worse on fixed, and q17 lost
     recall. But the biggest loss was q02, because of the missing IDF: `ImagePullBackOff` is
     rare, yet it counts no more than "pod".
   - **Wrong for fixed:** "hit@10 within one question of 18/20". Fixed fell to 16/20.
     Structural fell to 17/20, which is within one.

## Step 7.6: tests (2026-12-02)

The guide's seven tests all exist. Four were new or tightened today:
- **OR mode has `|` and never `&`.** The swap happens in Postgres, so the test reads the tsquery
  Postgres builds for q01 (via `tsquery_sql(mode)`, now public). It needs the test database
  rather than nothing.
- **RRF ties are deterministic** across every ordering of the input lists and across repeated
  runs. Every chunk in that test ties with another.
- **A known identifier finds its chunk,** and **AND returns nothing for q01's full wording**
  while OR finds the chunk that holds the answer.
- **A finding while writing the identifier test.** Seeded with "Controllers control the state
  of the cluster", the identifier chunk came *second*: `control` matched twice (0.2) and
  `terminationgraceperiodsecond` once (0.1). This is the no-IDF mechanism behind q02 in 7.5.
  It is now pinned by its own test, `test_no_idf_a_repeated_common_word_outranks_a_rare_identifier`.
  The identifier test uses neutral distractors, and the seed data was not bent to hide the
  behaviour.

## Step 8.1: reranking predictions, before any reranking run (2026-12-02)

Drafted by the agent, committed before results (the student didn't edit them; the student
writes at least the headline prediction in Step 9). Written before `rerank()` has a body or
any reranked result exists. They are based on the
Step 7.5 runs (50-candidate pools) and chunk lengths from ingestion; nothing has been reranked.
To be checked in Step 8.5; a wrong prediction stays here with its result.

**Setup.** Model `cross-encoder/ms-marco-MiniLM-L-6-v2` at revision `233902d`, on CPU. Pools
of 50 candidates:
- **vector + rerank:** vector's top 50.
- **hybrid + rerank:** the fused top 50.

Eight rows: vector, hybrid, vector + rerank and hybrid + rerank, on both strategies.

**The pool ceiling.** A reranker can only reorder its pool, so a labelled page missing from the
pool stays missed. From the 7.5 pools:

| Question | Labelled page | In the pool? |
|---|---|---|
| q10 | `taint-and-toleration.md` | none of the 4 pools |
| q09 | `probes.md` | only structural vector, at 39 |
| q13 | `horizontal-pod-autoscale.md` | structural only (vector 13, hybrid 27); the walkthrough page is in all 4 |
| q18 | `cron-jobs.md` | only fixed vector, at 49 |
| q19 | `pod-qos.md` | fixed only (vector 26, hybrid 21) |

So the most each reranked row can reach at hit@10 is 18/20, except vector + rerank on
structural, which can reach 19/20.

**Predictions:**
1. **Reranking recovers pages that fusion buried, when they are in the pool.**
   - **q02:** `images.md` (hybrid pool 11 fixed, 6 structural; vector 1) returns to the top 3
     in all four reranked rows. Its chunk is the ImagePullBackOff section itself.
   - **q08 and q13:** they return to the top 10 under hybrid + rerank on both strategies. q08's
     `disruptions.md` is at 4 and 9; q13's walkthrough at 21 and 19.
   - **Identifier hit@5 goes back to 7/7** in every reranked row.
2. **The pool ceiling holds.**
   - **q10** stays missed in every row.
   - **q09** stays missed everywhere except, possibly, vector + rerank on structural (`probes.md`
     at 39). I predict it *does* come back into that row's top 10: a cross-encoder reading
     "running but unable to make progress" next to "freezes … restart automatically" is the
     paraphrase case it is built for. Low confidence.
3. **The control: keyword candidates add nothing measurable once a reranker judges them.**
   - **On hit@5 and MRR,** vector + rerank ≥ hybrid + rerank, by at most one question.
   - **Why:** the hybrid pool swaps vector candidates for keyword ones, and the 7.5 detail shows
     those are mostly generic matches ("objects", "default value", "pod"). It also pushes some
     answering pages deeper or out (q09's `probes.md`, q18's `cron-jobs.md`).
4. **Reranking beats no reranking, against the stronger baseline too.**
   - hybrid + rerank beats hybrid by at least 2 questions at hit@5 on each strategy.
   - Against vector alone, the gain is smaller and mostly in paraphrase MRR.
5. **Crowding isn't fixed.** The reranker scores each chunk on its own, so several chunks of
   one strong page can still fill the top 10. Multi recall@10 doesn't rise systematically. q19
   stays at 0.50 on structural, where `pod-qos.md` isn't in the pool.
6. **Truncation is mostly a fixed-chunk problem.**
   - **Fixed:** chunks are 500 cl100k tokens (median 500). WordPiece usually needs more tokens
     than cl100k for this text, and the query and heading add more, so over 80% of fixed pairs
     exceed 512 and lose their tail.
   - **Structural:** median 176 and 90th percentile 451 tokens, so under 25% exceed 512.
7. **Reranking dominates latency.** 50 pairs per query on CPU: p50 of 150–400 ms, against
   about 15 ms for vector, keyword and fusion together (7.4). That is 10 to 25 times the rest of
   the search.

## Step 8.5: reranking results (2026-12-03)

`scripts/peek_retrieval.py` now also runs vector + rerank and hybrid + rerank. Each reranks a
pool of 50: vector's top 50, or the fused top 50. Keyword stays in the output for context, so
there are ten rows, which include the eight planned. The model is
`cross-encoder/ms-marco-MiniLM-L-6-v2` at revision `233902d`, on CPU, loaded once, with one
warm-up call before any timing.
- **No API calls:** all query vectors came from the cache, and the cache file is unchanged.
- **Deterministic:** two full runs produced identical rankings.

| | hit@1 | hit@5 | hit@10 | MRR | recall@10 (multi) |
|---|---|---|---|---|---|
| vector, fixed | 11/20 | 16/20 | 18/20 | 0.67 | 0.72 |
| hybrid, fixed | 10/20 | 14/20 | 16/20 | 0.59 | 0.72 |
| vector + rerank, fixed | 10/20 | 16/20 | 17/20 | 0.64 | 0.86 |
| hybrid + rerank, fixed | 10/20 | 16/20 | 17/20 | 0.65 | 0.86 |
| vector, structural | 9/20 | 17/20 | 18/20 | 0.61 | 0.86 |
| hybrid, structural | 11/20 | 13/20 | 17/20 | 0.62 | 0.64 |
| vector + rerank, structural | 12/20 | 15/20 | 16/20 | 0.68 | 0.72 |
| hybrid + rerank, structural | 12/20 | 15/20 | 16/20 | 0.66 | 0.72 |

hit@5 and MRR by type:

| | identifier | paraphrase | multi |
|---|---|---|---|
| vector, fixed | 7/7, 0.93 | 3/7, 0.39 | 6/6, 0.69 |
| hybrid, fixed | 5/7, 0.73 | 4/7, 0.36 | 5/6, 0.69 |
| vector + rerank, fixed | 7/7, 0.76 | 3/7, 0.35 | 6/6, 0.83 |
| hybrid + rerank, fixed | 7/7, 0.76 | 3/7, 0.38 | 6/6, 0.83 |
| vector, structural | 7/7, 0.82 | 4/7, 0.22 | 6/6, 0.83 |
| hybrid, structural | 6/7, 0.79 | 2/7, 0.32 | 5/6, 0.77 |
| vector + rerank, structural | 7/7, 0.93 | 2/7, 0.24 | 6/6, 0.89 |
| hybrid + rerank, structural | 7/7, 0.93 | 2/7, 0.21 | 6/6, 0.89 |

Noise floor as in 7.5: one question is 5 points overall and 14 within a type of 7. Counts below.

**Results**
1. **Reranking repairs what fusion broke.**
   - hybrid + rerank beats hybrid by 2 questions at hit@5 on both strategies.
   - Identifier hit@5 goes back to 7/7 in every reranked row.
2. **Reranking doesn't beat vector search alone.**
   - **Fixed:** hit@5 is the same (16/20). hit@10 drops by one question, which is noise. MRR
     falls from 0.67 to 0.64–0.65. Multi recall rises from 0.72 to 0.86.
   - **Structural:** hit@5 and hit@10 both drop by 2 questions (q08 and q13, both
     paraphrase), while MRR rises from 0.61 to 0.66–0.68 and multi recall falls from 0.86 to
     0.72.
3. **The control: once reranked, keyword candidates add nothing measurable.**
   - vector + rerank and hybrid + rerank have identical hit@1, hit@5 and hit@10 on both
     strategies, and MRR within 0.02.
   - Whatever keyword search contributes before reranking, the reranker rescores it away.
4. **Where reranking loses: paraphrase questions whose words point at a neighbouring page.**
   - q08 gets worse in all four reranked rows. q13 drops out of the vector rows' top 10 and
     stays out of the hybrid rows'.
   - In both, every candidate scores low (q08 between −3.9 and −8.9), so the model isn't
     confident about any of them. It prefers pages that share the question's words:
     "maintenance" and "copies" for q08, "scaling" and "copies" for q13.

**Truncation** (pairs over the model's 512-token limit, so the end of the chunk is cut off):

| pool | fixed | structural |
|---|---|---|
| vector top 50 | 719/1,000 (72%) | 96/1,000 (10%) |
| fused top 50 | 814/1,000 (81%) | 231/1,000 (23%) |

- **Fixed chunks** are mostly exactly 500 cl100k tokens, and WordPiece needs more tokens than
  that for the same text, so most fixed pairs are cut off.
- **The fused pool has more truncated pairs** than the vector pool on both strategies, because
  keyword search favours longer chunks with more matching words.

**Reranking latency** (50 pairs per query, CPU, warm model, the 20 questions per row;
`perf_counter` around the `rerank()` call only):

| | p50 | p95 | max |
|---|---|---|---|
| vector + rerank, fixed | 2,275 ms | 2,776 ms | 3,070 ms |
| hybrid + rerank, fixed | 2,068 ms | 2,738 ms | 3,438 ms |
| vector + rerank, structural | 1,453 ms | 1,805 ms | 2,356 ms |
| hybrid + rerank, structural | 1,591 ms | 2,558 ms | 3,482 ms |

- **With 20 queries per row, p95 is the 19th-smallest value,** so treat it as "a slow query",
  not a stable tail. Across four runs the p50s ranged from 1.2 to 2.3 s.
- **Reranking is the whole latency.** In a traced run of all 80 query and strategy
  combinations, the searches took 3.4 s in total, about 40 ms per query for vector, keyword and
  hybrid together. Reranking took 134 s, about 1.7 s per query: roughly 40 times the searches.
- **Fixed pools are slower,** because long fixed pairs fill the 512-token window, while
  structural ones are shorter.
- **Measured on a MacBook on battery.** On mains power the numbers may be lower.

**Why a full run took 25–53 minutes of wall time for about 2.5 minutes of work.**
- **The symptom.** The timed sections never grew. A traced run of the same code took 144 s.
  A run that dumped its Python stack every 30 s wrote 4 dumps in 32 minutes.
- **The power log explains it.** The Mac was on battery in Deep Idle sleep, waking for 20–30 s
  at a time ("DarkWake … Sleep Service Back to Sleep … Using Batt"). The process ran only
  during those wakes.
- **Not a code problem.** Rankings were identical across all four full runs. `perf_counter`
  and the faulthandler timer stop while the machine sleeps, which is why the timings stayed
  consistent while wall time ballooned.
- **The fix.** Run long jobs under `caffeinate -i`. It is now in the script's usage line.

### Changes, one line each

Each line compares a reranked row with its own pool (vector → vector + rerank, hybrid →
hybrid + rerank): first relevant rank, then recall@10 for multi questions. "pool n" is where
the hit came from in the 50-candidate pool.

- **q01, better than hybrid.** Fixed: vector 2 → 2, hybrid 7 → 2. Structural: vector 4 → 2,
  hybrid 3 → 2. The "Configuration fields" chunk of `probes.md`, which mentions
  `terminationGracePeriodSeconds`, scores first (4.25–4.53); `pod-lifecycle.md`'s Pod
  Termination Flow is second.
- **q02, recovered.** Fixed: vector 1 → 2, hybrid 11 (a miss) → 2. Structural: vector 1 → 1,
  hybrid 6 → 1.
  - Structural's "Images › Updating images › ImagePullBackOff" scores 5.80.
  - On fixed, `debug-pods.md` (3.21) edges ahead of `images.md` (2.54).
- **q03, q05, q06, q07: unchanged** at rank 1 everywhere.
- **q04, mixed.** Fixed: vector 1 → 3, hybrid 1 → 3. Structural: vector 2 → 1, hybrid 1 → 1.
  - On fixed, `update-deployment-rolling.md` (5.86) and the rolling-update tutorial (5.11)
    outscore every `deployment.md` chunk.
  - On structural, "Rolling Back to a Previous Revision" scores 5.97 and moves to first.
- **q08, worse in every row.** Fixed: vector 1 → 8, hybrid 4 → 8. Structural: vector 4 → 25
  (a miss), hybrid 9 → 29 (a miss). All scores are negative. ZooKeeper's "Surviving
  maintenance" and "Updating your application without an outage" outrank `disruptions.md`.
- **q09, still missed.** In structural vector + rerank, `probes.md` rises from pool 39 to 12,
  closer but still outside the top 10. It isn't in the other pools.
- **q10, still missed:** it is in no pool.
- **q11, better.** Fixed: vector 2 → 1, hybrid 1 → 1. Structural: vector 3 → 1, hybrid 1 → 1.
  "Requests and limits" (6.20) leads on structural.
- **q12, mixed.** Fixed: vector 10 → 3, hybrid 4 → 2 (better). Structural: vector 3 → 6,
  hybrid 8 → 9 (worse). "Accessing the MySQL instance" scores highest (4.8–5.1) on the words
  "database pod", above `network-policies.md`.
- **q13, worse.** Vector falls out of the top 10: fixed 7 → 31, structural 8 → 23. Hybrid was
  already a miss and falls further: fixed 21 → 29, structural 19 → 25. `management.md`, `scale-intro.md` and manual scaling
  outrank both autoscaling pages, including structural's `horizontal-pod-autoscale.md`, which
  was in the pool.
- **q14, worse in hybrid, structural:** 1 → 3. A configuration index chunk, "Init container
  helper", and the init-container task page move above `init-containers.md`. Vector is
  unchanged.
- **q15, better.**
  - Fixed: vector 3 → 1, with `configmap.md` (pool 3) first; recall stays 1.00.
  - Structural hybrid: recall 0.50 → 1.00, with `configmap.md` going from pool 16 to rank 1.
- **q16, worse on recall: crowding.** Fixed hybrid: 1.00 → 0.50. Structural: vector
  1.00 → 0.50, hybrid 1.00 → 0.50. Several `statefulset.md` chunks and StatefulSet tutorials
  fill the top 10, and `deployment.md` drops out.
- **q17, better on recall.**
  - Fixed hybrid: 0.50 → 1.00, with `container-runtimes.md` going from 21 to 4.
  - Structural: vector rank 2 → 3 with recall unchanged at 1.00; hybrid rank 1 → 3 but recall
    0.50 → 1.00.
- **q18, better on rank.** Every row puts the CronJob task page first: fixed hybrid 9 → 1,
  structural vector 2 → 1, structural hybrid 8 → 1.
  - Recall: fixed vector 0.33 → 0.67 and fixed hybrid 0.33 → 0.67 (`job.md` comes in at 10).
    Structural vector 0.67 → 0.33, because `job.md` drops out of the top 10.
- **q19, better on fixed recall.** Vector and hybrid both go from 0.50 to 1.00: `pod-qos.md`
  moves from pool 26 to 5 and from pool 21 to 3. On structural it is unchanged, because
  `pod-qos.md` isn't in either pool.
- **q20, better.** Fixed: vector 3 → 2. Structural: hybrid 2 → 1. "What is Ingress?" scores
  5.25.

Totals:
- **First relevant rank in the top 10:** across the 80 rows (question, strategy and pool),
  reranking improved 16, worsened 14 and left 50 unchanged. This was counted from the output,
  with a miss counting as worse than any rank.
- **Multi recall:** 7 rows rose and 4 fell.

### The Step 8.1 predictions, checked

The predictions were drafted by the agent and committed before results (`e5f1fec` precedes
`2684d7a` and every reranked run).

1. **Mostly right: buried pages come back when they are in the pool.**
   - q02's `images.md` is in the top 3 of all four reranked rows (2, 2, 1, 1).
   - Identifier hit@5 is 7/7 in every reranked row.
   - **Wrong:** "q08 and q13 return to the top 10 under hybrid + rerank".
     - q08 got worse in all four reranked rows.
     - q13 dropped out of the top 10 in both vector + rerank rows, and its hybrid rows stayed
       misses.
2. **Pool ceiling: right for q10; my q09 call was wrong.**
   - q10 stays missed.
   - q09 *did* move under structural vector + rerank, from 39 to 12, but not into the top 10.
   - No reranked row went above the ceiling. The best was 17/20 hit@10, which doesn't reach
     the ceiling.
3. **The control: right.** Keyword candidates add nothing measurable once reranked: identical
   hit@k on both strategies, and MRR within 0.02.
4. **Half right.**
   - **Right:** hybrid + rerank beats hybrid by 2 questions at hit@5 on both strategies.
   - **Wrong:** "against vector alone, a smaller gain, mostly in paraphrase MRR". There is no
     gain over vector alone. Structural hit@5 and hit@10 both fall by 2 questions, and
     paraphrase MRR moves by under 0.05.
5. **Mostly wrong.**
   - **Right:** crowding still happens (q16 loses `deployment.md` in three rows), and q19
     stays at 0.50 on structural.
   - **Wrong:** "multi recall doesn't rise systematically". On fixed it rose from 0.72 to 0.86
     in both reranked rows (q17, q18, q19). On structural it fell from 0.86 to 0.72.
6. **Truncation: right in direction, a little high on fixed.**
   - Fixed: 72% (vector pool) and 81% (fused pool), against my "over 80%".
   - Structural: 10% and 23%, against my "under 25%".
7. **Latency: wrong by about 5 times.** I predicted a p50 of 150–400 ms; it was 1.5–2.3 s.
   The ratio was larger too: roughly 40 times the searches, not 10–25. Long fixed pairs filling
   512 tokens make it worse.

### Limitations recorded before Step 9

**Truncation limits the fixed-chunk reranked results.**
- **The size of the problem.** The reranker cuts off 72% (vector pool) and 81% (fused pool)
  of fixed-chunk pairs, against 10% and 23% on structural.
- **The cause.** Its WordPiece tokenizer splits code and YAML into many more pieces than
  `cl100k_base`, so a 500-token fixed chunk plus the query runs past 512.
- **What it means.** On fixed chunks the reranker mostly judges partial text, and anything
  past the cut-off point is never seen.
- **Treat the fixed-chunk reranked rows as "reranking on truncated text",** not as a clean
  measure of reranking.
- **Not fixed now.** Changing chunking or scoring because of these results would be tuning on
  the test set.
- **Week 4 experiment.** Score each chunk in overlapping 512-token windows and keep the best
  window's score. Run it on a fresh question set or with the change decided in advance.

**Latency rules out reranking 50 candidates on CPU in production.**
- **The numbers.** p50 is 1.5–2.3 s per query and the slowest is 3.5 s, measured on a MacBook
  CPU on battery. The searches take about 40 ms.
- **Options for later:** a smaller pool (e.g. 20, which also narrows what reranking can
  recover); an ONNX or quantized model; or a GPU. Each needs its own measurement, and a
  smaller pool needs a recall check against the 50-candidate results.
