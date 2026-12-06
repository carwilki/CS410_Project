# CFPB Complaint Search: Zero-Shot HyDE + BM25 Hybrid Retrieval

Zero-shot semantic search over the CFPB Consumer Complaint Database ([CFPB 2026](https://www.consumerfinance.gov/data-research/consumer-complaints/)): 3,851,415 complaint narratives in the full build, or a 200,000-document sample for the Docker demo. You describe your situation in plain language and get back the most similar real complaints. Retrieval uses HyDE ([Gao et al. 2023](https://aclanthology.org/2023.acl-long.99/)): a local LLM writes five hypothetical complaints, which are embedded and averaged into a query vector. This dense search is fused with BM25 through Pyserini ([Lin et al. 2021](https://doi.org/10.1145/3404835.3463238)). No training data or relevance labels are needed. On 30 evaluation queries, HyDE raises the share of top-20 results that a human grader judged to describe the same situation from 0.51 (BM25) to 0.89 (human P@20; see [Evaluation results](#4-evaluation-results)).

- Paper: [`paper/main.pdf`](paper/main.pdf) (ACL format, source in `paper/`)
- Slides and talk script: [`presentation/`](presentation/) (`CFPB_HyDE_Search.pptx`, `SCRIPT.md`)
- Every model, library and parameter choice, with its source: [`docs/DECISIONS.md`](docs/DECISIONS.md)
- Full evaluation write-up: [`eval/RESULTS.md`](eval/RESULTS.md)

## Contents

1. [Quick start for evaluators (Docker)](#1-quick-start-for-evaluators-docker)
2. [Using the app](#2-using-the-app)
3. [How it works (implementation)](#3-how-it-works-implementation)
4. [Evaluation results](#4-evaluation-results)
5. [Tests, configuration and repo layout](#5-tests-configuration-and-repo-layout)
6. [Appendix: full-scale native build (developer, optional)](#appendix-full-scale-native-build-developer-optional)
7. [References](#references)

---

## 1. Quick start for evaluators (Docker)

The Docker deployment ([Docker Compose](https://docs.docker.com/compose/)) runs everything on CPU with no GPU, Java or Python setup. It downloads a prebuilt 200k-document index, so nothing has to be built locally. Models are served by [Ollama](https://ollama.com/) inside the stack. The app is a Textual TUI, served in your browser through [textual-serve](https://github.com/Textualize/textual-serve).

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine with the Compose plugin).
- Memory for Docker (Docker Desktop: **Settings → Resources**): Ollama with `gemma4:e2b` uses about 4.6 GiB and each open browser tab about 2 GiB. A Docker VM of about 7.7 GiB (the Docker Desktop default on the test machine) runs **one tab at a time**. For more tabs or the `gemma4:e4b` generator, give Docker **12 GiB or more**.
- About **12 GB of free disk** for the app image (3.3 GB), the Ollama image, `gemma4:e2b` (4.6 GB) and the index volume (622 MiB download, 737 MB extracted).
- An internet connection for the first start (the models and the index are downloaded once).
- No data download: the Docker path uses the prebuilt index and needs no CFPB files.

### Steps

1. Clone the repo and start the stack:
   ```bash
   git clone https://github.com/carwilki/CS410_Project.git && cd CS410_Project
   docker compose up
   ```
2. Wait for the one-shot setup services to finish (first start only; see below).
3. Open **http://localhost:8000** in a browser. The search TUI appears in the page.
4. Type a description of a problem, for example `hard inquiries I don't recognize on my credit`, and press Enter.

### What happens on first start

`.env` sets `COMPOSE_PROFILES=cpu`, so a plain `docker compose up` starts these services ([Compose profiles](https://docs.docker.com/compose/how-tos/profiles/)):

| Service | Role |
|---|---|
| `ollama` | Model server ([Ollama](https://ollama.com/)), CPU only, models in volume `cfpb_ollama_models`. Serves an OpenAI-compatible API ([Ollama docs](https://docs.ollama.com/api/openai-compatibility)). |
| `models` | One-shot. Downloads the nomic-embed-text v1.5 Q4_K_M GGUF that built the index, checks its sha256 and creates the embedder in Ollama, then pulls `gemma4:e2b` (HyDE generator and LLM judge). |
| `assets` | One-shot (`main.py bootstrap --fetch`). Downloads the prebuilt 200k-document index (622 MiB) from the [v1.0 GitHub Release](https://github.com/carwilki/CS410_Project/releases/tag/v1.0), verifies its sha256 and document counts, and installs it into volume `cfpb_data`. |
| `app` | The web TUI on port 8000. Starts after `models` and `assets` have completed successfully. Ratings, HyDE logs and logs go to volume `cfpb_state`. |

The other profiles swap in `models-judge26b` / `app-judge26b` or `app-hostgpu` (see below).

**First start.** Measured from a fresh clone with a warm Docker build cache and a fast connection: 107 s from `docker compose up` until `app` started (DECISIONS DP9). Without a build cache, expect roughly 10–30 minutes, depending mostly on your connection: building the 3.3 GB app image, pulling `gemma4:e2b` (4.6 GB) and the Ollama image, and downloading the 622 MiB index. **Later starts** skip all downloads: the one-shots only confirm that the models and index are present. Each browser tab then loads the index in about 4 s.

**Search speed on CPU** (gemma4:e2b, 5 evaluation queries, DP9): bm25 about 0.01 s; hyde median 11.8 s (9.1–15.7 s); hybrid median 11.8 s (8.2–16.9 s). The first HyDE search after the model loads takes about 23 s. HyDE is slow on CPU because five hypothetical documents must be generated first. The status bar shows each stage while it runs. With `CFPB_GENERATOR=gemma4:e4b`, a HyDE search takes 20–28 s (DP7).

The Docker generator and judge are `gemma4:e2b`, a small Gemma 4 model that runs on CPU (the evaluation used larger models; see [Evaluation results](#4-evaluation-results)). The embedder is nomic-embed-text v1.5 Q4_K_M, the same weights that built the index; the query vectors must come from the embedder that built the index (see [Provider abstraction](#provider-abstraction)).

### Check that the sample is loaded

- The status bar above the input shows the index loading and then "Ready: 200,000 complaints indexed".
- Type `:bootstrap check` in the TUI. It runs the preflight (0 data zips, which is expected in Docker; the Java version; whether the embedder, generator and judge are listed by Ollama), then lists the build steps `corpus`, `bm25`, `embed` and `faiss`. All four should be `done`, followed by `READY`. The document counts are checked when `assets` installs the index; `docker compose logs assets` shows them (200,000 in each index).
- A bm25 query (`:mode bm25`, then any query) needs no model, so it is a fast way to confirm the index works.
- Without a browser: `docker compose exec app python docker/smoke_ws.py` runs one hybrid search and exits 0 on success.

### Stop, restart, reset

```bash
docker compose down          # stop (keeps the volumes)
docker compose up            # restart; no re-download
docker compose down -v       # reset: deletes the volumes, including models, index and your ratings
```

### Optional profiles and overrides

| Profile | Effect |
|---|---|
| `cpu` (default) | Ollama in Docker on CPU, `gemma4:e2b` as generator and judge. |
| `judge26b` | As `cpu`, but the `:judge` model is `gemma4:26b-a4b` (about 18 GB download; needs a much larger memory allowance). |
| `hostgpu` | No Ollama container. The app uses a GPU model server on the host (e.g. LM Studio or a native Ollama), at `http://host.docker.internal:1234/v1` by default. A hybrid search took about 6.4 s with a host GPU (DP8). Developer option; see the [Appendix](#appendix-full-scale-native-build-developer-optional). |

Example: `docker compose --profile hostgpu up`. A `--profile` flag replaces the `.env` default.

Environment variables (set in the shell or in `.env`; full list with defaults in [`docs/DEPLOY.md`](docs/DEPLOY.md)):

| Variable | Default | Effect |
|---|---|---|
| `COMPOSE_PROFILES` | `cpu` (in `.env`) | profile to start |
| `CFPB_GENERATOR` | `gemma4:e2b` | HyDE generator; `gemma4:e4b` needs 12 GiB or more for Docker |
| `CFPB_JUDGE` | `gemma4:e2b` | LLM judge for `:judge` |
| `CFPB_EMBEDDER` | preset | `hostgpu` only: query embedder id; must serve the index's weights |
| `CFPB_PROVIDER_NAME` / `CFPB_PROVIDER_URL` | see [`docs/DEPLOY.md`](docs/DEPLOY.md) | `hostgpu` only: the host's OpenAI-compatible server (the `cpu` profile always uses Ollama at `http://ollama:11434/v1`) |
| `CFPB_PORT` | `8000` | host port of the web TUI |
| `CFPB_ASSET_URL` / `CFPB_ASSET_DIR` | GitHub release v1.0 / `./docker/no-asset` | index archive to fetch, and a host dir mounted at `/asset` for a local archive |
| `OLLAMA_NUM_PARALLEL` | `5` | parallel requests per model (HyDE sends 5 at once) |
| `OLLAMA_CONTEXT_LENGTH` | `2048` | per-request context; the 4096 default got the runner OOM-killed (DP9) |
| `CFPB_EXTRA_MODELS` | empty | comma-separated extra Ollama models for `models` to pull |

Known issue: occasionally a tab's process keeps running after the tab is closed and holds about 2 GiB; `docker compose restart app` frees it (DP9).

Troubleshooting (out-of-memory, port conflicts, slow first start, host GPU): [`docs/DEPLOY.md`](docs/DEPLOY.md).

---

## 2. Using the app

### A first search

1. Type a plain-language description at the bottom input and press Enter. Search is zero-shot: it works on any description without labels or tuning.
2. The status bar shows the stages, for example "Generating hypothetical documents (3/5 done)", then embedding, dense search, BM25 search and fusion, with elapsed time.
3. Results appear as a block for this query. Each result shows rank, score, complaint ID, date, product, issue, company, company response, and a 300-character snippet. A legend says what the score means in the current mode.
4. Press `:open 1` (or click the result header) to read the full narrative next to your query.
5. Type `:hyde` to see the five hypothetical complaints the generator wrote for your query. This shows what the dense search actually matched against.
6. Switch to `:mode bm25` and repeat the query to compare with keyword search.

The UI opens immediately and loads the indexes in the background (about 4 s for the 200k Docker index). Searches typed before loading finishes wait for it. The input stays usable during a search, so `:open` and `:rate` still work; a second search while one is running is refused with a notice.

### Commands

| Input | Action |
|---|---|
| any text + Enter | search in the current mode (default hybrid) |
| `:open N` (or click a result header) | full narrative of result N with the query shown; grade it with keys `0`-`3` or by clicking a grade (saved as your human grade, then moves to the next result); Left/Right (or `p`/`n`) step through results; Esc closes |
| `:hyde` | the hypothetical documents generated for the last query |
| `:mode bm25\|hyde\|hybrid` | switch retrieval mode (default hybrid, normalized fusion, α 0.5) |
| `:k N` | set top-n, 1-1000 (default 10) |
| `:rate N G` | admin: grade result N of the last query, G = 0 not relevant, 1 related but a different situation, 2 similar situation, 3 same situation |
| `:judge` | admin: grade every result of the last query with the LLM judge (`gemma4:e2b` by default; UMBRELA prompt, v8 wording); grades are shown next to each result |
| `:review` | admin: saved searches with their human and LLM ratings |
| `:bootstrap check` | setup: report whether the index is installed and the models are available (`:bootstrap` / `:bootstrap stop` build from raw data; see the Appendix) |
| Ctrl+S | settings: mode, top-n, fusion alpha, fusion normalization (this session) |
| `:help` | command summary |
| `exit`, Ctrl+Q | quit |
| Ctrl+G / Ctrl+L | toggle the log panel / clear the results |
| Up / Down | query history (last 20, kept in `.query_history`) |

### Document viewer and grading

`:open N` opens a full-screen viewer with the query at the top and the full complaint narrative and metadata below. Press `0`-`3` or click a grade button to store your judgment of that result. The grade is saved immediately to the admin database and the viewer moves on to the next result, so you can grade a whole result list from the keyboard. The scale matches the LLM judge's:

| Grade | Meaning |
|---|---|
| 0 | not relevant |
| 1 | related, but a different situation |
| 2 | similar situation |
| 3 | the same situation |

### Admin functions

- **`:judge`** sends each (query, result) pair of the last search to the judge model with the UMBRELA zero-shot prompt ([Upadhyay et al. 2024](https://arxiv.org/abs/2406.06519)), with its level wording changed from "answers the query" to "describes the same situation" (DECISIONS V8). It uses `admin.judge_workers` concurrent requests, and the grades appear next to each result. The judge is `gemma4:e2b` by default; `--profile judge26b` uses the larger `gemma4:26b-a4b`, closer to the judge used in the evaluation.
- **`:review`** lists saved searches with their human and LLM grades side by side, so you can see where the judge and a person disagree.
- **Ctrl+S** changes mode, top-n, the fusion weight α and min-max normalization for the session. This lets you see how the fused ranking moves between BM25 and dense.

Every search (query, mode, settings, ranked results) and every rating is stored in `admin/relevance.sqlite`.

### Example queries

From the 30 evaluation queries in [`queries/queries.tsv`](queries/queries.tsv):

- `accounts on my credit report that aren't mine`
- `hard inquiries I don't recognize on my credit`
- `dealership ran my credit with like five different lenders when I only wanted a price quote`
- `My report says I was 60 days late on my car payment but I've paid on time every single month and have the bank statements to prove it.`
- `A collection from over seven years ago was finally removed from my report, and a few months later it's back again with a new date like it just happened. How can they keep putting the same old debt back on there?`
- `mailed certified dispute letters to the bureau, they ignored them`

Long, conversational queries show the clearest difference between modes. BM25 matches the words; HyDE matches the situation.

---

## 3. How it works (implementation)

### Architecture

```mermaid
flowchart LR
    U[User query] --> TUI["TUI (cfpb_hyde/tui.py)<br/>terminal or browser via textual-serve"]
    TUI --> R["Retriever (search.py)"]
    R -->|hyde / hybrid| H["HyDE (hyde.py)"]
    H -->|5 x /chat/completions| P["Provider (provider.py)<br/>Ollama (OpenAI-compatible API)"]
    H -->|/embeddings: query + 5 docs| P
    H --> E["Eq. 3 mean vector (embed.py)"]
    E --> F[("Faiss IndexFlatIP<br/>indexes/faiss_nomic768")]
    R -->|bm25 / hybrid| B[("Lucene BM25<br/>indexes/bm25")]
    F --> FU["Pyserini HybridSearcher<br/>normalized fusion, alpha 0.5"]
    B --> FU
    FU --> M[("corpus.parquet<br/>metadata + narratives")]
    M --> TUI
    H -.-> L[("hyde_logs/run/query.json")]
    TUI -.-> A[("admin/relevance.sqlite<br/>searches + ratings")]
    TUI -->|:judge| J["UMBRELA judge (eval/umbrela.py)"] --> P
```

The three stores on the right (`corpus.parquet`, the Lucene index and the Faiss index) come prebuilt: the `assets` service downloads them, verifies them and installs them (`main.py bootstrap --fetch`). How they were built from the CFPB export is in the [Appendix](#appendix-full-scale-native-build-developer-optional).

### HyDE pipeline

HyDE ([Gao et al. 2023](https://aclanthology.org/2023.acl-long.99/); [code](https://github.com/texttron/hyde)) replaces a trained query encoder with generation. An instruction-following LLM writes documents that *would* answer the query, and an unsupervised embedder maps them into the document space. The generated documents may contain made-up details; the embedding keeps the situation and drops the specifics. The steps for each query (`cfpb_hyde/hyde.py`) are:

1. **Generate N = 5 hypothetical complaints** with `gemma4:e2b` ([Gemma Team 2026](https://arxiv.org/abs/2607.02770)), the deployed generator (the evaluation used the larger `google/gemma-4-e4b`). The user prompt follows the shape of HyDE's templates: `Please write a consumer complaint narrative, in the style of a CFPB submission, describing the situation.\nSituation: {query}\nNarrative:`. A system turn restricts the style to first-person prose without headings or placeholders, because Gemma otherwise writes form letters. Settings: temperature 0.7, top_p 1.0, max_tokens 512, and reasoning turned off with `reasoning_effort: "none"` (DECISIONS R5). The five documents are five concurrent requests rather than one request with `n` = 5; Ollama serves them in parallel (`OLLAMA_NUM_PARALLEL=5`). Any leaked thinking blocks are stripped (`reasoning.py`).
2. **Embed** the query and the five documents with nomic-embed-text-v1.5 ([Nussbaum et al. 2025](https://openreview.net/forum?id=IPmzyQSiQE)), 768 dimensions; Ollama serves the Q4_K_M GGUF as `nomic-embed-v1.5-q4`. The model is trained with task prefixes ([model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)): the query gets `search_query: `, and the hypothetical documents get `search_document: `, the same prefix used when indexing the corpus.
3. **Average** them (Gao et al. 2023, Eq. 3), including the query itself:

   $$\hat{v}_q = \frac{1}{N+1}\Big(f(q) + \sum_{i=1}^{N} f(\hat{d}_i)\Big)$$

   The mean is not re-normalized (DECISIONS H4). The original HyDE setup used Contriever ([Izacard et al. 2022](https://openreview.net/forum?id=jKN1pXi7b0)); nomic-embed replaces it here.
4. **Search** a Faiss `IndexFlatIP` ([Johnson et al. 2021](https://doi.org/10.1109/TBDATA.2019.2921572); [Douze et al. 2026](https://doi.org/10.1109/TBDATA.2025.3618474)) by exact inner product, through Pyserini's `FaissSearcher` with the precomputed vector.
5. **Log** the prompts, parameters, raw and cleaned generations, models and prefixes to `hyde_logs/<run_id>/<query_id>.json`. The evaluation re-embeds these logged documents to rebuild runs without new generations.

### BM25

The sparse side is Lucene BM25 ([Robertson and Zaragoza 2009](https://doi.org/10.1561/1500000019)) through Pyserini's `LuceneSearcher`, with Anserini's ([Yang et al. 2017](https://doi.org/10.1145/3077136.3080721)) defaults k1 = 0.9 and b = 0.4. The index is built with `pyserini.index.lucene` from a JsonCollection of the narratives. The raw query text is searched without HyDE expansion.

### Fusion

Hybrid mode calls Pyserini's own `HybridSearcher._hybrid_results` instead of a re-implementation. That function is the dense–sparse interpolation from [Ma et al. 2021](https://arxiv.org/abs/2104.05740):

1. Take the top k0 = 1000 from each list.
2. Min-max normalize each list's scores (`fusion_normalization: true`).
3. Over the union of the two lists, score = α · BM25′ + dense′. A document missing from one list gets that list's minimum.
4. Keep the top-n.

With normalized lists, this ranks documents like a convex combination with lexical weight α/(1+α). Normalizing before a convex combination follows [Bruch et al. 2024](https://doi.org/10.1145/3596512), who found it more robust than rank fusion such as RRF ([Cormack et al. 2009](https://doi.org/10.1145/1571941.1572114)), and sample-efficient to tune.

**α = 0.5** (lexical weight 1/3) was chosen by a sweep plus 5-fold cross-validation over the 30 evaluation queries (DECISIONS F3). nDCG@10 is flat for α ≤ 0.7 and drops once BM25 dominates (α ≥ 1). The folds chose 0.7, 0, 0.7, 0.3 and 0.5, and 0.5 is their median.

### Module tour

| Module | What it does |
|---|---|
| `main.py` | entry point: `main.py` runs the TUI, `main.py bootstrap [--check]` builds the indexes |
| `cfpb_hyde/config.py` | loads `config.yaml` into a dict with attribute access; resolves paths relative to the project root |
| `cfpb_hyde/provider.py` | the only module that talks to the model server: `list_models`, `embed` (with retries), `chat` (merges `chat_extra`), optional bearer token |
| `cfpb_hyde/embed.py` | nomic prefixes and the Eq. 3 mean (`hyde_vector`) |
| `cfpb_hyde/reasoning.py` | strips Gemma thinking blocks (`<\|channel>thought … <channel\|>`) if they leak into content |
| `cfpb_hyde/hyde.py` | HyDE prompt, concurrent generation with progress callbacks, embedding, JSON log |
| `cfpb_hyde/search.py` | `Retriever`: loads Lucene, Faiss and the metadata parquet, warms them, and runs `bm25` / `hyde` / `hybrid` |
| `cfpb_hyde/admin.py` | `AdminStore`: SQLite tables `searches`, `results`, `ratings` (human and LLM), plus the review query |
| `cfpb_hyde/tui.py` | Textual app ([Textual](https://textual.textualize.io/)): input with history, result blocks, document viewer with grading, settings dialog, log panel, status bar; heavy work runs in worker threads so the UI stays responsive |
| `cfpb_hyde/bootstrap.py` | resumable, verified build: preflight → corpus → BM25 → embeddings → Faiss, with markers in `artifacts/bootstrap_state.json` |
| `cfpb_hyde/eval/umbrela.py` | UMBRELA judge: the upstream prompt verbatim, plus the v8/strict/structured variants and the upstream response parser |
| `cfpb_hyde/eval/trec.py` | TREC I/O: queries TSV, run files, qrels, pool |
| `cfpb_hyde/eval/stats.py` | Cohen's kappa (scikit-learn), trec_eval metrics through Pyserini, paired t-test and Wilcoxon (SciPy) |
| `scripts/build_corpus.py` | CFPB zips → `artifacts/corpus.parquet` (narratives, metadata, nomic token counts) + Pyserini JsonCollection |
| `scripts/embed_corpus.py` | resumable corpus embedding in 4,096-doc chunks across several embedder instances; `--assemble` writes the Faiss index |
| `scripts/make_sample.py` | cuts the 200k-document release sample (all pooled eval docs + a product-stratified sample) from the full build without re-embedding |
| `scripts/run_pool.py` | runs the 30 queries in all three modes (one HyDE generation shared by hyde and hybrid) → TREC runs and the judging pool |
| `scripts/judge.py` | resumable LLM judging of the pool → qrels |
| `scripts/human_sample.py`, `scripts/grade_sample.py` | seeded blind human sample and an interactive terminal grader |
| `scripts/kappa.py`, `scripts/metrics.py` | judge–human agreement; nDCG@10, P@10, bootstrap CIs, significance, human P@20 |
| `scripts/tune_alpha.py` | α sweep and 5-fold CV from the logged HyDE documents |

### Data flow and storage

| Path | Contents | Produced by |
|---|---|---|
| `data/*.zip` | CFPB complaint export (input; not in git) | you |
| `artifacts/corpus.parquet` | id, narrative, product, issue, company, date, response, token count | `build_corpus.py` |
| `artifacts/json_collection/` | `{"id", "contents"}` JSONL for Lucene | `build_corpus.py` |
| `indexes/bm25/` | Lucene index | `pyserini.index.lucene` |
| `artifacts/embed_work/` | embedding chunks, manifest, `progress.log`, `truncated.tsv`, `failures.jsonl` | `embed_corpus.py` |
| `indexes/faiss_nomic768/{index,docid}` | Faiss IndexFlatIP (3.85M × 768 float32, about 11 GiB) and docid list | `embed_corpus.py --assemble` |
| `artifacts/bootstrap_state.json` | verified step markers chained on data fingerprint and corpus hash | `bootstrap.py` |
| `hyde_logs/<run_id>/<query_id>.json` | every HyDE generation, with prompts and parameters | `hyde.py` |
| `admin/relevance.sqlite` | every TUI search, its ranked results, human and LLM ratings | `admin.py` |
| `eval/` | runs, pool, judgments, qrels, human samples, kappa, metrics, α sweep | eval scripts |

For each search, the retriever returns docids and scores, and the TUI joins them to `corpus.parquet` (indexed by id) for display.

### Provider abstraction

All model calls go through `cfpb_hyde/provider.py`, which speaks the OpenAI-compatible API: `GET /models`, `POST /chat/completions` and `POST /embeddings`. In Docker the server is Ollama ([OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility)), but any server that provides these endpoints works (for example llama.cpp server or vLLM). The compose file selects the server and models with environment variables:

```yaml
# docker-compose.yml, service app
CFPB_PROVIDER_NAME: ollama                    # applies provider.presets.ollama from config.yaml
CFPB_PROVIDER_URL: http://ollama:11434/v1
CFPB_GENERATOR: ${CFPB_GENERATOR:-gemma4:e2b}
CFPB_JUDGE: ${CFPB_JUDGE:-gemma4:e2b}
```

The `ollama` preset in `config.yaml` also sets the embedder (`nomic-embed-v1.5-q4`) and `chat_extra: {reasoning_effort: "none"}`, which turns off Gemma 4 thinking (DECISIONS DP2). To use another OpenAI-compatible server, set `CFPB_PROVIDER_URL` and the `CFPB_GENERATOR` / `CFPB_EMBEDDER` / `CFPB_JUDGE` ids as that server lists them at `GET /models` (the `hostgpu` profile does this for a server on the host).

The generator and judge can be swapped freely. **The embedder cannot:** the Faiss index belongs to the model that built it, so query vectors from a different model, or different weights, would not match. The TUI and `bootstrap --check` warn about a mismatch. The Docker stack therefore builds its embedder from the GGUF that matches the released index.

---

## 4. Evaluation results

Full write-up, method and reproduction commands: [`eval/RESULTS.md`](eval/RESULTS.md). The reported experiments used `google/gemma-4-e4b` as generator and the 26B `google/gemma-4-26b-a4b` as judge, served by LM Studio on a GPU, on the full 3.85M-document index. The Docker sample (200k docs, `gemma4:e2b`) was not evaluated separately, so its results will differ.

**Setup:** 30 hand-written queries; top-20 pooling of the three modes (1,225 pairs); LLM judge `google/gemma-4-26b-a4b` with UMBRELA-based v8 prompt ([Upadhyay et al. 2024](https://arxiv.org/abs/2406.06519); [Thomas et al. 2024](https://doi.org/10.1145/3626772.3657707)); 100 blind human grades (author); trec_eval metrics ([trec_eval](https://github.com/usnistgov/trec_eval); nDCG from [Järvelin and Kekäläinen 2002](https://doi.org/10.1145/582415.582418)); 95% bootstrap CIs over queries ([Efron and Tibshirani 1993](https://doi.org/10.1007/978-1-4899-4541-9)); paired t-test and Wilcoxon ([Smucker et al. 2007](https://doi.org/10.1145/1321440.1321528)).

| Mode | nDCG@10 (v8 judge) [95% CI] | Human P@20 (≥2) [95% CI] |
|---|---|---|
| bm25 | 0.871 [0.836, 0.905] | 0.51 [0.37, 0.65] |
| hyde | **0.943** [0.912, 0.970] | **0.89** [0.81, 0.98] |
| hybrid, α 0.1 (eval runs) | 0.941 [0.909, 0.969] | **0.89** [0.81, 0.98] |
| hybrid, α 0.5 (current default), 5-fold CV | 0.937 [0.908, 0.963] | — |

- hyde − bm25 nDCG@10: +0.072, paired t p = 0.001 (Wilcoxon 0.003).
- The judge-free human estimate shows the clearest result: HyDE beats BM25 by 38 points of P@20, and the CIs do not overlap.
- α = 0.5 was chosen by 5-fold CV. At α = 0.5, nDCG@10 is 0.946 on all 30 queries.

**Caveats:**
- Only 30 queries, and no multiple-comparison correction.
- The LLM judges agree only fairly with the human grades (quadratic-weighted κ 0.34 [0.19, 0.48]; [Cohen 1960](https://doi.org/10.1177/001316446002000104)) and are lenient (94% graded ≥ 2 vs 71% by the human), so judge-based P@10 is at ceiling ([Faggioli et al. 2023](https://doi.org/10.1145/3578337.3605136)). A stricter "structured" judge finds no significant hyde − bm25 difference in nDCG@10.
- One human grader, who is also the author.
- Hybrid does not measurably beat hyde alone: the CV estimate (0.937) is below hyde's 0.943 (p 0.25). Its value here is robustness, not a measured gain.
- α was tuned on the same 30 queries; the CV figure is the honest estimate.
- Generation is stochastic (temperature 0.7), so repeated runs give somewhat different hyde and hybrid lists.

---

## 5. Tests, configuration and repo layout

### Tests

```bash
uv run pytest -q
```

46 tests cover the Eq. 3 mean, prefixes, reasoning stripping, fusion against hand-computed values, the HyDE log, the admin store, the provider and bootstrap verification, trec I/O, statistics, and the α tuning. The tests do not need the indexes or a model server.

### Configuration

All URLs, model ids, N, top-n, fusion weight, pool depth and thresholds are in [`config.yaml`](config.yaml). Each value is commented with the DECISIONS id that justifies it. In Docker, the `CFPB_*` environment variables in [Optional profiles and overrides](#optional-profiles-and-overrides) override these values. Main sections:

| Section | Key settings |
|---|---|
| `provider` | `name`, `base_url`, `api_key_env`, `timeout_s`, `chat_extra`, `presets` (the `ollama` preset is what Docker uses) |
| `models` | `generator`, `embedder`, `judge` |
| `embedding` | `dim: 768`, `query_prefix`, `document_prefix`, `context_tokens`, `index_instances`, `batch_size` |
| `hyde` | `n_docs: 5`, `temperature: 0.7`, `top_p`, `max_tokens: 512`, `stop` |
| `retrieval` | `default_mode: hybrid`, `top_n: 10`, `bm25_k1: 0.9`, `bm25_b: 0.4`, `hybrid_k0: 1000`, `fusion_alpha: 0.5`, `fusion_normalization: true` |
| `admin` | `judge_workers` |
| `eval` | `pool_depth`, `relevance_threshold`, `seed: 410`, `judge_prompt: v8`, judge token limits |
| `paths` | data, corpus, index, log and admin DB locations |

### Repo layout

```
main.py               entry point (TUI / bootstrap)
config.yaml           all settings
cfpb_hyde/            application package (see module tour)
  eval/               UMBRELA judge, TREC I/O, statistics
scripts/              corpus build, embedding, sample builder, evaluation scripts
tests/                pytest suite
queries/queries.tsv   30 evaluation queries with target product/issue labels
eval/                 runs, pool, judgments, qrels, human grades, metrics, RESULTS.md
docs/                 DECISIONS.md (sourced decisions), STATUS.md (log), REFERENCES.md, DEPLOY.md
paper/                ACL-format paper (main.tex, main.pdf, refs.bib)
presentation/         slide deck and script
data/ artifacts/ indexes/ hyde_logs/ admin/   generated or downloaded; not in git
```

---

## Appendix: full-scale native build (developer, optional)

Evaluators do not need this section; the Docker stack above is the deployed version. This is how the full 3,851,415-narrative index used for the paper was built on a GPU workstation, with LM Studio ([LM Studio](https://lmstudio.ai/); [chat API](https://lmstudio.ai/docs/developer/openai-compat/chat-completions), [embeddings API](https://lmstudio.ai/docs/developer/openai-compat/embeddings); accessed 2026-12-06) as the model server. Because the app only needs an OpenAI-compatible server, the Docker `hostgpu` profile is the bridge between the two setups: it runs the same container against a GPU server on the host (`docker compose --profile hostgpu up`; details in [`docs/DEPLOY.md`](docs/DEPLOY.md)).

### Get the data

The Docker path needs no data download. The native full build needs CFPB export files that include the `Consumer complaint narrative` column. This build used the 21 `CCDB_Export_*.zip` files (one 16-column CSV each, complaints from December 2011 through 21 August 2026) from the [Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/). Put them in `data/`; `scripts/build_corpus.py` reads every zip there and indexes only complaints with a narrative.

The single-file download linked on that page ("Download all complaint data", `complaints.csv.zip`) does **not** work: its CSV has 15 columns and no narrative column, and the [complaint API](https://cfpb.github.io/api/ccdb/api.html) also returned no narrative field (both checked 2026-12-06; the header check is DECISIONS DP4). `build_corpus.py` stops with a message if the narrative column is missing. To run natively without the full data, `uv run python main.py bootstrap --fetch` installs the same prebuilt 200k index that Docker uses.

### Requirements

| Requirement | Version used | Notes |
|---|---|---|
| Python | 3.12 | via [uv](https://docs.astral.sh/uv/) |
| Java (JDK) | 21 | required by Pyserini 2.4.0 (`java -version`) |
| Model server | LM Studio, server on `http://localhost:1234` | any OpenAI-compatible server works |
| RAM | 64 GB used | Faiss index about 11 GiB + metadata about 4 GB |
| Disk | about 35 GB | corpus, BM25, embedding chunks, Faiss |

### Model server configuration

Without `CFPB_*` environment variables, `config.yaml` uses its top-level provider and models, which are the LM Studio ids used for the paper:

```yaml
provider:
  name: lmstudio                 # turns on `lms load` for extra embedder instances during indexing
  base_url: http://localhost:1234/v1
  api_key_env: null              # env var with a bearer token, if the server needs one
  chat_extra: {reasoning_effort: "none"}   # turns off Gemma thinking (DECISIONS R5)
models:                          # ids exactly as the server lists them at GET /models
  generator: google/gemma-4-e4b
  embedder: text-embedding-nomic-embed-text-v1.5
  judge: google/gemma-4-26b-a4b
```

Models: `google/gemma-4-e4b` ([model card](https://huggingface.co/google/gemma-4-E4B-it)) generates the hypothetical documents; `text-embedding-nomic-embed-text-v1.5` (Q4_K_M, context 2048) is the embedder; `google/gemma-4-26b-a4b` ([model card](https://huggingface.co/google/gemma-4-26B-A4B-it)) is the `:judge` model. `reasoning_effort: "none"` follows [Gemma prompt formatting](https://gemma.ai/get-started/prompt-formatting/); remove it for servers that reject unknown fields. Docker's `nomic-embed-v1.5-q4` is the same GGUF, so both are accepted for the index (`models.embedder_aliases`, DECISIONS DP1). To re-embed with another embedder, delete `artifacts/embed_work` and `indexes/faiss_nomic768`, then rerun bootstrap.

### Setup and bootstrap

```bash
uv sync
# put the CCDB_Export_*.zip files in ./data
uv run python main.py bootstrap --check   # preflight: data, Java, provider, models; lists missing steps
uv run python main.py bootstrap           # builds whatever is missing (about 4-5 h for the full data)
uv run python main.py                     # run the TUI in the terminal
```

You can also run `:bootstrap` inside the TUI. The status bar shows each step's progress, and the full output goes to the log panel (Ctrl+G). The steps are:

1. **Preflight:** checks for data zips, JDK 21+, a reachable provider, and that the configured models are listed at `GET /models`.
2. **Corpus:** narratives and metadata go to `artifacts/corpus.parquet` and a Pyserini JsonCollection (`scripts/build_corpus.py`, about 2 min). The nomic tokenizer is downloaded from the Hugging Face hub for token counts.
3. **BM25:** a Lucene index ([Apache Lucene](https://lucene.apache.org/)) in `indexes/bm25` (`pyserini.index.lucene`, 16 threads, about 22 s; DECISIONS B1).
4. **Embeddings:** `scripts/embed_corpus.py` writes checkpoints every 4,096 docs and can be resumed. With LM Studio, the extra embedder instances in `embedding.index_instances` are loaded via `lms load` for throughput.
5. **Faiss:** `indexes/faiss_nomic768/{index,docid}`.

Each step is verified (row counts, Lucene doc count, chunk count, vector count) before it is marked done in `artifacts/bootstrap_state.json`. Rerunning skips finished steps and resumes embedding. New or changed zips in `data/` invalidate all steps. Outputs from an earlier manual build are verified and reused. Stop with Ctrl+C (or `:bootstrap stop`) at any point. The full index loads in the TUI in about 17 s.

### Manual build steps (what bootstrap runs)

```bash
uv run python -m scripts.build_corpus
uv run python -m pyserini.index.lucene --collection JsonCollection \
  --input artifacts/json_collection --index indexes/bm25 \
  --generator DefaultLuceneDocumentGenerator --threads 16
for i in 2 3 4; do lms load text-embedding-nomic-embed-text-v1.5 --identifier nomic-$i -c 2048 --gpu max -y; done
uv run python -m scripts.embed_corpus --workers 4      # resumable
uv run python -m scripts.embed_corpus --assemble
```

The embedding job checkpoints every 4,096 docs (`artifacts/embed_work/chunk_*.npy`) and logs to `artifacts/embed_work/progress.log`. Docs longer than the embedder's 2048-token context are listed in `truncated.tsv` (13,334 in the full build). Requests that fail go to `failures.jsonl`, and those docs are left out of the index (0 in the full build).

The 200k Docker sample was cut from the full build without re-embedding: `uv run python -m scripts.make_sample --n 200000 --seed 410`, released as the [v1.0 asset](https://github.com/carwilki/CS410_Project/releases/tag/v1.0) (`artifacts/corpus.parquet`, `indexes/bm25/`, `indexes/faiss_nomic768/`, `sample_manifest.json`).

### Evaluation scripts

The batch evaluation (`scripts/run_pool.py`, `judge.py`, `human_sample.py`, `grade_sample.py`, `kappa.py`, `metrics.py`, `tune_alpha.py`) is documented, with the exact commands to reproduce every number, in [`eval/RESULTS.md`](eval/RESULTS.md#reproduce). `metrics.py` and the `sweep`/`evaluate` steps of `tune_alpha.py` need no model and run from the committed files in `eval/`.

---

## References

Inline citations above link to these sources. The verified bibliography, with BibTeX keys, is in [`docs/REFERENCES.md`](docs/REFERENCES.md) and `paper/refs.bib`.

**Retrieval methods and toolkits**
- Gao, L., Ma, X., Lin, J., Callan, J. 2023. Precise Zero-Shot Dense Retrieval without Relevance Labels. ACL 2023, pp. 1762–1777. https://aclanthology.org/2023.acl-long.99/
- Lin, J., Ma, X., Lin, S.-C., Yang, J.-H., Pradeep, R., Nogueira, R. 2021. Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations. SIGIR 2021, pp. 2356–2362. https://doi.org/10.1145/3404835.3463238
- Yang, P., Fang, H., Lin, J. 2017. Anserini: Enabling the Use of Lucene for Information Retrieval Research. SIGIR 2017, pp. 1253–1256. https://doi.org/10.1145/3077136.3080721
- Ma, X., Sun, K., Pradeep, R., Lin, J. 2021. A Replication Study of Dense Passage Retriever. arXiv:2104.05740. https://arxiv.org/abs/2104.05740
- Izacard, G., Caron, M., Hosseini, L., Riedel, S., Bojanowski, P., Joulin, A., Grave, E. 2022. Unsupervised Dense Information Retrieval with Contrastive Learning. TMLR. https://openreview.net/forum?id=jKN1pXi7b0
- Bruch, S., Gai, S., Ingber, A. 2024. An Analysis of Fusion Functions for Hybrid Retrieval. ACM TOIS 42(1), pp. 1–35. https://doi.org/10.1145/3596512
- Cormack, G. V., Clarke, C. L. A., Büttcher, S. 2009. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009, pp. 758–759. https://doi.org/10.1145/1571941.1572114
- Robertson, S., Zaragoza, H. 2009. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR. https://doi.org/10.1561/1500000019
- Nussbaum, Z., Morris, J. X., Mulyar, A., Duderstadt, B. 2025. Nomic Embed: Training a Reproducible Long Context Text Embedder. TMLR. https://openreview.net/forum?id=IPmzyQSiQE
- Johnson, J., Douze, M., Jégou, H. 2021. Billion-Scale Similarity Search with GPUs. IEEE Transactions on Big Data 7(3), pp. 535–547. https://doi.org/10.1109/TBDATA.2019.2921572
- Douze, M., Guzhva, A., Deng, C., Johnson, J., Szilvasy, G., Mazaré, P.-E., Lomeli, M., Hosseini, L., Jégou, H. 2026. The Faiss Library. IEEE Transactions on Big Data 12(2), pp. 346–361. https://doi.org/10.1109/TBDATA.2025.3618474
- Gemma Team. 2026. Gemma 4 Technical Report. arXiv:2607.02770. https://arxiv.org/abs/2607.02770

**Evaluation and relevance judging**
- Upadhyay, S., Pradeep, R., Thakur, N., Craswell, N., Lin, J. 2024. UMBRELA: UMbrela is the (Open-Source Reproduction of the) Bing RELevance Assessor. arXiv:2406.06519. https://arxiv.org/abs/2406.06519
- Thomas, P., Spielman, S., Craswell, N., Mitra, B. 2024. Large Language Models can Accurately Predict Searcher Preferences. SIGIR 2024, pp. 1930–1940. https://doi.org/10.1145/3626772.3657707
- Faggioli, G., et al. 2023. Perspectives on Large Language Models for Relevance Judgment. ICTIR 2023, pp. 39–50. https://doi.org/10.1145/3578337.3605136
- Järvelin, K., Kekäläinen, J. 2002. Cumulated Gain-Based Evaluation of IR Techniques. ACM TOIS 20(4), pp. 422–446. https://doi.org/10.1145/582415.582418
- Cohen, J. 1960. A Coefficient of Agreement for Nominal Scales. Educational and Psychological Measurement 20(1), pp. 37–46. https://doi.org/10.1177/001316446002000104
- Smucker, M. D., Allan, J., Carterette, B. 2007. A Comparison of Statistical Significance Tests for Information Retrieval Evaluation. CIKM 2007, pp. 623–632. https://doi.org/10.1145/1321440.1321528
- Efron, B., Tibshirani, R. J. 1993. An Introduction to the Bootstrap. Springer. https://doi.org/10.1007/978-1-4899-4541-9
- Virtanen, P., et al. 2020. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. Nature Methods 17(3), pp. 261–272. https://doi.org/10.1038/s41592-019-0686-2
- Pedregosa, F., et al. 2011. Scikit-learn: Machine Learning in Python. JMLR 12(85), pp. 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
- NIST. trec_eval. https://github.com/usnistgov/trec_eval
- Castorini. UMBRELA code (commit e2c4e41). https://github.com/castorini/umbrela
- texttron. HyDE code (commit a2fd873). https://github.com/texttron/hyde

**Data, models and software** (accessed 2026-12-06)
- Consumer Financial Protection Bureau. Consumer Complaint Database. https://www.consumerfinance.gov/data-research/consumer-complaints/ ; complaint data API: https://cfpb.github.io/api/ccdb/api.html
- Google. Gemma 4 Model Card. https://gemma.ai/models/gemma-4/model-card/ ; google/gemma-4-E4B-it: https://huggingface.co/google/gemma-4-E4B-it ; google/gemma-4-26B-A4B-it: https://huggingface.co/google/gemma-4-26B-A4B-it
- Google. Gemma Prompt Formatting and Control Tokens. https://gemma.ai/get-started/prompt-formatting/
- Nomic AI. nomic-ai/nomic-embed-text-v1.5 (model card). https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
- Ollama. https://ollama.com/ ; OpenAI compatibility: https://docs.ollama.com/api/openai-compatibility
- Textualize. Textual. https://textual.textualize.io/ ; textual-serve: https://github.com/Textualize/textual-serve
- Element Labs. LM Studio. https://lmstudio.ai/ ; OpenAI-compatible chat: https://lmstudio.ai/docs/developer/openai-compat/chat-completions ; embeddings: https://lmstudio.ai/docs/developer/openai-compat/embeddings
- Docker Inc. Docker Compose. https://docs.docker.com/compose/ ; profiles: https://docs.docker.com/compose/how-tos/profiles/ ; Docker Desktop: https://www.docker.com/products/docker-desktop/
- Apache Software Foundation. Apache Lucene. https://lucene.apache.org/
- Astral. uv. https://docs.astral.sh/uv/
- This project's prebuilt 200k index (release v1.0). https://github.com/carwilki/CS410_Project/releases/tag/v1.0

## License

MIT; see [LICENSE](LICENSE).
