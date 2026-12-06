# Status (2026-11-15)

Phase 0 approved. Decisions U1 and later, plus all facts, are in docs/DECISIONS.md.

## Done
- **Corpus:** `artifacts/corpus.parquet` (3,851,415 narratives + metadata + token counts) and JsonCollection.
- **max_tokens:** full-corpus p50 155 and p75 288 tokens, both under 512, so it stays at 512.
- **BM25:** `indexes/bm25`, 3,851,415 docs indexed, 0 errors.
- **HyDE path** (`cfpb_hyde/hyde.py`): 5 concurrent Gemma requests with `reasoning_effort:"none"`, Eq. 3 mean, JSON logs.
- **Retrieval** (`cfpb_hyde/search.py`): bm25 / hyde / hybrid, using Pyserini `HybridSearcher._hybrid_results`.
- **TUI** (`main.py` → `cfpb_hyde/tui.py`): MP2 layout plus `:open N`, `:hyde`, `:mode`, `:k`.
  - Smoke-tested on a partial Faiss index: all commands worked, 5/5 generations ended with `stop`, no reasoning.
- **Unit tests:** 9 passing (Eq. 3, prefixes, reasoning stripping, fusion vs hand values, HyDE log).

## Product direction (user, 2026-11-15)
- **Zero-shot search application:** the batch evaluation is cancelled. Judging happens in the TUI: `:rate` (human), `:judge` (LLM), `:review`, and live fusion settings (Ctrl+S).
- **Default mode:** hybrid with normalized fusion.
- **Smoke test:** all admin functions passed on a partial index. 28 tests pass.

## Full index (2026-11-15 18:39)
- **Faiss:** `indexes/faiss_nomic768`, 3,851,415 vectors with a matching docid count. 0 embedding failures; 13,334 docs truncated at 2048 tokens (`artifacts/embed_work/truncated.tsv`).
- **Search smoke test on the full index:**
  - Load time 1.8 s.
  - bm25 takes 0.1 s, hyde about 5–13 s, hybrid about 5 s; most of the time is the 5 Gemma generations.
  - On a medical-debt query, hyde and hybrid ranked on-topic narratives first.
- **TUI on the full index:** headless run of a hybrid query, `:rate 1 3`, `:judge` (10/10 judged, all grade 3) and `:review`, with all ratings stored.
- **Run it:** `uv run python main.py`

## Responsiveness (2026-11-16)
- **Status bar** above the input shows the live stage and elapsed time for loading, search and judge.
- **Startup:** indexes load and warm in the background, taking about 17 s; the UI appears immediately.
- **Input during search:** stays usable; a second search is refused with a toast.
- **Event-loop stall:** at most 6 ms during search and judge (DECISIONS U4). 28 tests pass.

## Fresh clone + provider (2026-11-16)
- **Bootstrap:** `uv run python main.py bootstrap` (or `:bootstrap` in the TUI) builds everything from `data/*.zip`; it is resumable and verified (DECISIONS U5). The existing build was adopted, and `bootstrap --check` reports READY.
- **Provider:** set in `config.yaml provider:` (DECISIONS U6). Only LM Studio has been tested.
- **Tests:** 33 pass.

## Remaining work plan (locked in, user 2026-11-22)
The user reinstated the batch evaluation, which replaces the 2026-11-15 cancellation above. These tasks, in this order, are what is left to finish the project. They match the remaining tasks in the TextData progress report.
1. ✅ *(done 2026-11-22)* **Pool runs:** run the 30 queries in `queries/queries.tsv` in bm25, hyde and hybrid modes and pool the top results (`scripts/run_pool.py`).
2. ✅ *(done 2026-11-23)* **Human grading:** grade a sample of pooled results by hand on the 0–3 scale (`scripts/human_sample.py`, TUI `:rate`). There are 0 human grades so far.
3. **LLM judge + agreement:** judge the pool with `google/gemma-4-26b-a4b` (`scripts/judge.py`) and compute Cohen's kappa against the human grades (`scripts/kappa.py`).
4. ✅ *(done 2026-12-06)* **Metrics:** nDCG@10 and P@10 per mode, plus significance tests (`scripts/metrics.py`, `cfpb_hyde/eval/stats.py`).
5. ✅ *(done 2026-12-06)* **Fusion tuning:** choose the fusion alpha from the evaluation results.
6. *(Optional)* Test a model provider other than LM Studio.
7. **Deliverables:** the final report and the demo video.

### Task 1 result (2026-11-22)
- `eval/runs/{bm25,hyde,hybrid}.trec`: 30 queries × 100 results each per mode, all 30 queries present. `eval/pool.tsv`: 1,225 (query, doc) pairs.
- Before the run, `read_queries` was fixed so that the label columns in `queries.tsv` (target product, issue, length) no longer leak into the query text and the header row is skipped.
- On average only 0.37 of each query's top 20 overlap between bm25 and hyde, so the two modes find almost entirely different documents. Each query's pool holds 39–59 docs (mean 40.8). Hybrid's top 20 adds about 1 doc that is not in either mode's top 20.

### Task 2 setup (2026-11-22)
- `scripts/human_sample.py` now samples from `eval/pool.tsv` instead of `qrels.txt`. The judge grades the whole pool, so every sampled pair will have a judge grade, and the human grades stay blind to the judge.
- `eval/human_sample.tsv`: 50 pairs drawn with seed 410, covering 24 of the 30 queries. By pool source: 22 from bm25 only, 24 from hyde+hybrid, 3 from hybrid only, 1 from hyde only.
- Grading uses `scripts/grade_sample.py`, an interactive grader that saves after every grade and resumes where it left off. It is blind: no modes and no judge grades are shown. **Done 2026-11-23:** all 50 pairs graded. Read-only backup: `eval/human_sample.graded-2026-11-23.tsv`.

### Task 2 result / Task 3 started (2026-11-23)
- Human grades: 0×1, 1×12, 2×17, 3×20. Share of sampled pairs graded relevant (≥2), by the mode(s) whose top 20 contained the pair: bm25 12/22, hyde 22/25, hybrid 24/27. The sample is small and was not stratified by mode, so these are only indicative; task 4 does the real comparison.
- Judge smoke test: reasoning OFF, finish `stop`, grade parsed. First 20 pairs: 0 invalid, 0 truncated, 0 errors, about 2 s per pair with 4 workers. 16 of the 20 got grade 3, so the judge may be lenient; the kappa check will show this.
- The full judge run (1,225 pairs) is running and logs to `logs/judge.log`. It resumes from `eval/judgments.jsonl` if interrupted.

### Task 3 result (2026-11-23) — STOP: judge disagrees with the human grades
- Judge run complete: 1,225/1,225 pairs written to `eval/qrels.txt`. Grades: 0×9, 1×35, 2×273, 3×908. The judge graded **96%** of the pool relevant (≥2); the human sample was 74%.
- Agreement on the 50 human-graded pairs (`eval/kappa.json`): exact agreement 0.48, κ 0.16 unweighted, 0.27 quadratic-weighted, 0.11 binary (≥2). That is only "slight" agreement. The judge graded higher than the human 24 times and lower 2 times, so it is systematically lenient. Of the 12 pairs the human graded 1, the judge gave 11 a 2 or 3.
- 8 pairs got HTTP 400 "Context size has been exceeded" (the judge is loaded with an 8,192-token context) and were stored as grade 0, following the UMBRELA 4xx convention. None of them are in the human sample.
- Judge grades this lenient cannot tell the three modes apart. Task 4 is blocked until the user decides how to proceed.

### Task 3 — stricter judge (2026-11-23)
- Zero-shot variants were compared on the 50 human-graded pairs (dev, `eval/judge_dev/`). Quadratic-weighted κ: v8 0.27, v8+reasoning 0.33, strict 0.18, strict+reasoning 0.18 (that run also had 7 context errors scored 0), **structured 0.45** (binary κ 0.22, 90% graded ≥2, judge higher/lower than the human 17/11 vs 24/2 for v8).
- **Selected: `structured`, reasoning off** (V10). It is now the config default (`eval.judge_prompt: structured`) and is also used by the TUI `:judge`.
- The full pool is being rejudged into `eval/judge_structured/`. The old v8 qrels are kept in `eval/qrels.txt`.
- Held-out human sample: `eval/human_sample_heldout.tsv`, 50 pairs, seed 411, 0 overlap with dev, 25 queries. **Waiting on user grades:** `uv run python scripts/grade_sample.py --sample eval/human_sample_heldout.tsv`.
- `human_sample.py` gained `--exclude` and `--seed`, and refuses to overwrite a sample that already has labels.
- **Full structured run done (2026-11-23):** 1,225/1,225 pairs, 0 errors, 0 invalid, 0 truncated. Grades: 0×8, 1×85, 2×521, 3×611 (92% ≥2; v8 was 96%). 8 pairs hit the context error again even with 6 retries, because sustained 4-way load keeps the slots busy. `judge.py` now rejudges such pairs serially after the parallel pass, and all 8 then succeeded.
- On the dev pairs, the full run gives κ_w 0.405, compared with 0.45 in the dev-only run; only 1 of the 50 grades differs between the two runs. With n=50 a single grade moves κ_w by about 0.05, so these κ values carry wide uncertainty.

### Held-out check (2026-11-25) — the structured judge did not generalize
- Held-out human sample graded: 50 pairs, grades 0×4, 1×12, 2×11, 3×23. Read-only backup: `eval/human_sample_heldout.graded-2026-11-25.tsv`.
- Held-out κ_w: structured 0.22, v8 0.39. Binary κ is 0.27 for both. The dev win (0.45) was selection noise.
- All 100 human pairs, with 2000× bootstrap 95% CI: v8 κ_w 0.34 [0.19, 0.48], κ_bin 0.21 [0.04, 0.39]; structured κ_w 0.29 [0.08, 0.48], κ_bin 0.23 [0.03, 0.43]. The two judges are indistinguishable and both show only fair agreement. Share graded ≥2: v8 94%, structured 89%, human 71%.
- **Judge-free comparison:** the human pairs are a uniform sample of the pool, so the pairs that fall in a mode's top 20 are a uniform sample of that mode's top 20. This gives an unbiased human estimate of P@20 (≥2), with 5000× bootstrap: **bm25 51% [37, 65] (n=49); hyde 89% [81, 98] (n=47); hybrid 89% [81, 98] (n=47).** Grade-3 share: bm25 18%, hyde/hybrid 66%. HyDE beats BM25 clearly, with non-overlapping CIs. Hybrid and hyde have identical sampled sets: at alpha 0.1 with normalization, hybrid's top 20 is essentially hyde's (relevant to task 5).
- Open decision for the user: which judge feeds the judge-based nDCG@10/P@10 in task 4.

## Course requirements review (2026-11-27) — saved for later, NOT adopted
Requirements: CS410 Fall 2026 course project overview. Code + docs + video are due **Thu Dec 10, 2026** (Reading Day).
| Requirement | Weight | Status at review |
|---|---|---|
| Idea pitch, proposal | 5% + 5% | assumed submitted (TextData not visible) |
| Progress report, needs hashtag `#progress` | 5% | written; the drafted text lacked `#progress`, so the user must check it is on TextData (due Nov 22) |
| Code in a public repo, link on TextData | 45% | github.com/carwilki/CS410_Project is public and holds the Nov 15 commit; all later work is uncommitted |
| Docs: how to use AND how it is implemented | 20% | usage is good; implementation/architecture is thin; README calls the eval scripts "not part of the application" (stale); no results section |
| Tutorial video on Illinois Media Space, link on TextData | 10% | not started |
| Graders test the software | 10% + "fully functioning" 10% | **biggest risk**: needs 64 GB RAM, ~35 GB disk, JDK 21, LM Studio with 3 models (judge 28 GB), a 4–5 h build, and the README gives no CFPB download link |
| Add `#report` hashtag when complete | — | at the end |

Proposed reorder (replaces "Remaining work plan" only if the user adopts it):
1. Grader-runnable demo mode: a subset build (one year or ~100k docs) in minutes, a CFPB download link, a smaller-hardware path (bm25 needs no LLM; a small generator), and a clean failure when no provider is running.
2. Trimmed evaluation: task 4 judge nDCG@10/P@10 (v8) plus the human P@20; task 5 becomes a quick alpha sweep; drop the optional provider test.
3. Docs: an architecture/implementation section, an evaluation results section, and a grader quick start.
4. Commit/push regularly; add a LICENSE.
5. Record the tutorial video.
6. TextData: repo and video links, then `#report`.
Docker/compose (assessed 2026-11-23) is optional; demo mode gives most of the benefit.

### Task 4/5 result (2026-12-06)
Full write-up: `eval/RESULTS.md`. Decisions: DECISIONS V12–V15, F3.
- **Pool gap found and fixed:** trec_eval breaks score ties by docno (descending), not by rank. In q01, all 100 hyde/hybrid hits are copies of one narrative with the same score, so 15 unjudged copies counted in the top 10 as non-relevant. They were judged (all grade 3). v8 hyde nDCG@10 went from 0.914 to 0.943. Originals backed up read-only (`eval/qrels.v8-pool-original.txt`, `eval/judge_structured/qrels.pool-original.txt`). No top-10 pair is unjudged now.
- **v8 qrels (headline), nDCG@10 / P@10:** bm25 0.871 / 0.960, hyde 0.943 / 0.977, hybrid (α 0.1) 0.941 / 0.973.
  - hyde and hybrid beat bm25 on nDCG@10 (paired t p 0.001 / 0.002). No difference on P@10, which is at ceiling.
  - The structured qrels show no significant difference (hyde − bm25 nDCG@10 −0.026, p 0.29).
- **Human P@20 (judge-free):** reproduced exactly: bm25 0.51 [0.37, 0.65], hyde 0.89 [0.81, 0.98], hybrid 0.89 [0.81, 0.98].
- **Alpha:**
  - Candidates were rebuilt at k0 1000 from the logged HyDE docs; scores match the saved runs to 6 decimals for 30/30 queries.
  - 61 new v8 judgments.
  - nDCG@10 is flat for α ≤ 0.7 (0.941–0.946) and drops for α ≥ 1.
  - 5-fold CV gives 0.937, which does not beat hyde-only (0.943, p 0.25) but beats bm25 (p 0.001).
  - `fusion_alpha` set to **0.5** (the median of the fold choices).
- **Tests:** 46 pass (13 new in `tests/test_tune_alpha.py`).
