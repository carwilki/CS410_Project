# Evaluation results (2026-12-06)

Zero-shot search over 3,851,415 CFPB complaint narratives in three modes: **bm25** (Lucene BM25, k1 0.9, b 0.4), **hyde** (HyDE, [Gao et al. 2023](https://arxiv.org/abs/2212.10496): 5 hypothetical complaints from `google/gemma-4-e4b`, Eq. 3 mean of nomic-embed-text-v1.5 vectors, exact inner-product search in Faiss) and **hybrid** (Pyserini `HybridSearcher._hybrid_results`, [Ma et al. 2021](https://arxiv.org/abs/2104.05740): score = α·BM25′ + dense′ over the union of the two top-1000 lists, each list min–max normalized). All retrieval goes through [Pyserini](https://github.com/castorini/pyserini) 2.4.0. Machine-readable numbers: `eval/metrics.json`, `eval/alpha/results.json`; generated tables incl. per-query scores: `eval/metrics_tables.md`. Decisions and verified facts are in `docs/DECISIONS.md` (V12–V15, F3 for this write-up).

## Setup

- **Queries:** 30 hand-written queries (`queries/queries.tsv`) covering the product/issue distribution; 11 short, 12 medium, 7 long.
- **Runs:** each mode's top 100 per query (`eval/runs/{bm25,hyde,hybrid}.trec`, 2026-11-22). Hybrid used α = 0.1, the Pyserini default at the time. One HyDE generation per query, shared by hyde and hybrid and logged in `hyde_logs/20261122T193530Z/`.
- **Pool:** the union of each mode's top 20: 1,225 (query, doc) pairs, 39–59 per query (mean 40.8). bm25 and hyde overlap by only 0.37 docs per query in their top 20.
- **LLM judge:** `google/gemma-4-26b-a4b` in LM Studio, with the zero-shot [UMBRELA](https://github.com/castorini/umbrela) prompt ([Upadhyay et al. 2024](https://arxiv.org/abs/2406.06519)) on a 0–3 scale. Settings: temperature 0, reasoning off, max_tokens 512.
  - **v8** (headline): the UMBRELA levels reworded from "answers the query" to "describes the same situation" (DECISIONS V8).
  - **structured** (check): a stricter rubric (V10).
  - Coverage: every pool pair, plus 61 top-10 pairs added on 2026-12-06 (v8; 15 of them also for structured; see "Pool coverage" below).
- **Human grades:** two blind samples drawn uniformly from the pool, 100 pairs in total, graded 0–3 by the author without seeing modes or judge grades.
  - dev: `eval/human_sample.tsv`, seed 410, 50 pairs over 24 queries.
  - held-out: `eval/human_sample_heldout.tsv`, seed 411, 50 pairs over 25 queries.
  - The two samples share no pairs.
- **Metrics:** trec_eval (Anserini jar via Pyserini) with `-c -M 10 -l 2`.
  - nDCG@10 uses the 0–3 grades as gains.
  - P@10 counts grade ≥ 2 as relevant.
  - Unjudged documents count as non-relevant; after the additions below there are none in any top 10.
- **Statistics:**
  - CIs: 95% percentile bootstrap over queries (10,000 resamples, seed 410).
  - Significance: two-sided paired t-test (`scipy.stats.ttest_rel`) and Wilcoxon signed-rank test (`scipy.stats.wilcoxon`, zero differences dropped) on per-query scores, via `cfpb_hyde/eval/stats.py`. No multiple-comparison correction.

### Pool coverage (finding, 2026-12-06)
The pool covers every document at rank ≤ 10 in the rank column. trec_eval, however, ignores that column: it re-sorts by score and breaks ties by docno in descending order (verified with a toy run; DECISIONS V12).

For q01 ("accounts on my credit report that aren't mine"), all 100 hyde hits and all 100 hybrid hits share one score. They are 100 copies of the same narrative text. trec_eval's tie order therefore put 15 unjudged copies into the hyde and hybrid top 10, where they counted as non-relevant.

These 15 pairs were judged (v8: 15 × grade 3, structured: 15 × grade 3; the 24 copies judged earlier were also all grade 3). The fix moves v8 hyde nDCG@10 from 0.914 to 0.943 and hybrid from 0.917 to 0.941. bm25 moves from 0.873 to 0.871, because the added grade-3 documents raise the ideal DCG for q01. The original qrels are kept read-only in `eval/qrels.v8-pool-original.txt` and `eval/judge_structured/qrels.pool-original.txt`.

## Judge agreement with the human grades

Cohen's κ with sklearn: quadratic-weighted (κ_w) over grades 0–3, and binary κ at grade ≥ 2. CIs are 2,000× bootstrap over pairs (seed 410).

| judge | pairs | κ_w | κ binary (≥2) | exact agreement | share graded ≥2 (judge / human) |
|---|---|---|---|---|---|
| v8, dev | 50 | 0.27 | 0.11 | 0.48 | — |
| v8, held-out | 50 | 0.39 | 0.27 | 0.56 | — |
| **v8, all** | 100 | **0.34 [0.19, 0.48]** | **0.21 [0.04, 0.39]** | 0.52 | 0.94 / 0.71 |
| structured, dev | 50 | 0.40 | 0.18 | 0.44 | — |
| structured, held-out | 50 | 0.22 | 0.27 | 0.36 | — |
| structured, all | 100 | 0.29 [0.08, 0.48] | 0.23 [0.04, 0.42] | 0.40 | 0.89 / 0.71 |

Sources: `eval/kappa.json`, `eval/kappa_heldout_v8.json`, `eval/judge_structured/kappa_{dev,heldout}.json`, `eval/metrics.json` (`kappa_all_human`).

- Both judges show only fair agreement with the human grades, and their CIs overlap almost entirely.
- Both are lenient: in the v8 confusion matrix (human rows × judge columns), 21 of the 24 pairs the human graded 1 got a judge grade of 2 or 3.
- Structured's dev-set lead did not hold up on the held-out sample (selection noise, DECISIONS V10).
- Judge-based metrics are therefore near ceiling and compress differences between modes. The judge-free human estimate below is the more trustworthy comparison.

## Main results (judge-based, top 10)

**Headline: v8 qrels** (1,286 judgments). Mean over 30 queries with 95% bootstrap CIs:

| mode | nDCG@10 | P@10 (≥2) |
|---|---|---|
| bm25 | 0.871 [0.836, 0.905] | 0.960 [0.933, 0.980] |
| hyde | **0.943** [0.912, 0.970] | 0.977 [0.957, 0.993] |
| hybrid (α 0.1) | **0.941** [0.909, 0.969] | 0.973 [0.950, 0.993] |

Paired tests (n = 30; p for t-test / Wilcoxon):

| comparison | Δ nDCG@10 | p | Δ P@10 | p |
|---|---|---|---|---|
| hyde − bm25 | +0.072 | **0.0010 / 0.0026** | +0.017 | 0.26 / 0.24 |
| hybrid − bm25 | +0.070 | **0.0016 / 0.0047** | +0.013 | 0.40 / 0.40 |
| hybrid − hyde | −0.002 | 0.51 / 0.78 | −0.003 | 0.33 / 0.32 |

**Check: structured qrels** (1,240 judgments):

| mode | nDCG@10 | P@10 (≥2) |
|---|---|---|
| bm25 | 0.847 [0.808, 0.885] | 0.913 [0.873, 0.950] |
| hyde | 0.821 [0.776, 0.866] | 0.943 [0.893, 0.983] |
| hybrid (α 0.1) | 0.821 [0.776, 0.867] | 0.943 [0.893, 0.983] |

With the structured qrels, hyde − bm25 is −0.026 nDCG@10 (p 0.29 / 0.35) and +0.030 P@10 (p 0.33 / 0.23). Hybrid and hyde are identical to three decimals.

What the two judges show:
- The v8 judge ranks hyde and hybrid significantly above bm25 on nDCG@10.
- The structured judge finds no significant difference, and its nDCG@10 point estimate points the other way.
- On P@10, neither judge separates the modes.
- Since the judges agree with humans only fairly (above), the judge-based ordering of hyde vs bm25 depends on which judge is used. The human-graded estimate below does not have this problem.

## Human-graded P@20 (judge-free)

The human pairs are a uniform sample of the pool. So the sampled pairs that fall in a mode's top 20 (by rank) are a uniform sample of that mode's top 20, and their share graded ≥ 2 is an unbiased estimate of P@20. CIs are 5,000× bootstrap over pairs (seed 410). This reproduces the 2026-11-25 estimate in STATUS exactly.

| mode | sampled pairs in top 20 | P@20 (≥2) | 95% CI | grade-3 share |
|---|---|---|---|---|
| bm25 | 49 | 0.51 | [0.37, 0.65] | 0.18 |
| hyde | 47 | **0.89** | [0.81, 0.98] | 0.66 |
| hybrid (α 0.1) | 47 | **0.89** | [0.81, 0.98] | 0.66 |

- HyDE beats BM25 by 38 points, and the CIs do not overlap.
- At α 0.1, hybrid's sampled top-20 set is identical to hyde's.

## Fusion weight α

**Method** (`scripts/tune_alpha.py`):
- **Candidates:** rebuilt at k0 = 1000 per list without new generations. The query and the 5 logged hypothetical documents were re-embedded, which recomputes the Eq. 3 vector. Against the saved runs, score sequences match to 6 decimals for 30/30 queries in all three modes (DECISIONS V15).
- **Fusion:** the imported `HybridSearcher._hybrid_results`, normalization on. Exactly tied scores are ordered as trec_eval orders them (score, then docid descending). Otherwise Faiss and Python set order would decide which tied copies survive the depth-100 cut.
- **Judging:** every top-10 pair not yet judged was judged with v8: 61 new judgments in total, including the 15 q01 pairs above.

| α | 0 (= hyde) | 0.1 | 0.2 | 0.3 | **0.5** | 0.7 | 1 | 1.5 | 2 | 3 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nDCG@10 | 0.943 | 0.941 | 0.943 | 0.946 | **0.946** | 0.946 | 0.924 | 0.901 | 0.890 | 0.883 | 0.879 |
| P@10 | 0.977 | 0.973 | 0.977 | 0.977 | **0.977** | 0.973 | 0.967 | 0.967 | 0.967 | 0.963 | 0.963 |
| t-test p vs α 0 | — | 0.51 | 0.93 | 0.57 | 0.57 | 0.71 | 0.16 | 0.027 | 0.011 | 0.005 | 0.003 |

- nDCG@10 is flat for α ≤ 0.7.
- It falls once BM25 dominates (α ≥ 1); α ≥ 1.5 is significantly worse than dense-only.
- Nothing in the plateau beats dense-only.

**5-fold cross-validation:**
- Folds: seed 410.
- In each fold, the α with the best mean nDCG@10 on 24 queries is chosen (ties go to the smaller α) and scored on the held-out 6.
- The folds chose α = 0.7, 0, 0.7, 0.3, 0.5.

| | nDCG@10 | vs hyde (0.943): Δ, p (t / W) | vs bm25 (0.871): Δ, p (t / W) |
|---|---|---|---|
| CV (held-out) | **0.937** [0.908, 0.963] | −0.006, 0.25 / 0.28 | +0.066, **0.0011 / 0.0018** |
| best α on all 30 queries (0.7) | 0.946 | +0.003, 0.71 / 0.76 | +0.075, **0.0002 / 0.0005** |
| chosen α = 0.5 | 0.946 | +0.003, 0.57 / 0.38 | +0.075, **0.0005 / 0.0009** |

**Decision** (DECISIONS F3): `retrieval.fusion_alpha` changes from 0.1 to **0.5**.
- 0.5 is the median of the fold choices. It lies inside the plateau and away from the drop at α = 1.
- With normalized lists, α·s + d ranks documents like a convex combination with lexical weight α/(1+α) = 1/3.
- Tuning a single convex-combination weight on few queries is the setting that [Bruch et al. 2024](https://arxiv.org/abs/2210.11934) found sample-efficient.
- The parameterization follows [Ma et al. 2021](https://arxiv.org/abs/2104.05740): α weights BM25, α = 0 means dense only, and missing scores are filled with the list minimum.

**Caveat:** the CV estimate (0.937) does not beat hyde-only, and the 0.5 vs 0.1 gain (+0.004 nDCG@10, p 0.19) is not significant. On this query set, hybrid's value is robustness rather than a measured gain.

## Limitations

- **Small query set.** With 30 queries, a single query moves mean nDCG@10 by up to about 0.03. No correction for multiple comparisons was applied.
- **The judges are only fairly reliable.**
  - κ_w is about 0.3 against one human grader, and the judges grade 89–94% of pairs ≥ 2, against 71% for the human.
  - So judge P@10 is near ceiling.
  - The two judges disagree on the sign of hyde − bm25 nDCG@10.
- **One human grader**, who is also the author. The human samples cover 100 of the 1,225 pooled pairs.
- **Pool bias.** The pool holds only the top 20 of the three 2026-11-22 runs. nDCG's ideal DCG depends on which documents are judged, so adding judgments changes every mode's nDCG slightly (bm25 0.873 → 0.871).
- **Same queries for tuning and evaluation.** α was tuned and evaluated on the same 30 queries; the CV number is the honest estimate. The main hybrid row is at α 0.1 (the runs predate this tuning). The α = 0.5 row of the sweep is the configuration now in `config.yaml`.
- **Duplicate narratives produce exact score ties.**
  - In q01, a single text fills the dense top 1000.
  - trec_eval orders ties by docno, and the TUI orders them by Python set iteration order.
  - Neither order affects relevance here, because the tied documents are identical.
- **Generation is stochastic.** HyDE output at temperature 0.7 varies from run to run. The sweep reuses the logged generations, so a fresh run would give somewhat different hyde and hybrid lists.

## Reproduce

Prerequisites: LM Studio at `http://localhost:1234/v1` with `text-embedding-nomic-embed-text-v1.5` (for `tune_alpha.py build`) and `google/gemma-4-26b-a4b` (for judging), plus the built indexes (`uv run python main.py bootstrap --check` prints READY).

```sh
# Pool runs, judging and human samples (already done; 2026-11-22..25)
uv run python scripts/run_pool.py queries/queries.tsv
uv run python scripts/judge.py queries/queries.tsv --prompt v8 --reasoning off          # -> eval/qrels.txt
uv run python scripts/judge.py queries/queries.tsv --prompt structured --out eval/judge_structured
uv run python scripts/kappa.py --sample eval/human_sample.tsv --qrels eval/qrels.txt --out eval/kappa.json

# Alpha sweep (2026-12-06)
uv run python scripts/tune_alpha.py build        # loads Faiss once; re-embeds logged HyDE docs -> eval/alpha/candidates.json, build_check.json
uv run python scripts/tune_alpha.py sweep        # -> eval/alpha/runs/alpha_*.trec, eval/alpha/to_judge.tsv
mkdir -p eval/alpha/judge_v8 eval/alpha/judge_structured
uv run python scripts/judge.py queries/queries.tsv --pool eval/alpha/to_judge.tsv --out eval/alpha/judge_v8 --prompt v8 --reasoning off
awk -F'\t' 'NR==1 || $3 ~ /hyde|hybrid/' eval/alpha/to_judge.tsv > eval/alpha/to_judge_main.tsv
uv run python scripts/judge.py queries/queries.tsv --pool eval/alpha/to_judge_main.tsv --out eval/alpha/judge_structured --prompt structured --reasoning off
uv run python scripts/tune_alpha.py merge        # eval/qrels.txt += new v8 grades (backup eval/qrels.v8-pool-original.txt)
uv run python scripts/tune_alpha.py merge --new eval/alpha/judge_structured/qrels.txt \
    --target eval/judge_structured/qrels.txt --backup eval/judge_structured/qrels.pool-original.txt
uv run python scripts/tune_alpha.py evaluate     # -> eval/alpha/results.json

# Main metrics, kappa CIs, human P@20
uv run python scripts/metrics.py                 # -> eval/metrics.json, eval/metrics_tables.md
uv run pytest -q
```

`build` needs only the embedder: no text is generated, because the logged hypothetical documents are re-embedded. `sweep`, `evaluate` and `metrics.py` need no model at all. Judging at temperature 0 was not re-run to check determinism.

## References

- Sebastian Bruch, Siyu Gai, Amir Ingber. 2024. An Analysis of Fusion Functions for Hybrid Retrieval. *ACM Transactions on Information Systems* 42(1) (online 2023-08-18; DOI 10.1145/3596512). https://arxiv.org/abs/2210.11934
- Luyu Gao, Xueguang Ma, Jimmy Lin, Jamie Callan. 2023. Precise Zero-Shot Dense Retrieval without Relevance Labels. ACL 2023 (https://aclanthology.org/2023.acl-long.99/). https://arxiv.org/abs/2212.10496
- Xueguang Ma, Kai Sun, Ronak Pradeep, Jimmy Lin. 2021. A Replication Study of Dense Passage Retriever. arXiv:2104.05740. https://arxiv.org/abs/2104.05740
- Shivani Upadhyay, Ronak Pradeep, Nandan Thakur, Nick Craswell, Jimmy Lin. 2024. UMBRELA: UMbrela is the (Open-Source Reproduction of the) Bing RELevance Assessor. arXiv:2406.06519. https://arxiv.org/abs/2406.06519
- castorini/pyserini (Pyserini 2.4.0). https://github.com/castorini/pyserini
- castorini/umbrela. https://github.com/castorini/umbrela

All URLs were checked on 2026-12-06 (arXiv abstract pages and GitHub returned HTTP 200; titles and authors come from the arXiv API; the venue and date for Bruch et al. come from Crossref).
