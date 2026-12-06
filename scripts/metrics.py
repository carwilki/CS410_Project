"""nDCG@10, P@10, MRR@10 per mode via Pyserini's trec_eval wrapper, bootstrap CIs, paired significance tests,
judge-vs-human kappa with bootstrap CIs, and the judge-free human P@20 estimate.

  uv run python scripts/metrics.py [--eval-dir eval]

Reads <eval-dir>/runs/{bm25,hyde,hybrid}.trec, the v8 qrels (<eval-dir>/qrels.txt, headline), the structured
qrels (<eval-dir>/judge_structured/qrels.txt, check) and the human samples. Writes <eval-dir>/metrics.json and
<eval-dir>/metrics_tables.md (generated tables; the write-up is eval/RESULTS.md).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfpb_hyde.config import ROOT, load  # noqa: E402
from cfpb_hyde.eval.stats import MEASURES, kappas, paired_tests, trec_eval_per_query  # noqa: E402
from cfpb_hyde.eval.trec import read_qrels, read_run  # noqa: E402

MODES = ("bm25", "hyde", "hybrid")
COMPARISONS = (("hyde", "bm25"), ("hybrid", "bm25"), ("hybrid", "hyde"))
JUDGES = {"v8": "qrels.txt", "structured": "judge_structured/qrels.txt"}
HUMAN_SAMPLES = ("human_sample.tsv", "human_sample_heldout.tsv")
N_BOOT = 10000


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def bootstrap_mean_ci(values, n_boot: int = N_BOOT, seed: int = 410, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean (resample items with replacement)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def trec_eval_topk(hits: list[tuple[str, int, float]], k: int) -> list[str]:
    """Docids trec_eval scores at cutoff k: it ignores the rank column and sorts by score descending, ties broken
    by docno descending (string order). Observed 2026-12-06 with the bundled jar: tied docs 'a','b' -> 'b' first
    in either file order (DECISIONS V4 said only "tie-break docno")."""
    return [d for d, _, _ in sorted(hits, key=lambda h: (h[2], h[0]), reverse=True)[:k]]


def unjudged_topk(runs: dict[str, dict[str, list]], qrels: dict[tuple[str, str], int], k: int) -> list[tuple[str, str]]:
    """(qid, docid) pairs in some run's trec_eval top k (trec_eval_topk) that have no judgment."""
    out = set()
    for run in runs.values():
        for qid, hits in run.items():
            out |= {(qid, d) for d in trec_eval_topk(hits, k) if (qid, d) not in qrels}
    return sorted(out)


def human_precision(labels: dict[tuple[str, str], int], runs: dict[str, dict[str, list]], k: int, threshold: int,
                    n_boot: int = 5000, seed: int = 410) -> dict:
    """Judge-free P@k estimate (STATUS 'Held-out check'): the human pairs are a uniform sample of the pool, so the
    pairs that fall in a mode's top k (by rank column) are a uniform sample of that mode's top k. Mean of
    1[label >= threshold] over those pairs, with a percentile bootstrap CI over pairs."""
    out = {}
    for mode, run in runs.items():
        top = {(q, d) for q, hits in run.items() for d, r, _ in hits if r <= k}
        lab = [labels[p] for p in sorted(labels) if p in top]
        rel = [int(g >= threshold) for g in lab]
        lo, hi = bootstrap_mean_ci(rel, n_boot, seed) if rel else (None, None)
        out[mode] = {"n": len(rel), "p": float(np.mean(rel)) if rel else None, "ci95": [lo, hi],
                     "grade3_share": float(np.mean([g == 3 for g in lab])) if lab else None}
    return out


def kappa_ci(human: list[int], judge: list[int], threshold: int, n_boot: int = 2000, seed: int = 410) -> dict:
    """kappas() on all pairs plus percentile bootstrap 95% CIs (resampling pairs) for quadratic and binary kappa."""
    h, j = np.asarray(human), np.asarray(judge)
    point = kappas(list(h), list(j), threshold)
    rng = np.random.default_rng(seed)
    kq, kb = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(h), len(h))
        r = kappas(list(h[i]), list(j[i]), threshold)
        if not np.isnan(r["kappa_quadratic"]):
            kq.append(r["kappa_quadratic"])
        if not np.isnan(r[f"kappa_binary_ge{threshold}"]):
            kb.append(r[f"kappa_binary_ge{threshold}"])
    point["kappa_quadratic_ci95"] = [float(np.quantile(kq, .025)), float(np.quantile(kq, .975))]
    point[f"kappa_binary_ge{threshold}_ci95"] = [float(np.quantile(kb, .025)), float(np.quantile(kb, .975))]
    point["share_ge_threshold"] = {"human": float(np.mean(h >= threshold)), "judge": float(np.mean(j >= threshold))}
    return point


def compute(eval_dir: Path, threshold: int, qrels_name: str = "qrels.txt") -> dict:
    qrels = eval_dir / qrels_name
    scores = {m: {meas: trec_eval_per_query(qrels, eval_dir / "runs" / f"{m}.trec", meas, threshold)
                  for meas in MEASURES} for m in MODES}
    tests = {f"{a}_vs_{b}": {meas: paired_tests(scores[a][meas], scores[b][meas]) for meas in MEASURES}
             for a, b in COMPARISONS}
    ci = {m: {meas: bootstrap_mean_ci([v for q, v in scores[m][meas].items() if q != "all"]) for meas in MEASURES}
          for m in MODES}
    return {"threshold": threshold, "qrels": qrels_name, "scores": scores, "ci95": ci, "tests": tests}


def report(res: dict, kappa: dict | None) -> str:
    th, S = res["threshold"], res["scores"]
    names = list(MEASURES.values())
    ci = res.get("ci95")
    L = [f"# Metrics tables ({res.get('qrels', 'qrels.txt')})", "",
         f"Relevance threshold for binary metrics (P@10, MRR@10): grade >= {th} (trec_eval `-l {th}`). "
         "nDCG@10 uses the graded 0-3 judgments as gains (trec_eval ndcg_cut: \"Gain values are the relevance "
         "values in the qrels file\"; `-l` does not affect it). Runs truncated to 10 (`-M 10`); `-c` set. "
         "Unjudged documents count as non-relevant.", "",
         "## Mean over queries (95% percentile bootstrap CI over queries)", "",
         "| mode | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for m in MODES:
        cells = [fmt(S[m][meas]["all"]) + (f" [{fmt(ci[m][meas][0], 3)}, {fmt(ci[m][meas][1], 3)}]" if ci else "")
                 for meas in MEASURES]
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += ["", "## Paired significance tests (per-query, two-sided)", "",
          "Paired t-test (`scipy.stats.ttest_rel`) and Wilcoxon signed-rank (`scipy.stats.wilcoxon`, "
          "zero_method='wilcox': zero differences dropped). No multiple-comparison correction.", "",
          "| comparison | metric | n | mean diff | t | p (t) | W | p (Wilcoxon) | non-zero diffs |",
          "|---|---|---|---|---|---|---|---|---|"]
    for comp, per in res["tests"].items():
        for meas, t in per.items():
            L.append(f"| {comp.replace('_vs_', ' vs ')} | {MEASURES[meas]} | {t['n']} | {fmt(t['mean_diff'])} | "
                     f"{fmt(t['t'], 3)} | {fmt(t['t_p'])} | {fmt(t['w'], 1)} | {fmt(t['w_p'])} | {t['n_nonzero_diff']} |")
    if kappa:
        L += ["", "## Judge vs human agreement", "",
              f"n = {kappa['n']}; Cohen's kappa unweighted = {kappa['kappa_unweighted']:.4f}; "
              f"quadratic-weighted = {kappa['kappa_quadratic']:.4f}; binary (grade >= {th}) = "
              f"{kappa[f'kappa_binary_ge{th}']:.4f}; exact agreement = {kappa['exact_agreement']:.4f}."]
    for meas, name in MEASURES.items():
        qids = sorted(set().union(*(S[m][meas].keys() for m in MODES)) - {"all"})
        L += ["", f"## Per-query {name}", "", "| qid | " + " | ".join(MODES) + " |", "|---" * (len(MODES) + 1) + "|"]
        for q in qids:
            L.append(f"| {q} | " + " | ".join(fmt(S[m][meas].get(q)) for m in MODES) + " |")
    return "\n".join(L) + "\n"


def main():
    from kappa import read_labels
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, default=ROOT / "eval")
    a = ap.parse_args()
    cfg = load()
    th, E = cfg.eval.relevance_threshold, a.eval_dir
    runs = {m: read_run(E / "runs" / f"{m}.trec") for m in MODES}
    labels = {}
    for s in HUMAN_SAMPLES:
        labels.update(read_labels(E / s))
    out = {"date": "2026-12-06", "threshold": th, "n_human": len(labels)}
    md = []
    for judge, qname in JUDGES.items():
        qrels = read_qrels(E / qname)
        out[f"unjudged_top10_{judge}"] = [list(p) for p in unjudged_topk(runs, qrels, 10)]
        res = compute(E, th, qname)
        keys = sorted(labels)
        res["kappa_all_human"] = kappa_ci([labels[k] for k in keys], [qrels[k] for k in keys], th)
        out[judge] = res
        md.append(report(res, res["kappa_all_human"]))
    out[f"human_p_at_{cfg.eval.pool_depth}"] = human_precision(labels, runs, cfg.eval.pool_depth, th)
    (E / "metrics.json").write_text(json.dumps(out, indent=1))
    hp = out[f"human_p_at_{cfg.eval.pool_depth}"]
    md.append(f"# Human-graded P@{cfg.eval.pool_depth} (grade >= {th}), n = {len(labels)} human pairs\n\n"
              "| mode | n | P | 95% CI | grade-3 share |\n|---|---|---|---|---|\n" +
              "\n".join(f"| {m} | {r['n']} | {fmt(r['p'], 3)} | [{fmt(r['ci95'][0], 3)}, {fmt(r['ci95'][1], 3)}] | "
                        f"{fmt(r['grade3_share'], 3)} |" for m, r in hp.items()) + "\n")
    (E / "metrics_tables.md").write_text("\n\n".join(md))
    print((E / "metrics_tables.md").read_text())
    for judge in JUDGES:
        print(f"unjudged top-10 pairs ({judge}):", len(out[f"unjudged_top10_{judge}"]))


if __name__ == "__main__":
    main()
