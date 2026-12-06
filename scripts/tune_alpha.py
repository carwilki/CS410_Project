"""Fusion alpha sweep + 5-fold cross-validation over the 30 eval queries (STATUS task 5).

  uv run python scripts/tune_alpha.py build      # candidates at k0 from logged HyDE docs (needs indexes + embedder)
  uv run python scripts/tune_alpha.py sweep      # fuse at each alpha -> runs + unjudged top-10 pairs to judge
  uv run python scripts/judge.py queries/queries.tsv --pool eval/alpha/to_judge.tsv --out eval/alpha/judge_v8 \
      --prompt v8 --reasoning off
  uv run python scripts/tune_alpha.py merge      # append new v8 grades to eval/qrels.txt (backup kept)
  uv run python scripts/tune_alpha.py evaluate   # nDCG@10/P@10 per alpha, CV, paired tests -> eval/alpha/results.json

build: no new hypothetical documents. The Eq. 3 vector is recomputed by re-embedding the query and the 5 cleaned
documents logged by the pool run (hyde_logs/<run>/<qid>.json, the `documents` field) with cfpb_hyde.embed /
cfpb_hyde.provider, i.e. the same calls cfpb_hyde.hyde.hyde makes. Dense and BM25 lists are retrieved at
retrieval.hybrid_k0 with the same searcher calls as cfpb_hyde.search.Retriever.search, and checked against the
saved top-100 runs (eval/alpha/build_check.json). Fusion is pyserini HybridSearcher._hybrid_results (imported).
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cfpb_hyde.config import ROOT, load  # noqa: E402
from cfpb_hyde.eval.trec import read_qrels, read_queries, read_run, write_qrels, write_run  # noqa: E402

ALPHAS = (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5)
OUT = ROOT / "eval" / "alpha"
POOL_RUN = "20261122T193530Z"  # hyde_logs run written by scripts/run_pool.py on 2026-11-22 (30/30 queries)


# ---------- pure helpers (unit-tested) ----------
def alpha_tag(a: float) -> str:
    return f"{float(a):g}"


def kfold_split(qids: list[str], k: int, seed: int) -> list[list[str]]:
    """Sorted qids shuffled with random.Random(seed), dealt into k folds of near-equal size (fold i = items i::k)."""
    order = sorted(qids)
    random.Random(seed).shuffle(order)
    return [sorted(order[i::k]) for i in range(k)]


def choose_alpha(per_alpha: dict[float, dict[str, float]], qids: list[str]) -> float:
    """Alpha with the best mean score over qids; ties go to the smallest alpha (closest to dense-only)."""
    best = max(np.mean([per_alpha[a][q] for q in qids]) for a in per_alpha)
    return min(a for a in per_alpha if np.isclose(np.mean([per_alpha[a][q] for q in qids]), best, rtol=0, atol=1e-12))


def cross_validate(per_alpha: dict[float, dict[str, float]], folds: list[list[str]]) -> dict:
    """For each fold: choose alpha on the other folds, score the held-out fold with it.
    Returns per-query held-out scores (every qid exactly once) and the alpha chosen per fold."""
    per_query, chosen = {}, []
    for i, test in enumerate(folds):
        train = [q for j, f in enumerate(folds) if j != i for q in f]
        a = choose_alpha(per_alpha, train)
        chosen.append({"fold": i, "alpha": a, "test_qids": test,
                       "train_mean": float(np.mean([per_alpha[a][q] for q in train])),
                       "test_mean": float(np.mean([per_alpha[a][q] for q in test]))})
        for q in test:
            per_query[q] = per_alpha[a][q]
    return {"per_query": per_query, "mean": float(np.mean(list(per_query.values()))), "folds": chosen}


def median_alpha(alphas: list[float]) -> float:
    """Median of the per-fold CV choices (odd k, so an actual grid value)."""
    a = sorted(alphas)
    if len(a) % 2 == 0:
        raise ValueError("need an odd number of folds")
    return a[len(a) // 2]


def unjudged(runs: dict, qrels: dict, k: int) -> list[tuple[str, str]]:
    """(qid, docid) in any run's trec_eval top k with no grade (trec_eval order: metrics.trec_eval_topk)."""
    from metrics import unjudged_topk
    return unjudged_topk(runs, qrels, k)


def merge_qrels(old: dict, new: dict) -> dict:
    """old ∪ new; a pair graded in both must have the same grade (originals are never overwritten)."""
    clash = {p: (old[p], g) for p, g in new.items() if p in old and old[p] != g}
    if clash:
        raise ValueError(f"{len(clash)} pairs already graded differently, e.g. {list(clash.items())[:3]}")
    return {**old, **new}


# ---------- fusion (pyserini) ----------
def fuse(dense: list, sparse: list, alpha: float, k: int, normalization: bool, weight_on_dense: bool) -> list:
    from pyserini.search.hybrid import HybridSearcher
    return HybridSearcher._hybrid_results(dense, sparse, alpha, k, normalization, weight_on_dense)


def load_candidates(p: Path):
    """Rebuild hit objects with the score types the live searchers return (recorded at build time), so fusion
    arithmetic matches cfpb_hyde.search bit for bit."""
    from pyserini.search.faiss import DenseSearchResult
    c = json.loads(p.read_text())
    cast = {"float32": np.float32, "float": float}
    dt, st = cast[c["types"]["dense"]], cast[c["types"]["sparse"]]
    return {qid: ([DenseSearchResult(d, dt(s)) for d, s in v["dense"]],
                  [DenseSearchResult(d, st(s)) for d, s in v["sparse"]]) for qid, v in c["queries"].items()}, c


def tie_sorted(pairs: list[tuple[str, float]], depth: int) -> list[tuple[str, int, float]]:
    """Order (docid, score) the way trec_eval will read them back from a %.6f run file: score rounded to 6
    decimals, descending, ties by docid descending (metrics.trec_eval_topk); keep `depth`, assign ranks. Makes the
    written top `depth` independent of Faiss/set iteration order among exactly tied scores."""
    rows = sorted(((d, round(float(sc), 6)) for d, sc in pairs), key=lambda x: (x[1], x[0]), reverse=True)[:depth]
    return [(d, i + 1, sc) for i, (d, sc) in enumerate(rows)]


def fused_run(dense: list, sparse: list, alpha: float, depth: int, normalization: bool, weight_on_dense: bool):
    """Pyserini fusion over the full candidate union (k = |union|), then tie_sorted to `depth`."""
    n = len({h.docid for h in dense} | {h.docid for h in sparse})
    return tie_sorted([(h.docid, h.score) for h in fuse(dense, sparse, alpha, n, normalization, weight_on_dense)], depth)


def compare_runs(saved: list[tuple[str, int, float]], mine: list[tuple[str, int, float]]) -> dict:
    """Same ranking up to exact ties? Score sequences equal at 6 decimals, and the docids scoring strictly above
    the last (possibly truncated) tie group are the same set."""
    ss, ms = [round(s, 6) for _, _, s in saved], [round(s, 6) for _, _, s in mine]
    if ss != ms:
        return {"scores_equal": False, "docids_above_last_tie_equal": False}
    last = ss[-1]
    a = {d for d, _, s in saved if round(s, 6) > last}
    b = {d for d, _, s in mine if round(s, 6) > last}
    return {"scores_equal": True, "docids_above_last_tie_equal": a == b,
            "same_docid_set": {d for d, _, _ in saved} == {d for d, _, _ in mine}}


def check_build(cfg) -> dict:
    """Rebuilt top-100 lists vs the saved runs (eval/runs/*.trec, written by run_pool.py with %.6f scores)."""
    R = cfg.retrieval
    cands, _ = load_candidates(OUT / "candidates.json")
    rebuilt = {"hyde": {q: tie_sorted([(h.docid, h.score) for h in d], 100) for q, (d, s) in cands.items()},
               "bm25": {q: tie_sorted([(h.docid, h.score) for h in s], 100) for q, (d, s) in cands.items()},
               "hybrid": {q: fused_run(d, s, R.fusion_alpha, 100, R.fusion_normalization, R.fusion_weight_on_dense)
                          for q, (d, s) in cands.items()}}
    check = {"alpha_used_for_hybrid_check": R.fusion_alpha}
    for mode, mine in rebuilt.items():
        saved = read_run(ROOT / "eval" / "runs" / f"{mode}.trec")
        per = {q: compare_runs(saved[q], mine[q]) for q in saved}
        check[mode] = {"n": len(per), "scores_equal": sum(v["scores_equal"] for v in per.values()),
                       "docids_above_last_tie_equal": sum(v["docids_above_last_tie_equal"] for v in per.values()),
                       "same_docid_set": sum(bool(v.get("same_docid_set")) for v in per.values()),
                       "different_docid_set": sorted(q for q, v in per.items() if not v.get("same_docid_set"))}
    (OUT / "build_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))
    return check


# ---------- stages ----------
def build(cfg, queries):
    from cfpb_hyde.embed import doc_text, hyde_vector, query_text
    from cfpb_hyde.provider import embed
    from cfpb_hyde.search import Retriever
    R, k0 = cfg.retrieval, cfg.retrieval.hybrid_k0
    ret = Retriever(cfg)  # loads the Faiss index once
    logs = ROOT / cfg.paths.hyde_logs / POOL_RUN
    out, dense_run, sparse_run, types = {}, {}, {}, {}
    for qid, q in queries:
        rec = json.loads((logs / f"{qid}.json").read_text())
        if rec["query"] != q or rec["embedding_model"] != cfg.models.embedder or len(rec["documents"]) != cfg.hyde.n_docs:
            raise ValueError(f"{qid}: hyde log does not match query/embedder/n_docs")
        vecs = embed([query_text(q)] + [doc_text(d) for d in rec["documents"]])
        v = hyde_vector(vecs[0], vecs[1:])
        dense, sparse = ret.dense.search(v, k0), ret.bm25.search(q, k0)
        types = {"dense": type(dense[0].score).__name__, "sparse": type(sparse[0].score).__name__}
        out[qid] = {"dense": [[h.docid, float(h.score)] for h in dense], "sparse": [[h.docid, float(h.score)] for h in sparse]}
        dense_run[qid] = [(h.docid, i + 1, float(h.score)) for i, h in enumerate(dense[:100])]
        sparse_run[qid] = [(h.docid, i + 1, float(h.score)) for i, h in enumerate(sparse[:100])]
        print(f"{qid}: dense {len(dense)} sparse {len(sparse)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps({
        "k0": k0, "hyde_log_run": POOL_RUN, "types": types, "embedder": cfg.models.embedder, "queries": out}))
    check_build(cfg)


def sweep(cfg):
    R = cfg.retrieval
    cands, meta = load_candidates(OUT / "candidates.json")
    runs = {}
    for a in ALPHAS:
        run = {q: fused_run(d, s, a, 100, R.fusion_normalization, R.fusion_weight_on_dense) for q, (d, s) in cands.items()}
        write_run(OUT / "runs" / f"alpha_{alpha_tag(a)}.trec", run, tag=f"hybrid_a{alpha_tag(a)}")
        runs[a] = read_run(OUT / "runs" / f"alpha_{alpha_tag(a)}.trec")  # read back: trec_eval sees %.6f scores
    main_runs = {m: read_run(ROOT / "eval" / "runs" / f"{m}.trec") for m in ("bm25", "hyde", "hybrid")}
    qrels = read_qrels(ROOT / "eval" / "qrels.txt")
    todo = unjudged({**runs, **main_runs}, qrels, 10)
    with open(OUT / "to_judge.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "docid", "modes"])
        for qid, d in todo:
            src = [f"alpha_{alpha_tag(a)}" for a, r in runs.items() if (qid, d) in set(unjudged({a: r}, qrels, 10))]
            src += [m for m, r in main_runs.items() if (qid, d) in set(unjudged({m: r}, qrels, 10))]
            w.writerow([qid, d, ",".join(src)])
    print(f"{len(todo)} unjudged trec_eval top-10 pairs -> {OUT / 'to_judge.tsv'}")


def merge(new_path: Path, target: Path, backup: Path):
    """target := target ∪ new. The first merge copies target to a read-only backup; every merge checks that the
    backup's grades are still all present and unchanged."""
    if not backup.exists():
        backup.write_text(target.read_text())
        backup.chmod(0o444)
    orig = read_qrels(backup)
    merged = merge_qrels(merge_qrels(orig, read_qrels(target)), read_qrels(new_path))
    write_qrels(target, merged)
    print(f"{target}: {len(orig)} original + {len(merged) - len(orig)} new = {len(merged)} (backup {backup})")


def evaluate(cfg):
    from cfpb_hyde.eval.stats import paired_tests, trec_eval_per_query
    from metrics import bootstrap_mean_ci
    th, qrels = cfg.eval.relevance_threshold, ROOT / "eval" / "qrels.txt"
    q = read_qrels(qrels)
    runs = {a: read_run(OUT / "runs" / f"alpha_{alpha_tag(a)}.trec") for a in ALPHAS}
    left = unjudged(runs, q, 10)
    if left:
        raise SystemExit(f"{len(left)} top-10 pairs still unjudged, e.g. {left[:3]}; judge + merge first")
    per = {}
    for a in ALPHAS:
        p = OUT / "runs" / f"alpha_{alpha_tag(a)}.trec"
        per[a] = {m: trec_eval_per_query(qrels, p, m, th) for m in ("ndcg_cut.10", "P.10")}
    base = {m: {meas: trec_eval_per_query(qrels, ROOT / "eval" / "runs" / f"{m}.trec", meas, th)
                for meas in ("ndcg_cut.10", "P.10")} for m in ("bm25", "hyde", "hybrid")}
    nd = {a: {k: v for k, v in per[a]["ndcg_cut.10"].items() if k != "all"} for a in ALPHAS}
    qids = sorted(nd[ALPHAS[0]])
    best_full = choose_alpha(nd, qids)
    folds = kfold_split(qids, 5, cfg.eval.seed)
    cv = cross_validate(nd, folds)
    hy = {k: v for k, v in base["hyde"]["ndcg_cut.10"].items() if k != "all"}
    bm = {k: v for k, v in base["bm25"]["ndcg_cut.10"].items() if k != "all"}
    med = median_alpha([f["alpha"] for f in cv["folds"]])
    res = {
        "date": "2026-12-06", "k0": json.loads((OUT / "candidates.json").read_text())["k0"],
        "normalization": cfg.retrieval.fusion_normalization, "weight_on_dense": cfg.retrieval.fusion_weight_on_dense,
        "sweep": {alpha_tag(a): {"ndcg10": per[a]["ndcg_cut.10"]["all"], "p10": per[a]["P.10"]["all"],
                                 "ndcg10_ci95": bootstrap_mean_ci(list(nd[a].values()))} for a in ALPHAS},
        "best_alpha_full": best_full, "best_alpha_full_ndcg10": float(np.mean(list(nd[best_full].values()))),
        "cv": {"k": 5, "seed": cfg.eval.seed, "selection": "best mean nDCG@10 on 24 training queries; ties -> smaller alpha",
               **cv, "ndcg10_ci95": bootstrap_mean_ci(list(cv["per_query"].values()))},
        "tests_ndcg10": {"cv_vs_hyde": paired_tests(cv["per_query"], hy), "cv_vs_bm25": paired_tests(cv["per_query"], bm),
                         "best_full_vs_hyde": paired_tests(nd[best_full], hy), "best_full_vs_bm25": paired_tests(nd[best_full], bm)},
        "median_cv_alpha": med,
        "tests_median_cv_alpha_ndcg10": {"vs_hyde": paired_tests(nd[med], hy), "vs_bm25": paired_tests(nd[med], bm),
                                         "vs_alpha_0.1": paired_tests(nd[med], nd[0.1])},
        "per_alpha_vs_hyde_ndcg10": {alpha_tag(a): paired_tests(nd[a], hy) for a in ALPHAS if a != 0},
        "reference": {m: {"ndcg10": base[m]["ndcg_cut.10"]["all"], "p10": base[m]["P.10"]["all"]} for m in base},
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print("| alpha | nDCG@10 | P@10 |\n|---|---|---|")
    for a in ALPHAS:
        s = res["sweep"][alpha_tag(a)]
        print(f"| {alpha_tag(a)} | {s['ndcg10']:.4f} | {s['p10']:.4f} |")
    print(json.dumps({k: res[k] for k in ("best_alpha_full", "best_alpha_full_ndcg10")}, indent=1))
    print("CV mean nDCG@10", round(cv["mean"], 4), "folds", [f["alpha"] for f in cv["folds"]], "median", med,
          "nDCG@10 at median", round(float(np.mean(list(nd[med].values()))), 4))
    print("median-alpha tests", json.dumps(res["tests_median_cv_alpha_ndcg10"], indent=1))
    print({a: (round(t["t_p"], 3), round(t["w_p"], 3)) for a, t in res["per_alpha_vs_hyde_ndcg10"].items()})
    print(json.dumps(res["tests_ndcg10"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "check", "sweep", "merge", "evaluate"])
    ap.add_argument("--queries", type=Path, default=ROOT / "queries" / "queries.tsv")
    ap.add_argument("--new", type=Path, default=OUT / "judge_v8" / "qrels.txt", help="merge: new grades")
    ap.add_argument("--target", type=Path, default=ROOT / "eval" / "qrels.txt", help="merge: qrels to extend")
    ap.add_argument("--backup", type=Path, default=ROOT / "eval" / "qrels.v8-pool-original.txt")
    a = ap.parse_args()
    cfg = load()
    if a.stage == "build":
        build(cfg, read_queries(a.queries))
    elif a.stage == "check":
        check_build(cfg)
    elif a.stage == "sweep":
        sweep(cfg)
    elif a.stage == "merge":
        merge(a.new, a.target, a.backup)
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
