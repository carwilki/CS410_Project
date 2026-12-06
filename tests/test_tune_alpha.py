"""Pure helpers in scripts/metrics.py and scripts/tune_alpha.py (2026-12-06)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import metrics  # noqa: E402
import tune_alpha as ta  # noqa: E402

from cfpb_hyde.eval.stats import trec_eval_per_query  # noqa: E402


# ---------- metrics.py ----------
def test_trec_eval_topk_matches_trec_eval_tie_break(tmp_path):
    # tied scores: trec_eval puts the larger docno first regardless of file order / rank column
    hits = [("a", 1, 1.0), ("b", 2, 1.0), ("c", 3, 2.0)]
    assert metrics.trec_eval_topk(hits, 2) == ["c", "b"]
    (tmp_path / "q").write_text("q1 0 a 3\nq1 0 b 0\nq1 0 c 0\n")
    (tmp_path / "r").write_text("q1 Q0 a 1 1.0 r\nq1 Q0 b 2 1.0 r\nq1 Q0 c 3 2.0 r\n")
    # relevant 'a' is third under trec_eval's order -> RR 1/3
    assert trec_eval_per_query(tmp_path / "q", tmp_path / "r", "recip_rank", 2)["q1"] == pytest.approx(1 / 3, abs=1e-4)


def test_unjudged_topk_uses_trec_eval_order():
    runs = {"m": {"q1": [("a", 1, 1.0), ("z", 2, 1.0), ("b", 3, 0.5)]}}
    # rank column puts 'a' first, but trec_eval takes 'z' first at the tie
    assert metrics.unjudged_topk(runs, {("q1", "a"): 3}, 1) == [("q1", "z")]
    assert metrics.unjudged_topk(runs, {("q1", "z"): 3}, 1) == []


def test_bootstrap_mean_ci_deterministic_and_brackets_mean():
    v = [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    lo, hi = metrics.bootstrap_mean_ci(v, 2000, seed=1)
    assert lo <= np.mean(v) <= hi
    assert (lo, hi) == metrics.bootstrap_mean_ci(v, 2000, seed=1)
    assert metrics.bootstrap_mean_ci([0.5] * 5, 100) == (0.5, 0.5)


def test_human_precision_counts_pairs_in_top_k_by_rank():
    runs = {"m": {"q1": [("a", 1, 3.0), ("b", 2, 2.0), ("c", 3, 1.0)]}}
    labels = {("q1", "a"): 3, ("q1", "b"): 1, ("q1", "c"): 3, ("q2", "a"): 3}
    r = metrics.human_precision(labels, runs, k=2, threshold=2, n_boot=200)["m"]
    assert r["n"] == 2 and r["p"] == 0.5 and r["grade3_share"] == 0.5


def test_kappa_ci_perfect_agreement():
    h = [0, 1, 2, 3] * 5
    r = metrics.kappa_ci(h, h, 2, n_boot=50)
    assert r["kappa_quadratic"] == pytest.approx(1.0) and r["kappa_quadratic_ci95"] == [1.0, 1.0]


# ---------- tune_alpha.py ----------
def test_kfold_split_partition_and_seed():
    qids = [f"q{i:02d}" for i in range(1, 31)]
    folds = ta.kfold_split(qids, 5, 410)
    assert sorted(q for f in folds for q in f) == qids and [len(f) for f in folds] == [6] * 5
    assert folds == ta.kfold_split(list(reversed(qids)), 5, 410)  # input order does not matter
    assert folds != ta.kfold_split(qids, 5, 411)


def test_choose_alpha_best_mean_ties_to_smaller():
    per = {0: {"a": 0.5, "b": 0.5}, 0.5: {"a": 0.9, "b": 0.1}, 1: {"a": 0.2, "b": 0.2}}
    assert ta.choose_alpha(per, ["a", "b"]) == 0  # 0 and 0.5 tie at 0.5
    assert ta.choose_alpha(per, ["a"]) == 0.5


def test_cross_validate_scores_each_query_once_out_of_fold():
    per = {0: {"a": 1.0, "b": 0.0, "c": 0.0}, 1: {"a": 0.0, "b": 1.0, "c": 1.0}}
    cv = ta.cross_validate(per, [["a"], ["b"], ["c"]])
    # fold a: train b,c -> alpha 1 -> a scores 0; fold b: train a,c -> tie 0.5/0.5 -> alpha 0 -> b scores 0
    assert [f["alpha"] for f in cv["folds"]] == [1, 0, 0]
    assert cv["per_query"] == {"a": 0.0, "b": 0.0, "c": 0.0} and cv["mean"] == 0.0


def test_median_alpha():
    assert ta.median_alpha([0.7, 0, 0.7, 0.3, 0.5]) == 0.5
    with pytest.raises(ValueError):
        ta.median_alpha([0, 1])


def test_merge_qrels_keeps_originals_and_rejects_conflicts():
    old = {("q1", "a"): 3}
    assert ta.merge_qrels(old, {("q1", "b"): 1, ("q1", "a"): 3}) == {("q1", "a"): 3, ("q1", "b"): 1}
    with pytest.raises(ValueError):
        ta.merge_qrels(old, {("q1", "a"): 2})


def test_tie_sorted_rounds_and_breaks_ties_by_docid_desc():
    rows = ta.tie_sorted([("a", 0.1234564), ("b", 0.1234561), ("c", 0.9)], 2)
    assert rows == [("c", 1, 0.9), ("b", 2, 0.123456)]  # a and b tie at 6 decimals -> 'b' first


def test_fused_run_uses_pyserini_fusion():
    from pyserini.search.faiss import DenseSearchResult as H
    dense = [H("d1", np.float32(0.9)), H("d2", np.float32(0.5))]
    sparse = [H("d2", 10.0), H("d3", 2.0)]
    # normalized: dense d1 .5, d2 -.5, d3 min -> -.5; sparse d2 .5, d3 -.5, d1 min -> -.5; d1/d2 tie -> d2 first
    run = ta.fused_run(dense, sparse, 1.0, 3, True, False)
    assert [d for d, _, _ in run] == ["d2", "d1", "d3"] and [s for _, _, s in run] == [0.0, 0.0, -1.0]
    assert [d for d, _, _ in ta.fused_run(dense, sparse, 0.0, 3, True, False)][0] == "d1"


def test_compare_runs():
    saved = [("a", 1, 0.9), ("b", 2, 0.5), ("c", 3, 0.5)]
    assert ta.compare_runs(saved, [("a", 1, 0.9), ("x", 2, 0.5), ("c", 3, 0.5)]) == {
        "scores_equal": True, "docids_above_last_tie_equal": True, "same_docid_set": False}
    assert not ta.compare_runs(saved, [("a", 1, 0.8), ("b", 2, 0.5), ("c", 3, 0.5)])["scores_equal"]
