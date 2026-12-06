"""Export a seeded random sample of pooled (qid, docid) pairs for human labelling (no judge grade shown).

  uv run python scripts/human_sample.py QUERIES.tsv [--pool eval/pool.tsv] [--out eval/human_sample.tsv]

Samples from the pool (the judge grades the whole pool), so human grading can happen before or blind to judging.

Output is a tab-separated file written with Python's csv module (fields containing tabs/newlines/quotes are
double-quoted). Fill the `label` column with 0-3 using the same UMBRELA scale the judge used.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfpb_hyde.config import ROOT, load  # noqa: E402
from cfpb_hyde.eval.trec import load_narratives, read_pool, read_queries  # noqa: E402


def sample_pairs(pairs, n: int, seed: int) -> list[tuple[str, str]]:
    pairs = sorted(pairs)
    if n > len(pairs):
        raise ValueError(f"sample size {n} > {len(pairs)} pooled pairs")
    return random.Random(seed).sample(pairs, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", type=Path)
    ap.add_argument("--pool", type=Path, default=ROOT / "eval" / "pool.tsv")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "human_sample.tsv")
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="earlier sample TSV whose (qid, docid) pairs must not be drawn again (repeatable)")
    ap.add_argument("--seed", type=int, default=None, help="override eval.seed (use a new seed for a new sample)")
    a = ap.parse_args()
    cfg = load()
    queries = dict(read_queries(a.queries))
    excluded = set()
    for x in a.exclude:
        with open(x, newline="", encoding="utf-8") as f:
            excluded |= {(r["qid"], r["docid"]) for r in csv.DictReader(f, delimiter="\t")}
    if a.out.exists() and any(r.get("label", "").strip() for r in csv.DictReader(open(a.out, newline="", encoding="utf-8"), delimiter="\t")):
        raise SystemExit(f"{a.out} already has labels; refusing to overwrite")
    pairs = [p for p in read_pool(a.pool) if p not in excluded]
    sample = sample_pairs(pairs, cfg.eval.human_sample_size, cfg.eval.seed if a.seed is None else a.seed)
    texts = load_narratives(sorted({d for _, d in sample}))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["qid", "query", "docid", "narrative", "label"])
        for qid, d in sample:
            w.writerow([qid, queries[qid], d, texts[d], ""])
    print(f"wrote {len(sample)} rows -> {a.out}")


if __name__ == "__main__":
    main()
