"""Build a prebuilt N-document sample of the search indexes (parquet, BM25, Faiss) from the full build,
without re-embedding, and package it as a release tarball.

    uv run python -m scripts.make_sample --n 200000 --seed 410 --out artifacts/sample200k

Docids: every docid in eval/pool.tsv, then a seeded sample stratified proportionally by product, drawn only
from docids present in the Faiss docid list. Vectors are copied from the full IndexFlatIP via np.memmap
(file = 45-byte header + n*dim float32, checked against reconstruct()). The JsonCollection is written in
scripts/build_corpus.py's format ({"id", "contents"} per line); that module builds the full corpus at import
time, so it cannot be imported here.
Archive root: artifacts/corpus.parquet, indexes/bm25/..., indexes/faiss_nomic768/{index,docid},
sample_manifest.json.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

import faiss
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from cfpb_hyde.config import ROOT, load, path

cfg = load()
DIM = cfg.embedding.dim
HEADER = 45  # IndexFlat header: fourcc, d, ntotal, 2 dummies, is_trained, metric, codes length
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def ids_sha1(ids):
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()


def faiss_rows():
    """Memmap of the full index's vectors, checked against faiss reconstruct()."""
    f = path(cfg.paths.faiss_index) / "index"
    docids = (path(cfg.paths.faiss_index) / "docid").read_text().split()
    n = len(docids)
    assert f.stat().st_size == HEADER + n * DIM * 4, "unexpected Faiss file size"
    mm = np.memmap(f, dtype="float32", mode="r", offset=HEADER, shape=(n, DIM))
    ix = faiss.read_index(str(f), faiss.IO_FLAG_MMAP)
    assert ix.ntotal == n and ix.d == DIM and isinstance(ix, faiss.IndexFlatIP)
    for i in (0, n // 2, n - 1):
        assert np.array_equal(ix.reconstruct(i), mm[i]), f"memmap row {i} != reconstruct"
    del ix
    return docids, mm


def choose(n, seed, corpus_ids, products, faiss_set):
    pool = set(line.split("\t")[1] for line in (ROOT / "eval/pool.tsv").read_text().splitlines()[1:] if line)
    missing = pool - faiss_set
    assert not missing, f"{len(missing)} pool docids not in Faiss"
    eligible = np.array([d in faiss_set for d in corpus_ids])
    is_pool = np.array([d in pool for d in corpus_ids])
    chosen = is_pool.copy()
    rest = n - int(is_pool.sum())
    cand = eligible & ~is_pool
    # proportional allocation by product over the remaining candidates (largest remainder)
    prods, inv = np.unique(products, return_inverse=True)
    counts = np.bincount(inv[cand], minlength=len(prods))
    raw = rest * counts / counts.sum()
    quota = np.floor(raw).astype(int)
    quota[np.argsort(-(raw - quota))[:rest - quota.sum()]] += 1
    rng = np.random.default_rng(seed)
    for p, q in enumerate(quota):
        rows = np.flatnonzero(cand & (inv == p))
        chosen[rng.choice(rows, size=q, replace=False)] = True
    assert chosen.sum() == n
    return np.flatnonzero(chosen), len(pool)


def run(cmd):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def build_bm25(table, out):
    jc, idx = out / "json_collection", out / "indexes/bm25"
    for d in (jc, idx):
        if d.exists():
            shutil.rmtree(d)
    jc.mkdir(parents=True)
    ids, txt = table.column("id").to_pylist(), table.column("narrative").to_pylist()
    shards = os.cpu_count() or 1
    size = -(-len(ids) // shards)
    for s, i in enumerate(range(0, len(ids), size)):
        with open(jc / f"docs{s:02d}.jsonl", "w") as f:
            for did, t in zip(ids[i:i + size], txt[i:i + size]):
                f.write(json.dumps({"id": did, "contents": t}) + "\n")
    run([sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
         "--input", str(jc), "--index", str(idx),
         "--generator", "DefaultLuceneDocumentGenerator", "--threads", str(os.cpu_count())])
    from pyserini.search.lucene import LuceneSearcher
    got = LuceneSearcher(str(idx)).num_docs
    assert got == len(ids), f"BM25 has {got} docs, expected {len(ids)}"
    log(f"BM25 verified: num_docs={got}")


def build_faiss(mm, rows, sample_ids, out):
    d = out / "indexes/faiss_nomic768"
    d.mkdir(parents=True, exist_ok=True)
    vecs = np.ascontiguousarray(mm[rows])  # rows sorted: sequential reads
    ix = faiss.IndexFlatIP(DIM)
    ix.add(vecs)
    faiss.write_index(ix, str(d / "index"))
    (d / "docid").write_text("\n".join(sample_ids) + "\n")
    assert (d / "index").stat().st_size == HEADER + len(rows) * DIM * 4
    log(f"Faiss written: {ix.ntotal} vectors")
    return vecs


def verify(mm, rows, vecs, sample_ids, out, seed):
    from pyserini.search.faiss import FaissSearcher
    from pyserini.search.lucene import LuceneSearcher
    fs = FaissSearcher(str(out / "indexes/faiss_nomic768"), query_encoder=object())
    ls = LuceneSearcher(str(out / "indexes/bm25"))
    assert fs.index.ntotal == len(sample_ids)
    rng = np.random.default_rng(seed + 1)
    for qi in rng.choice(len(rows), 5, replace=False):
        q = np.array(mm[rows[qi]])  # query = stored vector, read from the FULL index
        full_sub = mm[rows] @ q      # brute force over the sampled rows of the full index
        top = np.argsort(-full_sub, kind="stable")[:10]
        hits = fs.search(q[None, :], 10)
        got_ids, got_s = [h.docid for h in hits], np.array([h.score for h in hits])
        exp_ids, exp_s = [sample_ids[i] for i in top], full_sub[top]
        assert set(got_ids) == set(exp_ids), (got_ids, exp_ids)
        assert np.allclose(got_s, exp_s, atol=1e-5), (got_s, exp_s)
        assert np.isclose(full_sub[qi], got_s[0])  # self scores top (duplicate narratives can tie it out of top 10)
        log(f"dense ok: q={sample_ids[qi]} top10 match, max |dscore| {np.abs(got_s - exp_s).max():.2e}")
    h = ls.search("bank account", 10)
    assert len(h) == 10 and all(x.docid in set(sample_ids) for x in h)
    log(f"LuceneSearcher ok: num_docs={ls.num_docs}, 'bank account' top1 {h[0].docid}")


def package(out, rel):
    rel.mkdir(parents=True, exist_ok=True)
    tgz = rel / "cfpb_sample200k.tar.gz"
    members = ["artifacts/corpus.parquet", "indexes/bm25", "indexes/faiss_nomic768/index",
               "indexes/faiss_nomic768/docid", "sample_manifest.json"]
    with tarfile.open(tgz, "w:gz", compresslevel=6) as t:
        for m in members:
            t.add(out / m, arcname=m)
    h = hashlib.sha256()
    with open(tgz, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    (rel / (tgz.name + ".sha256")).write_text(f"{h.hexdigest()}  {tgz.name}\n")
    log(f"archive {tgz} {tgz.stat().st_size / 2**20:.1f} MiB sha256 {h.hexdigest()}")
    return tgz


def smoke(tgz, scratch):
    """Extract to a scratch dir and point a Retriever at it via absolute paths (config.path: ROOT / abs = abs)."""
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    with tarfile.open(tgz) as t:
        t.extractall(scratch, filter="data")
    from cfpb_hyde.search import Retriever
    c = load()
    c["paths"].update(corpus_parquet=str(scratch / "artifacts/corpus.parquet"),
                      bm25_index=str(scratch / "indexes/bm25"),
                      faiss_index=str(scratch / "indexes/faiss_nomic768"))
    r = Retriever(c)
    res = r.search("bank charged overdraft fees on my checking account", "bm25", 5)
    m = r.meta.loc[res.hits[0].docid]
    log(f"smoke ok: dense ntotal={r.dense.index.ntotal}, meta rows={len(r.meta)}, bm25 top1 {res.hits[0].docid} "
        f"({m['product']}) {[h.docid for h in res.hits]}")


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=410)
    ap.add_argument("--out", default="artifacts/sample200k")
    ap.add_argument("--release-dir", default="artifacts/release")
    ap.add_argument("--smoke-dir", help="extract the archive here and smoke-test a Retriever on it")
    a = ap.parse_args()
    out = path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    faiss_ids, mm = faiss_rows()
    log(f"full Faiss: {len(faiss_ids)} vectors (memmap layout verified)")
    meta = pq.read_table(path(cfg.paths.corpus_parquet), columns=["id", "product"])
    corpus_ids = meta.column("id").to_pylist()
    products = np.array(meta.column("product").to_pylist())
    source_sha = ids_sha1(corpus_ids)
    rows_c, n_pool = choose(a.n, a.seed, corpus_ids, products, set(faiss_ids))
    sample_ids = [corpus_ids[i] for i in rows_c]
    log(f"chose {len(sample_ids)} docids ({n_pool} from eval pool)")

    # Faiss rows for the chosen docids (same order as corpus when nothing failed, but map explicitly)
    fpos = {d: i for i, d in enumerate(faiss_ids)}
    rows_f = np.array([fpos[d] for d in sample_ids])
    assert np.all(np.diff(rows_f) > 0)

    tbl = pq.read_table(path(cfg.paths.corpus_parquet)).take(rows_c)
    assert tbl.column("id").to_pylist() == sample_ids
    (out / "artifacts").mkdir(exist_ok=True)
    pq.write_table(tbl, out / "artifacts/corpus.parquet")
    log(f"parquet written: {tbl.num_rows} rows, schema {tbl.schema.names}")

    build_bm25(tbl, out)
    vecs = build_faiss(mm, rows_f, sample_ids, out)
    verify(mm, rows_f, vecs, sample_ids, out, a.seed)

    vc = pc.value_counts(tbl.column("product")).to_pylist()
    manifest = {
        "n_docs": len(sample_ids), "ids_sha1": ids_sha1(sample_ids),
        "embedder": cfg.models.embedder, "document_prefix": cfg.embedding.document_prefix, "dim": DIM,
        "seed": a.seed, "source": {"corpus_sha": source_sha, "n_docs": len(corpus_ids)},
        "product_distribution": dict(sorted(((v["values"], v["counts"]) for v in vc), key=lambda x: -x[1])),
        "pool_docs_included": n_pool,
    }
    (out / "sample_manifest.json").write_text(json.dumps(manifest, indent=1))
    tgz = package(out, path(a.release_dir))
    if a.smoke_dir:
        smoke(tgz, path(a.smoke_dir))
    log("done")


if __name__ == "__main__":
    main()
