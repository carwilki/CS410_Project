"""Embedding parity: Ollama nomic-embed-text vs LM Studio text-embedding-nomic-embed-text-v1.5."""
import json, sys, time
import numpy as np, pyarrow.parquet as pq, requests, pandas as pd

M = "/Users/cwilkins/Projects/school/cs410/project"
OLL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:11435/v1"
OM = sys.argv[2] if len(sys.argv) > 2 else "nomic-embed-text"
LMS = "http://localhost:1234/v1"


def emb(base, model, texts):
    out = []
    for i in range(0, len(texts), 16):
        r = requests.post(f"{base}/embeddings", json={"model": model, "input": texts[i:i + 16]}, timeout=600)
        r.raise_for_status()
        out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
    v = np.asarray(out, dtype=np.float32)
    return v, np.linalg.norm(v, axis=1)


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


t = pq.ParquetFile(f"{M}/artifacts/corpus.parquet").read_row_group(0, columns=["id", "narrative", "n_tokens"]).to_pandas()
t = t.iloc[:4096]
stored = np.load(f"{M}/artifacts/embed_work/chunk_00000.npy")
assert stored.shape == (4096, 768)
rng = np.random.default_rng(410)
idx = np.sort(rng.choice(4096, 50, replace=False))
docs = ["search_document: " + x for x in t["narrative"].iloc[idx]]
t0 = time.time(); o, on = emb(OLL, OM, docs); t_o = time.time() - t0
l, ln = emb(LMS, "text-embedding-nomic-embed-text-v1.5", docs)
cos_ol = (unit(o) * unit(l)).sum(1)
cos_os = (unit(o) * stored[idx]).sum(1)
cos_ls = (unit(l) * stored[idx]).sum(1)
ntok = t["n_tokens"].iloc[idx].to_numpy()
qs = pd.read_csv(f"{M}/queries/queries.tsv", sep="\t")["query"].iloc[:5].tolist()
qo, _ = emb(OLL, OM, ["search_query: " + q for q in qs])
ql, _ = emb(LMS, "text-embedding-nomic-embed-text-v1.5", ["search_query: " + q for q in qs])
top = []
for a, b in zip(unit(qo), unit(ql)):
    sa, sb = stored @ a, stored @ b
    ta, tb = np.argsort(-sa, kind="stable")[:10], np.argsort(-sb, kind="stable")[:10]
    # duplicates have identical vectors: compare the top-10 score multisets as well as ids
    top.append({"same_ids_ordered": ta.tolist() == tb.tolist(), "same_id_set": set(ta) == set(tb),
                "score_lists_close": bool(np.allclose(np.sort(sa[ta]), np.sort(sb[tb]), atol=2e-3)),
                "q_cos": float(a @ b)})
res = {"n_docs": 50, "ollama_norm_minmax": [float(on.min()), float(on.max())],
       "cos_ollama_vs_lmstudio": {"mean": float(cos_ol.mean()), "min": float(cos_ol.min())},
       "cos_ollama_vs_stored_index": {"mean": float(cos_os.mean()), "min": float(cos_os.min())},
       "cos_lmstudio_vs_stored_index": {"mean": float(cos_ls.mean()), "min": float(cos_ls.min())},
       "docs_over_2048_tokens": int((ntok > 2048).sum()), "min_cos_doc_tokens": int(ntok[cos_ol.argmin()]),
       "max_tokens_in_sample": int(ntok.max()),
       "ollama_embed_s_50docs": round(t_o, 2), "queries": top, "doc_set": "first 4096 corpus docs (chunk_00000)"}
print(json.dumps(res, indent=1))
