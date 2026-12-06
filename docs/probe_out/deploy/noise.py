"""Noise test: HyDE sampling noise (two LM Studio HyDE runs) vs backend noise (same docs, LM Studio vs Ollama-Q4)."""
import json, sys, time
sys.path.insert(0, "/Users/cwilkins/Projects/school/cs410/project/.claude/worktrees/agent-a5a5b942954b0c946")
import faiss, numpy as np, pandas as pd, requests

from cfpb_hyde.config import load
from cfpb_hyde.embed import doc_text, hyde_vector, query_text
from cfpb_hyde.hyde import generate
from cfpb_hyde.provider import embed

S = "/Users/cwilkins/Projects/school/cs410/project/artifacts/sample200k"
OLL, OM = "http://localhost:11435/v1", "nomic-q4"
cfg = load()
idx = faiss.read_index(f"{S}/indexes/faiss_nomic768/index")
docids = open(f"{S}/indexes/faiss_nomic768/docid").read().split()
assert idx.ntotal == len(docids) == 200000


def oll(texts):
    r = requests.post(f"{OLL}/embeddings", json={"model": OM, "input": texts}, timeout=600)
    r.raise_for_status()
    v = np.asarray([d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def top(v, k=10):
    _, I = idx.search(np.ascontiguousarray(v, dtype=np.float32), k)
    return [docids[i] for i in I[0]]


qs = pd.read_csv("/Users/cwilkins/Projects/school/cs410/project/queries/queries.tsv", sep="\t").iloc[:10]
rows = []
for qid, q in zip(qs["qid"], qs["query"]):
    runs = []
    for _ in range(2):
        for att in range(5):
            try:
                docs = [g["clean"] for g in generate(q)]
                break
            except Exception as e:
                print("retry", e, flush=True); time.sleep(5)
        texts = [query_text(q)] + [doc_text(d) for d in docs]
        runs.append((texts, embed(texts)))
    (t1, v1), (_, v2) = runs
    h1, h2 = hyde_vector(v1[0], v1[1:]), hyde_vector(v2[0], v2[1:])
    o1 = oll(t1)
    ho = hyde_vector(o1[0], o1[1:])
    a, b, c = top(h1), top(h2), top(ho)
    rows.append({"qid": qid, "sampling_overlap": len(set(a) & set(b)) / 10, "backend_overlap": len(set(a) & set(c)) / 10,
                 "backend_vec_cos": float((h1 @ ho.T)[0, 0] / np.linalg.norm(h1) / np.linalg.norm(ho)),
                 "per_text_cos_min": float((v1 * o1).sum(1).min())})
    print(json.dumps(rows[-1]), flush=True)
s = np.mean([r["sampling_overlap"] for r in rows]); b = np.mean([r["backend_overlap"] for r in rows])
print(json.dumps({"mean_sampling_overlap_a": s, "mean_backend_overlap_b": b, "accept": bool(b >= s),
                  "generator": cfg.models.generator, "temperature": cfg.hyde.temperature, "n_docs": cfg.hyde.n_docs,
                  "mode": "dense (hyde) top-10, 200k sample IndexFlatIP"}, indent=1))
