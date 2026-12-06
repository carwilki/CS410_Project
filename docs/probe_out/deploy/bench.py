"""Per-mode latency in the app container (DP7): index cold start, then bm25 / hyde / hybrid per query.
Run: docker compose exec app python /app/docs/probe_out/deploy/bench.py   (copy it in if .dockerignore'd)
Call with --cold-model after `docker compose exec ollama ollama stop gemma4:e2b` to time a model cold load."""
import json, statistics, sys, time
sys.path.insert(0, "/app")
import pandas as pd

from cfpb_hyde.config import load
from cfpb_hyde.search import Retriever

cfg = load()
t0 = time.time(); r = Retriever(); t_open = time.time() - t0
t0 = time.time(); r.warm(); t_warm = time.time() - t0
qs = pd.read_csv("/tmp/queries.tsv", sep="\t")["query"].iloc[:5].tolist()
out = {"generator": cfg.models.generator, "embedder": cfg.models.embedder, "index_open_s": round(t_open, 2),
       "warm_s": round(t_warm, 2), "per_query": []}
for q in qs:
    row = {}
    for mode in ("bm25", "hyde", "hybrid"):
        t0 = time.time(); res = r.search(q, mode, 10); row[mode] = round(time.time() - t0, 2)
        assert len(res.hits) == 10
    out["per_query"].append(row)
    print(json.dumps(row), flush=True)
for mode in ("bm25", "hyde", "hybrid"):
    v = [x[mode] for x in out["per_query"]]
    out[mode] = {"median_s": statistics.median(v), "min_s": min(v), "max_s": max(v)}
print(json.dumps(out, indent=1))
