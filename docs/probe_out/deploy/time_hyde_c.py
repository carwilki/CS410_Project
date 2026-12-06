import json, sys, time
from pathlib import Path
sys.path.insert(0, "/app")
from cfpb_hyde.config import load
from cfpb_hyde.hyde import hyde
cfg = load()
print(cfg.models.generator, cfg.models.embedder, cfg.provider.base_url, flush=True)
for q in ["accounts on my credit report that aren't mine",
          "debt collector keeps calling about a debt I already paid",
          "bank charged overdraft fees after deposit was held"]:
    t0 = time.time()
    v, rec = hyde(q, log_dir=Path("/tmp/hl"))
    print(json.dumps({"s": round(time.time() - t0, 1), "finish": [g["finish_reason"] for g in rec["generations"]],
                      "chars": [len(d) for d in rec["documents"]],
                      "think_leak": any(g["stripped_reasoning"] for g in rec["generations"])}), flush=True)
