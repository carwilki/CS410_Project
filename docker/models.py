"""One-shot model setup for the `models` compose service (talks to Ollama over its HTTP API).

1. Embedder: download the Q4_K_M nomic-embed-text-v1.5 GGUF (deploy.embedder_gguf_url), check its sha256
   (identical to LM Studio's bundled file the index was built with, DECISIONS DP1), upload it as a blob and
   `create` the Ollama model models.embedder with num_ctx 2048 (the GGUF context length).
2. Generator/judge (and any ids in CFPB_EXTRA_MODELS): `pull` from the Ollama library.
Idempotent: models already listed by Ollama are skipped. The GGUF is cached in CFPB_MODEL_CACHE.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, "/app")
from cfpb_hyde.config import load  # noqa: E402

cfg = load()
OLLAMA = os.environ.get("OLLAMA_URL", "http://ollama:11434")
CACHE = Path(os.environ.get("CFPB_MODEL_CACHE", "/state/models"))


def log(msg):
    print(f"[models] {msg}", flush=True)


def have() -> set[str]:
    names = {m["name"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=30).json().get("models", [])}
    return names | {n.removesuffix(":latest") for n in names}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch_gguf(url: str, digest: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / Path(url).name
    if dest.exists() and sha256(dest) == digest:
        return dest
    log(f"downloading {url}")
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r, open(tmp, "wb") as f:
        r.raise_for_status()
        for b in r.iter_content(1 << 22):
            f.write(b)
    got = sha256(tmp)
    if got != digest:
        tmp.unlink()
        raise SystemExit(f"embedder GGUF sha256 mismatch: got {got}, expected {digest}")
    tmp.replace(dest)
    log(f"sha256 ok ({digest[:12]}...)")
    return dest


def create_embedder(name: str):
    D = cfg.deploy
    digest = D.embedder_gguf_sha256
    gguf = fetch_gguf(D.embedder_gguf_url, digest)
    if requests.head(f"{OLLAMA}/api/blobs/sha256:{digest}", timeout=30).status_code != 200:
        with open(gguf, "rb") as f:
            requests.post(f"{OLLAMA}/api/blobs/sha256:{digest}", data=f, timeout=600).raise_for_status()
    r = requests.post(f"{OLLAMA}/api/create", timeout=600, json={
        "model": name, "files": {gguf.name: f"sha256:{digest}"}, "parameters": {"num_ctx": 2048},
        "stream": False})
    r.raise_for_status()
    log(f"created {name} from {gguf.name}: {r.json().get('status')}")


def pull(name: str):
    log(f"pulling {name}")
    last = 0.0
    with requests.post(f"{OLLAMA}/api/pull", json={"model": name}, stream=True, timeout=None) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            ev = json.loads(line)
            if "error" in ev:
                raise SystemExit(f"pull {name}: {ev['error']}")
            if ev.get("total") and time.time() - last > 5:
                last = time.time()
                log(f"{name}: {ev.get('status')} {ev.get('completed', 0) / 2**20:,.0f}/{ev['total'] / 2**20:,.0f} MiB")
    log(f"{name} ready")


def main():
    M = cfg.models
    present = have()
    if M.embedder in present:
        log(f"{M.embedder} present")
    elif cfg.deploy.get("embedder_gguf_url"):
        create_embedder(M.embedder)
    else:
        pull(M.embedder)
    extra = [m for m in os.environ.get("CFPB_EXTRA_MODELS", "").split(",") if m]
    for name in dict.fromkeys([M.generator, M.judge, *extra]):
        if name in present:
            log(f"{name} present")
        else:
            pull(name)
    log("all models ready")


if __name__ == "__main__":
    main()
