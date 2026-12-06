import json, requests, numpy as np
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
tok = Tokenizer.from_file(hf_hub_download("nomic-ai/nomic-embed-text-v1.5", "tokenizer.json"))
short = "search_document: My credit report shows an account I never opened."
long = "search_document: " + " ".join(["The collection agency keeps calling me about a debt I do not owe."] * 250)
out = {}
for name, t in (("short", short), ("long", long)):
    hf = len(tok.encode(t).ids)
    o = requests.post("http://localhost:11435/api/embed", json={"model": "nomic-q4", "input": [t]}).json()
    l = requests.post("http://localhost:1234/v1/embeddings", json={"model": "text-embedding-nomic-embed-text-v1.5", "input": [t]}).json()
    ov = requests.post("http://localhost:11435/v1/embeddings", json={"model": "nomic-q4", "input": [t]})
    ov_j = ov.json()
    cos = None
    if ov.ok:
        a = np.array(ov_j["data"][0]["embedding"]); b = np.array(l["data"][0]["embedding"])
        cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    out[name] = {"hf_tokens_with_cls_sep": hf, "ollama_prompt_eval_count": o.get("prompt_eval_count"),
                 "ollama_api_error": o.get("error"), "lmstudio_usage": l.get("usage"),
                 "ollama_v1_status": ov.status_code, "ollama_v1_usage": ov_j.get("usage"), "cos_v1": cos}
o = requests.post("http://localhost:11435/api/embed", json={"model": "nomic-q4", "input": [long], "truncate": False}).json()
out["long_truncate_false"] = o.get("error") or o.get("prompt_eval_count")
print(json.dumps(out, indent=1))
