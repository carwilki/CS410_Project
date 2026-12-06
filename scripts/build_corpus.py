"""Phase 1a: CFPB zips -> metadata/narrative parquet (side store) + Pyserini JsonCollection.

Also records each narrative's nomic token count (with document prefix) for truncation logging.
Reads every data/*.zip holding one CSV with the CCDB_Export_* header. The single-file
complaints.csv.zip from files.consumerfinance.gov is refused: checked 2026-12-06, its header has no
"Consumer complaint narrative" column (DECISIONS DP4).

    python -m scripts.build_corpus [--sample N] [--seed S]   # --sample: keep N narratives (seeded)
"""
import argparse
import json
import zipfile

import numpy as np
import pandas as pd

from cfpb_hyde.config import load, path

cfg = load()
RENAME = {
    "Complaint ID": "id", "Date received": "date", "Product": "product", "Sub-product": "sub_product",
    "Issue": "issue", "Sub-issue": "sub_issue", "Company": "company",
    "Company response to consumer": "company_response", "Company public response": "public_response",
    "State": "state", "Tags": "tags", "Submitted via": "submitted_via", "Timely response?": "timely",
    "Consumer complaint narrative": "narrative",
}
CSV_CHUNK = 500_000  # rows per read; bounds memory on large single-file exports


def read_zip(zp) -> pd.DataFrame:
    """Narrative rows of one export zip (first member), read in chunks."""
    with zipfile.ZipFile(zp) as z, z.open(z.namelist()[0]) as f:
        header = pd.read_csv(f, nrows=0).columns
    missing = [c for c in RENAME if c not in header]
    if missing:
        raise SystemExit(f"{zp.name}: missing columns {missing}. Narratives are needed; use the "
                         "CCDB_Export_*.zip downloads (complaints.csv.zip has no narrative column).")
    parts = []
    with zipfile.ZipFile(zp) as z, z.open(z.namelist()[0]) as f:
        for df in pd.read_csv(f, dtype=str, keep_default_na=False, usecols=list(RENAME), chunksize=CSV_CHUNK):
            parts.append(df[df["Consumer complaint narrative"].str.strip().ne("")].rename(columns=RENAME))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(RENAME.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="keep N narratives, drawn uniformly with --seed")
    ap.add_argument("--seed", type=int, default=410)
    a = ap.parse_args()

    frames = []
    for zp in sorted(path(cfg.paths.data_dir).glob("*.zip")):
        df = read_zip(zp)
        frames.append(df)
        print(zp.name, len(df), flush=True)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("id", keep="last")
    if a.sample and a.sample < len(df):
        df = df.sample(n=a.sample, random_state=a.seed)
    df = df.sort_values("id", key=lambda s: s.astype("int64"), kind="stable").reset_index(drop=True)
    assert df["id"].is_unique

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(cfg.embedding.tokenizer_repo, "tokenizer.json"))
    tok.no_truncation()
    prefix = cfg.embedding.document_prefix
    lens = np.empty(len(df), dtype=np.int32)
    B = 20_000
    for i in range(0, len(df), B):
        enc = tok.encode_batch([prefix + t for t in df["narrative"].iloc[i:i + B]])
        lens[i:i + B] = [len(e.ids) for e in enc]
    df["n_tokens"] = lens

    out = path(cfg.paths.corpus_parquet)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    jc = path(cfg.paths.json_collection)
    jc.mkdir(parents=True, exist_ok=True)
    for old in jc.glob("docs*.jsonl"):  # a smaller (sampled) rebuild must not leave stale shards
        old.unlink()
    SHARD = 500_000
    for s, i in enumerate(range(0, len(df), SHARD)):
        with open(jc / f"docs{s:02d}.jsonl", "w") as f:
            for did, txt in zip(df["id"].iloc[i:i + SHARD], df["narrative"].iloc[i:i + SHARD]):
                f.write(json.dumps({"id": did, "contents": txt}) + "\n")

    ctx = cfg.embedding.context_tokens
    pct = {p: int(np.percentile(lens, p)) for p in (50, 75, 90, 95, 99)}
    print(json.dumps({"N": len(df), "sample": a.sample, "token_percentiles": pct, "max": int(lens.max()),
                      "over_ctx": int((lens > ctx).sum()), "over_ctx_share": float((lens > ctx).mean()),
                      "over_512": float((lens > 512).mean())}, indent=1))


if __name__ == "__main__":
    main()
