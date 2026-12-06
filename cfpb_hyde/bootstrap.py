"""Bootstrap a fresh clone: data/*.zip + code -> corpus, BM25 index, embeddings, Faiss index.

    uv run python main.py bootstrap             # build whatever is missing (resumable)
    uv run python main.py bootstrap --check     # report only
    uv run python main.py bootstrap --fetch     # download + verify the prebuilt sample indexes (deploy.asset_url)
    uv run python main.py bootstrap --sample N  # build from data/ but index only N sampled narratives

Each step records a marker in artifacts/bootstrap_state.json only after its outputs are verified.
Markers are chained: the corpus marker stores a fingerprint of data/*.zip and a hash of the corpus
ids, and every later step stores the corpus hash it was built from. Changing the data therefore
invalidates everything downstream. A corpus installed by --fetch is marked `source: asset` and chains
on the asset's sha256 instead of data/ (there is no data/ in Docker); its embed step has no chunks. Outputs that already exist but have no marker (for example a
build that predates this module) are verified and adopted instead of rebuilt.
Progress lines start with "[k/N]"; the TUI's :bootstrap command shows them in its status bar.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from cfpb_hyde import provider
from cfpb_hyde.config import ROOT, load, path

cfg = load()
STATE = path("artifacts/bootstrap_state.json")
SAMPLE_MANIFEST = path("sample_manifest.json")  # shipped at the root of the prebuilt-index asset
STEPS = ["corpus", "bm25", "embed", "faiss"]
TOTAL = len(STEPS) + 1  # + preflight
FETCH_TOTAL = 5  # preflight, download, extract, verify, install
JAVA_MAJOR = 21  # Pyserini 2.4.0 (DECISIONS P0)


class BootstrapError(RuntimeError):
    pass


def say(k: int, msg: str, total: int | None = None):
    print(f"[{k}/{total or TOTAL}] {msg}", flush=True)


# --- state ---
def read_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def write_state(state: dict):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=1))


def data_fingerprint() -> list:
    return [[z.name, z.stat().st_size] for z in sorted(path(cfg.paths.data_dir).glob("*.zip"))]


def step_status(state: dict | None = None, sample: int | None = None) -> dict[str, bool]:
    """Which steps have a valid marker (cheap: reads the state file and lists data/).
    Corpus from data/: valid while data/*.zip is unchanged (with `sample`: and built with that sample size).
    Corpus from a fetched asset (`source: asset`): valid while its parquet exists, independent of data/."""
    s = state if state is not None else read_state()
    c = s.get("corpus")
    if c and c.get("source") == "asset":
        ok = {"corpus": path(cfg.paths.corpus_parquet).exists()}
    else:
        ok = {"corpus": bool(c) and c.get("data") == data_fingerprint()
              and (sample is None or c.get("sample") == sample)}
    sha = c.get("corpus_sha") if c else None
    for step in STEPS[1:]:
        ok[step] = ok["corpus"] and s.get(step, {}).get("corpus_sha") == sha
    return ok


def missing_steps() -> list[str]:
    return [k for k, v in step_status().items() if not v]


def mark(state: dict, step: str, **info):
    state[step] = {**info, "ts": datetime.now(timezone.utc).isoformat()}
    if step != "corpus":
        state[step]["corpus_sha"] = state["corpus"]["corpus_sha"]
    write_state(state)


# --- helpers ---
def run(k: int, label: str, cmd: list[str], progress=None):
    """Run a build command, streaming its output; `progress(line)` may turn a line into a status message."""
    say(k, label)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    last = ""
    for line in p.stdout:
        line = line.rstrip()
        last = line or last
        msg = progress(line) if progress else None
        say(k, msg) if msg else print("    " + line, flush=True)
    if p.wait():
        raise BootstrapError(f"{label.split(':')[0]} step failed (exit {p.returncode}): {last}")


def corpus_ids() -> list[str]:
    import pyarrow.parquet as pq
    return pq.read_table(path(cfg.paths.corpus_parquet), columns=["id"]).column("id").to_pylist()


def count_lines(files) -> int:
    n = 0
    for f in files:
        with open(f, "rb") as fh:
            while b := fh.read(1 << 26):
                n += b.count(b"\n")
    return n


def lms_loaded() -> set[str] | None:
    """Identifiers of models loaded in LM Studio, or None if not LM Studio / the `lms` CLI is unavailable."""
    if cfg.provider.name != "lmstudio" or not shutil.which("lms"):
        return None
    out = subprocess.run(["lms", "ps", "--json"], capture_output=True, text=True)
    return {m["identifier"] for m in json.loads(out.stdout)} if out.returncode == 0 else None


def java_major() -> int | None:
    try:
        v = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
    except FileNotFoundError:
        return None
    found = re.search(r'version "(\d+)', v)
    if found:
        print(f"    java: {v.splitlines()[0]}", flush=True)
    return int(found.group(1)) if found else None


# --- steps ---
def preflight(k: int, need_build: bool) -> list[str]:
    """Check data, Java, provider and models. Returns warnings; raises BootstrapError on blockers."""
    say(k, f"Preflight: data, Java, provider ({cfg.provider.name} at {cfg.provider.base_url}), models")
    errors, warnings = [], []
    zips = data_fingerprint()
    if not zips and need_build:
        errors.append(f"no CFPB zip files in {path(cfg.paths.data_dir)} (expected CCDB_Export_*.zip with the "
                      "narrative column); or run `main.py bootstrap --fetch` for the prebuilt sample indexes")
    print(f"    data: {len(zips)} zip files", flush=True)
    major = java_major()
    if major is None:
        errors.append(f"Java not found; install JDK {JAVA_MAJOR} (Pyserini requirement)")
    elif major < JAVA_MAJOR:
        errors.append(f"Java {major} found; Pyserini needs JDK {JAVA_MAJOR}+")
    try:
        ids = provider.list_models()
    except Exception as e:
        raise BootstrapError("; ".join(errors + [f"provider {cfg.provider.name!r} not reachable at "
                                                 f"{cfg.provider.base_url} ({e}). Start the server or fix "
                                                 "provider.base_url in config.yaml."]))
    M = cfg.models
    for role, mid in (("embedder", M.embedder), ("generator", M.generator), ("judge", M.judge)):
        if mid not in ids:
            msg = (f"model {mid!r} ({role}) is not listed by the provider at {cfg.provider.base_url}/models; "
                   "download/serve it or change models.{role} in config.yaml").replace("{role}", role)
            (errors if role == "embedder" and need_build else warnings).append(msg)
        else:
            print(f"    {role}: {mid} available", flush=True)
    mismatch = index_embedder_mismatch()
    if mismatch:
        warnings.append(mismatch)
    if errors:
        raise BootstrapError("; ".join(errors))
    return warnings


def same_embedder(built: str, configured: str) -> bool:
    """Equal ids, or ids grouped under models.embedder_aliases (same weights; DECISIONS DP1)."""
    aliases = cfg.models.get("embedder_aliases") or {}
    group = {built, *(aliases.get(built) or [])} | {k for k, v in aliases.items() if built in (v or [])}
    return configured in group


def index_embedder_mismatch() -> str | None:
    """Warn if the configured embedder is not the one the existing embeddings were built with. The record
    is the embedding manifest (native build) or the asset's sample_manifest.json (--fetch)."""
    asset = read_state().get("corpus", {}).get("source") == "asset"
    f = SAMPLE_MANIFEST if asset else path(cfg.paths.embed_work) / "manifest.json"
    if not f.exists():
        return None
    built = json.loads(f.read_text()).get("embedder")
    if not same_embedder(built, cfg.models.embedder):
        return (f"index was embedded with {built!r} but models.embedder is {cfg.models.embedder!r}: query "
                f"vectors only match the index if this is the same model with the same weights. Otherwise "
                f"delete {cfg.paths.embed_work} and {cfg.paths.faiss_index} and rerun bootstrap.")
    return None


def build_corpus(k: int, state: dict, sample: int | None = None):
    n_zip = len(data_fingerprint())
    seen = [0]

    def prog(line):
        if line.split(" ")[0].endswith(".zip"):
            seen[0] += 1
            return f"Corpus: read {line.split()[0]} ({seen[0]}/{n_zip} zips)"
        return None

    if not (legacy_corpus(state) and adopt_corpus(k, state, sample)):
        extra = ["--sample", str(sample), "--seed", str(cfg.deploy.sample_seed)] if sample else []
        run(k, "Corpus: reading zips, tokenizing narratives, writing parquet + JsonCollection"
               + (f" ({sample:,} sampled)" if sample else ""),
            [sys.executable, "-m", "scripts.build_corpus", *extra], prog)
        if not adopt_corpus(k, state, sample):
            raise BootstrapError("corpus outputs failed verification after build")


def legacy_corpus(state: dict) -> bool:
    """Existing corpus outputs may be adopted only when no marker exists (pre-bootstrap build) and they are
    newer than every data zip. A marker with a different data fingerprint means the data changed: rebuild."""
    pq_path = path(cfg.paths.corpus_parquet)
    zips = list(path(cfg.paths.data_dir).glob("*.zip"))
    return ("corpus" not in state and pq_path.exists() and bool(zips)
            and pq_path.stat().st_mtime > max(z.stat().st_mtime for z in zips))


def adoptable(state: dict, step: str) -> bool:
    """Outputs of `step` may be reused only if they predate markers or were built from the current corpus."""
    return step not in state or state[step].get("corpus_sha") == state["corpus"]["corpus_sha"]


def adopt_corpus(k: int, state: dict, sample: int | None = None) -> bool:
    pq_path, jc = path(cfg.paths.corpus_parquet), path(cfg.paths.json_collection)
    files = sorted(jc.glob("docs*.jsonl")) if jc.exists() else []
    if not pq_path.exists() or not files:
        return False
    say(k, "Corpus: verifying parquet vs JsonCollection")
    ids = corpus_ids()
    n_json = count_lines(files)
    if n_json != len(ids) or len(set(ids)) != len(ids):
        print(f"    mismatch: parquet {len(ids)} rows, JsonCollection {n_json} lines", flush=True)
        return False
    if sample and len(ids) != sample:
        print(f"    corpus has {len(ids):,} narratives, --sample asks for {sample:,}: rebuilding", flush=True)
        return False
    sha = hashlib.sha1("\n".join(ids).encode()).hexdigest()
    mark(state, "corpus", n_docs=len(ids), corpus_sha=sha, data=data_fingerprint(), sample=sample)
    say(k, f"Corpus: {len(ids):,} narratives verified")
    return True


def bm25_docs(idx: Path | None = None) -> int | None:
    idx = idx or path(cfg.paths.bm25_index)
    if not idx.exists() or not any(idx.glob("segments_*")):
        return None
    from pyserini.search.lucene import LuceneSearcher
    return LuceneSearcher(str(idx)).num_docs


def build_bm25(k: int, state: dict):
    n = state["corpus"]["n_docs"]
    if not adoptable(state, "bm25") or bm25_docs() != n:
        idx = path(cfg.paths.bm25_index)
        if idx.exists():
            shutil.rmtree(idx)  # partial or stale index: Lucene would append to it
        run(k, f"BM25: indexing {n:,} narratives with Lucene ({os.cpu_count()} threads)",
            [sys.executable, "-m", "pyserini.index.lucene", "--collection", "JsonCollection",
             "--input", str(path(cfg.paths.json_collection)), "--index", str(idx),
             "--generator", "DefaultLuceneDocumentGenerator", "--threads", str(os.cpu_count())])
        got = bm25_docs()
        if got != n:
            raise BootstrapError(f"BM25 index has {got} docs, expected {n:,}")
    mark(state, "bm25", n_docs=n)
    say(k, f"BM25: {n:,} documents verified")


def embed_instances(k: int) -> list[str]:
    """Extra identical embedder instances from config (throughput, DECISIONS I1-I3). LM Studio: load missing
    ones with `lms`. Other providers: keep only ids the server lists at /models."""
    E, base = cfg.embedding, cfg.models.embedder
    loaded = lms_loaded()
    if loaded is None:
        served = provider.list_models()
        use = [i for i in E.index_instances if i == base or i in served] or [base]
        print(f"    embedding with {len(use)} instance(s): {', '.join(use)}", flush=True)
        return use
    use = []
    for ident in E.index_instances:
        if ident == base or ident in loaded:
            use.append(ident)
            continue
        say(k, f"Embeddings: loading embedder instance {ident} with lms")
        r = subprocess.run(["lms", "load", base, "--identifier", ident, "-c", str(E.context_tokens),
                            "--gpu", "max", "-y"], capture_output=True, text=True)
        if r.returncode == 0:
            use.append(ident)
        else:
            print(f"    could not load {ident}: {(r.stderr or r.stdout).strip()[:300]}", flush=True)
    return use or [base]


def embed_progress(line: str) -> str | None:
    m = re.search(r"chunk (\d+)/(\d+) done \| new docs (\d+) \| ([\d.]+) docs/s \| eta (-?[\d.]+|nan) h", line)
    if m:
        c, n, _, rate, eta = m.groups()
        return f"Embeddings: chunk {c}/{n} ({100 * int(c) / int(n):.0f}%), {float(rate):.0f} docs/s, eta {eta} h"
    return None


def build_embed(k: int, state: dict):
    n_chunks = embed_chunks(state)
    work = path(cfg.paths.embed_work)
    # refuse chunks embedded from a different corpus/embedder before counting them as done
    run(k, "Embeddings: checking existing chunks belong to this corpus",
        [sys.executable, "-m", "scripts.embed_corpus", "--check-manifest"])
    done = len(list(work.glob("chunk_[0-9][0-9][0-9][0-9][0-9].npy"))) if work.exists() else 0
    if done < n_chunks:
        inst = embed_instances(k)
        run(k, f"Embeddings: {done}/{n_chunks} chunks already done; embedding the rest with {len(inst)} "
               f"instance(s), resumable (stop any time, rerun to continue)",
            [sys.executable, "-m", "scripts.embed_corpus", "--workers", str(len(inst)),
             "--instances", ",".join(inst)], embed_progress)
    missing = [c for c in range(n_chunks) if not (work / f"chunk_{c:05d}.npy").exists()]
    if missing:
        raise BootstrapError(f"{len(missing)} embedding chunks missing (first: {missing[0]}); rerun to resume")
    mark(state, "embed", n_chunks=n_chunks)
    say(k, f"Embeddings: {n_chunks} chunks complete")


def embed_chunks(state: dict) -> int:
    chunk = 64 * cfg.embedding.batch_size  # must match scripts/embed_corpus.py CHUNK
    return (state["corpus"]["n_docs"] + chunk - 1) // chunk


def failed_ids() -> int:
    f = path(cfg.paths.embed_work) / "failures.jsonl"
    return len({json.loads(line)["id"] for line in f.read_text().splitlines()}) if f.exists() else 0


def faiss_ok(expected: int) -> bool:
    out = path(cfg.paths.faiss_index)
    idx, docid = out / "index", out / "docid"
    if not idx.exists() or not docid.exists():
        return False
    n = count_lines([docid])
    # IndexFlatIP file = small header + n * dim float32 (observed: 45-byte header on the full build)
    body = n * cfg.embedding.dim * 4
    return n == expected and 0 <= idx.stat().st_size - body < 4096


def build_faiss(k: int, state: dict):
    expected = state["corpus"]["n_docs"] - failed_ids()
    if not adoptable(state, "faiss") or not faiss_ok(expected):
        run(k, f"Faiss: assembling IndexFlatIP from chunks ({expected:,} vectors, ~"
               f"{expected * cfg.embedding.dim * 4 / 2**30:.1f} GiB)",
            [sys.executable, "-m", "scripts.embed_corpus", "--assemble"])
        if not faiss_ok(expected):
            raise BootstrapError("Faiss index failed verification after assembly")
    mark(state, "faiss", n_vectors=expected)
    say(k, f"Faiss: {expected:,} vectors verified")


# --- fetch mode: prebuilt sample indexes (docs/DEPLOY.md) ---
ASSET_TOP = {"artifacts", "indexes", "sample_manifest.json"}


def _local_path(url: str) -> Path | None:
    """file:// URL or plain path -> Path; http(s) -> None."""
    u = urllib.parse.urlparse(url)
    if u.scheme == "file":
        return Path(urllib.parse.unquote(u.path))
    return Path(url) if u.scheme == "" else None


def read_text_url(url: str) -> str:
    p = _local_path(url)
    if p is not None:
        return p.read_text()
    import requests
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.text


def download(k: int, url: str, dest: Path) -> str:
    """Copy/download `url` to `dest` with progress lines; returns the sha256 of the bytes written."""
    h, done, last = hashlib.sha256(), 0, 0.0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    p = _local_path(url)
    if p is not None:
        total, chunks = p.stat().st_size, open(p, "rb")
        it = iter(lambda: chunks.read(1 << 22), b"")
    else:
        import requests
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        total, chunks = int(resp.headers.get("content-length") or 0), resp
        it = resp.iter_content(1 << 22)
    try:
        with open(tmp, "wb") as out:
            for b in it:
                out.write(b)
                h.update(b)
                done += len(b)
                if time.time() - last > 2 or (total and done == total):
                    last = time.time()
                    pct = f" ({100 * done / total:.0f}%)" if total else ""
                    say(k, f"Download: {done / 2**20:,.0f} / {total / 2**20:,.0f} MiB{pct}", FETCH_TOTAL)
    finally:
        chunks.close()
    tmp.replace(dest)
    return h.hexdigest()


def safe_members(tf: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """Reject anything but plain files/dirs under the expected top-level names (no absolute paths, '..',
    links or devices). tarfile's 'data' filter is applied on extraction as a second guard."""
    members = tf.getmembers()
    for m in members:
        parts = Path(m.name).parts
        if (m.name.startswith(("/", "\\")) or Path(m.name).is_absolute() or ".." in parts or not parts
                or parts[0] not in ASSET_TOP):
            raise BootstrapError(f"unsafe or unexpected path in asset archive: {m.name!r}")
        if not (m.isfile() or m.isdir()):
            raise BootstrapError(f"asset archive member is not a regular file or directory: {m.name!r}")
    return members


def faiss_ntotal(idx_file: Path) -> int:
    import faiss
    try:
        return faiss.read_index(str(idx_file), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY).ntotal
    except RuntimeError:
        return faiss.read_index(str(idx_file)).ntotal


def verify_asset(root: Path) -> dict:
    """Check an extracted asset: parquet rows == manifest n_docs == Faiss ntotal == docid lines == Lucene
    num_docs, and the parquet id hash == manifest ids_sha1. Returns the manifest plus the computed id hash."""
    import pyarrow.parquet as pq
    P = cfg.paths
    mf = root / "sample_manifest.json"
    for f in (mf, root / P.corpus_parquet, root / P.faiss_index / "index", root / P.faiss_index / "docid"):
        if not f.exists():
            raise BootstrapError(f"asset is missing {f.relative_to(root)}")
    man = json.loads(mf.read_text())
    ids = pq.read_table(root / P.corpus_parquet, columns=["id"]).column("id").to_pylist()
    sha = hashlib.sha1("\n".join(ids).encode()).hexdigest()
    counts = {"manifest n_docs": man.get("n_docs"), "parquet rows": len(ids),
              "faiss ntotal": faiss_ntotal(root / P.faiss_index / "index"),
              "faiss docid lines": count_lines([root / P.faiss_index / "docid"]),
              "lucene num_docs": bm25_docs(root / P.bm25_index)}
    print("    " + ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in counts.items()),
          flush=True)
    if len(set(counts.values())) != 1:
        raise BootstrapError(f"asset counts disagree: {counts}")
    if man.get("ids_sha1") and man["ids_sha1"] != sha:
        raise BootstrapError(f"asset parquet id hash {sha} != manifest ids_sha1 {man['ids_sha1']}")
    if man.get("dim") and man["dim"] != cfg.embedding.dim:
        raise BootstrapError(f"asset dim {man['dim']} != embedding.dim {cfg.embedding.dim}")
    return {**man, "corpus_sha": sha}


def install_asset(staging: Path, root: Path):
    """Move verified asset outputs into place, replacing older ones (each replace is a rename)."""
    P = cfg.paths
    for rel in (P.corpus_parquet, P.bm25_index, P.faiss_index, "sample_manifest.json"):
        src, dst = staging / rel, root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        os.replace(src, dst)


def fetch(url: str | None = None, sha_url: str | None = None, keep_archive: bool = False) -> int:
    """`bootstrap --fetch`: if indexes are missing, download the asset, check its sha256, extract it safely,
    verify counts, install it under the data root and write markers (source: asset)."""
    t0 = time.time()
    D = cfg.get("deploy") or {}
    url, sha_url = url or D.get("asset_url"), sha_url or D.get("asset_sha256_url")
    state = read_state()
    if all(step_status(state).values()):
        say(1, "Indexes already built and verified; nothing to fetch", FETCH_TOTAL)
        print("READY", flush=True)
        return 0
    try:
        say(1, f"Preflight: Java (Lucene check), asset {url}", FETCH_TOTAL)
        major = java_major()
        if major is None or major < JAVA_MAJOR:
            raise BootstrapError(f"Java {JAVA_MAJOR}+ needed to verify the Lucene index (found {major})")
        if not url or not sha_url:
            raise BootstrapError("deploy.asset_url / asset_sha256_url not set (or CFPB_ASSET_URL)")
        expected = read_text_url(sha_url).split()[0].strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise BootstrapError(f"{sha_url} does not hold a sha256 digest")
        root = path(".")
        work = path("artifacts/fetch")
        archive = work / Path(urllib.parse.urlparse(url).path).name
        got = download(2, url, archive)
        if got != expected:
            archive.unlink(missing_ok=True)
            raise BootstrapError(f"sha256 mismatch for {url}: got {got}, expected {expected}")
        say(2, f"Download: sha256 verified ({got[:12]}...)", FETCH_TOTAL)
        staging = work / "staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        say(3, "Extract: checking member paths, extracting", FETCH_TOTAL)
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(staging, members=safe_members(tf), filter="data")
        say(4, "Verify: parquet rows, manifest, Faiss ntotal, Lucene num_docs", FETCH_TOTAL)
        man = verify_asset(staging)
        say(5, "Install: moving indexes into place, writing bootstrap markers", FETCH_TOTAL)
        install_asset(staging, root)
        shutil.rmtree(staging)
        if not keep_archive:
            archive.unlink(missing_ok=True)
        n = man["n_docs"]
        state = {}
        mark(state, "corpus", n_docs=n, corpus_sha=man["corpus_sha"], source="asset", asset_url=url,
             asset_sha256=got, data=None, sample=None)
        mark(state, "bm25", n_docs=n)
        mark(state, "embed", n_chunks=0, source="asset", embedder=man.get("embedder"))
        mark(state, "faiss", n_vectors=n)
    except (BootstrapError, OSError, tarfile.TarError) as e:
        print(f"ERROR: {e}", flush=True)
        return 1
    mismatch = index_embedder_mismatch()
    if mismatch:
        print(f"    warning: {mismatch}", flush=True)
    print(f"READY: fetched {n:,} narratives in {(time.time() - t0) / 60:.1f} min.", flush=True)
    return 0


BUILDERS = {"corpus": build_corpus, "bm25": build_bm25, "embed": build_embed, "faiss": build_faiss}


def bootstrap(check_only: bool = False, sample: int | None = None) -> int:
    t0 = time.time()
    state = read_state()
    status = step_status(state, sample)
    todo = [s for s in STEPS if not status[s]]
    try:
        for w in preflight(1, bool(todo)):
            print(f"    warning: {w}", flush=True)
    except BootstrapError as e:
        print(f"ERROR: {e}", flush=True)
        return 1
    print("    steps: " + ", ".join(f"{s} {'done' if status[s] else 'TODO'}" for s in STEPS), flush=True)
    if check_only or not todo:
        print("READY" if not todo else f"NOT READY: {', '.join(todo)}", flush=True)
        return 0 if not todo else 2
    try:
        for i, s in enumerate(STEPS, 2):
            if not step_status(state, sample)[s]:
                BUILDERS[s](i, state, sample) if s == "corpus" else BUILDERS[s](i, state)
    except BootstrapError as e:
        print(f"ERROR: {e}", flush=True)
        return 1
    extra = [x for x in cfg.embedding.index_instances if x != cfg.models.embedder]
    print(f"READY: bootstrap finished in {(time.time() - t0) / 60:.1f} min." +
          (f" Extra embedder instances ({', '.join(extra)}) can be unloaded: lms unload <identifier>"
           if extra and lms_loaded() is not None else ""), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="main.py bootstrap", description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="report status only, build nothing")
    ap.add_argument("--fetch", action="store_true",
                    help="download the prebuilt sample indexes (deploy.asset_url / CFPB_ASSET_URL) if missing")
    ap.add_argument("--asset-url", help="override deploy.asset_url (http(s), file:// or a local path)")
    ap.add_argument("--sample", type=int, metavar="N", help="build from data/ indexing N sampled narratives")
    a = ap.parse_args(argv)
    if a.fetch:
        sys.exit(fetch(a.asset_url, a.asset_url + ".sha256" if a.asset_url else None))
    sys.exit(bootstrap(a.check, a.sample))


if __name__ == "__main__":
    main()
