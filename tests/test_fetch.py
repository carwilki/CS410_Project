"""bootstrap --fetch on a tiny fake asset: sha check, path-traversal rejection, verification, markers."""
import hashlib
import io
import json
import tarfile

import faiss
import numpy as np
import pandas as pd
import pytest

from cfpb_hyde import bootstrap

IDS = ["101", "102", "103"]
DIM = bootstrap.cfg.embedding.dim


def make_asset(tmp_path, extra=None, n_vec=3, embedder="text-embedding-nomic-embed-text-v1.5"):
    """Write a .tar.gz with the release layout and its .sha256; returns the archive path."""
    src = tmp_path / "src"
    (src / "artifacts").mkdir(parents=True)
    (src / "indexes/bm25").mkdir(parents=True)
    (src / "indexes/faiss_nomic768").mkdir(parents=True)
    pd.DataFrame({"id": IDS, "narrative": ["a", "b", "c"]}).to_parquet(src / "artifacts/corpus.parquet")
    (src / "indexes/bm25/segments_1").write_text("x")
    idx = faiss.IndexFlatIP(DIM)
    idx.add(np.eye(n_vec, DIM, dtype=np.float32))
    faiss.write_index(idx, str(src / "indexes/faiss_nomic768/index"))
    (src / "indexes/faiss_nomic768/docid").write_text("\n".join(IDS[:n_vec]) + "\n")
    man = {"n_docs": 3, "ids_sha1": hashlib.sha1("\n".join(IDS).encode()).hexdigest(), "embedder": embedder,
           "document_prefix": "search_document: ", "dim": DIM, "seed": 410}
    (src / "sample_manifest.json").write_text(json.dumps(man))
    arc = tmp_path / "asset.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        for top in ("artifacts", "indexes", "sample_manifest.json"):
            tf.add(src / top, arcname=top)
        for name, data in (extra or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    sha = hashlib.sha256(arc.read_bytes()).hexdigest()
    (tmp_path / "asset.tar.gz.sha256").write_text(f"{sha}  asset.tar.gz\n")
    return arc


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "data_root"
    r.mkdir()
    monkeypatch.setenv("CFPB_DATA_ROOT", str(r))
    monkeypatch.setattr(bootstrap, "STATE", r / "artifacts/bootstrap_state.json")
    monkeypatch.setattr(bootstrap, "SAMPLE_MANIFEST", r / "sample_manifest.json")
    monkeypatch.setattr(bootstrap, "java_major", lambda: 21)
    # Lucene check stubbed (needs a JVM): count = 3 when the index dir has a segments file
    monkeypatch.setattr(bootstrap, "bm25_docs",
                        lambda idx=None: 3 if idx is not None and any(idx.glob("segments_*")) else None)
    return r


def test_fetch_installs_and_writes_markers(tmp_path, root):
    arc = make_asset(tmp_path)
    assert bootstrap.fetch(str(arc), f"file://{arc}.sha256") == 0
    assert (root / "indexes/faiss_nomic768/index").exists() and (root / "sample_manifest.json").exists()
    assert not (root / "artifacts/fetch/asset.tar.gz").exists()  # archive removed after install
    st = bootstrap.read_state()
    assert st["corpus"]["source"] == "asset" and st["corpus"]["n_docs"] == 3
    assert st["faiss"]["n_vectors"] == 3
    assert bootstrap.missing_steps() == []
    assert bootstrap.index_embedder_mismatch() is None
    # a second --fetch is a no-op
    assert bootstrap.fetch(str(tmp_path / "does-not-exist.tar.gz"), "/nope") == 0


def test_sha_mismatch_rejected(tmp_path, root):
    arc = make_asset(tmp_path)
    (tmp_path / "asset.tar.gz.sha256").write_text("0" * 64 + "  asset.tar.gz\n")
    assert bootstrap.fetch(str(arc), str(tmp_path / "asset.tar.gz.sha256")) == 1
    assert not bootstrap.STATE.exists() and not (root / "indexes").exists()


@pytest.mark.parametrize("bad", ["../evil.txt", "indexes/../../evil.txt", "/etc/evil", "other/x.txt"])
def test_path_traversal_rejected(tmp_path, root, bad):
    arc = make_asset(tmp_path, extra={bad: b"pwned"})
    assert bootstrap.fetch(str(arc), str(arc) + ".sha256") == 1
    assert not (tmp_path / "evil.txt").exists() and not (root.parent / "evil.txt").exists()
    assert not bootstrap.STATE.exists()


def test_symlink_rejected(tmp_path):
    arc = tmp_path / "l.tar"
    with tarfile.open(arc, "w") as tf:
        info = tarfile.TarInfo("indexes/link")
        info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tf.addfile(info)
    with tarfile.open(arc) as tf, pytest.raises(bootstrap.BootstrapError):
        bootstrap.safe_members(tf)


def test_count_mismatch_rejected(tmp_path, root):
    arc = make_asset(tmp_path, n_vec=2)
    assert bootstrap.fetch(str(arc), str(arc) + ".sha256") == 1
    assert not bootstrap.STATE.exists()


def test_embedder_alias(tmp_path, root, monkeypatch):
    arc = make_asset(tmp_path)
    assert bootstrap.fetch(str(arc), str(arc) + ".sha256") == 0
    monkeypatch.setitem(bootstrap.cfg["models"], "embedder", "nomic-embed-v1.5-q4")
    assert bootstrap.index_embedder_mismatch() is None   # alias recorded in config (DP1)
    monkeypatch.setitem(bootstrap.cfg["models"], "embedder", "nomic-embed-text")
    assert "nomic-embed-text" in bootstrap.index_embedder_mismatch()  # F16 library model: not accepted
