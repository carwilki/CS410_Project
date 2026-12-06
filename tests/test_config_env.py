"""CFPB_* environment overrides and provider presets (cfpb_hyde/config.py)."""
from pathlib import Path

import yaml

from cfpb_hyde import config

RAW = lambda: yaml.safe_load((config.ROOT / "config.yaml").read_text())  # noqa: E731


def test_no_env_keeps_yaml():
    raw = RAW()
    out = config.apply_env(RAW(), env={})
    assert out["provider"]["base_url"] == raw["provider"]["base_url"]
    assert out["models"]["embedder"] == raw["models"]["embedder"]
    assert out["deploy"]["asset_url"] == raw["deploy"]["asset_url"]


def test_ollama_preset_then_explicit_env_wins():
    out = config.apply_env(RAW(), env={"CFPB_PROVIDER_NAME": "ollama"})
    p = RAW()["provider"]["presets"]["ollama"]
    assert out["provider"]["name"] == "ollama"
    assert out["provider"]["base_url"] == p["base_url"]
    assert out["provider"]["chat_extra"] == {"reasoning_effort": "none"}
    assert out["models"]["embedder"] == p["models"]["embedder"]
    out = config.apply_env(RAW(), env={"CFPB_PROVIDER_NAME": "ollama", "CFPB_PROVIDER_URL": "http://h:1/v1",
                                       "CFPB_GENERATOR": "g", "CFPB_EMBEDDER": "e", "CFPB_JUDGE": "j"})
    assert out["provider"]["base_url"] == "http://h:1/v1"
    assert (out["models"]["generator"], out["models"]["embedder"], out["models"]["judge"]) == ("g", "e", "j")


def test_unknown_provider_name_only_renames():
    raw = RAW()
    out = config.apply_env(RAW(), env={"CFPB_PROVIDER_NAME": "vllm"})
    assert out["provider"]["name"] == "vllm" and out["provider"]["base_url"] == raw["provider"]["base_url"]


def test_asset_url_derives_sha_url_unless_given():
    out = config.apply_env(RAW(), env={"CFPB_ASSET_URL": "file:///a/x.tar.gz"})
    assert out["deploy"]["asset_url"] == "file:///a/x.tar.gz"
    assert out["deploy"]["asset_sha256_url"] == "file:///a/x.tar.gz.sha256"
    out = config.apply_env(RAW(), env={"CFPB_ASSET_URL": "/a/x.tgz", "CFPB_ASSET_SHA256_URL": "/b/s"})
    assert out["deploy"]["asset_sha256_url"] == "/b/s"


def test_data_root_and_load(monkeypatch, tmp_path):
    monkeypatch.delenv("CFPB_DATA_ROOT", raising=False)
    assert config.path("indexes/bm25") == config.ROOT / "indexes/bm25"
    monkeypatch.setenv("CFPB_DATA_ROOT", str(tmp_path))
    assert config.path("indexes/bm25") == tmp_path / "indexes/bm25"
    assert config.path("/abs/x") == Path("/abs/x")
    monkeypatch.setenv("CFPB_JUDGE", "judge-x")
    assert config.load().models.judge == "judge-x"
