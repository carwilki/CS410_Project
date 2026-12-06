"""Load config.yaml (project root) into a nested dict with attribute access.

Environment overrides (used by docker-compose.yml; unset = config.yaml value):
    CFPB_PROVIDER_NAME   provider.name; also applies provider.presets[<name>] (base_url, chat_extra, models)
    CFPB_PROVIDER_URL    provider.base_url
    CFPB_GENERATOR       models.generator
    CFPB_EMBEDDER        models.embedder
    CFPB_JUDGE           models.judge
    CFPB_DATA_ROOT       root directory for every `paths:` entry (default: the project root)
    CFPB_ASSET_URL       deploy.asset_url (deploy.asset_sha256_url becomes <url>.sha256 unless set below)
    CFPB_ASSET_SHA256_URL deploy.asset_sha256_url
Precedence: config.yaml < provider preset < explicit env var.
"""
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]

ENV = {  # env var -> (section, key)
    "CFPB_PROVIDER_URL": ("provider", "base_url"),
    "CFPB_GENERATOR": ("models", "generator"),
    "CFPB_EMBEDDER": ("models", "embedder"),
    "CFPB_JUDGE": ("models", "judge"),
    "CFPB_ASSET_URL": ("deploy", "asset_url"),
    "CFPB_ASSET_SHA256_URL": ("deploy", "asset_sha256_url"),
}


class Cfg(dict):
    def __getattr__(self, k) -> Any:
        v = self[k]
        return Cfg(v) if isinstance(v, dict) else v


def apply_env(raw: dict, env=os.environ) -> dict:
    """Apply provider preset and CFPB_* overrides to a parsed config.yaml dict (in place)."""
    prov = raw.setdefault("provider", {})
    name = env.get("CFPB_PROVIDER_NAME")
    if name:
        prov["name"] = name
    preset = (prov.get("presets") or {}).get(prov.get("name")) or {}
    for k in ("base_url", "chat_extra"):
        if k in preset:
            prov[k] = preset[k]
    raw.setdefault("models", {}).update(preset.get("models") or {})
    for var, (sec, key) in ENV.items():
        if env.get(var):
            raw.setdefault(sec, {})[key] = env[var]
    if env.get("CFPB_ASSET_URL") and not env.get("CFPB_ASSET_SHA256_URL"):
        raw["deploy"]["asset_sha256_url"] = env["CFPB_ASSET_URL"] + ".sha256"
    return raw


def data_root() -> Path:
    return Path(os.environ.get("CFPB_DATA_ROOT") or ROOT)


def load(path: Path = ROOT / "config.yaml") -> Cfg:
    return Cfg(apply_env(yaml.safe_load(path.read_text())))


def path(rel: str) -> Path:
    """A `paths:` entry (or other data file) resolved under CFPB_DATA_ROOT; absolute paths pass through."""
    return data_root() / rel
