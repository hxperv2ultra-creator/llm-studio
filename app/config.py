"""Paths and user settings (stored in data/settings.json)."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("LLM_APP_MODELS_DIR", ROOT / "models")).resolve()
DATA_DIR = ROOT / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"
RECOMMENDED_FILE = ROOT / "recommended_models.json"
HUGE_FILE = ROOT / "huge_models.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
EXTERNAL_MODELS_FILE = DATA_DIR / "external_models.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

GB = 1024 ** 3
MB = 1024 ** 2

_DEFAULTS = {
    "hf_token": "",
    "github_token": "",
}
_lock = threading.Lock()


def load_settings() -> dict:
    with _lock:
        data = dict(_DEFAULTS)
        if SETTINGS_FILE.exists():
            try:
                data.update(json.loads(SETTINGS_FILE.read_text("utf-8")))
            except (OSError, ValueError):
                pass
        # environment variables win if set
        if os.environ.get("HF_TOKEN"):
            data["hf_token"] = os.environ["HF_TOKEN"]
        if os.environ.get("GITHUB_TOKEN"):
            data["github_token"] = os.environ["GITHUB_TOKEN"]
        return data


def save_settings(updates: dict) -> dict:
    with _lock:
        data = dict(_DEFAULTS)
        if SETTINGS_FILE.exists():
            try:
                data.update(json.loads(SETTINGS_FILE.read_text("utf-8")))
            except (OSError, ValueError):
                pass
        for k in _DEFAULTS:
            if k in updates and isinstance(updates[k], str):
                data[k] = updates[k].strip()
        SETTINGS_FILE.write_text(json.dumps(data, indent=2), "utf-8")
    return load_settings()


def load_external_models() -> list[str]:
    if EXTERNAL_MODELS_FILE.exists():
        try:
            items = json.loads(EXTERNAL_MODELS_FILE.read_text("utf-8"))
            return [p for p in items if isinstance(p, str)]
        except (OSError, ValueError):
            return []
    return []


def save_external_models(paths: list[str]) -> None:
    EXTERNAL_MODELS_FILE.write_text(json.dumps(sorted(set(paths)), indent=2), "utf-8")
