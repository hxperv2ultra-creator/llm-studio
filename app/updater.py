"""Auto-updater: checks the app's GitHub repository for a newer version and,
after the user confirms, replaces the app's code files.

Never touched: models/, data/ (settings, permissions, linked models), .venv/.
Before updating, the current code is backed up to data/backups/<version>-<time>/
so "Roll back" can restore it. Edited model lists (recommended_models.json,
huge_models.json) are kept; the new version is saved next to them as .new.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

from .config import DATA_DIR, ROOT
from .net import HttpError, get_json, open_url
from .version import VERSION

UPDATE_CONFIG = ROOT / "update.json"
STATE_FILE = DATA_DIR / "update_state.json"
BACKUP_DIR = DATA_DIR / "backups"

# Paths (relative to ROOT) that belong to the app's code and may be replaced by an update
CODE_ITEMS = ["app", "run.py", "requirements.txt", "start.sh", "start.bat", "README.md", "update.json", ".gitignore",
              "models/README.txt"]
USER_EDITABLE = ["recommended_models.json", "huge_models.json"]
PROTECTED = {"models", "data", ".venv", ".git"}

_cache: dict = {"t": 0, "result": None}
_lock = threading.Lock()


# ------------------------------------------------------------------ config / state

def config() -> dict:
    cfg = {"repo": "", "branch": "main", "auto_check": True}
    try:
        cfg.update(json.loads(UPDATE_CONFIG.read_text("utf-8")))
    except (OSError, ValueError):
        pass
    st = _state()
    if st.get("repo_override"):
        cfg["repo"] = st["repo_override"]
    if "auto_check" in st:
        cfg["auto_check"] = st["auto_check"]
    return cfg


def _state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def _save_state(**kw):
    st = _state()
    st.update(kw)
    STATE_FILE.write_text(json.dumps(st, indent=2), "utf-8")


def set_options(repo: str | None = None, auto_check: bool | None = None) -> dict:
    if repo is not None:
        repo = repo.strip().removeprefix("https://github.com/").strip("/").removesuffix(".git")
        if repo and not re.match(r"^[\w.-]+/[\w.-]+$", repo):
            raise RuntimeError("Repository must look like 'owner/name'.")
        _save_state(repo_override=repo)
    if auto_check is not None:
        _save_state(auto_check=bool(auto_check))
    _cache["t"] = 0
    return status()


def _vtuple(v: str) -> tuple:
    nums = [int(x) for x in re.findall(r"\d+", v)[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def _sha256(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


# ------------------------------------------------------------------ check

def check(force: bool = False) -> dict:
    """Look for a newer version: latest GitHub release, or (if the repo has no releases) the latest commit."""
    cfg = config()
    if not cfg["repo"]:
        return {"configured": False, "current": VERSION, "available": False,
                "message": "No update repository is set (Settings → Updates)."}
    with _lock:
        if not force and _cache["result"] and time.time() - _cache["t"] < 3600:
            return _cache["result"]
        repo = cfg["repo"]
        res = {"configured": True, "repo": repo, "current": VERSION, "available": False, "checked_at": time.time()}
        try:
            try:
                rel = get_json(f"https://api.github.com/repos/{repo}/releases/latest",
                               headers={"Accept": "application/vnd.github+json"})
            except HttpError as e:
                if e.status != 404:
                    raise
                rel = None
            if rel:
                tag = rel.get("tag_name", "")
                res.update({"mode": "release", "latest": tag.lstrip("v"), "ref": tag,
                            "notes": (rel.get("body") or "").strip()[:4000], "url": rel.get("html_url"),
                            "published": rel.get("published_at")})
                res["available"] = _vtuple(tag) > _vtuple(VERSION)
            else:
                c = get_json(f"https://api.github.com/repos/{repo}/commits/{cfg['branch']}",
                             headers={"Accept": "application/vnd.github+json"})
                sha = c["sha"]
                installed = _state().get("installed_sha")
                if not installed:  # first check after a fresh download: treat the current commit as installed
                    _save_state(installed_sha=sha)
                    installed = sha
                res.update({"mode": "commit", "latest": sha[:7], "ref": sha,
                            "notes": (c.get("commit", {}).get("message") or "")[:4000],
                            "url": c.get("html_url"), "published": c.get("commit", {}).get("committer", {}).get("date")})
                res["available"] = sha != installed
        except HttpError as e:
            if e.status in (401, 403, 404):
                res["error"] = (f"Can't read github.com/{repo}. If the repository is private, add a GitHub token "
                                "with read access in Settings → Access tokens.")
            elif e.status == 0:
                res["error"] = "Can't reach GitHub (offline?)."
            else:
                res["error"] = f"GitHub error {e.status}."
        _cache.update(t=time.time(), result=res)
        return res


# ------------------------------------------------------------------ apply

def _download_zip(repo: str, ref: str) -> bytes:
    url = f"https://api.github.com/repos/{repo}/zipball/{ref}"
    with open_url(url, timeout=120) as r:
        data = r.read(200 * 1024 * 1024 + 1)
    if len(data) > 200 * 1024 * 1024:
        raise RuntimeError("Update archive is unexpectedly large; aborted.")
    return data


def _extract(data: bytes, dest: Path) -> Path:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError("Unsafe path in update archive; aborted.")
        z.extractall(dest)
    roots = [p for p in dest.iterdir() if p.is_dir()]
    root = roots[0] if len(roots) == 1 else dest
    if not (root / "run.py").exists() or not (root / "app" / "main.py").exists():
        raise RuntimeError("The downloaded update doesn't look like this app (run.py / app/main.py missing).")
    return root


def _copy_item(src: Path, dst: Path):
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def apply_update() -> dict:
    """Download, back up, and install the latest version. Returns a summary."""
    info = check(force=True)
    if info.get("error"):
        raise RuntimeError(info["error"])
    if not info.get("available"):
        raise RuntimeError("You already have the latest version.")
    repo, ref = info["repo"], info["ref"]
    tmp = DATA_DIR / "update_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        new_root = _extract(_download_zip(repo, ref), tmp)

        # 1) back up current code
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = BACKUP_DIR / f"{VERSION}-{stamp}"
        backup.mkdir(parents=True)
        for item in CODE_ITEMS + USER_EDITABLE:
            if (ROOT / item).exists():
                _copy_item(ROOT / item, backup / item)

        # 2) install new code (never models/, data/, .venv/)
        old_req = _sha256(ROOT / "requirements.txt")
        for item in CODE_ITEMS:
            if item.split("/")[0] in PROTECTED and item != "models/README.txt":
                continue
            _copy_item(new_root / item, ROOT / item)
        kept = []
        st = _state()
        shipped = st.get("shipped_hashes", {})
        for item in USER_EDITABLE:
            src, dst = new_root / item, ROOT / item
            if not src.exists():
                continue
            cur = _sha256(dst)
            if cur and shipped.get(item) and cur != shipped[item]:
                shutil.copy2(src, dst.with_name(dst.name + ".new"))  # user edited it: keep theirs
                kept.append(item)
            elif cur and not shipped.get(item) and cur != _sha256(src) and dst.exists():
                shutil.copy2(src, dst.with_name(dst.name + ".new"))
                kept.append(item)
            else:
                shutil.copy2(src, dst)
        new_hashes = {i: _sha256(new_root / i) for i in USER_EDITABLE if (new_root / i).exists()}

        # 3) new dependencies? make the start script reinstall them next time
        deps_changed = old_req != _sha256(ROOT / "requirements.txt")
        if deps_changed:
            (ROOT / ".venv" / ".installed").unlink(missing_ok=True)

        _save_state(installed_sha=ref if info["mode"] == "commit" else st.get("installed_sha"),
                    shipped_hashes=new_hashes, last_update={"from": VERSION, "to": info["latest"], "at": stamp,
                                                            "backup": str(backup)})
        # keep only the 3 newest backups
        for old in sorted(BACKUP_DIR.iterdir())[:-3]:
            shutil.rmtree(old, ignore_errors=True)
        _cache["t"] = 0
        return {"ok": True, "from": VERSION, "to": info["latest"], "backup": str(backup), "kept_lists": kept,
                "deps_changed": deps_changed, "restart_needed": True}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def backups() -> list[dict]:
    if not BACKUP_DIR.exists():
        return []
    return [{"name": p.name, "path": str(p)} for p in sorted(BACKUP_DIR.iterdir(), reverse=True) if p.is_dir()]


def rollback(name: str | None = None) -> dict:
    items = backups()
    if not items:
        raise RuntimeError("No backup to roll back to.")
    b = next((x for x in items if x["name"] == name), items[0]) if name else items[0]
    src = Path(b["path"])
    if BACKUP_DIR not in src.parents:
        raise RuntimeError("Invalid backup.")
    for item in CODE_ITEMS + USER_EDITABLE:
        if (src / item).exists():
            _copy_item(src / item, ROOT / item)
    (ROOT / ".venv" / ".installed").unlink(missing_ok=True)
    _cache["t"] = 0
    return {"ok": True, "restored": b["name"], "restart_needed": True}


def restart(port: int):
    """Start a fresh copy of the app on the same port, then exit this one."""
    args = [sys.executable, str(ROOT / "run.py"), "--no-browser", "--port", str(port), "--wait-port"]
    kw = {"cwd": str(ROOT)}
    if os.name == "nt":
        kw["creationflags"] = 0x00000010  # CREATE_NEW_CONSOLE: keep the app running in its own window
    subprocess.Popen(args, **kw)
    threading.Timer(0.8, lambda: os._exit(0)).start()


def status() -> dict:
    cfg = config()
    return {"current": VERSION, "repo": cfg["repo"], "auto_check": cfg["auto_check"], "backups": backups(),
            "last_update": _state().get("last_update")}


def record_initial_hashes():
    """On first run, remember the shipped model lists so later updates can tell if the user edited them."""
    st = _state()
    if "shipped_hashes" not in st:
        _save_state(shipped_hashes={i: _sha256(ROOT / i) for i in USER_EDITABLE if (ROOT / i).exists()})
