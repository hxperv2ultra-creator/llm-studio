"""Hugging Face Hub access via its public REST API (no extra dependencies)."""
from __future__ import annotations

import re
import urllib.parse

from .gguf_meta import BPW, quant_from_filename, split_info
from .net import HttpError, get_json

HF = "https://huggingface.co"

# Uploaders known for reliable GGUF conversions (ranked first in results)
TRUSTED_AUTHORS = [
    "ggml-org", "bartowski", "unsloth", "lmstudio-community", "Qwen", "google", "microsoft",
    "meta-llama", "mistralai", "deepseek-ai", "MaziyarPanahi", "QuantFactory", "TheBloke", "NousResearch",
    "allenai", "ibm-granite", "HuggingFaceTB", "second-state", "mradermacher",
]

REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")


def valid_repo(repo: str) -> bool:
    return bool(REPO_RE.match(repo or "")) and ".." not in repo


def _hf_error(e: HttpError, repo: str = "") -> RuntimeError:
    if e.status == 0:
        return RuntimeError("Can't reach huggingface.co. Check your internet connection.")
    if e.status == 401:
        return RuntimeError(f"'{repo}' is private, gated or doesn't exist. If it's gated, accept the license on "
                            "huggingface.co and add your Hugging Face token in Settings.")
    if e.status == 404:
        return RuntimeError(f"Hugging Face repo '{repo}' was not found.")
    if e.status == 429:
        return RuntimeError("Hugging Face rate limit reached. Wait a minute, or add a free HF token in Settings.")
    return RuntimeError(f"Hugging Face error {e.status}: {str(e)[:200]}")


def trust_rank(repo_id: str) -> int:
    author = repo_id.split("/")[0].lower()
    for i, a in enumerate(TRUSTED_AUTHORS):
        if a.lower() == author:
            return i
    return len(TRUSTED_AUTHORS)


def search(query: str, limit: int = 30, gguf_only: bool = True) -> list[dict]:
    params = {"search": query.strip(), "sort": "downloads", "direction": "-1", "limit": str(limit)}
    if gguf_only:
        params["filter"] = "gguf"
    try:
        items = get_json(f"{HF}/api/models?{urllib.parse.urlencode(params)}")
    except HttpError as e:
        raise _hf_error(e) from None
    out = []
    for m in items:
        rid = m.get("id") or m.get("modelId")
        if not rid:
            continue
        out.append({
            "id": rid,
            "downloads": m.get("downloads", 0),
            "likes": m.get("likes", 0),
            "updated": m.get("lastModified") or m.get("createdAt"),
            "trusted": trust_rank(rid) < len(TRUSTED_AUTHORS),
        })
    return out


def repo_info(repo: str) -> dict:
    if not valid_repo(repo):
        raise RuntimeError(f"'{repo}' is not a valid Hugging Face repo id (expected 'owner/name').")
    try:
        return get_json(f"{HF}/api/models/{repo}?blobs=true")
    except HttpError as e:
        raise _hf_error(e, repo) from None


def file_url(repo: str, filename: str) -> str:
    return f"{HF}/{repo}/resolve/main/{urllib.parse.quote(filename)}"


def gguf_groups(repo: str, info: dict) -> dict[str, dict]:
    """Group a repo's GGUF files by quant type, joining split shards.

    Returns {quant: {"quant", "files": [{name,size,url}], "size", "primary"}}.
    """
    variants: dict[str, list[dict]] = {}
    for s in info.get("siblings") or []:
        name = s.get("rfilename", "")
        low = name.lower()
        if not low.endswith(".gguf") or "mmproj" in low or "imatrix" in low:
            continue
        size = s.get("size") or (s.get("lfs") or {}).get("size") or 0
        quant = quant_from_filename(name) or quant_from_filename(name.split("/")[0] + ".gguf")
        if not quant:
            continue
        sp = split_info(name)
        key = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", name, flags=re.I) if sp else name
        variants.setdefault(f"{quant}|{key}", []).append(
            {"name": name, "size": size, "url": file_url(repo, name), "quant": quant})

    groups: dict[str, dict] = {}
    for vkey, files in variants.items():
        quant, key = vkey.split("|", 1)
        files.sort(key=lambda f: f["name"])
        sp = split_info(files[0]["name"])
        if sp and len(files) != sp[1]:
            continue  # incomplete split set
        cand = {"quant": quant, "files": files, "size": sum(f["size"] for f in files),
                "primary": files[0]["name"], "key": key}
        cur = groups.get(quant)
        # prefer the plain variant (shortest name, no "UD-"/"_L" style extras)
        if cur is None or (("UD-" in cur["key"]) and "UD-" not in key) or \
                (("UD-" in cur["key"]) == ("UD-" in key) and len(key) < len(cur["key"])):
            groups[quant] = cand
    return dict(sorted(groups.items(), key=lambda kv: BPW.get(kv[0], 99)))


def has_safetensors(info: dict) -> bool:
    return any(s.get("rfilename", "").endswith((".safetensors", ".bin")) for s in info.get("siblings") or [])


def find_gguf_conversions(model_name: str, limit: int = 8) -> list[dict]:
    """Find GGUF repos for a model name (e.g. 'Qwen2.5-7B-Instruct'), trusted uploaders first."""
    name = model_name.split("/")[-1]
    name = re.sub(r"(?i)[-_](gguf|hf)$", "", name)
    if not name:
        return []
    results = search(name, limit=40)
    norm = re.sub(r"[^a-z0-9]", "", name.lower())
    matches = [r for r in results if norm in re.sub(r"[^a-z0-9]", "", r["id"].split("/")[-1].lower())]
    matches.sort(key=lambda r: (trust_rank(r["id"]), -r["downloads"]))
    return matches[:limit]
