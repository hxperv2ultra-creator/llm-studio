"""Quick Add: turn a GitHub / Hugging Face URL (or a recommended model) into an
install plan, show it to the user, then download -> shrink (if needed) -> verify.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

from . import hub
from .config import HUGE_FILE, MODELS_DIR, RECOMMENDED_FILE
from .gguf_meta import BPW, HIGH_PRECISION, quant_from_filename, split_info, verify_gguf
from .hardware import (choose_quant, choose_quant_huge, estimate_need_for_params, estimate_tps, fit_label,
                       fit_label_huge, memory_budget)
from .jobs import Job, download_file, ensure_disk_space, start_job
from .net import HttpError, get_json, get_text, head_size
from .shrink import TARGET_QUANTS, output_path_for, quantize

GH_API = "https://api.github.com"
GH_RAW = "https://raw.githubusercontent.com"

_plans: dict[str, dict] = {}
_plans_lock = threading.Lock()

SHRINK_CHOICES = ["Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M"]


# ------------------------------------------------------------------ helpers

def _safe_dirname(name: str) -> str:
    name = re.sub(r"[^\w.-]+", "_", name).strip("._")
    return name[:80] or "model"


def _params_from_size(size: int, quant: str) -> float:
    return size * 8 / BPW.get(quant, 4.85) / 1e9


def _need(size: int, quant: str) -> int:
    """Memory to run a file of this size (weights + KV cache at 4k ctx q8_0 + buffers)."""
    params_b = _params_from_size(size, quant)
    return estimate_need_for_params(params_b, quant) - int(params_b * 1e9 * BPW.get(quant, 4.85) / 8) + size


def _store_plan(plan: dict) -> dict:
    plan["id"] = uuid.uuid4().hex[:12]
    plan["created"] = time.time()
    with _plans_lock:
        for pid in [k for k, v in _plans.items() if time.time() - v["created"] > 3600]:
            del _plans[pid]
        _plans[plan["id"]] = plan
    return plan


def _finish_plan(plan: dict, huge: dict | None = None) -> dict:
    """Add RAM needs, fit badges and the recommended option.
    huge = the huge-model list entry (enables low-bit choices, disk streaming and speed estimates)."""
    budget = memory_budget()["total"]
    for opt in plan["options"]:
        opt["need_bytes"] = _need(opt["result_size"], opt["quant"])
        if huge:
            opt["need_bytes"] = opt["result_size"] + _huge_kv(huge) + 450 * 1024 ** 2
            opt["fit"] = fit_label_huge(opt["need_bytes"], budget)
            opt["est_tps"] = estimate_tps(float(huge.get("active_b") or huge.get("params_b", 70)), opt["quant"],
                                          opt["result_size"], opt["need_bytes"])
        else:
            opt["fit"] = fit_label(opt["need_bytes"], budget)
    if huge:
        sizes = {o["quant"]: o["result_size"] for o in plan["options"] if not o.get("shrink_from")}
        rec, mode = choose_quant_huge(sizes, budget, _huge_kv(huge) + 450 * 1024 ** 2)
        plan["recommended_quant"] = rec
        plan["huge"] = True
        if mode == "disk":
            plan["warning"] = ("Even the smallest version doesn't fit in your RAM. It can still run by streaming the "
                               "weights from your SSD (mmap), but expect well under 1 word per second, and your computer "
                               "may feel sluggish. Not recommended on a hard disk (HDD).")
        elif rec in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "Q2_K", "IQ1_S", "IQ1_M"):
            plan["warning"] = ("To fit your RAM this uses a very low-bit version (about 2 bits per weight). Huge models "
                               "hold up surprisingly well at this size, but expect some quality loss versus Q4.")
        plan["budget_bytes"] = budget
        return _store_plan(plan)
    sizes = {o["quant"]: o["result_size"] for o in plan["options"] if not o.get("shrink_from")}
    shrink_sizes = {o["quant"]: o["result_size"] for o in plan["options"] if o.get("shrink_from")}
    extra = _need(0, "Q4_K_M")
    ready_small = {q: s for q, s in sizes.items() if q not in HIGH_PRECISION}
    if ready_small:  # a ready-made quantized file exists: no shrinking needed
        rec = choose_quant(ready_small, budget, extra)
    elif shrink_sizes:  # only big F16/BF16/Q8_0 files: recommend shrinking to fit this PC
        rec = choose_quant(shrink_sizes, budget, extra)
    else:
        rec = choose_quant(sizes, budget, extra) if sizes else None
    plan["recommended_quant"] = rec
    rec_opt = next((o for o in plan["options"] if o["quant"] == rec), None)
    if rec_opt and rec_opt["fit"] == "too_large":
        plan["warning"] = ("Even the smallest version is larger than your free memory. It may run very slowly "
                           "or fail to load. Close other apps or pick a smaller model.")
    elif rec_opt and rec_opt["fit"] == "tight":
        plan["warning"] = "This will be a tight fit. Close other heavy apps (browsers, games) before chatting."
    plan["budget_bytes"] = budget
    return _store_plan(plan)


def _options_from_groups(groups: dict[str, dict]) -> list[dict]:
    opts = []
    for q, g in groups.items():
        opts.append({"quant": q, "files": g["files"], "download_size": g["size"], "result_size": g["size"],
                     "shrink_from": None})
    # Offer shrinking from a high-precision file when a target quant isn't published
    src = None
    for q in ("BF16", "F16", "F32", "Q8_0"):
        if q in groups:
            src = groups[q]
            break
    if src:
        src_bpw = BPW[src["quant"]]
        for q in SHRINK_CHOICES:
            if q not in groups:
                opts.append({"quant": q, "files": src["files"], "download_size": src["size"],
                             "result_size": int(src["size"] * BPW[q] / src_bpw), "shrink_from": src["quant"]})
    opts.sort(key=lambda o: BPW.get(o["quant"], 99))
    return opts


# ------------------------------------------------------------------ Hugging Face

def _huge_kv(entry: dict, n_ctx: int = 4096) -> int:
    mb = entry.get("kv_mb_per_1k")
    if mb:
        return int(float(mb) * 1024 ** 2 * n_ctx / 1024 * (34 / 32) / 2)  # q8_0 KV cache
    return estimate_need_for_params(float(entry.get("params_b", 70)), "Q4_K_M") - \
        int(float(entry.get("params_b", 70)) * 1e9 * BPW["Q4_K_M"] / 8) - 450 * 1024 ** 2


def plan_from_hf(repo: str, source_label: str | None = None, notes: list[str] | None = None,
                 alternatives: list[dict] | None = None, display_name: str | None = None,
                 huge: dict | None = None) -> dict:
    info = hub.repo_info(repo)
    groups = hub.gguf_groups(repo, info)
    notes = list(notes or [])
    if not groups:
        # Not a GGUF repo: look for GGUF conversions of this model
        conv = hub.find_gguf_conversions(repo)
        conv = [c for c in conv if c["id"].lower() != repo.lower()]
        if conv:
            best = conv[0]
            notes.append(f"'{repo}' only has original (unquantized) weights. Using the GGUF conversion "
                         f"'{best['id']}' instead, which is the same model already shrunk.")
            alts = [{"label": c["id"], "repo": c["id"]} for c in conv[1:6]]
            return plan_from_hf(best["id"], source_label=f"Hugging Face: {best['id']}", notes=notes,
                                alternatives=(alternatives or []) + alts, display_name=display_name or repo.split("/")[-1],
                                huge=huge)
        if hub.has_safetensors(info):
            raise RuntimeError(
                f"'{repo}' only has original safetensors weights and no GGUF conversion was found on Hugging Face. "
                "Converting safetensors needs PyTorch (several GB), so it's not built in. Easiest fix: open "
                "https://huggingface.co/spaces/ggml-org/gguf-my-repo, convert it there to Q4_K_M, then paste the "
                "new repo URL here.")
        raise RuntimeError(f"'{repo}' doesn't contain any GGUF model files.")
    gated = info.get("gated")
    if gated:
        notes.append("This model is gated: accept its license on huggingface.co and add your HF token in Settings.")
    name = display_name or re.sub(r"(?i)[-_]gguf$", "", repo.split("/")[-1])
    return _finish_plan({
        "model_name": name,
        "source_type": "huggingface",
        "source_label": source_label or f"Hugging Face: {repo}",
        "source_url": f"{hub.HF}/{repo}",
        "repo": repo,
        "dest_dir": _safe_dirname(repo.replace("/", "__")),
        "options": _options_from_groups(groups),
        "notes": notes,
        "alternatives": alternatives or [],
    }, huge=huge)


# ------------------------------------------------------------------ GitHub

def _gh_json(path: str, notes: list[str]):
    try:
        return get_json(f"{GH_API}{path}", headers={"Accept": "application/vnd.github+json"})
    except HttpError as e:
        if e.status in (403, 429) and ("rate limit" in str(e).lower() or e.headers.get("X-RateLimit-Remaining") == "0"):
            if "rate" not in " ".join(notes):
                notes.append("GitHub API rate limit reached, so only the README was checked. "
                             "Add a GitHub token in Settings for full repo inspection.")
            return None
        if e.status == 404:
            return None
        if e.status == 0:
            raise RuntimeError("Can't reach GitHub. Check your internet connection.") from None
        return None


def _gh_raw(owner: str, repo: str, branch: str, path: str) -> str | None:
    try:
        return get_text(f"{GH_RAW}/{owner}/{repo}/{branch}/{urllib.parse.quote(path)}", limit=500_000)
    except HttpError:
        return None


HF_LINK_RE = re.compile(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)/([A-Za-z0-9][\w.-]*)/([A-Za-z0-9][\w.-]*)")
HF_SKIP_OWNERS = {"datasets", "spaces", "docs", "blog", "papers", "collections", "models", "settings",
                  "join", "login", "organizations", "api", "tasks", "learn", "posts", "chat"}


def extract_hf_repos(text: str) -> list[str]:
    seen: list[str] = []
    for owner, name in HF_LINK_RE.findall(text or ""):
        if owner.lower() in HF_SKIP_OWNERS:
            continue
        name = re.sub(r"(\.git|\.md|[.,;:)]+)$", "", name)
        rid = f"{owner}/{name}"
        if hub.valid_repo(rid) and rid.lower() not in [s.lower() for s in seen]:
            seen.append(rid)
    return seen


def plan_from_github(owner: str, repo: str) -> dict:
    notes: list[str] = []
    meta = _gh_json(f"/repos/{owner}/{repo}", notes)
    if meta is None and not notes:
        # 404 or other: might still be reachable via raw
        pass
    branch = (meta or {}).get("default_branch") or "HEAD"
    gh_url = f"https://github.com/{owner}/{repo}"

    # 1) GGUF files attached to GitHub Releases
    releases = _gh_json(f"/repos/{owner}/{repo}/releases?per_page=10", notes) or []
    assets = []
    for rel in releases:
        for a in rel.get("assets", []):
            if a.get("name", "").lower().endswith(".gguf") and "mmproj" not in a["name"].lower():
                assets.append({"name": a["name"], "size": a.get("size", 0), "url": a["browser_download_url"],
                               "release": rel.get("tag_name")})
        if assets:
            break

    # 2) GGUF files committed to the repo (usually via Git LFS)
    tree_files = []
    tree = _gh_json(f"/repos/{owner}/{repo}/git/trees/{branch}?recursive=1", notes) if meta else None
    if tree:
        for t in tree.get("tree", []):
            p = t.get("path", "")
            if t.get("type") == "blob" and p.lower().endswith(".gguf") and "mmproj" not in p.lower():
                url = f"https://media.githubusercontent.com/media/{owner}/{repo}/{branch}/{urllib.parse.quote(p)}"
                tree_files.append({"name": p, "size": 0, "url": url})

    gh_files = assets or tree_files
    if gh_files:
        groups: dict[str, dict] = {}
        for f in gh_files:
            q = quant_from_filename(f["name"]) or "GGUF"
            if split_info(f["name"]):
                continue  # split files on GitHub are rare; skip to keep things simple
            if not f["size"]:
                f["size"] = head_size(f["url"]) or 0
            f["name"] = f["name"].split("/")[-1]
            if q not in groups or f["size"] < groups[q]["size"]:
                groups[q] = {"quant": q, "files": [f], "size": f["size"], "primary": f["name"]}
        if groups:
            src = "GitHub Release" + (f" {assets[0]['release']}" if assets and assets[0].get("release") else "") \
                if assets else "GitHub repository files"
            notes.append(f"Found {len(groups)} GGUF file(s) directly on GitHub.")
            return _finish_plan({
                "model_name": (meta or {}).get("name") or repo,
                "source_type": "github_release" if assets else "github_repo",
                "source_label": f"{src}: {owner}/{repo}",
                "source_url": gh_url,
                "repo": None,
                "dest_dir": _safe_dirname(f"{owner}__{repo}"),
                "options": _options_from_groups(groups),
                "notes": notes,
                "alternatives": [],
            })

    # 3) README / config files that link to Hugging Face
    text = ""
    readme = None
    if meta:
        try:
            readme = get_text(f"{GH_API}/repos/{owner}/{repo}/readme",
                              headers={"Accept": "application/vnd.github.raw"}, limit=500_000)
        except HttpError:
            readme = None
    if readme is None:
        for name in ("README.md", "readme.md", "README.MD", "README.rst", "README"):
            readme = _gh_raw(owner, repo, branch, name)
            if readme:
                break
    if readme is None and meta is None and not notes:
        raise RuntimeError(f"GitHub repo '{owner}/{repo}' was not found (or it's private).")
    text += readme or ""
    if tree:
        cfgs = [t["path"] for t in tree.get("tree", []) if t.get("type") == "blob" and "/" not in t["path"]
                and re.search(r"(config|model|card).*\.(json|ya?ml|md|txt)$", t["path"], re.I)][:4]
        for c in cfgs:
            text += "\n" + (_gh_raw(owner, repo, branch, c) or "")

    linked = extract_hf_repos(text)
    candidates: list[dict] = []
    for rid in linked[:10]:
        try:
            info = hub.repo_info(rid)
        except RuntimeError:
            continue
        g = hub.gguf_groups(rid, info)
        candidates.append({"repo": rid, "gguf": bool(g), "trust": hub.trust_rank(rid),
                           "downloads": info.get("downloads", 0) or 0})
    gguf_c = sorted([c for c in candidates if c["gguf"]], key=lambda c: (c["trust"], -c["downloads"]))
    raw_c = sorted([c for c in candidates if not c["gguf"]], key=lambda c: (-c["downloads"], c["trust"]))

    if gguf_c:
        best = gguf_c[0]
        notes.append(f"The model weights aren't on GitHub; the README links to '{best['repo']}' on Hugging Face.")
        alts = [{"label": c["repo"], "repo": c["repo"]} for c in gguf_c[1:6]]
        return plan_from_hf(best["repo"], source_label=f"Linked Hugging Face repo: {best['repo']}", notes=notes,
                            alternatives=alts)
    for c in raw_c[:3]:
        conv = hub.find_gguf_conversions(c["repo"])
        if conv:
            notes.append(f"The README links to '{c['repo']}' (original weights). Found a ready-made GGUF "
                         f"conversion: '{conv[0]['id']}'.")
            alts = [{"label": x["id"], "repo": x["id"]} for x in conv[1:6]]
            return plan_from_hf(conv[0]["id"], source_label=f"GGUF conversion on Hugging Face: {conv[0]['id']}",
                                notes=notes, alternatives=alts, display_name=c["repo"].split("/")[-1])
    if raw_c:
        # original weights only: plan_from_hf will explain (and look for converted GGUF/F16 files)
        return plan_from_hf(raw_c[0]["repo"], notes=notes)

    # 4) Last resort: search Hugging Face by the GitHub repo name
    conv = hub.find_gguf_conversions(repo) if len(repo) >= 4 else []
    if conv:
        notes.append(f"No model files or Hugging Face links were found in the repo, but a GGUF model named like it "
                     f"exists: '{conv[0]['id']}'. Double-check it's the model you want.")
        alts = [{"label": x["id"], "repo": x["id"]} for x in conv[1:6]]
        return plan_from_hf(conv[0]["id"], notes=notes, alternatives=alts)

    raise RuntimeError(
        f"Couldn't find a supported LLM in github.com/{owner}/{repo}: no .gguf files in its releases or files, "
        "and no Hugging Face model links in its README. This app runs GGUF language models (Llama, Qwen, "
        "Mistral, Gemma, Phi, DeepSeek...). Try pasting the model's Hugging Face URL instead."
        + (" " + notes[0] if notes else ""))


# ------------------------------------------------------------------ URL entry point

def plan_from_url(url: str) -> dict:
    url = (url or "").strip()
    if not url:
        raise RuntimeError("Paste a GitHub or Hugging Face URL first.")
    if not re.match(r"^https?://", url):
        if hub.valid_repo(url):  # bare "owner/name" -> assume Hugging Face
            return plan_from_hf(url)
        url = "https://" + url
    p = urllib.parse.urlparse(url)
    host = (p.hostname or "").lower()
    parts = [x for x in p.path.split("/") if x]
    if host in ("huggingface.co", "www.huggingface.co", "hf.co"):
        if parts and parts[0] in ("models",):
            parts = parts[1:]
        if len(parts) < 2 or parts[0] in HF_SKIP_OWNERS:
            raise RuntimeError("That Hugging Face link isn't a model page. It should look like "
                               "https://huggingface.co/owner/model-name")
        return plan_from_hf(f"{parts[0]}/{parts[1]}")
    if host in ("github.com", "www.github.com"):
        if len(parts) < 2:
            raise RuntimeError("That GitHub link isn't a repository. It should look like https://github.com/owner/repo")
        return plan_from_github(parts[0], re.sub(r"\.git$", "", parts[1]))
    raise RuntimeError("Only GitHub (github.com) and Hugging Face (huggingface.co) links are supported.")


def get_plan(plan_id: str) -> dict | None:
    return _plans.get(plan_id)


# ------------------------------------------------------------------ install job

def start_install(plan_id: str, quant: str, keep_source: bool = False) -> Job:
    plan = get_plan(plan_id)
    if not plan:
        raise RuntimeError("This preview expired. Please inspect the URL again.")
    opt = next((o for o in plan["options"] if o["quant"] == quant), None)
    if not opt:
        raise RuntimeError(f"{quant} isn't available for this model.")
    dest_dir = MODELS_DIR / plan["dest_dir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    needed = opt["download_size"] + (opt["result_size"] if opt["shrink_from"] else 0)
    ensure_disk_space(dest_dir, needed)

    stages = ["downloading"] + (["shrinking"] if opt["shrink_from"] else []) + ["verifying", "ready"]

    def run(job: Job) -> dict:
        job.stage = "downloading"
        total = opt["download_size"] or None
        done = 0
        paths: list[Path] = []
        new_files: list[Path] = []  # files this job downloaded (never delete files the user already had)
        for f in opt["files"]:
            fname = Path(f["name"]).name
            dest = dest_dir / fname
            existed = dest.exists()
            download_file(job, f["url"], dest, f["size"] or None, done_before=done, grand_total=total)
            if not existed:
                new_files.append(dest)
                job._cancel_cleanup.append(lambda d=dest: d.unlink(missing_ok=True))
            done += f["size"] or dest.stat().st_size
            paths.append(dest)
        primary = paths[0]
        result_path = primary
        if opt["shrink_from"]:
            job.stage = "shrinking"
            job.progress = 0
            out = output_path_for(primary, quant)
            res = quantize(job, primary, out, quant)
            result_path = Path(res["path"])
            if not keep_source:
                for p in new_files:
                    p.unlink(missing_ok=True)
        job.stage = "verifying"
        job.progress = 0.99
        info = verify_gguf(result_path)
        return {"path": str(result_path), "name": plan["model_name"], "quant": info.get("quant") or quant,
                "size": sum(p.stat().st_size for p in [result_path] if p.exists())}

    title = f"{plan['model_name']} ({quant})"
    return start_job("install", title, run, stages=stages)


# ------------------------------------------------------------------ recommendations

def load_list(path: Path = RECOMMENDED_FILE) -> dict:
    try:
        return json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        return {"categories": [], "models": []}
    except ValueError as e:
        raise RuntimeError(f"{path.name} has a syntax error: {e}") from None


def load_recommended() -> dict:
    return load_list(RECOMMENDED_FILE)


def recommended_for_pc() -> dict:
    data = load_recommended()
    budget = memory_budget()["total"]
    cats = data.get("categories") or sorted({m.get("category", "Other") for m in data.get("models", [])})
    out = {c: [] for c in cats}
    for m in data.get("models", []):
        pb = float(m.get("params_b", 7))
        sizes = {q: int(pb * 1e9 * BPW[q] / 8) for q in ("Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XS")}
        extra = estimate_need_for_params(pb, "Q4_K_M") - sizes["Q4_K_M"]
        quant = m.get("quant") or choose_quant(sizes, budget, extra) or "Q4_K_M"
        need = estimate_need_for_params(pb, quant)
        item = {**m, "quant": quant, "need_bytes": need, "download_bytes": sizes.get(quant) or int(pb * 1e9 * BPW.get(quant, 4.85) / 8),
                "fit": fit_label(need, budget)}
        out.setdefault(m.get("category", "Other"), []).append(item)
    order = {"great": 0, "tight": 1, "too_large": 2}
    for c in out:
        out[c].sort(key=lambda x: (order[x["fit"]], -float(x.get("params_b", 0)) if x["fit"] == "great" else float(x.get("params_b", 0))))
    return {"categories": [{"name": c, "models": out[c]} for c in out if out[c]], "budget_bytes": budget}


HUGE_ESTIMATE_QUANTS = ["Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XXS", "IQ2_M", "IQ2_XXS", "IQ1_M", "IQ1_S"]


def huge_for_pc() -> dict:
    """Huge models ranked for this PC, with the best low-bit quant, fit mode and a speed estimate."""
    data = load_list(HUGE_FILE)
    budget = memory_budget()
    total = budget["total"]
    cats = data.get("categories") or sorted({m.get("category", "Other") for m in data.get("models", [])})
    out = {c: [] for c in cats}
    for m in data.get("models", []):
        pb = float(m.get("params_b", 70))
        extra = _huge_kv(m) + 450 * 1024 ** 2
        if m.get("quant"):
            sizes = {m["quant"]: int(pb * 1e9 * BPW.get(m["quant"], 4.5) / 8)}
        else:
            sizes = {q: int(pb * 1e9 * BPW[q] / 8) for q in HUGE_ESTIMATE_QUANTS}
        quant, mode = choose_quant_huge(sizes, total, extra)
        need = sizes[quant] + extra
        fit = fit_label_huge(need, total)
        out.setdefault(m.get("category", "Other"), []).append({
            **m, "quant": quant, "mode": mode, "download_bytes": sizes[quant], "need_bytes": need, "fit": fit,
            "est_tps": estimate_tps(float(m.get("active_b") or pb), quant, sizes[quant], need),
            "moe": bool(m.get("active_b")),
        })
    order = {"great": 0, "tight": 1, "disk": 2, "too_large": 3}
    for c in out:
        out[c].sort(key=lambda x: (order[x["fit"]], -x["est_tps"]))
    # biggest dense model that fits at ~2-3 bits, for the summary
    fits = {}
    for label, q in (("Q4_K_M", "Q4_K_M"), ("IQ3_XXS", "IQ3_XXS"), ("IQ2_M", "IQ2_M")):
        best = 0
        for s in (14, 24, 32, 70, 72, 123, 235):
            if s * 1e9 * BPW[q] / 8 + 1.5 * 1024 ** 3 <= total * 0.9:
                best = s
        fits[label] = best
    return {"categories": [{"name": c, "models": out[c]} for c in out if out[c]], "budget_bytes": total,
            "ram_budget": budget["ram"], "vram_budget": budget["vram"], "max_dense_b": fits}


def _find_entry(model_id: str) -> tuple[dict, bool]:
    for path, huge in ((RECOMMENDED_FILE, False), (HUGE_FILE, True)):
        m = next((x for x in load_list(path).get("models", []) if x.get("id") == model_id), None)
        if m:
            return m, huge
    raise RuntimeError("Unknown model id.")


def plan_for_recommended(model_id: str) -> dict:
    m, is_huge = _find_entry(model_id)
    huge = m if is_huge else None
    try:
        return plan_from_hf(m["repo"], display_name=m["name"], huge=huge)
    except RuntimeError as first_err:
        # repo renamed/removed: search for another trusted GGUF conversion
        query = m.get("search") or m["repo"].split("/")[-1]
        conv = hub.find_gguf_conversions(query)
        if not conv:
            raise first_err
        return plan_from_hf(conv[0]["id"], display_name=m["name"], huge=huge,
                            notes=[f"'{m['repo']}' wasn't available; using '{conv[0]['id']}' instead."])


def install_recommended(model_id: str, quant: str | None = None) -> tuple[Job, dict]:
    plan = plan_for_recommended(model_id)
    chosen = quant if quant and any(o["quant"] == quant for o in plan["options"]) else None
    if not chosen:
        # use the recommendation's quant if the repo has it, else the plan's best pick
        chosen = plan["recommended_quant"]
    if not chosen:
        raise RuntimeError("No downloadable GGUF files found for this model.")
    return start_install(plan["id"], chosen), plan


# ------------------------------------------------------------------ plain HF downloads (search tab)

def start_hf_download(repo: str, quant: str) -> Job:
    plan = plan_from_hf(repo)
    if quant not in {o["quant"] for o in plan["options"]}:
        raise RuntimeError(f"{quant} isn't available in {repo}.")
    return start_install(plan["id"], quant)


def quant_targets() -> list[str]:
    return sorted(TARGET_QUANTS, key=lambda q: BPW.get(q, 99))


__all__ = ["plan_from_url", "start_install", "recommended_for_pc", "install_recommended", "start_hf_download",
           "get_plan", "HIGH_PRECISION"]
