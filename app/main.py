"""FastAPI app: JSON API + the single-page UI."""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import urllib.parse
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agent, hub, installer, jobs, updater
from .config import (MODELS_DIR, STATIC_DIR, load_external_models, load_settings, save_external_models,
                     save_settings)
from .engine import LoadWarning, engine, list_local_models, resolve_model_path
from .gguf_meta import GGUFError, read_gguf, split_info, total_size_with_splits
from .hardware import hardware_report
from .shrink import SHRINK_TARGETS, estimate_output_size, output_path_for, quantize, source_warning

app = FastAPI(title="Local LLM Studio", docs_url="/api/docs", redoc_url=None)


# ------------------------------------------------------------------ safety + errors

@app.middleware("http")
async def local_origin_only(request: Request, call_next):
    """Block other websites from driving this local API through your browser."""
    origin = request.headers.get("origin")
    if origin and request.method not in ("GET", "HEAD", "OPTIONS"):
        host = urllib.parse.urlparse(origin).hostname
        if host not in ("127.0.0.1", "localhost", "::1", "[::1]"):
            return JSONResponse({"error": "Cross-site requests are not allowed."}, status_code=403)
    return await call_next(request)


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_req: Request, exc: RuntimeError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(GGUFError)
async def gguf_error_handler(_req: Request, exc: GGUFError):
    return JSONResponse({"error": f"Invalid model file: {exc}"}, status_code=400)


@app.exception_handler(LoadWarning)
async def load_warning_handler(_req: Request, exc: LoadWarning):
    return JSONResponse({"warning": str(exc), "plan": exc.plan, "need_confirm": True}, status_code=409)


# ------------------------------------------------------------------ system

@app.get("/api/hardware")
def api_hardware():
    return hardware_report()


@app.get("/api/stats")
def api_stats():
    s = engine.stats()
    s["jobs_running"] = sum(1 for j in jobs.list_jobs() if j["status"] == "running")
    return s


class SettingsIn(BaseModel):
    hf_token: str | None = None
    github_token: str | None = None


@app.get("/api/settings")
def api_get_settings():
    s = load_settings()
    mask = lambda t: (t[:4] + "…" + t[-3:]) if len(t) > 8 else ("set" if t else "")  # noqa: E731
    return {"hf_token_set": bool(s["hf_token"]), "hf_token_hint": mask(s["hf_token"]),
            "github_token_set": bool(s["github_token"]), "github_token_hint": mask(s["github_token"]),
            "models_dir": str(MODELS_DIR)}


@app.post("/api/settings")
def api_save_settings(body: SettingsIn):
    save_settings({k: v for k, v in body.model_dump().items() if v is not None})
    return api_get_settings()


# ------------------------------------------------------------------ local models

@app.get("/api/models/local")
def api_local_models():
    return {"models": list_local_models(), "models_dir": str(MODELS_DIR),
            "partials": jobs.partial_downloads(), "loaded": engine.model_path}


class PathIn(BaseModel):
    path: str


@app.post("/api/models/register")
def api_register(body: PathIn):
    p = Path(body.path.strip().strip('"')).expanduser()
    if not p.exists():
        raise RuntimeError(f"File not found: {p}")
    if p.is_dir() or p.suffix.lower() != ".gguf":
        raise RuntimeError("Please choose a .gguf file.")
    read_gguf(p)  # validates the header
    p = p.resolve()
    if MODELS_DIR in p.parents:
        return {"ok": True, "path": str(p), "note": "Already in the models folder."}
    items = load_external_models()
    items.append(str(p))
    save_external_models(items)
    return {"ok": True, "path": str(p)}


@app.post("/api/models/delete")
def api_delete_model(body: PathIn):
    p = resolve_model_path(body.path)
    if engine.model_path == str(p):
        engine.unload()
    external = load_external_models()
    if str(p) in external:  # never delete user files outside our folder; just forget them
        save_external_models([x for x in external if x != str(p)])
        return {"ok": True, "removed_from_list": True}
    sp = split_info(p.name)
    targets = [p]
    if sp:
        import re as _re
        targets = [p.with_name(_re.sub(r"-\d{5}-of-\d{5}\.gguf$", f"-{i:05d}-of-{sp[1]:05d}.gguf", p.name))
                   for i in range(1, sp[1] + 1)]
    for t in targets:
        t.unlink(missing_ok=True)
    try:
        if p.parent != MODELS_DIR and not any(p.parent.iterdir()):
            p.parent.rmdir()
    except OSError:
        pass
    return {"ok": True}


@app.post("/api/models/clean-partials")
def api_clean_partials():
    return {"freed": jobs.clean_partials()}


class LoadIn(BaseModel):
    path: str
    n_ctx: int = 4096
    kv_type: str = "q8_0"
    gpu_mode: str = "auto"
    n_threads: int | None = None
    force: bool = False


@app.post("/api/models/estimate")
def api_estimate(body: LoadIn):
    return engine.estimate(body.path, body.n_ctx, body.kv_type, body.gpu_mode)


@app.post("/api/models/load")
def api_load(body: LoadIn):
    return {"ok": True, "model": engine.load(body.path, body.n_ctx, body.kv_type, body.gpu_mode,
                                             body.n_threads, body.force)}


@app.post("/api/models/unload")
def api_unload():
    return {"ok": True, "unloaded": engine.unload()}


# ------------------------------------------------------------------ Hugging Face search / download

@app.get("/api/hub/search")
def api_hub_search(q: str):
    if len(q.strip()) < 2:
        raise RuntimeError("Type at least 2 characters to search.")
    return {"results": hub.search(q)}


@app.get("/api/hub/repo")
def api_hub_repo(repo: str):
    plan = installer.plan_from_hf(repo)
    return plan


# ------------------------------------------------------------------ quick add / install

class UrlIn(BaseModel):
    url: str


@app.post("/api/install/inspect")
def api_inspect(body: UrlIn):
    return installer.plan_from_url(body.url)


class InstallIn(BaseModel):
    plan_id: str
    quant: str
    keep_source: bool = False


@app.post("/api/install/start")
def api_install(body: InstallIn):
    job = installer.start_install(body.plan_id, body.quant, body.keep_source)
    return {"job": job.to_dict()}


@app.get("/api/recommended")
def api_recommended():
    return installer.recommended_for_pc()


@app.get("/api/huge")
def api_huge():
    return installer.huge_for_pc()


@app.get("/api/recommended/plan")
def api_recommended_plan(id: str):
    """Install preview (all sizes) for an entry of recommended_models.json or huge_models.json."""
    return installer.plan_for_recommended(id)


class RecInstallIn(BaseModel):
    id: str
    quant: str | None = None


@app.post("/api/recommended/install")
def api_recommended_install(body: RecInstallIn):
    job, plan = installer.install_recommended(body.id, body.quant)
    return {"job": job.to_dict(), "plan_note": " ".join(plan.get("notes", []))}


# ------------------------------------------------------------------ jobs

@app.get("/api/jobs")
def api_jobs():
    return {"jobs": jobs.list_jobs()}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel(job_id: str):
    return {"ok": jobs.cancel_job(job_id)}


@app.post("/api/jobs/{job_id}/dismiss")
def api_dismiss(job_id: str):
    jobs.dismiss_job(job_id)
    return {"ok": True}


# ------------------------------------------------------------------ shrink tool

@app.get("/api/shrink/targets")
def api_shrink_targets():
    return {"targets": SHRINK_TARGETS}


class ShrinkPreviewIn(BaseModel):
    path: str


@app.post("/api/shrink/preview")
def api_shrink_preview(body: ShrinkPreviewIn):
    p = resolve_model_path(body.path)
    meta = read_gguf(p)
    size = total_size_with_splits(p)
    return {
        "path": str(p), "quant": meta["quant"], "size": size, "params_b": round(meta["n_params"] / 1e9, 2),
        "targets": [{**t, "est_size": estimate_output_size(meta, t["quant"]),
                     "warning": source_warning(meta, t["quant"])} for t in SHRINK_TARGETS],
    }


class ShrinkIn(BaseModel):
    path: str
    target: str


@app.post("/api/shrink/start")
def api_shrink(body: ShrinkIn):
    src = resolve_model_path(body.path)
    out_dir = src.parent if MODELS_DIR in src.parents else MODELS_DIR
    dst = output_path_for(src, body.target, out_dir)
    job = jobs.start_job("shrink", f"Shrink {src.name} → {body.target}",
                         lambda j: (setattr(j, "stage", "shrinking"), quantize(j, src, dst, body.target))[1],
                         stages=["shrinking", "ready"])
    return {"job": job.to_dict()}


# ------------------------------------------------------------------ chat

class Msg(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    messages: list[Msg]
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(1024, ge=16, le=32768)
    top_p: float = Field(0.95, gt=0, le=1)
    repeat_penalty: float = Field(1.1, ge=1, le=2)
    agent: bool = False


@app.post("/api/chat")
async def api_chat(body: ChatIn, request: Request):
    msgs = [{"role": m.role if m.role in ("system", "user", "assistant") else "user", "content": m.content}
            for m in body.messages if m.content.strip() or m.role == "assistant"]
    q: queue.Queue = queue.Queue()
    done = threading.Event()

    def produce():
        try:
            fn = engine.agent_stream if body.agent else engine.chat_stream
            for ev in fn(msgs, body.temperature, body.max_tokens, body.top_p, body.repeat_penalty):
                q.put(ev)
        finally:
            q.put(None)
            done.set()

    threading.Thread(target=produce, daemon=True).start()

    async def gen():
        loop = asyncio.get_running_loop()
        try:
            while True:
                ev = await loop.run_in_executor(None, q.get)
                if ev is None:
                    break
                yield json.dumps(ev) + "\n"
                if await request.is_disconnected():
                    engine.stop()
                    break
        finally:
            if not done.is_set():
                engine.stop()  # client went away / pressed stop

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/chat/stop")
def api_chat_stop():
    engine.stop()
    return {"ok": True}


# ------------------------------------------------------------------ agent (file tools)

@app.get("/api/agent/settings")
def api_agent_settings():
    s = agent.load_agent_settings()
    return {**s, "tool_info": agent.TOOLS, "presets": list(agent.PRESETS)}


@app.post("/api/agent/settings")
def api_agent_save(body: dict):
    agent.save_agent_settings(body)
    return api_agent_settings()


class ApproveIn(BaseModel):
    id: str
    approve: bool
    always: bool = False


@app.post("/api/agent/approve")
def api_agent_approve(body: ApproveIn):
    return {"ok": agent.approvals.answer(body.id, body.approve, body.always)}


@app.post("/api/agent/open-workspace")
def api_open_workspace():
    """Open the workspace folder in the system file manager."""
    import platform
    import subprocess
    ws = str(agent.workspace())
    try:
        if platform.system() == "Windows":
            os.startfile(ws)  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", ws])
        else:
            subprocess.Popen(["xdg-open", ws])
    except Exception as e:
        raise RuntimeError(f"Couldn't open the folder: {e}") from None
    return {"ok": True, "path": ws}


# ------------------------------------------------------------------ updates

updater.record_initial_hashes()


@app.get("/api/update/status")
def api_update_status():
    return updater.status()


@app.get("/api/update/check")
def api_update_check(force: bool = False):
    return updater.check(force)


class UpdateOpts(BaseModel):
    repo: str | None = None
    auto_check: bool | None = None


@app.post("/api/update/options")
def api_update_options(body: UpdateOpts):
    return updater.set_options(body.repo, body.auto_check)


@app.post("/api/update/apply")
def api_update_apply():
    if engine.generating or any(j["status"] == "running" for j in jobs.list_jobs()):
        raise RuntimeError("Wait until the current answer and downloads are finished, then update.")
    return updater.apply_update()


class RollbackIn(BaseModel):
    name: str | None = None


@app.post("/api/update/rollback")
def api_update_rollback(body: RollbackIn):
    return updater.rollback(body.name)


@app.post("/api/update/restart")
def api_update_restart():
    engine.unload()
    updater.restart(int(os.environ.get("LLM_APP_PORT", "8000")))
    return {"ok": True}


@app.get("/api/health")
def api_health():
    from .version import VERSION
    return {"ok": True, "version": VERSION}


# ------------------------------------------------------------------ frontend

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})
