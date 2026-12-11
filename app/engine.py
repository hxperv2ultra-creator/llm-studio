"""Model loading, unloading and streaming chat on top of llama-cpp-python."""
from __future__ import annotations

import gc
import os
import threading
import time
from pathlib import Path

import psutil

from .config import MODELS_DIR, load_external_models
from .gguf_meta import GGUFError, read_gguf, split_info, total_size_with_splits
from .hardware import plan_memory, static_info

KV_TYPES = {"f16": None, "q8_0": "GGML_TYPE_Q8_0", "q4_0": "GGML_TYPE_Q4_0"}


class LoadWarning(Exception):
    """Raised when a model probably won't fit; the UI asks the user to confirm."""

    def __init__(self, message: str, plan: dict):
        super().__init__(message)
        self.plan = plan


# ------------------------------------------------------------------ model files

def list_local_models() -> list[dict]:
    paths: list[Path] = []
    for p in MODELS_DIR.rglob("*.gguf"):
        low = p.name.lower()
        if "mmproj" in low:
            continue
        sp = split_info(p.name)
        if sp and sp[0] != 1:
            continue  # only list the first shard of split models
        paths.append(p)
    external = [Path(p) for p in load_external_models() if Path(p).exists()]
    out = []
    for p in sorted(paths) + external:
        item = {"path": str(p), "name": p.name, "external": p in external,
                "folder": str(p.parent.relative_to(MODELS_DIR)) if not (p in external) else str(p.parent)}
        try:
            meta = read_gguf(p)
            item.update({
                "size": total_size_with_splits(p), "quant": meta["quant"], "architecture": meta["architecture"],
                "params_b": round(meta["n_params"] / 1e9, 2) if meta["n_params"] else None,
                "context_length": meta["context_length"], "model_name": meta["name"], "ok": True,
            })
        except (GGUFError, OSError) as e:
            item.update({"size": p.stat().st_size if p.exists() else 0, "ok": False, "error": str(e)})
        out.append(item)
    return out


def resolve_model_path(path: str) -> Path:
    """Only allow files inside the models folder or explicitly registered ones."""
    p = Path(path).expanduser().resolve()
    allowed = {str(Path(x).resolve()) for x in load_external_models()}
    if str(p) not in allowed and MODELS_DIR not in p.parents:
        raise RuntimeError("That file isn't in the models folder. Use 'Add a local .gguf' to register it first.")
    if not p.exists():
        raise RuntimeError(f"Model file not found: {p}")
    return p


# ------------------------------------------------------------------ engine

class Engine:
    def __init__(self):
        self.llm = None
        self.model_path: str | None = None
        self.info: dict = {}
        self._lock = threading.Lock()  # one generation at a time
        self._stop = threading.Event()
        self.generating = False
        self.loading = False
        self.last_tps = 0.0
        self.last_stats: dict = {}

    # ---- load / unload
    def estimate(self, path: str, n_ctx: int, kv_type: str, gpu_mode: str) -> dict:
        p = resolve_model_path(path)
        meta = read_gguf(p)
        size = total_size_with_splits(p)
        plan = plan_memory(meta, size, n_ctx, kv_type, gpu_mode)
        plan["meta"] = {k: meta[k] for k in ("name", "architecture", "quant", "n_layer", "context_length", "n_params")}
        # a model already loaded will be freed first
        if self.llm is not None:
            plan["ram_budget"] += int(self.info.get("ram_need", 0) * 0.8)
            plan["fits_now"] = plan["ram_need"] <= plan["ram_budget"]
        return plan

    def load(self, path: str, n_ctx: int = 4096, kv_type: str = "q8_0", gpu_mode: str = "auto",
             n_threads: int | None = None, force: bool = False) -> dict:
        try:
            import llama_cpp
        except Exception as e:
            raise RuntimeError(f"llama-cpp-python failed to import: {e}. Re-run the start script to reinstall.") from None
        if self.loading:
            raise RuntimeError("Another model is already loading.")
        n_ctx = int(max(256, min(n_ctx, 131072)))
        if kv_type not in KV_TYPES:
            kv_type = "q8_0"
        plan = self.estimate(path, n_ctx, kv_type, gpu_mode)
        meta_ctx = plan["meta"].get("context_length") or n_ctx
        if n_ctx > meta_ctx:
            n_ctx = int(meta_ctx)
            plan = self.estimate(path, n_ctx, kv_type, gpu_mode)

        if not force:
            gb = 1024 ** 3
            if not plan["fits_total"]:
                raise LoadWarning(
                    f"This model needs about {plan['ram_need'] / gb:.1f} GB of RAM but your computer only has "
                    f"{plan['ram_total'] / gb:.1f} GB in total. It can only run by streaming weights from your disk (mmap): "
                    "expect well under 1 word per second and a sluggish computer (never do this from a hard disk/HDD). "
                    "Better: pick a smaller quantization (IQ2/Q3) or a smaller model, or lower the context length.", plan)
            if not plan["fits_now"]:
                raise LoadWarning(
                    f"This model needs about {plan['ram_need'] / gb:.1f} GB but only about "
                    f"{plan['ram_budget'] / gb:.1f} GB of RAM can be used safely right now "
                    f"({plan['ram_available'] / gb:.1f} GB free, minus a safety margin). Close other apps, lower the "
                    "context length, or use a smaller quantization. Loading anyway may make your computer "
                    "swap and slow down a lot.", plan)

        self.unload()
        self.loading = True
        p = resolve_model_path(path)
        threads = n_threads or static_info()["cpu_physical"]
        kv_const = KV_TYPES[kv_type]
        kwargs = dict(
            model_path=str(p), n_ctx=n_ctx, n_gpu_layers=plan["gpu_layers"], use_mmap=True, use_mlock=False,
            n_threads=threads, n_threads_batch=static_info()["cpu_logical"], n_batch=512, verbose=False,
            flash_attn=True,
        )
        if kv_const:
            t = getattr(llama_cpp, kv_const)
            kwargs.update(type_k=t, type_v=t)

        attempts = [("as planned", {})]
        if kv_const:
            attempts.append(("without flash attention / KV quantization", {"flash_attn": False, "type_k": None, "type_v": None}))
        if plan["gpu_layers"]:
            attempts.append(("on CPU only", {"n_gpu_layers": 0, "flash_attn": False, "type_k": None, "type_v": None}))
        notes = []
        last_err = None
        try:
            t0 = time.time()
            for label, override in attempts:
                kw = {**kwargs, **override}
                kw = {k: v for k, v in kw.items() if v is not None}
                try:
                    self.llm = llama_cpp.Llama(**kw)
                    if label != "as planned":
                        notes.append(f"Loaded {label} (the faster settings failed: {str(last_err)[:150]}).")
                    kwargs = kw
                    break
                except Exception as e:
                    last_err = e
                    gc.collect()
            if self.llm is None:
                raise RuntimeError(f"Failed to load the model: {last_err}. The file may be corrupted or use an "
                                   "architecture your llama-cpp-python version doesn't support yet "
                                   "(try updating it: see README).")
            self.model_path = str(p)
            used_kv = kv_type if "type_k" in kwargs else "f16"
            self.info = {
                "path": str(p), "name": p.name, "n_ctx": n_ctx, "kv_type": used_kv,
                "gpu_layers": kwargs.get("n_gpu_layers", 0), "gpu_name": plan["gpu_name"] if kwargs.get("n_gpu_layers") else None,
                "flash_attn": kwargs.get("flash_attn", False), "threads": threads,
                "file_size": plan["file_size"], "kv_bytes": plan["kv_bytes"] if used_kv == kv_type else
                int(plan["kv_bytes"] * 2 / {"f16": 2, "q8_0": 34 / 32, "q4_0": 18 / 32}[kv_type]),
                "ram_need": plan["ram_need"], "load_seconds": round(time.time() - t0, 1),
                "quant": plan["meta"].get("quant"), "architecture": plan["meta"].get("architecture"),
                "notes": notes, "mmap": True,
            }
            return self.info
        finally:
            self.loading = False

    def unload(self) -> bool:
        if self.llm is None:
            return False
        self._stop.set()
        with self._lock:  # wait for any running generation to stop
            llm, self.llm = self.llm, None
            try:
                llm.close()
            except Exception:
                pass
            del llm
            self.model_path = None
            self.info = {}
            self._stop.clear()
        gc.collect()
        return True

    # ---- chat
    def stop(self):
        self._stop.set()
        try:
            from .agent import approvals
            approvals.cancel_all()
        except Exception:
            pass

    def _count_tokens(self, text: str) -> int:
        try:
            return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))
        except Exception:
            return len(text) // 3

    def _fit_messages(self, messages: list[dict], max_tokens: int) -> tuple[list[dict], int, bool]:
        """Drop the oldest turns (keeping the system prompt) so the prompt fits the context window."""
        n_ctx = self.info["n_ctx"]
        counts = [self._count_tokens(m["content"]) + 8 for m in messages]
        system = [i for i, m in enumerate(messages) if m["role"] == "system"]
        keep = list(range(len(messages)))
        trimmed = False
        budget = n_ctx - max_tokens
        while sum(counts[i] for i in keep) > budget:
            removable = [i for i in keep if i not in system and i != keep[-1]]
            if not removable:
                break
            keep.remove(removable[0])
            trimmed = True
        total = sum(counts[i] for i in keep)
        return [messages[i] for i in keep], total, trimmed

    def chat_stream(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024,
                    top_p: float = 0.95, repeat_penalty: float = 1.1):
        """Generator of events: {"t":"token","v":...} ... {"t":"done", stats} or {"t":"error"}."""
        if self.llm is None:
            yield {"t": "error", "v": "No model loaded. Pick a model and press Load first."}
            return
        if not self._lock.acquire(timeout=1):
            yield {"t": "error", "v": "The model is busy answering another message. Press Stop or wait."}
            return
        self._stop.clear()
        self.generating = True
        try:
            n_ctx = self.info["n_ctx"]
            max_tokens = int(max(16, min(max_tokens, n_ctx // 2)))
            msgs, prompt_tokens, trimmed = self._fit_messages(messages, max_tokens)
            if prompt_tokens + 16 > n_ctx:
                yield {"t": "error", "v": f"Your message is too long for the context window ({n_ctx} tokens). "
                                          "Increase the context length in Model Options and reload, or shorten it."}
                return
            max_tokens = min(max_tokens, n_ctx - prompt_tokens)
            if trimmed:
                yield {"t": "info", "v": "Older messages were left out so the conversation fits the context window."}
            t_start = time.time()
            t_first = None
            n = 0
            finish = "stop"
            stream = self._create_stream(msgs, temperature, max_tokens, top_p, repeat_penalty)
            try:
                for chunk in stream:
                    if self._stop.is_set():
                        finish = "stopped"
                        break
                    choice = chunk["choices"][0]
                    delta = choice.get("delta", {}).get("content")
                    if delta:
                        if t_first is None:
                            t_first = time.time()
                        n += 1
                        if n >= 4:  # live speed for the sidebar monitor
                            self.last_tps = (n - 1) / max(time.time() - t_first, 1e-6)
                        yield {"t": "token", "v": delta}
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
            finally:
                try:
                    stream.close()
                except Exception:
                    pass
            t_end = time.time()
            gen_time = (t_end - t_first) if t_first else 0
            tps = (n - 1) / gen_time if n > 1 and gen_time > 0 else 0.0
            self.last_tps = round(tps, 2)
            self.last_stats = {
                "tokens": n, "tps": round(tps, 2), "seconds": round(t_end - t_start, 2),
                "first_token_s": round((t_first - t_start), 2) if t_first else None,
                "prompt_tokens": prompt_tokens, "finish": finish,
            }
            yield {"t": "done", "v": self.last_stats}
        except Exception as e:
            yield {"t": "error", "v": f"Generation failed: {e}"}
        finally:
            self.generating = False
            self._lock.release()

    def agent_stream(self, messages: list[dict], temperature: float = 0.4, max_tokens: int = 2048,
                     top_p: float = 0.95, repeat_penalty: float = 1.05):
        """Like chat_stream, but the model can call file/terminal tools (see agent.py)."""
        from . import agent

        if self.llm is None:
            yield {"t": "error", "v": "No model loaded. Pick a model and press Load first."}
            return
        if not self._lock.acquire(timeout=1):
            yield {"t": "error", "v": "The model is busy answering another message. Press Stop or wait."}
            return
        self._stop.clear()
        self.generating = True
        try:
            user_sys = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
            rest = [m for m in messages if m["role"] != "system"]
            msgs = [{"role": "system", "content": agent.system_prompt(user_sys)}] + agent.history_to_messages(rest)
            n_ctx = self.info["n_ctx"]
            max_tokens = int(max(64, min(max_tokens, n_ctx // 2)))
            t_start = time.time()
            n_total, gen_time, finish = 0, 0.0, "stop"
            for _step in range(agent.MAX_STEPS):
                fitted, prompt_tokens, trimmed = self._fit_messages(msgs, max_tokens)
                if prompt_tokens + 32 > n_ctx:
                    yield {"t": "error", "v": f"The conversation no longer fits the context window ({n_ctx} tokens). "
                                              "Start a new chat or load the model with a larger context."}
                    return
                if trimmed:
                    yield {"t": "info", "v": "Older messages were left out so the conversation fits the context window."}
                buf, call = "", None
                t_first = None
                stream = self._create_stream(fitted, temperature, min(max_tokens, n_ctx - prompt_tokens), top_p,
                                             repeat_penalty)
                try:
                    for chunk in stream:
                        if self._stop.is_set():
                            finish = "stopped"
                            break
                        choice = chunk["choices"][0]
                        delta = choice.get("delta", {}).get("content")
                        if delta:
                            t_first = t_first or time.time()
                            n_total += 1
                            buf += delta
                            yield {"t": "token", "v": delta}
                            if "<tool" in buf:
                                m, call = agent.find_tool_call(buf)
                                if call:
                                    buf = buf[:m.end()]
                                    break
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                finally:
                    try:
                        stream.close()
                    except Exception:
                        pass
                if t_first:
                    gen_time += time.time() - t_first
                    self.last_tps = n_total / gen_time if gen_time > 0 else 0
                if not call or self._stop.is_set():
                    break
                # ---- run the tool
                decision, reason = agent.decide(call)
                info = {"id": call["id"], "name": call["name"], "decision": decision,
                        "protected": bool(call.get("protected")), **agent.describe(call)}
                if decision == "ask":
                    agent.approvals.request(call["id"])
                    yield {"t": "approval", "v": {**info, "reason": reason}}
                    ans = agent.approvals.wait(call["id"], self._stop)
                    if ans.get("approve") and ans.get("always") and not call.get("protected"):
                        agent.allow_always(call["name"])
                    decision = "allow" if ans.get("approve") else "deny"
                    reason = "" if ans.get("approve") else (
                        "Stopped." if self._stop.is_set() else "The user denied this action.")
                else:
                    yield {"t": "tool", "v": {**info, "reason": reason}}
                if decision == "allow":
                    status, text = agent.execute(call)
                else:
                    status, text = "denied", reason or "Denied."
                yield {"t": "tool_done", "v": {"id": call["id"], "status": status}}
                yield {"t": "token", "v": agent.result_tag(status, text)}
                msgs.append({"role": "assistant", "content": buf})
                msgs.append({"role": "user", "content": f"[Tool result: {status}]\n{text}"})
                if self._stop.is_set():
                    finish = "stopped"
                    break
            else:
                yield {"t": "info", "v": f"Stopped after {agent.MAX_STEPS} tool steps."}
            self.last_stats = {"tokens": n_total, "tps": round(self.last_tps, 2),
                               "seconds": round(time.time() - t_start, 2), "finish": finish}
            yield {"t": "done", "v": self.last_stats}
        except Exception as e:
            yield {"t": "error", "v": f"Agent failed: {e}"}
        finally:
            self.generating = False
            self._lock.release()

    def _create_stream(self, msgs, temperature, max_tokens, top_p, repeat_penalty):
        kw = dict(messages=msgs, stream=True, temperature=float(temperature), max_tokens=max_tokens,
                  top_p=float(top_p), repeat_penalty=float(repeat_penalty))
        try:
            gen = self.llm.create_chat_completion(**kw)
            first = next(gen)
        except StopIteration:
            return iter(())
        except Exception as e:
            # Some GGUF chat templates use Jinja features llama-cpp-python can't render; fall back to ChatML
            if "template" in str(e).lower() or e.__class__.__module__.startswith("jinja2"):
                self.llm.chat_handler = None
                self.llm.chat_format = "chatml"
                self.llm._chat_handlers = {}
                gen = self.llm.create_chat_completion(**kw)
                first = next(gen)
            else:
                raise

        def chain():
            yield first
            yield from gen

        c = chain()
        return c

    # ---- stats
    def stats(self) -> dict:
        proc = psutil.Process(os.getpid())
        try:
            rss = proc.memory_info().rss
        except psutil.Error:
            rss = 0
        vm = psutil.virtual_memory()
        return {
            "ram_total": vm.total, "ram_available": vm.available, "ram_used": vm.total - vm.available,
            "ram_percent": vm.percent, "app_rss": rss,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "model": self.info or None, "loading": self.loading, "generating": self.generating,
            "last_tps": round(self.last_tps, 2), "last_stats": self.last_stats,
        }


engine = Engine()
