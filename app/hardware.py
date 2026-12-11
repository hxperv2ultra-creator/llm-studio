"""Hardware detection, RAM estimates and model-size recommendations."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

import psutil

from .config import GB, MB
from .gguf_meta import BPW

KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

_static_cache: dict | None = None
_gpu_cache: tuple[float, list] = (0.0, [])


def _run(cmd: list[str], timeout: float = 4) -> str:
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW on Windows
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags)
        return out.stdout if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu_name() -> str:
    system = platform.system()
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if name:
            return name
    return platform.processor() or platform.machine() or "Unknown CPU"


def _backend_info() -> dict:
    try:
        import llama_cpp

        supports = bool(llama_cpp.llama_supports_gpu_offload())
        version = getattr(llama_cpp, "__version__", "?")
        return {"llama_cpp_installed": True, "gpu_offload_supported": supports, "llama_cpp_version": version}
    except Exception as e:  # import error -> app still runs, chat disabled
        return {"llama_cpp_installed": False, "gpu_offload_supported": False,
                "llama_cpp_version": None, "llama_cpp_error": str(e)}


def _detect_gpus() -> list[dict]:
    """Returns list of {name, vendor, vram_total, vram_free, unified}. Cached for 5 s."""
    global _gpu_cache
    now = time.time()
    if now - _gpu_cache[0] < 5:
        return _gpu_cache[1]
    gpus: list[dict] = []

    # NVIDIA (Windows + Linux)
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 3:
                try:
                    gpus.append({"name": parts[0], "vendor": "NVIDIA", "vram_total": int(float(parts[1])) * MB,
                                 "vram_free": int(float(parts[2])) * MB, "unified": False})
                except ValueError:
                    pass

    system = platform.system()
    # Apple Silicon: GPU shares system memory (unified); Metal can use ~2/3 of it
    if system == "Darwin" and platform.machine() == "arm64":
        vm = psutil.virtual_memory()
        gpus.append({"name": "Apple Silicon GPU (Metal)", "vendor": "Apple", "vram_total": int(vm.total * 0.67),
                     "vram_free": int(min(vm.available, vm.total * 0.67)), "unified": True})

    # AMD on Linux via sysfs
    if system == "Linux" and not gpus:
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
            tot = card / "device" / "mem_info_vram_total"
            used = card / "device" / "mem_info_vram_used"
            if tot.exists():
                try:
                    t = int(tot.read_text().strip())
                    u = int(used.read_text().strip()) if used.exists() else 0
                    if t > 512 * MB:
                        gpus.append({"name": f"AMD GPU ({card.name})", "vendor": "AMD", "vram_total": t,
                                     "vram_free": max(t - u, 0), "unified": False})
                except (OSError, ValueError):
                    pass

    # Windows: list other GPUs by name (VRAM from WMI is unreliable, so report 0)
    if system == "Windows" and not gpus:
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"], timeout=6)
        for name in out.strip().splitlines():
            name = name.strip()
            if name and not re.search(r"basic display|remote|virtual", name, re.I):
                gpus.append({"name": name, "vendor": "Other", "vram_total": 0, "vram_free": 0, "unified": False})

    _gpu_cache = (now, gpus)
    return gpus


def static_info() -> dict:
    global _static_cache
    if _static_cache is None:
        _static_cache = {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_name": _cpu_name(),
            "cpu_physical": psutil.cpu_count(logical=False) or psutil.cpu_count() or 1,
            "cpu_logical": psutil.cpu_count(logical=True) or 1,
            **_backend_info(),
        }
    return _static_cache


def usable_gpu() -> dict | None:
    """The GPU that llama.cpp can actually use (needs a GPU-enabled build)."""
    info = static_info()
    if not info["gpu_offload_supported"]:
        return None
    gpus = [g for g in _detect_gpus() if g["vram_total"] > 0]
    if not gpus:
        return None
    return max(gpus, key=lambda g: g["vram_free"])


def memory_budget() -> dict:
    """How many bytes we can safely give a model right now."""
    vm = psutil.virtual_memory()
    gpu = usable_gpu()
    ram_budget = max(int(vm.available * 0.9) - 512 * MB, 256 * MB)
    vram_budget = 0
    if gpu and not gpu["unified"]:
        vram_budget = max(int(gpu["vram_free"] * 0.9) - 300 * MB, 0)
    if gpu and gpu["unified"]:
        ram_budget = min(ram_budget, gpu["vram_total"])
    return {"ram": ram_budget, "vram": vram_budget, "total": ram_budget + vram_budget}


# ---------------------------------------------------------------- estimates

def estimate_kv_bytes(meta: dict | None, n_ctx: int, kv_type: str, params_b: float | None = None) -> int:
    per_elem = KV_BYTES.get(kv_type, 2.0)
    if meta and meta.get("kv_heads_total"):
        per_token = meta["kv_heads_total"] * (meta["head_dim"] + meta["v_dim"])
        return int(per_token * n_ctx * per_elem)
    # heuristic when only parameter count is known (~16 MB per 1k ctx per billion params at f16)
    pb = params_b or 7
    return int(pb * 8 * MB * (n_ctx / 1024) * per_elem)


def estimate_overhead(meta: dict | None, n_ctx: int) -> int:
    n_vocab = (meta or {}).get("n_vocab", 64000)
    n_embd = (meta or {}).get("n_embd", 4096)
    # compute buffers: logits for one batch + activations + llama.cpp bookkeeping
    return int(250 * MB + n_vocab * 512 * 4 + n_embd * min(n_ctx, 4096) * 8)


def plan_memory(meta: dict, file_size: int, n_ctx: int, kv_type: str, gpu_mode: str = "auto") -> dict:
    """Decide GPU layer split and compute RAM/VRAM needs for loading a model."""
    kv = estimate_kv_bytes(meta, n_ctx, kv_type)
    overhead = estimate_overhead(meta, n_ctx)
    budget = memory_budget()
    gpu = usable_gpu() if gpu_mode != "off" else None
    n_layer = max(meta.get("n_layer") or 1, 1)

    gpu_layers = 0
    gpu_frac = 0.0
    if gpu:
        if gpu["unified"]:
            gpu_layers, gpu_frac = -1, 1.0  # Metal: offload everything, memory is shared anyway
        else:
            per_layer = (file_size + kv) / n_layer
            fit_layers = int(budget["vram"] // per_layer) if per_layer else 0
            if fit_layers >= n_layer:
                gpu_layers, gpu_frac = -1, 1.0
            elif fit_layers > 0:
                gpu_layers, gpu_frac = fit_layers, fit_layers / n_layer

    if gpu and gpu["unified"]:
        ram_need = file_size + kv + overhead
        vram_need = 0
    else:
        vram_need = int((file_size + kv) * gpu_frac)
        ram_need = int((file_size + kv) * (1 - gpu_frac)) + overhead

    vm = psutil.virtual_memory()
    fits_now = ram_need <= budget["ram"]
    fits_total = ram_need <= vm.total * 0.85
    return {
        "file_size": file_size,
        "kv_bytes": kv,
        "overhead_bytes": overhead,
        "ram_need": ram_need,
        "vram_need": vram_need,
        "gpu_layers": gpu_layers,
        "gpu_name": gpu["name"] if gpu else None,
        "ram_available": vm.available,
        "ram_total": vm.total,
        "ram_budget": budget["ram"],
        "fits_now": fits_now,
        "fits_total": fits_total,
    }


def estimate_need_for_params(params_b: float, quant: str, n_ctx: int = 4096, kv_type: str = "q8_0") -> int:
    """Rough total memory need for a model we haven't downloaded yet."""
    weights = params_b * 1e9 * BPW.get(quant, 4.85) / 8
    kv = estimate_kv_bytes(None, n_ctx, kv_type, params_b)
    return int(weights + kv + 450 * MB)


def fit_label(need: int, budget_total: int) -> str:
    if need <= budget_total * 0.75:
        return "great"
    if need <= budget_total:
        return "tight"
    return "too_large"


AUTO_QUANT_ORDER = ["Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XS"]


def choose_quant(sizes: dict[str, int], budget_total: int, extra: int = 0) -> str | None:
    """Pick the best quant from {quant: bytes}: high quality when there's lots of room,
    Q4_K_M as the sweet spot, smaller ones only when needed."""
    def need(q):
        return sizes[q] + extra

    if "Q5_K_M" in sizes and need("Q5_K_M") <= budget_total * 0.6:
        return "Q5_K_M"
    for q in ["Q4_K_M", "IQ4_XS", "Q4_K_S", "Q4_0"]:
        if q in sizes and need(q) <= budget_total * 0.9:
            return q
    for q in ["Q3_K_M", "IQ3_M", "IQ3_XS", "Q3_K_S", "Q3_K_L"]:
        if q in sizes and need(q) <= budget_total:
            return q
    for q in ["Q4_K_M", "IQ4_XS", "Q3_K_M", "IQ3_XS", "Q5_K_M", "Q6_K", "Q8_0"]:
        if q in sizes:
            return q
    return next(iter(sizes), None)


# ---------------------------------------------------------------- huge models

HUGE_QUANT_ORDER = ["Q4_K_M", "IQ4_XS", "Q4_K_S", "Q3_K_L", "Q3_K_M", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS",
                    "Q2_K", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"]


def choose_quant_huge(sizes: dict[str, int], budget_total: int, extra: int = 0) -> tuple[str | None, str]:
    """Best quality that fits in RAM(+VRAM); otherwise the smallest file, streamed from disk.
    Returns (quant, mode) where mode is "ram" or "disk"."""
    if not sizes:
        return None, "ram"
    order = []
    if "Q5_K_M" in sizes and sizes["Q5_K_M"] + extra <= budget_total * 0.6:
        order.append("Q5_K_M")
    order += [q for q in HUGE_QUANT_ORDER if q in sizes]
    order += sorted((q for q in sizes if q not in order and q not in ("F16", "BF16", "F32")),
                    key=lambda q: -sizes[q])
    for q in order:
        if sizes[q] + extra <= budget_total * 0.9:
            return q, "ram"
    # nothing fits: stream from disk. Avoid 1-bit (big quality loss) unless it's all there is.
    for q in ("IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"):
        if q in sizes:
            return q, "disk"
    return min(sizes, key=sizes.get), "disk"


def fit_label_huge(need: int, budget_total: int) -> str:
    if need <= budget_total:
        return fit_label(need, budget_total)
    if need <= budget_total * 2.5:
        return "disk"  # runs via mmap streaming from the SSD, very slowly
    return "too_large"


def estimate_tps(active_b: float, quant: str, file_bytes: int, need: int) -> float:
    """Very rough generation speed: memory bandwidth / bytes read per token."""
    budget = memory_budget()
    gpu = usable_gpu()
    per_tok = active_b * 1e9 * BPW.get(quant, 4.85) / 8
    unified = bool(gpu and gpu["unified"])
    cpu_bw = 90e9 if unified else 25e9
    gpu_frac = min(1.0, budget["vram"] / file_bytes) if (gpu and not unified and file_bytes) else 0.0
    in_mem = min(1.0, budget["total"] / need) if need else 1.0
    t = (per_tok * gpu_frac / 250e9 + per_tok * (1 - gpu_frac) * in_mem / cpu_bw
         + per_tok * (1 - in_mem) / 1.0e9)  # SSD streaming for whatever doesn't fit
    return round(1 / t, 1) if t > 0 else 0.0


def hardware_report() -> dict:
    info = static_info()
    vm = psutil.virtual_memory()
    gpus = _detect_gpus()
    budget = memory_budget()
    gpu = usable_gpu()

    # Recommend the biggest model class that fits comfortably at Q4_K_M
    sizes = [1.5, 3, 4, 7, 8, 12, 14, 24, 32, 70]
    best = None
    for s in sizes:
        if estimate_need_for_params(s, "Q4_K_M") <= budget["total"] * 0.85:
            best = s
    if best is None:
        preset, best_size = "ultralight", 1.5 if estimate_need_for_params(1.5, "Q3_K_M") <= budget["total"] else 0.5
    else:
        best_size = best
        preset = "high" if estimate_need_for_params(best, "Q5_K_M") <= budget["total"] * 0.6 else "balanced"
    if best_size and estimate_need_for_params(best_size, "Q4_K_M", 8192) <= budget["total"] * 0.8:
        ctx = 8192
    elif budget["total"] > 3 * GB:
        ctx = 4096
    else:
        ctx = 2048

    backend = "CPU"
    if info["gpu_offload_supported"]:
        backend = "Metal" if any(g["vendor"] == "Apple" for g in gpus) else ("CUDA/GPU" if gpu else "GPU build (no GPU found)")
    tips = []
    if any(g["vendor"] == "NVIDIA" for g in gpus) and not info["gpu_offload_supported"]:
        tips.append("An NVIDIA GPU was found, but the installed llama-cpp-python is CPU-only. "
                    "See README → 'Use my NVIDIA GPU' for a 3-10x speed-up.")
    if not info["llama_cpp_installed"]:
        tips.append("llama-cpp-python is not installed or failed to load, so chatting is disabled. "
                    "Re-run the start script. Error: " + str(info.get("llama_cpp_error", ""))[:300])

    return {
        **info,
        "ram_total": vm.total,
        "ram_available": vm.available,
        "ram_used_percent": vm.percent,
        "gpus": gpus,
        "usable_gpu": gpu,
        "backend": backend,
        "budget": budget,
        "recommendation": {
            "max_params_b": best_size,
            "preset": preset,
            "quant": {"ultralight": "Q3_K_M", "balanced": "Q4_K_M", "high": "Q5_K_M"}[preset],
            "context": ctx,
            "kv_cache": "q8_0",
        },
        "tips": tips,
    }
