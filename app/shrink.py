"""Model shrinking (quantization) using llama.cpp's quantizer.

llama-cpp-python ships the same C function the `llama-quantize` tool uses
(`llama_model_quantize`), so no extra binary or compiler is needed. It runs
in a separate process so it can be cancelled and never blocks the chat.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

from .config import MB
from .gguf_meta import BPW, HIGH_PRECISION, read_gguf, total_size_with_splits
from .hardware import static_info
from .jobs import Cancelled, Job

# Targets offered in the UI (all work without an importance matrix)
SHRINK_TARGETS = [
    {"quant": "Q3_K_M", "label": "Ultra-Light", "desc": "Lowest RAM. Noticeable quality loss on small models."},
    {"quant": "IQ3_XS", "label": "Ultra-Light (IQ)", "desc": "Even smaller; best made from an F16/BF16 source."},
    {"quant": "IQ4_XS", "label": "Compact 4-bit", "desc": "Slightly smaller than Q4_K_M, similar quality."},
    {"quant": "Q4_K_M", "label": "Balanced (Recommended)", "desc": "Best quality-to-RAM ratio. ~70% smaller than F16."},
    {"quant": "Q5_K_M", "label": "High Quality", "desc": "Near-original quality, ~20% bigger than Q4_K_M."},
    {"quant": "Q6_K", "label": "Very High Quality", "desc": "Practically lossless."},
    {"quant": "Q8_0", "label": "Near-lossless", "desc": "Half the size of F16; use as a high-quality master."},
]
TARGET_QUANTS = {t["quant"] for t in SHRINK_TARGETS}


def _worker(src: str, dst: str, target: str, nthread: int, err_q) -> None:
    try:
        import ctypes

        import llama_cpp

        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = getattr(llama_cpp, f"LLAMA_FTYPE_MOSTLY_{target}")
        params.nthread = nthread
        params.allow_requantize = True
        rc = llama_cpp.llama_model_quantize(src.encode("utf-8"), dst.encode("utf-8"), ctypes.byref(params))
        if rc != 0:
            err_q.put(f"llama.cpp quantizer returned error code {rc}.")
            os._exit(2)
    except Exception as e:
        err_q.put(f"{e.__class__.__name__}: {e}")
        os._exit(3)
    os._exit(0)


def estimate_output_size(meta: dict, target: str) -> int:
    if meta.get("n_params"):
        return int(meta["n_params"] * BPW.get(target, 4.85) / 8)
    src_bpw = BPW.get(meta.get("quant") or "F16", 16)
    return int(total_size_with_splits(meta["path"]) * BPW.get(target, 4.85) / src_bpw)


def source_warning(meta: dict, target: str) -> str | None:
    src = meta.get("quant") or "unknown"
    if src in HIGH_PRECISION:
        return None
    if BPW.get(src, 99) <= BPW.get(target, 0):
        return (f"The source is already {src}, which is as small as or smaller than {target}. "
                "Shrinking it won't help.")
    return (f"The source is already quantized ({src}). Re-quantizing works but loses a bit more quality than "
            "starting from an F16/BF16/Q8_0 file. For best results, use a high-precision source.")


def output_path_for(src: Path, target: str, out_dir: Path | None = None) -> Path:
    import re

    stem = re.sub(r"-\d{5}-of-\d{5}$", "", src.stem)
    stem = re.sub(r"(?i)[-_.](f32|f16|bf16|fp16|q\d_k(_[sml])?|q\d_\d|iq\d_\w+)$", "", stem)
    return (out_dir or src.parent) / f"{stem}-{target}.gguf"


def quantize(job: Job, src: Path, dst: Path, target: str, progress_span=(0.0, 1.0)) -> dict:
    if target not in TARGET_QUANTS:
        raise RuntimeError(f"Unsupported target type {target}.")
    try:
        import llama_cpp  # noqa: F401
    except Exception as e:
        raise RuntimeError(f"llama-cpp-python is not available: {e}") from None
    meta = read_gguf(src)
    if meta.get("quant") == target:
        raise RuntimeError(f"The model is already {target}.")
    expected = estimate_output_size(meta, target)
    free = shutil.disk_usage(dst.parent).free
    if free < expected + 300 * MB:
        raise RuntimeError(f"Not enough disk space: need ~{expected / 1024**3:.1f} GB, "
                           f"have {free / 1024**3:.1f} GB.")
    if dst.exists():
        raise RuntimeError(f"Output file already exists: {dst.name}. Delete it first in 'My Models'.")

    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    job._cleanup.append(lambda: tmp.unlink(missing_ok=True))

    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    nthread = static_info()["cpu_physical"]
    proc = ctx.Process(target=_worker, args=(str(src), str(tmp), target, nthread, err_q), daemon=True)
    proc.start()
    lo, hi = progress_span
    t0 = time.time()
    try:
        while proc.is_alive():
            if job._cancel.is_set():
                proc.terminate()
                proc.join(5)
                raise Cancelled()
            size = tmp.stat().st_size if tmp.exists() else 0
            frac = min(size / expected, 0.98) if expected else 0
            job.progress = lo + (hi - lo) * frac
            job.bytes_done, job.bytes_total = size, expected
            time.sleep(0.5)
        proc.join()
    finally:
        if proc.is_alive():
            proc.kill()
    if proc.exitcode != 0:
        msg = ""
        try:
            msg = err_q.get(timeout=1)
        except Exception:
            pass
        if not msg and proc.exitcode and proc.exitcode < 0:
            msg = "The quantizer process crashed (possibly out of memory)."
        raise RuntimeError(f"Shrinking failed: {msg or 'exit code ' + str(proc.exitcode)}")
    if not tmp.exists() or tmp.stat().st_size < 1024:
        raise RuntimeError("Shrinking produced no output.")
    tmp.replace(dst)
    after = dst.stat().st_size
    before = total_size_with_splits(src)
    return {
        "path": str(dst),
        "source": str(src),
        "source_quant": meta.get("quant"),
        "target": target,
        "before_size": before,
        "after_size": after,
        "saved_percent": round(100 * (1 - after / before), 1) if before else 0,
        "seconds": round(time.time() - t0, 1),
    }
