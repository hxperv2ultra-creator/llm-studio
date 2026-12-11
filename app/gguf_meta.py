"""Tiny, dependency-free GGUF header reader.

Reads model metadata (architecture, layer count, attention heads, quantization
type, parameter count) straight from a .gguf file header without loading the
weights. Used to estimate RAM before loading and to verify downloads.
"""
from __future__ import annotations

import os
import re
import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"

# value type ids from the GGUF spec
_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_STRING, _ARRAY = 8, 9

# llama.cpp "file type" enum -> readable quant name
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE",
}

# ggml tensor type id -> (block size, bytes per block); used for param counting only
# (we count elements, so only dims matter; kept for completeness of parsing)

# Approximate bits-per-weight for each quant type (incl. block scales).
BPW = {
    "IQ1_S": 1.6, "IQ1_M": 1.8, "IQ2_XXS": 2.1, "IQ2_XS": 2.3, "IQ2_S": 2.5, "IQ2_M": 2.7,
    "Q2_K_S": 2.9, "Q2_K": 3.0, "IQ3_XXS": 3.1, "IQ3_XS": 3.3, "IQ3_S": 3.5, "IQ3_M": 3.7,
    "Q3_K_S": 3.5, "Q3_K_M": 3.9, "Q3_K_L": 4.3, "IQ4_XS": 4.3, "IQ4_NL": 4.5,
    "Q4_0": 4.55, "Q4_1": 5.0, "Q4_K_S": 4.6, "Q4_K_M": 4.85, "Q5_0": 5.5, "Q5_1": 6.0,
    "Q5_K_S": 5.55, "Q5_K_M": 5.7, "Q6_K": 6.6, "Q8_0": 8.5, "F16": 16.0, "BF16": 16.0,
    "F32": 32.0, "MXFP4_MOE": 4.25, "TQ1_0": 1.7, "TQ2_0": 2.1,
}

HIGH_PRECISION = {"F32", "F16", "BF16", "Q8_0"}

_QUANT_RE = re.compile(
    r"(?i)(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|NL|S|M)|Q[2-8]_K(?:_(?:XL|S|M|L))?|"
    r"Q[4-8]_[01]|BF16|F16|F32|FP16|MXFP4(?:_MOE)?|TQ[12]_0))(?=[-_.]|$)"
)
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)


def quant_from_filename(name: str) -> str | None:
    """'Qwen2.5-7B-Instruct-Q4_K_M.gguf' -> 'Q4_K_M'."""
    base = os.path.basename(name)
    base = _SPLIT_RE.sub(".gguf", base)
    matches = _QUANT_RE.findall(base)
    if not matches:
        return None
    q = matches[-1].upper().replace("UD-", "")
    if q == "FP16":
        q = "F16"
    return q


def split_info(name: str) -> tuple[int, int] | None:
    m = _SPLIT_RE.search(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


class GGUFError(Exception):
    pass


class _Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("Unexpected end of file (the file may be incomplete or corrupted).")
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 50_000_000:
            raise GGUFError("Corrupted GGUF string length.")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype: int, keep_arrays: bool):
        if vtype in _SCALAR:
            fmt, size = _SCALAR[vtype]
            return struct.unpack(fmt, self.read(size))[0]
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            itype = self.u32()
            count = self.u64()
            if itype in _SCALAR:
                fmt, size = _SCALAR[itype]
                if keep_arrays and count <= 4096:
                    data = self.read(size * count)
                    return list(struct.unpack("<" + fmt[1] * count, data))
                self.f.seek(size * count, os.SEEK_CUR)
                return {"_array_len": count}
            if itype == _STRING:
                for _ in range(count):
                    n = self.u64()
                    self.f.seek(n, os.SEEK_CUR)
                return {"_array_len": count}
            # nested arrays are not used by llama.cpp metadata we care about
            for _ in range(count):
                self.value(itype, False)
            return {"_array_len": count}
        raise GGUFError(f"Unknown GGUF value type {vtype}.")


def read_gguf(path: str | os.PathLike) -> dict:
    """Return metadata dict plus derived fields. Raises GGUFError on bad files."""
    path = Path(path)
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f)
        if r.read(4) != GGUF_MAGIC:
            raise GGUFError("Not a GGUF file (bad magic header).")
        version = r.u32()
        if version < 2:
            raise GGUFError(f"GGUF version {version} is too old; please re-download a newer conversion.")
        n_tensors = r.u64()
        n_kv = r.u64()
        if n_kv > 100_000 or n_tensors > 1_000_000:
            raise GGUFError("Corrupted GGUF header.")
        meta: dict = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            meta[key] = r.value(vtype, keep_arrays=key.endswith(("head_count_kv", "head_count")))
        n_params = 0
        max_end = 0
        for _ in range(n_tensors):
            r.string()  # name
            n_dims = r.u32()
            elems = 1
            for _ in range(n_dims):
                elems *= r.u64()
            r.u32()  # ggml type
            offset = r.u64()
            n_params += elems
            max_end = max(max_end, offset)
        header_end = f.tell()

    arch = meta.get("general.architecture", "unknown")
    ftype = meta.get("general.file_type")
    quant = FILE_TYPES.get(ftype) if isinstance(ftype, int) else None
    quant = quant or quant_from_filename(path.name)

    def g(k, default=None):
        return meta.get(f"{arch}.{k}", default)

    n_layer = g("block_count", 0) or 0
    n_embd = g("embedding_length", 0) or 0
    n_head = g("attention.head_count", 0) or 0
    n_head_kv = g("attention.head_count_kv", n_head) or n_head
    if isinstance(n_head, list):
        n_head = max(n_head) if n_head else 0
    head_dim = g("attention.key_length") or (n_embd // n_head if n_head else 128)
    v_dim = g("attention.value_length") or head_dim
    if isinstance(n_head_kv, list):
        kv_heads_total = sum(n_head_kv)  # per-layer values
    elif isinstance(n_head_kv, dict):
        kv_heads_total = n_layer * (n_head or 8)
    else:
        kv_heads_total = n_layer * (n_head_kv or 0)

    vocab = meta.get("tokenizer.ggml.tokens", {})
    n_vocab = vocab.get("_array_len", 32000) if isinstance(vocab, dict) else 32000
    split = split_info(path.name)

    return {
        "path": str(path),
        "file_size": file_size,
        "version": version,
        "architecture": arch,
        "name": meta.get("general.name") or path.stem,
        "size_label": meta.get("general.size_label"),
        "quant": quant,
        "n_params": n_params,
        "n_tensors": n_tensors,
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_vocab": n_vocab,
        "kv_heads_total": kv_heads_total,
        "head_dim": head_dim,
        "v_dim": v_dim,
        "context_length": g("context_length", 4096),
        "has_chat_template": "tokenizer.chat_template" in meta,
        "header_end": header_end,
        "max_tensor_offset": max_end,
        "split": split,
    }


def total_size_with_splits(path: str | os.PathLike) -> int:
    """Size of a model, including all shards if it's a split GGUF."""
    p = Path(path)
    info = split_info(p.name)
    if not info:
        return p.stat().st_size
    _, total = info
    total_size = 0
    for i in range(1, total + 1):
        part = p.with_name(_SPLIT_RE.sub(f"-{i:05d}-of-{total:05d}.gguf", p.name))
        if part.exists():
            total_size += part.stat().st_size
    return total_size


def verify_gguf(path: str | os.PathLike) -> dict:
    """Light integrity check: header parses and file is large enough to hold all tensors."""
    info = read_gguf(path)
    if info["n_tensors"] == 0 and not info["split"]:
        raise GGUFError("GGUF file contains no tensors.")
    # tensor data starts after header (aligned); the last tensor starts at max_tensor_offset
    if info["file_size"] < info["header_end"] + info["max_tensor_offset"]:
        raise GGUFError("GGUF file is truncated (download incomplete?).")
    return info
