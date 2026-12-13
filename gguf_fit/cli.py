"""Command line: ``gguf-fit MODEL.gguf [--vram 8G] [--ctx 8192] ...``"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys

from . import __version__
from .estimate import CACHE_TYPE_BYTES, MIB, Settings, estimate, kv_bytes_per_token, max_ctx, max_ngl, profile
from .reader import GGUFError, read_gguf

_SIZE_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([kmgt]?)(i?b?)\s*$", re.IGNORECASE)


def parse_size(text: str) -> float:
    """Parse '8G', '7.5GiB', '8192M', '8192' (MiB) into bytes. Units are binary."""
    m = _SIZE_RE.match(text)
    if not m:
        raise argparse.ArgumentTypeError(f"cannot read size {text!r}; try 8G or 8192M")
    value = float(m.group(1))
    unit = m.group(2).lower() or "m"
    power = {"k": 1, "m": 2, "g": 3, "t": 4}[unit]
    return value * 1024**power


def query_nvidia_smi() -> tuple[float, float] | None:
    """(total, free) bytes of the first NVIDIA GPU, or None."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[0] if out.strip() else ""
    try:
        total, free = (float(x) for x in first.split(","))
    except ValueError:
        return None
    return total * MIB, free * MIB


def _fmt(nbytes: float) -> str:
    if nbytes >= 1024 * MIB:
        return f"{nbytes / (1024 * MIB):.2f} GiB"
    return f"{nbytes / MIB:.0f} MiB"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gguf-fit",
        description="Estimate whether a GGUF model fits your GPU with llama.cpp, and which -ngl / context to use.",
    )
    ap.add_argument("model", help="path to a .gguf file (for split models, the first part)")
    ap.add_argument("--vram", type=parse_size, help="GPU memory budget, e.g. 8G or 7600M (default: free memory reported by nvidia-smi)")
    ap.add_argument("--ctx", "-c", type=int, default=8192, help="context size (llama.cpp --ctx-size), default 8192")
    ap.add_argument("--cache-type-k", "-ctk", default="f16", choices=sorted(CACHE_TYPE_BYTES), help="K cache type, default f16")
    ap.add_argument("--cache-type-v", "-ctv", default=None, choices=sorted(CACHE_TYPE_BYTES), help="V cache type, default same as K")
    ap.add_argument("--parallel", "-np", type=int, default=1, help="parallel sequences (llama-server --parallel), default 1")
    ap.add_argument("--ubatch", "-ub", type=int, default=512, help="micro-batch size (--ubatch-size), default 512")
    ap.add_argument("--swa-full", action="store_true", help="full-size cache for sliding-window layers (llama.cpp --swa-full)")
    ap.add_argument("--overhead", type=float, default=350.0, metavar="MIB", help="CUDA context and misc. overhead in MiB, default 350")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON")
    ap.add_argument("--version", action="version", version=f"gguf-fit {__version__}")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings(
            ctx=args.ctx,
            cache_type_k=args.cache_type_k,
            cache_type_v=args.cache_type_v or args.cache_type_k,
            n_seq=args.parallel,
            n_ubatch=args.ubatch,
            swa_full=args.swa_full,
            overhead_mib=args.overhead,
        )
        p = profile(read_gguf(args.model))
    except (OSError, GGUFError, ValueError) as exc:
        print(f"gguf-fit: {exc}", file=sys.stderr)
        return 2

    budget = args.vram
    budget_source = "--vram"
    if budget is None:
        smi = query_nvidia_smi()
        if smi:
            budget, budget_source = smi[1], "nvidia-smi free memory"

    full = estimate(p, settings)
    ngl = max_ngl(p, settings, budget) if budget else None
    ctx_cap = max_ctx(p, settings, budget) if budget else None
    fits = budget is not None and full.total <= budget

    if args.json:
        print(json.dumps({
            "model": p.name,
            "architecture": p.architecture,
            "file_size_mib": round(p.file_size / MIB, 1),
            "layers": p.n_layer,
            "context_train": p.ctx_train,
            "settings": settings.__dict__,
            "full_offload": full.as_mib(),
            "budget_mib": round(budget / MIB, 1) if budget else None,
            "budget_source": budget_source if budget else None,
            "fits_fully": fits if budget else None,
            "max_ngl": ngl,
            "max_ctx_full_offload": ctx_cap,
            "kv_bytes_per_token": round(kv_bytes_per_token(p, settings), 1),
            "notes": p.notes,
        }, indent=2))
        return 0

    s = settings
    print(f"{p.name}  ({p.architecture}, {p.n_layer} layers, file {_fmt(p.file_size)}, trained ctx {p.ctx_train or '?'})")
    print(f"settings: ctx {s.ctx}, cache K/V {s.cache_type_k}/{s.cache_type_v}, parallel {s.n_seq}, ubatch {s.n_ubatch}")
    print()
    print(f"GPU memory with everything offloaded (-ngl {p.n_gpu_layers_max}):")
    rows = [
        ("weights", full.weights),
        ("KV cache", full.kv),
        ("recurrent state", full.recurrent),
        ("compute buffer", full.compute),
        ("overhead", full.overhead),
    ]
    for label, value in rows:
        if value:
            print(f"  {label:<16}{_fmt(value):>12}")
    print(f"  {'total':<16}{_fmt(full.total):>12}")
    per_tok = kv_bytes_per_token(p, settings)
    if per_tok:
        print(f"  each extra 1K context adds {_fmt(per_tok * 1024)} of KV cache")
    print()

    if budget is None:
        print("No --vram given and nvidia-smi not found: pass --vram 8G to get a recommendation.")
    else:
        print(f"budget: {_fmt(budget)} ({budget_source})")
        if fits:
            print(f"  fits fully. Largest context that still fits: {ctx_cap}")
            print(f"  try: llama-server -m MODEL -ngl {p.n_gpu_layers_max} -c {s.ctx}{_kv_flags(s)}")
        elif ngl:
            part = estimate(p, settings, ngl)
            print(f"  does not fit fully; up to -ngl {ngl} of {p.n_gpu_layers_max} fits ({_fmt(part.total)}).")
            print("  the rest runs on the CPU (slower). Smaller --ctx or a q8_0/q4_0 cache frees room.")
            print(f"  try: llama-server -m MODEL -ngl {ngl} -c {s.ctx}{_kv_flags(s)}")
        else:
            print("  not even one layer fits at this context; lower --ctx or use a smaller quant.")
    for note in p.notes:
        print(f"note: {note}")
    print("These are estimates (see README for measured accuracy). Leave a few hundred MiB spare.")
    return 0


def _kv_flags(s: Settings) -> str:
    flags = ""
    if s.cache_type_k != "f16" or s.cache_type_v != "f16":
        flags += f" -ctk {s.cache_type_k} -ctv {s.cache_type_v}"
        if s.cache_type_v != "f16":
            flags += " -fa on"
    if s.n_seq != 1:
        flags += f" -np {s.n_seq}"
    return flags


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
