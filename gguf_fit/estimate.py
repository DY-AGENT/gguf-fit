"""Estimate llama.cpp GPU memory use from a GGUF header.

The model follows how llama.cpp allocates memory:

* weights: the last ``ngl`` repeating layers go to the GPU; the output layer
  goes too once ``ngl`` exceeds the layer count. Token embeddings stay on the
  CPU. With tied embeddings the output layer is a copy of the embeddings.
* KV cache: allocated per offloaded attention layer. Sliding-window layers
  hold only ``n_swa * n_seq + n_ubatch`` cells (rounded up to 256) unless
  ``swa_full`` is set. Layers that reuse another layer's KV hold none.
* recurrent state (Mamba / gated delta-net layers): fixed size per sequence,
  independent of context length.
* compute buffer: dominated by the logits of one micro-batch.

Every number is an estimate. See README for measured accuracy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .reader import GGUFFile

MIB = 1024 * 1024

# bytes per element of the KV cache for each --cache-type value
CACHE_TYPE_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}

_BLOCK_RE = re.compile(r"^blk\.(\d+)\.")


@dataclass
class Settings:
    ctx: int = 8192
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    n_seq: int = 1
    n_ubatch: int = 512
    swa_full: bool = False
    overhead_mib: float = 350.0

    def __post_init__(self) -> None:
        for name in (self.cache_type_k, self.cache_type_v):
            if name not in CACHE_TYPE_BYTES:
                raise ValueError(f"unknown cache type {name!r}; choose from {', '.join(CACHE_TYPE_BYTES)}")
        if self.ctx <= 0 or self.n_seq <= 0 or self.n_ubatch <= 0:
            raise ValueError("ctx, n_seq and n_ubatch must be positive")


@dataclass
class LayerInfo:
    index: int
    weight_bytes: int = 0
    has_kv: bool = True
    is_swa: bool = False
    is_recurrent: bool = False
    k_elems: int = 0  # K elements per token
    v_elems: int = 0  # V elements per token


@dataclass
class ModelProfile:
    name: str
    architecture: str
    file_size: int
    n_layer: int
    n_embd: int
    n_vocab: int
    ctx_train: int
    n_swa: int
    layers: list[LayerInfo]
    output_bytes: int
    cpu_only_bytes: int
    ssm_state_bytes_per_seq_layer: int
    notes: list[str] = field(default_factory=list)

    @property
    def n_gpu_layers_max(self) -> int:
        """The ``-ngl`` value that offloads everything (layers + output)."""
        return self.n_layer + 1


@dataclass
class Estimate:
    ngl: int
    weights: float
    kv: float
    recurrent: float
    compute: float
    overhead: float

    @property
    def total(self) -> float:
        return self.weights + self.kv + self.recurrent + self.compute + self.overhead

    def as_mib(self) -> dict[str, float]:
        return {
            "ngl": self.ngl,
            "weights_mib": round(self.weights / MIB, 1),
            "kv_cache_mib": round(self.kv / MIB, 1),
            "recurrent_state_mib": round(self.recurrent / MIB, 1),
            "compute_buffer_mib": round(self.compute / MIB, 1),
            "overhead_mib": round(self.overhead / MIB, 1),
            "total_mib": round(self.total / MIB, 1),
        }


def _int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _per_layer(value, n_layer: int, default: int) -> list[int]:
    if isinstance(value, list):
        out = [_int(v, default) for v in value]
        return (out + [default] * n_layer)[:n_layer]
    return [_int(value, default)] * n_layer


def _swa_pattern(g: GGUFFile, n_layer: int, n_swa: int, notes: list[str]) -> list[bool]:
    pattern = g.arch_key("attention.sliding_window_pattern")
    if isinstance(pattern, list) and pattern:
        if isinstance(pattern[0], bool):
            return [bool(pattern[i]) if i < len(pattern) else False for i in range(n_layer)]
        # integer form: every Nth layer is a full-attention layer
        period = _int(pattern[0])
        if period > 0:
            return [(i + 1) % period != 0 for i in range(n_layer)]
    if isinstance(pattern, int) and pattern > 0:
        return [(i + 1) % pattern != 0 for i in range(n_layer)]
    if n_swa <= 0:
        return [False] * n_layer
    arch = g.architecture
    if arch == "gemma2":
        return [i % 2 == 0 for i in range(n_layer)]
    if arch in ("gemma3", "gemma3n"):
        return [(i + 1) % 6 != 0 for i in range(n_layer)]
    notes.append(
        f"sliding window ({n_swa}) found but no layer pattern for '{arch}'; "
        "counted every layer as full attention, so KV cache is over-estimated"
    )
    return [False] * n_layer


def profile(g: GGUFFile) -> ModelProfile:
    """Turn a GGUF header into the numbers the estimator needs."""
    notes: list[str] = []
    n_layer = _int(g.arch_key("block_count"))
    if n_layer <= 0:
        raise ValueError(f"{g.path}: no '{g.architecture}.block_count' key; not a language model?")

    n_embd = _int(g.arch_key("embedding_length"))
    n_head = _per_layer(g.arch_key("attention.head_count", 0), n_layer, 0)
    n_head_kv_raw = g.arch_key("attention.head_count_kv")
    n_head_kv = _per_layer(n_head_kv_raw if n_head_kv_raw is not None else n_head, n_layer, 0)

    head_dim_default = n_embd // max(1, max(n_head)) if n_embd and max(n_head) else 0
    key_len = _int(g.arch_key("attention.key_length"), head_dim_default)
    val_len = _int(g.arch_key("attention.value_length"), key_len)
    key_len_swa = _int(g.arch_key("attention.key_length_swa"), key_len)
    val_len_swa = _int(g.arch_key("attention.value_length_swa"), val_len)

    # MLA (DeepSeek-style): the cache stores the compressed latent + rope part
    kv_lora = _int(g.arch_key("attention.kv_lora_rank"))
    rope_dim = _int(g.arch_key("rope.dimension_count"))

    n_swa = _int(g.arch_key("attention.sliding_window"))
    swa = _swa_pattern(g, n_layer, n_swa, notes)

    interval = _int(g.arch_key("full_attention_interval"))
    shared_kv = _int(g.arch_key("attention.shared_kv_layers"))
    ssm_inner = _int(g.arch_key("ssm.inner_size"))
    ssm_state = _int(g.arch_key("ssm.state_size"))
    ssm_conv = _int(g.arch_key("ssm.conv_kernel"))
    ssm_groups = _int(g.arch_key("ssm.group_count"))

    layers = [LayerInfo(i) for i in range(n_layer)]
    output_bytes = 0
    cpu_only_bytes = 0
    has_output_weight = False
    token_embd_bytes = 0
    for t in g.tensors:
        m = _BLOCK_RE.match(t.name)
        if m:
            idx = int(m.group(1))
            if idx < n_layer:
                layers[idx].weight_bytes += t.nbytes
                continue
        if t.name.startswith("output"):
            output_bytes += t.nbytes
            if t.name == "output.weight":
                has_output_weight = True
        else:
            cpu_only_bytes += t.nbytes
            if t.name == "token_embd.weight":
                token_embd_bytes = t.nbytes
    if not has_output_weight and token_embd_bytes:
        output_bytes += token_embd_bytes
        notes.append("tied embeddings: output layer counted as a GPU copy of token_embd")

    for i, layer in enumerate(layers):
        layer.is_swa = swa[i]
        if interval > 0:
            layer.has_kv = (i + 1) % interval == 0
        if n_head_kv[i] == 0:
            layer.has_kv = False
        if shared_kv and i >= n_layer - shared_kv:
            layer.has_kv = False  # reuses an earlier layer's cache
        if not layer.has_kv and ssm_inner and ssm_state and not (shared_kv and i >= n_layer - shared_kv):
            layer.is_recurrent = True
        if layer.has_kv:
            if kv_lora:
                layer.k_elems = kv_lora + rope_dim
                layer.v_elems = 0
            elif layer.is_swa:
                layer.k_elems = n_head_kv[i] * key_len_swa
                layer.v_elems = n_head_kv[i] * val_len_swa
            else:
                layer.k_elems = n_head_kv[i] * key_len
                layer.v_elems = n_head_kv[i] * val_len

    if ssm_inner and ssm_state and max(n_head) == 0:
        # pure state-space model: no attention layers at all
        for layer in layers:
            layer.has_kv, layer.is_recurrent, layer.k_elems, layer.v_elems = False, True, 0, 0

    ssm_bytes = 0
    if ssm_inner and ssm_state:
        conv_channels = ssm_inner + 2 * ssm_groups * ssm_state
        ssm_bytes = (max(0, ssm_conv - 1) * conv_channels + ssm_inner * ssm_state) * 4

    tokens = g.metadata.get("tokenizer.ggml.tokens")
    n_vocab = _int(g.arch_key("vocab_size"), len(tokens) if tokens is not None else 0)

    return ModelProfile(
        name=str(g.metadata.get("general.name", "")) or g.path,
        architecture=g.architecture,
        file_size=g.file_size,
        n_layer=n_layer,
        n_embd=n_embd,
        n_vocab=n_vocab,
        ctx_train=_int(g.arch_key("context_length")),
        n_swa=n_swa,
        layers=layers,
        output_bytes=output_bytes,
        cpu_only_bytes=cpu_only_bytes,
        ssm_state_bytes_per_seq_layer=ssm_bytes,
        notes=notes,
    )


def _pad(x: int, n: int) -> int:
    return (x + n - 1) // n * n


def kv_cells(p: ModelProfile, s: Settings, swa_layer: bool) -> int:
    if swa_layer and p.n_swa > 0 and not s.swa_full:
        return min(s.ctx, _pad(p.n_swa * s.n_seq + s.n_ubatch, 256))
    return s.ctx


def estimate(p: ModelProfile, s: Settings, ngl: int | None = None) -> Estimate:
    """GPU memory for ``-ngl ngl`` (default: everything offloaded)."""
    if ngl is None:
        ngl = p.n_gpu_layers_max
    ngl = max(0, min(ngl, p.n_gpu_layers_max))
    n_rep = min(ngl, p.n_layer)
    gpu_layers = p.layers[p.n_layer - n_rep:] if n_rep else []

    weights = sum(layer.weight_bytes for layer in gpu_layers)
    if ngl > p.n_layer:
        weights += p.output_bytes

    bk, bv = CACHE_TYPE_BYTES[s.cache_type_k], CACHE_TYPE_BYTES[s.cache_type_v]
    kv = 0.0
    recurrent = 0.0
    for layer in gpu_layers:
        if layer.has_kv:
            cells = kv_cells(p, s, layer.is_swa)
            kv += cells * (layer.k_elems * bk + layer.v_elems * bv)
        elif layer.is_recurrent:
            recurrent += p.ssm_state_bytes_per_seq_layer * s.n_seq

    compute = 0.0
    if ngl > 0:
        compute = s.n_ubatch * (p.n_vocab + 16 * p.n_embd) * 4.0
    overhead = s.overhead_mib * MIB if ngl > 0 else 0.0
    return Estimate(ngl, float(weights), kv, recurrent, compute, overhead)


def max_ngl(p: ModelProfile, s: Settings, budget_bytes: float) -> int:
    """Largest ``-ngl`` whose estimate fits in ``budget_bytes`` (0 if none)."""
    best = 0
    for ngl in range(1, p.n_gpu_layers_max + 1):
        if estimate(p, s, ngl).total <= budget_bytes:
            best = ngl
        else:
            break
    return best


def max_ctx(p: ModelProfile, s: Settings, budget_bytes: float, step: int = 256) -> int:
    """Largest context (multiple of ``step``) that fits fully offloaded, or 0."""
    limit = p.ctx_train or 1 << 20
    lo, hi = 0, limit // step
    while lo < hi:
        mid = (lo + hi + 1) // 2
        trial = Settings(**{**s.__dict__, "ctx": mid * step})
        if estimate(p, trial).total <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo * step


def kv_bytes_per_token(p: ModelProfile, s: Settings) -> float:
    """Marginal KV bytes per extra token of context (full-attention layers)."""
    bk, bv = CACHE_TYPE_BYTES[s.cache_type_k], CACHE_TYPE_BYTES[s.cache_type_v]
    total = 0.0
    for layer in p.layers:
        if layer.has_kv and not (layer.is_swa and p.n_swa > 0 and not s.swa_full):
            total += layer.k_elems * bk + layer.v_elems * bv
    return total
