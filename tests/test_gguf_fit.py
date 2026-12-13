import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stdout

from gguf_fit import Settings, estimate, max_ctx, max_ngl, profile, read_gguf
from gguf_fit.cli import main, parse_size
from gguf_fit.estimate import MIB
from gguf_fit.reader import GGUFError

U32, I32, F32, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(vtype, value) -> bytes:
    if vtype == U32:
        return struct.pack("<I", value)
    if vtype == I32:
        return struct.pack("<i", value)
    if vtype == F32:
        return struct.pack("<f", value)
    if vtype == BOOL:
        return struct.pack("<?", value)
    if vtype == STR:
        return _s(value)
    if vtype == U64:
        return struct.pack("<Q", value)
    raise ValueError(vtype)


def write_gguf(path, kv, tensors, alignment=32):
    """kv: list of (key, type, value); arrays as (key, ARR, (item_type, items)).
    tensors: list of (name, nbytes). Data is zero-filled."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for key, vtype, value in kv:
        out += _s(key) + struct.pack("<I", vtype)
        if vtype == ARR:
            item_type, items = value
            out += struct.pack("<IQ", item_type, len(items))
            for item in items:
                out += _value(item_type, item)
        else:
            out += _value(vtype, value)
    offset = 0
    for name, nbytes in tensors:
        out += _s(name) + struct.pack("<I", 1) + struct.pack("<Q", nbytes) + struct.pack("<IQ", 0, offset)
        offset += (nbytes + alignment - 1) // alignment * alignment
    out += b"\0" * ((-len(out)) % alignment)
    out += b"\0" * offset
    with open(path, "wb") as fh:
        fh.write(out)


def llama_like(path, n_layer=4, layer_bytes=1000 * 1024, tied=False, vocab=1000, extra_kv=()):
    kv = [
        ("general.architecture", STR, "llama"),
        ("general.name", STR, "tiny"),
        ("llama.block_count", U32, n_layer),
        ("llama.context_length", U32, 4096),
        ("llama.embedding_length", U32, 256),
        ("llama.attention.head_count", U32, 8),
        ("llama.attention.head_count_kv", U32, 2),
        ("tokenizer.ggml.tokens", ARR, (STR, [f"t{i}" for i in range(vocab)])),
        *extra_kv,
    ]
    tensors = [("token_embd.weight", 512 * 1024)]
    for i in range(n_layer):
        tensors += [(f"blk.{i}.attn_q.weight", layer_bytes // 2), (f"blk.{i}.ffn_up.weight", layer_bytes // 2)]
    tensors.append(("output_norm.weight", 1024))
    if not tied:
        tensors.append(("output.weight", 512 * 1024))
    write_gguf(path, kv, tensors)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "m.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_metadata_and_tensor_sizes(self):
        llama_like(self.path)
        g = read_gguf(self.path)
        self.assertEqual(g.version, 3)
        self.assertEqual(g.architecture, "llama")
        self.assertEqual(g.metadata["llama.block_count"], 4)
        self.assertEqual(len(g.metadata["tokenizer.ggml.tokens"]), 1000)
        sizes = {t.name: t.nbytes for t in g.tensors}
        self.assertEqual(sizes["blk.0.attn_q.weight"], 500 * 1024)
        self.assertEqual(sizes["output.weight"], 512 * 1024)

    def test_long_arrays_are_skipped_but_counted(self):
        llama_like(self.path, vocab=10000)
        tokens = read_gguf(self.path).metadata["tokenizer.ggml.tokens"]
        self.assertEqual(len(tokens), 10000)

    def test_rejects_non_gguf(self):
        with open(self.path, "wb") as fh:
            fh.write(b"NOPE" + b"\0" * 64)
        with self.assertRaises(GGUFError):
            read_gguf(self.path)

    def test_rejects_truncated(self):
        with open(self.path, "wb") as fh:
            fh.write(b"GGUF" + struct.pack("<I", 3))
        with self.assertRaises(GGUFError):
            read_gguf(self.path)


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "m.gguf")

    def tearDown(self):
        self.tmp.cleanup()

    def test_kv_cache_formula(self):
        llama_like(self.path)
        p = profile(read_gguf(self.path))
        s = Settings(ctx=1024, overhead_mib=0)
        e = estimate(p, s)
        # 4 layers * 1024 cells * (2 heads * 32 dims) * 2 (K+V) * 2 bytes
        self.assertEqual(e.kv, 4 * 1024 * 64 * 2 * 2)
        q8 = estimate(p, Settings(ctx=1024, cache_type_k="q8_0", cache_type_v="q8_0", overhead_mib=0))
        self.assertAlmostEqual(q8.kv, e.kv * (34 / 32) / 2)

    def test_partial_offload_counts_last_layers_and_output(self):
        llama_like(self.path)
        p = profile(read_gguf(self.path))
        s = Settings(ctx=512)
        self.assertEqual(estimate(p, s, 0).total, 0)
        two = estimate(p, s, 2)
        self.assertEqual(two.weights, 2 * 1000 * 1024)
        full = estimate(p, s)
        self.assertEqual(full.ngl, 5)
        self.assertEqual(full.weights, 4 * 1000 * 1024 + 512 * 1024 + 1024)

    def test_tied_embeddings_copy_token_embd(self):
        llama_like(self.path, tied=True)
        p = profile(read_gguf(self.path))
        self.assertEqual(p.output_bytes, 1024 + 512 * 1024)
        self.assertTrue(any("tied" in n for n in p.notes))

    def test_sliding_window_layers_use_small_cache(self):
        extra = (
            ("llama.attention.sliding_window", U32, 512),
            ("llama.attention.sliding_window_pattern", ARR, (BOOL, [True, True, True, False])),
        )
        llama_like(self.path, extra_kv=extra)
        p = profile(read_gguf(self.path))
        e = estimate(p, Settings(ctx=8192, overhead_mib=0))
        per_cell = 64 * 2 * 2
        self.assertEqual(e.kv, 8192 * per_cell + 3 * 1024 * per_cell)  # SWA: 512 + 512 cells
        full = estimate(p, Settings(ctx=8192, swa_full=True, overhead_mib=0))
        self.assertEqual(full.kv, 4 * 8192 * per_cell)

    def test_hybrid_recurrent_layers(self):
        extra = (
            ("llama.full_attention_interval", U32, 2),
            ("llama.ssm.inner_size", U32, 64),
            ("llama.ssm.state_size", U32, 16),
            ("llama.ssm.conv_kernel", U32, 4),
            ("llama.ssm.group_count", U32, 2),
        )
        llama_like(self.path, extra_kv=extra)
        p = profile(read_gguf(self.path))
        self.assertEqual([layer.has_kv for layer in p.layers], [False, True, False, True])
        e = estimate(p, Settings(ctx=1024, n_seq=3, overhead_mib=0))
        state = (3 * (64 + 2 * 2 * 16) + 64 * 16) * 4
        self.assertEqual(e.recurrent, 2 * 3 * state)
        self.assertEqual(e.kv, 2 * 1024 * 64 * 2 * 2)

    def test_max_ngl_and_ctx(self):
        llama_like(self.path)
        p = profile(read_gguf(self.path))
        s = Settings(ctx=512, overhead_mib=0)
        full = estimate(p, s).total
        self.assertEqual(max_ngl(p, s, full), 5)
        self.assertEqual(max_ngl(p, s, full - 1), 4)
        self.assertEqual(max_ngl(p, s, 1), 0)
        self.assertEqual(max_ctx(p, s, 10 * 1024 * MIB), 4096)
        self.assertLess(max_ctx(p, s, full), 4096)

    def test_bad_cache_type(self):
        with self.assertRaises(ValueError):
            Settings(cache_type_k="q3")


class CliTests(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(parse_size("8G"), 8 * 1024**3)
        self.assertEqual(parse_size("7.5GiB"), 7.5 * 1024**3)
        self.assertEqual(parse_size("8192"), 8192 * MIB)
        self.assertEqual(parse_size("512m"), 512 * MIB)

    def test_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.gguf")
            llama_like(path)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main([path, "--vram", "2G", "--ctx", "1024", "--json"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["fits_fully"])
            self.assertEqual(data["max_ngl"], 5)
            self.assertEqual(data["layers"], 4)

    def test_text_output_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.gguf")
            llama_like(path)
            buf = io.StringIO()
            with redirect_stdout(buf):
                main([path, "--vram", "1M"])
            self.assertIn("not even one layer fits", buf.getvalue())
            self.assertEqual(main([os.path.join(tmp, "missing.gguf"), "--vram", "8G"]), 2)


if __name__ == "__main__":
    unittest.main()
