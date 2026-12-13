"""Minimal GGUF header reader (versions 2 and 3).

Reads only the metadata and the tensor table. Tensor data is never loaded,
so inspecting a 30 GB model takes milliseconds and almost no memory.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(13)

_SCALAR_FORMATS = {
    _UINT8: "<B",
    _INT8: "<b",
    _UINT16: "<H",
    _INT16: "<h",
    _UINT32: "<I",
    _INT32: "<i",
    _FLOAT32: "<f",
    _BOOL: "<?",
    _UINT64: "<Q",
    _INT64: "<q",
    _FLOAT64: "<d",
}

# Arrays longer than this (tokenizer vocabularies, merges) are skipped, not
# materialised; only their length is kept.
MAX_ARRAY_ITEMS = 4096


class GGUFError(ValueError):
    """Raised when a file is not a readable GGUF file."""


@dataclass
class SkippedArray:
    """Placeholder for a long array whose items were not loaded."""

    item_type: int
    length: int

    def __len__(self) -> int:
        return self.length


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int = 0


@dataclass
class GGUFFile:
    path: str
    version: int
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    data_offset: int
    file_size: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "unknown"))

    def arch_key(self, suffix: str, default: Any = None) -> Any:
        return self.metadata.get(f"{self.architecture}.{suffix}", default)


class _Reader:
    def __init__(self, fh: BinaryIO):
        self.fh = fh

    def read(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise GGUFError("unexpected end of file while reading the GGUF header")
        return data

    def scalar(self, vtype: int) -> Any:
        fmt = _SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def u32(self) -> int:
        return self.scalar(_UINT32)

    def u64(self) -> int:
        return self.scalar(_UINT64)

    def string(self) -> str:
        length = self.u64()
        if length > 1 << 30:
            raise GGUFError(f"implausible string length {length}")
        return self.read(length).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        length = self.u64()
        self.fh.seek(length, os.SEEK_CUR)

    def value(self, vtype: int) -> Any:
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            item_type = self.u32()
            length = self.u64()
            if length > MAX_ARRAY_ITEMS:
                self._skip_array(item_type, length)
                return SkippedArray(item_type, length)
            return [self.value(item_type) for _ in range(length)]
        if vtype in _SCALAR_FORMATS:
            return self.scalar(vtype)
        raise GGUFError(f"unknown metadata value type {vtype}")

    def _skip_array(self, item_type: int, length: int) -> None:
        if item_type in _SCALAR_FORMATS:
            self.fh.seek(struct.calcsize(_SCALAR_FORMATS[item_type]) * length, os.SEEK_CUR)
        elif item_type == _STRING:
            for _ in range(length):
                self.skip_string()
        elif item_type == _ARRAY:
            for _ in range(length):
                sub_type = self.u32()
                sub_len = self.u64()
                self._skip_array(sub_type, sub_len)
        else:
            raise GGUFError(f"unknown array item type {item_type}")


def read_gguf(path: str | os.PathLike[str]) -> GGUFFile:
    """Read the header of a GGUF file."""
    path = os.fspath(path)
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        r = _Reader(fh)
        if r.read(4) != GGUF_MAGIC:
            raise GGUFError(f"{path} is not a GGUF file (bad magic)")
        version = r.u32()
        if version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version {version} (supported: 2, 3)")
        n_tensors = r.u64()
        n_kv = r.u64()

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            metadata[key] = r.value(vtype)

        tensors: list[TensorInfo] = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            shape = tuple(r.u64() for _ in range(n_dims))
            ggml_type = r.u32()
            offset = r.u64()
            tensors.append(TensorInfo(name, shape, ggml_type, offset))

        alignment = int(metadata.get("general.alignment", 32)) or 32
        header_end = fh.tell()
        data_offset = (header_end + alignment - 1) // alignment * alignment

    # Tensor sizes come from offset differences, so no per-quant-type block
    # table is needed and new quantisation types work automatically.
    data_size = file_size - data_offset
    ordered = sorted(tensors, key=lambda t: t.offset)
    for i, t in enumerate(ordered):
        end = ordered[i + 1].offset if i + 1 < len(ordered) else data_size
        t.nbytes = max(0, end - t.offset)

    return GGUFFile(path, version, metadata, tensors, data_offset, file_size)
