#!/usr/bin/env python3
"""Generate dequantization reference fixtures.

For every tensor type found in the given GGUF files, take the first bytes of
one real tensor of that type and dequantize them with gguf-py (the reference
Python implementation that ships with llama.cpp). The raw quantized bytes go to
tests/fixtures/quant/<TYPE>.q and the expected little-endian f32 values to
tests/fixtures/quant/<TYPE>.f32.

Usage: scripts/gen_quant_fixtures.py OUT_DIR model1.gguf [model2.gguf ...]
"""
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import dequantize

N_ELEMENTS = 1024


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for path in sys.argv[2:]:
        reader = GGUFReader(path)
        for t in reader.tensors:
            name = t.tensor_type.name
            if name in done or len(t.shape) != 2:
                continue
            block, type_size = GGML_QUANT_SIZES[t.tensor_type]
            n_blocks = N_ELEMENTS // block
            raw = np.asarray(t.data).reshape(-1).view(np.uint8)
            # Skip the first rows: they are often near-constant.
            start = (raw.size // type_size // 2) * type_size
            q = np.ascontiguousarray(raw[start:start + n_blocks * type_size])
            ref = dequantize(q.reshape(1, -1), t.tensor_type).astype("<f4").reshape(-1)
            assert ref.size == N_ELEMENTS, (name, ref.size)
            (out_dir / f"{name}.q").write_bytes(q.tobytes())
            (out_dir / f"{name}.f32").write_bytes(ref.tobytes())
            done.add(name)
            print(f"{name}: {q.size} bytes -> {ref.size} floats from {t.name}")


if __name__ == "__main__":
    main()
