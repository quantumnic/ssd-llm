#!/usr/bin/env python3
"""Write a synthetic LoRA adapter (llama.cpp GGUF format) for a base model.

The adapter holds random low-rank pairs for some weight matrices of the base
model. It is only meant for testing that an engine applies adapters exactly
like llama.cpp (`llama-server --lora`), so its values are arbitrary but sized
to change the model's output noticeably.

Tensor layout, as llama.cpp expects it (numpy shapes, outermost first):
  <base>.lora_a: [rank, n_in]    <base>.lora_b: [n_out, rank]

Usage:
  scripts/make_lora_adapter.py BASE.gguf OUT.gguf [--rank 8] [--alpha 16]
      [--targets attn_q,attn_v,ffn_down,output] [--layers 0,2] [--std 0.5]
      [--seed 0]

Ranks alternate between --rank and --rank // 2 over the targets so per-tensor
rank handling is exercised. Tensors are F32 (F16 adapters make llama.cpp
round activations to f16, which would blur a precise comparison).
"""
import argparse

import numpy as np
from gguf import GGUFReader, GGUFWriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--targets", default="attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down,output")
    ap.add_argument("--layers", default="", help="comma-separated layer numbers (default: all)")
    ap.add_argument("--std", type=float, default=0.5, help="relative size of the update")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    reader = GGUFReader(args.base)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    kinds = args.targets.split(",")
    layers = {int(x) for x in args.layers.split(",") if x}
    rng = np.random.default_rng(args.seed)

    writer = GGUFWriter(args.out, arch)
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", args.alpha)

    n = 0
    for t in reader.tensors:
        if not t.name.endswith(".weight") or len(t.shape) != 2:
            continue
        parts = t.name.split(".")
        if parts[0] == "blk":
            if layers and int(parts[1]) not in layers:
                continue
            kind = parts[2]
        else:
            kind = parts[0]
        if kind not in kinds:
            continue
        n_in, n_out = int(t.shape[0]), int(t.shape[1])
        rank = args.rank if n % 2 == 0 else max(1, args.rank // 2)
        # With x of unit RMS, A x has entries of about 1 and the update
        # B A x about std * (rank / alpha) per element before scaling.
        a = (rng.standard_normal((rank, n_in)) / np.sqrt(n_in)).astype(np.float32)
        b = (rng.standard_normal((n_out, rank)) * args.std / np.sqrt(rank)).astype(np.float32)
        assert a.dtype == np.float32 and b.dtype == np.float32
        writer.add_tensor(t.name + ".lora_a", a)
        writer.add_tensor(t.name + ".lora_b", b)
        n += 1

    if n == 0:
        raise SystemExit("no matching tensors in the base model")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out}: {n} matrices, arch {arch}")


if __name__ == "__main__":
    main()
