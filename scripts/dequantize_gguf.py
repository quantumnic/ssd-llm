#!/usr/bin/env python3
"""Expand a GGUF file to F32 weights, keeping all metadata.

llama.cpp quantizes activations to 8 bits before every product with a
quantized weight matrix (and to f16 for F16 weights), so its output on a
quantized file is not an exact evaluation of those weights. Running it on the
expanded file is: the weights are bit-identical to what a correct dequantizer
produces, and all arithmetic is f32.

Usage: scripts/dequantize_gguf.py IN.gguf OUT.gguf
"""
import sys

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    reader = GGUFReader(src)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    writer = GGUFWriter(dst, arch)

    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name in ("general.architecture", "general.file_type"):
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            sub = field.types[-1]
            if sub == GGUFValueType.STRING:
                value = [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data]
            else:
                value = [field.parts[i][0].item() for i in field.data]
            writer.add_array(name, value)
        elif vtype == GGUFValueType.STRING:
            writer.add_string(name, bytes(field.parts[-1]).decode("utf-8", "replace"))
        else:
            writer.add_key_value(name, field.parts[-1][0].item(), vtype)
    writer.add_file_type(0)  # ALL_F32

    for t in reader.tensors:
        shape = tuple(int(d) for d in reversed(t.shape))
        if t.tensor_type == GGMLQuantizationType.F32:
            data = np.asarray(t.data, dtype=np.float32).reshape(shape)
        else:
            data = dequantize(np.asarray(t.data), t.tensor_type).astype(np.float32).reshape(shape)
        writer.add_tensor(t.name, data)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
