"""Restore Google's sparse output head to the pinned Gemma 4 E4B QAT assistant GGUF."""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np


ASSISTANT_SHA = "423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605"
CONFIG_SHA = "190a55c13f78f2634134a2a9dfc75a58489bc14513d767a16a20272d7fadbbae"
SAFETENSORS_SHA = "9d0e2053067590cae9a8f4fcc57eefbe20dff90599360458ebd451e5cb5c947d"
OUTPUT_SHA = "803c825947a0c59241f6c45113da955114b4dc455ed6d9ab2ff508cf6be84c57"
TOP_K_KEY = "gemma4-assistant.masked_embedding.top_k"


def checked_bytes(path, expected):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: expected {expected}, got {actual}")
    return data


def sparse_tensors(checkpoint):
    header_length, = struct.unpack_from("<Q", checkpoint)
    start = 8 + header_length
    metadata = json.loads(checkpoint[8:start])

    def read_tensor(name, dtype, storage, shape):
        spec = metadata[name]
        if spec["dtype"] != dtype or spec["shape"] != list(shape):
            raise ValueError(f"Unexpected dtype or shape for {name}")
        lo, hi = spec["data_offsets"]
        return np.frombuffer(memoryview(checkpoint)[start + lo:start + hi], dtype=storage).reshape(shape)

    # Every BF16 value is exact in F32. Preserve its bits when widening.
    bf16 = read_tensor("masked_embedding.centroids.weight", "BF16", "<u2", (2048, 256))
    centroids = (bf16.astype("<u4") << 16).view("<f4")
    ordering = read_tensor("masked_embedding.token_ordering", "I64", "<i8", (262144,))
    if not np.isfinite(centroids).all() or not np.array_equal(np.sort(ordering), np.arange(ordering.size)):
        raise ValueError("Invalid centroid values or token permutation")
    return {
        "masked_embd_centroids.weight": (gguf.GGMLQuantizationType.F32, centroids),
        "masked_embd_ordering": (gguf.GGMLQuantizationType.I32, ordering.astype("<i4")),
    }


def gguf_string(name):
    encoded = name.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def write_draft(path, source, original, tensors):
    # Copy existing metadata and tensor entries byte-for-byte. Tensor offsets
    # are relative to the aligned data section, so they survive a longer header.
    magic, version, count, fields = struct.unpack_from("<4sIQQ", source)
    if (magic, version, count, original.alignment) != (b"GGUF", 3, 49, 32):
        raise ValueError("Expected a 32-byte-aligned GGUF v3 with 49 tensors")
    first = original.tensors[0].field.offset
    last = original.tensors[-1].field
    end = last.offset + sum(part.nbytes for part in last.parts)
    align = original.alignment
    if end + (-end % align) != original.data_offset:
        raise ValueError("Unexpected tensor-table alignment")

    header = bytearray(struct.pack("<4sIQQ", magic, version, count + len(tensors), fields + 1))
    header.extend(source[24:first])
    header.extend(gguf_string(TOP_K_KEY) + struct.pack("<II", gguf.GGUFValueType.UINT32, 32))
    header.extend(source[first:end])
    payload = bytearray(source[original.data_offset:])
    for name, (kind, values) in tensors.items():
        payload.extend(bytes(-len(payload) % align))
        header.extend(gguf_string(name) + struct.pack("<I", values.ndim))
        for dimension in reversed(values.shape):
            header.extend(struct.pack("<Q", dimension))
        header.extend(struct.pack("<IQ", kind, len(payload)))
        payload.extend(memoryview(values).cast("B"))
    with path.open("xb") as output:
        output.write(header)
        output.write(bytes(-len(header) % align))
        output.write(payload)


def verify(path, original, tensors):
    checked_bytes(path, OUTPUT_SHA)
    restored = gguf.GGUFReader(path)
    if restored.fields[TOP_K_KEY].contents() != 32 or len(restored.tensors) != 51:
        raise ValueError("Incorrect top_k or tensor count in restored GGUF")
    original_count = len(original.tensors)
    for before, after in zip(original.tensors, restored.tensors[:original_count], strict=True):
        if (before.name != after.name or before.tensor_type != after.tensor_type
                or not np.array_equal(before.shape, after.shape)
                or not np.array_equal(before.data.view("u1"), after.data.view("u1"))):
            raise ValueError(f"Original tensor changed: {before.name}")
    for saved, (name, (kind, values)) in zip(restored.tensors[original_count:], tensors.items(), strict=True):
        if (saved.name != name or saved.tensor_type != kind or tuple(saved.shape) != values.shape[::-1]
                or not np.array_equal(saved.data.view("u1"), values.view("u1"))):
            raise ValueError(f"Restored tensor does not match the checkpoint: {name}")


def restore(assistant, config, safetensors, output):
    settings = json.loads(checked_bytes(config, CONFIG_SHA))
    if (settings["use_ordered_embeddings"], settings["num_centroids"], settings["centroid_intermediate_top_k"]) != (True, 2048, 32):
        raise ValueError("Unrecognized Google QAT assistant configuration")
    tensors = sparse_tensors(checked_bytes(safetensors, SAFETENSORS_SHA))
    source = checked_bytes(assistant, ASSISTANT_SHA)
    original = gguf.GGUFReader(assistant)
    if output.exists():
        verify(output, original, tensors)
        return
    # Publish only a fully verified file. Both operations fail if another
    # invocation has already created the output, even after the check above.
    with TemporaryDirectory(dir=output.parent, prefix=".qat-centroids-") as directory:
        staging = Path(directory) / "draft.gguf"
        write_draft(staging, source, original, tensors)
        verify(staging, original, tensors)
        try:
            if os.name == "nt":
                os.rename(staging, output)
            else:
                os.link(staging, output)
        except FileExistsError:
            verify(output, original, tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assistant", type=Path, required=True, help="Unsloth QAT Q4_0 assistant GGUF")
    parser.add_argument("--config", type=Path, required=True, help="Google QAT assistant config.json")
    parser.add_argument("--safetensors", type=Path, required=True, help="Google QAT assistant model.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="Output GGUF in an existing directory")
    args = parser.parse_args()
    try:
        restore(args.assistant, args.config, args.safetensors, args.output)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Verified {args.output}\nSHA-256 {OUTPUT_SHA}\n49/49 original tensors and 2/2 restored tensors match.")


if __name__ == "__main__":
    main()
