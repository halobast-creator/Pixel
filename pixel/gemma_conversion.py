"""Strict, local safetensors transfer into the experimental Gemma-Pixel bridge.

This does not download weights, execute checkpoint code, read pickle/GGUF files,
or train the new byte interfaces. Vocabulary and multimodal tensors are inspected
by their headers and never materialized. Retained tensors are copied one at a
time; the resulting full decoder still has to fit in CPU RAM.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.initialization import no_init_weights

from .gemma_pixel import GemmaPixelConfig, GemmaPixelForCausalLM


_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
_VOCABULARY_KEYS = {"embed_tokens.weight", "embed_tokens_per_layer.weight"}


def _read_config(source):
    path = source / "config.json"
    if not path.is_file():
        raise ValueError("The local checkpoint must contain config.json")
    raw = path.read_bytes()
    values = json.loads(raw)
    if not isinstance(values, dict):
        raise ValueError("config.json must contain an object")
    model_type = values.get("model_type")
    if model_type == "gemma4":
        text_values = values.get("text_config")
        if not isinstance(text_values, dict):
            raise ValueError("A gemma4 checkpoint must contain its text_config")
    elif model_type == "gemma4_text":
        text_values = values
    else:
        raise ValueError("Only Gemma 4 gemma4/gemma4_text safetensors checkpoints are supported")
    if values.get("quantization_config") or text_values.get("quantization_config"):
        raise ValueError("A local unquantized Gemma 4 safetensors checkpoint is required")
    architecture_names = values.get("architectures", []) or []
    supported_names = {
        "Gemma4TextModel", "Gemma4ForCausalLM", "Gemma4Model", "Gemma4ForConditionalGeneration"
    }
    if any(name not in supported_names for name in architecture_names):
        raise ValueError("The source declares an unsupported model architecture")
    return values, text_values, hashlib.sha256(raw).hexdigest()


def _checkpoint_tensors(source):
    """Read only safetensors headers; validate index entries before allocation."""
    index_path = source / "model.safetensors.index.json"
    expected_map = None
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        expected_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(expected_map, dict) or not expected_map:
            raise ValueError("The safetensors index must contain a nonempty weight_map")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in expected_map.items()):
            raise ValueError("Safetensors index entries must be string names and file paths")
        filenames = sorted(set(expected_map.values()))
    elif (source / "model.safetensors").is_file():
        filenames = ["model.safetensors"]
    else:
        raise ValueError("Expected model.safetensors or model.safetensors.index.json; GGUF/pickle is unsupported")

    metadata = {}
    files = []
    for name in filenames:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
            raise ValueError("Safetensors shard paths must remain inside the local checkpoint directory")
        path = (source / relative).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError("Safetensors shard paths must name existing files inside the checkpoint directory")
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name_in_file in handle.keys():
                if name_in_file in metadata:
                    raise ValueError(f"Duplicate safetensors key: {name_in_file}")
                if expected_map is not None and expected_map.get(name_in_file) != name:
                    raise ValueError(f"Safetensors index disagrees with shard contents: {name_in_file}")
                view = handle.get_slice(name_in_file)
                metadata[name_in_file] = {
                    "file": name,
                    "shape": list(view.get_shape()),
                    "dtype": view.get_dtype(),
                }
        # A header digest identifies the tensor layout without reading multi-GB
        # weight contents. It is explicitly not a full-checkpoint integrity hash.
        with path.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            header_digest = hashlib.sha256(stream.read(header_size)).hexdigest()
        files.append({"name": name, "bytes": path.stat().st_size, "header_sha256": header_digest})
    if expected_map is not None and set(metadata) != set(expected_map):
        raise ValueError("Safetensors index references missing tensor keys")
    return metadata, files


def _unused_shared_kv_key(name, backbone):
    parts = name.split(".")
    if len(parts) != 5 or parts[0] != "layers" or parts[2] != "self_attn":
        return False
    if not parts[1].isdigit() or int(parts[1]) >= len(backbone.layers):
        return False
    layer = backbone.layers[int(parts[1])]
    return (
        layer.self_attn.is_kv_shared_layer
        and parts[3] in {"k_proj", "v_proj", "k_norm", "v_norm"}
        and parts[4] in {"weight", "bias"}
    )


def convert_gemma_checkpoint(source, output, *, seed=42, dtype="bfloat16"):
    """Copy a local Gemma 4 text decoder and initialize trainable Pixel I/O.

    Args:
        source: Directory containing config.json and local safetensors weights.
        output: A new directory; an existing path is never overwritten.
        seed: CPU random seed for the new byte interfaces.
        dtype: Output backbone/interface dtype: bfloat16, float16, or float32.

    Returns:
        The JSON-serializable transfer manifest also written to
        ``output/conversion_manifest.json``. The checkpoint is *unadapted*.

    BF16 is the default to avoid a full FP32 decoder allocation. Peak RAM still
    includes the output decoder, one retained source tensor, and save buffers.
    All source shapes/keys are validated before allocating the decoder in RAM.
    """
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().absolute()
    if not source.is_dir():
        raise ValueError("source must be a local Gemma 4 safetensors checkpoint directory")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if dtype not in _DTYPES:
        raise ValueError("dtype must be bfloat16, float16, or float32")
    source_values, source_text, config_digest = _read_config(source)
    metadata, files = _checkpoint_tensors(source)
    config = GemmaPixelConfig(text_config=source_text, freeze_backbone=True, adaptation_status="unadapted")

    # Use a metadata-only model to obtain authoritative names/shapes, including
    # the actual E4B shared-KV layout, before committing any large allocation.
    with torch.device("meta"):
        skeleton = GemmaPixelForCausalLM(config)
    skeleton_state = skeleton.backbone.state_dict()
    expected = {name: list(value.shape) for name, value in skeleton_state.items() if name not in _VOCABULARY_KEYS}
    prefixes = [
        prefix for prefix in ("model.language_model.", "language_model.", "model.", "")
        if prefix + "norm.weight" in metadata
        and any(key.startswith(prefix + "layers.") for key in metadata)
    ]
    if len(prefixes) != 1:
        raise ValueError("Cannot identify one unambiguous Gemma 4 text-backbone tensor prefix")
    prefix = prefixes[0]
    if source_values["model_type"] == "gemma4_text" and "language_model." in prefix:
        raise ValueError("A text-only source config disagrees with its multimodal tensor prefix")
    missing = [name for name in expected if prefix + name not in metadata]
    if missing:
        raise ValueError(f"Source is missing retained backbone tensors: {', '.join(missing[:8])}")

    copied = []
    discarded = []
    for key, entry in metadata.items():
        name = key[len(prefix):] if key.startswith(prefix) else None
        if name in expected:
            if entry["shape"] != expected[name]:
                raise ValueError(f"Backbone tensor shape mismatch for {key}: {entry['shape']} != {expected[name]}")
            if entry["dtype"] not in {"F32", "F16", "BF16"}:
                raise ValueError(f"Unsupported/quantized source tensor dtype for {key}: {entry['dtype']}")
            copied.append(key)
            continue
        if name in _VOCABULARY_KEYS or key == "lm_head.weight":
            reason = "replaced_token_vocabulary"
        elif name is not None and _unused_shared_kv_key(name, skeleton.backbone):
            reason = "unused_shared_kv_weights_in_official_gemma4_loader"
        elif name is not None:
            raise ValueError(f"Unexpected text-backbone tensor: {key}")
        elif source_values["model_type"] == "gemma4":
            reason = "omitted_multimodal_component"
        else:
            raise ValueError(f"Unexpected source tensor outside the text backbone: {key}")
        discarded.append({"key": key, "shape": entry["shape"], "reason": reason})
    del skeleton_state, skeleton

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Every retained tensor is replaced below. Suppressing its random init
        # avoids a lengthy full-decoder initialization and any FP32 precursor.
        with torch.device("cpu"), no_init_weights():
            model = GemmaPixelForCausalLM._from_config(config, dtype=_DTYPES[dtype])
        for group in (model.byte_embeddings, model.per_layer_embeddings, model.channel_heads):
            group.apply(model._init_weights)
        with torch.no_grad():
            model.backbone.embed_tokens.weight.zero_()
            if config.text_config.hidden_size_per_layer_input:
                model.backbone.embed_tokens_per_layer.weight.zero_()
            destination = model.backbone.state_dict()
            for filename in sorted({metadata[key]["file"] for key in copied}):
                keys = [key for key in copied if metadata[key]["file"] == filename]
                with safe_open(source / filename, framework="pt", device="cpu") as handle:
                    for key in keys:
                        tensor = handle.get_tensor(key)
                        destination[key[len(prefix):]].copy_(tensor)
                        del tensor
            del destination
    model.eval()
    manifest = {
        "format_version": 1,
        "architecture": "GemmaPixelForCausalLM",
        "adaptation_status": "unadapted",
        "seed": seed,
        "source": {
            "path": str(source),
            "model_type": source_values["model_type"],
            "architectures": source_values.get("architectures", []),
            "text_config": source_text,
            "key_prefix": prefix,
            "config_sha256": config_digest,
            "files": files,
        },
        "target": {
            "dtype": dtype,
            "freeze_backbone": True,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "context_pixels": config.max_position_embeddings,
        },
        "transfer": {
            "copied_tensor_count": len(copied),
            "copied_tensor_elements": sum(math.prod(metadata[key]["shape"]) for key in copied),
            "copied_keys": sorted(copied),
            "discarded_tensors": discarded,
        },
        "limitations": [
            "New RGB input, per-layer input, and output interfaces require adaptation training.",
            "Original tokenizer, BOS/EOS, chat templates, and image/audio capabilities are not retained.",
            "Three byte channels are independent given preceding complete RGB triplets.",
            "Header SHA-256 values identify tensor layouts, not complete weight-file contents.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the directory atomically, rejecting even a concurrently created
    # empty directory. Only this invocation's newly created output is cleaned.
    output.mkdir(exist_ok=False)
    try:
        model.save_pretrained(output, max_shard_size="2GB")
        (output / "conversion_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(output)
        raise
    return manifest
