"""Correctness gates for the optional Gemma4-to-Pixel research adapter.

These fixtures contain real, tiny Gemma4 layers, including per-layer embeddings
and shared KV.  They do not download pretrained weights or measure model quality.
"""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip(
    "transformers.models.gemma4.modeling_gemma4",
    reason="Gemma4 research experiments require a Gemma4-capable transformers build",
)
from transformers import Gemma4TextConfig, Gemma4TextModel

from pixel import gemma_conversion
from pixel.gemma_conversion import convert_gemma_checkpoint
from pixel.gemma_pixel import GemmaPixelConfig, GemmaPixelForCausalLM


TOKEN_TABLES = {"embed_tokens.weight", "embed_tokens_per_layer.weight"}


@pytest.fixture
def text_config():
    config = Gemma4TextConfig(
        vocab_size=47,
        vocab_size_per_layer_input=47,
        hidden_size=32,
        hidden_size_per_layer_input=8,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        max_position_embeddings=64,
        sliding_window=4,
        layer_types=[
            "sliding_attention", "full_attention",
            "sliding_attention", "full_attention",
        ],
        num_kv_shared_layers=2,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return config


@pytest.fixture
def source_model(text_config):
    with torch.random.fork_rng():
        torch.manual_seed(17)
        return Gemma4TextModel(text_config).eval()


@pytest.fixture
def model(text_config):
    with torch.random.fork_rng():
        torch.manual_seed(23)
        return GemmaPixelForCausalLM(GemmaPixelConfig(text_config=text_config)).eval()


def _pixels(batch=2, length=9):
    generator = torch.Generator().manual_seed(31)
    return torch.randint(0, 256, (batch, length, 3), generator=generator)


def _write_source(path, source_model, *, prefix="", sharded=False, state=None):
    """Write real Gemma4 tensors in the supported upstream checkpoint layouts."""
    path.mkdir()
    config = source_model.config.to_dict()
    if prefix in {"model.language_model.", "language_model."}:
        config = {"model_type": "gemma4", "text_config": config}
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    state = source_model.state_dict() if state is None else state
    tensors = {prefix + key: value.contiguous() for key, value in state.items()}
    if prefix:
        tensors["lm_head.weight"] = torch.zeros(47, 32)
    if config["model_type"] == "gemma4":
        tensors["model.vision_tower.unused.weight"] = torch.ones(2, 2)
    if not sharded:
        save_file(tensors, str(path / "model.safetensors"))
        return
    items = list(tensors.items())
    weight_map = {}
    for index in range(2):
        filename = f"model-{index + 1:05d}-of-00002.safetensors"
        shard = dict(items[index::2])
        save_file(shard, str(path / filename))
        weight_map.update({key: filename for key in shard})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("prefix", "sharded"),
    [
        ("", False),
        ("model.", False),
        ("model.language_model.", False),
        ("language_model.", False),
        ("model.language_model.", True),
    ],
)
def test_conversion_preserves_all_transferable_weights(
    tmp_path, source_model, prefix, sharded
):
    source = tmp_path / "source"
    if not prefix:
        source_model.save_pretrained(source)
    else:
        _write_source(source, source_model, prefix=prefix, sharded=sharded)
    output = tmp_path / "pixel"
    convert_gemma_checkpoint(source, output, seed=43, dtype="float32")
    converted = GemmaPixelForCausalLM.from_pretrained(output, local_files_only=True)

    original = source_model.state_dict()
    transferred = converted.backbone.state_dict()
    assert set(transferred) == set(original)
    for name in original.keys() - TOKEN_TABLES:
        torch.testing.assert_close(transferred[name], original[name], rtol=0, atol=0)
    assert converted.backbone.embed_tokens.num_embeddings == 1
    assert converted.backbone.embed_tokens_per_layer.num_embeddings == 1
    assert not any(name.startswith("lm_head.") for name in converted.state_dict())
    assert converted.backbone.config.kv_sharing_modes == ["store", "store", "reuse", "reuse"]
    assert all(not parameter.requires_grad for parameter in converted.backbone.parameters())
    assert converted(_pixels()).logits.shape == (2, 9, 3, 256)


def test_conversion_never_materializes_discarded_tensors(tmp_path, source_model, monkeypatch):
    state = dict(source_model.state_dict())
    # Official Gemma checkpoints may carry KV weights for consumer layers;
    # those layers reuse earlier KV states and these matrices are unused.
    unused_key = "layers.2.self_attn.k_proj.weight"
    state[unused_key] = state["layers.0.self_attn.k_proj.weight"].clone()
    prefix = "model.language_model."
    source = tmp_path / "source"
    _write_source(source, source_model, prefix=prefix, sharded=True, state=state)
    expected_reads = {prefix + key for key in source_model.state_dict().keys() - TOKEN_TABLES}
    reads = set()
    original_open = gemma_conversion.safe_open

    @contextmanager
    def guarded_open(*args, **kwargs):
        with original_open(*args, **kwargs) as handle:
            def get_tensor(key):
                assert key in expected_reads, f"Unneeded source tensor was materialized: {key}"
                reads.add(key)
                return handle.get_tensor(key)
            yield SimpleNamespace(keys=handle.keys, get_slice=handle.get_slice, get_tensor=get_tensor)

    monkeypatch.setattr(gemma_conversion, "safe_open", guarded_open)
    manifest = convert_gemma_checkpoint(source, tmp_path / "pixel", dtype="bfloat16")
    assert reads == expected_reads
    assert manifest["target"]["dtype"] == "bfloat16"
    restored = GemmaPixelForCausalLM.from_pretrained(
        tmp_path / "pixel", local_files_only=True, dtype="auto"
    )
    assert all(parameter.dtype == torch.bfloat16 for parameter in restored.parameters())
    assert torch.isfinite(restored(_pixels()).logits).all()


def test_frozen_stage_updates_all_rgb_interfaces_and_no_backbone_weights(model):
    model.train()
    model.freeze_backbone()
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(name.startswith(("byte_embeddings.", "per_layer_embeddings.", "channel_heads.")) for name in trainable)
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-3)
    pixels = _pixels()
    result = model(pixel_values=pixels, labels=pixels)
    result.loss.backward()

    for name, parameter in model.named_parameters():
        if name.startswith("backbone."):
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name
    optimizer.step()
    for name, parameter in model.named_parameters():
        if name.startswith("backbone."):
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        else:
            assert not torch.equal(parameter, before[name]), name


@pytest.mark.parametrize("ple_only", [False, True], ids=["all-rgb-inputs", "ple-inputs"])
def test_future_pixels_cannot_change_earlier_predictions(model, ple_only):
    if ple_only:
        # A constant, nonzero main embedding leaves the PLE tables as the only
        # input-dependent path. This catches accidental future leakage there.
        with torch.no_grad():
            for embedding in model.byte_embeddings:
                embedding.weight.copy_(embedding.weight[:1].expand_as(embedding.weight).clone())
    original = _pixels()
    changed = original.clone()
    changed[:, 5:] = (changed[:, 5:] + 79) % 256
    with torch.no_grad():
        first = model(original).logits
        second = model(changed).logits
    torch.testing.assert_close(first[:, :5], second[:, :5], rtol=0, atol=1e-6)
    assert not torch.allclose(first[:, 5:], second[:, 5:], rtol=1e-7, atol=1e-8)


def test_masked_pixels_do_not_influence_valid_predictions(model):
    pixels = _pixels(batch=1, length=7)
    attention_mask = torch.tensor([[0, 1, 1, 0, 1, 1, 1]])
    changed = pixels.clone()
    changed[~attention_mask.bool()] = (changed[~attention_mask.bool()] + 53) % 256
    with torch.no_grad():
        first = model(pixels, attention_mask=attention_mask).logits
        second = model(changed, attention_mask=attention_mask).logits
    torch.testing.assert_close(
        first[attention_mask.bool()], second[attention_mask.bool()], rtol=0, atol=1e-6
    )


def test_loss_is_shifted_and_normalized_over_valid_bytes(model):
    pixels = _pixels(length=5)
    labels = pixels.clone()
    labels[0, 1, 2] = -100
    labels[1, 3, 0] = -100
    labels[1, 2, 1] = 0  # NUL is a valid byte, not a padding sentinel.
    original_labels = labels.clone()
    attention_mask = torch.tensor([[1, 1, 1, 0, 0], [0, 1, 1, 1, 1]])
    result = model(pixels, labels=labels, attention_mask=attention_mask)
    log_probabilities = result.logits.float().log_softmax(dim=-1)
    terms = []
    for batch in range(2):
        for target in range(1, 5):
            if not (attention_mask[batch, target - 1] and attention_mask[batch, target]):
                continue
            for channel in range(3):
                label = labels[batch, target, channel]
                if label != -100:
                    terms.append(-log_probabilities[batch, target - 1, channel, label])
    assert len(terms) == 13
    torch.testing.assert_close(result.loss, torch.stack(terms).mean(), rtol=1e-6, atol=1e-6)
    assert torch.equal(labels, original_labels)
    assert model.accepts_loss_kwargs is False


def test_all_ignored_targets_fail_instead_of_returning_nan(model):
    pixels = _pixels(length=3)
    with pytest.raises(ValueError, match="valid|label|target"):
        model(pixels, labels=torch.full_like(pixels, -100))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_interfaces_support_forward_and_backward(model, dtype):
    model.to(dtype=dtype).train()
    pixels = _pixels(length=5)
    result = model(pixels, labels=pixels)
    assert result.logits.dtype == dtype
    assert torch.isfinite(result.logits).all()
    assert torch.isfinite(result.loss)
    result.loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters() if parameter.requires_grad
    )


@pytest.mark.parametrize("frozen", [True, False])
def test_save_reload_preserves_predictions_and_training_stage(tmp_path, model, frozen):
    if not frozen:
        model.unfreeze_backbone()
    pixels = _pixels(length=5)
    with torch.no_grad():
        expected = model(pixels).logits
    model.save_pretrained(tmp_path)
    restored = GemmaPixelForCausalLM.from_pretrained(tmp_path, local_files_only=True).eval()
    with torch.no_grad():
        actual = restored(pixels).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert restored.config.text_config.hidden_size_per_layer_input == 8
    assert restored.config.text_config.num_kv_shared_layers == 2
    for name, parameter in restored.backbone.named_parameters():
        assert parameter.requires_grad == (not frozen and name not in TOKEN_TABLES), name


@pytest.mark.parametrize("defect", ["missing", "unexpected", "shape"])
def test_conversion_rejects_incomplete_or_incompatible_backbones(tmp_path, source_model, defect):
    state = dict(source_model.state_dict())
    key = "layers.0.self_attn.q_proj.weight"
    if defect == "missing":
        del state[key]
    elif defect == "unexpected":
        state["layers.0.unexpected.weight"] = torch.ones(2, 2)
    else:
        state[key] = state[key][:-1].contiguous()
    source = tmp_path / "source"
    _write_source(source, source_model, state=state)
    with pytest.raises((ValueError, RuntimeError)):
        convert_gemma_checkpoint(source, tmp_path / "pixel", dtype="float32")


def test_conversion_rejects_unknown_text_prefix(tmp_path, source_model):
    source = tmp_path / "source"
    _write_source(source, source_model, prefix="unrecognized.")
    with pytest.raises(ValueError, match="prefix|backbone|Gemma|gemma"):
        convert_gemma_checkpoint(source, tmp_path / "pixel", dtype="float32")


def test_conversion_rejects_non_gemma_config(tmp_path, source_model):
    source = tmp_path / "source"
    _write_source(source, source_model)
    (source / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Gemma|gemma|model_type"):
        convert_gemma_checkpoint(source, tmp_path / "pixel", dtype="float32")


def test_conversion_requires_safetensors_directory_not_gguf(tmp_path):
    source = tmp_path / "model.gguf"
    source.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="safetensors|directory"):
        convert_gemma_checkpoint(source, tmp_path / "pixel", dtype="float32")


def test_conversion_rejects_shard_path_escape(tmp_path, source_model):
    source = tmp_path / "source"
    _write_source(source, source_model, sharded=True)
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard_name = next(iter(index["weight_map"].values()))
    (source / shard_name).rename(tmp_path / "outside.safetensors")
    index["weight_map"] = {
        key: "../outside.safetensors" if filename == shard_name else filename
        for key, filename in index["weight_map"].items()
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match="shard|outside|escape|relative|path|directory"):
        convert_gemma_checkpoint(source, tmp_path / "pixel", dtype="float32")
