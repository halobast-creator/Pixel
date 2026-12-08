import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel.batch import greedy_text_batch


@pytest.fixture
def model():
    with torch.random.fork_rng():
        torch.manual_seed(81)
        config = PixelConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                             intermediate_size=24, max_position_embeddings=4)
        model = PixelForCausalLM(config).eval()
    # With most predictions decodable as ASCII, different bytes remain distinguishable.
    with torch.no_grad():
        for head in model.channel_heads:
            head.bias[128:].fill_(-10)
    return model


@pytest.mark.parametrize("backend", ["reference", "optimized", "auto"])
def test_mixed_buckets_preserve_scalar_suffixes(model, backend):
    prompts = ["日本", "abc", "日本a", "ab😀", "日本", "x\x00z", "x😊",
               "日本語の長い文です。", "a日本語の長い文です。", "ab日本語の長い文です。", "abc"]
    expected = [model.generate_text(p, 4, greedy=True, backend=backend)[len(p):] for p in prompts]
    assert greedy_text_batch(model, prompts, 4, backend=backend, batch_size=2) == expected
    assert greedy_text_batch(model, [prompts[0]], 4, backend=backend) == expected[:1]


def test_one_bucket_is_batched_and_preserves_nul(model, monkeypatch):
    with torch.no_grad():
        for head, byte in zip(model.channel_heads, [0, ord("A"), ord("B")]):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[byte] = 10
    batches = []
    original = model.generate_pixels

    def observe(context, *args, **kwargs):
        batches.append(context.shape[0])
        return original(context, *args, **kwargs)

    monkeypatch.setattr(model, "generate_pixels", observe)
    assert greedy_text_batch(model, ["abc", "def", "同"] * 2, 1, batch_size=4) == ["\x00AB"] * 6
    assert batches == [4, 2]
    assert greedy_text_batch(model, ["abcX", "abcYZ"], 1) == ["AB\x00", "B\x00A"]


def test_empty_zero_and_short_prompts(model):
    assert greedy_text_batch(model, [], 3) == []
    assert greedy_text_batch(model, ["", "a", "語"], 0) == ["", "", ""]
    with pytest.raises(ValueError, match="prompt 1"):
        greedy_text_batch(model, ["abc", "é"], 1)


@pytest.mark.parametrize("prompts,pixels,options,error", [
    ("abc", 1, {}, TypeError), (["abc", 3], 1, {}, TypeError),
    (["abc"], True, {}, ValueError), (["abc"], -1, {}, ValueError),
    (["abc"], 1, {"batch_size": 0}, ValueError), (["abc"], 1, {"batch_size": 1.5}, ValueError),
    (["abc"], 1, {"backend": "other"}, ValueError),
])
def test_rejects_invalid_arguments(prompts, pixels, options, error):
    with pytest.raises(error):
        greedy_text_batch(None, prompts, pixels, **options)
