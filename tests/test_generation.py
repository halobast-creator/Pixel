import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM


@pytest.fixture(scope="module")
def model():
    config = PixelConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=16, max_position_embeddings=2)
    model = PixelForCausalLM(config)
    with torch.no_grad():
        for head, byte in zip(model.channel_heads, b"DEF"):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[byte] = 1
    return model


@pytest.mark.parametrize(("prompt", "suffix"), [
    ("abc", "DEF"), ("abcZ", "EFD"), ("abcXY", "FDE"), ("こんにちは🌈", "EFD"),
    ("a\x00b\x00", "EFD"), ("a long aligned prefix", "DEF"),
])
def test_greedy_continuation_respects_byte_phase(model, prompt, suffix):
    assert model.generate_text(prompt, max_new_pixels=1, greedy=True) == prompt + suffix


def test_partial_pixel_keeps_observed_channels_in_next_context(model):
    contexts = []

    def capture_input(module, args, kwargs):
        contexts.append(kwargs["pixel_values"][0, -1].tolist())

    hook = model.register_forward_pre_hook(capture_input, with_kwargs=True)
    try:
        model.generate_text("abcX\x00", max_new_pixels=1, greedy=True)
    finally:
        hook.remove()
    assert contexts == [list(b"abc"), list(b"X\x00F")]


@pytest.mark.parametrize("prompt", ["", "a", "é", "hello\x00", "🌈"])
def test_zero_length_is_identity(model, prompt):
    assert model.generate_text(prompt, max_new_pixels=0) == prompt


@pytest.mark.parametrize("prompt", ["", "x", "é"])
def test_positive_generation_requires_first_pixel(model, prompt):
    with pytest.raises(ValueError, match="three UTF-8 bytes"):
        model.generate_text(prompt, max_new_pixels=1)


def test_negative_generation_length(model):
    with pytest.raises(ValueError, match="non-negative"):
        model.generate_text("abc", max_new_pixels=-1)
