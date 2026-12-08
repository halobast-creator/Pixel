import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel.inference_cache import PixelDecoder


def tiny_model(encoding="linear", limit=4):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        config = PixelConfig(input_encoding=encoding, hidden_size=16, intermediate_size=32,
                             num_attention_heads=4, num_hidden_layers=2, max_position_embeddings=limit)
        return PixelForCausalLM(config).eval()


def check_reference(model, state, history):
    window = history[:, -model.config.max_position_embeddings:]
    with torch.no_grad():
        expected = model(pixel_values=window).logits[:, -1]
    torch.testing.assert_close(state.pixels, window)
    torch.testing.assert_close(state.logits, expected, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("encoding", ["linear", "byte_embeddings"])
@pytest.mark.parametrize("limit", [1, 4])
def test_prefill_branch_and_slide_match_reference(encoding, limit):
    model = tiny_model(encoding, limit)
    decoder = PixelDecoder(model)
    history = torch.arange(6, dtype=torch.uint8).reshape(1, 2, 3)
    initial = decoder.prefill(history)
    check_reference(model, initial, history)
    state = initial
    branch_history = history.expand(3, -1, -1)
    for index in range(5):
        step = (torch.arange(9, dtype=torch.uint8) + index * 9).view(3, 1, 3)
        # Exercise both singleton-to-multiple and multiple-to-multiple transitions.
        state = decoder.advance(state, step)
        branch_history = torch.cat((branch_history, step), dim=1)
        check_reference(model, state, branch_history)
    fork = decoder.advance(state.select(1), step)
    check_reference(model, fork, torch.cat((branch_history[1:2].expand(3, -1, -1), step), dim=1))
    check_reference(model, initial, history)


def test_overflow_computes_shared_branch_prefix_once(monkeypatch):
    model = tiny_model(limit=4)
    decoder = PixelDecoder(model)
    history = torch.arange(24, dtype=torch.uint8).reshape(1, 8, 3)
    state = decoder.prefill(history)
    calls = []
    original = decoder._run

    def record(batch, **kwargs):
        calls.append(tuple(batch.shape[:2]))
        return original(batch, **kwargs)

    monkeypatch.setattr(decoder, "_run", record)
    tails = torch.arange(18, dtype=torch.uint8).view(6, 1, 3)
    updated = decoder.advance(state, tails)
    assert calls == [(1, 3), (6, 1)]
    check_reference(model, updated, torch.cat((history.expand(6, -1, -1), tails), dim=1))


@pytest.mark.parametrize("greedy,top_k", [(True, None), (False, 8), (False, 0)])
def test_generation_keeps_batch_and_sampling_contract(greedy, top_k):
    model = tiny_model("byte_embeddings", limit=3)
    prefix = torch.arange(12, dtype=torch.uint8).reshape(2, 2, 3)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        reference = model.generate_pixels(prefix, 5, 0.6, top_k, greedy=greedy, backend="reference")
        torch.manual_seed(7)
        optimized = model.generate_pixels(prefix, 5, 0.6, top_k, greedy=greedy, backend="optimized")
    torch.testing.assert_close(optimized, reference)
    assert optimized.shape == (2, 7, 3) and optimized.dtype == prefix.dtype


def test_decoder_rejects_invalid_state_transitions():
    model = tiny_model()
    with pytest.raises(ValueError, match="eval"):
        PixelDecoder(model.train())
    decoder = PixelDecoder(model.eval())
    with pytest.raises(ValueError, match="nonempty"):
        decoder.prefill(torch.empty(1, 0, 3))
    state = decoder.prefill(torch.zeros(2, 1, 3))
    with pytest.raises(ValueError, match="batch"):
        decoder.advance(state, torch.zeros(3, 1, 3))
    with pytest.raises(IndexError, match="branch"):
        state.select(2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend")
@pytest.mark.parametrize("encoding", ["linear", "byte_embeddings"])
def test_cuda_packed_heads_and_embeddings(encoding):
    model = tiny_model(encoding).cuda()
    prefix = torch.arange(27, dtype=torch.uint8, device="cuda").reshape(3, 3, 3)
    step = prefix[:, :1]
    packed = PixelDecoder(model)
    original = PixelDecoder(model, pack_cuda_channels=False)
    a, b = packed.prefill(prefix), original.prefill(prefix)
    for _ in range(3):
        torch.testing.assert_close(a.logits, b.logits, rtol=1e-5, atol=2e-6)
        a, b = packed.advance(a, step), original.advance(b, step)
