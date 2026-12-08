from types import SimpleNamespace

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel.prose import CharNGram, _CachedCharScorer, _pixel_char_logprobs, generate_prose


@pytest.fixture
def model():
    with torch.random.fork_rng():
        torch.manual_seed(34)
        config = PixelConfig(hidden_size=12, num_hidden_layers=2, num_attention_heads=3,
                             intermediate_size=18, max_position_embeddings=5)
        return PixelForCausalLM(config).eval()


@torch.inference_mode()
def test_cached_candidate_scores_match_reference_through_rebases(model):
    scorer = _CachedCharScorer(model)
    chars = ["A", "é", "中", "😄", "😊", "𠀀"]
    context = b"ABC"
    # Mix partial triplets and complete pixels, spanning and then exceeding the window.
    for chosen in ["é", "😄", "中", "A", "𠀀", "😊", "中", "中", "A", "A"]:
        assert scorer.scores(context, chars) == pytest.approx(
            _pixel_char_logprobs(model, context, chars), abs=5e-5
        )
        context += chosen.encode()


@pytest.mark.parametrize("temperature", [0.0, 0.75])
@pytest.mark.parametrize("prompt", ["", "ab", "長い入力の途中b"])
def test_generations_match_with_and_without_cache(model, temperature, prompt):
    ngram = CharNGram.train("日本語Aé😊🚲ABC明日天気です。", order=2)
    model.train()
    settings = dict(max_chars=9, temperature=temperature, seed=73, pixel_weight=0.35)
    reference = generate_prose(model, ngram, prompt, backend="reference", **settings)
    assert model.training
    assert generate_prose(model, ngram, prompt, backend="optimized", **settings) == reference
    assert model.training


def test_custom_forward_fallback_and_exception_restores_training_mode():
    class CustomModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(max_position_embeddings=2)
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.calls = 0

        def forward(self, pixel_values):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("custom forward invoked")
            scores = torch.zeros(*pixel_values.shape, 256, device=pixel_values.device)
            return SimpleNamespace(logits=scores)

    model = CustomModel().train()
    with pytest.raises(RuntimeError, match="custom forward invoked"):
        generate_prose(model, CharNGram.train("Aé😊"), "abc", max_chars=2)
    assert model.training
    assert model.calls == 2


def test_invalid_backend_is_rejected():
    with pytest.raises(ValueError, match="backend"):
        generate_prose(None, CharNGram.train("a"), "", pixel_weight=0, backend="unknown")


@pytest.mark.parametrize("root_hook", [False, True])
@pytest.mark.parametrize("pre_hook", [False, True])
def test_default_backend_preserves_forward_hooks(model, root_hook, pre_hook):
    observed = []
    module = model if root_hook else model.blocks[0].attn
    register = module.register_forward_pre_hook if pre_hook else module.register_forward_hook
    handle = register(lambda *args: observed.append(1))
    ngram = CharNGram.train("abc😊")
    try:
        expected = generate_prose(model, ngram, "abc", max_chars=2, backend="reference")
        expected_calls = len(observed)
        observed.clear()
        assert generate_prose(model, ngram, "abc", max_chars=2) == expected
        assert len(observed) == expected_calls > 0
    finally:
        handle.remove()


def test_default_backend_preserves_instance_forward(model, monkeypatch):
    observed = []
    original = model.forward

    def replacement(*args, **kwargs):
        observed.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "forward", replacement)
    generate_prose(model, CharNGram.train("abc😊"), "abc", max_chars=1)
    assert observed
