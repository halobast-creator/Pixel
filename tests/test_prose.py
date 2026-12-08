import gzip
import json
import math

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel import prose
from pixel.prose import CharNGram, generate_prose


@pytest.fixture
def model():
    cfg = PixelConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                      intermediate_size=16, max_position_embeddings=2)
    return PixelForCausalLM(cfg)


def test_witten_bell_probabilities_without_joining_documents():
    ngram = CharNGram.train(["東京駅", "東京駅", "東京湾", "北京都"], order=2)
    expected = {"駅": 19 / 35, "湾": 19 / 70, "都": 1 / 14, "京": 2 / 35, "東": 3 / 70, "北": 1 / 70}
    assert dict(ngram.candidates("東京")) == pytest.approx(expected)
    assert dict(ngram.candidates("南京", 2)) == pytest.approx({"駅": 5 / 14, "湾": 5 / 28})
    assert ngram.candidates("?", 1) == [("京", 4 / 12)]
    assert "駅" not in ngram.counts


def test_lower_order_candidate_can_win_hybrid_after_singleton_context(model):
    ngram = CharNGram.train(["pqx"] + ["aqy"] * 4, order=2)
    assert ngram.counts["pq"] == {"x": 1}
    assert [char for char, _ in ngram.candidates("pq", 2)] == ["x", "y"]
    with torch.no_grad():
        for head in model.channel_heads:
            head.weight.zero_()
            head.bias.zero_()
            head.bias[ord("y")] = 12
    assert generate_prose(None, ngram, "!pq", max_chars=1, pixel_weight=0.0) == "!pqx"
    assert generate_prose(model, ngram, "!pq", max_chars=1, pixel_weight=0.5) == "!pqy"


@pytest.mark.parametrize("suffix", [".json", ".json.gz"])
def test_ngram_roundtrip(tmp_path, suffix):
    original = CharNGram.train(["a\x00😊！", "日本語。"])
    first = tmp_path / ("first" + suffix)
    second = tmp_path / ("second" + suffix)
    original.save(first)
    restored = CharNGram.load(first)
    assert restored.counts == original.counts
    assert restored.order == 4
    restored.save(second)
    assert first.read_bytes() == second.read_bytes()


def test_load_rejects_bad_counts_and_compression_bomb(tmp_path, monkeypatch):
    path = tmp_path / "corrupt.gz"
    doc = {"format": "pixel-char-ngram", "version": 1, "order": 1, "counts": {"": {"x": False}}}
    path.write_bytes(gzip.compress(json.dumps(doc).encode(), mtime=0))
    with pytest.raises(ValueError, match="character count"):
        CharNGram.load(path)
    monkeypatch.setattr(prose, "MAX_JSON_BYTES", 256)
    path.write_bytes(gzip.compress(b" " * 1000, mtime=0))
    with pytest.raises(ValueError, match="size limit"):
        CharNGram.load(path)


@torch.no_grad()
@pytest.mark.parametrize("prefix", ["古い文", "古い文a", "古い文ab"])
def test_shared_pixel_scores_match_independent_bytewise_reference(model, prefix):
    model.eval()
    chars = ["!", "é", "語", "😊", "😄"]
    raw = prefix.encode("utf-8")
    expected = []
    for char in chars:
        history = raw
        score = 0
        for byte in char.encode("utf-8"):
            full_end = len(history) - len(history) % 3
            context = history[max(0, full_end - 6):full_end]
            inputs = torch.tensor(list(context)).view(1, -1, 3)
            logits = model(pixel_values=inputs).logits[0, -1, len(history) % 3]
            score += logits.log_softmax(-1)[byte].item()
            history += bytes([byte])
        expected.append(score)
    batches = []
    hook = model.register_forward_pre_hook(lambda _, args: batches.append(1))
    try:
        actual = prose._pixel_char_logprobs(model, raw, chars)
    finally:
        hook.remove()
    assert actual == pytest.approx(expected, abs=1e-5)
    assert len(batches) == 2


def test_pixel_weight_can_change_selected_character_and_preserves_model_mode(model):
    ngram = CharNGram.train(["aa", "aa", "b"], order=0)
    with torch.no_grad():
        for head in model.channel_heads:
            head.weight.zero_()
            head.bias.zero_()
            head.bias[ord("b")] = 12
    model.train()
    assert generate_prose(None, ngram, "abc", max_chars=1, pixel_weight=0) == "abca"
    assert generate_prose(model, ngram, "abc", max_chars=1, pixel_weight=0.5) == "abcb"
    assert model.training
    assert generate_prose(model, ngram, "", max_chars=4, pixel_weight=0.5) == "aaab"


def test_sampling_generates_exact_codepoints_and_repeats_for_a_seed(model):
    ngram = CharNGram.train(["あ😊b", "😊あc"], order=0)
    options = dict(max_chars=15, temperature=1.0, seed=17, pixel_weight=0.0)
    output = generate_prose(None, ngram, "未知:", **options)
    assert output == generate_prose(None, ngram, "未知:", **options)
    assert output.startswith("未知:") and len(output) == len("未知:") + 15
    assert all(char in ngram.counts[""] for char in output[3:])
    assert generate_prose(model, ngram, "未知:", max_chars=0) == "未知:"


def test_limits_reject_invalid_models_and_generation_parameters(model, monkeypatch):
    with pytest.raises(ValueError, match="at least one character"):
        CharNGram.train("")
    with pytest.raises(ValueError, match="order"):
        CharNGram.train("x", order=6)
    monkeypatch.setattr(prose, "MAX_TRANSITIONS", 2)
    with pytest.raises(ValueError, match="transition limit"):
        CharNGram.train("ab")
    ngram = CharNGram.train("x")
    for params in [{"max_candidates": 0}, {"max_chars": -1}, {"pixel_weight": 2}, {"temperature": math.nan}]:
        with pytest.raises(ValueError):
            generate_prose(model, ngram, "abc", **params)
