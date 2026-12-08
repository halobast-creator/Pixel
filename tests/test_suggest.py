import io
import json
import math
import sys

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM
from pixel.suggest import main, rank_candidates


@pytest.fixture
def model():
    config = PixelConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=16, max_position_embeddings=4)
    return PixelForCausalLM(config)


@torch.no_grad()
def reference_cost(model, prompt, suffix):
    # Re-evaluate the model one byte at a time, reading only complete preceding pixels.
    prefix = bytearray(prompt.encode("utf-8"))
    costs = []
    for byte in suffix.encode("utf-8"):
        pixels, channel = divmod(len(prefix), 3)
        context = torch.tensor(list(prefix[:3 * pixels])).view(1, -1, 3)
        logits = model(pixel_values=context).logits[0, -1, channel]
        costs.append(-logits.log_softmax(dim=0)[byte].item() / math.log(2))
        prefix.append(byte)
    return sum(costs) / len(costs)


@pytest.mark.parametrize(("prompt", "kept_prompt"), [
    ("ABC", "ABC"),
    ("日本a", "日本a"),
    ("123456789XY", "456789XY"),
])
def test_rank_matches_bytewise_teacher_forcing(model, prompt, kept_prompt):
    choices = ["Z", "猫犬a", "\x00😊"]
    model.eval()
    expected = {choice: reference_cost(model, kept_prompt, choice) for choice in choices}
    result = rank_candidates(model, prompt, choices)
    assert [text for text, _ in result] == sorted(choices, key=expected.get)
    assert dict(result) == pytest.approx(expected)


def test_equal_likelihood_keeps_order_and_normalizes_by_bytes(model):
    for head in model.channel_heads:
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
    choices = ["猫", "a", "longer"]
    model.train()
    result = rank_candidates(model, "abc", choices)
    assert [text for text, _ in result] == choices
    assert [cost for _, cost in result] == pytest.approx([8] * len(choices))
    assert model.training


@pytest.mark.parametrize(("prefix", "choices", "error"), [
    ("é", ["x"], "three UTF-8 bytes"),
    ("abc", ["a" * 13], "context window"),
    ("abcx", ["a" * 12], "context window"),
    ("abc", [], "nonempty"), ("abc", [""], "nonempty"), ("abc", [0], "nonempty"),
    ("abc", ["x", "x"], "unique"), ("abc", "xyz", "collection"),
])
def test_bad_inputs_raise(model, prefix, choices, error):
    with pytest.raises(ValueError, match=error):
        rank_candidates(model, prefix, choices)


@pytest.mark.parametrize("stdin", [False, True])
def test_local_checkpoint_cli_writes_json(model, tmp_path, monkeypatch, capsys, stdin):
    checkpoint = tmp_path / "model"
    model.save_pretrained(checkpoint)
    choices = ["東京", "大阪"]
    choice_file = tmp_path / "候補.json"
    choice_file.write_text(json.dumps(choices, ensure_ascii=False), encoding="utf-8")
    argv = ["pixel-suggest", "--model", str(checkpoint), "--choices", str(choice_file), "--limit", "1"]
    if stdin:
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO("行先\r\n".encode("utf-8"))))
    else:
        argv += ["--prompt", "行先"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    suggestion, = json.loads(capsys.readouterr().out)["suggestions"]
    expected_text, expected_cost = rank_candidates(model, "行先", choices)[0]
    assert suggestion["text"] == expected_text
    assert suggestion["bits_per_byte"] == pytest.approx(expected_cost, abs=1e-5)
