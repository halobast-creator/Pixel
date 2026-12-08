from runpy import run_path
from pathlib import Path

import torch

from pixel import PixelConfig, PixelForCausalLM


def test_training_windows_keep_character_and_work_boundaries():
    script = Path(__file__).resolve().parents[1] / "experiments" / "train_prose.py"
    corpus_windows = run_path(str(script))["corpus_windows"]
    docs = ["あbc猫🌈", "xy本語abcdef"]
    data, starts = corpus_windows(docs, pixels=2)
    expected = []
    offset = 0
    for doc in docs:
        for index in range(len(doc)):
            if len(doc[index:].encode()) >= 6:
                expected.append(offset + len(doc[:index].encode()))
        offset += len(doc.encode())
    assert starts.tolist() == expected
    assert bytes(data.tolist()) == "".join(docs).encode()


def test_prose_checkpoint_roundtrip(tmp_path):
    config = PixelConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=16, max_position_embeddings=4, input_encoding="byte_embeddings")
    model = PixelForCausalLM(config).eval()
    sample = torch.arange(12, dtype=torch.uint8).reshape(1, 4, 3)
    model.save_pretrained(tmp_path)
    loaded = PixelForCausalLM.from_pretrained(tmp_path, local_files_only=True)
    torch.testing.assert_close(loaded(pixel_values=sample).logits, model(pixel_values=sample).logits)
    assert PixelConfig().input_encoding == "linear"
