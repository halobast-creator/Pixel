"""Data boundaries and byte-weighted evaluation for the adaptation baseline."""

import math
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

from experiments.adapt_gemma_pixel import collate_rows, evaluate_bytes, run_adaptation
from pixel.data import TextDataset


@pytest.mark.parametrize("text", ["abcd", "abcde", "abcdef", "abcdefg", "abc\0\0d", "こんにちはa"])
def test_batch_targets_keep_exact_trailing_bytes_and_nuls(text):
    dataset = TextDataset(text, block_size=3)
    batch = collate_rows([dataset[i] for i in range(len(dataset))])
    targets = batch["labels"][:, 1:]
    assert bytes(targets[targets != -100].tolist()) == text.encode("utf-8")[3:]
    assert batch["pixel_values"].dtype == torch.long
    assert batch["attention_mask"][:, 0].all()
    assert torch.equal(batch["attention_mask"][:, 1:].bool(), targets.ne(-100).any(dim=-1))


class ByteLossOracle(torch.nn.Module):
    """Unequal rows expose accidental averaging of per-window means."""

    def forward(self, labels, **kwargs):
        targets = labels[:, 1:]
        return SimpleNamespace(loss=targets[targets != -100].float().mean())


def test_evaluation_weights_windows_by_the_number_of_valid_bytes():
    text = "abcdefghiJ"
    dataset = TextDataset(text, block_size=3)
    oracle = ByteLossOracle().train()
    report = evaluate_bytes(oracle, dataset, batch_size=1)
    expected = sum(text.encode()[3:]) / 7 / math.log(2)
    assert report["target_bytes"] == 7
    assert report["bits_per_byte"] == pytest.approx(expected)
    assert oracle.training


def test_training_refuses_to_overwrite_existing_checkpoint(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="new or empty"):
        run_adaptation(model_path=source, output=output, train_file=tmp_path / "missing.txt")
    assert sentinel.read_text() == "keep"


def test_training_rejects_identical_evaluation_corpus_before_loading_model(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    train, heldout = tmp_path / "train.txt", tmp_path / "eval.txt"
    train.write_text("same training corpus")
    heldout.write_text(train.read_text())
    with pytest.raises(ValueError, match="must differ"):
        run_adaptation(model_path=source, output=tmp_path / "output", train_file=train, eval_file=heldout)
