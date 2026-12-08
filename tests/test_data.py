from io import StringIO
from pathlib import Path
from runpy import run_path

import pytest
import torch

from pixel import PixelDataCollator, TextDataset


@pytest.mark.parametrize("length", [4, 5, 6, 8, 9, 10, 11, 15, 17, 18, 19])
def test_windows_score_every_target_once(length):
    text = "ABCDEFGHIJKLMNOPQRS"[:length]
    dataset = TextDataset(StringIO(text), block_size=3)
    targets = []
    for i, row in enumerate(dataset):
        inputs, labels = row["pixel_values"], row["labels"]
        assert inputs.shape == labels.shape == (3, 3)
        expected = text.encode()[6 * i:6 * i + 9]
        assert inputs.flatten().tolist() == list(expected.ljust(9, b"\x00"))
        assert labels[0].tolist() == [-100] * 3
        assert labels.flatten()[len(expected):].eq(-100).all()
        targets.extend(labels[labels != -100].tolist())
    assert targets == list(text.encode()[3:])
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_file_stream_and_literal_preserve_utf8_bytes(tmp_path):
    text = "日本語\r\n🌈\0"
    source = tmp_path / "corpus.txt"
    source.write_bytes(text.encode())
    datasets = [TextDataset(value, 2) for value in (source, str(source), StringIO(text), text)]
    for dataset in datasets:
        batch = PixelDataCollator()(list(dataset))
        labels = batch["labels"]
        assert torch.equal(labels[labels != -100], torch.tensor(list(text.encode()[3:])))


def test_train_cli_requires_readable_file(tmp_path, capsys):
    script = Path(__file__).resolve().parents[1] / "examples" / "train.py"
    main = run_path(str(script))["main"]
    missing = tmp_path / "missing.txt"
    with pytest.raises(SystemExit) as error:
        main(["--text", str(missing)])
    assert error.value.code == 2
    assert "missing.txt" in capsys.readouterr().err


def test_dataset_requires_context_and_a_target():
    with pytest.raises(ValueError, match="four UTF-8 bytes"):
        TextDataset(StringIO("abc"))
    with pytest.raises(ValueError, match="two pixels"):
        TextDataset(StringIO("abcd"), block_size=1)
