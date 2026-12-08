from os import PathLike

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Fixed-size next-pixel windows over UTF-8 text.

    A path-like object always identifies a file. A string can be an existing
    filename or literal text, as in earlier versions. A text stream is also
    accepted. At least four bytes are needed for one next-byte target.
    """

    def __init__(self, source, block_size=256):
        if block_size < 2:
            raise ValueError("block_size must allow at least two pixels")

        if isinstance(source, PathLike):
            with open(source, encoding="utf-8", newline="") as stream:
                text = stream.read()
        elif isinstance(source, str):
            try:
                stream = open(source, encoding="utf-8", newline="")
            except (OSError, ValueError):
                # A literal can be long or contain NUL, both invalid in paths.
                text = source
            else:
                with stream:
                    text = stream.read()
        else:
            text = source.read()

        raw = bytearray(text, "utf-8")
        if len(raw) < 4:
            raise ValueError("Need at least four UTF-8 bytes for a next-pixel target")
        self.data = torch.frombuffer(raw, dtype=torch.uint8)
        self.block_size = block_size
        # Share a context pixel so transitions across windows are trained once.
        self.stride = (block_size - 1) * 3
        self.count = (len(raw) - 3 + self.stride - 1) // self.stride

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if i < 0:
            i += self.count
        if not 0 <= i < self.count:
            raise IndexError(i)
        start = i * self.stride
        width = self.block_size * 3
        chunk = self.data[start:start + width]
        inputs = torch.zeros(width, dtype=torch.float32)
        labels = torch.full((width,), -100, dtype=torch.long)
        inputs[:len(chunk)] = chunk
        labels[3:len(chunk)] = chunk[3:]
        return {
            "pixel_values": inputs.view(self.block_size, 3),
            "labels": labels.view(self.block_size, 3),
        }


class PixelDataCollator:
    def __call__(self, rows):
        return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
