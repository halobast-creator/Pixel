"""Inference-only KV caching for Pixel's existing absolute-position transformer."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PixelDecoderState:
    """Read-only branch state; logits predict the next pixel's three bytes."""

    pixels: torch.Tensor
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    logits: torch.Tensor

    def select(self, index):
        """Select a single branch while retaining a batch dimension."""
        if not 0 <= index < self.logits.shape[0]:
            raise IndexError("branch index out of range")
        row = slice(index, index + 1)
        return PixelDecoderState(self.pixels[row], tuple((k[row], v[row]) for k, v in self.layers),
                                 self.logits[row])


class PixelDecoder:
    """Evaluate a fixed eval-mode Pixel model. Keep states with the same model and weights."""

    @torch.inference_mode()
    def __init__(self, model, *, pack_cuda_channels=True):
        if model.training:
            raise ValueError("PixelDecoder requires model.eval()")
        self.model = model
        self.limit = model.config.max_position_embeddings
        self._positions = None
        self._heads = None
        self._embeddings = None
        device = model.position.weight.device
        if pack_cuda_channels and device.type == "cuda":
            self._positions = torch.arange(self.limit, device=device)
            # The three independent byte classifiers use the same hidden state.
            heads = model.channel_heads
            self._heads = (torch.cat([h.weight for h in heads]), torch.cat([h.bias for h in heads]))
            if model.config.input_encoding == "byte_embeddings":
                table = torch.cat([embedding.weight for embedding in model.byte_embeddings])
                offsets = torch.arange(3, device=device) * 256
                self._embeddings = table, offsets

    def _run(self, pixels, *, past=(), offset=0):
        batch, length, _ = pixels.shape
        positions = (self._positions[offset:offset + length] if self._positions is not None
                     else torch.arange(offset, offset + length, device=pixels.device))
        if self._embeddings is None:
            hidden = self.model._embed_pixels(pixels, positions)
        else:
            table, offsets = self._embeddings
            channels = F.embedding(pixels.long() + offsets, table)
            hidden = channels.sum(dim=-2) + self.model.position(positions)[None]
        layers = []
        for i, block in enumerate(self.model.blocks):
            attn = block.attn
            qkv = F.linear(block.n1(hidden), attn.in_proj_weight, attn.in_proj_bias)
            qkv = qkv.reshape(batch, length, 3, attn.num_heads, attn.head_dim)
            query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            if offset:
                old_key, old_value = past[i]
                key = torch.cat((old_key.expand(batch, -1, -1, -1), key), dim=2)
                value = torch.cat((old_value.expand(batch, -1, -1, -1), value), dim=2)
            layers.append((key, value))
            # In a single-position advance, every stored key precedes or equals the query.
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=(length > 1))
            attended = attended.transpose(1, 2).reshape(batch, length, attn.embed_dim)
            hidden = hidden + attn.out_proj(attended)
            hidden = hidden + block.mlp(block.n2(hidden))
        return hidden[:, -1], tuple(layers)

    def _state(self, history, last_hidden, layers):
        last_hidden = self.model.norm(last_hidden)
        if self._heads is None:
            scores = torch.stack([head(last_hidden) for head in self.model.channel_heads], dim=1)
        else:
            scores = F.linear(last_hidden, *self._heads).reshape(-1, 3, 256)
        return PixelDecoderState(history, layers, scores)

    @torch.inference_mode()
    def prefill(self, pixels):
        """Compute the next-byte heads for the last context window of [B,T,3]."""
        if pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1:
            raise ValueError("prefill requires nonempty [B,T,3] pixels")
        window = pixels[:, -self.limit:].clone()
        hidden, layers = self._run(window)
        return self._state(window, hidden, layers)

    @torch.inference_mode()
    def advance(self, state, pixel):
        """Append one pixel per row, or branch a single state to multiple next pixels."""
        if pixel.ndim != 3 or pixel.shape[1:] != (1, 3) or pixel.shape[0] < 1:
            raise ValueError("advance requires [B,1,3] pixels")
        batch = pixel.shape[0]
        history = state.pixels
        if history.shape[0] not in (1, batch):
            raise ValueError("advance batch must match the state, or the state must have one row")
        layers = state.layers
        if history.shape[1] == self.limit:
            # Absolute positions change when the first pixel leaves the window.
            history = history[:, 1:]
            if self.limit == 1 or history.shape[0] == batch:
                return self.prefill(torch.cat((history.expand(batch, -1, -1), pixel), dim=1))
            # Different prospective next pixels share this rebased prefix.
            _, layers = self._run(history)
        hidden, updated = self._run(pixel, past=layers, offset=history.shape[1])
        joined = torch.cat((history.expand(batch, -1, -1), pixel), dim=1)
        return self._state(joined, hidden, updated)


class _FullWindowCudaDecoder(PixelDecoder):
    """Capture batch-one full-window prefill lazily for one resident CUDA worker."""

    def __init__(self, model):
        super().__init__(model)
        self._graph = None

    def _capture(self, window):
        self._input = window.clone()
        stream = torch.cuda.Stream(device=window.device)
        caller = torch.cuda.current_stream(window.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                super().prefill(self._input)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._output = super().prefill(self._input)
        caller.wait_stream(stream)
        self._graph = graph

    @torch.inference_mode()
    def prefill(self, pixels):
        if (pixels.ndim != 3 or pixels.shape[0] != 1 or pixels.shape[1] < self.limit or
                pixels.shape[2] != 3 or pixels.dtype != torch.uint8):
            return super().prefill(pixels)
        window = pixels[:, -self.limit:]
        with torch.cuda.device(pixels.device):
            if self._graph is None:
                self._capture(window)
            self._input.copy_(window)
            self._graph.replay()
        # A caller may still be inspecting a parent when its child reuses the same graph.
        state = self._output
        layers = tuple((key.clone(), value.clone()) for key, value in state.layers)
        return PixelDecoderState(state.pixels.clone(), layers, state.logits.clone())
