"""Research bridge from a Gemma 4 text backbone to Pixel's three-byte I/O.

The RGB interfaces are newly initialized. Transferring the decoder does not make
an adapted language model: byte packing changes both segmentation and positions.
This deliberately exposes plain text only, without Gemma chat/BOS/EOS semantics.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

try:
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
except ImportError as exc:
    raise ImportError(
        "Gemma-Pixel requires the optional Gemma 4 dependencies; install pixel-tf[gemma]. "
        "The research bridge is tested with transformers==5.27.0."
    ) from exc


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


class GemmaPixelConfig(PretrainedConfig):
    """A causal Gemma 4 text decoder with newly learned Pixel byte interfaces."""

    model_type = "gemma_pixel"
    sub_configs = {"text_config": Gemma4TextConfig}

    def __init__(
        self,
        text_config=None,
        freeze_backbone=True,
        adaptation_status="unadapted",
        initializer_range=None,
        **kwargs,
    ):
        if text_config is None:
            text_config = Gemma4TextConfig()
        if isinstance(text_config, Gemma4TextConfig):
            text_values = copy.deepcopy(text_config.to_dict())
        elif isinstance(text_config, dict):
            text_values = copy.deepcopy(text_config)
        else:
            raise TypeError("text_config must be a Gemma4TextConfig or dictionary")
        if text_values.get("model_type", "gemma4_text") != "gemma4_text":
            raise ValueError("Only a gemma4_text backbone is supported")
        if text_values.get("quantization_config"):
            raise ValueError("Load an unquantized Gemma 4 checkpoint before adapting its interfaces")
        if text_values.get("use_bidirectional_attention") == "all":
            raise ValueError("Gemma-Pixel requires causal attention")
        if text_values.get("enable_moe_block", False):
            raise ValueError("This E4B research bridge currently supports dense Gemma 4 backbones only")

        # These two dummy tables are never used. Keeping one row permits the
        # standard Gemma4TextModel to retain its unchanged decoder and PLE code
        # without allocating the original (very large) token vocabularies.
        text_values.update(
            vocab_size=1,
            vocab_size_per_layer_input=1,
            pad_token_id=0,
            bos_token_id=None,
            eos_token_id=None,
            tie_word_embeddings=False,
            use_cache=False,
            use_bidirectional_attention=None,
        )
        self.text_config = Gemma4TextConfig.from_dict(text_values)
        self.freeze_backbone = bool(freeze_backbone)
        self.adaptation_status = adaptation_status
        self.initializer_range = (
            self.text_config.initializer_range if initializer_range is None else initializer_range
        )
        self.hidden_size = self.text_config.hidden_size
        self.max_position_embeddings = self.text_config.max_position_embeddings
        self.channels = 3
        self.byte_vocabulary_size = 256
        self.input_encoding = "byte_embeddings"
        self.format_version = 1
        # Gemma's original token IDs and its tied vocabulary head have no
        # equivalent in this prototype's RGB alphabet.
        kwargs.update(tie_word_embeddings=False, bos_token_id=None, eos_token_id=None, pad_token_id=None)
        super().__init__(**kwargs)


class GemmaPixelForCausalLM(PreTrainedModel):
    """Pixel RGB input/output with a reusable Gemma4TextModel decoder.

    Backbone freezing leaves autograd enabled through the decoder so that both
    new embedding interfaces receive gradients. No original vocabulary tensor
    or multimodal tower is needed. The three output channels, as in Pixel, are
    conditionally independent given the preceding complete RGB triplets.
    """

    config_class = GemmaPixelConfig
    base_model_prefix = "backbone"
    main_input_name = "pixel_values"
    accepts_loss_kwargs = False
    supports_gradient_checkpointing = True
    _no_split_modules = ["Gemma4TextDecoderLayer"]
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        text = config.text_config
        self.backbone = Gemma4TextModel(text)
        self.byte_embeddings = nn.ModuleList(nn.Embedding(256, text.hidden_size) for _ in range(3))
        self.per_layer_embeddings = nn.ModuleList()
        if text.hidden_size_per_layer_input:
            packed_width = text.num_hidden_layers * text.hidden_size_per_layer_input
            self.per_layer_embeddings.extend(nn.Embedding(256, packed_width) for _ in range(3))
        self.channel_heads = nn.ModuleList(nn.Linear(text.hidden_size, 256) for _ in range(3))
        self.post_init()
        if config.freeze_backbone:
            self.freeze_backbone()
        else:
            self.unfreeze_backbone()

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _freeze_dummy_tables(self):
        self.backbone.embed_tokens.requires_grad_(False)
        if self.config.text_config.hidden_size_per_layer_input:
            self.backbone.embed_tokens_per_layer.requires_grad_(False)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # HF replaces Parameter objects while loading, so requires_grad flags
        # applied in __init__ do not survive. Restore the serialized adaptation
        # policy only after those replacements, including output_loading_info.
        result = super().from_pretrained(*args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        if model.config.freeze_backbone:
            model.freeze_backbone()
        else:
            model.unfreeze_backbone()
        return result

    def freeze_backbone(self):
        """Train just the new RGB interfaces, retaining input gradients."""
        self.backbone.requires_grad_(False)
        self.config.freeze_backbone = True
        return self

    def unfreeze_backbone(self):
        """Permit decoder adaptation; its unused token tables stay frozen."""
        self.backbone.requires_grad_(True)
        self._freeze_dummy_tables()
        self.config.freeze_backbone = False
        return self

    def _embed_pixels(self, pixel_values):
        channels = pixel_values.long().unbind(dim=-1)
        inputs_embeds = sum(table(channel) for table, channel in zip(self.byte_embeddings, channels))
        # Gemma scales a single word embedding by sqrt(hidden_size). The extra
        # sqrt(3) balances the variance of the three independent byte tables.
        inputs_embeds = inputs_embeds * math.sqrt(self.config.text_config.hidden_size / 3.0)
        per_layer_inputs = None
        if self.per_layer_embeddings:
            per_layer_inputs = sum(
                table(channel) for table, channel in zip(self.per_layer_embeddings, channels)
            )
            text = self.config.text_config
            per_layer_inputs = per_layer_inputs.reshape(
                *pixel_values.shape[:2], text.num_hidden_layers, text.hidden_size_per_layer_input
            ) * math.sqrt(text.hidden_size_per_layer_input / 3.0)
        return inputs_embeds, per_layer_inputs

    def forward(self, pixel_values=None, labels=None, attention_mask=None, position_ids=None):
        if pixel_values is None or pixel_values.ndim != 3 or pixel_values.shape[-1] != 3:
            raise ValueError("pixel_values must have shape [batch, sequence, 3]")
        if pixel_values.dtype not in _INTEGER_DTYPES:
            raise ValueError("pixel_values must contain integer bytes")
        batch, length, _ = pixel_values.shape
        if batch == 0 or length == 0:
            raise ValueError("pixel_values must have a nonempty batch and sequence")
        if length > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds the Gemma backbone context length in RGB pixels")
        if ((pixel_values < 0) | (pixel_values > 255)).any():
            raise ValueError("pixel_values must be in the byte range 0..255")
        if attention_mask is not None:
            if attention_mask.shape != (batch, length):
                raise ValueError("attention_mask must have shape [batch, sequence]")
            if ((attention_mask != 0) & (attention_mask != 1)).any():
                raise ValueError("attention_mask must contain only 0 or 1")

        inputs_embeds, per_layer_inputs = self._embed_pixels(pixel_values)
        # Explicit PLE is essential: without it Gemma attempts an exact reverse
        # lookup of inputs_embeds in its token vocabulary and rejects RGB input.
        outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            logits_to_keep=0,
        )
        logits = torch.stack([head(outputs.last_hidden_state) for head in self.channel_heads], dim=2)
        loss = None
        if labels is not None:
            if labels.shape != pixel_values.shape or labels.dtype not in _INTEGER_DTYPES:
                raise ValueError("labels must be integer bytes with the same shape as pixel_values")
            if ((labels != -100) & ((labels < 0) | (labels > 255))).any():
                raise ValueError("labels must contain bytes in 0..255 or the ignore value -100")
            if length < 2:
                raise ValueError("Shifted next-pixel loss requires at least two pixels")
            targets = labels[:, 1:].long().clone()
            if attention_mask is not None:
                valid_pairs = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool()
                targets.masked_fill_(~valid_pairs.unsqueeze(-1), -100)
            if not (targets != -100).any():
                raise ValueError("No unmasked next-byte targets remain for the loss")
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, 256), targets.reshape(-1), ignore_index=-100
            )
        return CausalLMOutput(loss=loss, logits=logits)
