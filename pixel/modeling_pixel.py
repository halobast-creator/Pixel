import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
from .configuration_pixel import PixelConfig
class PixelPreTrainedModel(PreTrainedModel):
    config_class=PixelConfig; base_model_prefix="pixel"; main_input_name="pixel_values"
    def _init_weights(self,m):
        if isinstance(m,nn.Linear):
            nn.init.normal_(m.weight,mean=0,std=self.config.initializer_range)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m,nn.Embedding): nn.init.normal_(m.weight,mean=0,std=self.config.initializer_range)
        elif isinstance(m,nn.LayerNorm): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
class PixelBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); h=c.hidden_size
        self.n1=nn.LayerNorm(h,eps=c.layer_norm_eps); self.attn=nn.MultiheadAttention(h,c.num_attention_heads,dropout=c.attention_dropout,batch_first=True)
        self.n2=nn.LayerNorm(h,eps=c.layer_norm_eps); self.mlp=nn.Sequential(nn.Linear(h,c.intermediate_size),nn.GELU(),nn.Linear(c.intermediate_size,h),nn.Dropout(c.hidden_dropout)); self.drop=nn.Dropout(c.hidden_dropout)
    def forward(self,x,mask):
        q=self.n1(x); a,_=self.attn(q,q,q,attn_mask=mask,need_weights=False); x=x+self.drop(a); return x+self.mlp(self.n2(x))
class PixelForCausalLM(PixelPreTrainedModel):
    def __init__(self,config):
        super().__init__(config); h=config.hidden_size
        if config.input_encoding == "byte_embeddings":
            self.byte_embeddings = nn.ModuleList(nn.Embedding(256, h) for _ in range(3))
        else:
            self.input_projection = nn.Linear(3, h)
        self.position=nn.Embedding(config.max_position_embeddings,h)
        self.blocks=nn.ModuleList([PixelBlock(config) for _ in range(config.num_hidden_layers)]); self.norm=nn.LayerNorm(h,eps=config.layer_norm_eps)
        self.channel_heads=nn.ModuleList([nn.Linear(h,256) for _ in range(3)]); self.post_init()
    def _embed_pixels(self, pixel_values, positions):
        if self.config.input_encoding == "byte_embeddings":
            channels = pixel_values.long().unbind(dim=-1)
            encoded = sum(table(channel) for table, channel in zip(self.byte_embeddings, channels))
        else:
            encoded = self.input_projection(pixel_values.float()/127.5-1)
        return encoded + self.position(positions)[None]

    def forward(self,pixel_values=None,labels=None,**kwargs):
        if pixel_values is None or pixel_values.ndim!=3 or pixel_values.shape[-1]!=3: raise ValueError("pixel_values must be [B,T,3]")
        b,t,_=pixel_values.shape
        if t>self.config.max_position_embeddings: raise ValueError("Sequence exceeds context length")
        x = self._embed_pixels(pixel_values, torch.arange(t, device=pixel_values.device))
        mask=torch.triu(torch.ones(t,t,device=x.device,dtype=torch.bool),diagonal=1)
        for block in self.blocks: x=block(x,mask)
        x=self.norm(x); logits=torch.stack([head(x) for head in self.channel_heads],dim=2); loss=None
        if labels is not None:
            if labels.shape!=pixel_values.shape: raise ValueError("labels must match pixel_values")
            loss=F.cross_entropy(logits[:,:-1].reshape(-1,256),labels[:,1:].long().reshape(-1))
        return CausalLMOutput(loss=loss,logits=logits)
    @torch.no_grad()
    def generate_pixels(self, pixel_values, max_new_pixels=64, temperature=0.8, top_k=40, *, greedy=False,
                        backend="auto"):
        """Append RGB triplets. Auto caches float32 CPU inference on the standard unhooked model."""
        self.eval()
        out = pixel_values.unsqueeze(0) if pixel_values.ndim == 2 else pixel_values
        if out.ndim != 3 or out.shape[-1] != 3:
            raise ValueError("pixel_values must be [T,3] or [B,T,3]")
        if max_new_pixels < 0:
            raise ValueError("max_new_pixels must be non-negative")
        if max_new_pixels and out.shape[1] == 0:
            raise ValueError("Generation requires at least one complete RGB pixel")
        if backend not in ("auto", "optimized", "reference"):
            raise ValueError("backend must be auto, optimized, or reference")
        decoder = None
        state = None
        auto_cache = (
            backend == "auto" and out.device.type == "cpu" and self.position.weight.dtype == torch.float32
            and getattr(self.forward, "__func__", None) is PixelForCausalLM.forward
            and not any(module._forward_pre_hooks or module._forward_hooks for module in self.modules())
        )
        if backend == "optimized" or auto_cache:
            from .inference_cache import PixelDecoder
            decoder = PixelDecoder(self)
        for _ in range(max_new_pixels):
            if decoder is None:
                context = out[:, -self.config.max_position_embeddings:]
                scores = self(pixel_values=context).logits[:, -1]
            else:
                state = decoder.prefill(out) if state is None else decoder.advance(state, out[:, -1:])
                scores = state.logits
            if greedy:
                nxt = scores.argmax(dim=-1)
            else:
                scores = scores / max(temperature, 1e-5)
                if top_k:
                    threshold = scores.topk(min(top_k, 256), dim=-1).values[..., -1:]
                    scores = scores.masked_fill(scores < threshold, float("-inf"))
                nxt = torch.cat(
                    [torch.multinomial(channel.softmax(-1), 1) for channel in scores.unbind(dim=1)],
                    dim=1,
                )
            out = torch.cat((out, nxt.to(out.dtype).unsqueeze(1)), dim=1)
        return out

    @torch.no_grad()
    def generate_text(self, prompt, max_new_pixels=64, temperature=0.8, top_k=40, *, greedy=False, backend="auto"):
        """Continue a UTF-8 prompt by 3 * max_new_pixels bytes, replacing invalid output on decode.

        Positive-length generation needs at least three input bytes because the model
        was trained to predict each RGB triplet from the preceding complete triplets.
        """
        if max_new_pixels < 0:
            raise ValueError("max_new_pixels must be non-negative")
        if max_new_pixels == 0:
            return prompt
        raw = prompt.encode("utf-8")
        if len(raw) < 3:
            raise ValueError("The prompt needs at least three UTF-8 bytes for generation")

        aligned_end = len(raw) - len(raw) % 3
        start = max(0, aligned_end - 3 * self.config.max_position_embeddings)
        device = next(self.parameters()).device
        context = torch.tensor(list(raw[start:aligned_end]), dtype=torch.uint8, device=device).view(1, -1, 3)
        remaining = raw[aligned_end:]
        if remaining:
            # Channels are independent given the preceding pixels. Complete this
            # triplet from the model and keep its already observed channels.
            context = self.generate_pixels(context, 1, temperature, top_k, greedy=greedy, backend=backend)
            context[0, -1, :len(remaining)] = context.new_tensor(list(remaining))

        out = self.generate_pixels(context, max_new_pixels, temperature, top_k, greedy=greedy, backend=backend)
        offset = len(raw) - start
        new_bytes = out[0].reshape(-1)[offset:offset + 3 * max_new_pixels]
        return prompt + bytes(new_bytes.tolist()).decode("utf-8", errors="replace")
