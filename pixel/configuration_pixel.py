from transformers import PretrainedConfig
class PixelConfig(PretrainedConfig):
    model_type="pixel"
    def __init__(self,hidden_size=384,num_hidden_layers=6,num_attention_heads=6,intermediate_size=1536,max_position_embeddings=1024,channels=3,hidden_dropout=0.0,attention_dropout=0.0,initializer_range=0.02,layer_norm_eps=1e-5,input_encoding="linear",**kwargs):
        if channels!=3: raise ValueError("Pixel requires 3 RGB channels")
        if input_encoding not in ("linear", "byte_embeddings"):
            raise ValueError("input_encoding must be linear or byte_embeddings")
        self.input_encoding = input_encoding
        if hidden_size%num_attention_heads: raise ValueError("hidden_size must divide by num_attention_heads")
        self.hidden_size=hidden_size; self.num_hidden_layers=num_hidden_layers; self.num_attention_heads=num_attention_heads
        self.intermediate_size=intermediate_size; self.max_position_embeddings=max_position_embeddings; self.channels=channels
        self.hidden_dropout=hidden_dropout; self.attention_dropout=attention_dropout; self.initializer_range=initializer_range; self.layer_norm_eps=layer_norm_eps
        super().__init__(**kwargs)
