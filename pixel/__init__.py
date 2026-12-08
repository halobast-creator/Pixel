from .configuration_pixel import PixelConfig
from .modeling_pixel import PixelForCausalLM
from .encoding import Text2PixelColor, PixelColor2Text, encode_text, decode_pixels
from .data import TextDataset, PixelDataCollator
__all__=["PixelConfig","PixelForCausalLM","Text2PixelColor","PixelColor2Text","encode_text","decode_pixels","TextDataset","PixelDataCollator","PixelTrainer","register_auto_classes"]


def __getattr__(name):
    # Keep the Transformers training stack out of inference-only workers.
    if name in ("PixelTrainer", "register_auto_classes"):
        from . import trainer
        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
