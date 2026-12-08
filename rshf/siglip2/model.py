"""Google's SigLIP 2 image and text encoders (Apache-2.0, not gated), via `transformers`."""

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoModel, AutoProcessor, PretrainedConfig

from .._config import ConfigInput, as_config, hub_loader
from ..registry import SIGLIP2_CHECKPOINTS as CHECKPOINTS


class SigLIP2Config(PretrainedConfig):
    """
    Configuration class to store the configuration of a `SigLIP2` model.

    Arguments:
        model_name: str (default: 'google/siglip2-base-patch16-224'). One of `CHECKPOINTS`, or another
            Hugging Face model name or local path.
    """
    def __init__(self, model_name='google/siglip2-base-patch16-224'):
        super().__init__()
        self.model_name = model_name

    def from_dict(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
        return self


def _features(output):
    # transformers 4 returns a tensor; transformers 5 returns an output object.
    return output if torch.is_tensor(output) else output.pooler_output


class SigLIP2(nn.Module, PyTorchModelHubMixin):
    """SigLIP 2 image and text encoders.

    Example:
        >>> from rshf.siglip2 import SigLIP2
        >>> model = SigLIP2.from_pretrained("google/siglip2-base-patch16-224")
        >>> image_emb = model.encode_image(images)  # list of PIL images
        >>> text_emb = model.encode_text(["a satellite image of a river"])
    """
    def __init__(self, config: ConfigInput = None, *, _load=hub_loader()):
        super().__init__()
        self.config = SigLIP2Config() if config is None else as_config(config)
        self.model = _load(AutoModel.from_pretrained, self.config.model_name)
        self.processor = _load(AutoProcessor.from_pretrained, self.config.model_name)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, **kwargs):
        """Load one of Google's checkpoints by name (see `CHECKPOINTS`); other ids or
        paths use the usual Hub loader."""
        if pretrained_model_name_or_path is None:
            return cls(_load=hub_loader(kwargs))
        if str(pretrained_model_name_or_path).startswith("google/siglip2-"):
            return cls(SigLIP2Config(model_name=str(pretrained_model_name_or_path)), _load=hub_loader(kwargs))
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)

    def encode_image(self, images):
        """Embed a PIL image or a list of PIL images."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.model.device)
        return _features(self.model.get_image_features(**inputs))

    def encode_text(self, texts):
        """Embed a string or a list of strings. SigLIP 2 was trained on lower-case text
        padded to 64 tokens, so texts are padded the same way."""
        inputs = self.processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(self.model.device)
        return _features(self.model.get_text_features(**inputs))
