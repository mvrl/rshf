"""Google's SigLIP 2 image and text encoders (Apache-2.0, not gated), via `transformers`."""

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoModel, AutoProcessor, PretrainedConfig

from .._config import ConfigInput, as_config


# Google's PyTorch SigLIP 2 checkpoints. The "naflex" variants take images at
# their native aspect ratio; the others resize to the size in the name.
CHECKPOINTS = (
    "google/siglip2-base-patch32-256",
    "google/siglip2-base-patch16-224",
    "google/siglip2-base-patch16-256",
    "google/siglip2-base-patch16-384",
    "google/siglip2-base-patch16-512",
    "google/siglip2-base-patch16-naflex",
    "google/siglip2-large-patch16-256",
    "google/siglip2-large-patch16-384",
    "google/siglip2-large-patch16-512",
    "google/siglip2-so400m-patch14-224",
    "google/siglip2-so400m-patch14-384",
    "google/siglip2-so400m-patch16-256",
    "google/siglip2-so400m-patch16-384",
    "google/siglip2-so400m-patch16-512",
    "google/siglip2-so400m-patch16-naflex",
    "google/siglip2-giant-opt-patch16-256",
    "google/siglip2-giant-opt-patch16-384",
)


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
    def __init__(self, config: ConfigInput = None):
        super().__init__()
        self.config = SigLIP2Config() if config is None else as_config(config)
        self.model = AutoModel.from_pretrained(self.config.model_name)
        self.processor = AutoProcessor.from_pretrained(self.config.model_name)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, *args, **kwargs):
        """Load one of Google's checkpoints by name (see `CHECKPOINTS`); other ids or
        paths use the usual Hub loader."""
        if pretrained_model_name_or_path is None:
            return cls()
        if str(pretrained_model_name_or_path).startswith("google/siglip2-"):
            return cls(SigLIP2Config(model_name=str(pretrained_model_name_or_path)))
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    def encode_image(self, images):
        """Embed a PIL image or a list of PIL images."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.model.device)
        return _features(self.model.get_image_features(**inputs))

    def encode_text(self, texts):
        """Embed a string or a list of strings. SigLIP 2 was trained on lower-case text
        padded to 64 tokens, so texts are padded the same way."""
        inputs = self.processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(self.model.device)
        return _features(self.model.get_text_features(**inputs))
