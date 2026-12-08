"""BioCLIP 2 image and text encoders (Imageomics, MIT License), via `open_clip`."""

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import PretrainedConfig

from .._config import ConfigInput, as_config, hub_loader
from ..registry import BIOCLIP2_CHECKPOINTS as CHECKPOINTS


class BioCLIP2Config(PretrainedConfig):
    """
    Configuration class to store the configuration of a `BioCLIP2` model.

    Arguments:
        model_name: str (default: 'imageomics/bioclip-2'). One of `CHECKPOINTS`, or another
            OpenCLIP model on the Hub (with or without the 'hf-hub:' prefix).
    """
    def __init__(self, model_name='imageomics/bioclip-2'):
        super().__init__()
        self.model_name = model_name

    def from_dict(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
        return self


def _hub_name(name):
    return name if name.startswith("hf-hub:") else f"hf-hub:{name}"


class BioCLIP2(nn.Module, PyTorchModelHubMixin):
    """BioCLIP 2 image and text encoders.

    Has the same attributes as `rshf.bioclip.BioCLIP` (`model`, `preprocess`,
    `tokenizer`), plus `encode_image` and `encode_text` helpers.

    Example:
        >>> from rshf.bioclip2 import BioCLIP2
        >>> model = BioCLIP2.from_pretrained("imageomics/bioclip-2")
        >>> image_emb = model.encode_image(images)  # list of PIL images
        >>> text_emb = model.encode_text(["a photo of Danaus plexippus"])
    """
    def __init__(self, config: ConfigInput = None, *, _load=hub_loader()):
        super().__init__()
        import open_clip

        self.config = BioCLIP2Config() if config is None else as_config(config)
        name = _hub_name(self.config.model_name)
        self.model, _, self.preprocess = _load(open_clip.create_model_and_transforms, name)
        self.tokenizer = _load(open_clip.get_tokenizer, name)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, **kwargs):
        """Load one of Imageomics' checkpoints by name (see `CHECKPOINTS`); other ids or
        paths use the usual Hub loader. OpenCLIP's Hub loader accepts ``cache_dir``."""
        if pretrained_model_name_or_path is None:
            return cls(_load=hub_loader(kwargs, supported=("cache_dir",)))
        name = str(pretrained_model_name_or_path)
        if name.removeprefix("hf-hub:").startswith("imageomics/bioclip-2"):
            return cls(BioCLIP2Config(model_name=name.removeprefix("hf-hub:")),
                       _load=hub_loader(kwargs, supported=("cache_dir",)))
        return super().from_pretrained(pretrained_model_name_or_path, **kwargs)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def encode_image(self, images):
        """Embed a PIL image or a list of PIL images. Returns unnormalized embeddings,
        like `open_clip`; L2-normalize them before computing cosine similarities."""
        if not isinstance(images, (list, tuple)):
            images = [images]
        pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device)
        return self.model.encode_image(pixels)

    def encode_text(self, texts):
        """Embed a string or a list of strings."""
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode_text(self.tokenizer(list(texts)).to(self.device))
