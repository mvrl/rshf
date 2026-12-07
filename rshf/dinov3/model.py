"""Meta's DINOv3 image encoders trained on web images (LVD-1689M).

The weights are gated on Hugging Face under the DINOv3 License. Before loading,
request access on each checkpoint's page (for example
https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) and log in with
``hf auth login`` or set ``HF_TOKEN``. rshf loads the weights from Meta's repos
and does not host copies.
"""

import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from torchvision import transforms
from transformers import AutoModel, PretrainedConfig

from .._config import ConfigInput, as_config


# Meta's DINOv3 checkpoints trained on web images. The satellite checkpoints
# (SAT-493M) are in rshf.dinov3_sat.
CHECKPOINTS = (
    "facebook/dinov3-vits16-pretrain-lvd1689m",
    "facebook/dinov3-vits16plus-pretrain-lvd1689m",
    "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    "facebook/dinov3-vit7b16-pretrain-lvd1689m",
    "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
    "facebook/dinov3-convnext-small-pretrain-lvd1689m",
    "facebook/dinov3-convnext-base-pretrain-lvd1689m",
    "facebook/dinov3-convnext-large-pretrain-lvd1689m",
)

_ACCESS_HELP = (
    "DINOv3 weights are gated. Request access at https://huggingface.co/{name} "
    "(Meta approves requests manually), then log in with `hf auth login` or set HF_TOKEN."
)


class DINOv3Config(PretrainedConfig):
    """
    Configuration class to store the configuration of a `DINOv3` model.

    Arguments:
        model_name: str (default: 'facebook/dinov3-vitl16-pretrain-lvd1689m'). One of `CHECKPOINTS`, or another
            Hugging Face model name or local path.
        img_mean: list (default: ImageNet mean [0.485, 0.456, 0.406]). Normalization mean per channel.
        img_std: list (default: ImageNet std [0.229, 0.224, 0.225]). Normalization std per channel.
    """
    def __init__(
        self,
        model_name='facebook/dinov3-vitl16-pretrain-lvd1689m',
        img_mean=[0.485, 0.456, 0.406],
        img_std=[0.229, 0.224, 0.225],
    ):
        super().__init__()
        self.model_name = model_name
        self.img_mean = img_mean
        self.img_std = img_std

    def from_dict(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
        return self


class DINOv3(nn.Module, PyTorchModelHubMixin):
    """DINOv3 image encoder (ViT or ConvNeXt) trained on web images.

    Example:
        >>> from rshf.dinov3 import DINOv3
        >>> model = DINOv3()  # ViT-L/16
        >>> model = DINOv3.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m")
    """
    def __init__(self, config: ConfigInput = None):
        super().__init__()
        self.config = DINOv3Config() if config is None else as_config(config)
        try:
            self.model = AutoModel.from_pretrained(self.config.model_name)
        except OSError as error:
            if "gated" in str(error).lower() or "401" in str(error) or "403" in str(error):
                raise OSError(_ACCESS_HELP.format(name=self.config.model_name)) from error
            raise

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, *args, **kwargs):
        """Load one of Meta's checkpoints by name (see `CHECKPOINTS`); other ids or
        paths use the usual Hub loader."""
        if pretrained_model_name_or_path is None:
            return cls()
        if str(pretrained_model_name_or_path).startswith("facebook/dinov3-"):
            return cls(DINOv3Config(model_name=str(pretrained_model_name_or_path)))
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    def transform(self, x, size=224):
        """Resize, center-crop and normalize an RGB tensor with values in [0, 1]."""
        preprocess = transforms.Compose([
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.Normalize(mean=self.config.img_mean, std=self.config.img_std),
        ])
        return preprocess(x)

    def forward(self, x):
        return self.model(pixel_values=x)
