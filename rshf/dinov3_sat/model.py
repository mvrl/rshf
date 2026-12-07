import warnings

import torch.nn as nn
import torch
from huggingface_hub import PyTorchModelHubMixin
from torchvision import transforms
from transformers import AutoModel, PretrainedConfig

from .._config import ConfigInput, as_config


class Dinov3SatConfig(PretrainedConfig):
    """
    Configuration class to store the configuration of a `Dinov3_Sat` model.

    Arguments:
        model_name: str (default: 'facebook/dinov3-vitl16-pretrain-sat493m'). HuggingFace model name or path.
        img_mean: list (default: [0.430, 0.411, 0.296]). Normalization mean per channel (SAT-493M).
        img_std: list (default: [0.213, 0.156, 0.143]). Normalization std per channel (SAT-493M).
    """
    def __init__(
        self,
        model_name='facebook/dinov3-vitl16-pretrain-sat493m',
        img_mean=[0.430, 0.411, 0.296],
        img_std=[0.213, 0.156, 0.143],
    ):
        super(Dinov3SatConfig, self).__init__()
        self.model_name = model_name
        self.img_mean = img_mean
        self.img_std = img_std

    def from_dict(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
        return self

# Earlier releases loaded copies of Meta's weights from these MVRL repos. Meta's weights are
# gated under the DINOv3 License, so rshf now loads them from Meta's repo directly.
_LEGACY_MVRL_REPOS = {"MVRL/dinov3-vitl16-pretrain-sat493m", "MVRL/dinov3_vitl16_sat"}


class Dinov3_Sat(nn.Module, PyTorchModelHubMixin):
    """DINOv3 ViT-L/16 pretrained on SAT-493M satellite imagery.

    The weights are Meta's and are gated: accept the DINOv3 License at
    https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and log in with
    ``hf auth login`` before loading.

    Example:
        >>> from rshf.dinov3_sat import Dinov3_Sat
        >>> model = Dinov3_Sat()
    """
    def __init__(self, config: ConfigInput = None):
        super().__init__()
        self.config = Dinov3SatConfig() if config is None else as_config(config)
        self.model = AutoModel.from_pretrained(self.config.model_name)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=None, *args, **kwargs):
        """Load the model. Called with no argument (or a retired MVRL repo id), it loads
        Meta's weights directly; any other id or path uses the usual Hub loader."""
        if pretrained_model_name_or_path is None or str(pretrained_model_name_or_path) in _LEGACY_MVRL_REPOS:
            if pretrained_model_name_or_path is not None:
                warnings.warn(
                    f"'{pretrained_model_name_or_path}' is no longer needed: Dinov3_Sat() loads Meta's "
                    "weights directly from facebook/dinov3-vitl16-pretrain-sat493m.",
                    FutureWarning,
                    stacklevel=2,
                )
            return cls()
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
    
    def transform(self, x, size=224):
        preprocess = transforms.Compose([
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.Normalize(mean=self.config.img_mean, std=self.config.img_std),
        ])
        return preprocess(x)
        
    
    def forward(self, x):
        return self.model(x)
