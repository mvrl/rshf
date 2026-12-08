"""Cross-view ground/aerial encoders from Workman, Souvenir, Jacobs (ICCV 2015).

Implements the dual-view ground-to-aerial embedding architecture from
*Wide-Area Image Geolocalization with Aerial Reference Imagery* (ICCV 2015,
doi:10.1109/ICCV.2015.451) in three clean, self-contained ``PyTorchModelHubMixin``
variants (``config.json`` + ``model.safetensors``, zero ``weights_only=False``):

  - ``legacy_cvplaces``: exact PyTorch port of the original Caffe ``CVPlacesNet``
    dual AlexNet (205-d Places205 ground encoder + cross-view aerial encoder,
    including Caffe LRN, grouped convolutions, and 256x256 BGR mean buffers).
  - ``repro_alexnet``: like-for-like PyTorch AlexNet reproduction trained on
    CVUSA with the original ICCV 2015 L2 cross-view regression objective
    (1000-d ``fc8`` embeddings).
  - ``modern_convnext``: modernized dual ConvNeXt-Tiny encoder trained on the
    exact same CVUSA split (768-d embeddings; L2 regression or L2-normalized
    symmetric InfoNCE).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from PIL import Image

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

VALID_VARIANTS = ("legacy_cvplaces", "repro_alexnet", "modern_convnext")


class _CaffeAlexNet(nn.Module):
    """Exact PyTorch equivalent of Caffe's Places205 / CVPlaces AlexNet.

    Matches ``cvplaces/ground_deploy.net`` and ``cvplaces/aerial_deploy.net``
    from ``scottworkman/deeplyfound`` layer-for-layer: grouped convolutions on
    ``conv2``/``conv4``/``conv5`` (``groups=2``), cross-channel LRN
    (``size=5, alpha=1e-4, beta=0.75, k=1.0``), ``MaxPool2d(3, 2)``, and
    3 fully connected layers (``9216 -> 4096 -> 4096 -> embed_dim``).
    """

    def __init__(self, embed_dim: int = 205):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 96, kernel_size=11, stride=4, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.norm1 = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=1.0)

        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2, groups=2)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        self.norm2 = nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=1.0)

        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1, groups=2)
        self.conv5 = nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1, groups=2)
        self.pool5 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.fc6 = nn.Linear(256 * 6 * 6, 4096)
        self.drop6 = nn.Dropout(p=0.5)
        self.fc7 = nn.Linear(4096, 4096)
        self.drop7 = nn.Dropout(p=0.5)
        self.fc8 = nn.Linear(4096, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 227, 227):
            raise ValueError(
                f"legacy_cvplaces expects input tensor of shape (B, 3, 227, 227), got {tuple(x.shape)}."
            )
        x = self.norm1(self.pool1(F.relu(self.conv1(x))))
        x = self.norm2(self.pool2(F.relu(self.conv2(x))))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool5(F.relu(self.conv5(x)))
        x = torch.flatten(x, 1)
        x = self.drop6(F.relu(self.fc6(x)))
        x = self.drop7(F.relu(self.fc7(x)))
        return self.fc8(x)


def _build_alexnet(embed_dim: int) -> nn.Module:
    from torchvision.models import alexnet

    net = alexnet(weights=None)
    if embed_dim != 1000:
        net.classifier[6] = nn.Linear(4096, embed_dim)
    return net


def _build_timm_encoder(backbone_name: str, embed_dim: int) -> nn.Module:
    import timm

    backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
    in_dim = int(backbone.num_features)
    if embed_dim == in_dim:
        return backbone
    return nn.Sequential(backbone, nn.Linear(in_dim, embed_dim))


class Workman2015(nn.Module, PyTorchModelHubMixin):
    """Dual-view ground and aerial image encoder (Workman et al., ICCV 2015).

    Exposes ``ground_encoder`` and ``aerial_encoder`` projecting ground-level and
    overhead RGB images into a shared embedding space of dimension ``embed_dim``.

    Example:
        >>> import torch
        >>> from PIL import Image
        >>> from rshf.workman2015 import Workman2015
        >>> model = Workman2015.from_pretrained("MVRL/workman2015-modern").eval()
        >>> img = Image.new("RGB", (256, 256))
        >>> with torch.no_grad():
        ...     g_emb = model.encode_ground(model.preprocess_ground(img))
        ...     a_emb = model.encode_aerial(model.preprocess_aerial(img))
    """

    def __init__(
        self,
        variant: str = "legacy_cvplaces",
        embed_dim: int = 205,
        backbone_name: Optional[str] = None,
        normalize: bool = False,
        use_logit_scale: bool = False,
        image_size: Optional[int] = None,
    ):
        super().__init__()
        if variant not in VALID_VARIANTS:
            raise ValueError(
                f"Unknown variant {variant!r}. Choose from {', '.join(VALID_VARIANTS)}."
            )
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}.")

        self.variant = str(variant)
        self.embed_dim = int(embed_dim)
        self.normalize = bool(normalize)
        self.use_logit_scale = bool(use_logit_scale)

        if self.variant == "legacy_cvplaces":
            self.backbone_name = backbone_name or "caffe_alexnet_places205"
            self.image_size = int(image_size or 227)
            self.ground_encoder: nn.Module = _CaffeAlexNet(embed_dim=self.embed_dim)
            self.aerial_encoder: nn.Module = _CaffeAlexNet(embed_dim=self.embed_dim)
            self.register_buffer("ground_mean_bgr", torch.zeros(3, 256, 256, dtype=torch.float32))
            self.register_buffer("aerial_mean_bgr", torch.zeros(3, 256, 256, dtype=torch.float32))
        elif self.variant == "repro_alexnet":
            self.backbone_name = backbone_name or "torchvision_alexnet"
            self.image_size = int(image_size or 224)
            self.ground_encoder = _build_alexnet(embed_dim=self.embed_dim)
            self.aerial_encoder = _build_alexnet(embed_dim=self.embed_dim)
        else:
            self.backbone_name = backbone_name or "convnext_tiny.fb_in22k_ft_in1k"
            self.image_size = int(image_size or 224)
            self.ground_encoder = _build_timm_encoder(self.backbone_name, embed_dim=self.embed_dim)
            self.aerial_encoder = _build_timm_encoder(self.backbone_name, embed_dim=self.embed_dim)

        if self.use_logit_scale:
            self.logit_scale = nn.Parameter(
                torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32)
            )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode_ground(self, x: torch.Tensor) -> torch.Tensor:
        """Encode preprocessed ground-level image tensor ``(B, 3, H, W)`` -> ``(B, embed_dim)``."""
        emb = self.ground_encoder(x)
        return F.normalize(emb, p=2, dim=-1) if self.normalize else emb

    def encode_aerial(self, x: torch.Tensor) -> torch.Tensor:
        """Encode preprocessed overhead image tensor ``(B, 3, H, W)`` -> ``(B, embed_dim)``."""
        emb = self.aerial_encoder(x)
        return F.normalize(emb, p=2, dim=-1) if self.normalize else emb

    def forward(
        self,
        ground: Optional[torch.Tensor] = None,
        aerial: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, dict[str, torch.Tensor]]:
        """Encode ground and/or aerial image tensors.

        Returns a single ``(B, embed_dim)`` tensor when only one view is passed,
        or ``{"ground": (B, D), "aerial": (B, D)}`` when both views are passed.
        """
        if ground is None and aerial is None:
            raise ValueError("Provide at least one of `ground` or `aerial`.")
        if ground is not None and aerial is None:
            return self.encode_ground(ground)
        if aerial is not None and ground is None:
            return self.encode_aerial(aerial)
        return {
            "ground": self.encode_ground(ground),
            "aerial": self.encode_aerial(aerial),
        }

    def _to_rgb_batch(
        self,
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
        resize_to: int,
    ) -> torch.Tensor:
        if isinstance(images, torch.Tensor):
            x = images.float()
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if x.ndim != 4 or x.shape[1] != 3:
                raise ValueError(f"Expected (B, 3, H, W) tensor, got {tuple(x.shape)}.")
            if x.shape[-2:] != (resize_to, resize_to):
                x = F.interpolate(
                    x, size=(resize_to, resize_to), mode="bilinear", align_corners=False
                )
            return x

        if isinstance(images, Image.Image):
            images = [images]
        tensors = []
        for img in images:
            resized = img.convert("RGB").resize((resize_to, resize_to), Image.BILINEAR)
            arr = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255.0
            tensors.append(arr)
        if not tensors:
            raise ValueError("images must be non-empty.")
        return torch.stack(tensors, dim=0)

    def _preprocess_view(
        self,
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
        view: str,
    ) -> torch.Tensor:
        if self.variant == "legacy_cvplaces":
            # Exact pipeline from scottworkman/deeplyfound/example/example.py:
            # RGB [0, 1] -> resize 256x256 -> RGB->BGR -> [0, 255] -> subtract 256x256 mean -> resize 227x227
            x = self._to_rgb_batch(images, resize_to=256)
            x_bgr = x[:, [2, 1, 0], :, :] * 255.0
            mean_buf = self.ground_mean_bgr if view == "ground" else self.aerial_mean_bgr
            x_bgr = x_bgr - mean_buf.to(device=x_bgr.device, dtype=x_bgr.dtype).unsqueeze(0)
            return F.interpolate(
                x_bgr,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )

        x = self._to_rgb_batch(images, resize_to=self.image_size)
        mean = torch.tensor(_IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def preprocess_ground(
        self,
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
    ) -> torch.Tensor:
        """Preprocess ground-level RGB image(s) for ``encode_ground``."""
        return self._preprocess_view(images, view="ground")

    def preprocess_aerial(
        self,
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
    ) -> torch.Tensor:
        """Preprocess overhead RGB image(s) for ``encode_aerial``."""
        return self._preprocess_view(images, view="aerial")
