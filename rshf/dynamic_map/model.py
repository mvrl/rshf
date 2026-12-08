"""Dynamic Map of Visual Appearance (Salem, Workman, Jacobs, CVPR 2020).

Adapted from mvrl/dynamic_map2 (dm2/model.py, commit 8feb334), Apache-2.0 License.

Architecture (CVPR 2020 Sec. 4.3, Fig. 5):
  - ``time_net``: MLP ``[TIME_DIMS[time_enc], 256, 512, ctx]``
  - ``loc_net``: MLP ``[3, 256, 512, ctx]`` over WGS84 ECEF coordinates
  - ``place_heads[name]``: per-attribute MLP ``[place_dim, 256, ctx]`` over a frozen
    per-location overhead feature (2048-d ImageNet ResNet-50 V2 for ``-repro``, or
    192-d multi-scale AlphaEarth 2017 for ``-modern``)
  - ``estimators[name]``: per-attribute MLP ``[n_in, 256, 512, K]`` producing 512-d
    penultimate geo-temporal appearance embeddings (returned by default) and
    optional ``places`` (365) / ``transient`` (40) logits.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from PIL import Image

from . import encodings as E

DEFAULT_HEADS = {"places": 365, "transient": 40}

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _mlp(dims: Sequence[int], last_act: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if last_act or i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DynamicMap(nn.Module, PyTorchModelHubMixin):
    """Geo-temporal visual appearance encoder from Salem et al. (CVPR 2020).

    Maps ``(lat, lon, month, hour)`` and an optional per-place overhead feature to a
    512-d penultimate embedding (default, ``return_feats=True``) or to raw Places365
    and Transient Attributes logits (``return_feats=False``).

    Example:
        >>> import torch
        >>> from rshf.dynamic_map import DynamicMap
        >>> model = DynamicMap.from_pretrained("MVRL/dynamic-map-repro").eval()
        >>> lat = torch.tensor([38.63, 37.77])
        >>> lon = torch.tensor([-90.20, -122.42])
        >>> month = torch.tensor([7.0, 1.0])
        >>> hour = torch.tensor([14.0, 20.0])
        >>> place = torch.randn(2, 2048)
        >>> emb = model(lat, lon, month, hour, place)
    """

    def __init__(
        self,
        place_dim: int = 2048,
        time_enc: str = "original",
        use_time: bool = True,
        use_loc: bool = True,
        use_place: bool = True,
        heads: Optional[dict[str, int]] = None,
        ctx: int = 128,
    ):
        super().__init__()
        if time_enc not in E.TIME_DIMS:
            raise ValueError(
                f"Unknown time_enc {time_enc!r}. Choose from {', '.join(E.TIME_DIMS)}."
            )
        if not (use_time or use_loc or use_place):
            raise ValueError("At least one of use_time, use_loc, or use_place must be True.")
        if heads is None:
            heads = dict(DEFAULT_HEADS)
        else:
            heads = {str(k): int(v) for k, v in heads.items()}
        if not heads:
            raise ValueError("heads must contain at least one attribute head.")
        if use_place and place_dim <= 0:
            raise ValueError(f"place_dim must be positive when use_place=True, got {place_dim}.")

        self.place_dim = int(place_dim)
        self.time_enc = str(time_enc)
        self.use_time = bool(use_time)
        self.use_loc = bool(use_loc)
        self.use_place = bool(use_place)
        self.heads = heads
        self.ctx = int(ctx)
        self.embed_dim = 512

        c = self.ctx
        self.time_net = _mlp([E.TIME_DIMS[self.time_enc], 256, 512, c]) if self.use_time else None
        self.loc_net = _mlp([3, 256, 512, c]) if self.use_loc else None
        n_in = c * (int(self.use_time) + int(self.use_loc) + int(self.use_place))
        self.place_heads = nn.ModuleDict()
        self.estimators = nn.ModuleDict()
        for name, k in self.heads.items():
            if self.use_place:
                self.place_heads[name] = _mlp([self.place_dim, 256, c])
            self.estimators[name] = _mlp([n_in, 256, 512, k], last_act=False)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        self._backbone_cache: dict[str, nn.Module] = {}

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _as_1d(
        self,
        value: Union[float, int, Sequence[float], np.ndarray, torch.Tensor],
        batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        if tensor.ndim == 0:
            size = 1 if batch_size is None else batch_size
            return tensor.expand(size).clone()
        if tensor.ndim != 1:
            raise ValueError(f"Expected 1-D input tensor, got shape {tuple(tensor.shape)}.")
        if batch_size is not None and tensor.shape[0] != batch_size:
            raise ValueError(
                f"Batch size mismatch: expected {batch_size}, got {tensor.shape[0]}."
            )
        return tensor

    def encode_time(
        self,
        lat: torch.Tensor,
        lon: torch.Tensor,
        month: torch.Tensor,
        hour: torch.Tensor,
        doy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode time using ``self.time_enc`` (``original``, ``cyclic``, or ``solar``)."""
        if self.time_enc == "original":
            return E.time_original(month, hour)
        if self.time_enc == "cyclic":
            return E.time_cyclic(month, hour)
        if doy is None:
            doy = (month - 1.0) * 30.44 + 15.0
        return E.time_solar(lat, lon, doy, hour)

    def contexts(
        self,
        lat: torch.Tensor,
        lon: torch.Tensor,
        month: torch.Tensor,
        hour: torch.Tensor,
        doy: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        """Compute active time and location context vectors (each ``(N, ctx)``)."""
        out: list[torch.Tensor] = []
        if self.time_net is not None:
            out.append(self.time_net(self.encode_time(lat, lon, month, hour, doy)))
        if self.loc_net is not None:
            out.append(self.loc_net(E.ecef(lat, lon)))
        return out

    def _prepare_inputs(
        self,
        lat,
        lon,
        month,
        hour,
        place=None,
        doy=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        lat_t = self._as_1d(lat)
        n = lat_t.shape[0]
        lon_t = self._as_1d(lon, batch_size=n)
        month_t = self._as_1d(month, batch_size=n)
        hour_t = self._as_1d(hour, batch_size=n)
        doy_t = None if doy is None else self._as_1d(doy, batch_size=n)

        place_t: Optional[torch.Tensor] = None
        if self.use_place:
            if place is None:
                raise ValueError(
                    f"place features of shape ({n}, {self.place_dim}) are required when use_place=True."
                )
            place_t = torch.as_tensor(place, dtype=torch.float32, device=self.device)
            if place_t.ndim == 1 and n == 1:
                place_t = place_t.unsqueeze(0)
            if place_t.ndim != 2 or place_t.shape != (n, self.place_dim):
                raise ValueError(
                    f"Expected place shape ({n}, {self.place_dim}), got {tuple(place_t.shape)}."
                )
        return lat_t, lon_t, month_t, hour_t, place_t, doy_t

    def forward(
        self,
        lat,
        lon,
        month,
        hour,
        place=None,
        *,
        doy=None,
        head: str = "places",
        return_feats: bool = True,
    ) -> Union[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            lat: ``(N,)`` latitude in degrees.
            lon: ``(N,)`` longitude in degrees.
            month: ``(N,)`` or scalar month in ``1..12``.
            hour: ``(N,)`` or scalar hour in ``0..23`` (UTC for ``time_enc="solar"``).
            place: ``(N, place_dim)`` per-location overhead features when ``use_place=True``.
            doy: Optional ``(N,)`` or scalar day-of-year ``1..366`` for ``time_enc="solar"``.
            head: Attribute head whose 512-d penultimate embedding is returned when
                ``return_feats=True`` (``"places"`` or ``"transient"``).
            return_feats: If ``True`` (default), return the ``(N, 512)`` penultimate
                embedding for ``head``. If ``False``, return ``{name: logits}`` for every
                head (apply ``softmax(-1)`` to ``places`` and ``sigmoid()`` to ``transient``).
        """
        lat_t, lon_t, month_t, hour_t, place_t, doy_t = self._prepare_inputs(
            lat, lon, month, hour, place=place, doy=doy
        )
        ctx = self.contexts(lat_t, lon_t, month_t, hour_t, doy=doy_t)
        if return_feats:
            if head not in self.estimators:
                raise ValueError(
                    f"Unknown head {head!r}. Choose from {', '.join(self.estimators)}."
                )
            parts = ([self.place_heads[head](place_t)] if self.use_place else []) + ctx
            return self.estimators[head][:-1](torch.cat(parts, -1))

        out: dict[str, torch.Tensor] = {}
        for name, est in self.estimators.items():
            parts = ([self.place_heads[name](place_t)] if self.use_place else []) + ctx
            out[name] = est(torch.cat(parts, -1))
        return out

    @torch.no_grad()
    def embed(
        self,
        lat,
        lon,
        month=7.0,
        hour=12.0,
        place=None,
        *,
        doy=None,
        head: str = "places",
    ) -> torch.Tensor:
        """Return the ``(N, 512)`` penultimate embedding without gradients."""
        return self.forward(
            lat, lon, month, hour, place=place, doy=doy, head=head, return_feats=True
        )

    @staticmethod
    def preprocess_overhead(
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
    ) -> torch.Tensor:
        """Resize overhead RGB images to ``224x224`` and apply ImageNet normalization.

        Matches the frozen ImageNet ResNet-50 V2 feature extractor used to train
        ``MVRL/dynamic-map-repro``.
        """
        mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        if isinstance(images, torch.Tensor):
            x = images.float()
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if x.ndim != 4 or x.shape[1] != 3:
                raise ValueError(f"Expected (B, 3, H, W) tensor, got {tuple(x.shape)}.")
            if x.shape[-2:] != (224, 224):
                x = nn.functional.interpolate(
                    x, size=(224, 224), mode="bilinear", align_corners=False
                )
            return (x - mean.to(x.device)) / std.to(x.device)

        if isinstance(images, Image.Image):
            images = [images]
        tensors = []
        for image in images:
            resized = image.convert("RGB").resize((224, 224), Image.BILINEAR)
            arr = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255.0
            tensors.append(arr)
        if not tensors:
            raise ValueError("images must be non-empty.")
        batch = torch.stack(tensors, dim=0)
        return (batch - mean) / std

    @torch.no_grad()
    def extract_place_features(
        self,
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
    ) -> torch.Tensor:
        """Extract 2048-d ImageNet ResNet-50 V2 overhead features for ``-repro`` checkpoints.

        Lazily instantiates torchvision's ``ResNet50_Weights.IMAGENET1K_V2`` backbone
        on first call (weights are not bundled inside ``DynamicMap`` checkpoints).
        """
        backbone = self._backbone_cache.get("resnet50")
        if backbone is None:
            from torchvision.models import ResNet50_Weights, resnet50

            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            backbone.fc = nn.Identity()
            backbone = backbone.eval()
            self._backbone_cache["resnet50"] = backbone
        backbone.to(self.device)
        batch = self.preprocess_overhead(images).to(self.device)
        return backbone(batch).float()
