"""Prithvi-EO-2.0 encoders (IBM, NASA and Jülich Supercomputing Centre; Apache-2.0).

Loads the official weights from the ``ibm-nasa-geospatial/Prithvi-EO-2.0-*`` repositories on
the Hugging Face Hub. The encoder code is vendored in ``_prithvi_mae.py``.
"""

import json
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download

from ..registry import PRITHVI2_CHECKPOINTS
from ._prithvi_mae import PrithviViT


# Weight file in each official repository.
CHECKPOINTS = dict(zip(PRITHVI2_CHECKPOINTS, (
    "Prithvi_EO_V2_tiny_TL.pt",
    "Prithvi_EO_V2_100M_TL.pt",
    "Prithvi_EO_V2_300M.pt",
    "Prithvi_EO_V2_300M_TL.pt",
    "Prithvi_EO_V2_600M.pt",
    "Prithvi_EO_V2_600M_TL.pt",
)))
DEFAULT_CHECKPOINT = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"

# HLS bands in input order: Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2. Mean and std are
# in HLS reflectance units (reflectance x 10000), from the official config.json.
HLS_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07"]
HLS_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
HLS_STD = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
# The official inference.py maps HLS no-data pixels (-9999) to this value instead of normalizing them.
NO_DATA = -9999.0
NO_DATA_FLOAT = 0.0001

# Fields of the official config.json ("pretrained_cfg") that describe the encoder.
_CONFIG_FIELDS = (
    "img_size", "patch_size", "num_frames", "in_chans", "embed_dim", "depth", "num_heads",
    "mlp_ratio", "coords_encoding", "coords_scale_learn", "bands", "mean", "std",
)


class PrithviEO2(nn.Module, PyTorchModelHubMixin):
    """Prithvi-EO-2.0 ViT encoder for multi-temporal HLS imagery.

    ``forward`` returns the output tokens of the encoder, (B, 1 + T * h * w, D), with the CLS
    token first and no masking. The ``-TL`` models also take the acquisition dates and the
    location of each sample; both are optional.

    Example:
        >>> from rshf.prithvi2 import PrithviEO2
        >>> model = PrithviEO2.from_pretrained("ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL")
        >>> tokens = model(model.normalize(hls), temporal_coords=[[[2018, 26], ...]], location_coords=[[19.4, -99.1]])
        >>> emb = tokens[:, 1:].mean(dim=1)  # (B, D) mean of the patch tokens
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: Sequence[int] = (1, 16, 16),
        num_frames: int = 4,
        in_chans: int = 6,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        coords_encoding: Optional[List[str]] = None,
        coords_scale_learn: bool = False,
        bands: Optional[List[str]] = None,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
    ):
        super().__init__()
        self.bands = list(bands or HLS_BANDS)
        self.mean = list(mean or HLS_MEAN)
        self.std = list(std or HLS_STD)
        if not len(self.mean) == len(self.std) == in_chans:
            raise ValueError(f"mean and std need {in_chans} values, one per input band")
        self.encoder = PrithviViT(
            img_size=img_size,
            patch_size=patch_size,
            num_frames=num_frames,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            coords_encoding=list(coords_encoding or []),
            coords_scale_learn=coords_scale_learn,
        )

    # ------------------------------------------------------------------ loading

    @staticmethod
    def _config_constructor_fields(fields):
        if "pretrained_cfg" in fields:
            cfg = fields["pretrained_cfg"]
            return {key: cfg[key] for key in _CONFIG_FIELDS if key in cfg}
        return fields

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=DEFAULT_CHECKPOINT, *, revision=None,
                        cache_dir=None, local_files_only=False, token=None, **kwargs):
        """Load an official Prithvi-EO-2.0 release or a model saved with ``save_pretrained``.

        Args:
            pretrained_model_name_or_path: one of ``CHECKPOINTS`` (default
                ``"ibm-nasa-geospatial/Prithvi-EO-2.0-300M"``), a local copy of one of these
                repositories (a folder with ``config.json`` and the ``.pt`` weights), or an
                rshf export.
            revision: Hub branch, tag or commit.
        """
        name = str(pretrained_model_name_or_path)
        path = Path(name)
        if name in CHECKPOINTS and not path.exists():
            if kwargs:
                raise TypeError(f"Unsupported options for the official weights: {', '.join(kwargs)}")
            download = dict(revision=revision, cache_dir=cache_dir, local_files_only=local_files_only, token=token)
            config = hf_hub_download(name, "config.json", **download)
            weights = hf_hub_download(name, CHECKPOINTS[name], **download)
            return cls._from_official(config, weights)
        if path.is_dir() and _is_official_config(path / "config.json"):
            weights = sorted(path.glob("Prithvi_EO_V2_*.pt"))
            if len(weights) != 1:
                raise FileNotFoundError(f"Expected one Prithvi_EO_V2_*.pt file in {path}, found {len(weights)}")
            return cls._from_official(path / "config.json", weights[0])
        return super().from_pretrained(
            pretrained_model_name_or_path, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only, token=token, **kwargs,
        ).eval()

    @classmethod
    def _from_official(cls, config_path, weights_path):
        with open(config_path, encoding="utf-8") as stream:
            model = cls(**cls._config_constructor_fields(json.load(stream)))
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        # Keep the encoder. The fixed sin-cos position embedding is recomputed, as in the
        # official inference.py, which also drops it from the checkpoint.
        state = {
            key[len("encoder."):]: value for key, value in state.items()
            if key.startswith("encoder.") and not key.endswith("pos_embed")
        }
        missing, unexpected = model.encoder.load_state_dict(state, strict=False)
        missing = [key for key in missing if key != "pos_embed"]
        if missing or unexpected:
            raise RuntimeError(
                f"Prithvi-EO-2.0 weights {weights_path} do not match the encoder: "
                f"missing {missing[:3]}, unexpected {unexpected[:3]}"
            )
        return model.eval()

    # ------------------------------------------------------------------ inputs

    @property
    def has_temporal_encoding(self) -> bool:
        return self.encoder.temporal_encoding

    @property
    def has_location_encoding(self) -> bool:
        return self.encoder.location_encoding

    def normalize(self, x: torch.Tensor, nodata: Optional[float] = NO_DATA) -> torch.Tensor:
        """Standardize HLS reflectance (x 10000) with the model's per-band mean and std.

        ``x`` is (B, C, T, H, W) or (B, C, H, W) with the bands in ``self.bands`` order.
        Pixels equal to ``nodata`` become 0.0001, as in the official inference.py.
        """
        x = torch.as_tensor(x).float()
        shape = (1, -1) + (1,) * (x.dim() - 2)
        mean = torch.tensor(self.mean, device=x.device).view(shape)
        std = torch.tensor(self.std, device=x.device).view(shape)
        out = (x - mean) / std
        if nodata is not None:
            out = torch.where(x == nodata, torch.full_like(out, NO_DATA_FLOAT), out)
        return out

    def _coords(self, x, temporal_coords, location_coords):
        device = self.encoder.cls_token.device
        if temporal_coords is not None:
            if not self.has_temporal_encoding:
                warnings.warn("This Prithvi-EO-2.0 model has no temporal encoding; temporal_coords is ignored.")
                temporal_coords = None
            else:
                temporal_coords = torch.as_tensor(temporal_coords, dtype=torch.float32, device=device)
                frames = x.shape[2] if x.dim() == 5 else 1
                if temporal_coords.shape != (x.shape[0], frames, 2):
                    raise ValueError(
                        f"temporal_coords must be (batch, timesteps, 2) = ({x.shape[0]}, {frames}, 2) "
                        f"[year, day of year], got {tuple(temporal_coords.shape)}"
                    )
        if location_coords is not None:
            if not self.has_location_encoding:
                warnings.warn("This Prithvi-EO-2.0 model has no location encoding; location_coords is ignored.")
                location_coords = None
            else:
                location_coords = torch.as_tensor(location_coords, dtype=torch.float32, device=device)
                if location_coords.shape != (x.shape[0], 2):
                    raise ValueError(
                        f"location_coords must be (batch, 2) = ({x.shape[0]}, 2) [lat, lon], "
                        f"got {tuple(location_coords.shape)}"
                    )
        return temporal_coords, location_coords

    # ------------------------------------------------------------------ encoding

    def forward(self, x: torch.Tensor, temporal_coords=None, location_coords=None) -> torch.Tensor:
        """Encode normalized HLS input into tokens.

        Args:
            x: (B, C, T, H, W) normalized input (see ``normalize``); (B, C, H, W) is one timestep.
            temporal_coords: optional (B, T, 2) [year, day of year] per timestep (``-TL`` models).
            location_coords: optional (B, 2) [latitude, longitude] in degrees (``-TL`` models).

        Returns:
            (B, 1 + T * h * w, D) tokens, CLS first, from the final layer norm. For a single
            embedding per sample, average the patch tokens: ``tokens[:, 1:].mean(dim=1)``.
        """
        return self.encoder(x, *self._coords(x, temporal_coords, location_coords))

    def forward_features(self, x: torch.Tensor, temporal_coords=None, location_coords=None) -> List[torch.Tensor]:
        """Tokens after each transformer block (the last one layer-normed), as in the official code."""
        return self.encoder.forward_features(x, *self._coords(x, temporal_coords, location_coords))


def _is_official_config(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as stream:
        return "pretrained_cfg" in json.load(stream)
