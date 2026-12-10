import re
from pathlib import Path
from typing import Optional

from torch import nn
import math
import torch
import torch.nn.functional as F
from einops import rearrange
import numpy as np
from .spherical_harmonics import SphericalHarmonics
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download
from transformers import PretrainedConfig


class SatClipConfig(PretrainedConfig):
    """
    Configuration class to store the configuration of a `SatClip` model.

    SatClip has a fixed architecture with no configurable parameters.
    This class is provided for consistency with other models in the library.
    """
    def __init__(self):
        super(SatClipConfig, self).__init__()

    def from_dict(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
        return self

def exists(val):
    return val is not None

def cast_tuple(val, repeat = 1):
    return val if isinstance(val, tuple) else ((val,) * repeat)

"""Sinusoidal Representation Network (SIREN)"""
class SirenNet(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers, w0 = 1., w0_initial = 30., use_bias = True, final_activation = None, degreeinput = False, dropout = True):
        super().__init__()
        self.num_layers = num_layers
        self.dim_hidden = dim_hidden
        self.degreeinput = degreeinput

        self.layers = nn.ModuleList([])
        for ind in range(num_layers):
            is_first = ind == 0
            layer_w0 = w0_initial if is_first else w0
            layer_dim_in = dim_in if is_first else dim_hidden

            self.layers.append(Siren(
                dim_in = layer_dim_in,
                dim_out = dim_hidden,
                w0 = layer_w0,
                use_bias = use_bias,
                is_first = is_first,
                dropout = dropout
            ))

        final_activation = nn.Identity() if not exists(final_activation) else final_activation
        self.last_layer = Siren(dim_in = dim_hidden, dim_out = dim_out, w0 = w0, use_bias = use_bias, activation = final_activation, dropout = False)

    def forward(self, x, mods = None):

        # do some normalization to bring degrees in a -pi to pi range
        if self.degreeinput:
            x = torch.deg2rad(x) - torch.pi

        mods = cast_tuple(mods, self.num_layers)

        for layer, mod in zip(self.layers, mods):
            x = layer(x)

            if exists(mod):
                x *= rearrange(mod, 'd -> () d')

        return self.last_layer(x)
    
class Sine(nn.Module):
    def __init__(self, w0 = 1.):
        super().__init__()
        self.w0 = w0
    def forward(self, x):
        return torch.sin(self.w0 * x)

class Siren(nn.Module):
    def __init__(self, dim_in, dim_out, w0 = 1., c = 6., is_first = False, use_bias = True, activation = None, dropout = False):
        super().__init__()
        self.dim_in = dim_in
        self.is_first = is_first
        self.dim_out = dim_out
        self.dropout = dropout

        weight = torch.zeros(dim_out, dim_in)
        bias = torch.zeros(dim_out) if use_bias else None
        self.init_(weight, bias, c = c, w0 = w0)

        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if use_bias else None
        self.activation = Sine(w0) if activation is None else activation

    def init_(self, weight, bias, c, w0):
        dim = self.dim_in

        w_std = (1 / dim) if self.is_first else (math.sqrt(c / dim) / w0)
        weight.uniform_(-w_std, w_std)

        if exists(bias):
            bias.uniform_(-w_std, w_std)

    def forward(self, x):
        out =  F.linear(x, self.weight, self.bias)
        if self.dropout:
            out = F.dropout(out, training=self.training)
        out = self.activation(out)
        return out

def get_positional_encoding(legendre_polys=40, harmonics_calculation='analytic'):
    return SphericalHarmonics(legendre_polys=legendre_polys,
                                harmonics_calculation=harmonics_calculation)


def get_neural_network(input_dim, num_classes=256, dim_hidden=512, num_layers=2):
    return SirenNet(
            dim_in=input_dim,
            dim_hidden=dim_hidden,
            num_layers=num_layers,
            dim_out=num_classes
        )

class LocationEncoder(nn.Module):
    def __init__(self, legendre_polys=40, embed_dim=256):
        super().__init__()
        self.posenc = get_positional_encoding(legendre_polys)
        self.nnet = get_neural_network(self.posenc.embedding_dim, num_classes=embed_dim)

    def forward(self, x):
        x = self.posenc(x)
        return self.nnet(x)


# SatCLIP's Sentinel-2 image encoders: timm models with 13 input bands, initialised from
# SSL4EO-S12 MoCo weights and trained with SatCLIP (microsoft/satclip, model.py).
VISION_ENCODERS = {
    "resnet18": "resnet18",
    "resnet50": "resnet50",
    "vit16": "vit_small_patch16_224",
}

# Microsoft's releases on the Hugging Face Hub (MIT): repository -> checkpoint file.
CHECKPOINTS = {
    f"microsoft/SatCLIP-{vision}-L{L}": f"satclip-{vision.lower()}-l{L}.ckpt"
    for vision in ("ResNet18", "ResNet50", "ViT16") for L in (10, 40)
}

# Sentinel-2 bands of the image encoder, in order. SatCLIP was trained on 12-band L2A
# images (S2-100K) with B10 inserted as a band of zeros.
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
B10_INDEX = S2_BANDS.index("B10")


class SatClip(nn.Module, PyTorchModelHubMixin):
    """SatCLIP location encoder and, optionally, its Sentinel-2 image encoder.

    ``SatClip()`` (and ``MVRL/satclip-loc-enc-vit16-l40``) is the location encoder only.
    ``SatClip.from_pretrained("microsoft/SatCLIP-ViT16-L40")`` loads one of Microsoft's
    six releases (``CHECKPOINTS``) with both encoders.

    Args:
        vision_encoder: ``None`` (location only), ``"resnet18"``, ``"resnet50"`` or ``"vit16"``.
        legendre_polys: spherical-harmonic degree L of the location encoder (10 or 40).
        embed_dim: size of the shared embedding space.
    """

    def __init__(self, vision_encoder: Optional[str] = None, legendre_polys: int = 40, embed_dim: int = 256):
        super().__init__()
        self.location = LocationEncoder(legendre_polys, embed_dim)
        self.location = self.location.double()
        if vision_encoder is not None:
            if vision_encoder not in VISION_ENCODERS:
                raise ValueError(f"vision_encoder must be one of {sorted(VISION_ENCODERS)} or None, got {vision_encoder!r}")
            import timm

            self.visual = timm.create_model(
                VISION_ENCODERS[vision_encoder], pretrained=False, in_chans=len(S2_BANDS), num_classes=embed_dim,
            )

    def forward(self, x):
        return self.location(x)

    def encode_location(self, coords):
        """Embed ``(lon, lat)`` coordinates in degrees, shape ``(B, 2)``. Returns float64 ``(B, embed_dim)``."""
        return self.location(coords.double())

    def encode_image(self, images):
        """Embed preprocessed Sentinel-2 images, shape ``(B, 13, H, W)`` (see ``preprocess``).

        The ViT-16 encoder takes 224 x 224 pixels; the ResNets were trained on 256 x 256 crops.
        Returns ``(B, embed_dim)``, not normalised (as in SatCLIP's ``encode_image``).
        """
        if not hasattr(self, "visual"):
            raise RuntimeError(
                "This SatClip has no image encoder. Load one of the microsoft/SatCLIP-* checkpoints, "
                "e.g. SatClip.from_pretrained('microsoft/SatCLIP-ViT16-L40')."
            )
        weight = next(self.visual.parameters())
        return self.visual(images.to(device=weight.device, dtype=weight.dtype))

    @staticmethod
    def preprocess(images):
        """Scale Sentinel-2 L2A digital numbers as in SatCLIP's training: divide by 10000, B10 = 0.

        ``images``: tensor ``(B, 12, H, W)`` with bands B01-B09, B8A, B11, B12 in the order of
        ``S2_BANDS`` without B10 (the S2-100K layout), or ``(B, 13, H, W)`` in ``S2_BANDS`` order.
        B10 is set to zero either way, because SatCLIP was trained with a zero B10.
        """
        images = torch.as_tensor(images).float() / 10000.0
        if images.shape[1] == len(S2_BANDS) - 1:
            zeros = images.new_zeros(images.shape[0], 1, *images.shape[2:])
            return torch.cat([images[:, :B10_INDEX], zeros, images[:, B10_INDEX:]], dim=1)
        if images.shape[1] == len(S2_BANDS):
            images = images.clone()
            images[:, B10_INDEX] = 0
            return images
        raise ValueError(f"Expected 12 or 13 Sentinel-2 bands in dimension 1, got shape {tuple(images.shape)}")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *, revision=None, cache_dir=None,
                        local_files_only=False, token=None, **kwargs):
        """Load ``MVRL/satclip-loc-enc-vit16-l40`` (location only), one of Microsoft's
        ``microsoft/SatCLIP-*`` releases or a local SatCLIP ``.ckpt`` file (both encoders),
        or a model saved with ``save_pretrained``."""
        name = str(pretrained_model_name_or_path)
        if name in CHECKPOINTS and not Path(name).exists():
            if kwargs:
                raise TypeError(f"Unsupported options for the official weights: {', '.join(kwargs)}")
            name = hf_hub_download(name, CHECKPOINTS[name], revision=revision, cache_dir=cache_dir,
                                   local_files_only=local_files_only, token=token)
        if name.endswith(".ckpt") and Path(name).is_file():
            return cls._from_lightning_checkpoint(name)
        return super().from_pretrained(
            pretrained_model_name_or_path, revision=revision, cache_dir=cache_dir,
            local_files_only=local_files_only, token=token, **kwargs,
        )

    @classmethod
    def _from_lightning_checkpoint(cls, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        hparams = ckpt["hyper_parameters"]
        match = re.fullmatch(r"moco_(resnet18|resnet50|vit16)", str(hparams["vision_layers"]))
        if (match is None or hparams.get("le_type") != "sphericalharmonics" or hparams.get("pe_type") != "siren"
                or hparams.get("capacity") != 512 or hparams.get("num_hidden_layers") != 2):
            raise ValueError(f"Unsupported SatCLIP checkpoint {path}: {hparams}")
        model = cls(vision_encoder=match[1], legendre_polys=hparams["legendre_polys"], embed_dim=hparams["embed_dim"])
        prefixes = ("model.visual.", "model.location.")
        state = {key[len("model."):]: value for key, value in ckpt["state_dict"].items() if key.startswith(prefixes)}
        model.load_state_dict(state, strict=True)
        return model.eval()
