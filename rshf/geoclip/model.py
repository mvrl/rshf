import torch
import torch.nn as nn
from typing import Optional
from torch import Tensor
import numpy as np
from huggingface_hub import PyTorchModelHubMixin
from transformers import PretrainedConfig

from .._config import ConfigInput, as_config

# The authors' own Hub release of the full model (image MLP + location encoder, MIT).
AUTHOR_REPO = "VicenteVivanco/geoclip-geolocation"
_AUTHOR_MODEL_TYPE = "geoclip-geolocation"
_HUB_OPTIONS = ("revision", "token", "cache_dir", "local_files_only", "force_download")

# Constants
A1 = 1.340264
A2 = -0.081106
A3 = 0.000893
A4 = 0.003796
SF = 66.50336

@torch.jit.script
def gaussian_encoding(
        v: Tensor,
        b: Tensor) -> Tensor:
    r"""Computes :math:`\gamma(\mathbf{v}) = (\cos{2 \pi \mathbf{B} \mathbf{v}} , \sin{2 \pi \mathbf{B} \mathbf{v}})`
    Args:
        v (Tensor): input tensor of shape :math:`(N, *, \text{input_size})`
        b (Tensor): projection matrix of shape :math:`(\text{encoded_layer_size}, \text{input_size})`
    Returns:
        Tensor: mapped tensor of shape :math:`(N, *, 2 \cdot \text{encoded_layer_size})`
    See :class:`~rff.layers.GaussianEncoding` for more details.
    """
    vp = 2 * np.pi * v @ b.T
    return torch.cat((torch.cos(vp), torch.sin(vp)), dim=-1)


def sample_b(sigma: float, size: tuple) -> Tensor:
    r"""Matrix of size :attr:`size` sampled from from :math:`\mathcal{N}(0, \sigma^2)`
    Args:
        sigma (float): standard deviation
        size (tuple): size of the matrix sampled
    See :class:`~rff.layers.GaussianEncoding` for more details
    """
    return torch.randn(size) * sigma

class GaussianEncoding(nn.Module):
    """Layer for mapping coordinates using random Fourier features"""

    def __init__(self, sigma: Optional[float] = None,
                 input_size: Optional[float] = None,
                 encoded_size: Optional[float] = None,
                 b: Optional[Tensor] = None):
        r"""
        Args:
            sigma (Optional[float]): standard deviation
            input_size (Optional[float]): the number of input dimensions
            encoded_size (Optional[float]): the number of dimensions the `b` matrix maps to
            b (Optional[Tensor], optional): Optionally specify a :attr:`b` matrix already sampled
        Raises:
            ValueError:
                If :attr:`b` is provided and one of :attr:`sigma`, :attr:`input_size`,
                or :attr:`encoded_size` is provided. If :attr:`b` is not provided and one of
                :attr:`sigma`, :attr:`input_size`, or :attr:`encoded_size` is not provided.
        """
        super().__init__()
        if b is None:
            if sigma is None or input_size is None or encoded_size is None:
                raise ValueError(
                    'Arguments "sigma," "input_size," and "encoded_size" are required.')

            b = sample_b(sigma, (encoded_size, input_size))
        elif sigma is not None or input_size is not None or encoded_size is not None:
            raise ValueError('Only specify the "b" argument when using it.')
        self.b = nn.parameter.Parameter(b, requires_grad=False)

    def forward(self, v: Tensor) -> Tensor:
        r"""Computes :math:`\gamma(\mathbf{v}) = (\cos{2 \pi \mathbf{B} \mathbf{v}} , \sin{2 \pi \mathbf{B} \mathbf{v}})`
        Args:
            v (Tensor): input tensor of shape :math:`(N, *, \text{input_size})`
        Returns:
            Tensor: Tensor mapping using random fourier features of shape :math:`(N, *, 2 \cdot \text{encoded_size})`
        """
        return gaussian_encoding(v, self.b)

def equal_earth_projection(L):
    latitude = L[:, 0]
    longitude = L[:, 1]
    latitude_rad = torch.deg2rad(latitude)
    longitude_rad = torch.deg2rad(longitude)
    sin_theta = (torch.sqrt(torch.tensor(3.0)) / 2) * torch.sin(latitude_rad)
    theta = torch.asin(sin_theta)
    denominator = 3 * (9 * A4 * theta**8 + 7 * A3 * theta**6 + 3 * A2 * theta**2 + A1)
    x = (2 * torch.sqrt(torch.tensor(3.0)) * longitude_rad * torch.cos(theta)) / denominator
    y = A4 * theta**9 + A3 * theta**7 + A2 * theta**3 + A1 * theta
    return (torch.stack((x, y), dim=1) * SF) / 180

class LocationEncoderCapsule(nn.Module):
    def __init__(self, sigma, input_size=2, encoded_size=256, dim=512, dropout=None):
        super(LocationEncoderCapsule, self).__init__()
        rff_encoding = GaussianEncoding(sigma=sigma, input_size=input_size, encoded_size=encoded_size)
        self.km = sigma
        layers = [rff_encoding]
        for in_features in (dim, 2 * dim, 2 * dim):
            layers.extend([nn.Linear(in_features, 2 * dim), nn.ReLU()])
            if dropout is not None:
                layers.append(nn.Dropout(dropout))
        self.capsule = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2*dim, dim))

    def forward(self, x):
        x = self.capsule(x)
        x = self.head(x)
        return x

class GeoCLIPImageEncoder(nn.Module):
    """GeoCLIP's image encoder: a frozen CLIP ViT-L/14 image tower followed by a trained MLP.

    `backbone` is either {"repo_id": ..., "revision": ...}, which downloads the CLIP weights, or
    {"vision_config": {...}}, which builds a randomly initialised tower (for tests).
    """
    def __init__(self, backbone, out_dim=512, hub_options=None):
        super().__init__()
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

        if "repo_id" in backbone:
            options = dict(hub_options or {}, revision=backbone.get("revision"))
            self.clip = CLIPVisionModelWithProjection.from_pretrained(backbone["repo_id"], **options)
            self.processor = CLIPImageProcessor.from_pretrained(backbone["repo_id"], **options)
        else:
            self.clip = CLIPVisionModelWithProjection(CLIPVisionConfig(**backbone["vision_config"]))
            size = self.clip.config.image_size
            self.processor = CLIPImageProcessor(size={"shortest_edge": size}, crop_size={"height": size, "width": size})
        self.clip.requires_grad_(False)
        dim = self.clip.config.projection_dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, out_dim))

    def forward(self, images):
        """Embed a PIL image, a list of PIL images, or a (B, 3, H, W) tensor of pixel values
        already preprocessed with `self.processor`."""
        if torch.is_tensor(images):
            pixel_values = images
        else:
            pixel_values = self.processor(images=images, return_tensors="pt")["pixel_values"]
        param = next(self.clip.parameters())
        pixel_values = pixel_values.to(device=param.device, dtype=param.dtype)
        x = self.clip(pixel_values=pixel_values).image_embeds
        return self.mlp(x)


class GeoCLIPConfig(PretrainedConfig):
    def __init__(self, sigma=None, input_size=2, encoded_size=256, dim=512, image_backbone=None):
        super().__init__()
        self.sigma = sigma
        self.input_size = input_size
        self.encoded_size = encoded_size
        self.dim = dim
        # None: location encoder only. Otherwise see `GeoCLIPImageEncoder`.
        self.image_backbone = image_backbone
    
    def from_dict(self, config_dict):
        for key, value in config_dict.items():
            setattr(self, key, value)
        return self


def _read_json(path):
    import json

    with open(path, encoding="utf-8") as f:
        return json.load(f)


class LocationEncoder(nn.Module, PyTorchModelHubMixin):
    def __init__(self, config: ConfigInput, *, _hub_options=None):
        """
        Example Usage:
        >>> from rshf.geoclip import GeoCLIP
        >>> model = GeoCLIP.from_pretrained("MVRL/geoclip-location-encoder")
        >>> locs = torch.FloatTensor([[38.6, -90.2]]) # Lat/Lon
        >>> embeddings = model(locs)

        Location and image encoders from the authors' release
        >>> model = GeoCLIP.from_pretrained("VicenteVivanco/geoclip-geolocation")
        >>> image_embeddings = model.encode_image(images)  # PIL image(s)

        Define GeoCLIP model from scratch
        >>> from rshf.geoclip import GeoCLIP, GeoCLIPConfig
        >>> config = GeoCLIPConfig(sigma=[2, 2**2], input_size=2, encoded_size=256, dim=512)
        >>> model = GeoCLIP(config)
        """
        super(LocationEncoder, self).__init__()
        self.config = as_config(config)
        self.n = len(self.config.sigma)

        for i, s in enumerate(self.config.sigma):
            self.add_module('LocEnc' + str(i), LocationEncoderCapsule(sigma=s, input_size=self.config.input_size, encoded_size=self.config.encoded_size, dim=self.config.dim))

        backbone = getattr(self.config, "image_backbone", None)
        self.image_encoder = None
        if backbone is not None:
            self.image_encoder = GeoCLIPImageEncoder(backbone, out_dim=self.config.dim, hub_options=_hub_options)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        """Load an rshf checkpoint (for example "MVRL/geoclip-location-encoder"), or the
        authors' full release "VicenteVivanco/geoclip-geolocation", which adds the image encoder."""
        source = str(pretrained_model_name_or_path)
        config = cls._author_config(source, kwargs)
        if config is None:
            return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        return cls._from_author_release(source, config, kwargs)

    @staticmethod
    def _file(source, filename, kwargs):
        import os

        if os.path.isdir(source):
            return os.path.join(source, filename)
        from huggingface_hub import hf_hub_download

        options = {k: kwargs[k] for k in _HUB_OPTIONS if k in kwargs}
        return hf_hub_download(source, filename, **options)

    @classmethod
    def _author_config(cls, source, kwargs):
        """The config of the authors' full release, or None for any other checkpoint."""
        if source != AUTHOR_REPO:
            import os

            if not os.path.isfile(os.path.join(source, "config.json")):
                return None
        config = _read_json(cls._file(source, "config.json", kwargs))
        return config if config.get("model_type") == _AUTHOR_MODEL_TYPE else None

    @classmethod
    def _from_author_release(cls, source, config, kwargs):
        from safetensors.torch import load_file

        unsupported = kwargs.keys() - set(_HUB_OPTIONS)
        if unsupported:
            raise TypeError(f"Unsupported options for {source}: {', '.join(sorted(unsupported))}")
        model = cls(
            # A plain dict, so that save_pretrained() writes every field to config.json.
            {"sigma": config["sigma"], "input_size": 2, "encoded_size": 256, "dim": config["embedding_dim"],
             "image_backbone": dict(config["backbone"])},
            _hub_options={k: v for k, v in kwargs.items() if k != "revision"},
        )
        state = {}
        for key, value in load_file(cls._file(source, "model.safetensors", kwargs)).items():
            if key.startswith("location_encoder."):
                state[key[len("location_encoder."):]] = value
            elif key.startswith("image_encoder.mlp."):
                state[key] = value
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("image_encoder.clip.")]
        if missing or unexpected:
            raise RuntimeError(f"{source} does not match GeoCLIP: missing {missing}, unexpected {unexpected}")
        return model.eval()

    def encode_image(self, images):
        """Embed a PIL image, a list of PIL images, or a (B, 3, 224, 224) tensor of CLIP-preprocessed
        pixel values. Returns unnormalised (B, dim) embeddings, like `forward` does for locations."""
        if self.image_encoder is None:
            raise ValueError(
                f"This GeoCLIP checkpoint has no image encoder. Load {AUTHOR_REPO!r} instead, "
                "which includes both encoders."
            )
        return self.image_encoder(images)

    def forward(self, location):
        location = equal_earth_projection(location)
        location = location.to(dtype=next(self.parameters(), location).dtype)
        location_features = location.new_zeros((location.shape[0], self.config.dim))

        for i in range(self.n):
            location_features += self._modules['LocEnc' + str(i)](location)
        
        return location_features
