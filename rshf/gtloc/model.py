"""GT-Loc inference, adapted from Shatwell et al. (ICCV 2025) under CC BY-NC 4.0."""

import math
from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import PyTorchModelHubMixin, constants
from torch import nn
from torchvision.transforms import functional as TF
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from ..geoclip import GeoCLIP
from ..geoclip.model import LocationEncoderCapsule
from ..registry import GTLOC_CHECKPOINT


_BACKBONE = "openai/clip-vit-large-patch14"
_BACKBONE_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
_WEIGHTS_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=170wGyCYLSF3DWOvITIAbtN1OkmDlS4v6&export=download&confirm=t"
)
_WEIGHTS_FILE = "gtloc-387a9bc7999ebebe2748df532b93f9beb2365311aefefb63d5957b553a9a4af7.pt"
_SIGMAS = (1, 16, 256)


class _ImageEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.mlp = nn.Sequential(
            nn.Linear(backbone.config.projection_dim, 768), nn.ReLU(), nn.Linear(768, 512)
        )

    def forward(self, images):
        projected = self.backbone(pixel_values=images, return_dict=True).image_embeds
        return self.mlp(projected)


class _TimeEncoder(nn.ModuleDict):
    def __init__(self):
        # Dropout occupies a layer index in the released time encoder's state dict.
        super().__init__({
            f"TimeEnc{i}": LocationEncoderCapsule(sigma, dropout=0.0)
            for i, sigma in enumerate(_SIGMAS)
        })

    def forward(self, time):
        month, day, hour, minute, second = time.float().unbind(dim=-1)
        month = (month - 1) + (day - 1) * (12 / 365)
        hour = hour + minute * (1 / 60) + second * (1 / 3600)
        angles = torch.stack(
            (2 * math.pi * month / 12 - math.pi, 2 * math.pi * hour / 24 - math.pi), dim=-1
        )
        angles = angles.to(self["TimeEnc0"].capsule[0].b.dtype)
        return sum(capsule(angles) for capsule in self.values())


class GTLoc(nn.Module, PyTorchModelHubMixin, license="cc-by-nc-4.0"):
    """Encode images, local times and latitude/longitude pairs in a shared 512-D space.

    Call each encoder independently or call the model with all three batches.
    ``from_pretrained()`` loads the authors' GT-Loc checkpoint and frozen CLIP
    vision backbone. ``save_pretrained()`` exports both together.
    """

    def __init__(self, vision_config: Optional[dict] = None, *, backbone=None):
        super().__init__()
        if backbone is None:
            if vision_config is None:
                vision_config = dict(
                    hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
                    num_attention_heads=16, patch_size=14, projection_dim=768,
                )
            backbone = CLIPVisionModelWithProjection(CLIPVisionConfig(**vision_config))
        self._hub_mixin_config = {"vision_config": backbone.config.to_dict()}
        self.image_encoder = _ImageEncoder(backbone)
        self.time_encoder = _TimeEncoder()
        self.location_encoder = GeoCLIP(dict(sigma=list(_SIGMAS), input_size=2, encoded_size=256, dim=512))
        self.img_time_logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path=GTLOC_CHECKPOINT, *, backbone=_BACKBONE,
        cache_dir=None, local_files_only=False, revision=None, **kwargs,
    ):
        """Load the official release, a local upstream .pt file, or a saved rshf model.

        For the upstream weights, ``backbone`` can also be a local CLIP directory.
        ``revision`` selects the CLIP revision for these weights, or the model
        revision when loading a standalone Hub export.
        """
        path = Path(pretrained_model_name_or_path)
        official = str(pretrained_model_name_or_path) == GTLOC_CHECKPOINT and not path.exists()
        if not official and (path.is_dir() or path.suffix != ".pt"):
            kwargs.setdefault("strict", True)
            return super().from_pretrained(
                pretrained_model_name_or_path, cache_dir=cache_dir, local_files_only=local_files_only,
                revision=revision, **kwargs,
            ).eval()

        if kwargs:
            raise TypeError(f"Unsupported upstream checkpoint options: {', '.join(kwargs)}")
        local_files_only = local_files_only or constants.HF_HUB_OFFLINE
        if official:
            directory = Path(cache_dir) if cache_dir is not None else Path(torch.hub.get_dir()) / "checkpoints"
            path = directory / _WEIGHTS_FILE
            if local_files_only and not path.is_file():
                raise FileNotFoundError(f"GT-Loc is missing from the offline cache at {path}")
            state = torch.hub.load_state_dict_from_url(
                _WEIGHTS_URL, model_dir=directory, file_name=_WEIGHTS_FILE, map_location="cpu",
                weights_only=True, check_hash=True,
            )
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)

        if revision is None and backbone == _BACKBONE:
            revision = _BACKBONE_REVISION
        vision = CLIPVisionModelWithProjection.from_pretrained(
            backbone, cache_dir=cache_dir, local_files_only=local_files_only, revision=revision,
        )
        model = cls(backbone=vision)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [key for key in missing if not key.startswith("image_encoder.backbone.")]
        if missing or unexpected:
            raise RuntimeError(f"Incompatible GT-Loc weights. Missing keys: {missing}. Unexpected keys: {unexpected}.")
        return model.eval()

    @staticmethod
    def preprocess_image(image, *, ten_crop=False):
        """Apply upstream evaluation preprocessing to a PIL image, returning NCHW crops."""
        image = TF.resize(image, 256, antialias=True).convert("RGB")
        crops = TF.ten_crop(image, 224) if ten_crop else (TF.center_crop(image, 224),)
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        return torch.stack([TF.normalize(TF.to_tensor(crop), mean, std) for crop in crops])

    def forward(self, image, time, location):
        """Return raw image, time and location embeddings, in that order.

        Images are preprocessed NCHW tensors. Time rows contain local month,
        day, hour, minute and second. Location rows contain latitude and
        longitude in degrees.
        """
        return self.image_encoder(image), self.time_encoder(time), self.location_encoder(location)
