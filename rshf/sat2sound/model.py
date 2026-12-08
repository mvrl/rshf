"""Sat2Sound: satellite images, audio and text in one embedding space (MVRL, MIT License).

Adapted from https://github.com/mvrl/sat2sound (src/engine.py and utilities/utils.py, commit 8652da3).
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download
from PIL import Image
from torchvision import transforms

from ..registry import SAT2SOUND_REPO as HUB_REPO
from ._htsat import HTSAT_Swin_Transformer
from ._layers import FDT, IMAGE_GSD, SatMAEBackbone, SatMetaEncoder


# Checkpoints in MVRL/sat2sound: training imagery x with/without metadata fusion.
CHECKPOINTS = (
    "bingmap_withmeta",
    "bingmap_nometa",
    "sentinel_withmeta",
    "sentinel_nometa",
    "SoundingEarth_withmeta",
    "SoundingEarth_nometa",
)

# Flan-T5 encoder that turns captions into the token features Sat2Sound was trained on.
TEXT_BACKBONE = "google/flan-t5-large"

SAMPLE_RATE = 32000
CLIP_SECONDS = 10

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class _MGACLAPAudio(nn.Module):
    # Keeps the checkpoint's parameter names: audio_encoder.model.audio_enc.*
    def __init__(self):
        super().__init__()
        self.audio_enc = HTSAT_Swin_Transformer(
            spec_size=256, patch_size=4, patch_stride=(4, 4), num_classes=527, embed_dim=96,
            depths=[2, 2, 6, 2], num_heads=[4, 8, 16, 32], window_size=8,
        )


class _AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _MGACLAPAudio()

    def forward(self, waveform):
        enc = self.model.audio_enc
        mel = enc.audio_feats_extractor(waveform)  # (B, 1, 1001, 64)
        return enc(mel)[1]  # token embeddings (B, 32, 768)


class Sat2Sound(nn.Module, PyTorchModelHubMixin):
    """Sat2Sound encoders for overhead images, audio and text.

    All three return L2-normalized 1024-d embeddings in one space, so a dot product
    compares any pair. ``*_withmeta`` checkpoints can also take the location, month
    and hour of the recording when embedding an overhead image.

    Example:
        >>> from rshf.sat2sound import Sat2Sound
        >>> model = Sat2Sound.from_pretrained("MVRL/sat2sound", variant="bingmap_withmeta").eval()
        >>> img = model.encode_image(model.preprocess(pil_images), latlon=[[38.6, -90.2]], month=[5], hour=[13])
        >>> aud = model.encode_audio(waveform, sample_rate=44100)
        >>> txt = model.encode_text(["birds chirping and distant traffic"])
    """

    def __init__(
        self,
        sat_type: str = "bingmap",
        metadata_type: str = "latlong_month_time_asource_tsource",
        fc_dim: int = 1024,
        codebook_size: int = 16000,
        codebook_dim: int = 1024,
        text_backbone: str = TEXT_BACKBONE,
    ):
        super().__init__()
        self.sat_type = sat_type
        self.metadata_type = metadata_type
        self.text_backbone = text_backbone
        self.satmae_backbone = SatMAEBackbone(fc_dim=fc_dim)
        if metadata_type != "none":
            self.sat_encoder = SatMetaEncoder(metadata_type, fc_dim=fc_dim)
        self.audio_encoder = _AudioEncoder()
        self.fdt = FDT(sd_num=codebook_size, sd_dim=codebook_dim, raw_img_ft_dim=fc_dim)
        self._text = None  # (tokenizer, encoder), loaded on first encode_text
        self._text_download_options = {}

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path=HUB_REPO, *, variant="bingmap_withmeta", **kwargs):
        """Load a released checkpoint.

        Args:
            pretrained_model_name_or_path: ``"MVRL/sat2sound"`` (default), or a local
                Lightning ``.ckpt`` file from the Sat2Sound repo.
            variant: which checkpoint in ``MVRL/sat2sound`` to load; one of ``CHECKPOINTS``.
        """
        name = str(pretrained_model_name_or_path)
        if name.endswith(".ckpt") and os.path.isfile(name):
            model = cls._from_lightning_ckpt(name)
        elif name == HUB_REPO:
            if variant not in CHECKPOINTS:
                raise ValueError(f"Unknown Sat2Sound checkpoint {variant!r}; choose one of {CHECKPOINTS}")
            path = hf_hub_download(HUB_REPO, f"sat2sound/{variant}.ckpt", **kwargs)
            model = cls._from_lightning_ckpt(path)
        else:
            model = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        # The text backbone lives in a separate repo with its own revisions.
        model._text_download_options = {
            key: kwargs[key] for key in ("cache_dir", "local_files_only", "token", "force_download") if key in kwargs
        }
        return model

    @classmethod
    def _from_lightning_ckpt(cls, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        hp = ckpt["hyper_parameters"]
        model = cls(
            sat_type=hp["sat_type"],
            metadata_type=hp["metadata_type"],
            fc_dim=hp["fc_dim"],
            codebook_size=hp["codebook_size"],
            codebook_dim=hp["codebook_dim"],
        )
        expected = set(model.state_dict())
        # The checkpoint also holds training-only tensors (logit scales, an unused text head).
        state = {k: v for k, v in ckpt["state_dict"].items() if k in expected}
        missing = expected - set(state)
        if missing:
            raise RuntimeError(f"Sat2Sound checkpoint {path} is missing {len(missing)} weights, e.g. {sorted(missing)[:3]}")
        model.load_state_dict(state)
        return model.eval()

    @property
    def device(self) -> torch.device:
        return self.fdt.space_dict.device

    # ------------------------------------------------------------------ images

    def preprocess(self, images):
        """PIL image(s), paths or uint8 (H, W, 3) arrays -> normalized tensor (B, 3, 224, 224).

        Each image is center-cropped to a square and resized to 224 px, as in Sat2Sound.
        """
        if not isinstance(images, (list, tuple)):
            images = [images]
        out = []
        for image in images:
            if isinstance(image, (str, os.PathLike)):
                image = Image.open(image)
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            image = image.convert("RGB")
            t = transforms.Compose([
                transforms.CenterCrop(min(image.size)),
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                transforms.ToTensor(),
                transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
            ])
            out.append(t(image))
        return torch.stack(out)

    def encode_image(
        self,
        pixel_values,
        latlon=None,
        month=None,
        hour=None,
        audio_source=0,
        caption_source=0,
        zoom_level=1,
    ):
        """Overhead images -> (B, 1024) embeddings.

        Args:
            pixel_values: (B, 3, 224, 224) from :meth:`preprocess`.
            latlon: (B, 2) latitude and longitude in degrees, or None.
            month: (B,) month, 1-12, or None.
            hour: (B,) hour of day, 0-23, or None.
            audio_source, caption_source: the training-data source ids that ``*_withmeta``
                models take as extra tokens (int or (B,)); 0 matches the upstream examples.
                Pass None to leave one out.
            zoom_level: tile zoom relative to the training imagery (scales the ground
                sample distance in the position embedding).

        The metadata arguments are used only by ``*_withmeta`` checkpoints; any left as
        None is masked out, as when it was missing during training.
        """
        x = pixel_values.to(self.device, dtype=torch.float32)
        B = x.shape[0]
        input_res = torch.full((B,), float(zoom_level) * IMAGE_GSD[self.sat_type])
        tokens = self.satmae_backbone(x, input_res=input_res)
        if self.metadata_type != "none":
            tokens = self.sat_encoder(tokens, **self._metadata(B, latlon, month, hour, audio_source, caption_source))
        return F.normalize(self.fdt.img_query_model(tokens, self.fdt.space_dict), dim=-1)

    def _metadata(self, B, latlon, month, hour, audio_source, caption_source):
        dev = self.device

        def column(v, dtype):
            if v is None:
                return None
            v = torch.as_tensor(v, dtype=dtype, device=dev).reshape(-1)
            return v.expand(B) if v.numel() == 1 else v

        meta = {"latlong": None, "month": None, "time": None}
        if latlon is not None:
            ll = torch.as_tensor(latlon, dtype=torch.float32, device=dev).reshape(-1, 2).expand(B, 2)
            lat, lon = ll[:, 0], ll[:, 1]
            meta["latlong"] = torch.stack([
                torch.sin(np.pi * lat / 90), torch.cos(np.pi * lat / 90),
                torch.sin(np.pi * lon / 180), torch.cos(np.pi * lon / 180),
            ], dim=1)
        m = column(month, torch.float32)
        if m is not None:
            meta["month"] = torch.stack([torch.sin(2 * np.pi * m / 12), torch.cos(2 * np.pi * m / 12)], dim=1)
        h = column(hour, torch.float32)
        if h is not None:
            # Sat2Sound encodes the hour on a 23-step cycle.
            meta["time"] = torch.stack([torch.sin(2 * np.pi * h / 23), torch.cos(2 * np.pi * h / 23)], dim=1)
        meta["audio_source"] = column(audio_source, torch.long)
        meta["caption_source"] = column(caption_source, torch.long)
        return meta

    # ------------------------------------------------------------------ audio

    def encode_audio(self, waveform, sample_rate):
        """Mono waveform(s) -> (B, 1024) embeddings.

        Args:
            waveform: (samples,) or (B, samples). Average stereo channels first.
            sample_rate: sample rate of ``waveform`` in Hz; it is resampled to 32 kHz.

        Sat2Sound sees 10 s of audio: longer clips use the first 10 s, shorter ones are zero-padded.
        """
        wav = torch.as_tensor(waveform, dtype=torch.float32)
        if wav.dim() == 1:
            wav = wav[None]
        if sample_rate != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, orig_freq=sample_rate, new_freq=SAMPLE_RATE)
        n = SAMPLE_RATE * CLIP_SECONDS
        wav = wav[:, :n] if wav.shape[1] >= n else F.pad(wav, (0, n - wav.shape[1]))
        tokens = self.audio_encoder(wav.to(self.device))
        return F.normalize(self.fdt.audio_query_model(tokens, self.fdt.space_dict), dim=-1)

    # ------------------------------------------------------------------ text

    def _text_encoder(self):
        if self._text is None:
            from transformers import AutoTokenizer, T5EncoderModel

            tokenizer = AutoTokenizer.from_pretrained(self.text_backbone, **self._text_download_options)
            encoder = T5EncoderModel.from_pretrained(self.text_backbone, **self._text_download_options).eval()
            # Not registered as a submodule: it is frozen and not part of the Sat2Sound weights.
            self._text = (tokenizer, encoder)
        tokenizer, encoder = self._text
        if next(encoder.parameters()).device != self.device:
            encoder.to(self.device)
        return tokenizer, encoder

    def encode_text(self, texts):
        """Captions -> (B, 1024) embeddings.

        Loads the frozen Flan-T5-large encoder (``google/flan-t5-large``) on first use.
        """
        if isinstance(texts, str):
            texts = [texts]
        tokenizer, encoder = self._text_encoder()
        tok = tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            hidden = encoder(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])[0]
        mask = tok["attention_mask"] == 1
        return F.normalize(self.fdt.txt_query_model(hidden, self.fdt.space_dict, mask=mask), dim=-1)
