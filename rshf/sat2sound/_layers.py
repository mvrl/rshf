# Satellite, metadata and codebook layers of Sat2Sound.
# Adapted from https://github.com/mvrl/sat2sound (commit 8652da3), MIT License:
#   src/models/satmae.py and pos_embed.py (from SatMAE / Scale-MAE / MAE),
#   src/models/meta_encoder.py, and src/models/FDT/ (from https://github.com/yuxiaochen1103/FDT).
# Changes for rshf: Lightning base classes replaced by nn.Module, training-time metadata
# dropout removed (missing metadata is masked instead), and inference-only code paths kept.
# Module and parameter names match the released checkpoints.

import math
from functools import partial

import timm.models.vision_transformer
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer


# Ground sample distance (m/pixel) of the imagery each checkpoint was trained on, at zoom level 1.
IMAGE_GSD = {"sentinel": 10, "bingmap": 0.6, "googleEarth": 0.2}


# ---------------------------------------------------------------------------
# SatMAE ViT-B/16 backbone with resolution-aware position embeddings
# ---------------------------------------------------------------------------

def _sincos_1d(embed_dim, pos):
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega
    out = torch.einsum("m,d->md", pos.reshape(-1), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def get_2d_sincos_pos_embed_with_resolution(embed_dim, grid_size, res, device="cpu"):
    """(n, grid_size**2, embed_dim) sin-cos position embedding scaled by per-image resolution ``res`` (n,)."""
    res = res.to(device)
    grid_h = torch.arange(grid_size, dtype=torch.float32, device=device)
    grid_w = torch.arange(grid_size, dtype=torch.float32, device=device)
    grid = torch.stack(torch.meshgrid(grid_w, grid_h, indexing="xy"), dim=0)
    grid = torch.einsum("chw,n->cnhw", grid, res)
    _, n, h, w = grid.shape
    emb = torch.cat([_sincos_1d(embed_dim // 2, grid[0]), _sincos_1d(embed_dim // 2, grid[1])], dim=1)
    return emb.reshape(n, h * w, embed_dim)


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """SatMAE ViT that returns patch tokens (no class token, no final norm)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        del self.pos_embed
        del self.head
        del self.norm
        del self.cls_token

    def forward(self, x, input_res):
        _, _, h, w = x.shape
        x = self.patch_embed(x)
        num_patches = int((h * w) / (self.patch_embed.patch_size[0] * self.patch_embed.patch_size[1]))
        x = x + get_2d_sincos_pos_embed_with_resolution(
            x.shape[-1], int(num_patches ** 0.5), input_res.cpu(), device=x.device
        )
        for blk in self.blocks:
            x = blk(x)
        return x


class Projector(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.linear2(self.gelu(self.linear1(x)))


class SatMAEBackbone(nn.Module):
    def __init__(self, feat_dim=768, fc_dim=1024):
        super().__init__()
        self.backbone = VisionTransformer(
            embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        self.projector = Projector(feat_dim, fc_dim)

    def forward(self, x, input_res):
        return self.projector(self.backbone(x, input_res=input_res))


# ---------------------------------------------------------------------------
# Metadata fusion (location, month, hour, audio source, caption source)
# ---------------------------------------------------------------------------

AUDIO_SOURCES = 4
CAPTION_SOURCES = 3
_META_DIM = {"latlong": 4, "month": 2, "time": 2}


class _SourceEncoding(nn.Module):
    def __init__(self, sources, fc_dim):
        super().__init__()
        self.source_embed = nn.Embedding(sources, fc_dim)

    def forward(self, x):
        return self.source_embed(x)


class _MetaNet(nn.Module):
    def __init__(self, metadata_type, fc_dim):
        super().__init__()
        self.fc1 = nn.Linear(_META_DIM[metadata_type], 64)
        self.fc2 = nn.Linear(64, fc_dim)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


class MetadataProjector(nn.Module):
    """Embeds each metadata field as one token. A field that is ``None`` is masked out,
    which is how the model saw missing metadata during training."""

    def __init__(self, metadata_type, fc_dim):
        super().__init__()
        self.metadata_type = metadata_type
        if "asource" in metadata_type:
            self.audio_source_fc = _SourceEncoding(AUDIO_SOURCES, fc_dim)
        if "tsource" in metadata_type:
            self.caption_source_fc = _SourceEncoding(CAPTION_SOURCES, fc_dim)
        if "latlong" in metadata_type:
            self.location_fc = _MetaNet("latlong", fc_dim)
        if "month" in metadata_type:
            self.month_fc = _MetaNet("month", fc_dim)
        if "time" in metadata_type:
            self.time_fc = _MetaNet("time", fc_dim)

    def forward(self, batch_size, device, audio_source=None, caption_source=None, latlong=None, month=None, time=None):
        fields = []
        if "asource" in self.metadata_type:
            fields.append((self.audio_source_fc, audio_source))
        if "tsource" in self.metadata_type:
            fields.append((self.caption_source_fc, caption_source))
        if "latlong" in self.metadata_type:
            fields.append((self.location_fc, latlong))
        if "month" in self.metadata_type:
            fields.append((self.month_fc, month))
        if "time" in self.metadata_type:
            fields.append((self.time_fc, time))

        embeddings, masks = [], []
        for layer, value in fields:
            if value is None:
                dim = layer.source_embed.embedding_dim if isinstance(layer, _SourceEncoding) else layer.fc2.out_features
                embeddings.append(torch.zeros(batch_size, 1, dim, device=device))
                masks.append(torch.zeros(batch_size, 1, dtype=torch.bool, device=device))
            else:
                embeddings.append(layer(value).unsqueeze(1))
                masks.append(torch.ones(batch_size, 1, dtype=torch.bool, device=device))
        return torch.cat(embeddings, dim=1), torch.cat(masks, dim=1)


class MetaFuser(nn.Module):
    """Transformer over [satellite tokens, metadata tokens] (early fusion)."""

    def __init__(self, metadata_type, fc_dim=1024, nhead=8, num_layers=3):
        super().__init__()
        self.transformer_encoder = TransformerEncoder(
            TransformerEncoderLayer(d_model=fc_dim, nhead=nhead, batch_first=True, activation="gelu"),
            num_layers=num_layers,
        )
        self.meta_embed = MetadataProjector(metadata_type, fc_dim)

    def forward(self, sat_embeddings, **metadata):
        B, N, _ = sat_embeddings.shape
        meta_embeddings, meta_masks = self.meta_embed(B, sat_embeddings.device, **metadata)
        tokens = torch.cat([sat_embeddings, meta_embeddings], dim=1)
        masks = torch.cat([torch.ones(B, N, dtype=torch.bool, device=sat_embeddings.device), meta_masks], dim=1)
        return self.transformer_encoder(tokens, src_key_padding_mask=~masks)


class SatMetaEncoder(nn.Module):
    def __init__(self, metadata_type, fc_dim=1024):
        super().__init__()
        self.meta_fuser = MetaFuser(metadata_type, fc_dim=fc_dim)

    def forward(self, sat_embeddings, **metadata):
        return self.meta_fuser(sat_embeddings, **metadata)


# ---------------------------------------------------------------------------
# Shared codebook (FDT: finite discrete tokens)
# ---------------------------------------------------------------------------

class Sparsemax(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, input):
        input = input.transpose(0, self.dim)
        original_size = input.size()
        input = input.reshape(input.size(0), -1).transpose(0, 1)
        dim = 1
        n = input.size(dim)
        input = input - torch.max(input, dim=dim, keepdim=True)[0].expand_as(input)
        zs = torch.sort(input=input, dim=dim, descending=True)[0]
        rng = torch.arange(1, n + 1, device=input.device, dtype=input.dtype).view(1, -1).expand_as(zs)
        bound = 1 + rng * zs
        is_gt = torch.gt(bound, torch.cumsum(zs, dim)).type(input.type())
        k = torch.max(is_gt * rng, dim, keepdim=True)[0]
        taus = ((torch.sum(is_gt * zs, dim, keepdim=True) - 1) / k).expand_as(input)
        output = torch.max(torch.zeros_like(input), input - taus)
        return output.transpose(0, 1).reshape(original_size).transpose(0, self.dim)


class QueryModel(nn.Module):
    def __init__(self, ft_dim, sd_dim, temperature=1000):
        super().__init__()
        self.att_activation = Sparsemax(dim=-1)
        self.att_dim = sd_dim
        self.temperature = temperature
        self.q_map = nn.Sequential(
            nn.LayerNorm(ft_dim),
            nn.Linear(ft_dim, sd_dim),
            nn.GELU(),
            nn.LayerNorm(sd_dim),
            nn.Linear(sd_dim, sd_dim),
        )

    def forward(self, ft, sd, mask=None):
        """ft: (batch, tokens, ft_dim); sd: (codes, sd_dim); mask: (batch, tokens), True for real tokens."""
        inner_dot = torch.matmul(self.q_map(ft), sd.t().unsqueeze(0)) / math.sqrt(self.att_dim)
        if mask is not None:
            # As in FDT, padded tokens get a score of 0 (not -inf) before max pooling.
            inner_dot = inner_dot * mask.unsqueeze(-1).to(inner_dot.dtype)
        inner_dot = (inner_dot / self.temperature).max(1)[0]
        return self.att_activation(inner_dot) @ sd


class FDT(nn.Module):
    def __init__(self, sd_num=16000, sd_dim=1024, raw_img_ft_dim=1024, raw_audio_ft_dim=768, raw_txt_ft_dim=1024):
        super().__init__()
        self.space_dict = nn.Parameter(torch.randn(sd_num, sd_dim))
        self.img_query_model = QueryModel(raw_img_ft_dim, sd_dim)
        self.txt_query_model = QueryModel(raw_txt_ft_dim, sd_dim)
        self.audio_query_model = QueryModel(raw_audio_ft_dim, sd_dim)
