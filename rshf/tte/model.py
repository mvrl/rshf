# Adapted from https://github.com/mvrl/TTE (tte/model.py, commit 2bce5e6), MIT License.
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from .location_encoder import VoronoiLocationEncoder


class TTE(nn.Module, PyTorchModelHubMixin):
    """TTE (Tessellating the Earth) location encoder.

    Maps (lat, lon) in degrees to a 512-d embedding through a learnable spherical
    Voronoi partition of the globe.

    Example:
        >>> from rshf.tte import TTE
        >>> model = TTE.from_pretrained("MVRL/TTE").eval()
        >>> emb = model(torch.tensor([[38.6, -90.2]]))  # (lat, lon)
    """

    def __init__(
        self,
        n_sites: int = 4096,
        site_embed_dim: int = 384,
        output_dim: int = 512,
        hidden_dim: int = 512,
        n_reslayers: int = 2,
        n_registers: int = 64,
        register_fixed_gate: float = 0.5,
        use_cosine_attention: bool = False,
        normalize: bool = True,
    ):
        super().__init__()
        self.normalize = normalize
        self.location = VoronoiLocationEncoder(
            n_sites=n_sites,
            site_embed_dim=site_embed_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            n_reslayers=n_reslayers,
            n_registers=n_registers,
            register_fixed_gate=register_fixed_gate,
            use_cosine_attention=use_cosine_attention,
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """coords: (N, 2) of (lat, lon) in degrees -> (N, output_dim), L2-normalized if normalize."""
        coords = torch.as_tensor(coords, dtype=torch.float32, device=self.device)
        emb = self.location(coords).float()
        return F.normalize(emb, dim=-1) if self.normalize else emb

    @torch.no_grad()
    def encode(self, coords: torch.Tensor) -> torch.Tensor:
        """Same as calling the model, without gradients (matches the upstream TTE API)."""
        return self.forward(coords)

    @property
    def device(self) -> torch.device:
        return self.location._directions.device
