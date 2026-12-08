## SatClip

### Citation

Arxiv: https://arxiv.org/abs/2311.17179 \
GitHub: https://github.com/microsoft/satclip \
Citation:
```bib
@article{klemmer2023satclip,
  title={SatCLIP: Global, General-Purpose Location Embeddings with Satellite Imagery},
  author={Klemmer, Konstantin and Rolf, Esther and Robinson, Caleb and Mackey, Lester and Ru{\ss}wurm, Marc},
  journal={arXiv preprint arXiv:2311.17179},
  year={2023}
}
```

### Load

SatCLIP location encoder (ViT-16, L=40). Each example runs as-is; replace the random inputs with your data.

#### Location

```python
import torch
from rshf.satclip import SatClip

model = SatClip.from_pretrained("MVRL/satclip-loc-enc-vit16-l40")
locs = torch.tensor([[-90.2, 38.6]]).double()  # (lon, lat) in degrees
with torch.no_grad():
    emb = model(locs)
print(emb.shape)  # torch.Size([1, 256])
```
