## SatClip

SatCLIP embeds locations (and Sentinel-2 images) into a shared 256-d space, trained contrastively on the S2-100K dataset. rshf loads Microsoft's original releases from the Hugging Face Hub ([`microsoft/SatCLIP-*`](https://huggingface.co/models?other=arxiv:2311.17179), MIT licence; code at [microsoft/satclip](https://github.com/microsoft/satclip), MIT). Each release has a location encoder (spherical harmonics with L = 10 or 40, plus a SIREN) and the image encoder it was trained with: ResNet18, ResNet50 or ViT-S/16, with 13 Sentinel-2 bands, initialised from SSL4EO-S12 MoCo weights. `MVRL/satclip-loc-enc-vit16-l40`, which earlier rshf versions documented, still loads. It is the ViT16-L40 location encoder alone, with its float64 weights stored as float32, so its embeddings differ from the original's by up to about 4e-8 relative. New code should use the `microsoft/` IDs, which match the authors' code exactly.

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

Each example runs as-is; replace the random inputs with your data. Any of the six `microsoft/SatCLIP-{ResNet18,ResNet50,ViT16}-L{10,40}` checkpoints loads with `SatClip.from_pretrained` and has both `encode_image` and `encode_location`.

#### Location

```python
import torch
from rshf.satclip import SatClip

model = SatClip.from_pretrained("microsoft/SatCLIP-ViT16-L40")
locs = torch.tensor([[-90.2, 38.6]])  # (lon, lat) in degrees
with torch.no_grad():
    emb = model.encode_location(locs)
print(emb.shape)  # torch.Size([1, 256])
```

#### Overhead image

```python
import torch
from rshf.satclip import SatClip

model = SatClip.from_pretrained("microsoft/SatCLIP-ViT16-L40")
images = torch.randint(0, 4000, (1, 12, 224, 224))  # Sentinel-2 L2A digital numbers, 12 bands
with torch.no_grad():
    emb = model.encode_image(SatClip.preprocess(images))
print(emb.shape)  # torch.Size([1, 256])
```

Sentinel-2 L2A patches with 12 bands (B01–B09, B8A, B11, B12, the S2-100K layout) or 13 bands (with B10), as raw digital numbers. `SatClip.preprocess` scales them as in SatCLIP's training: divide by 10000 and set B10 to zero. The ViT16 encoder takes 224 × 224 pixels; the ResNets were trained on 256 × 256 crops. Embeddings are not normalised; divide by their norm before comparing them with location embeddings.
