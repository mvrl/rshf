## Prithvi-EO-2.0

Prithvi-EO-2.0 (IBM, NASA and Jülich Supercomputing Centre) is a ViT masked autoencoder pretrained on multi-temporal [HLS](https://hls.gsfc.nasa.gov/) imagery: a time series of 30 m Harmonized Landsat Sentinel-2 images of one place. rshf loads its encoder and returns token features. The `-TL` models also embed the acquisition date of each timestep and the location of the sample. Weights and code: the official [ibm-nasa-geospatial](https://huggingface.co/ibm-nasa-geospatial) repositories on the Hugging Face Hub (Apache-2.0); rshf downloads the weights from there and vendors the encoder from their `prithvi_mae.py` (Apache-2.0, see `LICENSE` here). Project: https://github.com/NASA-IMPACT/Prithvi-EO-2.0. For the older Prithvi-100M, see [`rshf.prithvi`](../prithvi/README.md).

| Checkpoint | Params | Embedding dim | Patch | Date and location inputs |
|---|---|---|---|---|
| `ibm-nasa-geospatial/Prithvi-EO-2.0-300M` (default) | 300M | 1024 | 16 | no |
| `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL` | 300M | 1024 | 16 | yes |
| `ibm-nasa-geospatial/Prithvi-EO-2.0-600M` | 600M | 1280 | 14 | no |
| `ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL` | 600M | 1280 | 14 | yes |
| `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` | 100M | 768 | 16 | yes |
| `ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL` | 5M | 192 | 16 | yes |

**Input.** A tensor of shape (batch, 6, T, H, W): six HLS bands in this order: B02 Blue, B03 Green, B04 Red, B05 Narrow NIR, B06 SWIR 1, B07 SWIR 2 (the HLS L30 names for the narrow NIR and SWIR bands are B05, B06, B07; for S30 they are B8A, B11, B12). Values are surface reflectance × 10000, as stored in HLS files. The models were pretrained with T = 4 timesteps of 224 × 224 pixels; other sizes work through interpolated position embeddings. `model.normalize(x)` applies the per-band mean and std from the official `config.json` and, as the official `inference.py` does, maps no-data pixels (-9999) to 0.0001.

**Output.** `model(x)` returns the final-layer tokens, (batch, 1 + T × (H/patch) × (W/patch), dim), with the CLS token first and no masking. For one embedding per sample, average the patch tokens: `tokens[:, 1:].mean(dim=1)`. `model.forward_features(x)` returns the tokens after every block.

**Dates and location** (`-TL` models, both optional; the models were pretrained to work without them): `temporal_coords` is (batch, T, 2) with `[year, day of year]` per timestep, and `location_coords` is (batch, 2) with `[latitude, longitude]` in degrees. The other models ignore them with a warning.

### Load

Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.prithvi2 import PrithviEO2

model = PrithviEO2.from_pretrained("ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL")
# (batch, 6 bands [Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2], 4 timesteps, H, W), reflectance x 10000
hls = torch.randint(0, 4000, (2, 6, 4, 224, 224)).float()
temporal_coords = torch.tensor([[[2018, 26], [2018, 106], [2018, 201], [2018, 266]]] * 2)  # [year, day of year]; optional
location_coords = torch.tensor([[19.4, -99.1], [38.6, -90.2]])  # [lat, lon] in degrees; optional
with torch.no_grad():
    tokens = model(model.normalize(hls), temporal_coords=temporal_coords, location_coords=location_coords)
print(tokens.shape)  # torch.Size([2, 785, 1024]): CLS + 4 x 14 x 14 patch tokens
emb = tokens[:, 1:].mean(dim=1)  # mean of the patch tokens
print(emb.shape)  # torch.Size([2, 1024])
```

The same call works for the other checkpoints; drop the coordinates for the models without `-TL`. With the 600M models the output is `torch.Size([2, 1025, 1280])` (patch size 14).

### Citation

Arxiv: https://arxiv.org/abs/2412.02732 \
GitHub: https://github.com/NASA-IMPACT/Prithvi-EO-2.0 \
Citation:
```bib
@article{szwarcman2024prithvi,
  title={{Prithvi-EO-2.0}: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications},
  author={Szwarcman, Daniela and Roy, Sujit and Fraccaro, Paolo and G{\'i}slason, {\TH}orsteinn El{\'i} and Blumenstiel, Benedikt and Ghosal, Rinki and de Oliveira, Pedro Henrique and de Sousa Almeida, Jo{\~a}o Lucas and Sedona, Rocco and Kang, Yanghui and Chakraborty, Srija and Wang, Sizhe and Kumar, Ankur and Truong, Myscon and Godwin, Denys and Lee, Hyunho and Hsu, Chia-Yu and Akbari Asanjan, Ata and Mujeci, Besart and Keenan, Trevor and Ar{\'e}volo, Paulo and Li, Wenwen and Alemohammad, Hamed and Olofsson, Pontus and Hain, Christopher and Kennedy, Robert and Zadrozny, Bianca and Cavallaro, Gabriele and Watson, Campbell and Maskey, Manil and Ramachandran, Rahul and Bernabe Moreno, Juan},
  journal={arXiv preprint arXiv:2412.02732},
  year={2024}
}
```
