## Dynamic Map

Dynamic Map of Visual Appearance (Salem, Workman, Jacobs, CVPR 2020) maps a geographic location `(lat, lon)`, time `(month, hour)`, and a per-place overhead feature to a 512-d geo-temporal visual appearance embedding, with optional Places365 (365 classes) and Transient Attributes (40 attributes) prediction heads. Code: Apache-2.0 (adapted from MVRL's PyTorch re-implementation of CVPR 2020). Weights (staged for `MVRL/`): [MVRL/dynamic-map-repro](https://huggingface.co/MVRL/dynamic-map-repro) (8.7 MB, Apache-2.0) and [MVRL/dynamic-map-modern](https://huggingface.co/MVRL/dynamic-map-modern) (4.9 MB, Apache-2.0).

Checkpoints (trained on CVT; weights only, no raw imagery redistributed):

| Checkpoint | Place feature (`place_dim`) | Time encoding | CVT `orig` (Places top-1 / Trans ≤0.1) | CVT `global-5deg-v1` (Places top-1 / Trans ≤0.1) |
|---|---|---|---|---|
| CVPR 2020 Table 1 (paper) | IGARSS ResNet-50 (lost) | `original` | 21.58 / 56.91 | — |
| `MVRL/dynamic-map-repro` | ImageNet ResNet-50 V2 (`2048`) | `original` (linear month/hour) | **23.16±0.08 / 57.94±0.17** (s0: 23.07 / 58.12) | 7.84±0.30 / 48.95±0.07 |
| `MVRL/dynamic-map-modern` | AlphaEarth 2017 multi-scale (`192`) | `solar` (NOAA elevation/azimuth + DOY) | — | **9.82 / 50.04** (+2.0 top-1 vs ResNet-50; s0: 9.61 / 50.06) |

Calling `model(...)` or `model.embed(...)` returns the 512-d penultimate embedding (`return_feats=True` by default, `head="places"` or `"transient"`). Pass `return_feats=False` to obtain the `{"places": (N, 365), "transient": (N, 40)}` raw logits. For `MVRL/dynamic-map-repro`, call `model.extract_place_features(images)` to compute 2048-d ImageNet ResNet-50 V2 features from overhead RGB images.

### Load

Each example runs as-is; replace the random place features with your overhead embeddings.

#### Location

```python
import torch
from rshf.dynamic_map import DynamicMap

model = DynamicMap.from_pretrained("MVRL/dynamic-map-repro").eval()
lat = torch.tensor([38.63, 37.77])
lon = torch.tensor([-90.20, -122.42])
month = torch.tensor([7.0, 1.0])
hour = torch.tensor([14.0, 20.0])
place = torch.randn(2, 2048)  # 2048-d ResNet-50 V2 overhead features
with torch.no_grad():
    emb = model(lat, lon, month, hour, place)
print(emb.shape)  # torch.Size([2, 512])
```

#### Place features

```python
import torch
from rshf.dynamic_map import DynamicMap

model = DynamicMap.from_pretrained("MVRL/dynamic-map-modern").eval()
lat = torch.tensor([38.63, 37.77])
lon = torch.tensor([-90.20, -122.42])
month = torch.tensor([7.0, 1.0])
hour_utc = torch.tensor([18.0, 4.0])
place = torch.randn(2, 192)  # 192-d multi-scale AlphaEarth 2017 features
with torch.no_grad():
    emb = model.embed(lat, lon, month, hour_utc, place)
print(emb.shape)  # torch.Size([2, 512])
```

### Citation

Paper: https://openaccess.thecvf.com/content_CVPR_2020/papers/Salem_Learning_a_Dynamic_Map_of_Visual_Appearance_CVPR_2020_paper.pdf \
DOI: https://doi.org/10.1109/CVPR42600.2020.01245 \
Citation:
```bib
@inproceedings{salem2020dynamic,
  title={Learning a Dynamic Map of Visual Appearance},
  author={Salem, Tawfiq and Workman, Scott and Jacobs, Nathan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2020},
  doi={10.1109/CVPR42600.2020.01245}
}
```
