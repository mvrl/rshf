## Workman 2015 (CVPlaces / Wide-Area Image Geolocalization)

Dual-view ground-to-aerial image encoders from **Workman, Souvenir, and Jacobs (ICCV 2015)** — *Wide-Area Image Geolocalization with Aerial Reference Imagery* (`10.1109/ICCV.2015.451`). Projects ground-level photos and overhead aerial imagery into a shared embedding space (`205`-d for legacy `CVPlaces`, `1000`-d for like-for-like PyTorch AlexNet reproduction). Code: Apache-2.0. Weights (staged for `MVRL/`, weights only — no raw CVUSA imagery redistributed): [MVRL/workman2015-legacy](https://huggingface.co/MVRL/workman2015-legacy) (442 MB, CC BY-NC 4.0, converted from [scottworkman/deeplyfound](https://github.com/scottworkman/deeplyfound)) and [MVRL/workman2015-repro](https://huggingface.co/MVRL/workman2015-repro) (466 MB, Apache-2.0).

Canonical ground-to-aerial retrieval on **CVUSA CVPR 2017** (`val-19zl.csv`, `8,884` pairs, `224×224` square resize for trained tiers; `R@1%` = top-88):

| Checkpoint / Tier | Backbone (`dim`) | Objective & Recipe | R@1 (%) | R@5 (%) | R@10 (%) | R@1% (%) | MedR |
|---|---|---|---:|---:|---:|---:|---:|
| `MVRL/workman2015-legacy` (Tier 1, Hub) | Caffe `CVPlaces` AlexNet (`205`) | Converted ICCV 2015 Caffe weights (L2, zero-shot) | 0.18 | 0.68 | 1.38 | 9.03 | 931.0 |
| `MVRL/workman2015-repro` (Tier 2, Hub) | PyTorch AlexNet (`1000`) | Frozen ground → aerial, ICCV 2015 L2 regression, SGD | 0.66 | 2.44 | 4.33 | 20.99 | 398.0 |
| *CVUSA-only ref: `modern_l2` (not on Hub)* | ConvNeXt-Tiny (`768`) | Frozen ground → aerial, same L2 regression, AdamW + cosine + AMP | 10.76 | 20.97 | 26.90 | 55.72 | 61.0 |
| *CVUSA-only ref: `modern_infonce` (not on Hub)* | ConvNeXt-Tiny (`768`, L2-norm) | Joint ground + aerial, symmetric InfoNCE, AdamW + cosine + AMP | 84.78 | 96.84 | 98.32 | 99.80 | 1.0 |

*Note:* Only `-legacy` and `-repro` are scoped for Hub release to preserve faithful ICCV 2015 reproduction; the two ConvNeXt rows are included purely as a CVUSA-only recipe reference (a general-purpose modern cross-view encoder requires broader reference imagery and downstream evaluation beyond US road panoramas).

Use `model.preprocess_aerial` / `model.encode_aerial` for overhead RGB imagery and `model.preprocess_ground` / `model.encode_ground` for ground-level photos (or pass both to `model(ground=..., aerial=...)`).

### Load

Each example runs as-is on a blank RGB image; replace with your own PIL images or `(B, 3, H, W)` float tensors in `[0, 1]`.

#### Overhead image

```python
import torch
from PIL import Image
from rshf.workman2015 import Workman2015

model = Workman2015.from_pretrained("MVRL/workman2015-repro").eval()
img = Image.new("RGB", (256, 256))  # Replace with an overhead RGB image
batch = model.preprocess_aerial(img)
with torch.no_grad():
    emb = model.encode_aerial(batch)
print(emb.shape)  # torch.Size([1, 1000])
```

#### Ground image

```python
import torch
from PIL import Image
from rshf.workman2015 import Workman2015

model = Workman2015.from_pretrained("MVRL/workman2015-legacy").eval()
img = Image.new("RGB", (256, 256))  # Replace with a ground-level RGB image
batch = model.preprocess_ground(img)
with torch.no_grad():
    emb = model.encode_ground(batch)
print(emb.shape)  # torch.Size([1, 205])
```

### Citation

Paper: https://openaccess.thecvf.com/content_iccv_2015/papers/Workman_Wide-Area_Image_Geolocalization_ICCV_2015_paper.pdf \
DOI: https://doi.org/10.1109/ICCV.2015.451 \
Citation:
```bib
@inproceedings{workman2015wide,
  title={Wide-Area Image Geolocalization with Aerial Reference Imagery},
  author={Workman, Scott and Souvenir, Richard and Jacobs, Nathan},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  pages={3961--3969},
  year={2015},
  doi={10.1109/ICCV.2015.451}
}
```
