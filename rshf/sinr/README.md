## SINR

Licence: MIT, from the [SINR repository](https://github.com/elijahcole/sinr/blob/main/LICENSE). The `MVRL/sinr-*` weights are converted from the authors' [pretrained models](https://data.caltech.edu/records/dk5g7-rhq64) on CaltechDATA.

### Citation

Arxiv: https://arxiv.org/abs/2306.02564 \
GitHub: https://github.com/elijahcole/sinr \
Citation:
```bib
@inproceedings{cole2023spatial,
  title={Spatial implicit neural representations for global-scale species mapping},
  author={Cole, Elijah and Van Horn, Grant and Lange, Christian and Shepard, Alexander and Leary, Patrick and Perona, Pietro and Loarie, Scott and Mac Aodha, Oisin},
  booktitle={International conference on machine learning},
  pages={6320--6342},
  year={2023},
  organization={PMLR}
}
```

### Load

SINR location encoder (species range model, 1000 presence points per class). Each example runs as-is; replace the random inputs with your data.

#### Location

```python
import torch
from rshf.sinr import SINR, preprocess_locs

model = SINR.from_pretrained("MVRL/sinr-location-encoder-1000-cls")
locs = torch.tensor([[-90.2, 38.6]])  # (lon, lat) in degrees
with torch.no_grad():
    emb = model(preprocess_locs(locs), return_feats=True)
print(emb.shape)  # torch.Size([1, 256])
```
