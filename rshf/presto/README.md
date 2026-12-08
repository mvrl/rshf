## Presto

### Citation

Arxiv: https://arxiv.org/abs/2304.14065 \
GitHub: https://github.com/nasaharvest/presto \
Citation:
```bib
@misc{tseng2023lightweight,
      title={Lightweight, Pre-trained Transformers for Remote Sensing Timeseries},
      author={Gabriel Tseng and Ruben Cartuyvels and Ivan Zvonkov and Mirali Purohit and David Rolnick and Hannah Kerner},
      year={2023},
      eprint={2304.14065},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

### Load

Presto encoder for pixel time series (Sentinel-1/2, ERA5, SRTM, Dynamic World). Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.presto import Presto

model = Presto.from_pretrained("MVRL/presto_default_model")
x = torch.randn(1, 12, 17)                      # (batch, timesteps, 17 bands: S1, S2, ERA5, SRTM, NDVI)
dynamic_world = torch.full((1, 12), 9).long()   # Dynamic World class per timestep; 9 = missing
latlons = torch.tensor([[38.6, -90.2]])         # (lat, lon)
with torch.no_grad():
    emb = model.encoder(x, dynamic_world=dynamic_world, latlons=latlons, month=0)
print(emb.shape)  # torch.Size([1, 128])
```
