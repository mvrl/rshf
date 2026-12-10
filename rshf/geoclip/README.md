## GeoCLIP

### Citation

Arxiv: https://arxiv.org/abs/2309.16020 \
GitHub: https://github.com/VicenteVivan/geo-clip \
Citation: 
```bib
@inproceedings{geoclip,
  title={GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization},
  author={Vivanco, Vicente and Nayak, Gaurav Kumar and Shah, Mubarak},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```

### Load

GeoCLIP location encoder. Each example runs as-is; replace the random inputs with your data.

#### Location

```python
import torch
from rshf.geoclip import GeoCLIP

model = GeoCLIP.from_pretrained("MVRL/geoclip-location-encoder")  # or the authors' "VicenteVivanco/geoclip-location-encoder"
locs = torch.tensor([[38.6, -90.2]])  # (lat, lon) in degrees
with torch.no_grad():
    emb = model(locs)
print(emb.shape)  # torch.Size([1, 512])
```
