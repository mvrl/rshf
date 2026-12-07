## TTE

Tessellating the Earth: a location encoder that maps (lat, lon) to a 512-d embedding through a learnable spherical Voronoi partition of the globe. Weights: [MVRL/TTE](https://huggingface.co/MVRL/TTE) (14 MB). Code: [mvrl/TTE](https://github.com/mvrl/TTE) (MIT; the encoder is vendored here unchanged). Project page: https://dcher95.github.io/TTE/

### Load

Each example runs as-is; replace the random inputs with your data.

#### Location

```python
import torch
from rshf.tte import TTE

model = TTE.from_pretrained("MVRL/TTE").eval()
locs = torch.tensor([[38.6, -90.2], [-3.1, 60.0]])  # (lat, lon) in degrees
with torch.no_grad():
    emb = model(locs)  # L2-normalized
print(emb.shape)  # torch.Size([2, 512])
```

### Citation

Arxiv: https://arxiv.org/abs/2606.27514 \
GitHub: https://github.com/mvrl/TTE \
Citation:
```bib
@inproceedings{cher2026tte,
  title={Tessellating the Earth: Learnable Spherical Voronoi Partitions for Location Encoding},
  author={Cher, Daniel and Iqbal, Hamza and Xing, Eric and Wei, Brian and Jacobs, Nathan},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```
