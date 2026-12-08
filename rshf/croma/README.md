## CROMA

### Citation

Arxiv: https://arxiv.org/abs/2311.00566 \
GitHub: https://github.com/antofuller/CROMA \
Citation:
```bib
@inproceedings{fuller2023croma,
  title={CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders},
  author={Fuller, Anthony and Millard, Koreen and Green, James R},
  booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
  year={2023}
}
```

### Load

CROMA encoders for Sentinel-2 optical and Sentinel-1 SAR imagery. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.croma import CROMA

model = CROMA.from_pretrained("MVRL/croma-base")      # or "MVRL/croma-large"
optical = torch.randn(1, 12, 120, 120)  # Sentinel-2, 12 bands, 120x120 px
sar = torch.randn(1, 2, 120, 120)       # Sentinel-1, VV and VH
with torch.no_grad():
    out = model(SAR_images=sar, optical_images=optical)
print(out["optical_GAP"].shape, out["SAR_GAP"].shape, out["joint_GAP"].shape)  # torch.Size([1, 768]) torch.Size([1, 768]) torch.Size([1, 768])
```
