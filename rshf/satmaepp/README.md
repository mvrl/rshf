## SatMAE++

### Citation

Arxiv: https://arxiv.org/abs/2403.05419 \
GitHub: https://github.com/techmn/satmae_pp \
Citation:
```bib
@inproceedings{satmaepp2024rethinking,
      title={Rethinking Transformers Pre-training for Multi-Spectral Satellite Imagery}, 
      author={Mubashir Noman and Muzammal Naseer and Hisham Cholakkal and Rao Muhammad Anwar and Salman Khan and Fahad Shahbaz Khan},
      year={2024},
      booktitle={CVPR}
}
```

### Load

SatMAE++ encoder for overhead RGB imagery (fMoW). Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.satmaepp import SatMAEPP

model = SatMAEPP.from_pretrained("MVRL/satmaepp_ViT-L_pretrain_fmow_rgb")
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    latent, mask, ids_restore = model.forward_encoder(x, mask_ratio=0.0)
print(latent.shape)  # torch.Size([1, 197, 1024])
```
