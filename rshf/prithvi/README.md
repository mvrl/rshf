## Prithvi

### Citation

Arxiv: https://arxiv.org/abs/2310.18660 \
GitHub: https://github.com/isaaccorley/prithvi-pytorch/tree/main \
Citation:
```bib
@article{jakubik2023foundation,
  title={Foundation models for generalist geospatial artificial intelligence},
  author={Jakubik, Johannes and Roy, Sujit and Phillips, CE and Fraccaro, Paolo and Godwin, Denys and Zadrozny, Bianca and Szwarcman, Daniela and Gomes, Carlos and Nyirjesy, Gabby and Edwards, Blair and others},
  journal={arXiv preprint arXiv:2310.18660},
  year={2023}
}
```

### Load

Prithvi-100M encoder for multi-temporal HLS imagery (IBM/NASA). Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.prithvi import Prithvi

model = Prithvi.from_pretrained("MVRL/prithvi-100M")
x = torch.randn(1, 6, 3, 224, 224)  # (batch, 6 HLS bands, 3 timesteps, H, W)
with torch.no_grad():
    latent, mask, ids_restore = model.forward_encoder(x, mask_ratio=0.0)
print(latent.shape)  # torch.Size([1, 589, 768])
```
