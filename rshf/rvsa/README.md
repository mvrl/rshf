## RVSA

### Citation

Arxiv: https://arxiv.org/abs/2208.03987 \
GitHub: https://github.com/ViTAE-Transformer/Remote-Sensing-RVSA \
Citation:
```bib
@article{rvsa,
  author={Wang, Di and Zhang, Qiming and Xu, Yufei and Zhang, Jing and Du, Bo and Tao, Dacheng and Zhang, Liangpei},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={Advancing Plain Vision Transformer Toward Remote Sensing Foundation Model}, 
  year={2023},
  volume={61},
  number={},
  pages={1-15},
  doi={10.1109/TGRS.2022.3222818}
 }
```

### Load

RVSA (ViTAE-B) encoder for overhead RGB imagery. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.rvsa import RVSA

model = RVSA.from_pretrained("MVRL/rvsa_vitae_b")
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    latent, mask, ids_restore = model.forward_encoder(x, mask_ratio=0.0)
print(latent.shape)  # torch.Size([1, 197, 768])
```
