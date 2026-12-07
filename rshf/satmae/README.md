## SatMAE

### Citation

Arxiv: https://arxiv.org/abs/2207.08051 \
GitHub: https://github.com/sustainlab-group/SatMAE \
Citation:
```bib
@inproceedings{
    satmae2022,
    title={Sat{MAE}: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery},
    author={Yezhen Cong and Samar Khanna and Chenlin Meng and Patrick Liu and Erik Rozi and Yutong He and Marshall Burke and David B. Lobell and Stefano Ermon},
    booktitle={Advances in Neural Information Processing Systems},
    editor={Alice H. Oh and Alekh Agarwal and Danielle Belgrave and Kyunghyun Cho},
    year={2022},
    url={https://openreview.net/forum?id=WBhqzpF6KYH}
}
```

### Load

SatMAE encoders for overhead RGB (fMoW) and multispectral Sentinel-2 imagery. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.satmae import SatMAE

model = SatMAE.from_pretrained("MVRL/satmae-vitlarge-fmow-pretrain-800")
x = model.transform(np.asarray(image).astype(np.float32), 224).unsqueeze(0)
with torch.no_grad():
    latent, mask, ids_restore = model.forward_encoder(x, mask_ratio=0.0)
print(latent.shape)  # torch.Size([1, 197, 1024])

# Multispectral (Sentinel-2) variants:
#   SatMAE_Pre_MS.from_pretrained("MVRL/satmae-vitbase-multispec-pretrain")   (also -vitlarge-)
#   SatMAE_Fine_MS.from_pretrained("MVRL/satmae-vitbase-multispec-finetune")  (also -vitlarge-)
```
