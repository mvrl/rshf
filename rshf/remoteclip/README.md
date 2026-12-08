## RemoteCLIP

Licence: Apache-2.0, from the [RemoteCLIP repository](https://github.com/ChenDelong1999/RemoteCLIP/blob/main/LICENSE). The `MVRL/remote-clip-*` weights are converted from the authors' checkpoints at [chendelong/RemoteCLIP](https://huggingface.co/chendelong/RemoteCLIP).

### Citation

Arxiv: https://arxiv.org/abs/2306.11029 \
GitHub: https://github.com/ChenDelong1999/RemoteCLIP \
Citation:
```bib
@article{remoteclip,
  author       = {Fan Liu and
                  Delong Chen and
                  Zhangqingyun Guan and
                  Xiaocong Zhou and
                  Jiale Zhu and
                  Qiaolin Ye and
                  Liyong Fu and
                  Jun Zhou},
  title        = {RemoteCLIP: {A} Vision Language Foundation Model for Remote Sensing},
  journal      = {CoRR},
  volume       = {abs/2306.11029},
  year         = {2023},
  url          = {https://doi.org/10.48550/arXiv.2306.11029},
  doi          = {10.48550/arXiv.2306.11029}
}
```

### Load

RemoteCLIP overhead-image and text encoders. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.remoteclip import RemoteCLIP

model = RemoteCLIP.from_pretrained("MVRL/remote-clip-vit-base-patch32")  # also -vit-large-patch14, -resnet-50
with torch.no_grad():
    emb = model.model.encode_image(model.preprocess(image).unsqueeze(0))
print(emb.shape)  # torch.Size([1, 512])
```

#### Text

```python
import torch
from rshf.remoteclip import RemoteCLIP

model = RemoteCLIP.from_pretrained("MVRL/remote-clip-vit-base-patch32")
with torch.no_grad():
    emb = model.model.encode_text(model.tokenizer(["a satellite image of an airport"]))
print(emb.shape)  # torch.Size([1, 512])
```
