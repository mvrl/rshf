## SigLIP 2

Google's SigLIP 2 image and text encoders. General-purpose, not specific to geospatial data. 17 checkpoints (base, large, so400m and giant, at 224–512 px, plus "naflex" variants that keep the image's aspect ratio); see `rshf.siglip2.CHECKPOINTS`. Apache-2.0, no access request needed. rshf loads the weights from Google's repos.

### Load

#### Ground image

```python
import numpy as np
import torch
from PIL import Image
from rshf.siglip2 import SigLIP2

model = SigLIP2.from_pretrained("google/siglip2-base-patch16-224")  # or SigLIP2() for this default
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
with torch.no_grad():
    emb = model.encode_image([image])
print(emb.shape)  # torch.Size([1, 768])
```

#### Text

```python
import torch
from rshf.siglip2 import SigLIP2

model = SigLIP2.from_pretrained("google/siglip2-base-patch16-224")
with torch.no_grad():
    emb = model.encode_text(["a satellite image of a river"])
print(emb.shape)  # torch.Size([1, 768])
```

### Citation

Arxiv: https://arxiv.org/abs/2502.14786 \
GitHub: https://github.com/google-research/big_vision \
Citation:
```bib
@article{tschannen2025siglip2,
  title={SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features},
  author={Tschannen, Michael and Gritsenko, Alexey and Wang, Xiao and Naeem, Muhammad Ferjad and Alabdulmohsin, Ibrahim and Parthasarathy, Nikhil and Evans, Talfan and Beyer, Lucas and Xia, Ye and Mustafa, Basil and H{\'e}naff, Olivier and Harmsen, Jeremiah and Steiner, Andreas and Zhai, Xiaohua},
  journal={arXiv preprint arXiv:2502.14786},
  year={2025}
}
```
