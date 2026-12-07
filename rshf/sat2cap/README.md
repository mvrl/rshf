## Sat2Cap

### Citation

Arxiv: https://arxiv.org/abs/2307.15904 \
GitHub: https://github.com/mvrl/Sat2Cap \
Citation:
```bib
@inproceedings{dhakal2024sat2cap,
  title={Sat2cap: Mapping fine-grained textual descriptions from satellite images},
  author={Dhakal, Aayush and Ahmad, Adeel and Khanal, Subash and Sastry, Srikumar and Kerner, Hannah and Jacobs, Nathan},
  booktitle={IEEE/ISPRS Workshop: Large Scale Computer Vision for Remote Sensing (EARTHVISION)},
  pages={533--542},
  year={2024}
}
```

### Load

Sat2Cap overhead-image encoder, via `transformers`. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.clip import CLIPProcessor
from rshf.sat2cap import Sat2Cap

model = Sat2Cap.from_pretrained("MVRL/Sat2Cap")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    out = model(**processor(images=image, return_tensors="pt"))
print(out.pooler_output.shape)  # torch.Size([1, 768])
# Note: rshf loads Sat2Cap as CLIPVisionModel, which drops the projection layer, so this is the
# 768-d pooled feature, not the 512-d embedding in CLIP's space. A fix is tracked separately.
```
