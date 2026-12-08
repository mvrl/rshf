## RCME

### Citation

Arxiv: https://arxiv.org/abs/2506.21476 \
GitHub: https://github.com/mvrl/RCME \
Citation:
```bib
@inproceedings{sastry2025global,
    title={Global and Local Entailment Learning for Natural World Imagery},
    author={Sastry, Srikumar and Dhakal, Aayush and Xing, Eric and Khanal, Subash and Jacobs, Nathan},
    booktitle={International Conference on Computer Vision},
    year={2025},
    organization={IEEE/CVF}
}
```

### Load

RCME image and text encoders for natural-world imagery (general-purpose). Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.rcme import RCME

model = RCME()  # loads hf-hub:MVRL/rcme-tol-vit-base-patch16
with torch.no_grad():
    emb = model.model.encode_image(model.preprocess(image).unsqueeze(0))
print(emb.shape)  # torch.Size([1, 512])
```

#### Text

```python
import torch
from rshf.rcme import RCME

model = RCME()
with torch.no_grad():
    emb = model.model.encode_text(model.tokenizer(["a photo of Danaus plexippus"]))
print(emb.shape)  # torch.Size([1, 512])
```
