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

Sat2Cap maps an overhead image into the embedding space of OpenAI's CLIP ViT-B/32 (`openai/clip-vit-base-patch32`), so CLIP's own text encoder is Sat2Cap's text encoder: compare `image_embeds` with CLIP ViT-B/32 text embeddings, both L2-normalized, as the Sat2Cap repository does. Each example runs as-is; replace the random inputs with your data.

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
print(out.image_embeds.shape)  # torch.Size([1, 512]), in CLIP's embedding space
# out.pooler_output is the 768-d feature before the projection (what older rshf versions returned).
```

#### Text

```python
import torch
from rshf.clip import CLIPModel, CLIPProcessor

# Sat2Cap was trained into the space of CLIP ViT-B/32; use its text encoder for captions.
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    out = clip.get_text_features(**processor(text=["a busy street with shops"], return_tensors="pt", padding=True))
emb = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns an output object
print(emb.shape)  # torch.Size([1, 512]); compare with Sat2Cap's image_embeds after L2-normalizing both
```
