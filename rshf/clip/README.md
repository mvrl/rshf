## CLIP

### Citation

Arxiv: https://arxiv.org/abs/2103.00020 \
GitHub: https://github.com/OpenAI/CLIP \
Citation:
```bib
@inproceedings{radford2021learning,
  title={Learning transferable visual models from natural language supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  booktitle={International conference on machine learning},
  pages={8748--8763},
  year={2021},
  organization={PMLR}
}
```

### Load

OpenAI CLIP image and text encoders (general-purpose), via `transformers`. Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.clip import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    out = model.get_image_features(**processor(images=image, return_tensors="pt"))
emb = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns an output object
print(emb.shape)  # torch.Size([1, 512])
```

#### Text

```python
import torch
from rshf.clip import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
with torch.no_grad():
    out = model.get_text_features(**processor(text=["a photo of a river"], return_tensors="pt", padding=True))
emb = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns an output object
print(emb.shape)  # torch.Size([1, 512])
```
