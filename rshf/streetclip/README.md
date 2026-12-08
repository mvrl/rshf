## StreetCLIP

### Citation

Arxiv: https://arxiv.org/abs/2302.00275 \
Citation:
```bib
  @misc{haas2023learning,
      title={Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization}, 
      author={Lukas Haas and Silas Alberti and Michal Skreta},
      year={2023},
      eprint={2302.00275},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
  }
```

### Load

StreetCLIP: CLIP fine-tuned for image geolocalization, via `transformers`. Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.clip import CLIPProcessor
from rshf.streetclip import StreetCLIP

model = StreetCLIP.from_pretrained("geolocal/StreetCLIP")
processor = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
with torch.no_grad():
    out = model.get_image_features(**processor(images=image, return_tensors="pt"))
emb = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns an output object
print(emb.shape)  # torch.Size([1, 768])
```

#### Text

```python
import torch
from rshf.clip import CLIPProcessor
from rshf.streetclip import StreetCLIP

model = StreetCLIP.from_pretrained("geolocal/StreetCLIP")
processor = CLIPProcessor.from_pretrained("geolocal/StreetCLIP")
with torch.no_grad():
    out = model.get_text_features(**processor(text=["A Street View photo in France."], return_tensors="pt", padding=True))
emb = out if torch.is_tensor(out) else out.pooler_output  # transformers 5 returns an output object
print(emb.shape)  # torch.Size([1, 768])
```
