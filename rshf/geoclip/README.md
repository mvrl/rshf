## GeoCLIP

GeoCLIP embeds ground-level photos and GPS locations (latitude, longitude) in a shared 512-d space, trained contrastively on MP-16 photos. The image encoder is a frozen OpenAI CLIP ViT-L/14 followed by a trained MLP; the location encoder maps coordinates through random Fourier features at three scales. Code: [VicenteVivan/geo-clip](https://github.com/VicenteVivan/geo-clip) (MIT). Weights: the authors' release [VicenteVivanco/geoclip-geolocation](https://huggingface.co/VicenteVivanco/geoclip-geolocation) (MIT), which rshf loads directly for both encoders (the CLIP backbone comes from [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) at the revision the authors pinned), and [MVRL/geoclip-location-encoder](https://huggingface.co/MVRL/geoclip-location-encoder) for the location encoder alone. Embeddings are not normalised; normalise both before comparing them.

### Citation

Arxiv: https://arxiv.org/abs/2309.16020 \
GitHub: https://github.com/VicenteVivan/geo-clip \
Citation: 
```bib
@inproceedings{geoclip,
  title={GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization},
  author={Vivanco, Vicente and Nayak, Gaurav Kumar and Shah, Mubarak},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```

### Load

Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import numpy as np
import torch
from PIL import Image
from rshf.geoclip import GeoCLIP

model = GeoCLIP.from_pretrained("VicenteVivanco/geoclip-geolocation")  # both encoders; downloads CLIP ViT-L/14
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your photo here
with torch.no_grad():
    emb = model.encode_image([image])
print(emb.shape)  # torch.Size([1, 512])
```

#### Location

```python
import torch
from rshf.geoclip import GeoCLIP

model = GeoCLIP.from_pretrained("MVRL/geoclip-location-encoder")
locs = torch.tensor([[38.6, -90.2]])  # (lat, lon) in degrees
with torch.no_grad():
    emb = model(locs)
print(emb.shape)  # torch.Size([1, 512])
```
