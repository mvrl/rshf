# TaxaBind

### Citation

Arxiv:  \
GitHub: https://github.com/mvrl/TaxaBind \
Citation:
```bib
@inproceedings{sastry2025taxabind,
  title={TaxaBind: A Unified Embedding Space for Ecological Applications},
  author={Sastry, Srikumar and Khanal, Subash and Dhakal, Aayush and Ahmad, Adeel and Jacobs, Nathan},
  booktitle={Winter Conference on Applications of Computer Vision},
  year={2025},
  organization={IEEE/CVF}
}
```

### Load

TaxaBind: one embedding space for species images, text, location, satellite images, audio and environment. Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import json
import torch
from huggingface_hub import hf_hub_download
from rshf.taxabind import TaxaBind

config = json.load(open(hf_hub_download("MVRL/taxabind-config", "config.json")))
taxabind = TaxaBind(config)
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
model = taxabind.get_image_text_encoder()
with torch.no_grad():
    emb = model.encode_image(taxabind.get_image_processor()(image).unsqueeze(0))
print(emb.shape)  # torch.Size([1, 512])
```

#### Text

```python
import json
import torch
from huggingface_hub import hf_hub_download
from rshf.taxabind import TaxaBind

config = json.load(open(hf_hub_download("MVRL/taxabind-config", "config.json")))
taxabind = TaxaBind(config)
model = taxabind.get_image_text_encoder()
with torch.no_grad():
    emb = model.encode_text(taxabind.get_tokenizer()(["Danaus plexippus"]))
print(emb.shape)  # torch.Size([1, 512])
```

#### Location

```python
import json
import torch
from huggingface_hub import hf_hub_download
from rshf.taxabind import TaxaBind

config = json.load(open(hf_hub_download("MVRL/taxabind-config", "config.json")))
taxabind = TaxaBind(config)
model = taxabind.get_location_encoder()
with torch.no_grad():
    emb = model(torch.tensor([[38.6, -90.2]]))  # (lat, lon) in degrees
print(emb.shape)  # torch.Size([1, 512])
```

#### Overhead image

```python
import json
import torch
from huggingface_hub import hf_hub_download
from rshf.taxabind import TaxaBind

config = json.load(open(hf_hub_download("MVRL/taxabind-config", "config.json")))
taxabind = TaxaBind(config)
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
model = taxabind.get_sat_encoder()
with torch.no_grad():
    emb = model(taxabind.get_sat_processor()(image).unsqueeze(0)).image_embeds
print(emb.shape)  # torch.Size([1, 512])
```

#### Audio

```python
import json
import torch
from huggingface_hub import hf_hub_download
from rshf.taxabind import TaxaBind

config = json.load(open(hf_hub_download("MVRL/taxabind-config", "config.json")))
taxabind = TaxaBind(config)
import numpy as np

model = taxabind.get_audio_encoder()
audio = np.random.randn(48000 * 5).astype(np.float32)  # 5 s of mono audio at 48 kHz
inputs = taxabind.process_audio(audio, 48000)  # mono or (channels, samples); resampled to 48 kHz
with torch.no_grad():
    emb = model(**inputs).audio_embeds
print(emb.shape)  # torch.Size([1, 512])
```

#### Environment

```python
import json
import torch
from huggingface_hub import hf_hub_download
from rshf.taxabind import TaxaBind

config = json.load(open(hf_hub_download("MVRL/taxabind-config", "config.json")))
taxabind = TaxaBind(config)
model = taxabind.get_env_encoder()
# Input: 20 environmental features per location (see below for how to get them).
env_features = torch.randn(1, 20)
with torch.no_grad():
    emb = model(env_features, return_feats=True)
print(emb.shape)  # torch.Size([1, 512])
```

The 20 features are SINR's environmental raster (`bioclim_elevation_scaled.npy`): WorldClim 2.1 at 5 arc-minutes, elevation followed by the 19 bioclimatic variables BIO1–BIO19, each standardized to zero mean and unit variance over land, with missing values (ocean) set to 0. Build the raster with SINR's [instructions](https://github.com/elijahcole/sinr/blob/main/data/README.md#environmental-features) (`data/env/format_env_feats.py`), then look up each location's cell the way TaxaBind did in training:

```python
import numpy as np
import torch

env = torch.tensor(np.load("bioclim_elevation_scaled.npy"), dtype=torch.float32)  # (H, W, 20)
env[torch.isnan(env)] = 0.0

def env_features(lat, lon):
    """Nearest raster cell for each (lat, lon) in degrees -> (N, 20)."""
    lat, lon = torch.as_tensor(lat, dtype=torch.float32), torch.as_tensor(lon, dtype=torch.float32)
    x = ((lon + 180.0) * env.shape[1] / 360.0).long().clamp(0, env.shape[1] - 1)
    y = ((90.0 - lat) * env.shape[0] / 180.0).long().clamp(0, env.shape[0] - 1)
    return env[y, x]

feats = env_features([38.63], [-90.20])  # St. Louis -> torch.Size([1, 20])
```
