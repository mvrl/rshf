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
from transformers import ClapProcessor

model = taxabind.get_audio_encoder()
# TaxaBind.process_audio() is currently broken (config key and transformers 5), so call the processor directly.
processor = ClapProcessor.from_pretrained(config["audio_processor"])
audio = np.random.randn(48000 * 5).astype(np.float32)  # 5 s of mono audio at 48 kHz
inputs = processor(audio=audio, sampling_rate=48000, return_tensors="pt", padding="repeatpad", truncation="fusion")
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
# Input: 20 environmental (climate) features per location, prepared as in the TaxaBind repo.
# rshf does not compute these features yet.
env_features = torch.randn(1, 20)
with torch.no_grad():
    emb = model(env_features, return_feats=True)
print(emb.shape)  # torch.Size([1, 512])
```
