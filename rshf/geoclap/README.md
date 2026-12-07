## GeoCLAP

### Citation

Arxiv: https://arxiv.org/abs/2309.10667 \
GitHub: https://github.com/mvrl/geoclap \
Citation:
```bib
@inproceedings{khanal2023soundscape,
  title={Learning Tri-modal Embeddings for Zero-Shot Soundscape Mapping},
  author={Khanal, Subash and Sastry, Srikumar and Dhakal, Aayush and Jacobs, Nathan},
  booktitle={British Machine Vision Conference (BMVC)},
  year={2023}
}
```

### Load

GeoCLAP audio encoder (the audio branch of GeoCLAP), via `transformers`. Each example runs as-is; replace the random inputs with your data.

#### Audio

```python
import numpy as np
import torch
from transformers import ClapProcessor
from rshf.geoclap import GeoCLAP

model = GeoCLAP.from_pretrained("MVRL/geoclap-sentinel-best-ckpt")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-fused")
audio = np.random.randn(48000 * 5).astype(np.float32)  # 5 s of mono audio at 48 kHz
inputs = processor(audio=audio, sampling_rate=48000, return_tensors="pt")
with torch.no_grad():
    emb = model(**inputs).audio_embeds
print(emb.shape)  # torch.Size([1, 512])
```
