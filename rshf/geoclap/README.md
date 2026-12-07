## DINOV3-SAT

References

Arxiv: https://arxiv.org/abs/2508.10104 \
GitHub: https://github.com/facebookresearch/dinov3/tree/main \
Citation:
```bib
@article{simeoni2025dinov3,
  title={DINOv3},
  author={Sim{\'e}oni, Oriane and Vo, Huy V and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and others},
  journal={arXiv preprint arXiv:2508.10104},
  year={2025}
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
