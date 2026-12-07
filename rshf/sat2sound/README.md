## Sat2Sound

Sat2Sound embeds overhead images, audio and text in one 1024-d space, for zero-shot soundscape mapping: predicting what a place sounds like from a satellite image. The `*_withmeta` checkpoints can also take the location, month and hour when embedding an image. Weights: [MVRL/sat2sound](https://huggingface.co/MVRL/sat2sound). Code: [mvrl/sat2sound](https://github.com/mvrl/sat2sound) (MIT; the encoders are adapted here). Project page: https://subash-khanal.github.io/sat2sound/

Checkpoints (pass one as `variant=`; the default is `bingmap_withmeta`):

| Checkpoint | Training imagery | Metadata |
|---|---|---|
| `bingmap_withmeta`, `bingmap_nometa` | Bing Maps, 0.6 m | with / without |
| `sentinel_withmeta`, `sentinel_nometa` | Sentinel-2 RGB, 10 m | with / without |
| `SoundingEarth_withmeta`, `SoundingEarth_nometa` | Google Earth, 0.2 m (SoundingEarth) | with / without |

Each checkpoint file is about 2 GB, because it also stores the training state. Text uses the frozen [google/flan-t5-large](https://huggingface.co/google/flan-t5-large) encoder (Apache-2.0, about 3 GB), downloaded the first time you call `encode_text`.

All three encoders return L2-normalized embeddings, so a dot product compares an image, a sound and a caption.

### Load

Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import numpy as np
import torch
from PIL import Image
from rshf.sat2sound import Sat2Sound

model = Sat2Sound.from_pretrained("MVRL/sat2sound", variant="bingmap_withmeta").eval()
images = [Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)) for _ in range(2)]
with torch.no_grad():
    emb = model.encode_image(
        model.preprocess(images),            # center-crop + resize to 224, ImageNet normalization
        latlon=[[38.63, -90.20], [37.77, -122.42]],  # (lat, lon) in degrees; optional
        month=[5, 11],                       # 1-12; optional
        hour=[13, 8],                        # 0-23; optional
    )
print(emb.shape)  # torch.Size([2, 1024])
```

Metadata you leave out is masked, as it was when missing during training. `*_nometa` checkpoints ignore it.

#### Audio

```python
import torch
from rshf.sat2sound import Sat2Sound

model = Sat2Sound.from_pretrained("MVRL/sat2sound", variant="bingmap_withmeta").eval()
waveform = torch.randn(2, 44100 * 10) * 0.1  # (batch, samples), mono; average stereo channels first
with torch.no_grad():
    emb = model.encode_audio(waveform, sample_rate=44100)  # resampled to 32 kHz; first 10 s used
print(emb.shape)  # torch.Size([2, 1024])
```

#### Text

```python
import torch
from rshf.sat2sound import Sat2Sound

model = Sat2Sound.from_pretrained("MVRL/sat2sound", variant="bingmap_withmeta").eval()
with torch.no_grad():
    emb = model.encode_text(["Traffic noise and distant birds.", "Waves crashing on a beach."])
print(emb.shape)  # torch.Size([2, 1024])
```

### Citation

Arxiv: https://arxiv.org/abs/2505.13777 \
GitHub: https://github.com/mvrl/sat2sound \
Citation:
```bib
@inproceedings{khanal2026sat2sound,
  title={{Sat2Sound}: A Unified Framework for Zero-Shot Soundscape Mapping},
  author={Khanal, Subash and Sastry, Srikumar and Dhakal, Aayush and Ahmad, Adeel and Stylianou, Abby and Jacobs, Nathan},
  booktitle={IEEE/ISPRS Workshop: Large Scale Computer Vision for Remote Sensing (EarthVision)},
  year={2026}
}
```
