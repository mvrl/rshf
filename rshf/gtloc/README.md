# GT-Loc

GT-Loc maps ground-level RGB images, local times, and geographic coordinates into a shared 512-dimensional embedding space. The release identifier `dshatwell23/gtloc` loads the authors’ learned layers from Google Drive (80 MB) and the frozen OpenAI CLIP-L/14 backbone from Hugging Face (1.71 GB). Both downloads are cached. [Upstream repository](https://github.com/dshatwell23/gtloc) · [CLIP backbone](https://huggingface.co/openai/clip-vit-large-patch14)

```python
from PIL import Image
import torch
import rshf

model = rshf.from_pretrained("gtloc", "dshatwell23/gtloc")
with Image.open("landscape.jpg") as image:
    pixels = model.preprocess_image(image)

local_time = torch.tensor([[7, 1, 12, 30, 0]])  # month, day, hour, minute, second
lat_lon = torch.tensor([[38.6, -90.2]])         # latitude, longitude in degrees
with torch.inference_mode():
    image_features, time_features, location_features = model(pixels, local_time, lat_lon)
    similarity = torch.cosine_similarity(image_features, location_features)
```

Each encoder also works independently through `model.image_encoder`, `model.time_encoder`, or `model.location_encoder`. They return raw embeddings. `preprocess_image()` returns a batch with one center crop. Pass `ten_crop=True` to get all ten crops used by upstream benchmark evaluation.

### Local checkpoints

For an existing upstream `gtloc.pt`, pass its path as the checkpoint. Set `backbone` to a local CLIP-L/14 directory to run the whole example offline.

```python
from rshf.gtloc import GTLoc

model = GTLoc.from_pretrained("gtloc.pt", backbone="./clip-vit-large-patch14", local_files_only=True)
model.save_pretrained("./gtloc-export")
restored = GTLoc.from_pretrained("./gtloc-export", local_files_only=True)
```

The standalone export contains the learned encoders and the frozen vision backbone. Large retrieval galleries and training queues are unnecessary for embedding inference.

### Citation and license

David G. Shatwell, Ishan Rajendrakumar Dave, Sirnam Swetha, and Mubarak Shah. *GT-Loc: Unifying When and Where in Images Through a Joint Embedding Space*. ICCV 2025, pp. 1–11. [Paper](https://arxiv.org/abs/2507.10473)

```bib
@inproceedings{shatwell2025gtloc,
  title={GT-Loc: Unifying When and Where in Images Through a Joint Embedding Space},
  author={Shatwell, David G. and Dave, Ishan Rajendrakumar and Swetha, Sirnam and Shah, Mubarak},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2025}
}
```

The authors release GT-Loc under CC BY-NC 4.0. This adaptation uses the rshf GeoCLIP layers and the Transformers vision encoder, and adds checkpoint loading and preprocessing for standalone inference. The upstream license is included with the module. [License](./LICENSE) · [Upstream source](https://github.com/dshatwell23/gtloc/tree/6e7d9d2745d15a101b3b4dd05151807af77831ea)
