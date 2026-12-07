## DINOv3

Meta's DINOv3 image encoders trained on 1.7B web images (LVD-1689M): ViT-S/16, S+/16, B/16, L/16, H+/16 and 7B/16, and ConvNeXt tiny, small, base and large. General-purpose, not specific to geospatial data. For the model trained on satellite imagery, see [DINOv3-Sat](../dinov3_sat/README.md).

**You need to request access.** The weights are gated under the DINOv3 License. Open the checkpoint's page on Hugging Face (for example [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)), fill in the form and accept the licence. Meta approves requests by hand, and each checkpoint may need its own request. Then log in with `hf auth login` or set `HF_TOKEN`. rshf loads the weights from Meta's repos and does not host copies.

### Load

#### Ground image

```python
import torch
from rshf.dinov3 import DINOv3, CHECKPOINTS

print(CHECKPOINTS)  # all supported checkpoint names
model = DINOv3.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m")  # or DINOv3() for ViT-L/16
image = torch.rand(1, 3, 256, 256)  # RGB in [0, 1]
with torch.no_grad():
    out = model(model.transform(image, 224))
print(out.pooler_output.shape)  # torch.Size([1, 768]) for ViT-B/16
```

### Citation

Arxiv: https://arxiv.org/abs/2508.10104 \
GitHub: https://github.com/facebookresearch/dinov3 \
Citation:
```bib
@misc{simeoni2025dinov3,
  title={{DINOv3}},
  author={Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha{\"e}l and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J{\'e}gou, Herv{\'e} and Labatut, Patrick and Bojanowski, Piotr},
  year={2025},
  eprint={2508.10104},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2508.10104},
}
```
