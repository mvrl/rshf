## DinoV3-Sat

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

### Load

DINOv3 ViT-L/16 pretrained on satellite imagery (SAT-493M), via `transformers`. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.dinov3_sat import Dinov3_Sat

# Meta's weights are gated: accept the DINOv3 License at
# https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m and log in with `hf auth login`.
model = Dinov3_Sat.from_pretrained("MVRL/dinov3-vitl16-pretrain-sat493m")
image = torch.rand(1, 3, 256, 256)  # RGB in [0, 1]
with torch.no_grad():
    out = model(model.transform(image, 224))
print(out.pooler_output.shape)  # torch.Size([1, 1024])
```
