## BioCLIP 2

Imageomics' BioCLIP 2 image and text encoders, trained on TreeOfLife-200M for species imagery. General-purpose, not specific to geospatial data; often used for the ground-level species images in TaxaBind-style work. Two checkpoints, both MIT and loaded from Imageomics' Hub repos: [imageomics/bioclip-2](https://huggingface.co/imageomics/bioclip-2) (ViT-L/14, 768-d, the default) and [imageomics/bioclip-2.5-vith14](https://huggingface.co/imageomics/bioclip-2.5-vith14) (BioCLIP 2.5 Huge, ViT-H/14, 1024-d). The original BioCLIP is in [`rshf.bioclip`](../bioclip/README.md).

### Load

Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import numpy as np
import torch
from PIL import Image
from rshf.bioclip2 import BioCLIP2

model = BioCLIP2.from_pretrained("imageomics/bioclip-2")  # or "imageomics/bioclip-2.5-vith14"
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
with torch.no_grad():
    emb = model.encode_image([image])
print(emb.shape)  # torch.Size([1, 768])
```

#### Text

```python
import torch
from rshf.bioclip2 import BioCLIP2

model = BioCLIP2.from_pretrained("imageomics/bioclip-2")
with torch.no_grad():
    emb = model.encode_text(["a photo of Danaus plexippus"])
print(emb.shape)  # torch.Size([1, 768])
```

The embeddings are not normalized; L2-normalize them before comparing images with text.

### Citation

Paper: https://proceedings.neurips.cc/paper_files/paper/2025/hash/94da80cbfe870c1db958c88a8a27018c-Abstract-Conference.html \
GitHub: https://github.com/Imageomics/bioclip-2 \
Citation:
```bib
@inproceedings{gu2025bioclip2,
  title={{BioCLIP} 2: Emergent Properties from Scaling Hierarchical Contrastive Learning},
  author={Gu, Jianyang and Stevens, Sam and Campolongo, Elizabeth and Thompson, Matthew and Zhang, Net and Wu, Jiaman and Kopanev, Andrei and Mai, Zheda and White, Alexander and Balhoff, James and Dahdul, Wasila and Rubenstein, Daniel and Lapp, Hilmar and Berger-Wolf, Tanya and Chao, Wei-Lun and Su, Yu},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={38},
  pages={102778--102811},
  year={2025}
}
```
