## BioCLIP

### Citation

Arxiv: https://arxiv.org/abs/2311.18803 \
GitHub: https://github.com/Imageomics/BioCLIP \
Citation:
```bib
@inproceedings{stevens2024bioclip,
  title = {{B}io{CLIP}: A Vision Foundation Model for the Tree of Life}, 
  author = {Samuel Stevens and Jiaman Wu and Matthew J Thompson and Elizabeth G Campolongo and Chan Hee Song and David Edward Carlyn and Li Dong and Wasila M Dahdul and Charles Stewart and Tanya Berger-Wolf and Wei-Lun Chao and Yu Su},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2024}
}
```

### Load

BioCLIP image and text encoders (general-purpose, species imagery). Each example runs as-is; replace the random inputs with your data.

#### Ground image

```python
import numpy as np
from PIL import Image
image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))  # your image here
import torch
from rshf.bioclip import BioCLIP

model = BioCLIP()  # loads hf-hub:imageomics/bioclip
with torch.no_grad():
    emb = model.model.encode_image(model.preprocess(image).unsqueeze(0))
print(emb.shape)  # torch.Size([1, 512])
```

#### Text

```python
import torch
from rshf.bioclip import BioCLIP

model = BioCLIP()
with torch.no_grad():
    emb = model.model.encode_text(model.tokenizer(["a photo of Danaus plexippus"]))
print(emb.shape)  # torch.Size([1, 512])
```
