## SenCLIP

### Citation

Arxiv: https://arxiv.org/abs/2412.08536 \
GitHub: https://github.com/pallavijain-pj/SenCLIP/tree/main \
Citation:
```bib
@misc{jain2024senclipenhancingzeroshotlanduse,
      title={SenCLIP: Enhancing zero-shot land-use mapping for Sentinel-2 with ground-level prompting}, 
      author={Pallavi Jain and Dino Ienco and Roberto Interdonato and Tristan Berchoux and Diego Marcos},
      year={2024},
      eprint={2412.08536},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2412.08536}, 
}
```

### Load

SenCLIP: CLIP adapted to Sentinel-2 RGB imagery, with CLIP's text encoder. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.senclip import SenCLIP

model = SenCLIP.from_pretrained("MVRL/senclip-ViT-B-32-avgpool")  # also -attpool-perimage, RN50 variants
image = torch.randn(1, 3, 224, 224).to(model.device)  # CLIP-normalized Sentinel-2 RGB
with torch.no_grad():
    emb = model.clip.encode_image(image)
print(emb.shape)  # torch.Size([1, 512])
```

#### Text

```python
import clip
import torch
from rshf.senclip import SenCLIP

model = SenCLIP.from_pretrained("MVRL/senclip-ViT-B-32-avgpool")
with torch.no_grad():
    emb = model.clip.encode_text(clip.tokenize(["a satellite photo of farmland"]).to(model.device))
print(emb.shape)  # torch.Size([1, 512])
```
