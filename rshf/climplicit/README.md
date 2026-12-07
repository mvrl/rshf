## Climplicit

### Citation

Arxiv: https://arxiv.org/abs/2504.05089 \
GitHub: https://github.com/ecovision-uzh/climplicit \
Project page: https://ecovision-uzh.github.io/climplicit/ \
Citation:
```bib
@article{dollinger2025climplicit,
  title={Climplicit: Climatic Implicit Embeddings for Global Ecological Tasks},
  author={Dollinger, Johannes and Robert, Damien and Plekhanova, Elena and Drees, Lukas and Wegner, Jan Dirk},
  journal={International Conference on Learning Representations (ICLR) Workshops},
  year={2025}
}
```

### Load

Climplicit location encoder (climate-based implicit embeddings). Each example runs as-is; replace the random inputs with your data.

#### Location

```python
import torch
from rshf.climplicit import Climplicit

model = Climplicit.from_pretrained("Jobedo/climplicit", config={"return_chelsa": False})
coords = torch.tensor([[-90.2, 38.6]])  # (lon, lat) in degrees
with torch.no_grad():
    emb = model(coords)                                   # averaged over the year
    emb_april = model(coords, month=torch.tensor([4.0]))  # for one month
print(emb.shape, emb_april.shape)  # torch.Size([1, 1024]) torch.Size([1, 256])
```
