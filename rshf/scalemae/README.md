## ScaleMAE

### Citation

Arxiv: https://arxiv.org/abs/2212.14532 \
GitHub: https://github.com/bair-climate-initiative/scale-mae \
Citation:
```bib
@inproceedings{reed2023scale,
  title={Scale-mae: A scale-aware masked autoencoder for multiscale geospatial representation learning},
  author={Reed, Colorado J and Gupta, Ritwik and Li, Shufan and Brockman, Sarah and Funk, Christopher and Clipp, Brian and Keutzer, Kurt and Candido, Salvatore and Uyttendaele, Matt and Darrell, Trevor},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={4088--4099},
  year={2023}
}
```

### Load

Scale-MAE ViT-L encoder for overhead RGB imagery at any resolution. Each example runs as-is; replace the random inputs with your data.

#### Overhead image

```python
import torch
from rshf.scalemae import ScaleMAE

model = ScaleMAE.from_pretrained("MVRL/scalemae-vitlarge-800")
x = torch.randn(1, 3, 224, 224)
input_res = torch.tensor([1.0])  # ground sample distance in metres per pixel
with torch.no_grad():
    # Call the inner ViT: ScaleMAE's own forward() currently ignores input_res and assumes 10 m.
    emb = model.model(x, input_res=input_res)
print(emb.shape)  # torch.Size([1, 197, 1024])
```
