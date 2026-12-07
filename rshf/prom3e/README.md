## ProM3E

### Citation

Arxiv: https://arxiv.org/abs/2511.02946 \
GitHub: https://github.com/mvrl/proM3E \
Citation: 
```bib
@inproceedings{sastry2026prom3e,
    title={ProM3E: Probabilistic Multi-Modal Masked Embedding Model},
    author={Sastry, Srikumar and Khanal, Subash and Dhakal, Aayush and Ahmad, Adeel and Jacobs, Nathan},
    booktitle={Conference on Computer Vision and Pattern Recognition},
    year={2026},
    organization={IEEE/CVF}
}
```

### Load

ProM3E: probabilistic masked model over TaxaBind's six modality embeddings. Each example runs as-is; replace the random inputs with your data.

#### Embeddings

```python
import torch
import torch.nn.functional as F
from rshf.prom3e import ProM3E

model = ProM3E.from_pretrained("MVRL/ProM3E").eval()
# Input: one 512-d TaxaBind embedding per modality (6 modalities; index 5 is audio).
modalities = F.normalize(torch.randn(1, 6, 512), dim=-1)
with torch.no_grad():
    predictions, mu, logvar, tokens = model.forward_inference(modalities, modality_mask=[0, 1])
print(mu.shape, predictions.shape)  # torch.Size([1, 1024]) torch.Size([1, 6, 512])
```
