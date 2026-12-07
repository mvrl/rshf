# rshf
[![PyPI - Version](https://img.shields.io/pypi/v/rshf)](https://pypi.org/project/rshf/)
[![PyPI Downloads](https://static.pepy.tech/badge/rshf)](https://pypistats.org/packages/rshf)
[![PyPI Docs](https://img.shields.io/readthedocs/rshf)](https://rshf.readthedocs.io/en/latest/)


rshf loads remote sensing models into PyTorch. Use an architecture
name to select the implementation and a checkpoint ID to select its weights.

### Installation

```bash
pip install rshf
```

### Discover and load models

```python
import rshf

rshf.list_architectures()          # Local catalog, works offline
rshf.list_pretrained("satmae")     # Matching checkpoint IDs
```

For example, extract patch embeddings from a single RGB image with SatMAE.
The returned sequence includes the class token.

```python
import numpy as np
import torch
import rshf

model = rshf.from_pretrained("satmae", "MVRL/satmae-vitlarge-fmow-pretrain-800").eval()
image = np.zeros((224, 224, 3), dtype=np.uint8)  # Replace with an RGB image
batch = model.transform(image, 224).unsqueeze(0)
with torch.inference_mode():
    tokens, _, _ = model.forward_encoder(batch, mask_ratio=0.0)
print(tokens.shape)  # torch.Size([1, 197, 1024])
```

You can also import each model class directly, load a local checkpoint directory,
or construct a model from configuration. Some models, including RANGE and
TaxaBind, use configuration-based construction. [Model loading guide](https://rshf.readthedocs.io/en/latest/model_loading.html)

GT-Loc embeds images, times, and coordinates. Load the authors’ release with
`rshf.from_pretrained("gtloc", "dshatwell23/gtloc")`. [GT-Loc examples and license](./rshf/gtloc/README.md)

### Citations

|Model Type|Venue|Citation|
|----------|-----|--------|
|BioCLIP|CVPR'24|[link](./rshf/bioclip/README.md)
|Climplicit|ICLRW'25|[link](./rshf/climplicit/README.md)
|CLIP|ICML'21|[link](./rshf/clip/README.md)
|CROMA|NeurIPS'23|[link](./rshf/croma/README.md)
|DINOv3 (request access)|arXiv'25|[link](./rshf/dinov3/README.md)
|DinoV3 Sat||[link](./rshf/dinov3_sat/README.md)
|GeoCLAP|BMVC'23|[link](./rshf/geoclap/README.md)
|GeoCLIP|NeurIPS'23|[link](./rshf/geoclip/README.md)
|GT-Loc|ICCV'25|[link](./rshf/gtloc/README.md)
|Presto||[link](./rshf/presto/README.md)
|Prithvi||[link](./rshf/prithvi/README.md)
|ProM3E|CVPR'26|[link](./rshf/prom3e/README.md)
|RANGE|CVPR'25|[link](./rshf/range/README.md)
|RCME|ICCV'25|[link](./rshf/rcme/README.md)
|RemoteCLIP|TGRS'23|[link](./rshf/remoteclip/README.md)
|RVSA|TGRS'22|[link](./rshf/rvsa/README.md)
|Sat2Cap|EarthVision'24|[link](./rshf/sat2cap/README.md)
|SatClip|AAAI'25|[link](./rshf/satclip/README.md)
|SatMAE|NeurIPS'22|[link](./rshf/satmae/README.md)
|SatMAE++|CVPR'24|[link](./rshf/satmaepp/README.md)
|ScaleMAE|ICCV'23|[link](./rshf/scalemae/README.MD)
|SenCLIP|WACV'25|[link](./rshf/senclip/README.md)
|SINR|ICML'23|[link](./rshf/sinr/README.md)
|StreetCLIP||[link](./rshf/streetclip/README.md)
|TaxaBind|WACV'25|[link](./rshf/taxabind/README.md)
### List of models available here: [Link](https://huggingface.co/collections/MVRL/remote-sensing-foundation-models-664e8fcd67d8ca8c03f42d00)
