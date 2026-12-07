# rshf
[![PyPI - Version](https://img.shields.io/pypi/v/rshf)](https://pypi.org/project/rshf/)
[![PyPI Downloads](https://static.pepy.tech/badge/rshf)](https://pypistats.org/packages/rshf)
[![PyPI Docs](https://img.shields.io/readthedocs/rshf)](https://rshf.readthedocs.io/en/latest/)


rshf loads remote sensing models into PyTorch. Use an architecture
name to select the implementation and a checkpoint ID to select its weights.

### Scope
rshf loads pretrained **encoders** that turn data into **embeddings**. The focus is geospatial data: overhead imagery, locations, and data tied to a place (ground-level photos, audio, species, text). It also includes a small set of general-purpose encoders that are commonly used alongside the geospatial ones.

A model belongs in rshf if:
- it is an encoder that outputs embeddings (not a generative model, and not a model built for one task such as segmentation, detection or retrieval);
- it has published weights and a paper or model card;
- it does not add a heavy dependency to the core install.

General-purpose encoders should be thin wrappers around `transformers`, `open_clip` or `timm`, added when people actually use them as baselines or building blocks. Training code and datasets are out of scope.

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

### Models

Each row lists the inputs rshf can embed with that model; click a check mark for the model's page. **(✓)** means the paper's model also takes that input, but rshf does not load that encoder yet. Each model's page has the BibTeX to cite; please cite the original paper when you use a model.

#### Geospatial encoders

|Model|Overhead image|Ground image|Location|Text|Audio|Other|Venue|Citation|
|---|:-:|:-:|:-:|:-:|:-:|---|---|---|
|[CROMA](./rshf/croma/README.md)|[✓](./rshf/croma/README.md)|||||optical + SAR|NeurIPS'23|[cite](./rshf/croma/README.md#citation)|
|[DinoV3 Sat](./rshf/dinov3_sat/README.md)|[✓](./rshf/dinov3_sat/README.md)||||||arXiv'25|[cite](./rshf/dinov3_sat/README.md#citation)|
|[Presto](./rshf/presto/README.md)|[✓](./rshf/presto/README.md)|||||pixel time series|arXiv'23|[cite](./rshf/presto/README.md#citation)|
|[Prithvi](./rshf/prithvi/README.md)|[✓](./rshf/prithvi/README.md)|||||multi-temporal|arXiv'23|[cite](./rshf/prithvi/README.md#citation)|
|[RVSA](./rshf/rvsa/README.md)|[✓](./rshf/rvsa/README.md)||||||TGRS'22|[cite](./rshf/rvsa/README.md#citation)|
|[SatMAE](./rshf/satmae/README.md)|[✓](./rshf/satmae/README.md)||||||NeurIPS'22|[cite](./rshf/satmae/README.md#citation)|
|[SatMAE++](./rshf/satmaepp/README.md)|[✓](./rshf/satmaepp/README.md)||||||CVPR'24|[cite](./rshf/satmaepp/README.md#citation)|
|[ScaleMAE](./rshf/scalemae/README.md)|[✓](./rshf/scalemae/README.md)||||||ICCV'23|[cite](./rshf/scalemae/README.md#citation)|
|[Climplicit](./rshf/climplicit/README.md)|||[✓](./rshf/climplicit/README.md)|||month|ICLRW'25|[cite](./rshf/climplicit/README.md#citation)|
|[GeoCLIP](./rshf/geoclip/README.md)||(✓)|[✓](./rshf/geoclip/README.md)||||NeurIPS'23|[cite](./rshf/geoclip/README.md#citation)|
|[GT-Loc](./rshf/gtloc/README.md)||[✓](./rshf/gtloc/README.md)|[✓](./rshf/gtloc/README.md)|||time of day/year|ICCV'25|[cite](./rshf/gtloc/README.md#citation-and-license)|
|[RANGE](./rshf/range/README.md)|||[✓](./rshf/range/README.md)||||CVPR'25|[cite](./rshf/range/README.md#citation)|
|[SatClip](./rshf/satclip/README.md)|(✓)||[✓](./rshf/satclip/README.md)||||AAAI'25|[cite](./rshf/satclip/README.md#citation)|
|[SINR](./rshf/sinr/README.md)|||[✓](./rshf/sinr/README.md)||||ICML'23|[cite](./rshf/sinr/README.md#citation)|
|[GeoCLAP](./rshf/geoclap/README.md)|(✓)|||(✓)|[✓](./rshf/geoclap/README.md)||BMVC'23|[cite](./rshf/geoclap/README.md#citation)|
|[ProM3E](./rshf/prom3e/README.md)||||||TaxaBind embeddings|CVPR'26|[cite](./rshf/prom3e/README.md#citation)|
|[RemoteCLIP](./rshf/remoteclip/README.md)|[✓](./rshf/remoteclip/README.md)|||[✓](./rshf/remoteclip/README.md)|||TGRS'24|[cite](./rshf/remoteclip/README.md#citation)|
|[Sat2Cap](./rshf/sat2cap/README.md)|[✓](./rshf/sat2cap/README.md)|||(✓)|||EarthVision'24|[cite](./rshf/sat2cap/README.md#citation)|
|[SenCLIP](./rshf/senclip/README.md)|[✓](./rshf/senclip/README.md)|||[✓](./rshf/senclip/README.md)|||WACV'25|[cite](./rshf/senclip/README.md#citation)|
|[StreetCLIP](./rshf/streetclip/README.md)||[✓](./rshf/streetclip/README.md)||[✓](./rshf/streetclip/README.md)|||arXiv'23|[cite](./rshf/streetclip/README.md#citation)|
|[TaxaBind](./rshf/taxabind/README.md)|[✓](./rshf/taxabind/README.md)|[✓](./rshf/taxabind/README.md)|[✓](./rshf/taxabind/README.md)|[✓](./rshf/taxabind/README.md)|[✓](./rshf/taxabind/README.md)|environment|WACV'25|[cite](./rshf/taxabind/README.md#citation)|

#### General-purpose encoders
Not specific to geospatial data; included because they are common baselines and building blocks for the models above.

|Model|Overhead image|Ground image|Location|Text|Audio|Other|Venue|Citation|
|---|:-:|:-:|:-:|:-:|:-:|---|---|---|
|[BioCLIP](./rshf/bioclip/README.md)||[✓](./rshf/bioclip/README.md)||[✓](./rshf/bioclip/README.md)|||CVPR'24|[cite](./rshf/bioclip/README.md#citation)|
|[CLIP](./rshf/clip/README.md)||[✓](./rshf/clip/README.md)||[✓](./rshf/clip/README.md)|||ICML'21|[cite](./rshf/clip/README.md#citation)|
|[RCME](./rshf/rcme/README.md)||[✓](./rshf/rcme/README.md)||[✓](./rshf/rcme/README.md)|||ICCV'25|[cite](./rshf/rcme/README.md#citation)|

### List of models available here: [Link](https://huggingface.co/collections/MVRL/remote-sensing-foundation-models-664e8fcd67d8ca8c03f42d00)
