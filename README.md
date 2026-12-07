# rshf
[![PyPI - Version](https://img.shields.io/pypi/v/rshf)](https://pypi.org/project/rshf/)
[![PyPI Downloads](https://static.pepy.tech/badge/rshf)](https://pypistats.org/packages/rshf)
[![PyPI Docs](https://img.shields.io/readthedocs/rshf)](https://rshf.readthedocs.io/en/latest/)


### Remote sensing pretrained models easy loading using huggingface -- PyTorch (for fast benchmarking)

### Scope
rshf loads pretrained **encoders** that turn data into **embeddings**, with one `from_pretrained` call. The focus is geospatial data: overhead imagery, locations, and data tied to a place (ground-level photos, audio, species, text). It also includes a small set of general-purpose encoders that are commonly used alongside the geospatial ones.

A model belongs in rshf if:
- it is an encoder that outputs embeddings (not a generative model, and not a model built for one task such as segmentation, detection or retrieval);
- it has published weights and a paper or model card;
- it does not add a heavy dependency to the core install.

General-purpose encoders should be thin wrappers around `transformers`, `open_clip` or `timm`, added when people actually use them as baselines or building blocks. Training code and datasets are out of scope.

### Installation:
```bash
pip install rshf
```

### Example:
```python
from rshf.satmae import SatMAE
model = SatMAE.from_pretrained("MVRL/satmae-vitlarge-fmow-pretrain-800")
input = model.transform(torch.randint(0, 256, (224, 224, 3)).float().numpy(), 224).unsqueeze(0)
print(model.forward_encoder(input, mask_ratio=0.0)[0].shape)
```

### TODO:
- [ ] Add transforms for each model
- [ ] Add Documentation (https://rshf-docs.readthedocs.io/en/latest/)
- [x] Add initial set of models

### Models

#### Geospatial encoders

|Model|Kind|Venue|Citation|
|-----|----|-----|--------|
|CROMA|Overhead imagery|NeurIPS'23|[link](./rshf/croma/README.md)
|DinoV3 Sat|Overhead imagery||[link](./rshf/dinov3_sat/README.md)
|Presto|Overhead imagery (time series)||[link](./rshf/presto/README.md)
|Prithvi|Overhead imagery||[link](./rshf/prithvi/README.md)
|RVSA|Overhead imagery|TGRS'22|[link](./rshf/rvsa/README.md)
|SatMAE|Overhead imagery|NeurIPS'22|[link](./rshf/satmae/README.md)
|SatMAE++|Overhead imagery|CVPR'24|[link](./rshf/satmaepp/README.md)
|ScaleMAE|Overhead imagery|ICCV'23|[link](./rshf/scalemae/README.md)
|Climplicit|Location|ICLRW'25|[link](./rshf/climplicit/README.md)
|GeoCLIP|Location|NeurIPS'23|[link](./rshf/geoclip/README.md)
|RANGE|Location|CVPR'25|[link](./rshf/range/README.md)
|SatClip|Location|AAAI'25|[link](./rshf/satclip/README.md)
|SINR|Location|ICML'23|[link](./rshf/sinr/README.md)
|GeoCLAP|Multimodal (overhead imagery, audio, text)|BMVC'23|[link](./rshf/geoclap/README.md)
|ProM3E|Multimodal (ecology)|CVPR'26|[link](./rshf/prom3e/README.md)
|RemoteCLIP|Multimodal (overhead imagery, text)|TGRS'23|[link](./rshf/remoteclip/README.md)
|Sat2Cap|Multimodal (overhead imagery, text)|EarthVision'24|[link](./rshf/sat2cap/README.md)
|SenCLIP|Multimodal (overhead imagery, text)|WACV'25|[link](./rshf/senclip/README.md)
|StreetCLIP|Multimodal (ground-level imagery, text; geolocation)||[link](./rshf/streetclip/README.md)
|TaxaBind|Multimodal (ecology)|WACV'25|[link](./rshf/taxabind/README.md)

#### General-purpose encoders
Not specific to geospatial data; included because they are common baselines and building blocks for the models above.

|Model|Kind|Venue|Citation|
|-----|----|-----|--------|
|BioCLIP|Species imagery, text|CVPR'24|[link](./rshf/bioclip/README.md)
|CLIP|Imagery, text|ICML'21|[link](./rshf/clip/README.md)
|RCME|Natural-world imagery, text|ICCV'25|[link](./rshf/rcme/README.md)

### List of models available here: [Link](https://huggingface.co/collections/MVRL/remote-sensing-foundation-models-664e8fcd67d8ca8c03f42d00)
