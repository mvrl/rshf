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

To add a model or propose one, see [CONTRIBUTING.md](./CONTRIBUTING.md).

### Installation

rshf 0.3.0 requires Python 3.12 or newer.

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

### Model Context Protocol (MCP)

Install the optional server from this checkout with `pip install '.[mcp]'`.
For a stdio client that uses `mcpServers`, use the following configuration.
If the client cannot find `rshf-mcp`, use the absolute path to the executable
in your Python environment.

```json
{
  "mcpServers": {
    "rshf": { "command": "rshf-mcp" }
  }
}
```

Try asking: “Which SatMAE checkpoints are available, and how do I embed an RGB image?”

- `list_architectures()` lists supported names offline.
- `get_model_guide(architecture)` reads the bundled model README offline.
- `list_pretrained(query="")` contacts Hugging Face and filters checkpoint IDs
  by substring. A match does not guarantee compatibility with an architecture.

The server is read-only. It does not load weights or run inference.

### Models

Each row lists the inputs rshf can embed with that model; click a check mark to see how to load that model for that input. **(✓)** means the paper's model also takes that input, but rshf does not load that encoder yet. To cite a model, click **cite** in its row, see [Citing](#citing) below, or use [CITATIONS.bib](./CITATIONS.bib).

#### Geospatial encoders

|Model|Overhead image|Ground image|Location|Text|Audio|Other|Venue|Citation|
|---|:-:|:-:|:-:|:-:|:-:|---|---|---|
|[CROMA](./rshf/croma/README.md)|[✓](./rshf/croma/README.md#overhead-image)|||||optical + SAR|NeurIPS'23|[cite](./rshf/croma/README.md#citation)|
|[DinoV3 Sat](./rshf/dinov3_sat/README.md)|[✓](./rshf/dinov3_sat/README.md#overhead-image)||||||arXiv'25|[cite](./rshf/dinov3_sat/README.md#citation)|
|[Presto](./rshf/presto/README.md)|[✓](./rshf/presto/README.md#overhead-image)|||||pixel time series|arXiv'23|[cite](./rshf/presto/README.md#citation)|
|[Prithvi](./rshf/prithvi/README.md)|[✓](./rshf/prithvi/README.md#overhead-image)|||||multi-temporal|arXiv'23|[cite](./rshf/prithvi/README.md#citation)|
|[Prithvi-EO-2.0](./rshf/prithvi2/README.md)|[✓](./rshf/prithvi2/README.md#overhead-image)|||||multi-temporal, date, location|arXiv'24|[cite](./rshf/prithvi2/README.md#citation)|
|[RVSA](./rshf/rvsa/README.md)|[✓](./rshf/rvsa/README.md#overhead-image)||||||TGRS'22|[cite](./rshf/rvsa/README.md#citation)|
|[SatMAE](./rshf/satmae/README.md)|[✓](./rshf/satmae/README.md#overhead-image)||||||NeurIPS'22|[cite](./rshf/satmae/README.md#citation)|
|[SatMAE++](./rshf/satmaepp/README.md)|[✓](./rshf/satmaepp/README.md#overhead-image)||||||CVPR'24|[cite](./rshf/satmaepp/README.md#citation)|
|[ScaleMAE](./rshf/scalemae/README.md)|[✓](./rshf/scalemae/README.md#overhead-image)||||||ICCV'23|[cite](./rshf/scalemae/README.md#citation)|
|[Climplicit](./rshf/climplicit/README.md)|||[✓](./rshf/climplicit/README.md#location)|||month|ICLRW'25|[cite](./rshf/climplicit/README.md#citation)|
|[GeoCLIP](./rshf/geoclip/README.md)||(✓)|[✓](./rshf/geoclip/README.md#location)||||NeurIPS'23|[cite](./rshf/geoclip/README.md#citation)|
|[GT-Loc](./rshf/gtloc/README.md)||[✓](./rshf/gtloc/README.md)|[✓](./rshf/gtloc/README.md)|||time of day/year|ICCV'25|[cite](./rshf/gtloc/README.md#citation-and-license)|
|[RANGE](./rshf/range/README.md)|||[✓](./rshf/range/README.md#location)||||CVPR'25|[cite](./rshf/range/README.md#citation)|
|[SatClip](./rshf/satclip/README.md)|(✓)||[✓](./rshf/satclip/README.md#location)||||AAAI'25|[cite](./rshf/satclip/README.md#citation)|
|[SINR](./rshf/sinr/README.md)|||[✓](./rshf/sinr/README.md#location)||||ICML'23|[cite](./rshf/sinr/README.md#citation)|
|[TTE](./rshf/tte/README.md)|||[✓](./rshf/tte/README.md#location)||||ECCV'26|[cite](./rshf/tte/README.md#citation)|
|[GeoCLAP](./rshf/geoclap/README.md)|(✓)|||(✓)|[✓](./rshf/geoclap/README.md#audio)||BMVC'23|[cite](./rshf/geoclap/README.md#citation)|
|[ProM3E](./rshf/prom3e/README.md)||||||[TaxaBind embeddings](./rshf/prom3e/README.md#embeddings)|CVPR'26|[cite](./rshf/prom3e/README.md#citation)|
|[RemoteCLIP](./rshf/remoteclip/README.md)|[✓](./rshf/remoteclip/README.md#overhead-image)|||[✓](./rshf/remoteclip/README.md#text)|||TGRS'24|[cite](./rshf/remoteclip/README.md#citation)|
|[Sat2Cap](./rshf/sat2cap/README.md)|[✓](./rshf/sat2cap/README.md#overhead-image)|||[✓](./rshf/sat2cap/README.md#text)|||EarthVision'24|[cite](./rshf/sat2cap/README.md#citation)|
|[Sat2Sound](./rshf/sat2sound/README.md)|[✓](./rshf/sat2sound/README.md#overhead-image)|||[✓](./rshf/sat2sound/README.md#text)|[✓](./rshf/sat2sound/README.md#audio)|location, month, hour|EarthVision'26|[cite](./rshf/sat2sound/README.md#citation)|
|[SenCLIP](./rshf/senclip/README.md)|[✓](./rshf/senclip/README.md#overhead-image)|||[✓](./rshf/senclip/README.md#text)|||WACV'25|[cite](./rshf/senclip/README.md#citation)|
|[StreetCLIP](./rshf/streetclip/README.md)||[✓](./rshf/streetclip/README.md#ground-image)||[✓](./rshf/streetclip/README.md#text)|||arXiv'23|[cite](./rshf/streetclip/README.md#citation)|
|[TaxaBind](./rshf/taxabind/README.md)|[✓](./rshf/taxabind/README.md#overhead-image)|[✓](./rshf/taxabind/README.md#ground-image)|[✓](./rshf/taxabind/README.md#location)|[✓](./rshf/taxabind/README.md#text)|[✓](./rshf/taxabind/README.md#audio)|[environment](./rshf/taxabind/README.md#environment)|WACV'25|[cite](./rshf/taxabind/README.md#citation)|

#### General-purpose encoders
Not specific to geospatial data; included because they are common baselines and building blocks for the models above.

|Model|Overhead image|Ground image|Location|Text|Audio|Other|Venue|Citation|
|---|:-:|:-:|:-:|:-:|:-:|---|---|---|
|[BioCLIP](./rshf/bioclip/README.md)||[✓](./rshf/bioclip/README.md#ground-image)||[✓](./rshf/bioclip/README.md#text)|||CVPR'24|[cite](./rshf/bioclip/README.md#citation)|
|[BioCLIP 2](./rshf/bioclip2/README.md)||[✓](./rshf/bioclip2/README.md#ground-image)||[✓](./rshf/bioclip2/README.md#text)|||NeurIPS'25|[cite](./rshf/bioclip2/README.md#citation)|
|[CLIP](./rshf/clip/README.md)||[✓](./rshf/clip/README.md#ground-image)||[✓](./rshf/clip/README.md#text)|||ICML'21|[cite](./rshf/clip/README.md#citation)|
|[DINOv3](./rshf/dinov3/README.md)||[✓](./rshf/dinov3/README.md#ground-image)|||||request access first|arXiv'25|[cite](./rshf/dinov3/README.md#citation)|
|[RCME](./rshf/rcme/README.md)||[✓](./rshf/rcme/README.md#ground-image)||[✓](./rshf/rcme/README.md#text)|||ICCV'25|[cite](./rshf/rcme/README.md#citation)|
|[SigLIP 2](./rshf/siglip2/README.md)||[✓](./rshf/siglip2/README.md#ground-image)||[✓](./rshf/siglip2/README.md#text)||||arXiv'25|[cite](./rshf/siglip2/README.md#citation)|

### Citing

Please cite the paper of each model you use. Copy the BibTeX below (click a model to expand it), or download all of them at once from [CITATIONS.bib](./CITATIONS.bib).

<details><summary>CROMA</summary>

```bibtex
@inproceedings{fuller2023croma,
  title={CROMA: Remote Sensing Representations with Contrastive Radar-Optical Masked Autoencoders},
  author={Fuller, Anthony and Millard, Koreen and Green, James R},
  booktitle={Thirty-seventh Conference on Neural Information Processing Systems},
  year={2023}
}
```
</details>
<details><summary>DinoV3 Sat</summary>

```bibtex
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
</details>
<details><summary>Presto</summary>

```bibtex
@misc{tseng2023lightweight,
      title={Lightweight, Pre-trained Transformers for Remote Sensing Timeseries},
      author={Gabriel Tseng and Ruben Cartuyvels and Ivan Zvonkov and Mirali Purohit and David Rolnick and Hannah Kerner},
      year={2023},
      eprint={2304.14065},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```
</details>
<details><summary>Prithvi</summary>

```bibtex
@article{jakubik2023foundation,
  title={Foundation models for generalist geospatial artificial intelligence},
  author={Jakubik, Johannes and Roy, Sujit and Phillips, CE and Fraccaro, Paolo and Godwin, Denys and Zadrozny, Bianca and Szwarcman, Daniela and Gomes, Carlos and Nyirjesy, Gabby and Edwards, Blair and others},
  journal={arXiv preprint arXiv:2310.18660},
  year={2023}
}
```
</details>
<details><summary>Prithvi-EO-2.0</summary>

```bibtex
@article{szwarcman2024prithvi,
  title={{Prithvi-EO-2.0}: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications},
  author={Szwarcman, Daniela and Roy, Sujit and Fraccaro, Paolo and G{\'i}slason, {\TH}orsteinn El{\'i} and Blumenstiel, Benedikt and Ghosal, Rinki and de Oliveira, Pedro Henrique and de Sousa Almeida, Jo{\~a}o Lucas and Sedona, Rocco and Kang, Yanghui and Chakraborty, Srija and Wang, Sizhe and Kumar, Ankur and Truong, Myscon and Godwin, Denys and Lee, Hyunho and Hsu, Chia-Yu and Akbari Asanjan, Ata and Mujeci, Besart and Keenan, Trevor and Ar{\'e}volo, Paulo and Li, Wenwen and Alemohammad, Hamed and Olofsson, Pontus and Hain, Christopher and Kennedy, Robert and Zadrozny, Bianca and Cavallaro, Gabriele and Watson, Campbell and Maskey, Manil and Ramachandran, Rahul and Bernabe Moreno, Juan},
  journal={arXiv preprint arXiv:2412.02732},
  year={2024}
}
```
</details>
<details><summary>RVSA</summary>

```bibtex
@article{rvsa,
  author={Wang, Di and Zhang, Qiming and Xu, Yufei and Zhang, Jing and Du, Bo and Tao, Dacheng and Zhang, Liangpei},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={Advancing Plain Vision Transformer Toward Remote Sensing Foundation Model}, 
  year={2023},
  volume={61},
  number={},
  pages={1-15},
  doi={10.1109/TGRS.2022.3222818}
 }
```
</details>
<details><summary>SatMAE</summary>

```bibtex
@inproceedings{
    satmae2022,
    title={Sat{MAE}: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery},
    author={Yezhen Cong and Samar Khanna and Chenlin Meng and Patrick Liu and Erik Rozi and Yutong He and Marshall Burke and David B. Lobell and Stefano Ermon},
    booktitle={Advances in Neural Information Processing Systems},
    editor={Alice H. Oh and Alekh Agarwal and Danielle Belgrave and Kyunghyun Cho},
    year={2022},
    url={https://openreview.net/forum?id=WBhqzpF6KYH}
}
```
</details>
<details><summary>SatMAE++</summary>

```bibtex
@inproceedings{satmaepp2024rethinking,
      title={Rethinking Transformers Pre-training for Multi-Spectral Satellite Imagery}, 
      author={Mubashir Noman and Muzammal Naseer and Hisham Cholakkal and Rao Muhammad Anwar and Salman Khan and Fahad Shahbaz Khan},
      year={2024},
      booktitle={CVPR}
}
```
</details>
<details><summary>ScaleMAE</summary>

```bibtex
@inproceedings{reed2023scale,
  title={Scale-mae: A scale-aware masked autoencoder for multiscale geospatial representation learning},
  author={Reed, Colorado J and Gupta, Ritwik and Li, Shufan and Brockman, Sarah and Funk, Christopher and Clipp, Brian and Keutzer, Kurt and Candido, Salvatore and Uyttendaele, Matt and Darrell, Trevor},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={4088--4099},
  year={2023}
}
```
</details>
<details><summary>Climplicit</summary>

```bibtex
@article{dollinger2025climplicit,
  title={Climplicit: Climatic Implicit Embeddings for Global Ecological Tasks},
  author={Dollinger, Johannes and Robert, Damien and Plekhanova, Elena and Drees, Lukas and Wegner, Jan Dirk},
  journal={International Conference on Learning Representations (ICLR) Workshops},
  year={2025}
}
```
</details>
<details><summary>GeoCLIP</summary>

```bibtex
@inproceedings{geoclip,
  title={GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization},
  author={Vivanco, Vicente and Nayak, Gaurav Kumar and Shah, Mubarak},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```
</details>
<details><summary>GT-Loc</summary>

```bibtex
@inproceedings{shatwell2025gtloc,
  title={GT-Loc: Unifying When and Where in Images Through a Joint Embedding Space},
  author={Shatwell, David G. and Dave, Ishan Rajendrakumar and Swetha, Sirnam and Shah, Mubarak},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2025}
}
```
</details>
<details><summary>RANGE</summary>

```bibtex
@inproceedings{dhakal2025range,
  title={RANGE: Retrieval Augmented Neural Fields for Multi-Resolution Geo-Embeddings},
  author={Dhakal, Aayush and Sastry, Srikumar and Khanal, Subash and Ahmad, Adeel and Xing, Eric and Jacobs, Nathan},
  booktitle={Computer Vision and Pattern Recognition},
  year={2025},
  organization={IEEE/CVF}
}
```
</details>
<details><summary>SatClip</summary>

```bibtex
@article{klemmer2023satclip,
  title={SatCLIP: Global, General-Purpose Location Embeddings with Satellite Imagery},
  author={Klemmer, Konstantin and Rolf, Esther and Robinson, Caleb and Mackey, Lester and Ru{\ss}wurm, Marc},
  journal={arXiv preprint arXiv:2311.17179},
  year={2023}
}
```
</details>
<details><summary>SINR</summary>

```bibtex
@inproceedings{cole2023spatial,
  title={Spatial implicit neural representations for global-scale species mapping},
  author={Cole, Elijah and Van Horn, Grant and Lange, Christian and Shepard, Alexander and Leary, Patrick and Perona, Pietro and Loarie, Scott and Mac Aodha, Oisin},
  booktitle={International conference on machine learning},
  pages={6320--6342},
  year={2023},
  organization={PMLR}
}
```
</details>
<details><summary>TTE</summary>

```bibtex
@inproceedings{cher2026tte,
  title={Tessellating the Earth: Learnable Spherical Voronoi Partitions for Location Encoding},
  author={Cher, Daniel and Iqbal, Hamza and Xing, Eric and Wei, Brian and Jacobs, Nathan},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```
</details>
<details><summary>GeoCLAP</summary>

```bibtex
@inproceedings{khanal2023soundscape,
  title={Learning Tri-modal Embeddings for Zero-Shot Soundscape Mapping},
  author={Khanal, Subash and Sastry, Srikumar and Dhakal, Aayush and Jacobs, Nathan},
  booktitle={British Machine Vision Conference (BMVC)},
  year={2023}
}
```
</details>
<details><summary>ProM3E</summary>

```bibtex
@inproceedings{sastry2026prom3e,
    title={ProM3E: Probabilistic Multi-Modal Masked Embedding Model},
    author={Sastry, Srikumar and Khanal, Subash and Dhakal, Aayush and Ahmad, Adeel and Jacobs, Nathan},
    booktitle={Conference on Computer Vision and Pattern Recognition},
    year={2026},
    organization={IEEE/CVF}
}
```
</details>
<details><summary>RemoteCLIP</summary>

```bibtex
@article{remoteclip,
  author       = {Fan Liu and
                  Delong Chen and
                  Zhangqingyun Guan and
                  Xiaocong Zhou and
                  Jiale Zhu and
                  Qiaolin Ye and
                  Liyong Fu and
                  Jun Zhou},
  title        = {RemoteCLIP: {A} Vision Language Foundation Model for Remote Sensing},
  journal      = {CoRR},
  volume       = {abs/2306.11029},
  year         = {2023},
  url          = {https://doi.org/10.48550/arXiv.2306.11029},
  doi          = {10.48550/arXiv.2306.11029}
}
```
</details>
<details><summary>Sat2Cap</summary>

```bibtex
@inproceedings{dhakal2024sat2cap,
  title={Sat2cap: Mapping fine-grained textual descriptions from satellite images},
  author={Dhakal, Aayush and Ahmad, Adeel and Khanal, Subash and Sastry, Srikumar and Kerner, Hannah and Jacobs, Nathan},
  booktitle={IEEE/ISPRS Workshop: Large Scale Computer Vision for Remote Sensing (EARTHVISION)},
  pages={533--542},
  year={2024}
}
```
</details>
<details><summary>Sat2Sound</summary>

```bibtex
@inproceedings{khanal2026sat2sound,
  title={{Sat2Sound}: A Unified Framework for Zero-Shot Soundscape Mapping},
  author={Khanal, Subash and Sastry, Srikumar and Dhakal, Aayush and Ahmad, Adeel and Stylianou, Abby and Jacobs, Nathan},
  booktitle={IEEE/ISPRS Workshop: Large Scale Computer Vision for Remote Sensing (EarthVision)},
  year={2026}
}
```
</details>
<details><summary>SenCLIP</summary>

```bibtex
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
</details>
<details><summary>StreetCLIP</summary>

```bibtex
@misc{haas2023learning,
      title={Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization}, 
      author={Lukas Haas and Silas Alberti and Michal Skreta},
      year={2023},
      eprint={2302.00275},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
  }
```
</details>
<details><summary>TaxaBind</summary>

```bibtex
@inproceedings{sastry2025taxabind,
  title={TaxaBind: A Unified Embedding Space for Ecological Applications},
  author={Sastry, Srikumar and Khanal, Subash and Dhakal, Aayush and Ahmad, Adeel and Jacobs, Nathan},
  booktitle={Winter Conference on Applications of Computer Vision},
  year={2025},
  organization={IEEE/CVF}
}
```
</details>
<details><summary>BioCLIP</summary>

```bibtex
@inproceedings{stevens2024bioclip,
  title = {{B}io{CLIP}: A Vision Foundation Model for the Tree of Life}, 
  author = {Samuel Stevens and Jiaman Wu and Matthew J Thompson and Elizabeth G Campolongo and Chan Hee Song and David Edward Carlyn and Li Dong and Wasila M Dahdul and Charles Stewart and Tanya Berger-Wolf and Wei-Lun Chao and Yu Su},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2024}
}
```
</details>

<details><summary>BioCLIP 2</summary>

```bibtex
@inproceedings{gu2025bioclip2,
  title={{BioCLIP} 2: Emergent Properties from Scaling Hierarchical Contrastive Learning},
  author={Gu, Jianyang and Stevens, Sam and Campolongo, Elizabeth and Thompson, Matthew and Zhang, Net and Wu, Jiaman and Kopanev, Andrei and Mai, Zheda and White, Alexander and Balhoff, James and Dahdul, Wasila and Rubenstein, Daniel and Lapp, Hilmar and Berger-Wolf, Tanya and Chao, Wei-Lun and Su, Yu},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={38},
  pages={102778--102811},
  year={2025}
}
```
</details>
<details><summary>CLIP</summary>

```bibtex
@inproceedings{radford2021learning,
  title={Learning transferable visual models from natural language supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and others},
  booktitle={International conference on machine learning},
  pages={8748--8763},
  year={2021},
  organization={PMLR}
}
```
</details>
<details><summary>DINOv3</summary>

```bibtex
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
</details>
<details><summary>RCME</summary>

```bibtex
@inproceedings{sastry2025global,
    title={Global and Local Entailment Learning for Natural World Imagery},
    author={Sastry, Srikumar and Dhakal, Aayush and Xing, Eric and Khanal, Subash and Jacobs, Nathan},
    booktitle={International Conference on Computer Vision},
    year={2025},
    organization={IEEE/CVF}
}
```
</details>
<details><summary>SigLIP 2</summary>

```bibtex
@article{tschannen2025siglip2,
  title={SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features},
  author={Tschannen, Michael and Gritsenko, Alexey and Wang, Xiao and Naeem, Muhammad Ferjad and Alabdulmohsin, Ibrahim and Parthasarathy, Nikhil and Evans, Talfan and Beyer, Lucas and Xia, Ye and Mustafa, Basil and H{\'e}naff, Olivier and Harmsen, Jeremiah and Steiner, Andreas and Zhai, Xiaohua},
  journal={arXiv preprint arXiv:2502.14786},
  year={2025}
}
```
</details>

### List of models available here: [Link](https://huggingface.co/collections/MVRL/remote-sensing-foundation-models-664e8fcd67d8ca8c03f42d00)
