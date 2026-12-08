Model loading guide
===================

This page documents how to load each model exported by ``rshf``.

Discover repository IDs
-----------------------

Use the local architecture catalog to choose the implementation. Search the
curated Hub collection and supported upstream releases to find checkpoint IDs.

.. code-block:: python

   from rshf import from_pretrained, list_architectures, list_pretrained

   architectures = list_architectures()
   checkpoints = list_pretrained("satmae")
   model = from_pretrained("satmae", "MVRL/satmae-vitlarge-fmow-pretrain-800")

The Hub collection is
``MVRL/remote-sensing-foundation-models-664e8fcd67d8ca8c03f42d00``.
The ``dshatwell23/gtloc`` identifier loads the authors' release from Google Drive
and the frozen CLIP-L/14 backbone from Hugging Face.

Per-model loading reference
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - Model
     - Import
     - Load
   * - BioCLIP
     - ``from rshf.bioclip import BioCLIP``
     - ``model = BioCLIP()``
   * - BioCLIP 2
     - ``from rshf.bioclip2 import BioCLIP2``
     - ``model = BioCLIP2.from_pretrained("imageomics/bioclip-2")``
   * - Climplicit
     - ``from rshf.climplicit import Climplicit``
     - ``model = Climplicit.from_pretrained("<hf-repo-id>")``
   * - CLIP
     - ``from rshf.clip import CLIPModel``
     - ``model = CLIPModel.from_pretrained("<hf-repo-id>")``
   * - CROMA
     - ``from rshf.croma import CROMA``
     - ``model = CROMA.from_pretrained("<hf-repo-id>")``
   * - DINOv3
     - ``from rshf.dinov3 import DINOv3``
     - ``model = DINOv3.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m")`` (gated: request access on Hugging Face first; see ``rshf/dinov3/README.md``)
   * - DinoV3 Sat
     - ``from rshf.dinov3_sat import Dinov3_Sat``
     - ``model = Dinov3_Sat.from_pretrained("<hf-repo-id>")``
   * - GeoCLAP
     - ``from rshf.geoclap import GeoCLAP``
     - ``model = GeoCLAP.from_pretrained("<hf-repo-id>")``
   * - GeoCLIP
     - ``from rshf.geoclip import GeoCLIP``
     - ``model = GeoCLIP.from_pretrained("<hf-repo-id>")``
   * - GT-Loc
     - ``from rshf.gtloc import GTLoc``
     - ``model = GTLoc.from_pretrained()``
   * - Presto
     - ``from rshf.presto import Presto``
     - ``model = Presto.from_pretrained("<hf-repo-id>")``
   * - Prithvi
     - ``from rshf.prithvi import Prithvi``
     - ``model = Prithvi.from_pretrained("<hf-repo-id>")``
   * - Prithvi-EO-2.0
     - ``from rshf.prithvi2 import PrithviEO2``
     - ``model = PrithviEO2.from_pretrained("ibm-nasa-geospatial/Prithvi-EO-2.0-300M")``
   * - ProM3E
     - ``from rshf.prom3e import ProM3E``
     - ``model = ProM3E.from_pretrained("<hf-repo-id>")``
   * - RANGE
     - ``from rshf.range import RANGE, RANGEConfig``
     - ``model = RANGE(RANGEConfig())``
   * - RCME
     - ``from rshf.rcme import RCME``
     - ``model = RCME()``
   * - RemoteCLIP
     - ``from rshf.remoteclip import RemoteCLIP``
     - ``model = RemoteCLIP(model_name="ViT-B-32")``
   * - RVSA
     - ``from rshf.rvsa import RVSA``
     - ``model = RVSA.from_pretrained("<hf-repo-id>")``
   * - Sat2Cap
     - ``from rshf.sat2cap import Sat2Cap``
     - ``model = Sat2Cap.from_pretrained("<hf-repo-id>")``
   * - Sat2Sound
     - ``from rshf.sat2sound import Sat2Sound``
     - ``model = Sat2Sound.from_pretrained("MVRL/sat2sound", variant="bingmap_withmeta")``
   * - SatClip
     - ``from rshf.satclip import SatClip``
     - ``model = SatClip.from_pretrained("<hf-repo-id>")``
   * - SatMAE
     - ``from rshf.satmae import SatMAE``
     - ``model = SatMAE.from_pretrained("MVRL/satmae-vitlarge-fmow-pretrain-800")``
   * - SatMAE multi-spectral pretrain
     - ``from rshf.satmae import SatMAE_Pre_MS``
     - ``model = SatMAE_Pre_MS.from_pretrained("<hf-repo-id>")``
   * - SatMAE multi-spectral finetune
     - ``from rshf.satmae import SatMAE_Fine_MS``
     - ``model = SatMAE_Fine_MS.from_pretrained("<hf-repo-id>")``
   * - SatMAE++
     - ``from rshf.satmaepp import SatMAEPP``
     - ``model = SatMAEPP.from_pretrained("<hf-repo-id>")``
   * - ScaleMAE
     - ``from rshf.scalemae import ScaleMAE``
     - ``model = ScaleMAE.from_pretrained("<hf-repo-id>")``
   * - SenCLIP
     - ``from rshf.senclip import SenCLIP``
     - ``model = SenCLIP.from_pretrained("<hf-repo-id>")``
   * - SigLIP 2
     - ``from rshf.siglip2 import SigLIP2``
     - ``model = SigLIP2.from_pretrained("google/siglip2-base-patch16-224")``
   * - SINR
     - ``from rshf.sinr import SINR``
     - ``model = SINR.from_pretrained("<hf-repo-id>")``
   * - StreetCLIP
     - ``from rshf.streetclip import StreetCLIP``
     - ``model = StreetCLIP.from_pretrained("<hf-repo-id>")``
   * - TaxaBind
     - ``from rshf.taxabind import TaxaBind``
     - ``model = TaxaBind(config)``
   * - TTE
     - ``from rshf.tte import TTE``
     - ``model = TTE.from_pretrained("MVRL/TTE")``
   * - Workman 2015
     - ``from rshf.workman2015 import Workman2015``
     - ``model = Workman2015.from_pretrained("MVRL/workman2015-modern")``

Additional CLIP exports
-----------------------

The ``rshf.clip`` module also exports ``CLIPProcessor``, ``CLIPTextModel``,
and ``CLIPVisionModel``:

.. code-block:: python

   from rshf.clip import CLIPProcessor, CLIPTextModel, CLIPVisionModel

   processor = CLIPProcessor.from_pretrained("<hf-repo-id>")
   text_encoder = CLIPTextModel.from_pretrained("<hf-repo-id>")
   vision_encoder = CLIPVisionModel.from_pretrained("<hf-repo-id>")

GT-Loc embeddings
-----------------

GT-Loc returns raw 512-dimensional embeddings for each modality. Location
inputs are latitude and longitude in degrees. Times are local month, day, hour,
minute and second. You can call the three encoders together or independently.

.. code-block:: python

   from PIL import Image
   import torch
   from rshf import from_pretrained

   model = from_pretrained("gtloc", "dshatwell23/gtloc")
   with Image.open("landscape.jpg") as image:
       pixels = model.preprocess_image(image)
   with torch.inference_mode():
       embedding = model.image_encoder(pixels)  # (1, 512)

Pass a local ``gtloc.pt`` file and ``backbone="/path/to/clip-vit-large-patch14"``
to load both parts from disk. ``model.save_pretrained(directory)`` exports a
self-contained checkpoint for offline use. The upstream GT-Loc release uses
the `CC BY-NC 4.0 license <https://github.com/dshatwell23/gtloc/blob/main/LICENSE>`_.
