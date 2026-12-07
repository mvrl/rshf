Functions and helpers
=====================

This page documents top-level helper functions and module-level utility
functions exposed by ``rshf``.

Top-level package functions
---------------------------

``rshf.list_architectures()``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Return the sorted list of architecture names supported by this installation.
This works offline and imports no model implementations.

``rshf.list_pretrained(query="")``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Return a list of checkpoint IDs from the curated Hub collection and supported upstream releases.
The optional substring filter is case-insensitive.

``rshf.from_pretrained(architecture, checkpoint, **kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Load weights with the selected architecture's native loader. Pass a Hub ID
or a local checkpoint directory. For example, ``from_pretrained("presto",
"MVRL/presto_default_model")`` returns a ``Presto`` model.

``rshf.list_models(model_name: str) -> None``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Print pretrained checkpoint IDs that contain
``model_name``.

.. code-block:: python

   from rshf import list_models
   list_models("geoclip")

``rshf.from_config(model_class, repo_id, revision=None, **kwargs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Construct a model using a Hub configuration, local JSON file, directory
containing ``config.json``, or dictionary. Pass a class or architecture name.
Keyword arguments override configuration fields. Individual constructors may
load their own pretrained backbones.

.. code-block:: python

   from rshf import from_config
   from rshf.satmae import SatMAE

   model = from_config(SatMAE, "MVRL/satmae-vitlarge-fmow-pretrain-800")

``rshf.utils.help(model) -> None``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Print the target model class docstring.

.. code-block:: python

   from rshf.utils import help as print_help
   from rshf.sinr import SINR

   print_help(SINR)

SINR helpers
------------

``rshf.sinr.SINRConfig``
~~~~~~~~~~~~~~~~~~~~~~~~

Configuration class for constructing ``SINR`` from scratch.

``rshf.sinr.preprocess_locs(locs)``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Convert lon/lat inputs into the sinusoidal feature representation expected by
``SINR``.

.. code-block:: python

   import torch
   from rshf.sinr import SINR, preprocess_locs

   model = SINR.from_pretrained("<hf-repo-id>")
   locs = torch.tensor([[-80.0, 40.0]], dtype=torch.float32)
   features = preprocess_locs(locs)
   embeddings = model(features)

GeoCLIP helpers
---------------

``rshf.geoclip.GeoCLIPConfig``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Configuration class for constructing ``GeoCLIP`` from scratch.

.. code-block:: python

   from rshf.geoclip import GeoCLIP, GeoCLIPConfig

   config = GeoCLIPConfig(sigma=[2, 4], input_size=2, encoded_size=256, dim=512)
   model = GeoCLIP(config)

TaxaBind helper methods
-----------------------

``TaxaBind`` is initialized with configuration and provides modular getter
functions:

- ``get_image_text_encoder()``
- ``get_tokenizer()``
- ``get_image_processor()``
- ``get_audio_encoder()``
- ``get_audio_processor()``
- ``process_audio(track, sr)``
- ``get_location_encoder()``
- ``get_env_encoder()``
- ``get_sat_encoder()``
- ``get_sat_processor()``
