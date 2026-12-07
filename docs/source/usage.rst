Usage
=====

This page covers the common loading patterns used across the package.
For an exhaustive per-model list, see :doc:`model_loading`.

Common loading pattern
----------------------

Pass an architecture name and a checkpoint ID or local checkpoint directory.
Additional keywords go to that architecture's ``from_pretrained`` method.

.. code-block:: python

   from rshf import from_pretrained

   model = from_pretrained("satmae", "MVRL/satmae-vitlarge-fmow-pretrain-800")

Finding available repositories
------------------------------

List local architecture names or search the Hub collection and supported upstream releases by checkpoint ID.

.. code-block:: python

   from rshf import list_architectures, list_pretrained

   architectures = list_architectures()
   checkpoints = list_pretrained("satmae")

Building from architecture config only
--------------------------------------

Use ``from_config`` to construct SatMAE with newly initialized weights. You
can override architecture fields while keeping the rest of the Hub config.
Some other architectures load pretrained components in their own constructors.

.. code-block:: python

   from rshf import from_config

   model = from_config("satmae", "MVRL/satmae-vitlarge-fmow-pretrain-800", depth=2)

For a local experiment, pass a dictionary, a JSON file, or a directory containing
``config.json``. For example, this SINR encoder accepts four input features and
produces a 32-dimensional embedding.

.. code-block:: python

   model = from_config("sinr", {"num_inputs": 4, "num_filts": 32, "depth": 1, "num_classes": 0})
