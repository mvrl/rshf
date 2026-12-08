Installation
============

Install from PyPI
-----------------

rshf 0.3.0 requires Python 3.12 or newer.

.. code-block:: bash

   pip install rshf

Basic import check
------------------

.. code-block:: python

   from rshf import list_architectures

   assert "satmae" in list_architectures()
