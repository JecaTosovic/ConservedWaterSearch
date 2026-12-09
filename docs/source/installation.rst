============
Installation
============

The default installations from PyPI and conda-forge don't include any of the optional dependencies required for visualization (see below). This is done to avoid potential conflicts with user defined PyMOL installations.
ConservedWaterSearch requires Python 3.11+ and NumPy 2+.

Installation via conda
======================

ConservedWaterSearch is available through `conda-forge <https://conda-forge.org/>`_ using :code:`conda` (or :code:`mamba`) and this is the recommended way to install it:

.. code:: bash

   conda install -c conda-forge ConservedWaterSearch


Installation via PyPI
=====================

ConservedWaterSearch can be installed via :code:`pip` from `PyPI <https://pypi.org/project/ConservedWaterSearch>`__:

.. code:: bash

   pip install ConservedWaterSearch

Optional visualization dependencies
===================================

`PyMOL <https://pymol.org/>`_ is required for visualization only, if so desired. If not, its installation can be skipped. PyMOL is not available via PyPI (:code:`pip`), but can be installed from conda-forge. If PyMOL is already installed in your current ``python`` environment it can be used with CWS. If not, the free (open-source) version can be installed from `conda-forge <https://conda-forge.org/>`_ via :code:`conda` (or :code:`mamba`):

.. code:: bash

   conda install -c conda-forge pymol-open-source

and paid (licensed version) from schrodinger channel (see `here <https://pymol.org/pymol-support/>`_ for more details) via :code:`conda` (or :code:`mamba`):

.. code:: bash

   conda install -c conda-forge -c schrodinger pymol-bundle

Optional dependencies for visualization can be installed through PyPI (:code:`pip`) except for PyMOL. To install CWS through :code:`pip` with nglview use:

.. code:: bash

   pip install "ConservedWaterSearch[nglview]"

To install with matplotlib for clustering plots use:

.. code:: bash

   pip install "ConservedWaterSearch[debug]"

To install with both nglview and matplotlib use:

.. code:: bash

   pip install "ConservedWaterSearch[nglview,debug]"

Optional GPU clustering
=======================

Oxygen clustering can run on an NVIDIA GPU with :code:`clustering_algorithm="HDBSCAN_GPU"`, which uses HDBSCAN from `cuML <https://docs.rapids.ai/api/cuml/stable/>`_ (RAPIDS). cuML is not installed with CWS because the right package depends on your CUDA version. Pick the command for your system from the `RAPIDS install selector <https://docs.rapids.ai/install/>`_, for example for CUDA 13:

.. code:: bash

   pip install --extra-index-url=https://pypi.nvidia.com cuml-cu13

Hydrogen orientation analysis always runs on the CPU. With :code:`HDBSCAN_GPU`, :code:`min_samples` can be at most 1024. Multi-stage reclustering scans :code:`min_samples` up to the number of snapshots, so for more than 1024 snapshots stride the trajectory or use the CPU :code:`HDBSCAN`.

Tests
=====

ConservedWaterSearch (CWS) uses :code:`pytest` for running unit tests. It can be installed via :code:`conda`:

.. code:: bash

   conda install -c conda-forge pytest

Or via `PyPI <https://pypi.org/project/pytest>`__ (using :code:`pip`):

.. code:: bash

   pip install pytest

Unit tests can be run from the root directory:

.. code:: bash

   python -m pytest

Documentation
=============

To build the documentation following dependencies have to be installed, either using :code:`conda`:

.. code:: bash

   conda install -c conda-forge sphinx sphinx_rtd_theme sphinxcontrib-bibtex

or :code:`pip`:

.. code:: bash

   pip install sphinx sphinx_rtd_theme sphinxcontrib-bibtex

The documentation can be built from the :code:`docs` folder:

.. code:: bash

   cd docs/
   make html
   open build/html/index.html
