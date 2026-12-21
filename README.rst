ConservedWaterSearch
====================
.. image:: https://readthedocs.org/projects/conservedwatersearch/badge/?version=latest
    :target: https://conservedwatersearch.readthedocs.io/en/latest/?badge=latest
.. image:: https://badge.fury.io/py/conservedwatersearch.svg
    :target: https://badge.fury.io/py/conservedwatersearch
.. image:: https://img.shields.io/conda/vn/conda-forge/conservedwatersearch.svg
    :target: https://anaconda.org/conda-forge/conservedwatersearch


The ConservedWaterSearch (CWS) Python library uses density based clustering approach to detect conserved waters from simulation trajectories. First, positions of water molecules are determined based on clustering of oxygen atoms belonging to water molecules(see figure below for more information). Positions on water molecules can be determined using Multi Stage Re-Clustering (MSRC) approach or Single Clustering (SC) approach (see for more `information on clustering procedures <https://doi.org/10.1021/acs.jcim.2c00801>`_).

Requirements: Python 3.11+ and NumPy 2+.

.. image:: https://raw.githubusercontent.com/JecaTosovic/ConservedWaterSearch/main/docs/source/figs/Scheme.png
  :width: 700

Conserved water molecules can be classified into 3 distinct conserved water types based on their hydrogen orientation: Fully Conserved Waters (FCW), Half Conserved Waters (HCW) and Weakly Conserved Waters (WCW) - see figure below for examples and more information or see `CWS docs <https://conservedwatersearch.readthedocs.io/en/latest/conservedwaters.html>`_. An HCW whose second hydrogen moves freely around the first is reported as one water with the second hydrogen equal to the first, which means it has no preferred direction; it is not a water geometry.

.. image:: https://raw.githubusercontent.com/JecaTosovic/ConservedWaterSearch/main/docs/source/figs/WaterTypes.png
  :width: 700

Both, MSRC and SC can be used with either OPTICS (via `sklearn <https://scikit-learn.org/stable/modules/generated/sklearn.cluster.OPTICS.html>`_) and HDBSCAN (via `sklearn <https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html>`__), and HDBSCAN can also run on an NVIDIA GPU through `cuML <https://docs.rapids.ai/api/cuml/stable/>`_. MSRC approach using either of the two algorithms produces better quality results at the cost of computational time, while SC approach produces lower quality results at a fraction of the computational cost.

Important links
===============
	- `Documentation <https://conservedwatersearch.readthedocs.io/en/latest/>`_: hosted on Read The Docs
	- `GitHub repository <https://github.com/JecaTosovic/ConservedWaterSearch>`_: source code/contribute code
	- `Issue tracker <https://github.com/JecaTosovic/ConservedWaterSearch/issues>`_: Report issues/request features

Related Tools
=============
	- `WaterNetworkAnalysis <https://github.com/JecaTosovic/WaterNetworkAnalysis>`_: prepare trajectories for identification of conserved water molecules.

Citation
========
See `this article <https://doi.org/10.1021/acs.jcim.2c00801>`_.

Installation
============
The easiest way to install **ConservedWaterSearch** is to install it from conda-forge using :code:`conda`:

.. code:: bash

   conda install -c conda-forge ConservedWaterSearch

CWS can also be installed from PyPI (using :code:`pip`). To install via :code:`pip` use:

.. code:: bash

   pip install ConservedWaterSearch

Optional visualization dependencies
-----------------------------------

nglview can be installed from PyPI (:code:`pip`) or :code:`conda` or when installing CWS
through :code:`pip` by using :code:`pip install "ConservedWaterSearch[nglview]"`.
`PyMOL <https://pymol.org/>`_ is the recommended visualization tool for CWS and can be installed
only using :code:`conda` or from source. PyMOL is not available via PyPI
(:code:`pip`), but can be installed from conda-forge. If PyMOL is
already installed in your current ``python`` environment it can be used
with CWS. If not, the free (open-source) version can be installed from
`conda-forge <https://conda-forge.org/>`_ via :code:`conda` (or
:code:`mamba`):

.. code:: bash

   conda install -c conda-forge pymol-open-source

and paid (licensed version) from schrodinger channel (see `here
<https://pymol.org/pymol-support/>`_ for more details) via :code:`conda` (or
:code:`mamba`):

.. code:: bash

   conda install -c conda-forge -c schrodinger pymol-bundle

Matplotlib is only required for analyzing of clustering and is useful
if default values of clustering parameters need to be fine-tuned (which
should be relatively rarely). You can install it from :code:`pip` or :code:`conda` or
when installing CWS through :code:`pip` by using :code:`pip install "ConservedWaterSearch[debug]"`.
Both matplotlib and nglview can be installed when installing CWS by using:

.. code:: bash

   pip install "ConservedWaterSearch[nglview,debug]"

For more information see `installation <https://conservedwatersearch.readthedocs.io/en/latest/installation.html>`_.

Example
=======
The easiest way to use CWS is by calling :code:`WaterClustering` class. The starting trajectory should be aligned first, and coordinates of water oxygen and hydrogens extracted. See `WaterNetworkAnalysis  <https://github.com/JecaTosovic/WaterNetworkAnalysis>`_ for more information and convenience functions.

.. code:: python

   # imports
   import numpy as np
   from ConservedWaterSearch.water_clustering import WaterClustering
   from ConservedWaterSearch.utils import get_orientations_from_positions
   # Number of snapshots
   Nsnap = 20
   # replace with your own data: coordinates extracted from the aligned trajectory
   # (e.g. with WaterNetworkAnalysis), oxygens shape (N, 3), hydrogens shape (2N, 3);
   # the molecules may come in any order, the results do not depend on it
   Opos = np.loadtxt("oxygen_coordinates.dat")
   Hpos = np.loadtxt("hydrogen_coordinates.dat")
   # all options are given here; the procedure is MSRC unless another is chosen,
   # e.g. clustering_procedure="SC"
   wc = WaterClustering(nsnaps=Nsnap)
   wc.run(*get_orientations_from_positions(Opos, Hpos))
   print(wc.water_type)
   # "aligned.pdb" should be the snapshot original trajectory was aligned to.
   wc.visualise_pymol(aligned_protein = "aligned.pdb", output_file = "waters.pse")

.. image:: https://raw.githubusercontent.com/JecaTosovic/ConservedWaterSearch/main/docs/source/figs/Results.png
  :width: 700

Sometimes users might want to explicitly classify conserved water molecules. A simple python code can be used to classify waters into categories given an array of 3D oxygen coordinates and their related relative hydrogen orientations. The array holds the two hydrogen orientations of each water molecule, either in consecutive rows (H1 and H2 of the first molecule, then of the second, ..., as in the files in ``tests/data``) or all H1 orientations followed by the H2 orientations in the same order:

.. code:: python

   import numpy as np
   import ConservedWaterSearch.hydrogen_orientation as HO
   # load some example (file from the tests/data folder of the repository)
   orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
   # Run classification
   res = HO.hydrogen_orientation_analysis(
        orientations,
   )
   # print the water type
   print(res[0][2])


For more information on preprocessing trajectory data, please refer to the `WaterNetworkAnalysis  <https://github.com/JecaTosovic/WaterNetworkAnalysis>`_.
