========
Examples
========

Identification of conserved waters from molecular dynamics trajectories
-----------------------------------------------------------------------

The most frequent use case is one where a molecular dynamics (MD) trajectory is analysed for identification of conserved waters.

Preprocessing of trajectories using WaterNetworkAnalysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The first step is to align the trajectory on to the desired snapshot. If this is done by user, one should make sure to save the snapshot onto which the trajectory was aligned to for visualisation of results.

Since clustering procedure does not employ periodic boundary conditions, the simulation box should be centered in such a way that the center of the region within which conserved water molecules are studied is in the center of the simulation box. Alternatively, users should ensure that the region of interest does not span across periodic images and belongs to a single periodic image and does not cross the periodic boundary.

Next, water atom coordinates in specific simulation region should be extracted. The arrays containing this data must be set up in specific way. Each atom type in water molecule needs to be represented in a single numpy array or a list (3 in total - one for oxygen and two hydrogen arrays containing three dimensional coordinates). Each row in each of these arrays has to belong to the same water molecule. Oxygen array should contain xyz coordinates, while hydrogen arrays should contain orientations from central oxygen atom instead. One can convert from an oxygen coordinates array and a hydrogen coordinates array using :py:meth:`ConservedWaterSearch.utils.get_orientations_from_positions`. Hydrogen array should contain hydrogen coordinates of the same water molecule one after another in the same order as in oxygen coordinates array. The molecules (rows) themselves may come in any order: :py:class:`ConservedWaterSearch.water_clustering.WaterClustering` sorts them by their coordinates before clustering, so the results do not depend on their order (and can differ from those of versions that kept the given order). The coordinates are used as float64 (double precision) whatever their type, so float32 arrays give the results of the same values in float64 (versions that computed float32 arrays in float32 gave slightly different results).

We host a separate package which serves this purpose called `WaterNetworkAnalysis (WNA) <https://github.com/JecaTosovic/WaterNetworkAnalysis>`_. Since WNA uses `MDAnalysis <https://www.mdanalysis.org/>`_ most file types can be read in for analysis. For more information on preprocessing trajectory data, please refer to the `WaterNetworkAnalysis documentation <https://github.com/JecaTosovic/WaterNetworkAnalysis>`_.

Identification of conserved waters using full water data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The central object for determination of conserved waters from MD trajectories is the :py:class:`ConservedWaterSearch.water_clustering.WaterClustering` class. All options are given when it is created, and :py:meth:`~ConservedWaterSearch.water_clustering.WaterClustering.run` starts the clustering. In this example we shall perform the Multi Stage Re-Clustering (MSRC) procedure, the default, which is slow, but produces excellent results in most cases. This means that most conserved waters will be properly detected. In this example we shall perform clustering on both oxygen and hydrogen coordination data. Oxygens are clustered with HDBSCAN by default; OPTICS provides slightly better results, but is also slower, and can be chosen with :code:`clustering_algorithm="OPTICS"`.

.. code:: python

   # imports
   import numpy as np
   from ConservedWaterSearch.water_clustering import WaterClustering
   from ConservedWaterSearch.utils import get_orientations_from_positions
   # Number of snapshots
   Nsnap = 20
   # replace with your own data: coordinates extracted from the aligned trajectory
   # (e.g. with WaterNetworkAnalysis), oxygens shape (N, 3), hydrogens shape (2N, 3)
   Opos = np.loadtxt("oxygen_coordinates.dat")
   Hpos = np.loadtxt("hydrogen_coordinates.dat")
   # oxygen coordinates and the orientations of both hydrogens
   O, H1, H2 = get_orientations_from_positions(Opos, Hpos)
   wc = WaterClustering(nsnaps=Nsnap, clustering_procedure="MSRC")
   wc.run(O, H1, H2)
   print(wc.water_type)
   # "aligned.pdb" should be the snapshot original trajectory was aligned to.
   wc.visualise_pymol(aligned_protein = "aligned.pdb", output_file = "waters.pse")

Pymol session similar to the following one should be produced:

.. image:: figs/Results.png
  :width: 700

Clustering procedures
^^^^^^^^^^^^^^^^^^^^^

The procedure is chosen with :code:`clustering_procedure`. The examples below use :code:`Nsnap`, :code:`O`, :code:`H1` and :code:`H2` of the example above.

Multi Stage Re-Clustering (MSRC), the default: oxygens are clustered with each :code:`min_samples` (and, for OPTICS, each xi) in turn, and after each water found the scan starts again from the first.

.. code:: python

   wc = WaterClustering(nsnaps=Nsnap, clustering_procedure="MSRC")
   wc.run(O, H1, H2)

Quick Multi Stage Re-Clustering (QMSRC): the same scan, but it goes on after each water found instead of starting again, which is quicker.

.. code:: python

   wc = WaterClustering(nsnaps=Nsnap, clustering_procedure="QMSRC")
   wc.run(O, H1, H2)

Single Clustering (SC): oxygens are clustered once, with one :code:`min_samples` and one xi. It is very quick, but a significant number of waters may not be found. By default :code:`min_samples` is :code:`0.8 * nsnaps` and xi 0.05.

.. code:: python

   wc = WaterClustering(
       nsnaps=Nsnap, clustering_procedure="SC", min_samples=16, xis=0.05
   )
   wc.run(O, H1, H2)

Identification of conserved waters using only oxygen data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Clustering only the oxygens needs no hydrogens. It is extremely fast, but gives no water types, and worse results. Here it is done with the Single Clustering (SC) procedure.

.. code:: python

   # replace with your own data: oxygen coordinates extracted from the aligned trajectory
   # (e.g. with WaterNetworkAnalysis), shape (N, 3)
   Opos = np.loadtxt("oxygen_coordinates.dat")
   wc = WaterClustering(
       nsnaps=Nsnap, clustering_procedure="SC", water_types_to_find=("onlyO",)
   )
   wc.run(Opos)

Choosing the min_samples to scan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MSRC and QMSRC scan at most 30 values of :code:`min_samples`, evenly spread from :code:`nsnaps` down to a quarter of it. Any other values between 2 and :code:`nsnaps` can be given instead, as an integer or any iterable of integers; they are scanned from the largest. For example every integer from :code:`nsnaps` down to half of it:

.. code:: python

   wc = WaterClustering(nsnaps=Nsnap, min_samples=range(Nsnap // 2, Nsnap + 1))
   wc.run(O, H1, H2)

Restarting a run
^^^^^^^^^^^^^^^^

A run given :code:`restart_data_file` saves a checkpoint to it as it goes. If the run stops, :py:meth:`~ConservedWaterSearch.water_clustering.WaterClustering.restart` goes on from the checkpoint with the same options, and ends with the waters the whole run would have found.

.. code:: python

   wc = WaterClustering(
       nsnaps=Nsnap, restart_data_file="checkpoint.dat", output_file="results.dat"
   )
   wc.run(O, H1, H2)
   # after the run was stopped
   wc = WaterClustering.restart("checkpoint.dat", output_file="results.dat")

A data file saved by version 0.5.1 or earlier holds only the rows left to cluster: the options and waters are then read from :code:`output_file`, the results file of that run, so it must be given.

Options from a results file
^^^^^^^^^^^^^^^^^^^^^^^^^^^

A results file starts with the options of its run. :py:meth:`~ConservedWaterSearch.water_clustering.WaterClustering.create_from_file` makes a new :code:`WaterClustering` with them, for example to run them on other data.

.. code:: python

   wc = WaterClustering.create_from_file("results.dat")
   wc.run(O, H1, H2)

Migrating from version 0.5.1 or earlier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every option is now given to :code:`WaterClustering`, and :code:`run` starts every procedure. Old calls and their new form, with :code:`n` for :code:`nsnaps`:

- :code:`wc.multi_stage_reclustering(O, H1, H2)` becomes :code:`wc.run(O, H1, H2)`, MSRC being the default.
- :code:`wc.quick_multi_stage_reclustering(O, H1, H2)` becomes :code:`clustering_procedure="QMSRC"` given to :code:`WaterClustering`, then :code:`wc.run(O, H1, H2)`.
- :code:`wc.single_clustering(O, H1, H2)` becomes :code:`clustering_procedure="SC"` given to :code:`WaterClustering`, then :code:`wc.run(O, H1, H2)`.
- The run methods and :code:`run` clustered with OPTICS unless told otherwise, and now use HDBSCAN: give :code:`clustering_algorithm="OPTICS"` to :code:`WaterClustering` for the old default.
- :code:`wc.run(O, H1, H2)` ran QMSRC by default, and now runs MSRC: give :code:`clustering_procedure="QMSRC"` for the old run.
- The keywords of :code:`run` were :code:`oxygen_positions`, :code:`hydrogen1_positions` and :code:`hydrogen2_positions`; the last two are now :code:`hydrogen1_orientations` and :code:`hydrogen2_orientations`.
- :code:`restart_after_found=True` becomes :code:`clustering_procedure="MSRC"`, and :code:`restart_after_found=False` becomes :code:`clustering_procedure="QMSRC"`.
- :code:`wc.restart_after_find = True` (or :code:`False`) becomes :code:`wc.clustering_procedure = "MSRC"` (or :code:`"QMSRC"`).
- The run methods replaced the :code:`clustering_algorithm`, :code:`water_types_to_find`, :code:`min_samples` and :code:`xis` given to :code:`WaterClustering` with their own arguments or defaults; :code:`run` uses those given to :code:`WaterClustering`.
- :code:`clustering_algorithm=...` and :code:`xis=...` given to a run method are given to :code:`WaterClustering` instead.
- :code:`whichH=...` becomes :code:`water_types_to_find=...`.
- :code:`minsamp=m` becomes :code:`min_samples=m`, and :code:`xi=x` becomes :code:`xis=x`.
- MSRC and QMSRC now scan at most 30 values of :code:`min_samples` by default. Version 0.5.1 scanned every integer from :code:`n` down to a quarter of it, which :code:`min_samples=range(max(int(n * 0.25), 2), n + 1)` gives.
- :code:`lower_minsamp_pct=p` becomes :code:`min_samples=range(max(int(n * p), 2), n + 1)`.
- :code:`lower_minsamp_pct=p, every_minsamp=s` becomes :code:`min_samples=[m for m in range(int(n * p), n + 1, s) if m >= 2]` (:code:`p` was 0.25 unless given); values below 2, which OPTICS refuses, are left out.
- In development versions after 0.5.1, :code:`single_clustering` on an instance given several :code:`min_samples` or xis scanned them all, with the one not given filled in as single clustering fills it. Give :code:`clustering_procedure="QMSRC"` with the same values, and the one not given as :code:`min_samples=min(max(int(numbpct_oxygen * n), 2), n)` or :code:`xis=0.05`.
- :code:`wc.restart_cluster(results_file, data_file)` and :code:`WaterClustering.create_from_files_and_restart(results_file, data_file)` become :code:`wc = WaterClustering.restart(data_file, results_file)`, the data file first. The restart keeps saving to both files.
- :code:`wc.read_and_set_water_clust_options(results_file)` becomes :code:`wc = WaterClustering.create_from_file(results_file)`. A results file whose options the constructor refuses, as version 0.5.1 could write them (:code:`min_samples` above :code:`n`, or none of 2 or more), is refused with the constructor's message; :code:`restart` reads such a file with its data file as before.
- :code:`restart` and :code:`create_from_file` are classmethods that return a new instance, so use what they return: :code:`wc.restart(data_file, results_file)` without :code:`wc = ...` leaves :code:`wc` as it was.


Determination of conserved water types from hydrogen orientation data
---------------------------------------------------------------------

Given a set of hydrogen orientations, one can classify the water molecule to which the conserved water belongs to based on the proposed scheme. The array holds the two hydrogen orientations of each water molecule, either in consecutive rows (H1 and H2 of the first molecule, then of the second, ..., as in the files in ``tests/data``) or all H1 orientations followed by the H2 orientations in the same order:

.. code:: python

   import numpy as np
   import ConservedWaterSearch.hydrogen_orientation as HO
   # load some example (file from the tests/data folder of the repository)
   orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
   # Run classification
   res = HO.hydrogen_orientation_analysis(
        orientations,
   )
   # print averaged hydrogen orientations and the water type
   for result in res:
       print(result)

.. image:: figs/WaterTypes.png
  :width: 700

Note that for HCW and WCW multiple average hydrogen orientation pairs can be produced. For example in the figure above, HCW-I should produce such orientation pairs. In the first pair, hydrogen 1 will be oriented in the direction of cluster 1 (orange) and hydrogen 2 will be oriented in the direction of cluster 0 (blue). In the second pair, hydrogen 1 will again be oriented in the direction of cluster 1 (orange) and hydrogen 2 will be oriented in the direction of cluster 2 (green). This is because the main hydrogen is defined by the largest cluster which in this case is cluster 1 (orange). For more information see `here <https://doi.org/10.1021/acs.jcim.2c00801>`_.

Checking specific water types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In case the user is interested in only classifying for some conserved water types, the type specific functions can be used. However, the preferred way to do this is to pass the optional :code:`which` parameter to :py:meth:`ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis`:

.. code:: python

   import numpy as np
   import ConservedWaterSearch.hydrogen_orientation as HO
   # load some example (file from the tests/data folder of the repository)
   orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
   # Run classification for FCW and HCW only
   res = HO.hydrogen_orientation_analysis(
        orientations,
        which = ['FCW','HCW']
   )
   # print averaged hydrogen orientations and the water type
   for result in res:
       print(result)
