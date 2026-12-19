from __future__ import annotations

from typing import Any

# imported at run time, so typing.get_type_hints resolves the annotations, to
# Any without the package
try:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
except ImportError:
    Axes = Figure = Any

try:
    from nglview import NGLWidget
except ImportError:
    NGLWidget = Any

try:
    from cuml.cluster import HDBSCAN as CUML_HDBSCAN
except ImportError:
    CUML_HDBSCAN = None

import contextlib
import copy
import hashlib
import io
import itertools
import numbers
import os
import re
import shutil
import warnings
from collections.abc import Iterable

import numpy as np
from sklearn.cluster import HDBSCAN, OPTICS, cluster_optics_xi

from ConservedWaterSearch.hydrogen_orientation import (
    hydrogen_orientation_analysis,
)
from ConservedWaterSearch.utils import (
    _CHECKPOINT,
    _append_new_result,
    _check_mpl_installation,
    _checkpoint_start,
    _leading_lines,
    read_results,
    visualise_nglview,
    visualise_pymol,
)

# xis OPTICS scans in multi-stage reclustering unless others are given
_DEFAULT_XIS = (0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05)

# HDBSCAN cluster_selection_epsilon (Angstrom) a lone site is refit with.
_SITE_EPSILON = 2.0

# largest RMS radius (Angstrom) of an oxygen cluster taken as a water: sites of
# sigma up to 1 A stay below 2; of noise taken as a water, only that spread over
# more than about 8 A goes above
_MAX_SITE_RADIUS = 4.0


def _is_int(value) -> bool:
    # bool is an Integral, but never a valid count
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _writable(file_name):
    """Return ``file_name``, symlinks resolved, raising if a file cannot replace it."""
    file_name = os.path.realpath(file_name)
    directory = os.path.dirname(file_name)
    if not os.path.isdir(directory):
        msg = f"{file_name} cannot be written: {directory} is no directory"
        raise FileNotFoundError(msg)
    # its .tmp file is created there, then renamed over it
    if not os.access(directory, os.W_OK | os.X_OK):
        msg = f"{file_name} cannot be written: {directory} is not writable"
        raise PermissionError(msg)
    if os.path.isdir(f"{file_name}.tmp"):
        msg = f"{file_name}.tmp is a directory"
        raise IsADirectoryError(msg)
    # os.replace and os.remove only need a writable directory, so would bypass this
    for name in (file_name, f"{file_name}.tmp"):
        if os.path.exists(name) and not os.access(name, os.W_OK):
            msg = f"{name} is not writable"
            raise PermissionError(msg)
    if os.path.isdir(file_name):
        msg = f"{file_name} is a directory"
        raise IsADirectoryError(msg)
    return file_name


@contextlib.contextmanager
def _replacing(file_name):
    """Yield a file name to write; once written, it replaces ``file_name``.

    It is created with the mode of the file it replaces, and synced before the
    rename, so a crash or power loss leaves the old file or the new one, whole.
    """
    # write next to the target and swap, so a failed write keeps the old file;
    # resolve symlinks so the link keeps pointing at the new content
    file_name = _writable(file_name)
    tmp_name = f"{file_name}.tmp"
    try:
        with open(tmp_name, "w"):
            pass
        if os.path.exists(file_name):
            shutil.copymode(file_name, tmp_name)
        yield tmp_name
        with open(tmp_name, "a") as f:
            os.fsync(f)
        os.replace(tmp_name, file_name)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


# first line of a checkpoint (see restart_cluster)
_MARKER = _CHECKPOINT[2:]

# the waters found, the rows left and where the scan goes on: the second line of
# a checkpoint, and without the rows the first of the data files development
# versions after 0.5.1 wrote, which a check or digest, not read, may follow
_HELD = re.compile(
    r"waters\s+(\d+)\s+(?:rows\s+(\d+)\s+)?(?:next\s+(\S+)\s+(\d+)|finished)"
    r"(?:\s+(?:check|digest)\s+\w+)?\s*"
)


def _read_count(text):
    """An integer option line of a results file, which may say True or False."""
    # earlier versions saved a bool given for verbose, debugO, debugH or njobs
    text = text.strip()
    return {"True": 1, "False": 0}[text] if text in ("True", "False") else int(text)


def _read_number(text):
    """A number option line of a results file: an int if written as one."""
    # so a restart saves it as the run did, 120 and not 120.0
    try:
        return int(text)
    except ValueError:
        return float(text)


class WaterClustering:
    """Class for performing water clustering.

    First, oxygens are clustered using HDBSCAN (the default) or OPTICS, followed by
    analysis of orientations for classification of waters into one of 3
    proposed conserved water types (for more information see
    :ref:`conservedwaters_theory_background_methods`):

        - FCW (Fully Conserved Water): hydrogens are strongly oriented in
          two directions with angle of 104.5
        - HCW (Half Conserved Water): one set (cluster) of hydrogens is
          oriented in a single direction and other hydrogen's
          orientations are spread into different orientations with angle
          of 104.5
        - WCW (Weakly Conserved Water): several orientation combinations
          exist with satisfying water angles

    To run the calculation use either :py:meth:`multi_stage_reclustering`
    function to start Multi Stage ReClustering (MSRC) procedure or
    :py:meth:`single_clustering` to start a single clustering (SC) procedure.
    MSRC produces better results at the cost of computational time,
    while SC is very quick but results are worse and significant amount of
    waters might not be identified at all. For more details see
    :cite:`conservedwatersearch2022`.

    An oxygen cluster is taken as a water site only if its size is accepted
    (see ``numbpct_oxygen``) and it is not spread out: the root mean square
    distance of its oxygens from their mean position must be at most 4 A.

    The waters found are in :py:attr:`water_clusters`: each oxygen at the mean
    position of its oxygen cluster, and each hydrogen 1 A from it (with the
    default ``normalize_orientations``) along a mean hydrogen orientation, not
    at a mean hydrogen position.

    The rows of the data (one water molecule each) are sorted by their
    coordinates before clustering, so the results do not depend on the order
    they are given in; they can differ from those of versions that kept it.
    They are used as float64 whatever their type, so float32 data gives the
    results of the same values in float64, and a restart ends as the run did;
    versions that computed in float32 for it give results that differ slightly.

    ``clustering_algorithm``, ``water_types_to_find``, ``xis`` and
    ``min_samples`` changed on the instance after construction are used by
    :py:meth:`run`, but not by the run methods, which fall back to the
    values given to the constructor or read from a file, or to their
    defaults (and each run method sets ``restart_after_find`` itself). Other
    options changed on the instance, such as ``nsnaps``, ``numbpct_oxygen``
    and the cutoffs, are used by every run.

    """

    def __init__(
        self,
        nsnaps: int,
        clustering_algorithm: str = "HDBSCAN",
        water_types_to_find: tuple[str] | list[str] = ("FCW", "HCW", "WCW"),
        restart_after_found: bool = False,
        min_samples: list[int] | None = None,
        xis: tuple[float] | list[float] | None = None,
        numbpct_oxygen: float = 0.8,
        normalize_orientations: bool = True,
        numbpct_hyd_orient_analysis: float = 0.85,
        kmeans_ang_cutoff: float = 120,
        kmeans_inertia_cutoff: float = 0.4,
        FCW_angdiff_cutoff: float = 5,
        FCW_angstd_cutoff: float = 17,
        other_waters_hyd_minsamp_pct: float = 0.15,
        nonFCW_angdiff_cutoff: float = 15,
        HCW_angstd_cutoff: float = 17,
        WCW_angstd_cutoff: float = 20,
        weakly_explained: float = 0.7,
        xiFCW: tuple[float] | list[float] = (0.03,),
        xiHCW: tuple[float] | list[float] = (0.05, 0.01),
        xiWCW: tuple[float] | list[float] = (0.05, 0.001),
        njobs: int = 1,
        verbose: int = 0,
        debugO: int = 0,
        debugH: int = 0,
        plotend: bool = False,
        plotreach: bool = False,
        restart_data_file: str | None = None,
        output_file: str | None = None,
    ) -> None:
        """Initialise :py:class:`WaterClustering` class.

        The input parameters determine the options for oxygen clustering and
        hydrogen orientation analysis if applicable.

        Args:
            nsnaps (int): Number of trajectory snapshots related to
                the data set.
            clustering_algorithm (str, optional): Options are "OPTICS",
                "HDBSCAN" or "HDBSCAN_GPU" (HDBSCAN on GPU via cuML).
                OPTICS provides slightly better results, but is also
                slightly slower. Used by the run methods unless they are
                given another. Defaults to "HDBSCAN".
            water_types_to_find (tuple[str], optional): Defines which
                water types to search for. Any combination of "FCW",
                "HCW" and "WCW" is allowed, or "onlyO" for oxygen
                clustering only. Used by the run methods unless they are
                given another ``whichH``. Defaults to ("FCW", "HCW", "WCW").
            restart_after_found (bool, optional): If ``True`` restarts
                clustering after each water is found. ``False`` will
                give the quick version of multi-stage reclustering
                approach. Defaults to False.
            min_samples (list[int], optional): List of minimum samples
                for OPTICS or HDBSCAN, each between 2 and ``nsnaps``. If
                ``None`` at most 30 values evenly spread between
                ``nsnaps`` and ``max(int(0.25 * nsnaps), 2)`` are used,
                both included and rounded to integers, so gaps between
                neighbours differ by at most 1; that is every integer in
                the range when it holds 30 or fewer. For single
                clustering users should provide a single integer between
                2 and ``nsnaps``. A value given here is used by every run
                method that is not given its own ``minsamp`` (single
                clustering) or ``lower_minsamp_pct``/``every_minsamp``
                (multi-stage reclustering). Defaults to None.
            xis (tuple[float], optional): List or tuple of xis for OPTICS
                clustering. This is ignored for HDBSCAN. If ``None``
                (0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00001)
                is used. For single clustering, users should provide a
                single float between 0 and 1 in a list/tuple. A value
                given here is used by every run method that is not given
                its own ``xis`` or ``xi``. Defaults to None.
            numbpct_oxygen (float, optional): Percentage of
                ``nsnaps`` required for oxygen cluster to be considered
                valid and water conserved. An oxygen cluster is accepted
                only if its size is strictly between
                ``nsnaps * numbpct_oxygen`` and
                ``nsnaps * (2-numbpct_oxygen)``, both ends excluded, so
                the value must be below 1 for any cluster to pass. The
                root mean square distance of its oxygens from their mean
                position must also be at most 4 A. Defaults to 0.8.
            normalize_orientations (bool, optional): If orientations
                should be normalised to unit length or not. Defaults to True.
            numbpct_hyd_orient_analysis (float, optional): Minimum
                allowed size of the hydrogen orientation cluster.
                Defaults to 0.85.
            kmeans_ang_cutoff (float, optional): Maximum value of angle (in
                deg) allowed for FCW in kmeans clustering to be considered
                correct water angle. Defaults to 120.
            kmeans_inertia_cutoff (float, optional): upper limit allowed on
                kmeans inertia (measure of spread of data in a cluster).
                Defaults to 0.4.
            FCW_angdiff_cutoff (float, optional): Maximum value of angle (in
                deg) allowed for FCW in OPTICS/HDBSCAN clustering to be
                considered correct water angle. Defaults to 5.
            FCW_angstd_cutoff (float, optional): Maximal standard deviation
                of angle distribution of orientations of two hydrogens
                allowed for water to be considered FCW. Defaults to 17.
            other_waters_hyd_minsamp_pct (float, optional): Minimum samples to
                choose for OPTICS or HDBSCAN clustering as percentage of
                number of water molecules considered for HCW and WCW.
                Defaults to 0.15.
            nonFCW_angdiff_cutoff (float, optional): Maximum difference (in
                deg) between 104.5 and the mean angle of orientations to the
                mean direction of a hydrogen orientation cluster allowed for
                HCW and WCW. Defaults to 15.
            HCW_angstd_cutoff (float, optional): Maximum standard deviation
                (in deg) of the angles of all other orientations to the mean
                direction of the main hydrogen orientation cluster allowed
                for HCW. Defaults to 17.
            WCW_angstd_cutoff (float, optional): Maximum standard deviation
                cutoff for WCW angles to be considered correct water angles.
                Defaults to 20.
            weakly_explained (float, optional): percentage of explained
                hydrogen orientations for water to be considered WCW.
                Defaults to 0.7.
            xiFCW (tuple[float], optional): Xi value for hydrogen clustering of
                FCWs for OPTICS algorithm. Avoid changing the defaults if
                possible. Defaults to (0.03,).
            xiHCW (tuple[float], optional): Xi value for OPTICS clustering for
                HCW. Avoid changing the defaults if possible.
                Defaults to (0.05, 0.01).
            xiWCW (tuple[float], optional): Xi value for OPTICS clustering for
                WCW. Avoid changing the defaults if possible.
                Defaults to (0.05, 0.001).
            njobs (int, optional): how many cpu cores to use for clustering.
                Defaults to 1.
            verbose (int, optional): verbosity of output. Defaults to 0.
            debugO (int, optional): debug level for oxygen clustering.
            debugH (int, optional): debug level for orientations. Defaults to 0.
            plotend (bool, optional): weather to plot everything at end
                of run. Defaults to False.
            plotreach (bool, optional): weather to plot the reachability
                plot for OPTICS when debugging. Defaults to False.
            restart_data_file (str, optional): File the run is
                checkpointed to, to restart it from (see
                :py:meth:`restart_cluster`). If ``None`` no checkpoint is
                saved. Every scan saves it when it starts, also if it finds
                no water, after each water found and when it ends: the rows
                left to cluster, under comment lines that hold all else a
                restart needs, so it is the only file a restart reads. It
                is written under its name with ``.tmp`` appended, created
                with the mode of the file it replaces, synced, then renamed
                over it, so a run stopped at any moment leaves the earlier
                checkpoint or the new one, whole; such a ``.tmp`` file left
                by a run that was killed is written over by the next run
                saving to the same name. It must not be ``output_file``, nor
                be named as it with ``.tmp`` appended (or the other way
                round), else a run raises ``ValueError``. Either file is
                refused when a run or restart starts, before anything is
                saved, if it cannot be written: read-only, a directory, in a
                missing or read-only directory, or with a directory under its
                name with ``.tmp`` appended. Defaults to None.
            output_file (str | None, optional): If ``None`` results are
                not saved to a file. If a string is given, the options and
                the waters found so far are saved to a file of that name
                (as :py:meth:`save_results` writes it) right after each
                checkpoint, or without ``restart_data_file`` when a scan
                starts and after each water found. It is output only: a
                restart does not read it (unless from a data file of an
                earlier version), and rewrites it. Defaults to None.
        """
        if isinstance(xiFCW, float):
            xiFCW = (xiFCW,)
        if isinstance(xiHCW, float):
            xiHCW = (xiHCW,)
        if isinstance(xiWCW, float):
            xiWCW = (xiWCW,)
        if not _is_int(nsnaps):
            msg = f"nsnaps must be an integer, but its {type(nsnaps)}"
            raise TypeError(msg)
        if nsnaps <= 0:
            msg = f"nsnaps must be positive, got {nsnaps}"
            raise ValueError(msg)
        self.nsnaps: int = int(nsnaps)
        self.clustering_algorithm = clustering_algorithm
        self.water_types_to_find = water_types_to_find
        self.restart_after_find = restart_after_found
        # what run methods fall back to: options given here or read from a file,
        # never what an earlier run used
        self._given = {}
        if min_samples is None:
            # nsnaps=1 has no grid, but is used as a placeholder before restart_cluster
            self.min_samples = (
                self._check_and_setup_MSRC(0.25, None) if nsnaps > 1 else []
            )
        else:
            self.min_samples = self._check_min_samples(min_samples)
            # copies: changing the attributes or the caller's lists changes nothing
            self._given["min_samples"] = tuple(self.min_samples)
        self.water_types_to_find, self.xis = self._check_cls_alg_and_whichH(
            clustering_algorithm,
            water_types_to_find,
            _DEFAULT_XIS if xis is None else xis,
        )
        self._given["clustering_algorithm"] = clustering_algorithm
        # copies of the same type: a list given stays a list on the attributes
        self._given["water_types_to_find"] = copy.copy(self.water_types_to_find)
        if xis is not None:
            self._given["xis"] = copy.copy(self.xis)
        self.normalize_orientations: bool = normalize_orientations
        self.numbpct_oxygen = numbpct_oxygen
        self.numbpct_hyd_orient_analysis = numbpct_hyd_orient_analysis
        self.kmeans_ang_cutoff = kmeans_ang_cutoff
        self.kmeans_inertia_cutoff = kmeans_inertia_cutoff
        self.conserved_angdiff_cutoff = FCW_angdiff_cutoff
        self.conserved_angstd_cutoff = FCW_angstd_cutoff
        self.other_waters_hyd_minsamp_pct = other_waters_hyd_minsamp_pct
        self.noncon_angdiff_cutoff = nonFCW_angdiff_cutoff
        self.halfcon_angstd_cutoff = HCW_angstd_cutoff
        self.weakly_angstd_cutoff = WCW_angstd_cutoff
        self.weakly_explained = weakly_explained
        self.xiFCW = xiFCW
        self.xiHCW = xiHCW
        self.xiWCW = xiWCW
        self.njobs = njobs
        self.verbose = verbose
        self.debugO = debugO
        self.debugH = debugH
        self.plotreach = plotreach
        self.plotend = plotend
        self.restart_data_file = restart_data_file
        self.output_file: str | None = output_file
        if self.plotend:
            if not (self.debugH < 2 or self.debugO < 2):
                self.plotend = False
                warnings.warn(
                    (
                        "plotend set to True while debugH or debugO are >1;"
                        " setting back to False"
                    ),
                    stacklevel=2,
                )
        self._waterO: list[np.ndarray] = []
        self._waterH1: list[np.ndarray] = []
        self._waterH2: list[np.ndarray] = []
        self._water_type: list[str] = []

    def run(self, oxygen_positions, hydrogen1_positions, hydrogen2_positions):
        """Run water clustering.

        Results will be stored in ``self.water_clusters``.

        Args:
            oxygen_positions (np.ndarray): Oxygen coordinates.
            hydrogen1_positions (np.ndarray): Hydrogen 1 orientations.
            hydrogen2_positions (np.ndarray): Hydrogen 2 orientations.
        """
        self._run(oxygen_positions, hydrogen1_positions, hydrogen2_positions)

    def _run(self, Odata, H1, H2, **options):
        # options are set only once the data is checked against them, so a
        # rejected call leaves the instance as it was
        self._check_file_names()
        data = self._check_data(Odata, H1, H2, options)
        for name, value in options.items():
            setattr(self, name, value)
        # a fresh run starts without results; restart_cluster bypasses this
        self._waterO, self._waterH1, self._waterH2, self._water_type = [], [], [], []
        self._scan_clustering_params(*data)

    def _run_options(self, clustering_algorithm, whichH, xis):
        # None falls back to what was given to the constructor or read from a file,
        # copied so changing the attributes set from it changes nothing later
        if clustering_algorithm is None:
            clustering_algorithm = self._given["clustering_algorithm"]
        if whichH is None:
            whichH = copy.copy(self._given["water_types_to_find"])
        if xis is None:
            xis = copy.copy(self._given.get("xis", _DEFAULT_XIS))
        whichH, xis = self._check_cls_alg_and_whichH(clustering_algorithm, whichH, xis)
        return {
            "clustering_algorithm": clustering_algorithm,
            "water_types_to_find": whichH,
            "xis": xis,
        }

    def multi_stage_reclustering(
        self,
        Odata: np.ndarray,
        H1: np.ndarray | None,
        H2: np.ndarray | None,
        clustering_algorithm: str | None = None,
        lower_minsamp_pct: float | None = None,
        every_minsamp: int | None = None,
        xis: list[float] | None = None,
        whichH: list[str] | None = None,
    ) -> None:
        """Multi Stage ReClustering (MSRC) procedure.

        Main loop - loops over water clustering parameter space
        (minsamp and xi) and clusters oxygens first - if a clustering
        with satisfactory oxygen clustering and hydrogen orientation
        clustering (optional) is found, elements of that water cluster
        are removed from the data set and water clustering starts from
        the beginning. Loops until no satisfactory clusterings are
        found. For more details see :cite:`conservedwatersearch2022`.

        Options left as ``None`` fall back to the values given to
        :py:meth:`__init__` or read from a results file (see
        :py:meth:`read_and_set_water_clust_options`), or else to the
        defaults below. Options given here apply to this call only. The
        values used are set on the instance and saved with the results, so
        :py:meth:`run` and restarts repeat this call.

        Args:
            Odata (np.ndarray): Oxygen coordinates.
            H1 (np.ndarray | None): Hydrogen 1 orientations. If None ``whichH``
                must be "onlyO".
            H2 (np.ndarray | None): Hydrogen 2 orientations. If None ``whichH``
                must be "onlyO".
            clustering_algorithm (str | None, optional): Options are
                "OPTICS", "HDBSCAN" or "HDBSCAN_GPU" (HDBSCAN on GPU via
                cuML). OPTICS provides slightly better results, but is
                also slightly slower. If ``None`` the given
                ``clustering_algorithm`` is used. Defaults to None.
            lower_minsamp_pct (float | None, optional): Fraction of
                ``nsnaps``, between 0 and 1, that sets the low end of the
                minsamp range, ``int(nsnaps * lower_minsamp_pct)``; the
                range runs from there up to ``nsnaps`` and minsamp values
                below 2 are never used (see ``every_minsamp``). If
                ``None`` 0.25 is used. If both ``lower_minsamp_pct`` and
                ``every_minsamp`` are ``None`` and ``min_samples`` were
                given, those are used instead. Defaults to None.
            every_minsamp (int | None, optional): Step for sampling of
                minsamp. An explicit step counts up from
                ``int(nsnaps * lower_minsamp_pct)`` to ``nsnaps``,
                skipping values below 2; 1 uses every integer, and
                ``nsnaps`` itself is only included when the step divides
                ``nsnaps - int(nsnaps * lower_minsamp_pct)``. If ``None``
                at most 30 values evenly spread from ``nsnaps`` down to
                ``max(int(nsnaps * lower_minsamp_pct), 2)`` are used,
                both included and rounded to integers, so gaps between
                neighbours differ by at most 1; that is every integer in
                the range when it holds 30 or fewer. Defaults to None.
            xis (list[float] | None, optional): List of xis for OPTICS
                clustering. This is ignored for HDBSCAN. If ``None`` the
                given ``xis`` are used, or
                [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00001]
                if none were given. Defaults to None.
            whichH (list[str] | None, optional): Defines which water types
                to search for. Any combination of "FCW", "HCW" and "WCW"
                is allowed, or "onlyO" for oxygen clustering only. If
                ``None`` the given ``water_types_to_find`` are used.
                Defaults to None.
        """
        self._run(
            Odata,
            H1,
            H2,
            restart_after_find=True,
            min_samples=self._check_and_setup_MSRC(lower_minsamp_pct, every_minsamp),
            **self._run_options(clustering_algorithm, whichH, xis),
        )

    def quick_multi_stage_reclustering(
        self,
        Odata: np.ndarray,
        H1: np.ndarray | None,
        H2: np.ndarray | None,
        clustering_algorithm: str | None = None,
        lower_minsamp_pct: float | None = None,
        every_minsamp: int | None = None,
        xis: list[float] | None = None,
        whichH: list[str] | None = None,
    ) -> None:
        """Quick Multi Stage ReClustering (QMSRC) procedure.

        Main loop - loops over water clustering parameter space
        (minsamp and xi) and clusters oxygens first - clusters with
        satisfactory oxygen clustering and hydrogen orientation
        clustering (optional) are found, elements of those water cluster
        are added to the list of conserved waters. The data for those
        waters is removed from the data set but clustering does not
        restart.

        Options left as ``None`` fall back to the values given to
        :py:meth:`__init__` or read from a results file (see
        :py:meth:`read_and_set_water_clust_options`), or else to the
        defaults below. Options given here apply to this call only. The
        values used are set on the instance and saved with the results, so
        :py:meth:`run` and restarts repeat this call.

        Args:
            Odata (np.ndarray): Oxygen coordinates.
            H1 (np.ndarray | None): Hydrogen 1 orientations. If None ``whichH``
                must be "onlyO".
            H2 (np.ndarray | None): Hydrogen 2 orientations. If None ``whichH``
                must be "onlyO".
            clustering_algorithm (str | None, optional): Options are
                "OPTICS", "HDBSCAN" or "HDBSCAN_GPU" (HDBSCAN on GPU via
                cuML). OPTICS provides slightly better results, but is
                also slightly slower. If ``None`` the given
                ``clustering_algorithm`` is used. Defaults to None.
            lower_minsamp_pct (float | None, optional): Fraction of
                ``nsnaps``, between 0 and 1, that sets the low end of the
                minsamp range, ``int(nsnaps * lower_minsamp_pct)``; the
                range runs from there up to ``nsnaps`` and minsamp values
                below 2 are never used (see ``every_minsamp``). If
                ``None`` 0.25 is used. If both ``lower_minsamp_pct`` and
                ``every_minsamp`` are ``None`` and ``min_samples`` were
                given, those are used instead. Defaults to None.
            every_minsamp (int | None, optional): Step for sampling of
                minsamp. An explicit step counts up from
                ``int(nsnaps * lower_minsamp_pct)`` to ``nsnaps``,
                skipping values below 2; 1 uses every integer, and
                ``nsnaps`` itself is only included when the step divides
                ``nsnaps - int(nsnaps * lower_minsamp_pct)``. If ``None``
                at most 30 values evenly spread from ``nsnaps`` down to
                ``max(int(nsnaps * lower_minsamp_pct), 2)`` are used,
                both included and rounded to integers, so gaps between
                neighbours differ by at most 1; that is every integer in
                the range when it holds 30 or fewer. Defaults to None.
            xis (list[float] | None, optional): List of xis for OPTICS
                clustering. This is ignored for HDBSCAN. If ``None`` the
                given ``xis`` are used, or
                [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00001]
                if none were given. Defaults to None.
            whichH (list[str] | None, optional): Defines which water types
                to search for. Any combination of "FCW", "HCW" and "WCW"
                is allowed, or "onlyO" for oxygen clustering only. If
                ``None`` the given ``water_types_to_find`` are used.
                Defaults to None.
        """
        self._run(
            Odata,
            H1,
            H2,
            restart_after_find=False,
            min_samples=self._check_and_setup_MSRC(lower_minsamp_pct, every_minsamp),
            **self._run_options(clustering_algorithm, whichH, xis),
        )

    def single_clustering(
        self,
        Odata: np.ndarray,
        H1: np.ndarray | None,
        H2: np.ndarray | None,
        clustering_algorithm: str | None = None,
        minsamp: int | None = None,
        xi: float | None = None,
        whichH: list[str] | None = None,
    ) -> None:
        """Single clustering procedure.

        In single clustering procedure oxygen clustering is run only
        once with given ``minsamp`` and ``xi`` (if applicable - only for
        OPTICS). If ``minsamp`` or ``xi`` is ``None`` and several
        ``min_samples`` or ``xis`` were given to the constructor or read
        from a file, all of them are scanned.

        Options left as ``None`` fall back to the values given to
        :py:meth:`__init__` or read from a results file (see
        :py:meth:`read_and_set_water_clust_options`), or else to the
        defaults below. Options given here apply to this call only. The
        values used are set on the instance and saved with the results, so
        :py:meth:`run` and restarts repeat this call.

        Args:
            Odata (np.ndarray): Oxygen coordinates.
            H1 (np.ndarray | None): Hydrogen 1 orientations. If None ``whichH``
                must be "onlyO".
            H2 (np.ndarray | None): Hydrogen 2 orientations. If None ``whichH``
                must be "onlyO".
            clustering_algorithm (str | None, optional): Options are
                "OPTICS", "HDBSCAN" or "HDBSCAN_GPU" (HDBSCAN on GPU via
                cuML). OPTICS provides slightly better results, but is
                also slightly slower. If ``None`` the given
                ``clustering_algorithm`` is used. Defaults to None.
            minsamp (int | None, optional): Minimum samples parameter
                for OPTICS or HDBSCAN. Must be between 2 and ``nsnaps``.
                If ``None`` the given ``min_samples`` are used, or
                ``numbpct_oxygen`` * ``nsnaps`` (kept between 2 and
                ``nsnaps``) if none were given. Defaults to None.
            xi (float | None, optional): Xi value for OPTICS. If ``None``
                the given ``xis`` are used, or 0.05 if none were given. If
                ``clustering_algorithm`` is HDBSCAN its ignored. Defaults to
                None.
            whichH (list[str] | None, optional): Defines which water types
                to search for. Any combination of "FCW", "HCW" and "WCW"
                is allowed, or "onlyO" for oxygen clustering only. If
                ``None`` the given ``water_types_to_find`` are used.
                Defaults to None.
        """
        min_samples, xis = self._check_and_setup_single(xi, minsamp)
        self._run(
            Odata,
            H1,
            H2,
            restart_after_find=False,
            min_samples=min_samples,
            **self._run_options(clustering_algorithm, whichH, xis),
        )

    def save_results(self, file_name: str) -> None:
        """Saves clustering results and parameters to a file.

        Top of the results file contains clustering parameters after
        which results are saved in the same file. An existing file is
        replaced only once the new one is completely written.

        Args:
            file_name (str): File name to save results to.
        """
        with _replacing(file_name) as tmp_name, open(tmp_name, "w") as f:
            self._write_results(f)

    def _write_results(self, f):
        # to a text stream, which checkpoints also hold
        self._save_clustering_options(f)
        for i in range(len(self._waterO)):
            if len(self._waterH1) == 0 and len(self._waterH2) == 0:
                _append_new_result(self._water_type[i], self._waterO[i], None, None, f)
            else:
                _append_new_result(
                    self._water_type[i],
                    self._waterO[i],
                    self._waterH1[i],
                    self._waterH2[i],
                    f,
                )

    def restart_cluster(
        self,
        partial_results_file: str,
        partial_data_file: str,
    ) -> None:
        """Read a checkpoint and restart the clustering procedure from it.

        ``partial_data_file`` is the checkpoint a run saves to its
        ``restart_data_file``: the rows left to cluster, under comment lines
        (starting with ``#``) that hold all else a restart needs. The first is
        ``# ConservedWaterSearch checkpoint``, the second counts the waters
        found, N, and the rows, M, and says where the scan goes on:
        ``# waters N rows M next TYPE K``, with water type TYPE at index K of
        ``min_samples``, or ``# waters N rows M finished``. The options and
        the N waters follow, as a results file holds them. A restart reads only
        this file, so ``partial_results_file`` is not read and need not
        exist. It keeps the waters read and goes on where the run stopped, so
        it ends with the waters of the uninterrupted run, none lost or
        repeated; restarting a finished run adds nothing. A checkpoint that
        cannot be read, or does not hold N waters and M rows, raises
        ``ValueError`` naming the file.

        The file is a checkpoint if one of the comment lines it starts with is
        the first line above; comment and blank lines above that line, such as
        a note, are skipped. If none is, but one counts waters and rows as the
        second line above does, that first line was deleted or changed, and
        the file is refused; so is a file that ends within that first line.
        Any other file is the data file of an earlier version, which holds
        only the rows, perhaps under comment lines. These are restarted with
        ``partial_results_file``, from which the options and waters are read:
        every water read is kept and the scan starts over. Those of
        development versions after 0.5.1 start with a line such as the
        second one above, without ``rows M`` and perhaps followed by a check
        value, which is not read: the first N waters of the results file are
        kept, a results file with fewer is rejected, and the scan goes on as
        that line says. The restart saves its checkpoints in the format
        above.

        If ``output_file`` or ``restart_data_file`` is set, it is overwritten
        with all results or a checkpoint as clustering proceeds;
        ``restart_data_file`` may be the checkpoint read, and ``output_file``
        only if ``restart_data_file`` is set, else ``ValueError`` is raised.
        The options read become the values the run methods use for arguments
        left as ``None``. If the files, or the names to save to, are rejected
        before the scan starts, the instance is left unchanged. The options
        of a run being restarted are edited in the ``#`` lines of its
        checkpoint, not in the results file, which is not read.

        Args:
            partial_data_file (str): File name of the checkpoint, or the
                data file of an earlier version.
            partial_results_file (str): File name of the results file,
                read only with a data file of an earlier version.
        """
        self._check_file_names(partial_data_file)
        if not os.path.isfile(partial_data_file):
            msg = f"data file not found: {partial_data_file}"
            raise FileNotFoundError(msg)
        try:
            # one handle, so a file replaced meanwhile is read whole and numpy reads
            # the rows as text whatever the name; without a byte order mark
            with open(partial_data_file, encoding="utf-8-sig") as f:
                leading, row = _leading_lines(f)
                with warnings.catch_warnings():
                    # the last water found can consume all data, leaving no rows;
                    # zero rows then pass through below without clustering
                    warnings.filterwarnings(
                        "ignore", "loadtxt: input contained no data"
                    )
                    try:
                        data: np.ndarray = np.loadtxt(
                            itertools.chain([row], f), ndmin=2
                        )
                        rows_error = None
                    except ValueError as error:
                        rows_error = error
        except UnicodeDecodeError as error:
            msg = f"cannot restart from {partial_data_file}: it is not text ({error})"
            raise ValueError(msg) from error
        start = _checkpoint_start(leading)
        checkpoint = isinstance(start, int)
        if checkpoint:
            # a checkpoint holds all a restart needs, from its first line on; the
            # comment lines above the rows, without the "# " savetxt put first
            header = [
                line.rstrip("\n")[2:]
                for line in itertools.takewhile(
                    lambda line: line[:1] == "#", leading[start + 1 :]
                )
            ]
            source, lines = partial_data_file, header[1:]
            held = header[0] if header else ""
        elif start is not None:
            # never the data file of an earlier version: its rows may be fewer
            why = f"its line {_CHECKPOINT!r} is missing or changed above {start!r}"
            if _CHECKPOINT.startswith(start):
                why = f"it ends in {start!r}, its first line {_CHECKPOINT!r} cut short"
            msg = f"cannot restart from {partial_data_file}: {why}"
            raise ValueError(msg)
        elif not os.path.isfile(partial_results_file):
            msg = (
                f"partial results file not found: {partial_results_file}, which"
                f" {partial_data_file} needs: it has no line {_CHECKPOINT!r}, so it"
                " is read as the data file of an earlier version, without the"
                " options and waters"
            )
            raise FileNotFoundError(msg)
        else:
            # data files of earlier versions hold only the rows, under the line of
            # a development version if its first
            source = f"{partial_results_file} with {partial_data_file}"
            with open(partial_results_file) as f:
                lines = f.read().splitlines()
            first = next((line.lstrip() for line in leading if line.strip()), "")
            held = first.rstrip("\n")[2:] if first[2:].startswith("waters") else None
        # attributes are replaced, not changed in place, so a shallow copy
        # restores the instance when the files are rejected
        previous = dict(vars(self))
        try:
            n_saved = position = None
            if held is not None:
                position = _HELD.fullmatch(held)
                # a checkpoint counts its rows too
                if position is None or (checkpoint and position[2] is None):
                    msg = (
                        f"the line {f'# {held}'!r} is not"
                        f" '# waters N{' rows M' * checkpoint} next TYPE K' or"
                        f" '# waters N{' rows M' * checkpoint} finished'"
                    )
                    raise ValueError(msg)
                n_saved = int(position[1])
            if rows_error is not None:
                msg = f"a row is cut short or not all numbers ({rows_error})"
                if isinstance(rows_error, UnicodeDecodeError):
                    msg = f"it is not text ({rows_error})"
                raise ValueError(msg) from rows_error
            if len(data) and (
                data.shape[1] not in (3, 9) or not np.isfinite(data).all()
            ):
                msg = "its rows are not all of 3 or 9 finite numbers"
                raise ValueError(msg)
            if checkpoint and len(data) != int(position[2]):
                msg = (
                    f"it holds {len(data)} rows, not the {position[2]} it counts: it"
                    " was cut short or edited"
                )
                raise ValueError(msg)
            if data.shape[1] == 3:
                Odata: np.ndarray = data
                H1: np.ndarray | None = None
                H2: np.ndarray | None = None
            else:
                Odata = data[:, :3]
                H1 = data[:, 3:6]
                H2 = data[:, 6:9]
            self._set_options(lines)
            self._check_cls_alg_and_whichH(
                self.clustering_algorithm, self.water_types_to_find, self.xis
            )
            results = read_results(io.StringIO("\n".join(lines)))
            # checked before the results loaded below replace the current ones
            Odata, H1, H2 = self._check_data(Odata, H1, H2)
            # an earlier version may have saved waters past the count to its
            # results file; a checkpoint holds as many as it counts
            found = len(results[0])
            if n_saved is not None and (
                found < n_saved or (checkpoint and found > n_saved)
            ):
                msg = (
                    f"the waters read are {found}, not the {n_saved} counted: a"
                    " file was edited or the files are not of one run"
                )
                raise ValueError(msg)
            # the water type and min_samples index are those of the options read
            types, start = self._scan_types(), (0, 0)
            if position is not None and position[3] is None:
                start = (len(types), 0)
            elif position is not None:
                if position[3] not in types or int(position[4]) > len(self.min_samples):
                    msg = (
                        f"it goes on with {position[3]} at min_samples index"
                        f" {position[4]}, which its options do not have"
                    )
                    raise ValueError(msg)
                start = (types.index(position[3]), int(position[4]))
            # waters an earlier version wrote after its checkpoint have their rows
            # still in the data, so they are found again
            self._water_type, self._waterO, self._waterH1, self._waterH2 = (
                r[:n_saved] for r in results
            )
            if "onlyO" in self.water_types_to_find:
                # onlyO waters have no hydrogens, as in a fresh run
                self._waterH1, self._waterH2 = [], []
        except (ValueError, TypeError, IndexError) as error:
            vars(self).update(previous)
            # parsing a line that is missing or cut short indexes past its end
            why = error
            if isinstance(error, IndexError):
                why = "an option or water line is missing or cut short"
            msg = f"cannot restart from {source}: {why}"
            raise ValueError(msg) from error
        except BaseException:
            vars(self).update(previous)
            raise
        # not self.run(), which would discard the results loaded above
        self._scan_clustering_params(Odata, H1, H2, start)

    def read_and_set_water_clust_options(self, file_name: str) -> None:
        """Reads clustering options from file.

        Reads all class clustering options from save file and sets
        the parameters. The run methods then fall back to the
        clustering algorithm, water types, xis and min_samples read, as if
        they were given to the constructor; the single xi 0.0 that earlier
        versions saved for HDBSCAN runs counts as no xis given.

        Args:
            file_name (str): Results or partial results file from which
                procedure parameters will be read.
        """
        if not os.path.isfile(file_name):
            error_msg = "output file not found"
            raise FileNotFoundError(error_msg)
        with open(file_name) as f:
            text = f.read()
        lines = text.splitlines()
        leading = _leading_lines(text.splitlines(keepends=True))[0]
        if _checkpoint_start(leading) is not None:
            msg = f"{file_name} is a checkpoint, not a results file: restart from it"
            raise ValueError(msg)
        self._set_options(lines)

    def _set_options(self, lines):
        """Set the options of the lines of a results file, as given ones."""
        self.nsnaps = int(lines[0].strip())
        if self.nsnaps <= 0:
            msg = f"nsnaps must be positive, got {self.nsnaps}"
            raise ValueError(msg)
        self.clustering_algorithm = lines[1].strip(" ")
        self.water_types_to_find = tuple([i for i in lines[2].split(" ")])
        self.restart_after_find = lines[3].strip() == "True"
        # older versions saved grids down to 1 or 0, which OPTICS rejects
        self.min_samples = [int(i) for i in lines[4].split() if int(i) >= 2]
        self.xis = tuple([_read_number(i) for i in lines[5].split(" ")])
        self.numbpct_oxygen = _read_number(lines[6])
        self.normalize_orientations = lines[7].strip() == "True"
        self.numbpct_hyd_orient_analysis = _read_number(lines[8])
        self.kmeans_ang_cutoff = _read_number(lines[9])
        self.kmeans_inertia_cutoff = _read_number(lines[10])
        self.conserved_angdiff_cutoff = _read_number(lines[11])
        self.conserved_angstd_cutoff = _read_number(lines[12])
        self.other_waters_hyd_minsamp_pct = _read_number(lines[13])
        self.noncon_angdiff_cutoff = _read_number(lines[14])
        self.halfcon_angstd_cutoff = _read_number(lines[15])
        self.weakly_angstd_cutoff = _read_number(lines[16])
        self.weakly_explained = _read_number(lines[17])
        self.xiFCW = tuple([_read_number(i) for i in lines[18].split(" ")])
        self.xiHCW = tuple([_read_number(i) for i in lines[19].split(" ")])
        self.xiWCW = tuple([_read_number(i) for i in lines[20].split(" ")])
        njobs = lines[21].strip()
        self.njobs = None if njobs == "None" else _read_count(njobs)
        self.verbose = _read_count(lines[22])
        self.debugO = _read_count(lines[23])
        self.debugH = _read_count(lines[24])
        self.plotreach = lines[25].strip() == "True"
        self.plotend = lines[26].strip() == "True"
        self._given = {
            "clustering_algorithm": self.clustering_algorithm,
            "water_types_to_find": self.water_types_to_find,
        }
        # earlier versions saved this placeholder for HDBSCAN runs
        if self.clustering_algorithm == "OPTICS" or self.xis != (0.0,):
            self._given["xis"] = self.xis
        # a placeholder nsnaps=1 has no grid
        if self.min_samples:
            self._given["min_samples"] = tuple(self.min_samples)

    @classmethod
    def create_from_file(
        cls,
        file_name: str,
    ) -> WaterClustering:
        """Create a :py:class:`WaterClustering` class from a file.

        The options read from the file become the values the run methods use
        for arguments left as ``None``. It reads a results file, not a
        checkpoint, which raises ``ValueError``.

        Args:
            file_name (str): Results or partial results file from which
                procedure parameters will be read.

        Returns:
            creates an instance of :py:class:`WaterClustering`
            class by reading options from a file.
        """
        instance = cls(1)
        instance.read_and_set_water_clust_options(file_name)
        return instance

    @classmethod
    def create_from_files_and_restart(
        cls, partial_output: str, partial_data_file: str
    ) -> WaterClustering:
        """Create a :py:class:`WaterClustering` from file and restart the procedure.

        The run goes on from the checkpoint ``partial_data_file`` (see
        :py:meth:`restart_cluster`), which is all it reads, unless it is the
        data file of an earlier version. It keeps saving to the two files
        given: the checkpoint to ``partial_data_file`` and the results to
        ``partial_output``, which need not exist, so a further restart works
        the same. They must be two files, neither named as the other with
        ``.tmp`` appended, else ``ValueError`` is raised. The options read
        become the values the run methods use for arguments left as ``None``.

        Args:
            partial_output (str): File the results are saved to; read only
                with a data file of an earlier version.
            partial_data_file (str): File name of the checkpoint, or the
                data file of an earlier version.

        Returns:
            creates an instance of :py:class:`WaterClustering`
            class and restarts clustering
        """
        instance = cls(1)
        # keep checkpointing to the files the run is resumed from
        instance.output_file = partial_output
        instance.restart_data_file = partial_data_file
        instance.restart_cluster(partial_output, partial_data_file)
        return instance

    def visualise_pymol(
        self,
        aligned_protein: str | None = None,
        output_file: str | None = None,
        active_site_ids: list[int] | None = None,
        crystal_waters: str | None = None,
        ligand_resname: str | None = None,
        dist: float = 10.0,
        density_map: str | None = None,
        polar_contacts: bool = False,
        lunch_pymol: bool = True,
        reinitialize: bool = True,
    ) -> None:
        """Visualise results using `pymol <https://pymol.org/>`__.

        Args:
            aligned_protein (str, optional): file name containing protein
                configuration trajectory was aligned to. If ``None``
                only waters are shown. Defaults to None.
            output_file (str | None, optional): File to save the
                visualisation state. If ``None``, a pymol session is started
                (this probably doesn't work on Mac OSX). Defaults to None.
            active_site_ids (list[int] | None, optional): Residue ids -
                numbers of aminoacids in active site. These are visualised
                as licorice. Defaults to None.
            crystal_waters (str | None, optional): PDBid from which crystal
                waters will attempted to be extracted. Defaults to None.
            ligand_resname (str | None, optional): Residue name of the
                ligand around which crystal waters (oxygens) shall be
                selected. Defaults to None.
            dist (float): distance from the centre of ligand around which
                crystal waters shall be selected. Defaults to 10.0.
            density_map (str | None, optional): Water density map to add to
                visualisation session (usually .dx file). Defaults to
                None.
            polar_contacts (bool, optional): If `True` polar contacts
                between waters and protein will be visualised. Defaults to
                False.
            lunch_pymol (bool, optional): If `True` pymol will be lunched
                in interactive mode. If `False` pymol will be imported
                without lunching. Defaults to True.
            reinitialize (bool, optional): If `True` pymol will be
                reinitialized (defaults restored and objects cleaned).
                Defaults to True.
        """
        visualise_pymol(
            self._water_type,
            self._waterO,
            self._waterH1,
            self._waterH2,
            aligned_protein=aligned_protein,
            output_file=output_file,
            active_site_ids=active_site_ids,
            crystal_waters=crystal_waters,
            ligand_resname=ligand_resname,
            dist=dist,
            density_map=density_map,
            polar_contacts=polar_contacts,
            lunch_pymol=lunch_pymol,
            reinitialize=reinitialize,
        )

    def visualise_nglview(
        self,
        aligned_protein: str | None = None,
        active_site_ids: list[int] | None = None,
        crystal_waters: str | None = None,
        density_map: str | None = None,
    ) -> NGLWidget:
        """Visualise the results using nglview.

        `nglview <https://github.com/nglviewer/nglview>`__ can be used to
        visualise the results of the clustering procedure. We recommend using
        pymol visualisation as it is more informative and provides more
        options.

        Args:
            aligned_protein (str, optional): File containing protein
                configuration the original trajectory was aligned to.
                Defaults to ``None``.
            active_site_ids (list[int] | None, optional): Residue ids -
                numbers of aminoacids in active site. These are visualised
                as licorice. Defaults to None.
            crystal_waters (str | None, optional): PDBid from which crystal
                waters will attempted to be extracted. Defaults to None.
            density_map (str | None, optional): Water density map to add to
                visualisation session (usually .dx file). Defaults to None.

        Returns:
            NGLWidget: returns nglview instance widget which can be run
            in Ipyhon/Jupyter to create a visualisation instance
        """
        return visualise_nglview(
            self._water_type,
            self._waterO,
            self._waterH1,
            self._waterH2,
            aligned_protein=aligned_protein,
            active_site_ids=active_site_ids,
            crystal_waters=crystal_waters,
            density_map_file=density_map,
        )

    @property
    def water_type(self) -> list[str]:
        """List containing conserved water type classifications.

        Contains conserved water type classifications in the same order
        as coordinates in ``waterO`` and ``waterH1`` and ``waterH2``.
        Water types:

        - FCW (Fully Conserved Water): hydrogens are strongly oriented in
          two directions with angle of 104.5
        - HCW (Half Conserved Water): one set (cluster) of hydrogens is
          oriented in certain directions and other are spread into different
          orientations with angle of 104.5
        - WCW (Weakly Conserved Water): several orientation combinations
          exsist with satisfying water angles

        For more information see :cite:`conservedwatersearch2022` and
        :ref:`conservedwaters_theory_background_methods`).

        Returns:
            list[str]: Returns a list of strings containing water type
            classification - "FCW" or "HCW" or "WCW", or "O_clust" if
            only oxygen clustering ("onlyO") was performed.
        """
        return self._water_type

    @property
    def waterO(self) -> list[np.ndarray]:
        """Oxygen coordinates of water molecules classified using clustering.

        Returns:
            list[np.ndarray]: Returns a list of 3D xyz
            coordinates of oxygen positions in space, each the mean
            position of the oxygens in its cluster
        """
        return self._waterO

    @property
    def waterH1(self) -> list[np.ndarray]:
        """Coordinates of first Hydrogen atom of water molecules from clustering.

        Returns:
            list[np.ndarray]: Returns a list of 3D xyz
            coordinates of first hydrogens' positions in space: the
            oxygen position plus the unit vector of the mean orientation
            of the hydrogen's orientation cluster, so 1 A from the oxygen
            (with ``normalize_orientations=False`` the vector instead has
            the length of the oxygen cluster's first hydrogen 1
            orientation)
        """
        return self._waterH1

    @property
    def waterH2(self) -> list[np.ndarray]:
        """Coordinates of second Hydrogen atom of water molecules from clustering.

        Returns:
            list[np.ndarray]: Returns a list of 3D xyz
            coordinates of second hydrogens' positions in space, placed
            as in :py:attr:`waterH1`
        """
        return self._waterH2

    @property
    def water_clusters(self) -> list[dict]:
        """A single list containing main results.

        List of dicts containing coordinates of oxygen and two hydrogens
        and water classification. Each element in the list is a
        dictionary that contains keys "O", "H1", "H2" and "type" which
        correspond to oxygen coordinates, hydrogen 1 coordinates,
        hydrogen 2 coordinates and water classification respectively.
        The oxygen is the mean position of its oxygen cluster, and each
        hydrogen is the oxygen plus the unit vector of a mean hydrogen
        orientation, so 1 A from the oxygen (see :py:attr:`waterH1`), not
        a mean hydrogen position.
        Waters found by oxygen clustering only ("O_clust") have no
        "H1" and "H2".
        """
        water_clusters = []
        for i in range(len(self._waterO)):
            if len(self._waterH1) > 0:
                water_clusters.append(
                    {
                        "O": self._waterO[i],
                        "H1": self._waterH1[i],
                        "H2": self._waterH2[i],
                        "type": self._water_type[i],
                    }
                )
            else:
                water_clusters.append(
                    {
                        "O": self._waterO[i],
                        "type": self._water_type[i],
                    }
                )
        return water_clusters

    def _scan_clustering_params(self, Odata, H1=None, H2=None, start=(0, 0)):
        """Scan for waters from ``start``, indices into the water types and grid.

        A checkpoint records where an uninterrupted run goes on from, so a
        restart from it resumes there and ends as that run would.
        """
        self._save_intermediate_data(Odata, H1, H2, start)
        # digests of (orientations, water types) whose analysis found no water;
        # options can change between scans, so each scan starts empty
        self._failed_analyses: set[tuple[bytes, tuple]] = set()
        # HDBSCAN variants have no xi: one pass, keeping the user's xis for OPTICS
        xis = self.xis if self.clustering_algorithm == "OPTICS" else (0.0,)
        types = self._scan_types()
        for w in range(start[0], len(types)):
            wt = types[w]
            # a restart's first pass goes on where its run stopped
            first = start[1] if w == start[0] else 0
            found: bool = self._enough_rows(len(Odata))
            while found:
                found = False
                # loop over minsamps- from N(snapshots) to 0.75*N(snapshots)
                for k in range(first, len(self.min_samples)):
                    i = self.min_samples[k]
                    # sklearn rejects a min_samples above the number of rows
                    if i > len(Odata):
                        continue
                    if self.clustering_algorithm == "OPTICS":
                        clust: OPTICS | HDBSCAN = OPTICS(
                            min_samples=int(i), n_jobs=self.njobs
                        )  # type: ignore
                        clust.fit(Odata)
                    # loop over xi
                    for j in xis:
                        # recalculate reachability - OPTICS reachability has
                        # to be recaculated when changing minsamp
                        core = None
                        if self.clustering_algorithm in ("HDBSCAN", "HDBSCAN_GPU"):
                            clust = self._fit_hdbscan(Odata, i)
                            clusters: np.ndarray = clust.labels_
                            # a lone site: the plain fit labels only its densest points
                            if len(Odata) < self.nsnaps * 2 and (
                                np.unique(clusters[clusters != -1]).size == 1
                            ):
                                core = clusters
                                clust, clusters = self._refit_lone_site(Odata, i, clust)
                        elif self.clustering_algorithm == "OPTICS":
                            clusters = cluster_optics_xi(
                                reachability=clust.reachability_,  # type: ignore
                                predecessor=clust.predecessor_,  # type: ignore
                                ordering=clust.ordering_,  # type: ignore
                                min_samples=i,
                                xi=j,
                            )[0]
                        # Debug stuff
                        if self.debugO > 0:
                            dbgt: str = ""
                            if self.verbose > 0:
                                (_aa, bb) = np.unique(clusters, return_counts=True)
                                dbgt = (
                                    f"Oxygen clustering {type(clust)} "
                                    f"minsamp={i}, xi={j}, "
                                    f"{len(np.unique(clusters[clusters != -1]))} "
                                    f"clusters \n"
                                    f"Required N(elem) range:"
                                    f"{self.nsnaps * self.numbpct_oxygen:.2f} to "
                                    f"{(2 - self.numbpct_oxygen) * self.nsnaps}; "
                                    f"(tar cls size={self.nsnaps} and numbpct="
                                    f"{self.numbpct_oxygen:.2f})\n"
                                    f"Largest RMS radius: {_MAX_SITE_RADIUS} A\n"
                                    f"N(elements) for each cluster: {bb}\n"
                                )
                                print(dbgt)
                            ff: Figure = _oxygen_clustering_plot(
                                Odata,
                                clust,
                                clusters,
                                dbgt,
                                self.debugO,
                                self.plotreach,
                            )
                        waters, idcs = self._analyze_oxygen_clustering(
                            Odata,
                            H1,
                            H2,
                            clusters,
                            [wt],
                        )
                        # a whole lone site that gives no water: its dense core may
                        if (
                            len(waters) == 0
                            and core is not None
                            and not np.array_equal(core, clusters)
                        ):
                            waters, idcs = self._analyze_oxygen_clustering(
                                Odata, H1, H2, core, [wt]
                            )
                        if self.debugO == 1:
                            plt = _check_mpl_installation()
                            plt.close(ff)
                        if len(waters) > 0:
                            found = True
                            Odata, H1, H2 = self._delete_data(idcs, Odata, H1, H2)
                            self._add_water_solutions(waters)
                            # an uninterrupted run goes on with the grid again
                            # (MSRC) or with its next value
                            self._save_intermediate_data(
                                Odata,
                                H1,
                                H2,
                                (w, 0 if self.restart_after_find else k + 1),
                            )
                            break
                    enough = self._enough_rows(len(Odata))
                    if (found and self.restart_after_find) or not enough:
                        break
                first = 0
                if not self.restart_after_find or not self._enough_rows(len(Odata)):
                    break
        if self.restart_data_file is not None:
            # finished, so a restart from this checkpoint adds nothing
            self._save_intermediate_data(Odata, H1, H2, (len(types), 0))
        if (self.debugH == 1 or self.debugO == 1) and self.plotend:
            plt = _check_mpl_installation()
            plt.show()

    def _fit_hdbscan(self, Odata, min_samples, epsilon=0.0):
        """Fit HDBSCAN or HDBSCAN_GPU to oxygen positions.

        ``epsilon`` is cluster_selection_epsilon: with allow_single_cluster,
        a single cluster selected (the root of the tree) labels the points
        that joined it within this distance rather than only its densest.
        """
        params = {
            "min_cluster_size": int(self.nsnaps * self.numbpct_oxygen),
            "min_samples": int(min_samples),
            "max_cluster_size": int(self.nsnaps * (2 - self.numbpct_oxygen)),
            "cluster_selection_method": "eom",
            "allow_single_cluster": len(Odata) < self.nsnaps * 2,
            "cluster_selection_epsilon": epsilon,
        }
        if self.clustering_algorithm == "HDBSCAN":
            # copy: never modify the caller's array
            clust = HDBSCAN(**params, n_jobs=self.njobs, copy=True)
            clust.fit(Odata)
        else:
            # cuML's min_samples excludes the point itself, sklearn's includes it
            params["min_samples"] = max(int(min_samples) - 1, 1)
            clust = CUML_HDBSCAN(**params, output_type="numpy")
            # cuML computes in float32: centre to keep precision
            clust.fit(Odata - Odata.mean(axis=0))
        return clust

    def _refit_lone_site(self, Odata, min_samples, clust):
        """Return the fit and labels to use for a lone site HDBSCAN found.

        The plain fit labels only the densest points of a lone site, often
        enough to pass the size check, so the refit that labels every point
        within ``_SITE_EPSILON`` is tried first and used when it gives a
        single cluster that is accepted (by size and spread, else the plain
        fit is used); if that site gives no water, the scan analyses the
        plain fit's labels too. Only a single cluster, the root
        of the tree, is refit: sklearn merges clusters split closer than
        epsilon, and fails doing so (scikit-learn#35473).
        """
        refit = self._fit_hdbscan(Odata, min_samples, _SITE_EPSILON)
        labelled = refit.labels_ != -1
        if np.unique(refit.labels_[labelled]).size == 1 and self._cluster_accepted(
            Odata[labelled]
        ):
            return refit, refit.labels_
        return clust, clust.labels_

    def _cluster_accepted(self, Opoints):
        """Whether an oxygen cluster is accepted: by size, if not spread out.

        Its size must be accepted (see :py:meth:`_size_accepted`) and the
        root mean square distance of its oxygens from their mean position
        at most ``_MAX_SITE_RADIUS``.
        """
        if not self._size_accepted(len(Opoints)):
            return False
        centred = Opoints - Opoints.mean(axis=0)
        return np.sqrt((centred**2).sum(axis=1).mean()) <= _MAX_SITE_RADIUS

    def _enough_rows(self, n):
        """Whether ``n`` rows can hold an oxygen cluster of a size to accept."""
        # below nsnaps, the middle of the size window, only if n is accepted; not
        # for HDBSCAN when its min_cluster_size is below 2, which sklearn rejects
        return n >= self.nsnaps or (
            self._size_accepted(n)
            and (
                self.clustering_algorithm == "OPTICS"
                or int(self.nsnaps * self.numbpct_oxygen) >= 2
            )
        )

    def _size_accepted(self, n):
        """Whether an oxygen cluster of ``n`` points has a size to accept.

        More than ``nsnaps * numbpct_oxygen`` and fewer than
        ``nsnaps * (2 - numbpct_oxygen)`` points, both ends excluded.
        """
        return (
            self.nsnaps * self.numbpct_oxygen
            < n
            < self.nsnaps * (2 - self.numbpct_oxygen)
        )

    def _analyze_oxygen_clustering(
        self,
        Odata: np.ndarray,
        H1: np.ndarray | None,
        H2: np.ndarray | None,
        clusters: np.ndarray,
        whichH: list[str],
    ) -> tuple[list[list], np.ndarray]:
        """Helper function for analysing oxygen and hydrogen clustering.

        Analyzes clusters for oxygen clustering. For oxygen clusters
        which have the size around number of samples, the hydrogen
        orientation analysis is performed and type of water molecule and
        coordinates are returned.

        Args:
            Odata (np.ndarray): Oxygen coordinates
            H1 (np.ndarray | None): Hydrogen 1 orientations. If None ``whichH``
                must be "onlyO".
            H2 (np.ndarray | None): Hydrogen 2 orientations. If None ``whichH``
                must be "onlyO".
            clusters (np.ndarray):  Output of clustering
                results from OPTICS or HDBSCAN.
            whichH (list[str]): Defines which water types to search for.

        Returns:
            tuple[list[list], np.ndarray]:
            returns a list and an array. The list contains valid conserved
            waters found. Each entry in the list is a list which contains
            the positions of oxygen, 2 hydrogen positions and water type
            found (only the oxygen position and "O_clust" for "onlyO"),
            the array holds the integer indices of the oxygens of the
            clusters those waters were found in, to be deleted from the
            data. If ``restart_after_find`` is True, both stop at the first
            cluster that gives waters.
        """
        cluster_ids = np.unique(clusters[clusters != -1])
        cluster_ids.sort()
        waters = []
        # make empty numpy array of integers
        idcs = np.array([], dtype=int)
        # Loop over all oxygen clusters (-1 is non cluster)
        for k in cluster_ids:
            mask = clusters == k
            # more than nsnaps*numbpct_oxygen and fewer than
            # nsnaps*(2-numbpct_oxygen) oxygens, not spread out
            if self._cluster_accepted(Odata[mask]):
                if self.verbose > 0:
                    print(f"O clust {k}, size {len(clusters[clusters == k])}\n")
                O_center = np.mean(Odata[mask], axis=0)
                if "onlyO" not in self.water_types_to_find:
                    # Construct array of hydrogen orientations
                    orientations = np.vstack([H1[mask], H2[mask]])
                    # the analysis is deterministic and its options fixed for a
                    # scan, so the same orientations fail again for this type;
                    # debugH and verbose still analyse (and report) every one
                    failed_key = (
                        hashlib.sha256(orientations.tobytes()).digest(),
                        tuple(whichH),
                    )
                    if failed_key in self._failed_analyses and not (
                        self.debugH or self.verbose
                    ):
                        continue
                    # Analyse clustering with hydrogen orientation analysis
                    # and more debug stuff
                    hyd = hydrogen_orientation_analysis(
                        orientations,
                        self.numbpct_hyd_orient_analysis,
                        self.kmeans_ang_cutoff,
                        self.kmeans_inertia_cutoff,
                        self.conserved_angdiff_cutoff,
                        self.conserved_angstd_cutoff,
                        self.other_waters_hyd_minsamp_pct,
                        self.noncon_angdiff_cutoff,
                        self.halfcon_angstd_cutoff,
                        self.weakly_angstd_cutoff,
                        self.weakly_explained,
                        self.xiFCW,
                        self.xiHCW,
                        self.xiWCW,
                        self.njobs,
                        self.verbose,
                        self.debugH,
                        self.plotreach,
                        whichH,
                        self.normalize_orientations,
                    )
                    if self.plotreach and self.debugH > 0:
                        plt = _check_mpl_installation()
                        plt.show()
                    if len(hyd) > 0:
                        # add water atoms for pymol visualisation
                        for i in hyd:
                            water = [O_center]
                            water.append(O_center + i[0])
                            water.append(O_center + i[1])
                            water.append(i[2])
                            waters.append(water)
                        idcs = np.append(idcs, np.argwhere(mask).flatten())
                        # debug
                        if (
                            self.debugO == 1
                            and self.plotreach == 0
                            and self.debugH == 0
                        ):
                            plt = _check_mpl_installation()
                            plt.show()
                        if self.restart_after_find:
                            return waters, idcs
                    else:
                        self._failed_analyses.add(failed_key)
                else:
                    water = [O_center, "O_clust"]
                    waters.append(water)
                    idcs = np.append(idcs, np.argwhere(mask).flatten())
                    if self.restart_after_find:
                        return waters, idcs
        return waters, idcs

    def _save_clustering_options(self, fname: str | io.TextIOBase | None) -> None:
        """Function that saves clustering options to a file.

        In order to restart the clustering procedure the intermediate
        results and clustering options need to be known. This function
        saves the clustering options, which every checkpoint and results
        file starts with. Flags are saved as ``True`` or ``False``, so they
        are read back with the meaning they had.

            fname (str | io.TextIOBase | None): file name to save
                clustering options to, or a text stream to write them to;
                ``None`` is ``output_file``.
        """
        if fname is None:
            fname = self.output_file
        with (
            contextlib.nullcontext(fname)
            if isinstance(fname, io.TextIOBase)
            else open(fname, "w")
        ) as f:
            print(self.nsnaps, file=f)
            print(self.clustering_algorithm, file=f)
            print(*self.water_types_to_find, file=f)
            print(bool(self.restart_after_find), file=f)
            print(*self.min_samples, file=f)
            print(*self.xis, file=f)
            print(self.numbpct_oxygen, file=f)
            print(bool(self.normalize_orientations), file=f)
            print(self.numbpct_hyd_orient_analysis, file=f)
            print(self.kmeans_ang_cutoff, file=f)
            print(self.kmeans_inertia_cutoff, file=f)
            print(self.conserved_angdiff_cutoff, file=f)
            print(self.conserved_angstd_cutoff, file=f)
            print(self.other_waters_hyd_minsamp_pct, file=f)
            print(self.noncon_angdiff_cutoff, file=f)
            print(self.halfcon_angstd_cutoff, file=f)
            print(self.weakly_angstd_cutoff, file=f)
            print(self.weakly_explained, file=f)
            print(*self.xiFCW, file=f)
            print(*self.xiHCW, file=f)
            print(*self.xiWCW, file=f)
            print(None if self.njobs is None else int(self.njobs), file=f)
            print(int(self.verbose), file=f)
            print(int(self.debugO), file=f)
            print(int(self.debugH), file=f)
            print(bool(self.plotreach), file=f)
            print(bool(self.plotend), file=f)

    def _delete_data(
        self,
        elements: np.ndarray,
        Odata: np.ndarray,
        H1: np.ndarray | None = None,
        H2: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """A helper function for deleting data from during MSRC procedure.

        Args:
            elements (np.ndarray): Indices to delete.
            Odata (np.ndarray): Oxygen data set array of
                Oxygen coordinates which will be cut down.
            H1 (None | np.ndarray, optional): Hydrogen 1
                data set array that contains orientations. Defaults to None.
            H2 (None | np.ndarray, optional): Hydrogen 2
                data set array that contains orientations. Defaults to None.


        Returns:
            tuple[ np.ndarray, np.ndarray | None, np.ndarray | None, ]:
            returns a new set of Oxygen and Hydrogen xyz coordinates array
            with some rows deleted.
        """
        Odata = np.delete(Odata, elements, 0)
        if H1 is not None:
            H1 = np.delete(H1, elements, 0)
        if H2 is not None:
            H2 = np.delete(H2, elements, 0)
        return Odata, H1, H2

    def _check_cls_alg_and_whichH(self, clustering_algorithm, whichH, xis):
        """Return ``whichH`` and ``xis`` checked, a single one put in a tuple."""
        if clustering_algorithm not in ("OPTICS", "HDBSCAN", "HDBSCAN_GPU"):
            msg = "clustering algorithm must be OPTICS, HDBSCAN or HDBSCAN_GPU"
            raise ValueError(msg)
        # a single water type or xi may be given without a sequence
        if isinstance(whichH, str):
            whichH = (whichH,)
        if isinstance(xis, float):
            xis = (xis,)
        for i in whichH:
            if i not in ["FCW", "HCW", "WCW", "onlyO"]:
                msg = (
                    "whichH supports onlyO or any combination of FCW, HCW and WCW"
                    f" given option is invalid {i}"
                )
                raise ValueError(msg)
        if "onlyO" in whichH and len(whichH) > 1:
            msg = "onlyO cannot be used with other water types"
            raise ValueError(msg)
        # checked for HDBSCAN variants too, which keep them for a later OPTICS run
        if len(xis) == 0:
            msg = "xis must not be empty"
            raise ValueError(msg)
        for i in xis:
            if not isinstance(i, float):
                msg = "xis must contain floats"
                raise TypeError(msg)
            if i > 1 or i < 0:
                msg = "xis should be between 0 and 1"
                raise ValueError(msg)
        return whichH, xis

    def _check_min_samples(self, min_samples):
        """Return ``min_samples`` checked, as a list in descending order."""
        # a single integer or any iterable of integers
        if _is_int(min_samples):
            min_samples = [min_samples]
        if isinstance(min_samples, (str, bytes)) or not isinstance(
            min_samples, Iterable
        ):
            msg = (
                "min_samples must be an integer or an iterable of integers,"
                f" got {min_samples!r}"
            )
            raise TypeError(msg)
        min_samples = list(min_samples)
        if len(min_samples) == 0:
            msg = "min_samples must not be empty"
            raise ValueError(msg)
        for i in min_samples:
            if not _is_int(i):
                msg = f"min_samples must contain integers, got {i!r}"
                raise TypeError(msg)
            if not 2 <= i <= self.nsnaps:
                msg = f"min_samples must be between 2 and nsnaps={self.nsnaps}, got {i}"
                raise ValueError(msg)
        return sorted(min_samples, reverse=True)

    def _check_and_setup_single(self, xis, minsamp):
        if minsamp is None and "min_samples" in self._given:
            # checked again: nsnaps may have been read from a file since
            min_samples = self._check_min_samples(self._given["min_samples"])
        else:
            if minsamp is None and self.nsnaps < 2:
                msg = (
                    f"no min_samples of 2 or more for nsnaps={self.nsnaps};"
                    " use 2 or more snapshots"
                )
                raise ValueError(msg)
            if minsamp is None:
                # kept in range, so a large numbpct_oxygen does not reject a
                # minsamp nobody gave
                minsamp = min(
                    max(int(self.numbpct_oxygen * self.nsnaps), 2), self.nsnaps
                )
            elif not _is_int(minsamp):
                msg = "minsamp must be an int"
                raise TypeError(msg)
            if not 2 <= minsamp <= self.nsnaps:
                msg = (
                    f"minsamp must be between 2 and nsnaps={self.nsnaps}, got {minsamp}"
                )
                raise ValueError(msg)
            min_samples = [minsamp]
        if xis is None:
            return min_samples, copy.copy(self._given.get("xis", [0.05]))
        if not isinstance(xis, float):
            msg = "xi must be a float"
            raise TypeError(msg)
        if xis < 0 or xis > 1:
            msg = "xis should be between 0 and 1"
            raise ValueError(msg)
        return min_samples, [xis]

    def _check_and_setup_MSRC(self, lower_minsamp_pct, every_minsamp):
        given = self._given.get("min_samples")
        if lower_minsamp_pct is None and every_minsamp is None and given is not None:
            # checked again: nsnaps may have been read from a file since
            return self._check_min_samples(given)
        if lower_minsamp_pct is None:
            lower_minsamp_pct = 0.25
        if lower_minsamp_pct > 1.0000001 or lower_minsamp_pct < 0:
            msg = "lower_misamp_pct must be between 0 and 1"
            raise ValueError(msg)
        lowest = int(self.nsnaps * lower_minsamp_pct)
        if every_minsamp is None:
            # OPTICS rejects min_samples below 2
            grid = range(max(lowest, 2), self.nsnaps + 1)
            # 30 values evenly spread over the range; while it holds 30 or fewer
            # integers the spacing is at most 1, so rounding keeps every one
            spread = np.linspace(grid[-1], grid[0], 30).round() if grid else []
            minsamps: list = sorted({int(i) for i in spread}, reverse=True)
        elif not _is_int(every_minsamp):
            msg = "every_minsamp must be integer"
            raise TypeError(msg)
        elif every_minsamp <= 0 or every_minsamp > self.nsnaps:
            msg = "every_minsamp must be  0<every_minsamp<=nsnaps"
            raise ValueError(msg)
        else:
            grid = range(lowest, self.nsnaps + 1, every_minsamp)
            # OPTICS rejects min_samples below 2
            minsamps = [i for i in reversed(grid) if i >= 2]
        if not minsamps:
            hint = "raise lower_minsamp_pct or lower every_minsamp"
            if self.nsnaps < 2:
                hint = "use 2 or more snapshots"
            msg = (
                f"no min_samples of 2 or more in range({grid.start}, {grid.stop},"
                f" {grid.step}); {hint}"
            )
            raise ValueError(msg)
        return minsamps

    def _check_data(self, Odata, H1, H2, options=None):
        # checked with the options a run is about to set; restarts from saved
        # options skip the constructor checks, so the GPU is checked here too
        settings = {
            "clustering_algorithm": self.clustering_algorithm,
            "water_types_to_find": self.water_types_to_find,
            "min_samples": self.min_samples,
            **(options or {}),
        }
        water_types_to_find = settings["water_types_to_find"]
        min_samples = settings["min_samples"]
        if settings["clustering_algorithm"] == "HDBSCAN_GPU":
            if CUML_HDBSCAN is None:
                msg = "HDBSCAN_GPU requires cuML (RAPIDS), see installation docs"
                raise ImportError(msg)
            # cuML rejects min_samples above 1023, and gets min_samples - 1; the
            # grid may be empty when nothing is left to cluster
            if max(min_samples, default=0) > 1024:
                msg = (
                    "HDBSCAN_GPU supports min_samples up to 1024, got "
                    f"{max(min_samples)}; use fewer snapshots or HDBSCAN"
                )
                raise ValueError(msg)
        if (H1 is None or H2 is None) and "onlyO" not in water_types_to_find:
            msg = (
                f"H1 and H2 have to be provided for non oxygen only"
                f" search. Run type {water_types_to_find}"
            )
            raise ValueError(msg)
        data = []
        for name, values in (("Odata", Odata), ("H1", H1), ("H2", H2)):
            if values is None:
                data.append(None)
                continue
            # the precision a restart reads the rows back in, so it ends as the run
            array = np.asarray(values, dtype=np.float64)
            # an empty restart data file loads without columns
            if array.shape[:1] == (0,):
                array = array.reshape(0, 3)
            if array.ndim != 2 or array.shape[1] != 3:
                msg = f"{name} must have shape (N, 3), got {array.shape}"
                raise ValueError(msg)
            data.append(array)
        if len({len(array) for array in data if array is not None}) > 1:
            msg = "Odata, H1 and H2 have to be of same length"
            raise ValueError(msg)
        # no grid is only a problem when enough data is left to cluster
        if len(min_samples) == 0 and self._enough_rows(len(data[0])):
            msg = (
                f"no min_samples of 2 or more to cluster with for nsnaps={self.nsnaps}"
            )
            if self.nsnaps < 2:
                msg += "; use 2 or more snapshots"
            raise ValueError(msg)
        # one canonical row order, so results do not depend on the caller's: by
        # oxygen x, y, z, then H1 and H2 as tie-breakers (lexsort's last key leads)
        keys = [a[:, i] for a in reversed(data) if a is not None for i in (2, 1, 0)]
        order = np.lexsort(keys)
        # indexing copies, so the caller's arrays are never changed; the sort takes
        # -0.0 as 0.0, so + 0.0 makes them one, whichever order they were given in
        return [None if a is None else a[order] + 0.0 for a in data]

    def _save_intermediate_data(self, Oxygen, H1, H2, position):
        """Save the checkpoint, then the results file, output only, from it.

        The checkpoint is the rows left under comment lines: the marker, the
        number of waters and rows and where the scan goes on (``position``,
        past the last type when done), then the results file's text; so it is replaced,
        whole, in one rename.
        """
        if self.restart_data_file is None and self.output_file is None:
            return
        text = io.StringIO()
        self._write_results(text)
        text = text.getvalue()
        if self.restart_data_file is not None:
            if H1 is not None and H2 is not None:
                data = np.c_[Oxygen, H1, H2]
            else:
                data = np.c_[Oxygen]
            types, (w, k) = self._scan_types(), position
            scan = f"next {types[w]} {k}" if w < len(types) else "finished"
            # savetxt starts each header line with "# ", which loadtxt skips
            held = f"waters {len(self._waterO)} rows {len(data)} {scan}"
            header = f"{_MARKER}\n{held}\n{text}".rstrip("\n")
            with _replacing(self.restart_data_file) as tmp_name:
                np.savetxt(tmp_name, data, header=header)
        if self.output_file is not None:
            with _replacing(self.output_file) as tmp_name, open(tmp_name, "w") as f:
                f.write(text)

    def _check_file_names(self, read=None):
        # each file is written under its name with .tmp appended, then renamed, so
        # neither may replace the other, nor output_file the data file a restart
        # reads when no checkpoint is saved; and a file that cannot be written is
        # refused before anything is saved
        for name in (self.output_file, self.restart_data_file):
            if name is not None:
                _writable(name)
        if self.output_file is None:
            return
        dat = self.restart_data_file if self.restart_data_file is not None else read
        if dat is None:
            return
        out, dat = map(os.path.realpath, (self.output_file, dat))
        if dat in (out, f"{out}.tmp") or out == f"{dat}.tmp":
            msg = (
                f"output_file {self.output_file!r} and restart_data_file"
                f" {self.restart_data_file!r} must be two files, neither named as"
                " the other with .tmp appended"
            )
            if self.restart_data_file is None:
                msg = (
                    f"output_file {self.output_file!r} would replace {read!r}, the"
                    " data file this restart reads, and without restart_data_file"
                    " no checkpoint is saved instead"
                )
            raise ValueError(msg)

    def _scan_types(self):
        # fixed ranking whatever the user's order: a site that is FCW must not be
        # taken by a looser WCW or HCW test first
        return [
            t for t in ("FCW", "HCW", "WCW", "onlyO") if t in self.water_types_to_find
        ]

    def _add_water_solutions(
        self,
        waters: list,
    ) -> None:
        """A helper function which adds new water clusters found.

        Args:
            waters (list): List containing results - coordinates of
                oxygens and two hydrogens and water classification.
        """
        for i in waters:
            O_coord = i[0]
            tip = i[-1]
            if len(i) > 2:
                H1 = i[1]
                H2 = i[2]
                self._waterH1.append(H1)
                self._waterH2.append(H2)
            self._waterO.append(O_coord)
            self._water_type.append(tip)


def _oxygen_clustering_plot(
    Odata: np.ndarray,
    cc: OPTICS,
    labels: np.ndarray,
    title: str,
    debugO: int,
    plotreach: bool = False,
) -> Figure:
    """Function for plotting oxygen clustering results.

    For debuging oxygen clustering. Not ment for general usage. ``labels``
    are the cluster labels used, which for OPTICS depend on the xi scanned
    rather than the xi ``cc`` was fit with.

    """
    if type(cc) is not OPTICS:
        plotreach = False
    if debugO > 0:
        plt = _check_mpl_installation()
        fig: Figure = plt.figure()
        if plotreach:
            ax: Axes = fig.add_subplot(1, 2, 1, projection="3d")
        else:
            ax = fig.add_subplot(1, 1, 1, projection="3d")
        for k in np.sort(np.unique(labels)):
            jaba = Odata[labels == k]
            s = 10
            if k == -1:
                s = 0.25
            ax.scatter(
                jaba[:, 0],
                jaba[:, 1],
                jaba[:, 2],
                label=f"{k} ({len(labels[labels == k])})",
                s=s,
            )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(title)
        ax.legend()
        if plotreach:
            plt = _check_mpl_installation()
            lblls = labels[cc.ordering_]
            reachability = cc.reachability_[cc.ordering_]
            ax = fig.add_subplot(1, 2, 2)
            plt.gca().set_prop_cycle(None)
            space = np.arange(len(Odata))
            ax.plot(space, reachability)
            for clst in np.unique(lblls):
                if clst == -1:
                    ax.plot(
                        space[lblls == clst],
                        reachability[lblls == clst],
                        label=f"{clst} ({len(space[lblls == clst])})",
                        color="blue",
                    )
                else:
                    ax.plot(
                        space[lblls == clst],
                        reachability[lblls == clst],
                        label=f"{clst} ({len(space[lblls == clst])})",
                    )
            ax.legend()
    if debugO == 2:
        plt = _check_mpl_installation()
        plt.show()
    return fig
