from __future__ import annotations

import warnings
from itertools import pairwise
from typing import Any

try:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
except ImportError:
    plt = None
    Figure = Any

import numpy as np
from sklearn.cluster import OPTICS, KMeans
from sklearn.exceptions import ConvergenceWarning

# fewest orientations of a state or peak of the second hydrogen of an HCW: more
# than two standard errors of their count
_FEWEST = 5


def hydrogen_orientation_analysis(
    orientations: np.ndarray,
    pct_size_buffer: float = 0.85,
    kmeans_ang_cutoff: float = 120,
    kmeans_inertia_cutoff: float = 0.4,
    FCW_angdiff_cutoff: float = 5,
    FCW_angstd_cutoff: float = 17,
    min_samp_data_size_pct: float = 0.15,
    nonFCW_angdiff_cutoff: float = 15,
    HCW_angstd_cutoff: float = 17,
    WCW_angstd_cutoff: float = 22.5,
    weakly_explained: float = 0.7,
    xiFCW: tuple[float] | list[float] = (0.03,),
    xiHCW: tuple[float] | list[float] = (0.05, 0.01),
    xiWCW: tuple[float] | list[float] = (0.05, 0.001),
    njobs: int = 1,
    verbose: int = 0,
    debugH: int = 0,
    plotreach: bool = False,
    which: tuple[str] | list[str] = ("FCW", "HCW", "WCW"),
    normalize_orientations: bool = True,
) -> list:
    """Determines if the water cluster is conserved and of what type.

    High level function that does hydrogen orientation analysis. Checks
    if the water cluster belongs into one of the following groups by
    analyzing hydrogen orientations:

    - FCW (Fully Conserved Water): hydrogens are strongly oriented in
      two directions with angle of 104.5
    - HCW (Half Conserved Water): one set (cluster) of hydrogens is
      oriented in certain directions and other are spread into different
      orientations with angle of 104.5
    - WCW (Weakly Conserved Water): several orientation combinations
      exist with satisfying water angles

    See :cite:`conservedwatersearch2022` for more information on water
    classification :ref:`conservedwaters_theory_background_methods`.
    If orientations don't satisfy the criteria for any of the waters, an
    empty list is returned.

    Args:
        orientations (np.ndarray): array of hydrogen
            orientations in space, the two hydrogens of each molecule,
            either in consecutive rows (H1 and H2 of the first molecule,
            then of the second, ...) or all H1 orientations followed by the
            H2 orientations in the same order; HCW and WCW use the rows of
            each molecule when they can tell the layout (see
            :py:func:`find_weakly_conserved_orientations`)
        pct_size_buffer (float, optional): Minimum allowed size of the
            hydrogen orientation cluster. Defaults to 0.85.
        kmeans_ang_cutoff (float, optional): Maximum value of angle (in
            deg) allowed for FCW in kmeans clustering to be considered
            correct water angle. Defaults to 120.
        kmeans_inertia_cutoff (float, optional): upper limit allowed on
            kmeans inertia (measure of spread of data in a cluster).
            Defaults to 0.4.
        FCW_angdiff_cutoff (float, optional): Maximum value of angle (in
            deg) allowed for FCW in OPTICS clustering to be
            considered correct water angle. Defaults to 5.
        FCW_angstd_cutoff (float, optional): Maximal standard deviation
            of angle distribution of orientations of two hydrogens
            allowed for water to be considered FCW. Defaults to 17.
        min_samp_data_size_pct (float, optional): Minimum samples to
            choose for OPTICS clustering as percentage of
            number of water molecules considered for HCW and WCW.
            Defaults to 0.15.
        nonFCW_angdiff_cutoff (float, optional): Maximum difference (in
            deg) between 104.5 and the mean angle of orientations to the
            mean direction of a hydrogen orientation cluster allowed for
            HCW and WCW; also the largest median difference between 104.5
            and the angle of the two hydrogens of the molecules for a row
            layout to be used. Defaults to 15.
        HCW_angstd_cutoff (float, optional): Maximum standard deviation
            (in deg) of the angles of all other orientations to the mean
            direction of the main hydrogen orientation cluster allowed
            for HCW; also the largest spread (rms angle to their mean
            direction) up to which a cluster is grown, and the angle within
            which two HCW waters can be one state. Defaults to 17.
        WCW_angstd_cutoff (float, optional): Maximum standard deviation
            cutoff for WCW angles to be considered correct water angles;
            also the angle within which two WCW waters can be one state.
            Defaults to 22.5.
        weakly_explained (float, optional): percentage of explained
            hydrogen orientations for water to be considered WCW.
            Defaults to 0.7.
        xiFCW (tuple, optional): Xi value for OPTICS clustering for FCW. Don't
            touch this unless you know what you are doing. Defaults to (0.03).
        xiHCW (tuple, optional): Xi value for OPTICS clustering for HCW. Don't
            touch this unless you know what you are doing.
            Defaults to (0.05, 0.01).
        xiWCW (tuple, optional): Xi value for OPTICS clustering for WCW. Don't
            touch this unless you know what you are doing.
            Defaults to (0.05, 0.001).
        njobs (int, optional): how many cpu cores to use for clustering.
            Defaults to 1.
        verbose (int, optional): verbosity of output. Defaults to 0.
        debugH (int, optional): debug level for orientations. Defaults to 0.
        plotreach (bool, optional): weather to plot the reachability
            plot for OPTICS when debuging. Defaults to False.
        which (tuple, optional): tuple of strings denoting which water types to
            search for. Allowed is any combination of FCW (fully
            conserved waters), HCW (half conserved waters) and WCW
            (weakly conserved waters). Defaults to ["FCW", "HCW",
            "WCW"].
        normalize_orientations (bool, optional): weather to normalize
            the orientation vectors to unit distance. Defaults to True.

    Returns:
        list: returns a list containing two orientations of hydrogens
        and water classification string ("FCW", "HCW", "WCW"), if
        not conserved returns an empty list. An HCW whose second hydrogen
        moves freely around the first is returned as one water with the
        second orientation equal to the first, which means it has no
        preferred direction; it is not a water geometry.
    """
    orientations = np.array(orientations)
    # check length of orientations - it has to be bigger then 1 and even
    orishape = orientations.shape
    if len(orishape) != 2:
        value_error_string = "Orientations have to be a 2D array"
        raise ValueError(value_error_string)
    Hnum = orishape[0]
    dimnum = orishape[1]
    if dimnum != 3:
        value_error_string = "Orientations must be vectors of dimension 3"
        raise ValueError(value_error_string)
    if Hnum < 2 or Hnum % 2 != 0:
        value_error_string = (
            "Number of orientations must be even!"
            " Each water molecule has 2 hydrogen atoms!"
        )
        raise ValueError(value_error_string)
    if normalize_orientations:
        orientations = orientations / np.linalg.norm(
            orientations, axis=1, keepdims=True
        )
    # Check if water is conserved
    if "FCW" in which:
        for xi in xiFCW:
            conserved = find_fully_conserved_orientations(
                orientations,
                pct_size_buffer=pct_size_buffer,
                kmeans_ang_cutoff=kmeans_ang_cutoff,
                kmeans_inertia_cutoff=kmeans_inertia_cutoff,
                angdiff_cutoff=FCW_angdiff_cutoff,
                angstd_cutoff=FCW_angstd_cutoff,
                xi=xi,
                njobs=njobs,
                verbose=verbose,
                debugH=debugH,
                plotreach=plotreach,
            )
            if len(conserved) > 0:
                return conserved
    if "HCW" in which:
        for xi in xiHCW:
            half_conserved = find_half_conserved_orientations(
                orientations,
                pct_size_buffer=pct_size_buffer,
                min_samp_data_size_pct=min_samp_data_size_pct,
                angdiff_cutoff=nonFCW_angdiff_cutoff,
                angstd_cutoff=HCW_angstd_cutoff,
                xi=xi,
                njobs=njobs,
                verbose=verbose,
                debugH=debugH,
                plotreach=plotreach,
            )
            if len(half_conserved) > 0:
                return half_conserved
    if "WCW" in which:
        for xi in xiWCW:
            semi_conserved = find_weakly_conserved_orientations(
                orientations,
                pct_size_buffer=pct_size_buffer,
                min_samp_data_size_pct=min_samp_data_size_pct,
                pct_explained=weakly_explained,
                angdiff_cutoff=nonFCW_angdiff_cutoff,
                angstd_cutoff=WCW_angstd_cutoff,
                xi=xi,
                njobs=njobs,
                verbose=verbose,
                debugH=debugH,
                plotreach=plotreach,
            )
            if len(semi_conserved):
                return semi_conserved
    return []
    # I want this to return an array with hydrogen orientations combinations


def find_fully_conserved_orientations(
    orientations: np.ndarray,
    pct_size_buffer: float = 0.85,
    kmeans_ang_cutoff: float = 120,
    kmeans_inertia_cutoff: float = 0.4,
    angdiff_cutoff: float = 5,
    angstd_cutoff: float = 17.0,
    xi: float = 0.03,
    njobs: int = 1,
    verbose: int = 0,
    debugH: int = 0,
    plotreach: bool = False,
) -> list:
    """Check if orientations belong to FCW.

    Checks if given oxygen cluster can be considered as a fully
    conserved water based on hydrogen orientations. Fully conserved
    water is one which has well defined hydrogen orientations in two
    distinctive groups (ie strongly hydrogen bonded for both hydrogens).
    To check if water is conserved, one first checks if k means
    clustering of hydrogen orientations gives two distinctive clusters
    with low inertia and required angle between the clusters. Afterwards
    more rigorous check is carried out with OPTICS clustering where
    again the spread of orientations and angle is considered. Each of
    the two OPTICS clusters must also be one peak, with no dip inside,
    so that two or more close states of a hydrogen are not one wide FCW.

    Args:
        orientations (np.ndarray): array of hydrogen
            orientations in space
        pct_size_buffer (float, optional): Minimum allowed size of the
            hydrogen orientation cluster. Defaults to 0.85.
        kmeans_ang_cutoff (float, optional): Maximum value of angle (in
            deg) allowed for FCW in kmeans clustering to be considered
            correct water angle. Defaults to 120.
        kmeans_inertia_cutoff (float, optional): upper limit allowed on
            kmeans inertia (measure of spread of data in a cluster).
            Defaults to 0.4.
        angdiff_cutoff (float, optional): Maximum value of angle (in
            deg) allowed for FCW in OPTICS clustering to be
            considered correct water angle. Defaults to 5.
        angstd_cutoff (float, optional): Maximal standard deviation
            of angle distribution of orientations of two hydrogens
            allowed for water to be considered FCW. Defaults to 17.
        xi (float, optional): Xi value for OPTICS clustering for FCW. Don't
            touch this unless you know what you are doing.
            Defaults to 0.03.
        njobs (int, optional): how many cpu cores to use for clustering.
            Defaults to 1.
        verbose (int, optional): verbosity of output. Defaults to 0.
        debugH (int, optional): debug level for orientations. Defaults to 0.
        plotreach (bool, optional): weather to plot the reachability
            plot for OPTICS when debugging. Defaults to False.

    Returns:
        list: returns a list containing two orientations of hydrogens
        and water classification string "FCW", if not FCW returns
        empty list
    """
    # number of elements in oxygen cluster
    neioc = int(len(orientations) / 2)
    # for debugging
    counts = np.asarray([0])
    values = np.asarray([0])
    angs12 = 0
    angs21 = 0
    biggest = 0
    secondbiggest = 0
    labels = 0
    cc = 0
    ss = ""
    # conserved hydrogens
    fully_conserved = []
    # Kmeans clustering prepareation - for conserved water analysis only
    # fixed seed so the FCW analysis is reproducible from run to run
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=0)
    # fit kmeans clustering
    __fit(kmeans, orientations)
    if len(kmeans.cluster_centers_) == 2:
        Kcv1 = kmeans.cluster_centers_[0]
        Kcv2 = kmeans.cluster_centers_[1]
        # Calculate angles between centers of clusters that
        # represent hydrogen orientation
        ang = (
            360.0
            / (2.0 * np.pi)
            * np.arccos(
                np.clip(
                    np.dot(
                        Kcv1 / np.linalg.norm(Kcv1),
                        Kcv2 / np.linalg.norm(Kcv2),
                    ),
                    -1.0,
                    1.0,
                )
            )
        )
        # check if angle between cluster centres is about right and
        # check if spread (variance) of orientations is sufficiently low
        if (
            ang < kmeans_ang_cutoff
            and kmeans.inertia_ / len(orientations) < kmeans_inertia_cutoff
        ):
            # Perform OPTICS clustering on hydrogen orientations; minsamp is
            # same for all water types, however here we force min_cluster size
            # to be given.
            msp = int(neioc * pct_size_buffer)
            msp = msp if msp >= 2 else 2
            cc = OPTICS(min_samples=msp, xi=xi, n_jobs=njobs)
            __fit(cc, orientations)
            labels = cc.labels_
            # Calculate number of elements in each cluster
            (values, counts) = np.unique(labels[labels != -1], return_counts=True)
            # if number of optics clusters for hydrogen clustering is >0
            if len(np.sort(np.unique(labels[labels != -1]))) == 2:
                # find two biggest clusters
                biggest = values[np.argsort(counts)[-1]]
                secondbiggest = values[np.argsort(counts)[-2]]
                # check if size of two biggest clusters are between
                # 0.85 and 1.15*sizeofOxygenCluster
                if (
                    len(orientations[labels == biggest])
                    <= neioc * (2 - pct_size_buffer)
                    and len(orientations[labels == secondbiggest])
                    <= neioc * (2 - pct_size_buffer)
                    and len(orientations[labels == biggest]) > neioc * pct_size_buffer
                    and len(orientations[labels == secondbiggest])
                    > neioc * pct_size_buffer
                ):
                    # calculate angles between average orientation of
                    # one cluster with elements(orientations) of the other cluster
                    angs12 = __angles_to_mean_direction(
                        orientations[labels == secondbiggest],
                        orientations[labels == biggest],
                    )
                    angs21 = __angles_to_mean_direction(
                        orientations[labels == biggest],
                        orientations[labels == secondbiggest],
                    )
                    # check if average angles are the water angle, symmetric
                    # and that their std. deviation is low
                    if (
                        np.abs(np.mean(angs21) - np.mean(angs12)) < angdiff_cutoff
                        and np.abs(np.mean(angs12) - 104.5) < angdiff_cutoff
                        and np.abs(np.mean(angs21) - 104.5) < angdiff_cutoff
                        and np.std(angs12) < angstd_cutoff
                        and np.std(angs21) < angstd_cutoff
                        # each hydrogen one peak: two close states of it, a dip
                        # between them, are two waters, not one wide FCW
                        and all(
                            len(__lumps(orientations[labels == k])) == 1
                            for k in (biggest, secondbiggest)
                        )
                    ):
                        # conserved
                        if verbose > 0:
                            print("conserved found")
                        fully_conserved.append(
                            __return_normalized_orientation_pair(
                                orientations,
                                labels,
                                biggest,
                                secondbiggest,
                                "FCW",
                            )
                        )
    # Debug needs neoic,orientations,kmeans,ang,k,counts,biggest,
    # s econdbiggest,angs12,angs21,cc kmeans
    if verbose > 0 or debugH > 0:
        sk = (
            f"Conserved - kmeans analysis:\n"
            f"angle - mean: {ang:.2f}(calced)<{kmeans_ang_cutoff:.2f};"
            f" inertia per H: {kmeans.inertia_ / len(orientations):.2f}"
            f"(calced)<{kmeans_inertia_cutoff:.2f}\n"
        )
    if debugH == 2 or (debugH == 1 and len(fully_conserved) > 0):
        __plot3Dorients(111, kmeans.labels_, orientations, sk)
    # OPTICS
    if debugH > 0 or verbose > 0:
        ss = (
            f"Fully Conserved - OPTICS analysis;depends on pct size"
            f" buffer:{pct_size_buffer:.2f}\n"
            f"cluster sizes: {counts}; clust labels:{values};biggest: {biggest}"
            f"; secondbiggest: {secondbiggest}\n"
            f"clusters size: {neioc * pct_size_buffer:.2f}<"
            f"{len(orientations[labels == biggest])},"
            f"{len(orientations[labels == secondbiggest])}"
            f"(calced)<{neioc * (2 - pct_size_buffer):.2f}\n"
            f"angle mean: {np.abs(np.mean(angs21) - np.mean(angs12)):.2f}(calced)"
            f"<{angdiff_cutoff:.2f}); 12 std : {np.std(angs12):.2f};21 std: "
            f"{np.std(angs21):.2f} (both <{angstd_cutoff:.2f})\n"
            f"diff from 104.5: {np.abs(np.mean(angs12) - 104.5):.2f}, "
            f"{np.abs(np.mean(angs21) - 104.5):.2f} (both <{angdiff_cutoff:.2f})\n"
        )
    # Printing
    if verbose == 2 or (verbose == 1 and len(fully_conserved) > 0):
        print(sk + ss)
    # Debug plots
    __hydrogen_orient_plots(
        labels,
        orientations,
        cc,
        ss,
        (
            f"Reachability of optics plot\n"
            f"minsamples={int(neioc * pct_size_buffer)}; xi={xi}"
        ),
        len(fully_conserved) > 0,
        debugH,
        plotreach,
    )
    # End of function
    return fully_conserved


def find_half_conserved_orientations(
    orientations: np.ndarray,
    pct_size_buffer: float = 0.85,
    min_samp_data_size_pct: float = 0.35,
    angdiff_cutoff: float = 15,
    angstd_cutoff: float = 17.0,
    xi: float = 0.01,
    njobs: int = 1,
    verbose: int = 0,
    debugH: int = 0,
    plotreach: bool = False,
) -> list:
    """Checks if given orientations belong to HCW.

    Checks if given oxygen cluster can be considered as a half conserved
    water based on hydrogen orientations. Half conserved water is one
    which has one well defined hydrogen orientation (ie one strongly
    hydrogen bonded hydrogen). To check if water is half conserved, one
    calculates OPTICS clustering of hydrogen orientations. One then
    loops over clusters in an attempt to find a hydrogen orientation
    cluster which is the size of oxygen cluster and weather the angle
    between that cluster with all other orientations is of right angle
    and if spread of orientations is sufficiently low. A cluster OPTICS
    labels only in part, the rest as noise or as further clusters, is taken
    whole, as long as its orientations stay within angstd_cutoff (rms angle)
    of their mean direction and no cluster in it is a peak apart from the
    others; a cluster with a dip inside is cut into its lumps, as the FCW
    check sees them, but one that spreads half the water angle (rms) or more
    only when every lump is within angstd_cutoff, so a ring is not cut into
    parts that look like directions. A wide state can then go unreported: one
    state scattered 30 degrees with 300 to 1000 molecules gives no water on 59
    of 90 sites. Waters whose other hydrogen's orientations form one peak
    are one state, reported once at the mean of all of them; two peaks with a
    dip between them are two waters (for waters up to angstd_cutoff apart and
    the limits of the dip, see :py:func:`find_weakly_conserved_orientations`).
    The main hydrogen is the biggest cluster that is one direction, its
    orientations within half the water angle (rms) of their mean direction.

    When the other hydrogen is in tight states only, each state found is a
    water (small states are often not found, see the docs): the states are
    the waters whose other hydrogen is within angstd_cutoff
    (rms) of its mean and holds 5 or more orientations (more than two standard
    errors of their count), their windows of azimuth on the cone
    (angstd_cutoff either side) do not overlap, and fewer than 15% of the
    other orientations lie outside the windows.
    Otherwise only the waters whose other hydrogen is one direction and a peak
    on the cone are reported: around the main direction, more of the other
    orientations lie within angstd_cutoff (of azimuth; the water's own spread
    when wider) of it than in the next twice that on either side, by more than
    2.5 standard errors of a count (7 orientations for a tight peak with
    nothing beside it); another water that is one state (its second hydrogen
    spreads no more than angstd_cutoff) with a dip between it and this one is
    a peak of its own and does not count as lying beside it. With no such peak
    the other hydrogen moves freely around the first: an HCW whose second
    hydrogen moves freely around the first is reported as one water with the
    second hydrogen equal to the first, which means it has no preferred
    direction; it is not a water geometry. Half the water angle is a limit on
    the spread of a cluster, not a sharp limit on a single lump of the second
    hydrogen on the cone, which ends as such a water the more often the wider
    it is (with FCW not searched: 22% of sites with all second hydrogens under
    35 degrees rms from their mean, from 58% with 30 molecules to none with
    300; 67% at 44 to 48, 76% at 50 to 54, 95% from 56).

    Args:
        orientations (np.ndarray): array of hydrogen
            orientations in space, the two hydrogens of each molecule,
            either in consecutive rows (H1 and H2 of the first molecule,
            then of the second, ...) or all H1 orientations followed by the
            H2 orientations in the same order
        pct_size_buffer (float, optional): Minimum allowed size of the
            hydrogen orientation cluster. Defaults to 0.85.
        min_samp_data_size_pct (float, optional): Minimum samples to
            choose for OPTICS clustering as percentage of
            number of water molecules considered for HCW and WCW.
            Defaults to 0.35.
        angdiff_cutoff (float, optional): Maximum difference (in deg)
            between 104.5 and the mean angle of all other orientations to
            the mean direction of the main hydrogen orientation cluster
            allowed for HCW; also the largest median difference between
            104.5 and the angle of the two hydrogens of the molecules for a
            row layout to be used. Defaults to 15.
        angstd_cutoff (float, optional): Maximum standard deviation (in
            deg) of the angles of all other orientations to the mean
            direction of the main hydrogen orientation cluster allowed
            for HCW; also the largest spread up to which a cluster is
            grown, and the angle within which two waters can be one state.
            Defaults to 17.
        xi (float, optional): Xi value for OPTICS clustering for HCW. Don't
            touch this unless you know what you are doing.
            Defaults to 0.01.
        njobs (int, optional): how many cpu cores to use for clustering.
            Defaults to 1.
        verbose (int, optional): verbosity of output. Defaults to 0.
        debugH (int, optional): debug level for orientations. Defaults to 0.
        plotreach (bool, optional): weather to plot the reachability
            plot for OPTICS when debugging. Defaults to False.

    Returns:
        list: returns a list containing two orientations of hydrogens
        and water classification string "HCW", if not HCW returns
        an empty list; a single water with two equal orientations when
        the second hydrogen moves freely around the first
    """
    # number of elements in oxygen cluster
    neioc = int(len(orientations) / 2)
    half_conserved = []
    sk = ""
    ss = ""
    # Optics clustering for hydrogen orientations - minsamp is same for all water types
    msp = int(neioc * min_samp_data_size_pct)
    msp = msp if msp >= 2 else 2
    cc = OPTICS(
        min_samples=msp,
        xi=xi,
        n_jobs=njobs,
    )
    __fit(cc, orientations)
    whole = __whole_xi_clusters(cc, orientations, angstd_cutoff)
    # a cluster with a dip inside is as many clusters as it has lumps (as for
    # FCW), the biggest keeping its label; a cluster that is no one direction (a
    # ring or a wide arc) only into tight lumps, else its parts would look like
    # directions
    for k in np.unique(whole[whole != -1]):
        rows = np.flatnonzero(whole == k)
        lumps = sorted(
            __lumps(orientations[rows]),
            key=lambda i: (-len(i), tuple(orientations[rows[i]].mean(0))),
        )
        if __spread(orientations[rows]) >= 104.5 / 2 and any(
            __spread(orientations[rows[i]]) > angstd_cutoff for i in lumps
        ):
            continue
        for i in lumps[1:]:
            whole[rows[i]] = whole.max() + 1
    # lebels without -1
    labels = whole[whole != -1]
    (values, counts) = np.unique(labels, return_counts=True)
    # the biggest cluster that is one direction: the other hydrogen spread
    # around the cone can be as big a cluster, but spreads (rms angle to its
    # mean direction) over more than half the water angle; with none nothing is
    # found below
    one = np.array(
        [__spread(orientations[whole == k]) < 104.5 / 2 for k in values], dtype=bool
    )
    bestcand = values[one][np.argmax(counts[one])] if one.any() else None
    labels = whole
    # if there is more then 1 cluster
    if len(np.unique(labels)) > 1:
        N_elems = len(orientations[labels == bestcand])
        # Debug
        if verbose > 0:
            sk += f"Cluster {bestcand} has {neioc * pct_size_buffer:.2f}<"
            sk += f"{N_elems}<{neioc * (2 - pct_size_buffer):.2f} elements\n"
        # check if number of elements in hydrogen orientation cluster is
        # between 0.80 and 1.20 elements of Oxygen cluster
        if (
            N_elems < neioc * (2 - pct_size_buffer)
            and N_elems > neioc * pct_size_buffer
        ):
            # calculating average angle between average orientation of selected
            # cluster and all other orientations
            angs1all = __angles_to_mean_direction(
                orientations[labels != bestcand], orientations[labels == bestcand]
            )
            # Debug
            if verbose > 0 or debugH > 0:
                sk += "result angles: mean= "
                sk += f"{np.abs(np.mean(angs1all) - 104.5):.2f}(Calced)<"
                sk += f"{angdiff_cutoff:.2f}; std dev={np.std(angs1all):.2f}"
                sk += f"(Calced)<{angstd_cutoff:.2f}\n"
            # check if angle and its std deviation is satisfactory
            if (
                np.abs(np.mean(angs1all) - 104.5) < angdiff_cutoff
                and np.std(angs1all) < angstd_cutoff
            ):
                # -1 has to be inclueded in case main cluster is ok and -1
                # is everywhere, to produce a HCW still
                pairs = [[bestcand, j] for j in np.unique(labels[labels != bestcand])]
                waters = __distinct_waters(
                    orientations,
                    labels,
                    pairs,
                    __molecule_rows(orientations, angdiff_cutoff),
                    angstd_cutoff,
                )
                main = __unit(np.mean(orientations[labels == bestcand], axis=0))
                # states: waters whose other hydrogen is tight (within
                # angstd_cutoff, rms, of its mean) and holds 5 or more
                # orientations (more than two standard errors of their count),
                # each with a window of angstd_cutoff of azimuth either side on
                # the cone; when the windows do not overlap and fewer than 15%
                # of the other orientations lie outside them, none are diffuse
                # and each state is a water
                others = orientations[labels != bestcand]
                states, centres = [], []
                inside = np.zeros(len(others), dtype=bool)
                for w in waters:
                    second = orientations[np.isin(labels, w[1])]
                    if __spread(second) <= angstd_cutoff and len(second) >= _FEWEST:
                        states.append(w)
                        centres.append(second.mean(0))
                        inside |= (
                            np.abs(__azimuths(others, centres[-1], main))
                            < angstd_cutoff
                        )
                separate = all(
                    abs(__azimuths(centres[j], centres[i], main)) >= 2 * angstd_cutoff
                    for i in range(len(states))
                    for j in range(i + 1, len(states))
                )
                peaks = states
                if not states or not separate or (~inside).sum() >= 0.15 * len(others):
                    # some are diffuse: the waters that stand out on the cone;
                    # with none the other hydrogen moves freely around the first:
                    # one water whose second hydrogen is the first (an umbrella)
                    peaks = []
                    for w in waters:
                        second = orientations[np.isin(labels, w[1])]
                        spread = __spread(second)
                        # a state with a dip between it and this one is a peak
                        # of its own, not what lies beside this one
                        apart = [
                            k
                            for v in waters
                            if v is not w
                            and __spread(orientations[np.isin(labels, v[1])])
                            <= angstd_cutoff
                            and not __no_dip(
                                second, orientations[np.isin(labels, v[1])]
                            )
                            for k in v[1]
                        ]
                        beside = orientations[
                            (labels != bestcand) & ~np.isin(labels, apart)
                        ]
                        if (
                            len(second) >= _FEWEST
                            and spread < 104.5 / 2
                            and __is_peak(
                                beside, second.mean(0), main, max(angstd_cutoff, spread)
                            )
                        ):
                            peaks.append(w)
                for i, j in peaks or [([bestcand], [bestcand])]:
                    if verbose > 0:
                        print("half conserved found", i, j)
                    half_conserved.append(
                        __return_normalized_orientation_pair(
                            orientations, labels, i, j, "HCW"
                        )
                    )
    # Debug
    if verbose > 0 or debugH > 0:
        ss = (
            f"Half Conserved - OPTICS analysis;xi={xi}"
            f"best: {bestcand}; N_hyd_cls (w/o -1): "
            f"{len(np.unique(labels[labels != -1]))};\n N elem in biggest:"
            f"{neioc * (2 - pct_size_buffer):.2f}>"
            f"{len(orientations[labels == bestcand])}>"
            f"{neioc * pct_size_buffer:.2f}\n"
        )
    # Printing
    if verbose == 2 or (verbose == 1 and len(half_conserved) > 0):
        print(ss + sk)
    # Debug plots
    __hydrogen_orient_plots(
        labels,
        orientations,
        cc,
        ss + sk,
        (
            f"Reachability of optics plot\n minsamples="
            f"{int(neioc * min_samp_data_size_pct)}; xi={xi}"
        ),
        len(half_conserved) > 0,
        debugH,
        plotreach,
    )
    # End of function
    return half_conserved


def find_weakly_conserved_orientations(
    orientations: np.ndarray,
    pct_size_buffer: float = 0.85,
    lower_bound_pct_buffer: float = 0.35,
    min_samp_data_size_pct: float = 0.15,
    pct_explained: float = 0.7,
    angdiff_cutoff: float = 15,
    angstd_cutoff: float = 22.5,
    xi: float = 0.01,
    njobs: int = 1,
    verbose: int = 0,
    debugH: int = 0,
    plotreach: bool = False,
) -> list:
    """Checks if given orientations belong to WCW.

    Checks if given oxygen cluster can be considered as a weakly
    conserved water based on hydrogen orientations. weakly conserved
    water is one which has no well defined hydrogen orientation (ie no
    strongly hydrogen bonded hydrogen) but still has distinct hydrogen
    orientational clusters. To check if water is weakly conserved, one
    calculates OPTICS clustering of hydrogen orientations. One then
    loops over clusters in an atempt to find a pair of hydrogen
    orientation clusters which is of the same size and weather the angle
    between the two clusters is of right angle and if spread of
    orientations is sufficiently low. Aditionally triplets are checked
    as well. Here we do the same check but we are looking at cluster one
    vs two other clusters combined. Orientations in no cluster (OPTICS
    noise) count as explained when at the water angle from a cluster, but
    are never reported as a hydrogen direction. Each cluster is reported
    with its partner at the water angle that holds the other hydrogen of
    most of its molecules, the one closest to the water angle on a tie; a
    cluster at the water angle from no single cluster (counted only in a
    triplet) is not reported. The molecules are rows 2k and 2k + 1 or
    rows k and k + n (H1s, then H2s, as
    :py:class:`ConservedWaterSearch.water_clustering.WaterClustering` passes
    them), of those whose pairs of rows have their median angle within
    angdiff_cutoff of 104.5 the one nearer it on average; without such a
    layout the partner is the one closest to the water angle. Two waters
    whose directions are within angstd_cutoff of each other are one state
    when, for each hydrogen, there is no dip between their orientations: along
    the line through the two mean directions, their density at the midpoint is
    not lower than at either mean by more than the noise of the counts (mean
    directions less than 5 degrees apart are always one), and they are
    together one direction (within half the water angle, rms, of their mean
    direction); a dip inside either is not looked for, so a cluster of two
    lumps and one between them can be one state. One state is reported once,
    at the mean of all its orientations; the closest two waters are merged
    first, then again, until no two are one state. Two equal gaussian peaks
    (a dip from 2 standard deviations apart) are told apart in random samples
    of 30 orientations each in 69% at 4.5 standard deviations apart (94% at
    5), of 50 in 69% at 4 (93% at 4.5), of 100 in 57% at 3.5 (97% at 4) and
    of 300 in 45% at 3 (all at 3.5). A peak of fewer than about 10
    orientations shows no dip at any distance: under 2% of samples with 5 or 7
    each up to 6 standard deviations apart, 39% at 6 with 10. Nothing is found
    when fewer than two waters can be reported: a WCW has several sets of
    preferred orientations.

    Args:
        orientations (np.ndarray): array of hydrogen
            orientations in space, the two hydrogens of each molecule,
            either in consecutive rows (H1 and H2 of the first molecule,
            then of the second, ...) or all H1 orientations followed by the
            H2 orientations in the same order
        pct_size_buffer (float, optional): Minimum allowed size of the
            hydrogen orientation cluster. Defaults to 0.85.
        lower_bound_pct_buffer (float, optional): Each hydrogen
            orientation cluster of a WCW pair must hold more orientations
            than this fraction of the number of waters in the oxygen
            cluster; lower than ``pct_size_buffer`` as the orientations of
            a WCW are split over several pairs. A fixed internal value:
            ``hydrogen_orientation_analysis`` and ``WaterClustering``
            always use the default, as the results file does not save it,
            so a run with another value could not be restarted or
            reproduced from its file. Defaults to 0.35.
        min_samp_data_size_pct (float, optional): Minimum samples to
            choose for OPTICS clustering as percentage of
            number of water molecules considered for HCW and WCW.
            Defaults to 0.15.
        pct_explained (float, optional): percentage of explained
            hydrogen orientations for water to be considered WCW.
            Defaults to 0.7.
        angdiff_cutoff (float, optional): Maximum difference (in deg)
            between 104.5 and the mean angle of the orientations of one
            hydrogen orientation cluster to the mean direction of the
            other allowed for WCW; also the largest median difference
            between 104.5 and the angle of the two hydrogens of the
            molecules for a row layout to be used. Defaults to 15.
        angstd_cutoff (float, optional): Maximum standard deviation
            cutoff for WCW angles to be considered correct water angles;
            also the angle within which two waters can be one state.
            Defaults to 22.5.
        xi (float, optional): Xi value for OPTICS clustering for WCW. Don't
            touch this unless you know what you are doing.
            Defaults to 0.01.
        njobs (int, optional): how many cpu cores to use for clustering.
            Defaults to 1.
        verbose (int, optional): verbosity of output. Defaults to 0.
        debugH (int, optional): debug level for orientations. Defaults to 0.
        plotreach (bool, optional): weather to plot the reachability
            plot for OPTICS when debuging. Defaults to False.

    Returns:
        list: returns a list containing two orientations of hydrogens
        and water classification string "WCW", if not WCW returns
        an empty list
    """
    # number of elements in oxygen cluster
    neioc = int(len(orientations) / 2)
    # Optics clustering for hydrogen orientations - minsamp is same for all water types
    msp = int(neioc * min_samp_data_size_pct)
    msp = msp if msp >= 2 else 2
    cc = OPTICS(
        min_samples=msp,
        xi=xi,
        n_jobs=njobs,
    )
    __fit(cc, orientations)
    weakly_conserved = []
    # lebels without -1
    labels = cc.labels_
    (_, counts) = np.unique(labels, return_counts=True)
    weakly = []
    sk = ""
    ss = ""
    # array of already used clusters
    used = []
    # list of labels
    lbls = np.unique(labels)
    # if there is more then 1 cluster
    if len(np.unique(labels)) > 1:
        # Chekc over pairs of clusters
        # loop over OPTICS clusters
        for ii in lbls[lbls != -1]:
            # check if in used
            if ii in used:
                continue
            N_elems = len(orientations[labels == ii])
            # Debug
            if verbose > 0 or debugH > 0:
                sk += f"Cluster {ii} has {neioc * lower_bound_pct_buffer:.2f}<"
                sk += f"{N_elems}<{neioc * (2 - pct_size_buffer):.2f} elements\n"
            # check if size of hydorgen orientation cluster is between 1.20
            # and lower_bound_pct_buffer times number of elements in oxygen cluster
            if (
                N_elems < neioc * (2 - pct_size_buffer)
                and N_elems > neioc * lower_bound_pct_buffer
            ):
                # loop over clusters but not ii
                lblsni = lbls[lbls != ii]
                for jj in lblsni:
                    # check if already used
                    if ii in used:
                        break
                    if jj in used:
                        continue
                    # calculate average angle between average orientation of ii
                    # and all orientations in cluster jj
                    angs1j = __angles_to_mean_direction(
                        orientations[labels == jj], orientations[labels == ii], True
                    )
                    N_elems_jj = len(orientations[labels == jj])
                    # Debug
                    if verbose > 0 or debugH > 0:
                        maxcomp = np.max([N_elems, N_elems_jj])
                        calcedcomp = (1 - pct_size_buffer) * maxcomp
                        sk += f"cluster combo:{ii} & {jj}size:{N_elems},"
                        sk += f"{neioc * lower_bound_pct_buffer:.2f}<{N_elems_jj}<"
                        sk += f"{neioc * (2 - pct_size_buffer):.2f}\n"
                        sk += f"size comparison {np.abs(N_elems - N_elems_jj)}"
                        sk += f"(calced) < {calcedcomp} \n"
                        sk += f"ang diff={np.abs(np.mean(angs1j) - 104.5):.2f}"
                        sk += f"(calced)<{angdiff_cutoff:.2f},std dev:"
                        sk += f"{angstd_cutoff:.2f}>{np.std(angs1j):.2f}(calced)\n"
                    # check if size of new cluster and check if size of clusters
                    # is about equal
                    if (
                        N_elems_jj > neioc * (2 - pct_size_buffer)
                        or N_elems_jj < neioc * lower_bound_pct_buffer
                        or np.abs(N_elems - N_elems_jj)
                        > (1 - pct_size_buffer) * np.max([N_elems, N_elems_jj])
                    ):
                        continue
                    # check if angles and std devs are good
                    if (
                        np.abs(np.mean(angs1j) - 104.5) < angdiff_cutoff
                        and np.std(angs1j) < angstd_cutoff
                        and len(orientations[labels == jj])
                        > neioc * lower_bound_pct_buffer
                        and len(orientations[labels == jj])
                        < neioc * (2 - pct_size_buffer)
                    ):
                        used.append(ii)
                        used.append(jj)
                        weakly.append([ii, jj])
                        break
        # check for triplets if cluster ii has same size as clusters jj+kk
        # and satisfactory angles
        # loop over OPTICS clusters
        for ii in lbls[lbls != -1]:
            # check if in used
            if ii in used:
                continue
            N_elems = len(orientations[labels == ii])
            # orientations of ii
            oi = orientations[labels == ii]
            # loop over clusters but not ii
            lblsni = lbls[lbls != ii]
            for jj in lblsni:
                # check if already used
                if ii in used:
                    break
                if jj in used:
                    continue
                N_elems_jj = len(orientations[labels == jj])
                oj = orientations[labels == jj]
                # loop over clusters but not ii or jj
                lblsnij = lblsni[lblsni != jj]
                for kk in lblsnij:
                    if ii in used:
                        break
                    if jj in used:
                        break
                    if kk in used:
                        continue
                    N_elems_kk = len(orientations[labels == kk])
                    ok = orientations[labels == kk]
                    # calculate average angle between average orientation of ii
                    # and all orientations in cluster jj and kk
                    angs1jk = __angles_to_mean_direction(
                        orientations[(labels == jj) | (labels == kk)], oi, True
                    )
                    angs1j = __angles_to_mean_direction(oj, oi, True)
                    angs1k = __angles_to_mean_direction(ok, oi, True)
                    angsjk = __angles_to_mean_direction(ok, oj, True)
                    angskj = __angles_to_mean_direction(oj, ok, True)
                    # Debug
                    if verbose > 0 or debugH > 0:
                        maxprint = np.max([N_elems, N_elems_jj + N_elems_kk])
                        sizeingprint = (1 - pct_size_buffer) * maxprint
                        sk += f"cluster combo:{ii} & {jj} & {kk} size:"
                        sk += f"{N_elems},{N_elems_jj}, {N_elems_kk} \n"
                        sk += "size check "
                        sk += f"{np.abs(N_elems - (N_elems_jj + N_elems_kk))}"
                        sk += f"(calced)< {sizeingprint}\n"
                        sk += f"ang diff={np.abs(np.mean(angs1jk) - 104.5):.2f}"
                        sk += f"(calced)<{angdiff_cutoff:.2f},std dev:"
                        sk += f"{angstd_cutoff:.2f}>{np.std(angs1jk):.2f}"
                        sk += "(calced)\n"
                        sk += f"ij {ii},{jj}, {np.abs(np.mean(angs1j) - 104.5)},"
                        sk += f"<,angdiff_cutoff,and std {np.std(angs1j)}<"
                        sk += f"{angstd_cutoff} \n"
                        sk += f"ik {ii},{kk}, {np.abs(np.mean(angs1k) - 104.5)},"
                        sk += f"<,angdiff_cutoff,and std {np.std(angs1k)}<"
                        sk += f"{angstd_cutoff} \n"
                        sk += f"kj {kk},{jj}, {np.abs(np.mean(angskj) - 104.5)},"
                        sk += f"<,angdiff_cutoff,and std {np.std(angskj)}<"
                        sk += f"{angstd_cutoff} \n"
                        sk += f"jk {jj},{kk}, {np.abs(np.mean(angsjk) - 104.5)},"
                        sk += f"<,angdiff_cutoff,and std {np.std(angsjk)}<"
                        sk += f"{angstd_cutoff} \n"
                    # check if size of clusters is about equal ii==jj+kk
                    # with angle combination
                    if (
                        np.abs(N_elems - (N_elems_jj + N_elems_kk))
                        < (1 - pct_size_buffer)
                        * np.max([N_elems, N_elems_jj + N_elems_kk])
                        and (
                            np.abs(np.mean(angs1jk) - 104.5) < angdiff_cutoff
                            and np.std(angs1jk) < angstd_cutoff
                        )
                    ) or (
                        (
                            np.abs(np.mean(angs1j) - 104.5) < angdiff_cutoff
                            and np.std(angs1j) < angstd_cutoff
                        )
                        and (
                            np.abs(np.mean(angs1k) - 104.5) < angdiff_cutoff
                            and np.std(angs1k) < angstd_cutoff
                        )
                        and (
                            np.abs(np.mean(angsjk) - 104.5) < angdiff_cutoff
                            and np.std(angsjk) < angstd_cutoff
                        )
                        and (
                            np.abs(np.mean(angskj) - 104.5) < angdiff_cutoff
                            and np.std(angskj) < angstd_cutoff
                        )
                    ):
                        weakly.append([ii, jj])
                        weakly.append([ii, kk])
                        used.append(ii)
                        used.append(jj)
                        used.append(kk)
                        break
    # check if used ones account for pct_explained percentage of orientations
    total = np.count_nonzero(np.isin(labels, used))
    if verbose > 1:
        print("total length=", total, ">", 2 * neioc * pct_explained)
        for ws in weakly:
            print("counted combo", ws[0], ws[1])
    # or if angle beteween a larger set of clusters is water angle for all of
    # them - this means that this is circular triplet or multiplet: each cluster
    # (and -1) with a valid partner counts once
    if total <= 2 * neioc * pct_explained:
        credited = [
            ii
            for ii in lbls
            if __best_partner(
                orientations, labels, ii, lbls, angdiff_cutoff, angstd_cutoff
            )
            is not None
        ]
        total = np.count_nonzero(np.isin(labels, credited))
        if verbose > 2:
            print("total length=", total, ">", 2 * neioc * pct_explained)
    if total > 2 * neioc * pct_explained:
        # each cluster with its best partner, -1 is no hydrogen direction
        clusters = lbls[lbls != -1]
        molecules = __molecule_rows(orientations, angdiff_cutoff)
        pairs = []
        for ii in clusters:
            best = __best_partner(
                orientations,
                labels,
                ii,
                clusters,
                angdiff_cutoff,
                angstd_cutoff,
                molecules,
            )
            if best is not None and sorted([ii, best]) not in pairs:
                pairs.append(sorted([ii, best]))
        weakly = __distinct_waters(
            orientations, labels, pairs, molecules, angstd_cutoff
        )
        # several preferred orientations: a single one is not weakly conserved
        if len(weakly) < 2:
            weakly = []
        if verbose > 1:
            for ws in weakly:
                print("weakly combo", ws[0], ws[1])
        if verbose > 0 and weakly:
            print("weakly found")
        for ws in weakly:
            weakly_conserved.append(
                __return_normalized_orientation_pair(
                    orientations, labels, ws[0], ws[1], "WCW"
                )
            )

    # Debug
    if verbose > 0 or debugH > 0:
        ss = (
            f"weakly Conserved - OPTICS analysis;xi={xi}\n"
            f"Number of hydrogen clusters : {len(np.unique(labels))};\n"
            f"number of elements : {counts}; range needed for best cluster:"
            f"(depends on numbpct) {neioc * (2 - pct_size_buffer):.2f},"
            f"{neioc * lower_bound_pct_buffer:.2f}\n"
        )
    # Debug Printing
    if verbose == 2 or (verbose == 1 and len(weakly_conserved) > 0):
        print(ss + sk)
    # Debug plots
    __hydrogen_orient_plots(
        labels,
        orientations,
        cc,
        ss,
        (
            f"Reachability of optics plot\n"
            f"minsamples={int(neioc * min_samp_data_size_pct)}; xi={xi}"
        ),
        len(weakly_conserved) > 0,
        debugH,
        plotreach,
    )
    return weakly_conserved


def __hydrogen_orient_plots(
    labels, orientations, cc, ss, rtit, conserved, debugH, plotreach: bool
) -> None:
    """Collection of plots for hydrogen orientation.

    For debuging purposes. Not ment for direct usage.
    """
    if debugH == 2 or (debugH == 1 and conserved):
        # left half when the reachability plot takes the right half
        fig = __plot3Dorients(121 if plotreach else 111, labels, orientations, ss)
        if plotreach:
            __plotreachability(122, orientations, cc, fig=fig, tit=rtit, labels=labels)


def __plot3Dorients(subplot, labels: int, orientations: np.ndarray, tip: str) -> Figure:
    """Function for plotting 3D orientations.

    For debuging only.

    """
    if plt is None:
        msg = "install matplotlib"
        raise ImportError(msg)

    fig = plt.figure()
    if isinstance(labels, int):
        return fig
    ax = fig.add_subplot(subplot, projection="3d")
    ax.set_title(tip)
    for j in np.unique(labels):
        jaba = orientations[labels == j]
        ax.scatter(
            jaba[:, 0],
            jaba[:, 1],
            jaba[:, 2],
            label=f"{j} ({len(labels[labels == j])})",
        )
        if j > -1:
            ax.quiver(
                0,
                0,
                0,
                np.mean(jaba[:, 0]),
                np.mean(jaba[:, 1]),
                np.mean(jaba[:, 2]),
                color="gray",
                arrow_length_ratio=0.0,
                linewidths=5,
            )
    ax.scatter(0, 0, 0, c="crimson", s=1000)
    ax.legend()
    ax.grid(False)
    ax.axis("off")
    ax.set_aspect("equal")
    ax.autoscale(tight=True)
    ax.dist = 6
    return fig


def __plotreachability(
    subplot, orientations, cc, fig: Figure | None = None, tit=None, labels=None
) -> Figure:
    """Function for plotting reachability.

    Coloured by labels (OPTICS's own by default). For debuging purposes only.

    """
    if plt is None:
        msg = "install matplotlib"
        raise ImportError(msg)

    if fig is None:
        fig: Figure = plt.figure()
    if not isinstance(cc, OPTICS):
        return fig
    labels = cc.labels_ if labels is None else labels
    lblls = labels[cc.ordering_]
    reachability = cc.reachability_[cc.ordering_]
    ax2 = fig.add_subplot(subplot)
    fig.gca().set_prop_cycle(None)
    space = np.arange(len(orientations))
    ax2.plot(space, reachability)
    if tit is not None:
        ax2.set_title(tit)
    for clst in np.unique(lblls):
        if clst == -1:
            label = np.mean(np.ma.masked_invalid(cc.reachability_[labels == clst]))
            ax2.plot(
                space[lblls == clst],
                reachability[lblls == clst],
                label=f"{clst} ({len(space[lblls == clst])}), avg reach={label}",
                color="blue",
            )
        else:
            label = np.mean(np.ma.masked_invalid(cc.reachability_[labels == clst]))
            ax2.plot(
                space[lblls == clst],
                reachability[lblls == clst],
                label=f"{clst} ({len(space[lblls == clst])}), avg reach={label}",
            )
    ax2.legend()
    return fig


def __whole_xi_clusters(
    cc: OPTICS, orientations: np.ndarray, max_spread: float
) -> np.ndarray:
    """OPTICS xi labels, each cluster grown over the enclosing xi clusters.

    Xi labels only the innermost clusters, so which part of a dense cluster comes
    out as a cluster, which as further clusters and which as noise, depends on
    the order of the input. A cluster takes in the noise and the other clusters
    of an enclosing xi cluster as long as their orientations spread no more than
    max_spread degrees (rms angle to their mean direction) and no cluster in it
    is a peak apart from the others (another direction).

    Not ment for general usage.

    """
    labels = cc.labels_[cc.ordering_]
    ordered = orientations[cc.ordering_]
    # inner clusters come first in the hierarchy
    for start, end in cc.cluster_hierarchy_:
        inside = np.unique(labels[start : end + 1])
        clusters = inside[inside != -1]
        if len(inside) > 1:
            part, inner = ordered[start : end + 1], labels[start : end + 1]
            if __spread(part) <= max_spread and all(
                __one_peak(part[inner == k], part[(inner != k) & (inner != -1)])
                for k in clusters[1:]
            ):
                labels[start : end + 1] = clusters[0]
    whole = np.empty_like(labels)
    whole[cc.ordering_] = labels
    return whole


def __fit(model: Any, orientations: np.ndarray) -> Any:
    """The clustering model fitted to the orientations.

    Identical orientations make no warning (k means finds fewer distinct
    clusters, OPTICS divides zero reachabilities). Not ment for general usage.

    """
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(orientations)


def __spread(orientations: np.ndarray) -> float:
    """Rms angle (deg) of orientations to their mean direction.

    Not ment for general usage.

    """
    return np.sqrt(
        np.mean(__angles_to_mean_direction(orientations, orientations, True) ** 2)
    )


def __unit(vectors: np.ndarray) -> np.ndarray:
    """Vectors scaled to unit length, zero vectors stay zero.

    Not ment for general usage.

    """
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(float).tiny)


def __molecule_rows(orientations: np.ndarray, max_dev: float) -> tuple | None:
    """Rows of the first and of the second hydrogen of each molecule, or None.

    Rows k and k + n (H1s, then H2s) or rows 2k and 2k + 1, of those whose
    median angle between the two hydrogens is within max_dev of the water
    angle the one nearer it on average: in the other layout many pairs can be
    two molecules of one state, at the water angle. Not ment for general usage.

    """
    n = len(orientations) // 2
    best = None
    for first, second in (
        (np.arange(n), np.arange(n, 2 * n)),
        (np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)),
    ):
        cos = np.sum(__unit(orientations[first]) * __unit(orientations[second]), axis=1)
        dev = np.abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 104.5)
        if np.median(dev) < max_dev and (best is None or np.mean(dev) < best[0]):
            best = (np.mean(dev), first, second)
    return None if best is None else best[1:]


def __shared(labels: np.ndarray, molecules: tuple | None, i: int, j: int) -> int:
    """Molecules with one hydrogen in i and the other in j, 0 without molecules.

    i and j are a cluster or a list of clusters. Not ment for general usage.

    """
    if molecules is None:
        return 0
    first, second = labels[molecules[0]], labels[molecules[1]]
    return np.count_nonzero(
        (np.isin(first, i) & np.isin(second, j))
        | (np.isin(first, j) & np.isin(second, i))
    )


def __best_partner(
    orientations: np.ndarray,
    labels: np.ndarray,
    ii: int,
    candidates: np.ndarray,
    angdiff_cutoff: float,
    angstd_cutoff: float,
    molecules: tuple | None = None,
) -> int | None:
    """Candidate cluster at the water angle from cluster ii, both ways, closest to it.

    With molecules (rows of their first and second hydrogens), the one holding
    the other hydrogen of most molecules of ii first. None if there is none.
    Not ment for general usage.

    """
    best, best_key = None, (0, np.inf)
    for jj in candidates[candidates != ii]:
        angsij = __angles_to_mean_direction(
            orientations[labels == jj], orientations[labels == ii], True
        )
        angsji = __angles_to_mean_direction(
            orientations[labels == ii], orientations[labels == jj], True
        )
        diff = np.abs(np.mean(angsij) - 104.5) + np.abs(np.mean(angsji) - 104.5)
        key = (-__shared(labels, molecules, ii, jj), diff)
        if (
            np.abs(np.mean(angsij) - 104.5) < angdiff_cutoff
            and np.std(angsij) < angstd_cutoff
            and np.abs(np.mean(angsji) - 104.5) < angdiff_cutoff
            and np.std(angsji) < angstd_cutoff
            and key < best_key
        ):
            best, best_key = jj, key
    return best


def __distinct_waters(
    orientations: np.ndarray,
    labels: np.ndarray,
    pairs: list,
    molecules: tuple | None,
    max_angle: float,
) -> list:
    """Waters of pairs of clusters, the waters of one state merged into one.

    Two waters whose directions are within max_angle of each other (either
    way round) are one state when, for each hydrogen, there is no dip between
    their orientations (see :py:func:`__no_dip`) and they are together one
    direction (within half the water angle, rms, of their mean direction).
    The closest two such waters are merged first, then again among what is
    left, until no two are one state. Each water is the clusters of its two
    hydrogens, reported at the mean of all their orientations; the one more
    molecules have comes first (without molecules, the one whose smaller set
    of clusters is bigger). Not ment for general usage.

    """

    def members(k):
        return orientations[np.isin(labels, k)]

    waters = [([i], [j]) for i, j in pairs]
    while True:
        merge = []
        for a in range(len(waters)):
            for b in range(a + 1, len(waters)):
                for other in (waters[b], waters[b][::-1]):
                    sides = [
                        (members(p), members(q))
                        for p, q in zip(waters[a], other, strict=True)
                    ]
                    apart = max(
                        __angles_to_mean_direction(x.mean(0), y, True) for x, y in sides
                    )
                    if (
                        apart <= max_angle
                        and all(__no_dip(x, y) for x, y in sides)
                        and all(__spread(np.vstack(side)) < 104.5 / 2 for side in sides)
                    ):
                        merge.append((apart, a, b, other))
        if not merge:
            break
        _, a, b, other = min(merge, key=lambda m: m[0])
        waters[a] = tuple(
            p + [k for k in q if k not in p]
            for p, q in zip(waters[a], other, strict=True)
        )
        del waters[b]

    def support(water):
        sizes = [np.count_nonzero(np.isin(labels, k)) for k in water]
        return (-__shared(labels, molecules, *water), -min(sizes), -sum(sizes))

    return sorted(waters, key=support)


def __azimuths(
    orientations: np.ndarray, direction: np.ndarray, axis: np.ndarray
) -> np.ndarray:
    """Azimuths (deg) of orientations around axis, direction at zero.

    Not ment for general usage.

    """
    orientations, direction = __unit(orientations), __unit(direction)
    x = direction - (direction @ axis) * axis
    return np.degrees(np.arctan2(orientations @ np.cross(axis, x), orientations @ x))


def __is_peak(
    others: np.ndarray, direction: np.ndarray, axis: np.ndarray, width: float
) -> bool:
    """Whether the orientations around direction stand out on the cone of axis.

    Around axis, more of the orientations lie within width degrees (of
    azimuth) of direction than in the next twice width on either side, by
    more than 2.5 standard errors of a count (two, as for a dip, would let a
    chance lump of 5 of 30 molecules with empty sides count: the several
    waters of a site are all tried). A tight peak with nothing beside it
    needs 7 orientations. Not ment for general usage.

    """
    azimuth = __azimuths(others, direction, axis)
    near = np.count_nonzero(np.abs(azimuth) < width)
    beside = max(
        np.count_nonzero((s * azimuth >= width) & (s * azimuth < 3 * width))
        for s in (1, -1)
    )
    return near - beside > 2.5 * np.sqrt(near + beside)


def __one_peak(x: np.ndarray, y: np.ndarray) -> bool:
    """Whether the orientations x and y form one peak rather than two.

    Neither may have a dip inside (see :py:func:`__lumps`), and there is no
    dip between them (see :py:func:`__no_dip`). Not ment for general usage.

    """
    return __no_dip(x, y) and len(__lumps(x)) == 1 and len(__lumps(y)) == 1


def __no_dip(x: np.ndarray, y: np.ndarray) -> bool:
    """Whether there is no dip between the orientations x and y.

    Along the line through their mean directions, two peaks have a lower
    density at the midpoint than at either mean, by more than two standard
    errors of a count (the density is a count of orientations near a point:
    a gaussian kernel, bandwidth by Silverman's rule of thumb from the spread
    of x and of y about their own means), so that a gap between two lumps of a
    few orientations is no dip. Mean directions less than 5 degrees apart are
    one peak whatever the shape. Not ment for general usage.

    """
    x, y = __unit(x), __unit(y)
    mx, my = x.mean(0), y.mean(0)
    if __angles_to_mean_direction(mx, y, True) < 5:
        return True
    axis = my - mx
    t = (np.vstack([x, y]) - mx) @ axis / (axis @ axis)
    # x is at 0 along the line, y at 1
    spread = np.sqrt(np.mean((t - np.repeat([0.0, 1.0], [len(x), len(y)])) ** 2))
    # x and y each all one direction, up to rounding: the counts alone decide
    h = max(1.06 * spread * len(t) ** -0.2, 1e-9)
    mid, *ends = (np.sum(np.exp(-0.5 * ((t - c) / h) ** 2)) for c in (0.5, 0, 1))
    return min(ends) - mid <= 2 * np.sqrt(min(ends) + mid)


def __lumps(orientations: np.ndarray) -> list:
    """The orientations split into lumps with no dip inside: index arrays.

    The orientations are cut in two where a one dimensional k means along
    their main axis cuts them; the two parts are split again in the same way,
    until the two parts of a cut have no dip between them (see
    :py:func:`__no_dip`) and neither has a dip inside; neighbouring parts
    along the axis with no dip between them are one lump. Not ment for general
    usage.

    """
    x = __unit(orientations)

    def split(i):
        if len(i) < 2:
            return [i]
        centred = x[i] - x[i].mean(0)
        axis = np.linalg.svd(centred, full_matrices=False)[2][0]
        t = centred @ axis
        order = i[np.argsort(t)]
        t = np.sort(t)
        # cut with the least sum of squares about the two part means
        k = np.arange(1, len(t))
        s, s2 = np.cumsum(t)[:-1], np.cumsum(t**2)[:-1]
        ss = s2 - s**2 / k + (t @ t - s2) - (t.sum() - s) ** 2 / (len(t) - k)
        a, b = order[: np.argmin(ss) + 1], order[np.argmin(ss) + 1 :]
        if __angles_to_mean_direction(x[a].mean(0), x[b], True) < 5:
            return [i]
        parts = split(a) + split(b)
        if len(parts) == 2:
            return [i] if __no_dip(x[a], x[b]) else parts
        # a dip deeper inside: the lumps are the runs of neighbouring parts
        # with no dip between them
        parts.sort(key=lambda p: x[p].mean(0) @ axis)
        runs = [[parts[0]]]
        for p, q in pairwise(parts):
            if __no_dip(x[p], x[q]):
                runs[-1].append(q)
            else:
                runs.append([q])
        return [np.concatenate(r) for r in runs]

    return split(np.arange(len(x)))


def __angles_to_mean_direction(
    orientations: np.ndarray, reference: np.ndarray, normalise: bool = False
) -> np.ndarray:
    """Arccos in degrees of orientations dotted with the mean of reference.

    With normalise, the angles between the orientations and the mean direction
    (90 for a zero mean or a zero orientation).
    Not ment for general usage.

    """
    mean = np.mean(reference, axis=0)
    # FCW and HCW: mean deliberately not normalised, their angle std cutoffs are
    # calibrated on this; WCW's cutoff is calibrated on true angles
    if normalise:
        orientations, mean = __unit(orientations), __unit(mean)
    cos = np.dot(orientations, mean)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def __return_normalized_orientation_pair(
    orientations: np.ndarray,
    labels: np.ndarray,
    i: int,
    j: int,
    typel: str,
) -> list[np.ndarray | str]:
    """Helper function for normalizing orientations.

    Not ment for general usage.

    """
    v1 = np.mean(orientations[np.isin(labels, i)], axis=0)
    v2 = np.mean(orientations[np.isin(labels, j)], axis=0)
    return [
        v1 / np.linalg.norm(v1) * np.linalg.norm(orientations[0]),
        v2 / np.linalg.norm(v2) * np.linalg.norm(orientations[0]),
        typel,
    ]
