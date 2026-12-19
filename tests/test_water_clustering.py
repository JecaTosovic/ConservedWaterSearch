import builtins
import copy
import errno
import functools
import inspect
import itertools
import os
import re
import shutil
import tempfile
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from sklearn.cluster import HDBSCAN, cluster_optics_xi

from ConservedWaterSearch import water_clustering
from ConservedWaterSearch.hydrogen_orientation import hydrogen_orientation_analysis
from ConservedWaterSearch.utils import (
    get_orientations_from_positions,
    read_results,
)
from ConservedWaterSearch.water_clustering import WaterClustering
from tests.synthetic_cluster_data import (
    DATASET_CONFIGS,
    N_SNAPSHOTS,
    N_WATERS,
    SCATTERED_CONFIG,
    WATER_ANGLE_DEG,
    expected_for,
    generate_dataset,
)


def test_save_results(water_clustering_setup):
    wc, onlyO = water_clustering_setup
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        wc.save_results(f.name)
        a, b, c, d = read_results(f.name)

        # Assertions for both scenarios
        for i, j in zip(a, wc.water_type, strict=True):
            assert i == j
        for i, j in zip(b, wc.waterO, strict=True):
            npt.assert_allclose(i, j)

        if not onlyO:
            # Additional assertions for hydrogen presence
            for i, j in zip(c, wc.waterH1, strict=True):
                npt.assert_allclose(i, j)
            for i, j in zip(d, wc.waterH2, strict=True):
                npt.assert_allclose(i, j)


def test_delete_data_not_restart(
    tmp_path, monkeypatch, water_clustering_setup_for_deletion
):
    _, _, Odata, H1, H2 = water_clustering_setup_for_deletion
    monkeypatch.chdir(tmp_path)
    wc = WaterClustering(10)
    Onew, H1new, H2new = wc._delete_data([1, 2], Odata, H1, H2)
    npt.assert_array_equal(Onew, Odata[:1])
    npt.assert_array_equal(H1new, H1[:1])
    npt.assert_array_equal(H2new, H2[:1])
    # without a restart data file the remaining data is not written anywhere
    wc._save_intermediate_data(Onew, H1new, H2new, (0, 0))
    assert os.listdir(tmp_path) == []


def test_delete_data_onlyO(water_clustering_setup_for_deletion):
    wc, dat_name, Odata, _, _ = water_clustering_setup_for_deletion
    original = Odata.copy()
    Onew, H1new, H2new = wc._delete_data([0, 2], Odata=Odata)
    npt.assert_array_equal(Onew, Odata[1:2])
    assert H1new is None
    assert H2new is None
    npt.assert_array_equal(Odata, original)
    # deleting writes nothing; the checkpoint then saves the oxygens left
    assert not os.path.exists(dat_name)
    wc._save_intermediate_data(Onew, H1new, H2new, (0, 0))
    npt.assert_array_equal(np.loadtxt(dat_name, ndmin=2), Odata[1:2])


def test_delete_data_all_waters(water_clustering_setup_for_deletion):
    wc, dat_name, Odata, H1, H2 = water_clustering_setup_for_deletion
    Onew, H1new, H2new = wc._delete_data([1, 2], Odata, H1, H2)
    npt.assert_array_equal(Onew, Odata[:1])
    npt.assert_array_equal(H1new, H1[:1])
    npt.assert_array_equal(H2new, H2[:1])
    assert not os.path.exists(dat_name)
    wc._save_intermediate_data(Onew, H1new, H2new, (0, 0))
    # one row: oxygen, then both hydrogen orientations
    npt.assert_array_equal(np.loadtxt(dat_name, ndmin=2), np.c_[Odata, H1, H2][:1])


def test_save_clustering_options():
    ca = "OPTICS"
    whichH = ["onlyO"]
    wc = WaterClustering(
        10,
        clustering_algorithm=ca,
        water_types_to_find=whichH,
        restart_after_found=True,
        # not the default, so the line must really say False
        normalize_orientations=False,
    )
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        wc._save_clustering_options(fname=f.name)
        with open(f.name) as f2:
            lines = f2.readlines()
            assert int(lines[0]) == wc.nsnaps
            assert lines[1].strip() == wc.clustering_algorithm
            assert lines[2].strip() == " ".join(wc.water_types_to_find)
            assert (lines[3].strip() == "True") == wc.restart_after_find
            assert np.allclose([float(x) for x in lines[4].split()], wc.min_samples)
            assert np.allclose([float(x) for x in lines[5].split()], wc.xis)
            assert float(lines[6]) == wc.numbpct_oxygen
            assert lines[7].strip() == str(wc.normalize_orientations) == "False"
            assert float(lines[8]) == wc.numbpct_hyd_orient_analysis
            assert float(lines[9]) == wc.kmeans_ang_cutoff
            assert float(lines[10]) == wc.kmeans_inertia_cutoff
            assert float(lines[11]) == wc.conserved_angdiff_cutoff
            assert float(lines[12]) == wc.conserved_angstd_cutoff
            assert float(lines[13]) == wc.other_waters_hyd_minsamp_pct
            assert float(lines[14]) == wc.noncon_angdiff_cutoff
            assert float(lines[15]) == wc.halfcon_angstd_cutoff
            assert float(lines[16]) == wc.weakly_angstd_cutoff
            assert float(lines[17]) == wc.weakly_explained
            assert np.allclose([float(x) for x in lines[18].split()], wc.xiFCW)
            assert np.allclose([float(x) for x in lines[19].split()], wc.xiHCW)
            assert np.allclose([float(x) for x in lines[20].split()], wc.xiWCW)
            assert int(lines[21]) == wc.njobs
            assert int(lines[22].strip()) == wc.verbose
            assert int(lines[23].strip()) == wc.debugO
            assert int(lines[24].strip()) == wc.debugH
            assert (lines[25].strip() == "True") == wc.plotreach
            assert (lines[26].strip() == "True") == wc.plotend


def test_create_from_file():
    ca = "OPTICS"
    whichH = "onlyO"
    wc = WaterClustering(10, clustering_algorithm=ca, water_types_to_find=whichH)
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        wc._save_clustering_options(f.name)
        newWC = WaterClustering.create_from_file(f.name)
        d1 = wc.__dict__
        d2 = newWC.__dict__
        # options read from a file count as given, so only _given differs
        for i in d1.keys() - {"_given"}:
            assert d1[i] == d2[i]


def test_read_and_set_water_clust_options_file_not_found():
    wc = WaterClustering(9)
    with tempfile.TemporaryDirectory() as tmpdir:
        missing = os.path.join(tmpdir, "nonexistent.dat")
        with pytest.raises(FileNotFoundError, match="output file not found"):
            wc.read_and_set_water_clust_options(missing)


def test_restart_cluster_onlyO(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    # two sites left to cluster, 30 snapshots each, rows by snapshot
    sites = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    rng = np.random.default_rng(0)
    Odata = (sites + rng.normal(scale=0.3, size=(30, 2, 3))).reshape(-1, 3)
    np.savetxt(dat, Odata)
    # two waters found before the restart
    wc = WaterClustering(30, water_types_to_find=["onlyO"])
    wc._waterO = [np.zeros(3), np.array([0.0, 0.0, 10.0])]
    wc._water_type = ["O_clust", "O_clust"]
    wc.save_results(out)
    wc.restart_cluster(out, dat)
    assert wc.water_type == ["O_clust"] * 4
    assert wc.waterH1 == wc.waterH2 == []
    npt.assert_array_equal(wc.waterO[:2], [np.zeros(3), [0.0, 0.0, 10.0]])
    # each site found with all of its oxygens
    npt.assert_allclose(
        sorted(wc.waterO[2:], key=lambda o: o[1]),
        [Odata[0::2].mean(axis=0), Odata[1::2].mean(axis=0)],
    )


def test_restart_cluster_water_types(tmp_path):
    res, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(
        10,
        clustering_algorithm="OPTICS",
        water_types_to_find=["FCW", "HCW", "WCW"],
        min_samples=[8, 5],
        xis=[0.2],
        numbpct_oxygen=0.7,
    )
    wc._waterO = [np.asarray([0.0, 0.0, 0.0]), np.asarray([0.0, 2.0, 0.0])]
    wc._waterH1 = [np.asarray([1.0, 0.0, 0.0]), np.asarray([0.0, 0.8, 0.5])]
    wc._waterH2 = [np.asarray([2.5, 2.0, 2.8]), np.asarray([0.0, 3.0, 0.0])]
    wc._water_type = ["FCW", "HCW"]
    wc.save_results(res)
    # fewer rows than nsnaps: nothing is left to cluster
    data = np.asarray(
        [
            [0.1, 0.1, 0.1, 1, 1, 0, -1, 1, 0],
            [1.5, 1.6, 1.7, 2.5, 2.5, 0, 0, 2.5, 2.5],
            [1.9, 5.8, 5.6, 1, 5, 5, 1, 5, 6.5],
        ]
    )
    np.savetxt(dat, data)
    newWC = WaterClustering(
        5, clustering_algorithm="HDBSCAN", water_types_to_find="WCW"
    )
    newWC.restart_cluster(res, dat)
    # the options are read back from the results file
    assert newWC.nsnaps == 10
    assert newWC.clustering_algorithm == "OPTICS"
    assert newWC.water_types_to_find == ("FCW", "HCW", "WCW")
    assert newWC.min_samples == [8, 5]
    assert newWC.xis == (0.2,)
    assert newWC.numbpct_oxygen == 0.7
    # so are the waters, and none is added
    assert newWC.water_type == ["FCW", "HCW"]
    for attr in ("waterO", "waterH1", "waterH2"):
        npt.assert_allclose(getattr(newWC, attr), getattr(wc, attr))


def test_restart_cluster_and_create_class_from_file(
    tmp_path, monkeypatch, water_clustering_data
):
    Opos, Hpos, centers = water_clustering_data
    Odata, H1, H2 = get_orientations_from_positions(Opos, Hpos)
    reference = WaterClustering(12)
    reference.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="OPTICS")
    assert reference.water_type == ["FCW", "FCW"]
    npt.assert_allclose(sorted(reference.waterO, key=lambda o: o[0]), centers, atol=0.1)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(12, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(
        monkeypatch,
        wc.multi_stage_reclustering,
        Odata,
        H1,
        H2,
        clustering_algorithm="OPTICS",
    )
    saved_types, saved_O, _, _ = read_results(out)
    assert saved_types == ["FCW"]
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    # the options of the interrupted run are read back
    assert restarted.nsnaps == 12
    assert restarted.clustering_algorithm == "OPTICS"
    assert restarted.restart_after_find
    assert restarted.min_samples == reference.min_samples
    assert restarted.xis == tuple(reference.xis)
    # the water read back is kept and the restart finds the other one
    npt.assert_array_equal(restarted.waterO[0], saved_O[0])
    assert restarted.water_type == reference.water_type
    for attr in ("waterO", "waterH1", "waterH2"):
        npt.assert_allclose(getattr(restarted, attr), getattr(reference, attr))


def _load_cluster_dataset(dataset_name):
    return _orientations(generate_dataset(**DATASET_CONFIGS[dataset_name])[0])


def _orientations(data):
    """Oxygens and both hydrogen orientations of generated rows."""
    Opos = data[:, :3]
    H1pos = data[:, 3:6]
    H2pos = data[:, 6:9]
    coordsH = np.empty((len(Opos) * 2, 3))
    coordsH[0::2] = H1pos
    coordsH[1::2] = H2pos
    return get_orientations_from_positions(Opos, coordsH)


def _match_results_to_centers(wc, centers, tol=0.25):
    mapping = {i: [] for i in range(len(centers))}
    for idx, Opos in enumerate(wc.waterO):
        dists = np.linalg.norm(centers - Opos, axis=1)
        best = int(np.argmin(dists))
        assert dists[best] < tol
        mapping[best].append(idx)
    return mapping


def _angle_deg(vec1, vec2):
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = vec2 / np.linalg.norm(vec2)
    dot = float(np.dot(vec1, vec2))
    dot = max(-1.0, min(1.0, dot))
    return float(np.rad2deg(np.arccos(dot)))


def _state_of(h1, h2, states, tol_deg=10.0):
    """Index of the one built (H1, H2) state a water's hydrogens are, either way."""
    found = [
        k
        for k, (a, b) in enumerate(states)
        if max(_angle_deg(h1, a), _angle_deg(h2, b)) < tol_deg
        or max(_angle_deg(h1, b), _angle_deg(h2, a)) < tol_deg
    ]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("dataset_name", sorted(DATASET_CONFIGS.keys()))
def test_onlyO_mode_clustering(dataset_name):
    Odata, _, _ = _load_cluster_dataset(dataset_name)
    wc = WaterClustering(30, water_types_to_find=["onlyO"])
    wc.single_clustering(
        Odata, None, None, whichH=["onlyO"], clustering_algorithm="OPTICS"
    )
    assert len(wc.waterO) == 6
    assert all(wt == "O_clust" for wt in wc.water_type)


@pytest.mark.parametrize("dataset_name", sorted(DATASET_CONFIGS.keys()))
@pytest.mark.parametrize(
    ("clustering_func", "algorithm"),
    [
        ("single_clustering", "OPTICS"),
        ("single_clustering", "HDBSCAN"),
        ("multi_stage_reclustering", "OPTICS"),
        ("multi_stage_reclustering", "HDBSCAN"),
        ("quick_multi_stage_reclustering", "OPTICS"),
        ("quick_multi_stage_reclustering", "HDBSCAN"),
        ("single_clustering", "HDBSCAN_GPU"),
        ("multi_stage_reclustering", "HDBSCAN_GPU"),
        ("quick_multi_stage_reclustering", "HDBSCAN_GPU"),
    ],
)
def test_clustering_all_water_types(request, dataset_name, clustering_func, algorithm):
    if algorithm == "HDBSCAN_GPU":
        _require_gpu()
        if (clustering_func, dataset_name) == ("multi_stage_reclustering", "set2"):
            # cuML numbers clusters differently, so waters are removed in another
            # order
            request.applymarker(
                pytest.mark.xfail(reason="MSRC depends on cluster order")
            )
    Odata, H1, H2 = _load_cluster_dataset(dataset_name)
    wc = WaterClustering(30)
    func = getattr(wc, clustering_func)
    func(Odata, H1, H2, clustering_algorithm=algorithm)
    _assert_built_result(wc, expected_for(dataset_name))


def _assert_built_result(wc, expected):
    """Every site gives one water of its built type per built state."""
    mapping = _match_results_to_centers(wc, expected["centers"])
    for water_idx, result_indices in mapping.items():
        # one water of the built type for each state the site was built with
        states = expected["pairs"][water_idx]
        expected_type = expected["types"][water_idx]
        assert [wc.water_type[i] for i in result_indices] == [expected_type] * len(
            states
        )
        found = [
            _state_of(
                wc.waterH1[i] - wc.waterO[i], wc.waterH2[i] - wc.waterO[i], states
            )
            for i in result_indices
        ]
        assert sorted(found) == list(range(len(states)))


@pytest.mark.parametrize(
    ("method", "algorithm"),
    [
        ("multi_stage_reclustering", "HDBSCAN"),
        ("single_clustering", "HDBSCAN"),
        ("single_clustering", "OPTICS"),
    ],
)
def test_scattered_sites_give_the_built_result(method, algorithm):
    # random scatter, which 30 snapshots cannot take, at 500 snapshots
    data, expected = generate_dataset(**SCATTERED_CONFIG)
    wc = WaterClustering(SCATTERED_CONFIG["n_snapshots"])
    getattr(wc, method)(*_orientations(data), clustering_algorithm=algorithm)
    _assert_built_result(wc, expected)


@pytest.mark.parametrize("seed", [0, 2, 3])
def test_hdbscan_msrc_finds_the_last_site_whole(seed):
    # with these seeds the plain fit took the last site left with 25 of its 30
    # oxygens, and the analysis of those split a WCW state into more waters
    data, expected = generate_dataset(seed, DATASET_CONFIGS["set1"]["sites"])
    wc = WaterClustering(30)
    wc.multi_stage_reclustering(*_orientations(data), clustering_algorithm="HDBSCAN")
    _assert_built_result(wc, expected)


@pytest.mark.parametrize("dataset_name", sorted(DATASET_CONFIGS.keys()))
def test_sites_are_built_as_described(dataset_name):
    config = DATASET_CONFIGS[dataset_name]
    data, expected = generate_dataset(**config)
    assert expected["types"] == ["FCW", "HCW", "HCW", "WCW", "WCW", "WCW"]
    for idx, states in enumerate(expected["pairs"]):
        assert len(states) == config["sites"][idx][1]
        # rows by snapshot; snapshot s takes state s % len(states)
        water = data[idx::N_WATERS]
        assert len(water) == N_SNAPSHOTS
        npt.assert_allclose(
            water[:, :3].mean(axis=0), expected["centers"][idx], atol=0.1
        )
        for snap, row in enumerate(water):
            h1, h2 = states[snap % len(states)]
            assert _angle_deg(h1, h2) == pytest.approx(WATER_ANGLE_DEG)
            # each hydrogen about 3 degrees from its state's direction
            assert _angle_deg(row[3:6] - row[:3], h1) < 3.5
            assert _angle_deg(row[6:9] - row[:3], h2) < 3.5
        if expected["types"][idx] == "HCW":
            # the first hydrogen is shared, the second takes 2 or 3 states evenly
            # spaced around it, 180 or 120 deg apart, so 151 or 114 deg from
            # each other
            assert len(states) in (2, 3)
            assert all(np.array_equal(h1, states[0][0]) for h1, _ in states)
            for (_, a), (_, b) in itertools.combinations(states, 2):
                assert _angle_deg(a, b) == pytest.approx(
                    {2: 151.0, 3: 114.0}[len(states)], abs=0.1
                )
        elif expected["types"][idx] == "WCW":
            # no direction shared between the two states, and none of the other
            # state's at a water angle
            assert len(states) == 2
            for a in states[0]:
                for b in states[1]:
                    assert abs(_angle_deg(a, b) - WATER_ANGLE_DEG) > 25
        else:
            assert len(states) == 1


def _require_gpu():
    cp = pytest.importorskip("cupy")
    pytest.importorskip("cuml")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")


@pytest.mark.parametrize("dataset_name", sorted(DATASET_CONFIGS.keys()))
def test_hdbscan_gpu_matches_cpu(dataset_name):
    _require_gpu()
    Odata, H1, H2 = _load_cluster_dataset(dataset_name)
    found = []
    for algorithm in ("HDBSCAN", "HDBSCAN_GPU"):
        wc = WaterClustering(30)
        wc.single_clustering(Odata, H1, H2, clustering_algorithm=algorithm, minsamp=30)
        found.append(sorted(wc.water_type))
    assert found[0] == found[1]


def test_hdbscan_gpu_without_cuml(monkeypatch):
    monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", None)
    # run() is the path a restart from saved options takes
    wc = WaterClustering(10, clustering_algorithm="HDBSCAN_GPU")
    Odata = np.zeros((10, 3))
    with pytest.raises(ImportError, match="cuML"):
        wc.run(Odata, Odata, Odata)


def test_hdbscan_gpu_min_samples_limit(monkeypatch):
    monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", object)
    wc = WaterClustering(2000, clustering_algorithm="HDBSCAN_GPU")
    Odata = np.zeros((10, 3))
    with pytest.raises(ValueError, match="1024"):
        wc.multi_stage_reclustering(
            Odata, Odata, Odata, clustering_algorithm="HDBSCAN_GPU"
        )


def test_hdbscan_gpu_restart_with_nothing_left(tmp_path, monkeypatch):
    monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", object)
    out, dat = _checkpointed_files(tmp_path)
    saved = WaterClustering(1, clustering_algorithm="HDBSCAN_GPU")
    saved._water_type, saved._waterO = ["FCW"], [np.zeros(3)]
    saved._waterH1, saved._waterH2 = [np.ones(3)], [-np.ones(3)]
    saved.save_results(out)
    # the last water found consumed all data, and nsnaps=1 saved no grid
    np.savetxt(dat, np.ones((0, 9)))
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    assert wc.clustering_algorithm == "HDBSCAN_GPU"
    assert wc.min_samples == []
    assert wc.water_type == ["FCW"]


class _SimulatedCrashError(Exception):
    pass


_save_intermediate_data = WaterClustering._save_intermediate_data


def _crash(self, *args):
    raise _SimulatedCrashError


def _run_until_first_checkpoint(monkeypatch, run, *args, **kwargs):
    """Call ``run``, simulating a crash right after its first water's checkpoint."""
    checkpoints = []

    def crash_after_first_water(self, *rows):
        _save_intermediate_data(self, *rows)
        checkpoints.append(rows)
        # the first is the one a scan starts with
        if len(checkpoints) == 2:
            raise _SimulatedCrashError

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", crash_after_first_water)
        with pytest.raises(_SimulatedCrashError):
            run(*args, **kwargs)


def _checkpointed_files(tmp_path):
    return str(tmp_path / "results.dat"), str(tmp_path / "data.dat")


def test_restart_keeps_all_waters_in_output_file(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(
        monkeypatch,
        wc.multi_stage_reclustering,
        Odata,
        H1,
        H2,
        clustering_algorithm="HDBSCAN",
    )
    n_saved = len(read_results(out)[0])
    # the restart checkpoints to the files it resumed from, then crashes again
    _run_until_first_checkpoint(
        monkeypatch, WaterClustering.create_from_files_and_restart, out, dat
    )
    assert len(read_results(out)[0]) > n_saved
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    types, waterO, waterH1, waterH2 = read_results(out)
    assert types == wc.water_type == reference.water_type
    npt.assert_allclose(waterO, reference.waterO)
    npt.assert_allclose(waterH1, reference.waterH1)
    npt.assert_allclose(waterH2, reference.waterH2)


def test_checkpoint_after_each_water(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    checkpoints = []

    def checkpoint(self, *data):
        _save_intermediate_data(self, *data)
        # what a run interrupted right now would leave behind
        checkpoints.append((read_results(out), np.loadtxt(dat, ndmin=2)))

    monkeypatch.setattr(WaterClustering, "_save_intermediate_data", checkpoint)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert len(checkpoints) >= 8
    # a scan starts with a checkpoint of every row and no water, and ends with
    # one as the last water's
    (types, *_), data = checkpoints[0]
    left = Counter(map(tuple, np.c_[Odata, H1, H2]))
    assert types == []
    assert Counter(map(tuple, data)) == left
    for got, expected in zip(checkpoints[-1][0], checkpoints[-2][0], strict=True):
        npt.assert_array_equal(got, expected)
    npt.assert_array_equal(checkpoints[-1][1], checkpoints[-2][1])
    n_saved = 0
    for (types, waterO, waterH1, waterH2), data in checkpoints[1:-1]:
        # the results file holds every water found so far, one site more each time
        assert len(types) > n_saved
        n_saved = len(types)
        assert types == wc.water_type[:n_saved]
        npt.assert_allclose(waterO, wc.waterO[:n_saved])
        npt.assert_allclose(waterH1, wc.waterH1[:n_saved])
        npt.assert_allclose(waterH2, wc.waterH2[:n_saved])
        # the data file holds the rows left, without those of the site just found
        now_left = Counter(map(tuple, data))
        assert now_left < left
        removed = np.array(list((left - now_left).elements()))
        npt.assert_allclose(removed[:, :3].mean(axis=0), waterO[-1], atol=1e-12)
        left = now_left
    assert n_saved == len(wc.water_type)


def test_onlyO_with_hydrogens_and_restart_data_file(tmp_path):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30, restart_data_file=str(tmp_path / "data.dat"))
    wc.single_clustering(Odata, H1, H2, clustering_algorithm="OPTICS", whichH=["onlyO"])
    assert wc.water_type == ["O_clust"] * 6


def test_restart_onlyO_run(tmp_path, monkeypatch):
    Odata, _, _ = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(
        monkeypatch,
        wc.multi_stage_reclustering,
        Odata,
        None,
        None,
        clustering_algorithm="HDBSCAN",
        whichH=["onlyO"],
    )
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    assert wc.waterH1 == wc.waterH2 == []
    assert [w["type"] for w in wc.water_clusters] == ["O_clust"] * 6
    final = str(tmp_path / "final.dat")
    wc.save_results(final)
    assert read_results(final)[0] == ["O_clust"] * 6


def test_new_run_discards_previous_results():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30)
    wc.single_clustering(Odata, H1, H2, clustering_algorithm="OPTICS")
    first_types = list(wc.water_type)
    wc.single_clustering(Odata, H1, H2, clustering_algorithm="OPTICS")
    assert wc.water_type == first_types
    assert len(wc.waterO) == len(wc.waterH1) == len(wc.waterH2) == len(first_types)


def test_restart_cluster_keeps_loaded_waters(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(
        monkeypatch,
        wc.multi_stage_reclustering,
        Odata,
        H1,
        H2,
        clustering_algorithm="HDBSCAN",
    )
    loaded_types, loaded_O, _, _ = read_results(out)
    wc = WaterClustering(30)
    wc.restart_cluster(out, dat)
    assert len(wc.water_type) > len(loaded_types)
    assert wc.water_type[: len(loaded_types)] == loaded_types
    npt.assert_allclose(wc.waterO[: len(loaded_O)], loaded_O)


def _write_one_water_results(path, onlyO):
    wc = WaterClustering(10, water_types_to_find=["onlyO"] if onlyO else ["FCW"])
    wc._water_type = ["O_clust" if onlyO else "FCW"]
    wc._waterO = [np.zeros(3)]
    if not onlyO:
        wc._waterH1, wc._waterH2 = [np.ones(3)], [-np.ones(3)]
    wc.save_results(path)
    return wc


@pytest.mark.parametrize("onlyO", [False, True])
@pytest.mark.parametrize("n_rows", [0, 1])
def test_restart_cluster_with_empty_or_one_row_data(tmp_path, n_rows, onlyO):
    out, dat = _checkpointed_files(tmp_path)
    other_out = str(tmp_path / "other.dat")
    wc = _write_one_water_results(out, onlyO)
    # an empty file is what remains when the last water consumed all data
    np.savetxt(dat, np.ones((n_rows, 3 if onlyO else 9)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restarted = WaterClustering.create_from_files_and_restart(out, dat)
        # a different output file also gets all waters
        WaterClustering(10, output_file=other_out).restart_cluster(out, dat)
    assert restarted.water_type == wc.water_type
    npt.assert_allclose(restarted.waterO, wc.waterO)
    for path in (out, other_out):
        types, waterO, waterH1, waterH2 = read_results(path)
        assert types == wc.water_type
        npt.assert_allclose(waterO, wc.waterO)
        if not onlyO:
            npt.assert_allclose(waterH1, wc.waterH1)
            npt.assert_allclose(waterH2, wc.waterH2)


def test_failed_results_rewrite_keeps_old_file(tmp_path, monkeypatch):
    out, dat = _checkpointed_files(tmp_path)
    _write_one_water_results(out, onlyO=False)
    np.savetxt(dat, np.ones((1, 9)))
    with open(out) as f:
        before = f.read()

    def disk_full(*args):
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(
        "ConservedWaterSearch.water_clustering._append_new_result", disk_full
    )
    with pytest.raises(OSError, match="disk full"):
        WaterClustering.create_from_files_and_restart(out, dat)
    with open(out) as f:
        assert f.read() == before
    assert sorted(os.listdir(tmp_path)) == ["data.dat", "results.dat"]


def test_save_results_writes_through_symlink(tmp_path):
    target = tmp_path / "scratch" / "results.dat"
    target.parent.mkdir()
    target.write_text("old\n")
    link = tmp_path / "results.dat"
    try:
        # relative, so it resolves against the link's directory, not the cwd
        link.symlink_to("scratch/results.dat")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported")
    wc = _write_one_water_results(str(link), onlyO=False)
    assert link.is_symlink()
    assert read_results(str(target))[0] == wc.water_type
    assert os.listdir(target.parent) == ["results.dat"]
    # a new run writes through a link to the data file of an earlier run too
    data = target.parent / "data.dat"
    data.write_text("# waters 0 finished\n")
    data_link = tmp_path / "data.dat"
    data_link.symlink_to("scratch/data.dat")
    wc = WaterClustering(30, output_file=str(link), restart_data_file=str(data_link))
    wc.multi_stage_reclustering(*_fcw_sites(1)[:3])
    assert data_link.is_symlink()
    assert data.read_text().startswith("# waters 1 finished check ")


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("earlier", ["check", "no header"])
def test_save_results_keeps_file_mode(tmp_path, monkeypatch, earlier):
    out, dat = _checkpointed_files(tmp_path)
    Path(out).write_text("old\n")
    # a mode no umask produces for a new file
    os.chmod(out, 0o750)
    wc = _write_one_water_results(out, onlyO=False)
    assert os.stat(out).st_mode & 0o777 == 0o750
    assert read_results(out)[0] == wc.water_type
    # a new run replaces the files of an earlier one with their modes, each set
    # before the new file is written
    _earlier_pair(monkeypatch, out, dat, earlier)
    os.chmod(out, 0o640)
    os.chmod(dat, 0o710)
    modes, savetxt, replace = set(), np.savetxt, os.replace

    def checking_savetxt(fname, *args, **kwargs):
        modes.add(("written", os.stat(fname).st_mode & 0o777))
        savetxt(fname, *args, **kwargs)

    def checking_replace(src, dst):
        modes.add((dst, os.stat(src).st_mode & 0o777))
        replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(np, "savetxt", checking_savetxt)
        m.setattr(os, "replace", checking_replace)
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        wc.multi_stage_reclustering(*_fcw_sites(1)[:3])
    assert Path(dat).read_text().startswith("# waters 1 finished check ")
    assert modes == {("written", 0o710), (out, 0o640), (dat, 0o710)}
    # also a run saving a data file only
    os.chmod(dat, 0o750)
    WaterClustering(30, restart_data_file=dat).single_clustering(*_fcw_sites(1)[:3])
    assert os.stat(dat).st_mode & 0o777 == 0o750


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="POSIX file modes; root may write read-only files",
)
def test_read_only_results_file_is_kept(tmp_path):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    out = tmp_path / "results.dat"
    out.write_text("old\n")
    out.chmod(0o444)
    with pytest.raises(PermissionError, match=r"results\.dat is not writable"):
        _write_one_water_results(str(out), onlyO=False)
    wc = WaterClustering(30, output_file=str(out))
    with pytest.raises(PermissionError, match=r"results\.dat is not writable"):
        wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert out.read_text() == "old\n"
    assert os.listdir(tmp_path) == ["results.dat"]
    # nor is the data file of an earlier run removed
    dat = tmp_path / "data.dat"
    dat.write_text("# waters 0 finished\n")
    wc = WaterClustering(30, output_file=str(out), restart_data_file=str(dat))
    with pytest.raises(PermissionError, match=r"results\.dat is not writable"):
        wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert dat.read_text() == "# waters 0 finished\n"
    # nor a read-only data file
    out.chmod(0o644)
    dat.chmod(0o444)
    with pytest.raises(PermissionError, match=r"data\.dat is not writable"):
        wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert out.read_text() == "old\n"
    assert dat.read_text() == "# waters 0 finished\n"


@pytest.mark.parametrize("failure", ["no directory", "a directory", "disk full"])
def test_new_run_failing_to_write_results_keeps_earlier_files(
    tmp_path, monkeypatch, failure
):
    out, dat = _checkpointed_files(tmp_path)
    _write_one_water_results(out, onlyO=False)
    Path(dat).write_text("# waters 1 next FCW 0\n")
    files = {name: Path(name).read_bytes() for name in (out, dat)}
    output_file = out
    if failure == "no directory":
        output_file = str(tmp_path / "missing" / "results.dat")
    elif failure == "a directory":
        output_file = str(tmp_path / "results")
        os.mkdir(output_file)
    else:

        def disk_full(self, file_name):
            raise OSError(errno.ENOSPC, "No space left on device", file_name)

        monkeypatch.setattr(WaterClustering, "_save_clustering_options", disk_full)
    wc = WaterClustering(30, output_file=output_file, restart_data_file=dat)
    match = {"no directory": "No such file", "a directory": "is a directory"}
    with pytest.raises(OSError, match=match.get(failure, "No space left")):
        wc.multi_stage_reclustering(*_fcw_sites(1)[:3])
    assert {name: Path(name).read_bytes() for name in files} == files


def test_scalar_xis_are_wrapped():
    wc = WaterClustering(10, xis=0.05, xiFCW=0.03, xiHCW=0.05, xiWCW=0.001)
    assert (wc.xis, wc.xiFCW, wc.xiHCW, wc.xiWCW) == (
        (0.05,),
        (0.03,),
        (0.05,),
        (0.001,),
    )


def _first_snapshots(n_snapshots):
    # rows are ordered by snapshot
    return [a[: n_snapshots * N_WATERS] for a in _load_cluster_dataset("set2")]


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
def test_few_snapshots_keep_min_samples_at_least_two(algorithm):
    Odata, H1, H2 = _first_snapshots(4)
    wc = WaterClustering(4)
    assert min(wc.min_samples) >= 2
    wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm=algorithm)
    assert min(wc.min_samples) >= 2


def test_single_clustering_default_minsamp_at_least_two():
    Odata, H1, H2 = _first_snapshots(2)
    wc = WaterClustering(2)
    wc.single_clustering(Odata, H1, H2, clustering_algorithm="OPTICS")
    assert wc.min_samples == [2]


def test_numpy_integer_minsamp_and_every_minsamp():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30)
    wc.single_clustering(
        Odata, H1, H2, clustering_algorithm="HDBSCAN", minsamp=np.int64(24)
    )
    assert wc.min_samples == [24]
    wc.quick_multi_stage_reclustering(
        Odata, H1, H2, clustering_algorithm="HDBSCAN", every_minsamp=np.int64(3)
    )
    assert wc.min_samples == [28, 25, 22, 19, 16, 13, 10, 7]


def test_restart_with_placeholder_nsnaps(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(
        monkeypatch,
        wc.single_clustering,
        Odata,
        H1,
        H2,
        clustering_algorithm="HDBSCAN",
    )
    n_saved = len(read_results(out)[0])
    sized_out, sized_dat = str(tmp_path / "sized.dat"), str(tmp_path / "sized_data.dat")
    shutil.copy(out, sized_out)
    shutil.copy(dat, sized_dat)
    # nsnaps and all other options are read from the results file
    wc = WaterClustering(1, output_file=out, restart_data_file=dat)
    wc.restart_cluster(out, dat)
    sized = WaterClustering(30, output_file=sized_out, restart_data_file=sized_dat)
    sized.restart_cluster(sized_out, sized_dat)
    assert wc.nsnaps == 30
    assert len(wc.water_type) > n_saved
    assert wc.water_type == sized.water_type
    npt.assert_allclose(wc.waterO, sized.waterO)
    npt.assert_allclose(wc.waterH1, sized.waterH1)
    npt.assert_allclose(wc.waterH2, sized.waterH2)
    assert read_results(out)[0] == wc.water_type


def test_run_with_one_snapshot_reports_empty_grid():
    data = np.zeros((1, 3))
    wc = WaterClustering(1)
    with pytest.raises(
        ValueError, match=r"no min_samples of 2 or more .* nsnaps=1; use 2 or more"
    ):
        wc.run(data, data, data)


def test_empty_grid_round_trip(tmp_path):
    path = str(tmp_path / "results.dat")
    WaterClustering(1).save_results(path)
    wc = WaterClustering.create_from_file(path)
    assert wc.nsnaps == 1
    assert wc.min_samples == []


def _state(wc):
    return copy.deepcopy(vars(wc))


def _assert_state(wc, state):
    assert vars(wc).keys() == state.keys()
    for name, value in state.items():
        if name in ("_waterO", "_waterH1", "_waterH2"):
            assert np.array_equal(np.asarray(getattr(wc, name)), np.asarray(value))
        else:
            assert getattr(wc, name) == value, name


def _run_settings(wc):
    return (
        wc.restart_after_find,
        wc.clustering_algorithm,
        list(wc.water_types_to_find),
        list(wc.xis),
        list(wc.min_samples),
        list(wc.water_type),
    )


@pytest.mark.parametrize(
    "rejected",
    ["algorithm", "water_types", "xi", "grid", "data", "no_cuml", "cuml_limit"],
)
@pytest.mark.parametrize(
    "method",
    ["single_clustering", "multi_stage_reclustering", "quick_multi_stage_reclustering"],
)
def test_rejected_run_leaves_instance_unchanged(
    tmp_path, monkeypatch, method, rejected
):
    data = np.zeros((10, 3))
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(2000, output_file=out, restart_data_file=dat)
    # fewer rows than nsnaps: the options are set, but nothing is clustered
    wc.single_clustering(
        data, data, data, clustering_algorithm="OPTICS", whichH=["FCW"], minsamp=5
    )
    wc._water_type, wc._waterO = ["FCW"], [np.zeros(3)]
    wc._waterH1, wc._waterH2 = [np.ones(3)], [-np.ones(3)]
    wc.save_results(out)
    np.savetxt(dat, np.ones((3, 9)))
    files = [(tmp_path / name).read_bytes() for name in ("results.dat", "data.dat")]
    before = _state(wc)
    single = method == "single_clustering"
    options = {"clustering_algorithm": "HDBSCAN", "whichH": ["WCW"]}
    options.update({"xi": 0.07} if single else {"xis": [0.07]})
    H1, error = data, ValueError
    if rejected == "algorithm":
        options["clustering_algorithm"], match = "KMEANS", "clustering algorithm must"
    elif rejected == "water_types":
        options["whichH"], match = ["XCW"], "whichH supports"
    elif rejected == "xi":
        options.update({"xi": 1.5} if single else {"xis": [1.5]})
        match = "xis should be between"
    elif rejected == "grid" and single:
        options["minsamp"], match = 1, "minsamp must be between 2"
    elif rejected == "grid":
        options.update(lower_minsamp_pct=0.0005, every_minsamp=2000)
        match = "no min_samples of 2 or more in range.*raise lower_minsamp_pct"
    elif rejected == "data":
        H1, match = np.zeros((9, 3)), "same length"
    else:
        options["clustering_algorithm"] = "HDBSCAN_GPU"
        cuml = None if rejected == "no_cuml" else object
        monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", cuml)
        if rejected == "no_cuml":
            error, match = ImportError, "requires cuML"
        else:
            match = "min_samples up to 1024"
    with pytest.raises(error, match=match):
        getattr(wc, method)(data, H1, data, **options)
    _assert_state(wc, before)
    assert [(tmp_path / n).read_bytes() for n in ("results.dat", "data.dat")] == files


def test_empty_grid_checked_before_results_change(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    saved = WaterClustering(1)
    saved._water_type, saved._waterO = ["FCW"], [np.zeros(3)]
    saved._waterH1, saved._waterH2 = [np.ones(3)], [-np.ones(3)]
    saved.save_results(out)
    # nothing left to cluster, so no grid is needed
    np.savetxt(dat, np.ones((0, 9)))
    assert WaterClustering.create_from_files_and_restart(out, dat).water_type == ["FCW"]
    np.savetxt(dat, np.ones((1, 9)))
    wc = WaterClustering(1)
    with pytest.raises(ValueError, match="no min_samples of 2 or more to cluster"):
        wc.restart_cluster(out, dat)
    assert wc.water_type == []
    data = np.ones((1, 3))
    with pytest.raises(ValueError, match="no min_samples of 2 or more to cluster"):
        saved.run(data, data, data)
    assert saved.water_type == ["FCW"]


def test_single_clustering_default_minsamp_checked_against_nsnaps():
    data = np.zeros((1, 3))
    with pytest.raises(ValueError, match="nsnaps=1; use 2 or more snapshots"):
        WaterClustering(1).single_clustering(data, data, data)
    # a minsamp given is still reported as such
    with pytest.raises(ValueError, match="minsamp must be between 2 and nsnaps=1"):
        WaterClustering(1).single_clustering(data, data, data, minsamp=2)


def test_single_clustering_default_minsamp_kept_in_range():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30, numbpct_oxygen=1.2)
    # numbpct_oxygen * nsnaps = 36, so no cluster can pass the size check
    wc.single_clustering(Odata, H1, H2)
    assert wc.min_samples == [30]
    assert wc.water_type == []
    with pytest.raises(ValueError, match="between 2 and nsnaps=30, got 36"):
        wc.single_clustering(Odata, H1, H2, minsamp=36)


@pytest.mark.parametrize(
    "method", ["multi_stage_reclustering", "quick_multi_stage_reclustering"]
)
def test_one_snapshot_grid_error_asks_for_more_snapshots(method):
    data = np.zeros((1, 3))
    with pytest.raises(ValueError, match=r"no min_samples .*; use 2 or more snapshots"):
        getattr(WaterClustering(1), method)(data, data, data)


def test_constructor_accepts_iterable_min_samples():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    results = []
    for min_samples in (range(24, 31), list(range(24, 31))):
        wc = WaterClustering(
            30,
            min_samples=min_samples,
            clustering_algorithm="HDBSCAN",
            restart_after_found=True,
        )
        assert wc.min_samples == list(range(30, 23, -1))
        wc.run(Odata, H1, H2)
        results.append((wc.water_type, wc.waterO))
    assert results[0][0] == results[1][0]
    assert len(results[0][0]) > 0
    npt.assert_allclose(results[0][1], results[1][1])


def _write_options(
    path, nsnaps, algorithm, min_samples_line, restart=False, xis_line=None
):
    """Write an options header as older versions saved it."""
    WaterClustering(
        nsnaps, clustering_algorithm=algorithm, restart_after_found=restart
    )._save_clustering_options(path)
    with open(path) as f:
        lines = f.read().splitlines()
    lines[4] = min_samples_line
    if xis_line is not None:
        lines[5] = xis_line
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def test_single_clustering_ignores_saved_min_samples(tmp_path):
    Odata, H1, H2 = _first_snapshots(4)
    path = str(tmp_path / "results.dat")
    _write_options(path, 4, "HDBSCAN", "5 4 3 2 1")
    wc = WaterClustering.create_from_file(path)
    wc.single_clustering(Odata, H1, H2, clustering_algorithm="HDBSCAN", minsamp=4)
    reference = WaterClustering(4)
    reference.single_clustering(
        Odata, H1, H2, clustering_algorithm="HDBSCAN", minsamp=4
    )
    assert len(wc.water_type) > 0
    assert wc.water_type == reference.water_type
    npt.assert_allclose(wc.waterO, reference.waterO)


def test_restart_from_file_with_min_samples_below_two(tmp_path):
    Odata, H1, H2 = _first_snapshots(4)
    out, dat = _checkpointed_files(tmp_path)
    _write_options(out, 4, "OPTICS", "4 3 2 1", restart=True)
    np.savetxt(dat, np.c_[Odata, H1, H2])
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    reference = WaterClustering(4)
    reference.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="OPTICS")
    assert wc.min_samples == reference.min_samples == [4, 3, 2]
    assert len(wc.water_type) > 0
    assert wc.water_type == reference.water_type
    npt.assert_allclose(wc.waterO, reference.waterO)


def test_nsnaps_accepts_numpy_integer():
    wc = WaterClustering(np.int64(10))
    assert wc.nsnaps == 10
    assert type(wc.nsnaps) is int


@pytest.mark.parametrize(
    ("nsnaps", "error"),
    [
        (True, TypeError),
        (10.0, TypeError),
        ("10", TypeError),
        (0, ValueError),
    ],
)
def test_invalid_nsnaps(nsnaps, error):
    with pytest.raises(error, match="nsnaps must be"):
        WaterClustering(nsnaps)


@pytest.mark.parametrize(
    "method",
    ["single_clustering", "multi_stage_reclustering", "quick_multi_stage_reclustering"],
)
def test_run_methods_accept_single_water_type_string(method):
    Odata, _, _ = _load_cluster_dataset("set2")
    wc = WaterClustering(30)
    getattr(wc, method)(
        Odata, None, None, clustering_algorithm="HDBSCAN", whichH="onlyO"
    )
    assert wc.water_types_to_find == ("onlyO",)
    assert wc.water_type == ["O_clust"] * 6


def test_run_accepts_lists():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    reference = WaterClustering(30)
    reference.single_clustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    wc = WaterClustering(30)
    wc.single_clustering(
        Odata.tolist(), H1.tolist(), H2.tolist(), clustering_algorithm="HDBSCAN"
    )
    assert wc.water_type == reference.water_type
    npt.assert_allclose(wc.waterO, reference.waterO)
    npt.assert_allclose(wc.waterH1, reference.waterH1)
    npt.assert_allclose(wc.waterH2, reference.waterH2)


_GOOD = np.zeros((10, 3))


@pytest.mark.parametrize(
    ("Odata", "H1", "H2", "match"),
    [
        (np.zeros((10, 2)), _GOOD, _GOOD, r"Odata must have shape \(N, 3\)"),
        (np.zeros(30), _GOOD, _GOOD, r"Odata must have shape \(N, 3\)"),
        (_GOOD, np.zeros((10, 3, 1)), _GOOD, r"H1 must have shape \(N, 3\)"),
        (_GOOD, _GOOD, np.zeros((10, 4)), r"H2 must have shape \(N, 3\)"),
        (_GOOD, _GOOD, np.zeros((9, 3)), "same length"),
        (_GOOD, None, _GOOD, "H1 and H2 have to be provided"),
    ],
)
def test_run_rejects_bad_data(Odata, H1, H2, match):
    with pytest.raises(ValueError, match=match):
        WaterClustering(10).run(Odata, H1, H2)


def test_constructor_wraps_single_min_samples():
    assert WaterClustering(10, min_samples=5).min_samples == [5]
    assert WaterClustering(10, min_samples=np.int64(5)).min_samples == [5]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"clustering_algorithm": "KMEANS"}, ValueError, "clustering algorithm"),
        ({"water_types_to_find": ["XCW"]}, ValueError, "whichH supports"),
        ({"water_types_to_find": ["onlyO", "FCW"]}, ValueError, "onlyO cannot"),
        ({"xis": [1]}, TypeError, "xis must contain floats"),
        ({"xis": [1.5]}, ValueError, "xis should be between 0 and 1"),
        ({"clustering_algorithm": "OPTICS", "xis": []}, ValueError, "xis must not be"),
        ({"min_samples": []}, ValueError, "min_samples must not be empty"),
        (
            {"min_samples": "5"},
            TypeError,
            "min_samples must be an integer or an iterable of integers",
        ),
        ({"min_samples": [1]}, ValueError, "min_samples must be between 2 and"),
        ({"min_samples": [5, 11]}, ValueError, "min_samples must be between 2 and"),
        ({"min_samples": [5.0]}, TypeError, "min_samples must contain integers"),
        ({"min_samples": [True]}, TypeError, "min_samples must contain integers"),
    ],
)
def test_constructor_rejects_invalid_options(kwargs, error, match):
    with pytest.raises(error, match=match):
        WaterClustering(10, **kwargs)


@pytest.mark.parametrize(
    ("method", "kwargs", "error", "match"),
    [
        ("single_clustering", {"minsamp": 5.0}, TypeError, "minsamp must be an int"),
        ("single_clustering", {"minsamp": 1}, ValueError, "minsamp must be between 2"),
        ("single_clustering", {"minsamp": 11}, ValueError, "minsamp must be between"),
        ("single_clustering", {"xi": 1}, TypeError, "xi must be a float"),
        ("single_clustering", {"xi": 1.5}, ValueError, "xis should be between"),
        ("single_clustering", {"whichH": "XCW"}, ValueError, "whichH supports"),
        (
            "multi_stage_reclustering",
            {"lower_minsamp_pct": 2.0},
            ValueError,
            "lower_misamp_pct must be between",
        ),
        (
            "multi_stage_reclustering",
            {"every_minsamp": 1.0},
            TypeError,
            "every_minsamp must be integer",
        ),
        ("multi_stage_reclustering", {"xis": []}, ValueError, "xis must not be"),
        (
            "quick_multi_stage_reclustering",
            {"every_minsamp": 11},
            ValueError,
            "every_minsamp must be",
        ),
        (
            "quick_multi_stage_reclustering",
            {"lower_minsamp_pct": 0.15, "every_minsamp": 10},
            ValueError,
            "no min_samples of 2 or more",
        ),
    ],
)
def test_run_methods_reject_invalid_options(method, kwargs, error, match):
    with pytest.raises(error, match=match):
        getattr(WaterClustering(10), method)(_GOOD, _GOOD, _GOOD, **kwargs)


def test_restart_cluster_missing_files(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(10)
    with pytest.raises(FileNotFoundError, match="data file not found"):
        wc.restart_cluster(out, dat)
    np.savetxt(dat, np.ones((1, 9)))
    with pytest.raises(FileNotFoundError, match="partial results file not found"):
        wc.restart_cluster(out, dat)


@pytest.fixture(scope="module")
def set1_orientations():
    return _load_cluster_dataset("set1")


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
def test_water_types_found_in_fixed_order(set1_orientations, algorithm):
    # with WCW checked first every set1 site comes out WCW, the FCW and HCW ones
    # too, so a user order that puts WCW first must not change what is found
    Odata, H1, H2 = set1_orientations
    canonical, reversed_order = WaterClustering(30), WaterClustering(30)
    canonical.single_clustering(
        Odata, H1, H2, clustering_algorithm=algorithm, whichH=["FCW", "HCW", "WCW"]
    )
    reversed_order.single_clustering(
        Odata, H1, H2, clustering_algorithm=algorithm, whichH=["WCW", "HCW", "FCW"]
    )
    assert "HCW" in canonical.water_type
    assert reversed_order.water_type == canonical.water_type
    for attr in ("waterO", "waterH1", "waterH2"):
        npt.assert_array_equal(getattr(reversed_order, attr), getattr(canonical, attr))


def test_fcw_found_before_hcw():
    # this site is HCW for the HCW test alone and FCW for the FCW test alone
    orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
    n = len(orientations) // 2
    Odata = np.random.default_rng(0).normal(scale=0.05, size=(n, 3))
    wc = WaterClustering(n, water_types_to_find=["HCW", "FCW"])
    wc.single_clustering(Odata, orientations[:n], orientations[n:])
    assert wc.water_type == ["FCW"]


def _spy_on_orientation_analysis(monkeypatch):
    """Record (input, found a water) for every orientation analysis run.

    The analysis itself runs without debug output, so debug runs open no plots.
    """
    calls = []
    signature = inspect.signature(hydrogen_orientation_analysis)

    def spy(orientations, *args):
        call = signature.bind(orientations, *args)
        call.arguments.update(verbose=0, debugH=0)
        result = hydrogen_orientation_analysis(*call.args, **call.kwargs)
        calls.append(((orientations.tobytes(), repr(args)), len(result) > 0))
        return result

    monkeypatch.setattr(
        "ConservedWaterSearch.water_clustering.hydrogen_orientation_analysis", spy
    )
    return calls


@pytest.mark.parametrize(
    "method", ["multi_stage_reclustering", "quick_multi_stage_reclustering"]
)
def test_failed_orientation_analysis_is_not_repeated(monkeypatch, method):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    calls = _spy_on_orientation_analysis(monkeypatch)
    getattr(WaterClustering(30), method)(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    failed = [key for key, found in calls if not found]
    assert len(failed) > 0
    assert len(set(failed)) == len(failed)


@pytest.mark.parametrize(
    "method", ["multi_stage_reclustering", "quick_multi_stage_reclustering"]
)
def test_skipped_failed_analyses_keep_results(monkeypatch, method):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    calls = _spy_on_orientation_analysis(monkeypatch)
    wc = WaterClustering(30)
    runs = []
    # debug and verbose output need every analysis, so those runs skip none; the
    # last run must not reuse what the first one learned
    for debug in ({}, {"verbose": 1}, {"debugH": 1}, {}):
        wc.verbose, wc.debugH = debug.get("verbose", 0), debug.get("debugH", 0)
        calls.clear()
        getattr(wc, method)(Odata, H1, H2, clustering_algorithm="HDBSCAN")
        runs.append((list(calls), wc.water_type, wc.waterO, wc.waterH1, wc.waterH2))
    assert len(runs[0][0]) < len(runs[1][0]) == len(runs[2][0])
    assert runs[3][0] == runs[0][0]
    for run in runs[1:]:
        assert run[1] == runs[0][1]
        for got, expected in zip(run[2:], runs[0][2:], strict=True):
            npt.assert_array_equal(got, expected)


_RUN_METHODS = [
    "single_clustering",
    "multi_stage_reclustering",
    "quick_multi_stage_reclustering",
]


def _fcw_sites(n_sites):
    """Tight FCW sites 10 A apart over 30 snapshots, and the first site's oxygens.

    Rows are by snapshot, and all sites take that snapshot's orientations.
    """
    rng = np.random.default_rng(0)
    angle = np.deg2rad(WATER_ANGLE_DEG)
    H1 = np.array([1.0, 0.0, 0.0]) + rng.normal(scale=0.02, size=(30, 3))
    H2 = np.array([np.cos(angle), np.sin(angle), 0.0])
    H2 = H2 + rng.normal(scale=0.02, size=(30, 3))
    site = rng.normal(scale=0.05, size=(30, 3))
    shifts = [np.array([10.0 * k, 0, 0]) for k in range(n_sites)]
    Odata = np.stack([site + s for s in shifts], axis=1).reshape(-1, 3)
    return Odata, np.repeat(H1, n_sites, axis=0), np.repeat(H2, n_sites, axis=0), site


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
@pytest.mark.parametrize("method", _RUN_METHODS)
def test_sites_with_identical_orientations_are_all_found(method, algorithm):
    # only failed analyses are skipped: a water found at one site must not hide
    # a second site whose orientations are byte for byte the same; MSRC finds the
    # second one alone
    Odata, H1, H2, site = _fcw_sites(2)
    wc = WaterClustering(30)
    getattr(wc, method)(Odata, H1, H2, clustering_algorithm=algorithm)
    assert wc.water_type == ["FCW", "FCW"]
    npt.assert_allclose(
        sorted(o[0] for o in wc.waterO), [site[:, 0].mean(), site[:, 0].mean() + 10]
    )


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_hdbscan_finds_a_lone_water(method):
    Odata, H1, H2, site = _fcw_sites(1)
    wc = WaterClustering(30)
    getattr(wc, method)(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert wc.water_type == ["FCW"]
    # every oxygen of the site, not only its densest ones
    npt.assert_allclose(wc.waterO[0], site.mean(axis=0))


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_hdbscan_lone_site_is_found_whole(tmp_path, method):
    # in the order the run sorts it into, the plain fit at min_samples 24 labels
    # 25 of the 30 oxygens: more than min_cluster_size, so it would pass the
    # size check on its own
    site = np.random.default_rng(9).normal(scale=0.3, size=(30, 3))
    site = site[np.lexsort(site.T[::-1])]
    dat = str(tmp_path / "data.dat")
    wc = WaterClustering(30, restart_data_file=dat)
    assert np.count_nonzero(wc._fit_hdbscan(site, 24).labels_ == 0) == 25
    getattr(wc, method)(
        site, None, None, clustering_algorithm="HDBSCAN", whichH="onlyO"
    )
    # every oxygen of the site is in the water, and no row is left
    npt.assert_allclose(wc.waterO, [site.mean(axis=0)])
    with open(dat) as f:
        assert f.readline().startswith("# waters 1 finished check ")
        assert f.read() == ""


def test_cluster_size_window_excludes_both_ends():
    # with nsnaps 30 and numbpct_oxygen 0.8 clusters of 25 to 35 oxygens are
    # accepted, 24 and 36 are not; a lone site's refit has the same window
    sizes = [24, 25, 35, 36]
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    Odata = 10.0 * np.repeat(clusters[:, None], 3, axis=1)
    wc = WaterClustering(30, water_types_to_find=["onlyO"])
    waters, rows = wc._analyze_oxygen_clustering(Odata, None, None, clusters, ["onlyO"])
    assert [water[0][0] for water in waters] == [10.0, 20.0]
    assert len(rows) == 60


def _sklearn_as_cuml(monkeypatch):
    # sklearn stands in for cuML, whose min_samples excludes the point itself
    monkeypatch.setattr(
        "ConservedWaterSearch.water_clustering.CUML_HDBSCAN",
        lambda *, output_type, **params: HDBSCAN(
            **{**params, "min_samples": params["min_samples"] + 1}, copy=True
        ),
    )


def _fcw_orientations(rng, n):
    angle = np.deg2rad(WATER_ANGLE_DEG)
    H1 = np.array([1.0, 0.0, 0.0]) + rng.normal(scale=0.02, size=(n, 3))
    H2 = np.array([np.cos(angle), np.sin(angle), 0.0])
    return H1, H2 + rng.normal(scale=0.02, size=(n, 3))


@pytest.mark.parametrize("algorithm", ["HDBSCAN", "HDBSCAN_GPU"])
@pytest.mark.parametrize("method", _RUN_METHODS)
def test_hdbscan_lone_site_falls_back_to_its_dense_core(monkeypatch, method, algorithm):
    # at min_samples 30 the plain fit labels the 25 densest oxygens, the refit all
    # 30; the 5 outer molecules are flipped, so the whole site is no FCW, its core is
    rng = np.random.default_rng(39)
    site = rng.normal(scale=0.3, size=(30, 3))
    site = site[np.lexsort(site.T[::-1])]
    core = WaterClustering(30)._fit_hdbscan(site, 30).labels_ == 0
    assert np.count_nonzero(core) == 25
    H1, H2 = _fcw_orientations(rng, 30)
    H1[~core], H2[~core] = -H1[~core], -H2[~core]
    if algorithm == "HDBSCAN_GPU":
        _sklearn_as_cuml(monkeypatch)
    # single clustering takes min_samples 24 unless told, a fit with another core
    options = {"minsamp": 30} if method == "single_clustering" else {}
    wc = WaterClustering(30)
    getattr(wc, method)(site, H1, H2, clustering_algorithm=algorithm, **options)
    assert wc.water_type == ["FCW"]
    npt.assert_allclose(wc.waterO[0], site[core].mean(axis=0))


@pytest.mark.parametrize(
    ("distances", "accepted"),
    [
        ([4.0] * 15, True),
        ([4.001] * 15, False),
        # RMS radius 4.06 A, though most oxygens are 3 A out (mean 3.5 A)
        ([3.0] * 14 + [11.0], False),
        # RMS radius 3.89 A, though most oxygens are 4.2 A out (median)
        ([4.2] * 8 + [3.5] * 7, True),
    ],
)
def test_cluster_rms_radius_of_4_angstrom_is_accepted(distances, accepted):
    # 30 oxygens in pairs either side of their mean, at these distances from it
    half = np.array(distances)[:, None] * np.eye(3)[np.arange(15) % 3]
    Odata = np.vstack([half, -half])
    wc = WaterClustering(30, water_types_to_find=["onlyO"])
    clusters = np.zeros(30, dtype=int)
    waters, _ = wc._analyze_oxygen_clustering(Odata, None, None, clusters, ["onlyO"])
    assert len(waters) == accepted


def _shell(radius, n=30):
    """``n`` oxygens spread evenly over a sphere: their RMS radius is ``radius``."""
    k = np.arange(n) + 0.5
    polar, azimuth = np.arccos(1 - 2 * k / n), np.pi * (1 + 5**0.5) * k
    x, y = np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar)
    return radius * np.column_stack([x, y, np.cos(polar)])


@pytest.mark.parametrize("onlyO", [True, False])
@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
@pytest.mark.parametrize(
    ("oxygens", "found"),
    [("shell of 3.9 A", True), ("shell of 4.1 A", False), ("20 A box", False)],
)
def test_spread_out_cluster_is_no_water(oxygens, found, algorithm, onlyO):
    Odata = {
        "shell of 3.9 A": _shell(3.9),
        "shell of 4.1 A": _shell(4.1),
        "20 A box": np.random.default_rng(1).uniform(0, 20, size=(30, 3)),
    }[oxygens]
    H1, H2 = (None, None) if onlyO else _fcw_orientations(np.random.default_rng(0), 30)
    wc = WaterClustering(30, water_types_to_find=["onlyO"] if onlyO else ["FCW"])
    wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm=algorithm)
    assert wc.water_type == (["O_clust" if onlyO else "FCW"] if found else [])


def test_hdbscan_lone_site_keeps_plain_fit_when_refit_is_too_big():
    # a halo of 12 oxygens 1.5 A out: at min_samples 30 the plain fit labels the
    # 25 densest oxygens, the refit all 42, too many, so the plain fit is used
    rng = np.random.default_rng(5)
    site = rng.normal(scale=0.3, size=(30, 3))
    halo = rng.normal(size=(12, 3))
    halo *= 1.5 / np.linalg.norm(halo, axis=1, keepdims=True)
    wc = WaterClustering(30)
    wc.multi_stage_reclustering(
        np.vstack([site, halo]),
        None,
        None,
        clustering_algorithm="HDBSCAN",
        whichH="onlyO",
    )
    assert wc.water_type == ["O_clust"]
    assert np.linalg.norm(wc.waterO[0]) < 0.2


def test_lone_site_core_equal_to_the_labels_used_is_not_analysed_again(monkeypatch):
    # the halo site of the test above: its refit is too big, so the labels used
    # are the plain fit's, its core; verbose runs skip no analysis
    rng = np.random.default_rng(5)
    site = rng.normal(scale=0.3, size=(30, 3))
    halo = rng.normal(size=(12, 3))
    halo *= 1.5 / np.linalg.norm(halo, axis=1, keepdims=True)
    H1, H2 = rng.normal(size=(2, 42, 3))
    calls = _spy_on_orientation_analysis(monkeypatch)
    wc = WaterClustering(30, verbose=1)
    wc.single_clustering(
        np.vstack([site, halo]),
        H1,
        H2,
        clustering_algorithm="HDBSCAN",
        minsamp=30,
        whichH=["FCW"],
    )
    assert wc.water_type == []
    assert len(calls) == 1


def test_hdbscan_finds_a_lone_site_of_realistic_spread():
    # a conserved site spreads by about 0.3-0.6 A
    site = np.random.default_rng(0).normal(scale=0.4, size=(30, 3))
    for method in ("single_clustering", "multi_stage_reclustering"):
        wc = WaterClustering(30)
        getattr(wc, method)(
            site, None, None, clustering_algorithm="HDBSCAN", whichH=["onlyO"]
        )
        assert len(wc.waterO) == 1, method
        assert np.linalg.norm(wc.waterO[0]) < 0.5, method


@pytest.mark.parametrize("onlyO", [True, False])
@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
@pytest.mark.parametrize(
    "method", ["multi_stage_reclustering", "quick_multi_stage_reclustering"]
)
def test_site_left_with_fewer_rows_than_nsnaps_is_found(method, algorithm, onlyO):
    # once the 30-row site is found only its 25-row neighbour is left: fewer rows
    # than nsnaps, but more than nsnaps * numbpct_oxygen, a size that is accepted
    rng = np.random.default_rng(4010)
    Odata = np.vstack(
        [
            rng.normal(scale=0.3, size=(30, 3)),
            rng.normal(scale=0.3, size=(25, 3)) + np.array([3.0, 0.0, 0.0]),
        ]
    )
    H1, H2 = (None, None) if onlyO else _fcw_orientations(rng, 55)
    wc = WaterClustering(30, water_types_to_find=["onlyO"] if onlyO else ["FCW"])
    getattr(wc, method)(Odata, H1, H2, clustering_algorithm=algorithm)
    assert wc.water_type == ["O_clust" if onlyO else "FCW"] * 2
    npt.assert_allclose(sorted(o[0] for o in wc.waterO), [0.0, 3.0], atol=0.2)


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN", "HDBSCAN_GPU"])
@pytest.mark.parametrize("method", _RUN_METHODS)
@pytest.mark.parametrize("n_rows", [25, 24])
def test_lone_site_with_fewer_rows_than_nsnaps(monkeypatch, n_rows, method, algorithm):
    # with nsnaps 30, sites of more than 24 rows are accepted
    if algorithm == "HDBSCAN_GPU":
        _sklearn_as_cuml(monkeypatch)
    site = np.random.default_rng(0).normal(scale=0.3, size=(n_rows, 3))
    wc = WaterClustering(30)
    getattr(wc, method)(
        site, None, None, clustering_algorithm=algorithm, whichH=["onlyO"]
    )
    assert wc.water_type == (["O_clust"] if n_rows == 25 else [])


@pytest.mark.parametrize("n_rows", [23, 24, 25])
def test_scan_needs_more_rows_than_nsnaps_times_numbpct_oxygen(monkeypatch, n_rows):
    # with nsnaps 30, 24 rows or fewer cannot hold a site of an accepted size
    fits = []
    fit = WaterClustering._fit_hdbscan

    def counted_fit(self, *args):
        fits.append(args)
        return fit(self, *args)

    monkeypatch.setattr(WaterClustering, "_fit_hdbscan", counted_fit)
    site = np.random.default_rng(0).normal(scale=0.3, size=(n_rows, 3))
    wc = WaterClustering(30)
    wc.multi_stage_reclustering(
        site, None, None, clustering_algorithm="HDBSCAN", whichH=["onlyO"]
    )
    assert (len(fits) > 0) == (n_rows > 24)
    assert wc.water_type == (["O_clust"] if n_rows > 24 else [])


@pytest.mark.parametrize("n_rows", [24, 25])
def test_restart_without_min_samples(tmp_path, n_rows):
    # an earlier version's grid of values below 2, which are dropped when read;
    # with nsnaps 30, more than 24 rows need one
    out, dat = _checkpointed_files(tmp_path)
    _write_options(out, 30, "HDBSCAN", "1", restart=True)
    np.savetxt(dat, np.random.default_rng(0).normal(size=(n_rows, 9)))
    wc = WaterClustering(30)
    if n_rows == 24:
        wc.restart_cluster(out, dat)
        assert wc.min_samples == []
        assert wc.water_type == []
    else:
        with pytest.raises(ValueError, match="no min_samples of 2 or more to cluster"):
            wc.restart_cluster(out, dat)


@pytest.mark.parametrize("algorithm", ["HDBSCAN", "HDBSCAN_GPU"])
@pytest.mark.parametrize("method", _RUN_METHODS)
def test_hdbscan_invalid_min_cluster_size_with_few_rows(monkeypatch, method, algorithm):
    # nsnaps * numbpct_oxygen = 1.5, so HDBSCAN would get min_cluster_size 1,
    # which sklearn rejects; 2 rows, fewer than nsnaps, are not fit
    if algorithm == "HDBSCAN_GPU":
        _sklearn_as_cuml(monkeypatch)
    Odata = np.random.default_rng(0).normal(scale=0.2, size=(2, 3))
    wc = WaterClustering(3, numbpct_oxygen=0.5)
    getattr(wc, method)(
        Odata, None, None, clustering_algorithm=algorithm, whichH=["onlyO"]
    )
    assert wc.water_type == []


def test_restart_with_fewer_rows_than_nsnaps(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    site = np.random.default_rng(0).normal(scale=0.3, size=(25, 3))
    np.savetxt(dat, site)
    wc = WaterClustering(30, water_types_to_find=["onlyO"])
    wc.save_results(out)
    wc.restart_cluster(out, dat)
    assert wc.water_type == ["O_clust"]
    npt.assert_allclose(wc.waterO, [site.mean(axis=0)])


@pytest.mark.parametrize("distance", [2.5, 2.8])
@pytest.mark.parametrize("method", _RUN_METHODS)
def test_hdbscan_close_sites_with_few_points_left(method, distance):
    # with fewer than 2 * nsnaps points HDBSCAN may select both sites; epsilon
    # would merge them, and sklearn fails doing so, so only one cluster is refit
    rng = np.random.default_rng(0)
    Odata = np.vstack(
        [
            rng.normal(scale=0.3, size=(27, 3)),
            rng.normal(scale=0.3, size=(26, 3)) + np.array([distance, 0, 0]),
        ]
    )
    # random orientations: no FCW, so every clustering is tried
    H1, H2 = rng.normal(size=(2, 53, 3))
    wc = WaterClustering(30)
    getattr(wc, method)(Odata, H1, H2, clustering_algorithm="HDBSCAN", whichH=["FCW"])
    assert wc.water_type == []


def test_hdbscan_gpu_gets_site_epsilon(monkeypatch):
    calls = []

    def cuml_stub(*, output_type, **params):
        calls.append({**params, "output_type": output_type})
        # sklearn stands in for cuML, whose min_samples excludes the point itself
        return HDBSCAN(
            **{**params, "min_samples": params["min_samples"] + 1}, copy=True
        )

    monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", cuml_stub)
    Odata, H1, H2, site = _fcw_sites(1)
    wc = WaterClustering(30, clustering_algorithm="HDBSCAN_GPU")
    wc.single_clustering(Odata, H1, H2)
    assert wc.water_type == ["FCW"]
    npt.assert_allclose(wc.waterO[0], site.mean(axis=0))
    # the plain fit of the lone site gives a single cluster, so it is refit at
    # once with every point within 2 A labelled, and that refit is used
    assert [c["cluster_selection_epsilon"] for c in calls] == [0.0, 2.0]
    for call in calls:
        assert call["allow_single_cluster"]
        assert call["min_samples"] == 23
        assert call["output_type"] == "numpy"


def test_hdbscan_emits_no_warnings():
    Odata, H1, H2, _ = _fcw_sites(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # the lone site takes the refit with cluster_selection_epsilon too
        wc = WaterClustering(30)
        wc.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert wc.water_type == ["FCW"]


def _plot_three_sites(monkeypatch, algorithm, plotreach, **kwargs):
    """Single clustering of three sites with the oxygen debug plot drawn.

    Returns (rows as clustered, fitted clustering, figure) for each plot. The
    sites are in x order A, B, C, with C 3 A from A and B 20 A away along y.
    """
    plotted = []
    plot = water_clustering._oxygen_clustering_plot

    def spy(Odata, clust, *args):
        plotted.append((Odata, clust, plot(Odata, clust, *args)))
        return plotted[-1][2]

    monkeypatch.setattr(water_clustering, "_oxygen_clustering_plot", spy)
    rng = np.random.default_rng(0)
    sites = [np.array(site) for site in ([0.0, 0, 0], [1.5, 20, 0], [3.0, 0, 0])]
    Odata = np.vstack([rng.normal(scale=0.3, size=(30, 3)) + s for s in sites])
    wc = WaterClustering(30, debugO=1, plotreach=plotreach)
    wc.single_clustering(
        Odata, None, None, algorithm, minsamp=30, whichH=["onlyO"], **kwargs
    )
    return plotted


@pytest.mark.parametrize("plotreach", [False, True])
def test_oxygen_debug_plot_shows_labels_used(agg_pyplot, monkeypatch, plotreach):
    # xi=0.5 joins A and C, the xi=0.05 OPTICS is fit with does not
    plotted = _plot_three_sites(monkeypatch, "OPTICS", plotreach, xi=0.5)
    # the rows as the run clustered them, sorted
    [(Odata, clust, fig)] = plotted
    labels = cluster_optics_xi(
        reachability=clust.reachability_,
        predecessor=clust.predecessor_,
        ordering=clust.ordering_,
        min_samples=30,
        xi=0.5,
    )[0]
    values, counts = np.unique(labels, return_counts=True)
    assert counts.tolist() == [60, 30]
    assert len(np.unique(clust.labels_)) == 3
    # OPTICS visits A, then C, then B: its order is not the order of the rows
    assert not np.array_equal(labels[clust.ordering_], labels)
    # one scatter per label used, with its points
    scatter = fig.axes[0]
    assert scatter.get_legend_handles_labels()[1] == [
        f"{k} ({n})" for k, n in zip(values, counts, strict=True)
    ]
    for points, k in zip(scatter.collections, values, strict=True):
        npt.assert_array_equal(np.asarray(points._offsets3d[0]), Odata[labels == k, 0])
    if plotreach:
        # reachability in OPTICS order, the part of each label drawn over it
        reachability = clust.reachability_[clust.ordering_]
        lines = fig.axes[1].lines
        npt.assert_array_equal(lines[0].get_ydata(), reachability)
        ordered = labels[clust.ordering_]
        for line, k in zip(lines[1:], values, strict=True):
            npt.assert_array_equal(line.get_ydata(), reachability[ordered == k])
    else:
        assert len(fig.axes) == 1


def test_oxygen_debug_plot_with_hdbscan(agg_pyplot, monkeypatch):
    [(Odata, clust, fig)] = _plot_three_sites(monkeypatch, "HDBSCAN", plotreach=True)
    # HDBSCAN has no reachability plot: only the 3D plot of the labels used
    [scatter] = fig.axes
    assert scatter.name == "3d"
    values, counts = np.unique(clust.labels_, return_counts=True)
    assert scatter.get_legend_handles_labels()[1] == [
        f"{k} ({n})" for k, n in zip(values, counts, strict=True)
    ]
    for points, k in zip(scatter.collections, values, strict=True):
        npt.assert_array_equal(
            np.asarray(points._offsets3d[0]), Odata[clust.labels_ == k, 0]
        )


def _min_samples_grid(nsnaps, **kwargs):
    # fewer rows than nsnaps: the grid is set up, but nothing is clustered
    data = np.zeros((1, 3))
    grids = []
    for method in ("multi_stage_reclustering", "quick_multi_stage_reclustering"):
        wc = WaterClustering(nsnaps)
        getattr(wc, method)(data, data, data, clustering_algorithm="HDBSCAN", **kwargs)
        grids.append(wc.min_samples)
    assert grids[0] == grids[1]
    return grids[0]


@pytest.mark.parametrize("lower_minsamp_pct", [0.25, 0.0, 0.03, 0.05, 0.5])
def test_default_min_samples_grid(lower_minsamp_pct):
    for nsnaps in [*range(2, 201), 10**5, 10**6]:
        lowest = max(int(lower_minsamp_pct * nsnaps), 2)
        full = list(range(nsnaps, lowest - 1, -1))
        grid = _min_samples_grid(nsnaps, lower_minsamp_pct=lower_minsamp_pct)
        if lower_minsamp_pct == 0.25:
            assert WaterClustering(nsnaps).min_samples == grid
        # at most 30 values, evenly spread with both ends included
        assert len(grid) == min(30, len(full))
        assert grid[0] == nsnaps
        assert grid[-1] == lowest
        gaps = [a - b for a, b in itertools.pairwise(grid)]
        assert min(gaps, default=1) >= 1
        assert max(gaps, default=1) - min(gaps, default=1) <= 1
        if len(full) <= 30:
            assert grid == full


def test_explicit_every_minsamp_grid_unchanged():
    for nsnaps in [*range(2, 41), 100, 1000]:
        for pct in (0.25, 0.0):
            full = [i for i in range(nsnaps, int(pct * nsnaps) - 1, -1) if i >= 2]
            grid = _min_samples_grid(nsnaps, lower_minsamp_pct=pct, every_minsamp=1)
            assert grid == full
    # an explicit step still counts up from the lower bound
    assert _min_samples_grid(100, every_minsamp=7) == list(range(95, 24, -7))


def test_default_min_samples_grid_rounding():
    assert _min_samples_grid(100) == [
        *[100, 97, 95, 92, 90, 87, 84, 82, 79, 77, 74, 72, 69, 66, 64],
        *[61, 59, 56, 53, 51, 48, 46, 43, 41, 38, 35, 33, 30, 28, 25],
    ]


def _option_case(attribute, single):
    """Constructor value, run argument with the value it gives, and default."""
    return {
        "clustering_algorithm": (
            "OPTICS",
            {"clustering_algorithm": "HDBSCAN"},
            "HDBSCAN",
            "HDBSCAN",
        ),
        "water_types_to_find": (
            ["FCW"],
            {"whichH": ["WCW"]},
            ["WCW"],
            ["FCW", "HCW", "WCW"],
        ),
        "xis": (
            [0.2, 0.03],
            {"xi": 0.07} if single else {"xis": [0.07, 0.01]},
            [0.07] if single else [0.07, 0.01],
            [0.05]
            if single
            else [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05],
        ),
        "min_samples": (
            [20, 10],
            {"minsamp": 12} if single else {"lower_minsamp_pct": 0.5},
            [12] if single else list(range(30, 14, -1)),
            [24] if single else WaterClustering(30).min_samples,
        ),
    }[attribute]


@pytest.mark.parametrize("method", _RUN_METHODS)
@pytest.mark.parametrize(
    "attribute", ["clustering_algorithm", "water_types_to_find", "xis", "min_samples"]
)
def test_run_method_options(method, attribute):
    given, argument, value, default = _option_case(
        attribute, method == "single_clustering"
    )

    def setting(constructor, *calls):
        # fewer rows than nsnaps: the options are set, but nothing is clustered
        data = np.zeros((1, 3))
        wc = WaterClustering(30, **constructor)
        for arguments in calls:
            getattr(wc, method)(data, data, data, **arguments)
        setting = getattr(wc, attribute)
        return setting if isinstance(setting, str) else list(setting)

    assert setting({attribute: given}, {}) == given
    assert setting({attribute: given}, argument) == value
    assert setting({}, {}) == default
    # an argument applies to its own call only
    assert setting({attribute: given}, argument, {}) == given
    assert setting({}, argument, {}) == default
    if attribute == "min_samples" and method != "single_clustering":
        assert setting({attribute: given}, {"every_minsamp": 5}) == [27, 22, 17, 12, 7]


def test_values_derived_by_a_run_are_not_reused():
    data = np.zeros((1, 3))
    wc = WaterClustering(30)
    wc.single_clustering(data, data, data, minsamp=12, xi=0.07)
    wc.multi_stage_reclustering(data, data, data)
    assert wc.min_samples == WaterClustering(30).min_samples
    assert list(wc.xis) == [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05]
    wc.multi_stage_reclustering(data, data, data, lower_minsamp_pct=0.5, xis=[0.07])
    wc.single_clustering(data, data, data)
    assert wc.min_samples == [24]
    assert wc.xis == [0.05]


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_hdbscan_run_keeps_xis_for_a_later_optics_run(monkeypatch, method):
    seen = []

    def spy(**kwargs):
        seen.append(kwargs["xi"])
        return cluster_optics_xi(**kwargs)

    monkeypatch.setattr("ConservedWaterSearch.water_clustering.cluster_optics_xi", spy)
    Odata, H1, H2 = _first_snapshots(4)
    wc = WaterClustering(4, xis=(0.2, 0.03))
    getattr(wc, method)(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert seen == []
    assert list(wc.xis) == [0.2, 0.03]
    getattr(wc, method)(Odata, H1, H2, clustering_algorithm="OPTICS")
    # scanning stops at the first xi that finds a water
    assert seen[0] == 0.2
    assert set(seen) <= {0.2, 0.03}


def test_hdbscan_results_file_keeps_xis(tmp_path):
    path = str(tmp_path / "results.dat")
    WaterClustering(30, clustering_algorithm="HDBSCAN", xis=(0.2, 0.03)).save_results(
        path
    )
    assert WaterClustering.create_from_file(path).xis == (0.2, 0.03)


def test_restart_from_hdbscan_file_with_placeholder_xi(tmp_path):
    Odata, H1, H2 = _first_snapshots(4)
    out, dat = _checkpointed_files(tmp_path)
    # earlier versions saved the single xi 0.0 for HDBSCAN runs
    _write_options(out, 4, "HDBSCAN", "4 3 2", restart=True, xis_line="0.0")
    np.savetxt(dat, np.c_[Odata, H1, H2])
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    reference = WaterClustering(4)
    reference.multi_stage_reclustering(Odata, H1, H2, clustering_algorithm="HDBSCAN")
    assert wc.xis == (0.0,)
    assert len(wc.water_type) > 0
    assert wc.water_type == reference.water_type
    npt.assert_allclose(wc.waterO, reference.waterO)


def test_water_types_of_one_call_are_not_kept():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(Odata, H1, H2)
    wc = WaterClustering(30)
    wc.multi_stage_reclustering(Odata, None, None, whichH=["onlyO"])
    assert wc.water_type == ["O_clust"] * 6
    wc.multi_stage_reclustering(Odata, H1, H2)
    assert "FCW" in wc.water_type
    assert wc.water_type == reference.water_type


def test_run_repeats_the_last_run_method():
    Odata, H1, H2 = _first_snapshots(4)
    wc = WaterClustering(4, water_types_to_find=["FCW"], xis=[0.2])
    wc.multi_stage_reclustering(
        Odata,
        H1,
        H2,
        clustering_algorithm="OPTICS",
        lower_minsamp_pct=0.75,
        xis=[0.05],
        whichH=["FCW", "WCW"],
    )
    settings, waterO = _run_settings(wc), wc.waterO
    assert settings[:5] == (True, "OPTICS", ["FCW", "WCW"], [0.05], [4, 3])
    assert len(settings[-1]) > 0
    wc.run(Odata, H1, H2)
    assert _run_settings(wc) == settings
    npt.assert_allclose(wc.waterO, waterO)
    # neither the run method's arguments nor run() change what a later run
    # method falls back to
    wc.multi_stage_reclustering(Odata, H1, H2)
    assert _run_settings(wc)[:5] == (True, "HDBSCAN", ["FCW"], [0.2], [4, 3, 2])


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_run_methods_use_options_from_file(tmp_path, method):
    path = str(tmp_path / "results.dat")
    data = np.zeros((1, 3))
    saved = WaterClustering(30)
    saved.single_clustering(
        data,
        data,
        data,
        clustering_algorithm="OPTICS",
        minsamp=20,
        xi=0.2,
        whichH="FCW",
    )
    saved.save_results(path)
    wc = WaterClustering.create_from_file(path)
    getattr(wc, method)(data, data, data)
    assert _run_settings(wc)[1:5] == ("OPTICS", ["FCW"], [0.2], [20])
    # given arguments still win, for their call only
    getattr(wc, method)(data, data, data, clustering_algorithm="HDBSCAN")
    assert wc.clustering_algorithm == "HDBSCAN"
    getattr(wc, method)(data, data, data)
    assert wc.clustering_algorithm == "OPTICS"


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_placeholder_xi_of_old_hdbscan_file_is_not_used(tmp_path, method):
    path = str(tmp_path / "results.dat")
    data = np.zeros((1, 3))
    # earlier versions saved the single xi 0.0 for HDBSCAN runs
    _write_options(path, 30, "HDBSCAN", "30 20", xis_line="0.0")
    wc = WaterClustering.create_from_file(path)
    assert wc.xis == (0.0,)
    getattr(wc, method)(data, data, data, clustering_algorithm="OPTICS")
    single = method == "single_clustering"
    assert list(wc.xis) == (
        [0.05] if single else [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05]
    )
    assert wc.min_samples == [30, 20]


def test_run_methods_ignore_later_changes_to_given_lists():
    data = np.zeros((1, 3))
    xis, min_samples, water_types = [0.2, 0.03], [20, 10], ["FCW"]
    wc = WaterClustering(
        30, xis=xis, min_samples=min_samples, water_types_to_find=water_types
    )
    # neither the caller's lists nor the attributes are what run methods use
    xis.append(0.5)
    min_samples.append(3)
    water_types.append("WCW")
    wc.xis.append(0.4)
    wc.min_samples.append(4)
    for method in _RUN_METHODS:
        getattr(wc, method)(data, data, data, clustering_algorithm="OPTICS")
        # lists given stay lists, and changing them changes nothing later
        settings = (wc.water_types_to_find, wc.xis, wc.min_samples)
        assert settings == (["FCW"], [0.2, 0.03], [20, 10])
        for setting, value in zip(settings, ("WCW", 0.4, 4), strict=True):
            setting.append(value)


_BAD_HEADERS = {
    "fewer_waters": "waters 2 next FCW 0",
    "count_missing": "waters",
    "count_text": "waters x finished",
    "count_float": "waters 1.0 finished",
    "count_negative": "waters -1 finished",
    "position_missing": "waters 1",
    "position_cut": "waters 1 next FCW",
    "position_type": "waters 1 next onlyO 0",
    "position_index": "waters 1 next WCW 999",
    "check_other": "waters 1 finished check 0123456789abcdef",
    "check_cut": "waters 1 finished check",
}


@pytest.mark.parametrize(
    "rejected",
    ["no_cuml", "cuml_limit", "columns", "hydrogens", "result_line", *_BAD_HEADERS],
)
def test_rejected_restart_leaves_instance_unchanged(tmp_path, monkeypatch, rejected):
    out, dat = _checkpointed_files(tmp_path)
    saved = WaterClustering(
        2000 if rejected == "cuml_limit" else 30,
        clustering_algorithm="HDBSCAN_GPU" if "cuml" in rejected else "OPTICS",
        numbpct_oxygen=0.7,
        xis=[0.2],
    )
    saved._water_type, saved._waterO = ["FCW"], [np.zeros(3)]
    saved._waterH1, saved._waterH2 = [np.ones(3)], [-np.ones(3)]
    saved.save_results(out)
    if rejected == "result_line":
        # valid options, then a corrupt result
        with open(out, "a") as f:
            f.write("FCW 1.0 x 3.0\n")
    np.savetxt(
        dat,
        np.ones((10, {"columns": 4, "hydrogens": 3}.get(rejected, 9))),
        header=_BAD_HEADERS.get(rejected, ""),
    )
    monkeypatch.setattr(
        "ConservedWaterSearch.water_clustering.CUML_HDBSCAN",
        object if rejected == "cuml_limit" else None,
    )
    files = [(tmp_path / name).read_bytes() for name in ("results.dat", "data.dat")]
    wc = WaterClustering(12, clustering_algorithm="HDBSCAN", water_types_to_find="WCW")
    wc._water_type, wc._waterO = ["WCW"], [np.ones(3)]
    wc._waterH1, wc._waterH2 = [np.zeros(3)], [np.ones(3)]
    before = _state(wc)
    error, match = {
        "no_cuml": (ImportError, "requires cuML"),
        "cuml_limit": (ValueError, "min_samples up to 1024"),
        "columns": (ValueError, r"H1 must have shape \(N, 3\)"),
        "hydrogens": (ValueError, "H1 and H2 have to be provided"),
        "result_line": (ValueError, "could not convert string to float: 'x'"),
        # one water in the results file, two when the data file was saved
        "fewer_waters": (ValueError, "holds 1 waters, fewer than the 2"),
        "position_type": (ValueError, "goes on with onlyO at min_samples index 0,"),
        "position_index": (ValueError, "goes on with WCW at min_samples index 999,"),
        "check_other": (ValueError, "other lines 1 to 21 or first 1 waters than"),
    }.get(rejected, (ValueError, r"starts with '# waters[^']*', not '# waters N next"))
    with pytest.raises(error, match=match):
        wc.restart_cluster(out, dat)
    _assert_state(wc, before)
    assert [(tmp_path / n).read_bytes() for n in ("results.dat", "data.dat")] == files


def _four_sites():
    """set1 rows of its FCW site, an HCW site and two WCW sites, by snapshot."""
    rows = np.arange(N_SNAPSHOTS * N_WATERS).reshape(N_SNAPSHOTS, N_WATERS)
    return [a[rows[:, [0, 1, 3, 4]].ravel()] for a in _load_cluster_dataset("set1")]


def _permuted(arrays, seed):
    perm = np.random.default_rng(seed).permutation(len(arrays[0]))
    return [None if a is None else a[perm] for a in arrays]


def _assert_same_results(wc, reference):
    # exactly, and in the same order
    assert wc.water_type == reference.water_type
    for attr in ("waterO", "waterH1", "waterH2"):
        assert np.array_equal(getattr(wc, attr), getattr(reference, attr))


@pytest.mark.parametrize("onlyO", [False, True])
@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
@pytest.mark.parametrize("method", ["run", *_RUN_METHODS])
def test_results_do_not_depend_on_row_order(method, algorithm, onlyO):
    data = _four_sites()
    if onlyO:
        data[1:] = [None, None]
    runs = []
    for seed in (None, 0, 1):
        rows = data if seed is None else _permuted(data, seed)
        given = copy.deepcopy(rows)
        wc = WaterClustering(
            30,
            clustering_algorithm=algorithm,
            water_types_to_find=["onlyO"] if onlyO else ["FCW", "HCW", "WCW"],
        )
        getattr(wc, method)(*rows)
        # the caller's arrays are left as they were
        for array, before in zip(rows, given, strict=True):
            if array is not None:
                assert np.array_equal(array, before)
        runs.append(wc)
    assert set(runs[0].water_type) == ({"O_clust"} if onlyO else {"FCW", "HCW", "WCW"})
    for wc in runs[1:]:
        _assert_same_results(wc, runs[0])


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
def test_restart_of_permuted_run_matches_unpermuted_run(
    tmp_path, monkeypatch, algorithm
):
    data = _four_sites()
    reference = WaterClustering(30, clustering_algorithm=algorithm)
    reference.multi_stage_reclustering(*data)
    files = []
    for seed in (None, 0):
        rows = data if seed is None else _permuted(data, seed)
        paths = [tmp_path / f"results{seed}.dat", tmp_path / f"data{seed}.dat"]
        out, dat = map(str, paths)
        wc = WaterClustering(
            30, clustering_algorithm=algorithm, output_file=out, restart_data_file=dat
        )
        _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *rows)
        checkpoint = [path.read_bytes() for path in paths]
        restarted = WaterClustering.create_from_files_and_restart(out, dat)
        _assert_same_results(restarted, reference)
        files.append((checkpoint, [path.read_bytes() for path in paths]))
    # both runs leave the same files, when interrupted and when done
    assert files[0] == files[1]


def test_restart_data_file_rows_in_any_order(tmp_path, monkeypatch):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    # earlier versions saved the rows left in the order they were given
    rows = np.loadtxt(dat)
    np.savetxt(dat, rows[np.random.default_rng(0).permutation(len(rows))])
    wc = WaterClustering(30)
    wc.restart_cluster(out, dat)
    _assert_same_results(wc, reference)


@pytest.mark.parametrize(
    ("method", "onlyO"),
    [(method, False) for method in _RUN_METHODS] + [("multi_stage_reclustering", True)],
)
@pytest.mark.parametrize(
    "moment",
    ["results_write", "results_rename", "between", "data_write", "data_rename"],
)
def test_restart_after_a_crash_at_any_moment(
    tmp_path, monkeypatch, moment, method, onlyO
):
    data = _four_sites()
    options = {"clustering_algorithm": "HDBSCAN"}
    if onlyO:
        data[1:] = [None, None]
        options["whichH"] = ["onlyO"]
    reference = WaterClustering(30)
    getattr(reference, method)(*data, **options)
    out, dat = _checkpointed_files(tmp_path)
    renamed = {"results_rename": out, "data_rename": dat}.get(moment)
    savetxt, replace = np.savetxt, os.replace
    append = water_clustering._append_new_result
    # the text of each complete data file, the first written as the scan starts;
    # the run dies while saving the second site found (in SC and QMSRC the
    # second water type)
    checkpoints = []

    def crashing_checkpoint(self, *rows):
        if len(checkpoints) > 1 and moment == "between":
            raise _SimulatedCrashError
        _save_intermediate_data(self, *rows)
        with open(dat) as f:
            checkpoints.append(f.read())

    def crashing_append(water_type, *args):
        if len(checkpoints) > 1 and moment == "results_write":
            # the stream the results file is written to
            args[-1].write(f"{water_type} 1.")
            raise _SimulatedCrashError
        append(water_type, *args)

    def crashing_savetxt(fname, X, *args, **kwargs):
        if len(checkpoints) > 1 and moment == "data_write":
            savetxt(fname, X[: len(X) // 2], *args, **kwargs)
            raise _SimulatedCrashError
        savetxt(fname, X, *args, **kwargs)

    def crashing_replace(src, dst):
        if len(checkpoints) > 1 and renamed and dst == os.path.realpath(renamed):
            raise _SimulatedCrashError
        replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", crashing_checkpoint)
        m.setattr(water_clustering, "_append_new_result", crashing_append)
        m.setattr(np, "savetxt", crashing_savetxt)
        m.setattr(os, "replace", crashing_replace)
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        with pytest.raises(_SimulatedCrashError):
            getattr(wc, method)(*data, **options)
    # the data file is the last complete one, whatever the results file holds
    with open(dat) as f:
        assert f.read() == checkpoints[-1]
    wc = WaterClustering(30)
    wc.restart_cluster(out, dat)
    _assert_same_results(wc, reference)
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(wc, reference)
    types, waterO, _, _ = read_results(out)
    assert types == reference.water_type
    assert np.array_equal(waterO, reference.waterO)


@pytest.mark.parametrize("first_line", ["", "#waters 1", "# other comment"])
def test_restart_from_data_file_of_earlier_versions(tmp_path, monkeypatch, first_line):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    # earlier versions saved no count of waters, so every water read is kept,
    # also one written after the checkpoint
    np.savetxt(dat, np.loadtxt(dat), header=first_line, comments="")
    with open(out, "a") as f:
        f.write("FCW 0 0 0 1 0 0 0 1 0\n")
    saved = read_results(out)[0]
    assert len(saved) == 2
    wc = WaterClustering(30)
    wc.restart_cluster(out, dat)
    assert wc.water_type == saved + reference.water_type[1:]


@pytest.mark.parametrize("stale", [False, True])
def test_restart_after_a_crash_before_the_first_water(tmp_path, monkeypatch, stale):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    if stale:
        # the files of a finished run of the same names
        WaterClustering(30, output_file=out, restart_data_file=dat).run(*data)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_add_water_solutions", _crash)
        with pytest.raises(_SimulatedCrashError):
            wc.multi_stage_reclustering(*data)
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(wc, reference)


def _other_rows():
    rows = _four_sites()
    rows[0] = rows[0] + 100
    return rows


@functools.cache
def _other_reference():
    reference = WaterClustering(30)
    reference.quick_multi_stage_reclustering(*_other_rows())
    return reference


def _earlier_pair(monkeypatch, out, dat, header):
    """Files of a QMSRC run of other rows that stopped before its first water.

    The data file starts as this version writes it ("check"), as it did before
    the check ("no check"), or as released versions wrote it ("no header").
    """
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_add_water_solutions", _crash)
        with pytest.raises(_SimulatedCrashError):
            wc.quick_multi_stage_reclustering(*_other_rows())
    first, rest = Path(dat).read_text().split("\n", 1)
    if header == "no check":
        rest = f"{first.split(' check ')[0]}\n{rest}"
    elif header == "check":
        rest = f"{first}\n{rest}"
    Path(dat).write_text(rest)
    return {name: Path(name).read_bytes() for name in (out, dat)}


def _fail(*args, **kwargs):
    raise OSError(errno.EIO, "injected")


def _failing_for_results_file(real):
    # fails for the results file, which goes after the data file
    def failing(*args, **kwargs):
        if any(str(getattr(a, "name", a)).endswith("results.dat.tmp") for a in args):
            _fail()
        return real(*args, **kwargs)

    return failing


@pytest.mark.parametrize("earlier", ["check", "no header"])
@pytest.mark.parametrize("new", ["run", "restart"])
@pytest.mark.parametrize("failure", ["results", "data", "fsync", "mode", "rename"])
def test_failing_first_checkpoint_keeps_the_earlier_files(
    tmp_path, monkeypatch, earlier, new, failure
):
    # a run, or a restart of these files, fails writing a file of its first
    # checkpoint, syncing it, setting its mode, or renaming the first one
    out, dat = _checkpointed_files(tmp_path)
    files = _earlier_pair(monkeypatch, out, dat, earlier)
    if new == "run":
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        start = functools.partial(wc.multi_stage_reclustering, *_four_sites())
    else:
        start = functools.partial(
            WaterClustering.create_from_files_and_restart, out, dat
        )
    with monkeypatch.context() as m:
        m.setattr(
            *{
                "results": (builtins, "open"),
                "data": (np, "savetxt"),
                "fsync": (os, "fsync"),
                "mode": (shutil, "copymode"),
                "rename": (os, "replace"),
            }[failure],
            {
                "results": _failing_for_results_file(open),
                "fsync": _failing_for_results_file(os.fsync),
                "mode": _failing_for_results_file(shutil.copymode),
            }.get(failure, _fail),
        )
        with pytest.raises(OSError, match="injected"):
            start()
    assert {name: Path(name).read_bytes() for name in files} == files
    assert sorted(os.listdir(tmp_path)) == ["data.dat", "results.dat"]
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, _other_reference())


@pytest.mark.parametrize("earlier", ["check", "no check", "no header"])
@pytest.mark.parametrize("new", ["run", "restart"])
def test_first_checkpoint_stopped_between_its_renames(
    tmp_path, monkeypatch, earlier, new
):
    # a run, or a restart of other files, saving to the names of an earlier
    # run's files, stops once one of its files has replaced an earlier one
    out, dat = _checkpointed_files(tmp_path)
    _earlier_pair(monkeypatch, out, dat, earlier)
    other = [str(tmp_path / name) for name in ("other_results.dat", "other_data.dat")]
    if new == "restart":
        wc = WaterClustering(30, output_file=other[0], restart_data_file=other[1])
        _run_until_first_checkpoint(
            monkeypatch, wc.multi_stage_reclustering, *_four_sites()
        )
    replace, renamed = os.replace, []

    def stopping_replace(src, dst):
        if dst in (out, dat):
            renamed.append(dst)
            if len(renamed) == 2:
                raise _SimulatedCrashError
        replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", stopping_replace)
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        if new == "run":
            start = functools.partial(wc.multi_stage_reclustering, *_four_sites())
        else:
            start = functools.partial(wc.restart_cluster, *other)
        with pytest.raises(_SimulatedCrashError):
            start()
    # the data file goes first, whatever the earlier one
    assert renamed[0] == dat
    # files of two runs
    with pytest.raises(ValueError, match="are not of one run"):
        WaterClustering.create_from_files_and_restart(out, dat)


def test_files_of_two_runs_with_as_many_waters_are_rejected(tmp_path, monkeypatch):
    pairs = []
    for k, rows in enumerate([_four_sites(), _other_rows()]):
        pair = [str(tmp_path / f"{name}{k}.dat") for name in ("results", "data")]
        wc = WaterClustering(30, output_file=pair[0], restart_data_file=pair[1])
        _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *rows)
        pairs.append(pair)
    (out, _), (_, dat) = pairs
    # both hold one water and go on from the same place, with other waters
    headers = [Path(pair[1]).read_text().split(" check ")[0] for pair in pairs]
    assert headers[0] == headers[1] == "# waters 1 next FCW 0"
    with pytest.raises(ValueError, match="or first 1 waters than"):
        WaterClustering.create_from_files_and_restart(out, dat)


def _finished_pair(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(
        30, plotreach=True, plotend=True, output_file=out, restart_data_file=dat
    )
    wc.multi_stage_reclustering(*_four_sites())
    assert len(wc.water_type) == 8
    return out, dat, wc


def _edit_token(path, line, token, edit):
    lines = Path(path).read_text().split("\n")
    tokens = lines[line].split()
    tokens[token] = edit(tokens[token])
    lines[line] = " ".join(tokens)
    Path(path).write_text("\n".join(lines))


def _moved(token):
    return str(float(token) + 0.5)


@pytest.mark.parametrize(
    ("edited", "line", "token", "edit"),
    [
        # an option the waters depend on, any one water, the water type, the
        # hydrogens; in the data file the scan position, count and check
        ("results", 0, 0, lambda t: "31"),
        ("results", 6, 0, lambda t: "0.81"),
        ("results", 20, 1, lambda t: "0.002"),
        ("results", 27, 1, _moved),
        ("results", 31, 2, _moved),
        ("results", -2, 3, _moved),
        ("results", 31, 6, _moved),
        ("results", 31, 0, lambda t: "FCW"),
        ("data", 0, 3, lambda t: "next FCW 0"),
        ("data", 0, 2, lambda t: "7"),
        ("data", 0, 5, lambda t: t[:-1] + ("1" if t[-1] == "0" else "0")),
    ],
)
def test_restart_rejects_files_edited_where_the_check_depends(
    tmp_path, edited, line, token, edit
):
    out, dat, _ = _finished_pair(tmp_path)
    assert re.fullmatch(r"# waters 8 finished check [0-9a-f]{16}\n", _head(dat))
    _edit_token({"results": out, "data": dat}[edited], line, token, edit)
    with pytest.raises(ValueError, match="were edited or are not of one run"):
        WaterClustering.create_from_files_and_restart(out, dat)


@pytest.mark.parametrize(
    "edit",
    [
        lambda lines: [*lines[:21], "2", "1", *lines[23:]],
        lambda lines: [
            *lines[:3],
            "True ",
            *lines[4:6],
            "8e-1",
            "True ",
            *lines[8:25],
            "True ",
            "True ",
            *lines[27:],
        ],
        lambda lines: [line + "\r" for line in lines[:-1]] + [""],
        lambda lines: lines[:-1],
    ],
    ids=["njobs and verbose", "written otherwise", "CRLF", "no final newline"],
)
def test_restart_accepts_files_edited_where_the_check_does_not_depend(tmp_path, edit):
    out, dat, wc = _finished_pair(tmp_path)
    Path(out).write_bytes("\n".join(edit(Path(out).read_text().split("\n"))).encode())
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, wc)
    flags = ("restart_after_find", "normalize_orientations", "plotreach", "plotend")
    assert [getattr(restarted, flag) for flag in flags] == [True] * 4


def _head(path):
    with open(path) as f:
        return f.readline()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method", _RUN_METHODS)
def test_restart_of_a_run_of_float32_or_float64_rows(
    tmp_path, monkeypatch, method, dtype
):
    # as get_orientations_from_positions gives them, in the dtype of the positions
    Odata, H1, H2 = _four_sites()
    coordsH = np.empty((2 * len(Odata), 3))
    coordsH[::2], coordsH[1::2] = Odata + H1, Odata + H2
    data = get_orientations_from_positions(Odata.astype(dtype), coordsH.astype(dtype))
    assert {a.dtype for a in data} == {np.dtype(dtype)}
    reference = WaterClustering(30)
    getattr(reference, method)(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, getattr(wc, method), *data)
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    # the rows read back are float64, so float32 waters are equal to its precision
    assert restarted.water_type == reference.water_type
    npt.assert_allclose(restarted.waterO, reference.waterO, rtol=0, atol=1e-5)


def test_restart_of_a_run_with_other_numpy_print_options(tmp_path, monkeypatch):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with np.printoptions(legacy="1.13"):
        _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, reference)


@pytest.mark.parametrize("value", [1, 0, None])
def test_restart_of_a_run_given_flags_that_are_not_bools(tmp_path, monkeypatch, value):
    data = _four_sites()
    flags = ("restart_after_found", "normalize_orientations", "plotreach", "plotend")
    options = dict.fromkeys(flags, value)
    reference = WaterClustering(30, **options)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat, **options)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, reference)
    # read back with the meaning they had
    flags = ("restart_after_find", "normalize_orientations", "plotreach", "plotend")
    assert [getattr(restarted, flag) for flag in flags] == [bool(value)] * 4


@pytest.mark.parametrize("named", ["as read", "relative", "through a link"])
def test_restart_of_an_earlier_pair_stopped_between_its_first_renames(
    tmp_path, monkeypatch, named
):
    # its results file holds a flag given as 1, as earlier versions wrote it, and
    # its data file counts the waters without a check; a restart writes False
    data = _four_sites()
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    lines = Path(out).read_text().split("\n")
    Path(out).write_text("\n".join([*lines[:3], "1", *lines[4:]]))
    first, rest = Path(dat).read_text().split("\n", 1)
    Path(dat).write_text(f"{first.split(' check ')[0]}\n{rest}")
    copies = [str(tmp_path / name) for name in ("copy.dat", "copy_data.dat")]
    for name, copied in zip((out, dat), copies, strict=True):
        shutil.copyfile(name, copied)
    reference = WaterClustering.create_from_files_and_restart(*copies)
    # the restart saves to the data file it reads, named as given here
    monkeypatch.chdir(tmp_path)
    if named == "through a link":
        try:
            Path("link.dat").symlink_to("data.dat")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported")
    data_file = {"relative": "data.dat", "through a link": "link.dat"}.get(named, dat)
    wc = WaterClustering(30, output_file=out, restart_data_file=data_file)
    replace, renamed = os.replace, []

    def stopping_replace(src, dst):
        renamed.append(dst)
        if len(renamed) == 2:
            raise _SimulatedCrashError
        replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", stopping_replace)
        with pytest.raises(_SimulatedCrashError):
            wc.restart_cluster(out, dat)
    # the results file went first, and the data file it reads takes it
    assert renamed[0] == out
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, reference)


def test_restart_of_a_run_given_njobs_none_and_bools_for_verbose_and_debug(
    tmp_path, monkeypatch
):
    data = _four_sites()
    options = {"njobs": None, "verbose": True, "debugO": False, "debugH": False}
    reference = WaterClustering(30, **options)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat, **options)
    _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, reference)
    read = (restarted.njobs, restarted.verbose, restarted.debugO, restarted.debugH)
    assert read == (None, 1, 0, 0)


@pytest.mark.parametrize(
    ("given", "saved"),
    [
        ((True, 2, 2, 2), ["1", "2", "2", "2"]),
        ((None, True, True, False), ["None", "1", "1", "0"]),
    ],
)
def test_njobs_verbose_and_debug_are_saved_as_integers(tmp_path, given, saved):
    path = str(tmp_path / "results.dat")
    options = dict(zip(("njobs", "verbose", "debugO", "debugH"), given, strict=True))
    WaterClustering(30, **options).save_results(path)
    assert Path(path).read_text().split("\n")[21:25] == saved


@pytest.mark.parametrize(
    ("lines", "read"),
    [
        # as earlier versions saved bools given for them
        (["True", "True", "False", "False"], (1, 1, 0, 0)),
        ([" None ", "2", "-1", "0"], (None, 2, -1, 0)),
    ],
)
def test_njobs_verbose_and_debug_lines_are_read_back(tmp_path, lines, read):
    path = str(tmp_path / "results.dat")
    WaterClustering(30).save_results(path)
    text = Path(path).read_text().split("\n")
    Path(path).write_text("\n".join([*text[:21], *lines, *text[25:]]))
    wc = WaterClustering.create_from_file(path)
    assert (wc.njobs, wc.verbose, wc.debugO, wc.debugH) == read


@pytest.mark.parametrize("taken_otherwise", ["", " digest 0123456789abcdef"])
def test_restart_from_data_file_without_check(tmp_path, monkeypatch, taken_otherwise):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    # as this version wrote it before the check, without or with a digest taken
    # otherwise; a water past the count is dropped and found again
    first, rest = Path(dat).read_text().split("\n", 1)
    Path(dat).write_text(f"{first.split(' check ')[0]}{taken_otherwise}\n{rest}")
    with open(out, "a") as f:
        f.write("FCW 0 0 0 1 0 0 0 1 0\n")
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, reference)


def test_data_file_saved_without_results_file(tmp_path, monkeypatch):
    # it counts the waters found, which only save_results writes to a results file
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    other, saved = str(tmp_path / "other.dat"), str(tmp_path / "saved.dat")
    wc = WaterClustering(30, restart_data_file=other)
    wc.multi_stage_reclustering(*data)
    wc.save_results(saved)
    restarted = WaterClustering.create_from_files_and_restart(saved, other)
    _assert_same_results(restarted, reference)
    # a restart saving its data file only: to another file, as a run does
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.multi_stage_reclustering, *data)
    files = {name: Path(name).read_bytes() for name in (out, dat)}
    wc = WaterClustering(30, restart_data_file=other)
    wc.restart_cluster(out, dat)
    _assert_same_results(wc, reference)
    with pytest.raises(ValueError, match="fewer than the 8"):
        WaterClustering.create_from_files_and_restart(out, other)
    wc.save_results(saved)
    restarted = WaterClustering.create_from_files_and_restart(saved, other)
    _assert_same_results(restarted, reference)
    assert {name: Path(name).read_bytes() for name in files} == files


@pytest.mark.parametrize(
    "target",
    [
        "data",
        "results",
        "results, with output_file",
        "relative",
        "link",
        "read relative",
        "read through links",
        "results read through a link, with output_file",
        "missing",
    ],
)
def test_restart_saving_its_data_over_a_file_it_reads_is_refused(
    tmp_path, monkeypatch, target
):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(
        monkeypatch, wc.multi_stage_reclustering, *_four_sites()
    )
    monkeypatch.chdir(tmp_path)
    if "link" in target:
        try:
            for name in ("results", "data"):
                Path(f"link_{name}.dat").symlink_to(f"{name}.dat")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported")
    # the files read, as given to restart_cluster
    read = {
        "read relative": ("results.dat", "data.dat"),
        "read through links": ("link_results.dat", "link_data.dat"),
        "results read through a link, with output_file": ("link_results.dat", dat),
        # refused before the files are read
        "missing": (str(tmp_path / "missing.dat"), str(tmp_path / "missing_data.dat")),
    }.get(target, (out, dat))
    names = {"relative": "data.dat", "link": "link_data.dat", "missing": read[1]}
    wc = WaterClustering(
        30,
        output_file=str(tmp_path / "other.dat") if "output_file" in target else None,
        restart_data_file=out if "results" in target else names.get(target, dat),
    )
    files = {name: path.read_bytes() for name, path in _files(tmp_path)}
    before = _state(wc)
    with pytest.raises(ValueError, match="is a file this restart reads"):
        wc.restart_cluster(*read)
    _assert_state(wc, before)
    assert {name: path.read_bytes() for name, path in _files(tmp_path)} == files


def _files(directory):
    return sorted((path.name, path) for path in directory.iterdir() if path.is_file())


@pytest.mark.parametrize("clash", ["same", "data_tmp", "results_tmp", "link"])
def test_file_names_that_clash_are_rejected(tmp_path, clash):
    out, dat = _checkpointed_files(tmp_path)
    if clash == "same":
        dat = out
    elif clash == "data_tmp":
        dat = f"{out}.tmp"
    elif clash == "results_tmp":
        out = f"{dat}.tmp"
    else:
        try:
            Path(dat).symlink_to("results.dat")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported")
    listed = os.listdir(tmp_path)
    match = "must be two files, neither named as the other with .tmp appended"
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with pytest.raises(ValueError, match=match):
        wc.multi_stage_reclustering(*_four_sites())
    with pytest.raises(ValueError, match=match):
        WaterClustering.create_from_files_and_restart(out, dat)
    assert os.listdir(tmp_path) == listed


def test_files_are_synced_before_they_are_renamed(tmp_path, monkeypatch):
    out, dat = _checkpointed_files(tmp_path)
    synced, renamed = {}, []
    fsync, replace = os.fsync, os.replace

    def recording_fsync(fd):
        stat = os.fstat(fd if isinstance(fd, int) else fd.fileno())
        synced[stat.st_ino] = stat.st_size
        fsync(fd)

    def checking_replace(src, dst):
        stat = os.stat(src)
        assert synced.pop(stat.st_ino, None) == stat.st_size
        renamed.append(dst)
        replace(src, dst)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "replace", checking_replace)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    wc.multi_stage_reclustering(*_four_sites())
    assert renamed.count(out) > 1
    assert renamed.count(dat) > 2


def test_files_left_by_a_killed_run_are_replaced(tmp_path, monkeypatch):
    # a run killed while writing leaves its .tmp files: they are never read, and
    # a run or restart saving to the same names writes over them
    data = _four_sites()
    reference = WaterClustering(30)
    reference.multi_stage_reclustering(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    runs = [
        functools.partial(wc.multi_stage_reclustering, *data),
        functools.partial(WaterClustering.create_from_files_and_restart, out, dat),
    ]
    for run in runs:
        for name in (out, dat):
            Path(f"{name}.tmp").write_text("FCW 1 2\n")
        # stopped once its first checkpoint is written
        with monkeypatch.context() as m:
            m.setattr(WaterClustering, "_add_water_solutions", _crash)
            with pytest.raises(_SimulatedCrashError):
                run()
        assert sorted(os.listdir(tmp_path)) == ["data.dat", "results.dat"]
        assert read_results(out)[0] == []
        assert Path(dat).read_text().startswith("# waters 0 next FCW 0 check ")
    restarted = WaterClustering.create_from_files_and_restart(out, dat)
    _assert_same_results(restarted, reference)


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_checkpoint_records_where_the_run_goes_on(tmp_path, monkeypatch, method):
    # after a water found with min_samples[k], MSRC goes on from the first
    # min_samples and the others from min_samples[k + 1], whatever the rows
    out, dat = _checkpointed_files(tmp_path)
    fitted, checkpoints = [], []
    fit = WaterClustering._fit_hdbscan

    def recording_fit(self, Odata, min_samples, *args):
        fitted.append(min_samples)
        return fit(self, Odata, min_samples, *args)

    def recording_checkpoint(self, *args):
        _save_intermediate_data(self, *args)
        with open(dat) as f:
            header = f.readline().split()
        checkpoints.append((header[3:6], self.water_type[-1:], fitted[-1:]))

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_fit_hdbscan", recording_fit)
        m.setattr(WaterClustering, "_save_intermediate_data", recording_checkpoint)
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        getattr(wc, method)(*_four_sites(), clustering_algorithm="HDBSCAN")
    # the first as the scan starts, then one after each clustering that found
    # waters and one finished
    assert len(checkpoints) > 4
    for scan, water_type, min_samples in checkpoints[1:-1]:
        k = wc.min_samples.index(min_samples[0])
        next_k = 0 if method == "multi_stage_reclustering" else k + 1
        assert scan == ["next", water_type[0], str(next_k)]


def test_restart_goes_on_from_the_recorded_min_samples(tmp_path, monkeypatch):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_add_water_solutions", _crash)
        with pytest.raises(_SimulatedCrashError):
            wc.single_clustering(*_four_sites(), clustering_algorithm="HDBSCAN")
    # past its one min_samples, no FCW scan is left
    first, rest = Path(dat).read_text().split("\n", 1)
    assert first.startswith("# waters 0 next FCW 0 check ")
    lines = Path(out).read_text().splitlines()
    digest = water_clustering._digest(lines, 0, "next FCW 1")
    Path(dat).write_text(f"# waters 0 next FCW 1 check {digest}\n{rest}")
    wc = WaterClustering.create_from_files_and_restart(out, dat)
    assert wc.water_type
    assert "FCW" not in wc.water_type


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _sites_and_noise(seed):
    """1 to 5 sites, FCW or random orientations, and uniform noise in a 12 A box."""
    rng = np.random.default_rng(seed)
    angle = np.deg2rad(WATER_ANGLE_DEG)

    def orientations(fcw, n):
        if fcw:
            jitter = rng.normal(scale=0.03, size=(2, n, 3))
            h1 = _unit(np.array([1.0, 0, 0]) + jitter[0])
            return h1, _unit(np.array([np.cos(angle), np.sin(angle), 0]) + jitter[1])
        h1 = _unit(rng.normal(size=(n, 3)))
        t = _unit(np.cross(h1, rng.normal(size=(n, 3))))
        return h1, np.cos(angle) * h1 + np.sin(angle) * t

    rows = []
    for _ in range(rng.integers(1, 6)):
        n = int(rng.integers(22, 31))
        centre = rng.uniform(0, 12, size=3)
        Odata = centre + rng.normal(scale=rng.choice([0.1, 0.3, 0.5]), size=(n, 3))
        rows.append((Odata, *orientations(rng.random() < 0.6, n)))
    n = int(rng.choice([0, 3, 10, 20, 26, 28, 40, 80, 150]))
    Odata = rng.uniform(0, 12, size=(n, 3))
    rows.append((Odata, *orientations(False, n)))
    return [np.vstack(arrays) for arrays in zip(*rows, strict=True)]


@pytest.mark.parametrize("method", _RUN_METHODS)
def test_restart_from_any_checkpoint_ends_as_the_run(tmp_path, monkeypatch, method):
    # a set on which scanning the rows left again from the first water type and
    # min_samples finds other waters
    data = _sites_and_noise(28)
    out, dat = _checkpointed_files(tmp_path)
    checkpoints = []

    def kept_checkpoint(self, *args):
        _save_intermediate_data(self, *args)
        checkpoints.append([Path(name).read_text() for name in (out, dat)])

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", kept_checkpoint)
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        getattr(wc, method)(*data, clustering_algorithm="HDBSCAN")
    # the first as the scan starts, then one after each water found and one of
    # the finished run, from which a restart adds nothing
    assert len(checkpoints) >= 2
    restart = functools.partial(WaterClustering.create_from_files_and_restart, out, dat)
    for files, interrupted in itertools.product(checkpoints, [False, True]):
        for name, text in zip((out, dat), files, strict=True):
            Path(name).write_text(text)
        if interrupted:
            # a restart that stops at its own first checkpoint, before any water
            with monkeypatch.context() as m:
                m.setattr(WaterClustering, "_add_water_solutions", _crash)
                try:
                    restart()
                except _SimulatedCrashError:
                    pass
        _assert_same_results(restart(), wc)


def test_hdbscan_gpu_gets_rows_in_one_order(monkeypatch):
    fitted = []

    def cuml_stub(*, output_type, **params):
        # sklearn stands in for cuML, whose min_samples excludes the point itself
        clust = HDBSCAN(
            **{**params, "min_samples": params["min_samples"] + 1}, copy=True
        )
        fit = clust.fit

        def recording_fit(X):
            fitted.append(X)
            return fit(X)

        clust.fit = recording_fit
        return clust

    monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", cuml_stub)
    data = _four_sites()
    runs = []
    for rows in (data, _permuted(data, 0)):
        fitted.clear()
        wc = WaterClustering(30, clustering_algorithm="HDBSCAN_GPU")
        wc.single_clustering(*rows)
        runs.append((list(fitted), wc))
    (fits, reference), (permuted_fits, wc) = runs
    assert len(reference.water_type) > 0
    assert len(fits) == len(permuted_fits) > 0
    for X, permuted_X in zip(fits, permuted_fits, strict=True):
        assert np.array_equal(X, permuted_X)
    _assert_same_results(wc, reference)


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
def test_rows_with_the_same_oxygen_in_any_order(algorithm):
    # pairs of rows share their oxygen and differ in their hydrogens, so only
    # the hydrogens put them in one order
    Odata, H1, H2 = _four_sites()
    Odata = Odata.reshape(N_SNAPSHOTS, -1, 3)
    Odata[1::2] = Odata[0::2]
    data = [Odata.reshape(-1, 3), H1, H2]
    runs = []
    for seed in (None, 0, 1):
        rows = data if seed is None else _permuted(data, seed)
        wc = WaterClustering(30, clustering_algorithm=algorithm)
        wc.multi_stage_reclustering(*rows)
        runs.append(wc)
    assert set(runs[0].water_type) == {"FCW", "HCW", "WCW"}
    for wc in runs[1:]:
        _assert_same_results(wc, runs[0])


def test_rows_are_sorted_by_oxygen_then_hydrogens(tmp_path):
    # the rows left once the site is found, in the order they are saved in: by
    # oxygen x, y, z, then H1 x, y, z, then H2 x, y, z; each row first differs
    # from the one above at one key, and a later key orders them the other way
    left = np.array(
        [
            [50, 0, 0, 0, 0, 1, 0, 0, 1],
            [50, 0, 0, 0, 0, 1, 0, 1, 0],
            [50, 0, 0, 0, 0, 1, 1, 0, 0],
            [50, 0, 0, 0, 1, 0, 0, 0, 0],
            [50, 0, 0, 1, 0, 0, 0, 0, 0],
            [50, 0, 1, 0, 0, 0, 0, 0, 0],
            [50, 1, 0, 0, 0, 0, 0, 0, 0],
            [51, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    Odata, H1, H2, _ = _fcw_sites(1)
    rows = np.vstack([np.c_[Odata, H1, H2], left[::-1]])
    dat = str(tmp_path / "data.dat")
    wc = WaterClustering(30, restart_data_file=dat)
    wc.single_clustering(rows[:, :3], rows[:, 3:6], rows[:, 6:])
    assert wc.water_type == ["FCW"]
    npt.assert_array_equal(np.loadtxt(dat), left)


def test_signed_zeros_do_not_change_the_restart_data_file(tmp_path):
    # the two rows left once the site is found differ only in the sign of a
    # zero, which the sort takes as equal
    left = np.array([[50, 0, 0, 1, 0, 0, 0, 1, 0], [50, -0.0, 0, 1, 0, 0, 0, 1, 0]])
    Odata, H1, H2, _ = _fcw_sites(1)
    rows = np.vstack([np.c_[Odata, H1, H2], left])
    runs, files = [], []
    # the same numbers in the other order, every zero negative
    for k, given in enumerate((rows, np.where(rows == 0, -0.0, rows)[::-1])):
        before = given.copy()
        dat = tmp_path / f"data{k}.dat"
        wc = WaterClustering(30, restart_data_file=str(dat))
        wc.single_clustering(given[:, :3], given[:, 3:6], given[:, 6:])
        assert given.tobytes() == before.tobytes()
        runs.append(wc)
        files.append(dat.read_bytes())
    assert runs[0].water_type == ["FCW"]
    _assert_same_results(runs[1], runs[0])
    assert files[0] == files[1]
