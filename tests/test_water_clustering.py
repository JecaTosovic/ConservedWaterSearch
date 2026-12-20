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

_PROCEDURES = ["SC", "MSRC", "QMSRC"]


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
    water_types = ["onlyO"]
    wc = WaterClustering(
        10,
        clustering_algorithm=ca,
        water_types_to_find=water_types,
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
    wc = WaterClustering(10, clustering_algorithm=ca, water_types_to_find="onlyO")
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        wc._save_clustering_options(f.name)
        newWC = WaterClustering.create_from_file(f.name)
        assert newWC.__dict__ == wc.__dict__


def test_create_from_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="output file not found"):
        WaterClustering.create_from_file(str(tmp_path / "nonexistent.dat"))


def test_restart_onlyO_from_data_file_of_earlier_versions(tmp_path):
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
    wc = WaterClustering.restart(dat, out)
    assert wc.water_type == ["O_clust"] * 4
    assert wc.waterH1 == wc.waterH2 == []
    npt.assert_array_equal(wc.waterO[:2], [np.zeros(3), [0.0, 0.0, 10.0]])
    # each site found with all of its oxygens
    npt.assert_allclose(
        sorted(wc.waterO[2:], key=lambda o: o[1]),
        [Odata[0::2].mean(axis=0), Odata[1::2].mean(axis=0)],
    )


def test_restart_reads_options_of_earlier_versions(tmp_path):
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
    newWC = WaterClustering.restart(dat, res)
    # the options are read back from the results file
    assert newWC.nsnaps == 10
    assert newWC.clustering_procedure == "MSRC"
    assert newWC.clustering_algorithm == "OPTICS"
    assert newWC.water_types_to_find == ("FCW", "HCW", "WCW")
    assert newWC.min_samples == [8, 5]
    assert newWC.xis == (0.2,)
    assert newWC.numbpct_oxygen == 0.7
    # so are the waters, and none is added
    assert newWC.water_type == ["FCW", "HCW"]
    for attr in ("waterO", "waterH1", "waterH2"):
        npt.assert_allclose(getattr(newWC, attr), getattr(wc, attr))


def test_restart_reads_back_the_options(tmp_path, monkeypatch, water_clustering_data):
    Opos, Hpos, centers = water_clustering_data
    Odata, H1, H2 = get_orientations_from_positions(Opos, Hpos)
    reference = WaterClustering(12, clustering_algorithm="OPTICS")
    reference.run(Odata, H1, H2)
    assert reference.water_type == ["FCW", "FCW"]
    npt.assert_allclose(sorted(reference.waterO, key=lambda o: o[0]), centers, atol=0.1)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(
        12, clustering_algorithm="OPTICS", output_file=out, restart_data_file=dat
    )
    _run_until_first_checkpoint(monkeypatch, wc.run, Odata, H1, H2)
    saved_types, saved_O, _, _ = read_results(out)
    assert saved_types == ["FCW"]
    restarted = WaterClustering.restart(dat, out)
    # the options of the interrupted run are read back
    assert restarted.nsnaps == 12
    assert restarted.clustering_algorithm == "OPTICS"
    assert restarted.clustering_procedure == "MSRC"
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
    wc = WaterClustering(
        30,
        clustering_algorithm="OPTICS",
        water_types_to_find=["onlyO"],
        clustering_procedure="SC",
    )
    wc.run(Odata)
    assert len(wc.waterO) == 6
    assert all(wt == "O_clust" for wt in wc.water_type)


@pytest.mark.parametrize("dataset_name", sorted(DATASET_CONFIGS.keys()))
@pytest.mark.parametrize(
    ("procedure", "algorithm"),
    [
        ("SC", "OPTICS"),
        ("SC", "HDBSCAN"),
        ("MSRC", "OPTICS"),
        ("MSRC", "HDBSCAN"),
        ("QMSRC", "OPTICS"),
        ("QMSRC", "HDBSCAN"),
        ("SC", "HDBSCAN_GPU"),
        ("MSRC", "HDBSCAN_GPU"),
        ("QMSRC", "HDBSCAN_GPU"),
    ],
)
def test_clustering_all_water_types(request, dataset_name, procedure, algorithm):
    if algorithm == "HDBSCAN_GPU":
        _require_gpu()
        if (procedure, dataset_name) == ("MSRC", "set2"):
            # cuML numbers clusters differently, so waters are removed in another
            # order
            request.applymarker(
                pytest.mark.xfail(reason="MSRC depends on cluster order")
            )
    Odata, H1, H2 = _load_cluster_dataset(dataset_name)
    wc = WaterClustering(
        30, clustering_algorithm=algorithm, clustering_procedure=procedure
    )
    wc.run(Odata, H1, H2)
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
    ("procedure", "algorithm"),
    [("MSRC", "HDBSCAN"), ("SC", "HDBSCAN"), ("SC", "OPTICS")],
)
def test_scattered_sites_give_the_built_result(procedure, algorithm):
    # random scatter, which 30 snapshots cannot take, at 500 snapshots
    data, expected = generate_dataset(**SCATTERED_CONFIG)
    wc = WaterClustering(
        SCATTERED_CONFIG["n_snapshots"],
        clustering_algorithm=algorithm,
        clustering_procedure=procedure,
    )
    wc.run(*_orientations(data))
    _assert_built_result(wc, expected)


@pytest.mark.parametrize("seed", [0, 2, 3])
def test_hdbscan_msrc_finds_the_last_site_whole(seed):
    # with these seeds the plain fit took the last site left with 25 of its 30
    # oxygens, and the analysis of those split a WCW state into more waters
    data, expected = generate_dataset(seed, DATASET_CONFIGS["set1"]["sites"])
    wc = WaterClustering(30, clustering_algorithm="HDBSCAN")
    wc.run(*_orientations(data))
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
        wc = WaterClustering(
            30,
            clustering_algorithm=algorithm,
            clustering_procedure="SC",
            min_samples=30,
        )
        wc.run(Odata, H1, H2)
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
        wc.run(Odata, Odata, Odata)


def test_hdbscan_gpu_restart_with_nothing_left(tmp_path, monkeypatch):
    monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", object)
    out, dat = _checkpointed_files(tmp_path)
    saved = WaterClustering(1, clustering_algorithm="HDBSCAN_GPU")
    saved._water_type, saved._waterO = ["FCW"], [np.zeros(3)]
    saved._waterH1, saved._waterH2 = [np.ones(3)], [-np.ones(3)]
    saved.save_results(out)
    # the last water found consumed all data, and nsnaps=1 saved no grid
    np.savetxt(dat, np.ones((0, 9)))
    wc = WaterClustering.restart(dat, out)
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


# the first line of a checkpoint
_MARKER = "# ConservedWaterSearch checkpoint\n"


def _held(path):
    """The line of a checkpoint after its marker, without the rows it counts."""
    first, held = Path(path).read_text().split("\n")[:2]
    assert f"{first}\n" == _MARKER
    return re.sub(r" rows \d+", "", held)


def test_restart_keeps_all_waters_in_output_file(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    reference = WaterClustering(30)
    reference.run(Odata, H1, H2)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, Odata, H1, H2)
    n_saved = len(read_results(out)[0])
    # the restart checkpoints to the files it resumed from, then crashes again
    _run_until_first_checkpoint(monkeypatch, WaterClustering.restart, dat, out)
    assert len(read_results(out)[0]) > n_saved
    wc = WaterClustering.restart(dat, out)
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
    wc.run(Odata, H1, H2)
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
    wc = WaterClustering(
        30,
        clustering_algorithm="OPTICS",
        water_types_to_find=["onlyO"],
        clustering_procedure="SC",
        restart_data_file=str(tmp_path / "data.dat"),
    )
    wc.run(Odata, H1, H2)
    assert wc.water_type == ["O_clust"] * 6


def test_restart_onlyO_run(tmp_path, monkeypatch):
    Odata, _, _ = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(
        30, water_types_to_find=["onlyO"], output_file=out, restart_data_file=dat
    )
    _run_until_first_checkpoint(monkeypatch, wc.run, Odata)
    wc = WaterClustering.restart(dat, out)
    assert wc.waterH1 == wc.waterH2 == []
    assert [w["type"] for w in wc.water_clusters] == ["O_clust"] * 6
    final = str(tmp_path / "final.dat")
    wc.save_results(final)
    assert read_results(final)[0] == ["O_clust"] * 6


def test_new_run_discards_previous_results():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30, clustering_algorithm="OPTICS", clustering_procedure="SC")
    wc.run(Odata, H1, H2)
    first_types = list(wc.water_type)
    wc.run(Odata, H1, H2)
    assert wc.water_type == first_types
    assert len(wc.waterO) == len(wc.waterH1) == len(wc.waterH2) == len(first_types)


def test_restart_keeps_loaded_waters(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, Odata, H1, H2)
    loaded_types, loaded_O, _, _ = read_results(out)
    wc = WaterClustering.restart(dat)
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
def test_restart_with_empty_or_one_row_data(tmp_path, n_rows, onlyO):
    out, dat = _checkpointed_files(tmp_path)
    other_out = str(tmp_path / "other.dat")
    wc = _write_one_water_results(out, onlyO)
    # an empty file is what remains when the last water consumed all data
    np.savetxt(dat, np.ones((n_rows, 3 if onlyO else 9)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restarted = WaterClustering.restart(dat, out)
        # a different output file also gets all waters, from the checkpoint saved
        WaterClustering.restart(dat, other_out)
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
        WaterClustering.restart(dat, out)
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
    wc.run(*_fcw_sites(1)[:3])
    assert data_link.is_symlink()
    assert _held(data) == "# waters 1 finished"


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("earlier", ["checkpoint", "no header"])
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
        wc.run(*_fcw_sites(1)[:3])
    assert _held(dat) == "# waters 1 finished"
    assert modes == {("written", 0o710), (out, 0o640), (dat, 0o710)}
    # also a run saving a data file only
    os.chmod(dat, 0o750)
    WaterClustering(30, clustering_procedure="SC", restart_data_file=dat).run(
        *_fcw_sites(1)[:3]
    )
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
        wc.run(Odata, H1, H2)
    assert out.read_text() == "old\n"
    assert os.listdir(tmp_path) == ["results.dat"]
    # nor is a checkpoint saved, which would replace an earlier one
    dat = tmp_path / "data.dat"
    dat.write_text("earlier\n")
    wc = WaterClustering(30, output_file=str(out), restart_data_file=str(dat))
    with pytest.raises(PermissionError, match=r"results\.dat is not writable"):
        wc.run(Odata, H1, H2)
    assert dat.read_text() == "earlier\n"
    # nor a read-only data file
    out.chmod(0o644)
    dat.chmod(0o444)
    with pytest.raises(PermissionError, match=r"data\.dat is not writable"):
        wc.run(Odata, H1, H2)
    assert out.read_text() == "old\n"
    assert dat.read_text() == "earlier\n"
    assert sorted(os.listdir(tmp_path)) == ["data.dat", "results.dat"]


def _failing_open(after):
    """``open``, failing once the results file was opened ``after`` times."""
    real, opened = open, []

    def failing(file, *args, **kwargs):
        if str(file).endswith("results.dat.tmp"):
            opened.append(file)
            if len(opened) > after:
                raise OSError(errno.ENOSPC, "No space left on device", file)
        return real(file, *args, **kwargs)

    return failing


_UNWRITABLE = {
    "no directory": "is no directory",
    "under a file": "is no directory",
    "a directory": "is a directory",
    "a directory as its .tmp": "is a directory",
    "read-only": "is not writable",
    "in a read-only directory": "is not writable",
    "read-only directory": "is not writable",
    "directory not searchable": "is not writable",
    "a read-only file as its .tmp": "is not writable",
}


@pytest.mark.parametrize("failure", _UNWRITABLE)
@pytest.mark.parametrize("which", ["output_file", "restart_data_file"])
@pytest.mark.parametrize("start", ["run", "restart"])
def test_results_file_that_cannot_be_written_is_refused_first(
    tmp_path, monkeypatch, start, which, failure
):
    # either file, before anything is saved: a checkpoint an earlier run left is
    # not replaced, and the instance is left as it was
    out, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)
    earlier = str(tmp_path / "earlier.dat")
    shutil.copy(dat, earlier)
    bad = tmp_path / "bad.dat"
    if failure == "no directory":
        bad = tmp_path / "missing" / "bad.dat"
    elif failure == "under a file":
        (tmp_path / "plain").write_text("")
        bad = tmp_path / "plain" / "bad.dat"
    elif failure == "a directory":
        bad.mkdir()
    elif failure == "a directory as its .tmp":
        (tmp_path / "bad.dat.tmp").mkdir()
    elif os.name != "posix" or os.geteuid() == 0:
        pytest.skip("POSIX file modes; root may write read-only files")
    elif failure == "read-only":
        bad.write_text("old\n")
        bad.chmod(0o444)
    elif failure == "a read-only file as its .tmp":
        (tmp_path / "bad.dat.tmp").write_text("")
        (tmp_path / "bad.dat.tmp").chmod(0o444)
    elif failure == "directory not searchable":
        bad = tmp_path / "locked" / "bad.dat"
        bad.parent.mkdir()
        bad.parent.chmod(0o600)
    else:
        bad = tmp_path / "locked" / "bad.dat"
        bad.parent.mkdir()
        if failure == "in a read-only directory":
            bad.write_text("old\n")
        bad.parent.chmod(0o555)
    names = {"output_file": out, "restart_data_file": dat, which: str(bad)}
    files = {name: path.read_bytes() for name, path in _files(tmp_path)}
    wc = WaterClustering(30, **names)
    before = _state(wc)
    begin = functools.partial(wc.run, *_other_rows())
    if start == "restart":
        # from the checkpoint it saves its own over
        begin = functools.partial(
            WaterClustering.restart, names["restart_data_file"], names["output_file"]
        )
    try:
        with pytest.raises(OSError, match=_UNWRITABLE[failure]):
            begin()
    finally:
        if bad.parent.name == "locked":
            bad.parent.chmod(0o755)
    _assert_state(wc, before)
    assert {name: path.read_bytes() for name, path in _files(tmp_path)} == files


def test_failing_results_file_keeps_the_checkpoint(tmp_path, monkeypatch):
    # a full disk cannot be foreseen: the results file, output only, is saved
    # after the checkpoint, which failing to save it leaves whole, so a restart
    # from it ends as the run
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    with monkeypatch.context() as m:
        # at the third checkpoint, two waters in: its first opening of three
        m.setattr(builtins, "open", _failing_open(6))
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        with pytest.raises(OSError, match="No space left"):
            wc.run(*data)
    assert not [name for name in os.listdir(tmp_path) if name.endswith(".tmp")]
    # one checkpoint behind
    saved = read_results(out)[0]
    assert 0 < len(saved) < int(_held(dat).split()[2])
    assert saved == reference.water_type[: len(saved)]
    _assert_same_results(WaterClustering.restart(dat), reference)


@pytest.mark.parametrize("named", ["as read", "relative", "through a link", "tmp twin"])
def test_output_file_over_the_checkpoint_read_is_refused(tmp_path, monkeypatch, named):
    # it would replace the checkpoint read, which the restart saves its own over
    _, dat, reference = _mid_run_checkpoint(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    read, output_file = dat, {"relative": "data.dat", "through a link": "link.dat"}
    output_file = output_file.get(named, dat)
    if named == "through a link":
        try:
            Path("link.dat").symlink_to("data.dat")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported")
    elif named == "tmp twin":
        read = f"{dat}.tmp"
        os.rename(dat, read)
    files = {name: path.read_bytes() for name, path in _files(tmp_path)}
    match = (
        f"output_file {re.escape(repr(output_file))} and restart_data_file"
        f" {re.escape(repr(read))} must be two files"
    )
    with pytest.raises(ValueError, match=match):
        WaterClustering.restart(read, output_file)
    assert {name: path.read_bytes() for name, path in _files(tmp_path)} == files
    # an output_file of another name is taken
    other = str(tmp_path / "other.dat")
    _assert_same_results(WaterClustering.restart(read, other), reference)
    assert read_results(other)[0] == reference.water_type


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
    wc = WaterClustering(4, clustering_algorithm=algorithm)
    assert min(wc.min_samples) >= 2
    wc.run(Odata, H1, H2)


def test_sc_default_min_samples_at_least_two():
    Odata, H1, H2 = _first_snapshots(2)
    wc = WaterClustering(2, clustering_algorithm="OPTICS", clustering_procedure="SC")
    assert wc.min_samples == [2]
    wc.run(Odata, H1, H2)


def test_numpy_integer_min_samples():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30, clustering_procedure="SC", min_samples=np.int64(24))
    assert wc.min_samples == [24]
    wc.run(Odata, H1, H2)
    assert len(wc.water_type) > 0
    grid = WaterClustering(30, min_samples=np.arange(7, 29, 3)).min_samples
    assert grid == [28, 25, 22, 19, 16, 13, 10, 7]


def test_restart_with_placeholder_nsnaps(tmp_path, monkeypatch):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    out, dat = _checkpointed_files(tmp_path)
    reference = WaterClustering(30, clustering_procedure="SC")
    reference.run(Odata, H1, H2)
    wc = WaterClustering(
        30, clustering_procedure="SC", output_file=out, restart_data_file=dat
    )
    _run_until_first_checkpoint(monkeypatch, wc.run, Odata, H1, H2)
    n_saved = len(read_results(out)[0])
    # the instance a restart makes, of nsnaps=1, takes nsnaps and all other
    # options from the checkpoint
    wc = WaterClustering.restart(dat, out)
    assert wc.nsnaps == 30
    assert wc.clustering_procedure == "SC"
    assert len(wc.water_type) > n_saved
    _assert_same_results(wc, reference)
    assert read_results(out)[0] == wc.water_type


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_run_with_one_snapshot_reports_empty_grid(procedure):
    data = np.zeros((1, 3))
    wc = WaterClustering(1, clustering_procedure=procedure)
    assert wc.min_samples == []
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


@pytest.mark.parametrize("rejected", ["data", "no_cuml", "cuml_limit"])
@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_rejected_run_leaves_instance_unchanged(
    tmp_path, monkeypatch, procedure, rejected
):
    data = np.zeros((10, 3))
    out, dat = _checkpointed_files(tmp_path)
    gpu = rejected != "data"
    if gpu:
        cuml = None if rejected == "no_cuml" else object
        monkeypatch.setattr("ConservedWaterSearch.water_clustering.CUML_HDBSCAN", cuml)
    # each procedure's default min_samples for 2000 snapshots go above 1024
    wc = WaterClustering(
        2000,
        clustering_algorithm="HDBSCAN_GPU" if gpu else "OPTICS",
        clustering_procedure=procedure,
        output_file=out,
        restart_data_file=dat,
    )
    wc._water_type, wc._waterO = ["FCW"], [np.zeros(3)]
    wc._waterH1, wc._waterH2 = [np.ones(3)], [-np.ones(3)]
    wc.save_results(out)
    np.savetxt(dat, np.ones((3, 9)))
    files = [(tmp_path / name).read_bytes() for name in ("results.dat", "data.dat")]
    before = _state(wc)
    H1, error, match = data, ValueError, "min_samples up to 1024"
    if rejected == "data":
        H1, match = np.zeros((9, 3)), "same length"
    elif rejected == "no_cuml":
        error, match = ImportError, "requires cuML"
    with pytest.raises(error, match=match):
        wc.run(data, H1, data)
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
    assert WaterClustering.restart(dat, out).water_type == ["FCW"]
    np.savetxt(dat, np.ones((1, 9)))
    files = [Path(name).read_bytes() for name in (out, dat)]
    with pytest.raises(ValueError, match="no min_samples of 2 or more to cluster"):
        WaterClustering.restart(dat, out)
    assert [Path(name).read_bytes() for name in (out, dat)] == files
    data = np.ones((1, 3))
    with pytest.raises(ValueError, match="no min_samples of 2 or more to cluster"):
        saved.run(data, data, data)
    assert saved.water_type == ["FCW"]


def test_sc_min_samples_given_checked_against_nsnaps():
    with pytest.raises(ValueError, match="min_samples must be between 2 and nsnaps=1"):
        WaterClustering(1, clustering_procedure="SC", min_samples=2)


def test_sc_default_min_samples_kept_in_range():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    wc = WaterClustering(30, numbpct_oxygen=1.2, clustering_procedure="SC")
    # numbpct_oxygen * nsnaps = 36, so no cluster can pass the size check
    assert wc.min_samples == [30]
    wc.run(Odata, H1, H2)
    assert wc.water_type == []
    with pytest.raises(ValueError, match="between 2 and nsnaps=30, got 36"):
        WaterClustering(30, clustering_procedure="SC", min_samples=36)


def test_constructor_accepts_iterable_min_samples():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    results = []
    for min_samples in (range(24, 31), list(range(24, 31))):
        wc = WaterClustering(
            30,
            min_samples=min_samples,
            clustering_algorithm="HDBSCAN",
            clustering_procedure="MSRC",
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
        nsnaps,
        clustering_algorithm=algorithm,
        clustering_procedure="MSRC" if restart else "QMSRC",
    )._save_clustering_options(path)
    with open(path) as f:
        lines = f.read().splitlines()
    lines[4] = min_samples_line
    if xis_line is not None:
        lines[5] = xis_line
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def test_restart_from_file_with_min_samples_below_two(tmp_path):
    Odata, H1, H2 = _first_snapshots(4)
    out, dat = _checkpointed_files(tmp_path)
    _write_options(out, 4, "OPTICS", "4 3 2 1", restart=True)
    np.savetxt(dat, np.c_[Odata, H1, H2])
    wc = WaterClustering.restart(dat, out)
    reference = WaterClustering(4, clustering_algorithm="OPTICS")
    reference.run(Odata, H1, H2)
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


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_run_accepts_single_water_type_string(procedure):
    Odata, _, _ = _load_cluster_dataset("set2")
    wc = WaterClustering(
        30, water_types_to_find="onlyO", clustering_procedure=procedure
    )
    assert wc.water_types_to_find == ("onlyO",)
    wc.run(Odata)
    assert wc.water_type == ["O_clust"] * 6


def test_run_accepts_lists():
    Odata, H1, H2 = _load_cluster_dataset("set2")
    reference = WaterClustering(30, clustering_procedure="SC")
    reference.run(Odata, H1, H2)
    wc = WaterClustering(30, clustering_procedure="SC")
    wc.run(Odata.tolist(), H1.tolist(), H2.tolist())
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
        ({"water_types_to_find": ["XCW"]}, ValueError, "water_types_to_find supports"),
        ({"water_types_to_find": "XCW"}, ValueError, "water_types_to_find supports"),
        ({"water_types_to_find": ["onlyO", "FCW"]}, ValueError, "onlyO cannot"),
        ({"xis": [1]}, TypeError, "xis must contain floats"),
        ({"xis": 1}, TypeError, "xis must contain floats"),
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
        ({"min_samples": 5.0}, TypeError, "min_samples must be an integer or an"),
        ({"clustering_procedure": "msrc"}, ValueError, "clustering_procedure must be"),
        ({"clustering_procedure": True}, ValueError, "clustering_procedure must be"),
        (
            {"clustering_procedure": "SC", "min_samples": [5, 6]},
            ValueError,
            r"SC takes one min_samples and one xi, got min_samples=\[6, 5\]",
        ),
        (
            {"clustering_procedure": "SC", "xis": (0.1, 0.05)},
            ValueError,
            r"SC takes one min_samples and one xi, .* xis=\(0.1, 0.05\)",
        ),
    ],
)
def test_constructor_rejects_invalid_options(kwargs, error, match):
    with pytest.raises(error, match=match):
        WaterClustering(10, **kwargs)


@pytest.mark.parametrize(
    ("min_samples", "xis"), [(5, 0.07), ([5], [0.07]), (np.int64(5), (0.07,))]
)
def test_sc_takes_one_value_alone_or_in_a_sequence(min_samples, xis):
    wc = WaterClustering(
        10, clustering_procedure="SC", min_samples=min_samples, xis=xis
    )
    assert (wc.min_samples, list(wc.xis)) == ([5], [0.07])


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_procedure_defaults(procedure):
    wc = WaterClustering(30, clustering_procedure=procedure)
    single = procedure == "SC"
    assert wc.clustering_procedure == procedure
    # the scan starts again after each water found in MSRC only
    assert wc.restart_after_find == (procedure == "MSRC")
    # SC: numbpct_oxygen * nsnaps and 0.05; else every integer from nsnaps down
    # to a quarter of it, and eight xis
    assert wc.min_samples == ([24] if single else list(range(30, 6, -1)))
    assert list(wc.xis) == (
        [0.05] if single else [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05]
    )
    assert wc.clustering_algorithm == "HDBSCAN"
    assert list(wc.water_types_to_find) == ["FCW", "HCW", "WCW"]


def test_default_procedure_is_msrc():
    wc = WaterClustering(30)
    assert (wc.clustering_procedure, wc.restart_after_find) == ("MSRC", True)


def test_options_given_are_copied():
    given = {
        "xis": [0.2, 0.03],
        "min_samples": [30, 25],
        "water_types_to_find": ["FCW"],
        "xiFCW": [0.03],
        "xiHCW": [0.05, 0.01],
        "xiWCW": [0.05, 0.001],
    }
    wc = WaterClustering(30, clustering_algorithm="OPTICS", **given)
    reference = WaterClustering(
        30, clustering_algorithm="OPTICS", **copy.deepcopy(given)
    )
    # values the run would refuse, or that would change what it finds
    for values, value in zip(
        given.values(), [5.0, 1, "WCW", 0.9, 0.9, 0.9], strict=True
    ):
        values.insert(0, value)
    assert {name: list(getattr(wc, name)) for name in given} == {
        name: list(getattr(reference, name)) for name in given
    }
    data = _fcw_sites(2)[:3]
    wc.run(*data)
    reference.run(*data)
    assert wc.water_type == ["FCW", "FCW"]
    _assert_same_results(wc, reference)


def test_procedure_set_on_the_instance_is_used(tmp_path):
    data = _four_sites()
    out, reference_out = str(tmp_path / "results.dat"), str(tmp_path / "qmsrc.dat")
    reference = WaterClustering(
        30, clustering_procedure="QMSRC", output_file=reference_out
    )
    reference.run(*data)
    wc = WaterClustering(30, output_file=out)
    assert wc.restart_after_find
    wc.clustering_procedure = "QMSRC"
    assert not wc.restart_after_find
    wc.run(*data)
    _assert_same_results(wc, reference)
    assert Path(out).read_bytes() == Path(reference_out).read_bytes()
    # the procedure is the one place it is set
    with pytest.raises(AttributeError):
        wc.restart_after_find = True


# options set on the instance that the constructor refuses
_SET_REFUSED = {
    "procedure foo": ({"clustering_procedure": "foo"}, ValueError, "procedure must"),
    "procedure msrc": ({"clustering_procedure": "msrc"}, ValueError, "procedure must"),
    "procedure None": ({"clustering_procedure": None}, ValueError, "procedure must"),
    "SC with the MSRC grid": (
        {"clustering_procedure": "SC"},
        ValueError,
        "SC takes one min_samples and one xi",
    ),
    "algorithm optics": (
        {"clustering_algorithm": "optics"},
        ValueError,
        "clustering algorithm must be",
    ),
    "algorithm None": (
        {"clustering_algorithm": None},
        ValueError,
        "clustering algorithm must be",
    ),
    "min_samples 20.0": ({"min_samples": [20.0]}, TypeError, "must contain integers"),
    "min_samples 40": ({"min_samples": [40]}, ValueError, "nsnaps=30, got 40"),
    "min_samples empty": ({"min_samples": []}, ValueError, "must not be empty"),
    "nsnaps below min_samples": ({"nsnaps": 20}, ValueError, "nsnaps=20, got 30"),
    "xis as text": ({"xis": "0.05"}, TypeError, "xis must contain floats"),
    "xi above 1": ({"xis": (2.0,)}, ValueError, "xis should be between 0 and 1"),
    "water types as one text": (
        {"water_types_to_find": "WCWFCW"},
        ValueError,
        "water_types_to_find supports",
    ),
    "onlyO with FCW": (
        {"water_types_to_find": ("FCW", "onlyO")},
        ValueError,
        "onlyO cannot be used with other water types",
    ),
    "nsnaps 30.0": ({"nsnaps": 30.0}, TypeError, "nsnaps must be an integer"),
    "nsnaps float64": (
        {"nsnaps": np.float64(30.0)},
        TypeError,
        "nsnaps must be an integer",
    ),
    "nsnaps 30.5": ({"nsnaps": 30.5}, TypeError, "nsnaps must be an integer"),
    "nsnaps True": ({"nsnaps": True}, TypeError, "nsnaps must be an integer"),
    "nsnaps text": ({"nsnaps": "30"}, TypeError, "nsnaps must be an integer"),
    "nsnaps None": ({"nsnaps": None}, TypeError, "nsnaps must be an integer"),
    "nsnaps 0": ({"nsnaps": 0}, ValueError, "nsnaps must be positive, got 0"),
    "nsnaps -1": ({"nsnaps": -1}, ValueError, "nsnaps must be positive, got -1"),
    "xiFCW an int": ({"xiFCW": 5}, TypeError, "not iterable"),
    "xiWCW None": ({"xiWCW": None}, TypeError, "not iterable"),
}


@pytest.mark.parametrize("case", _SET_REFUSED)
def test_run_refuses_options_set_on_the_instance(tmp_path, case):
    # before it changes or saves anything, as the constructor refuses them
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    data = _fcw_sites(1)[:3]
    wc.run(*data)
    files = {name: path.read_bytes() for name, path in _files(tmp_path)}
    options, error, match = _SET_REFUSED[case]
    for name, value in options.items():
        setattr(wc, name, value)
    before = _state(wc)
    with pytest.raises(error, match=match):
        wc.run(*data)
    _assert_state(wc, before)
    assert {name: path.read_bytes() for name, path in _files(tmp_path)} == files


@pytest.mark.parametrize(
    ("name", "value", "kept"),
    [
        ("water_types_to_find", "onlyO", ("onlyO",)),
        ("water_types_to_find", ["onlyO"], ("onlyO",)),
        ("min_samples", 25, [25]),
        ("min_samples", (25, 30), [30, 25]),
        ("xis", 0.05, (0.05,)),
        ("clustering_procedure", "QMSRC", "QMSRC"),
    ],
)
def test_options_set_on_the_instance_run_as_given_to_the_constructor(
    tmp_path, name, value, kept
):
    out, dat = _checkpointed_files(tmp_path)
    options = {"clustering_algorithm": "OPTICS", "water_types_to_find": "onlyO"}
    reference_out = str(tmp_path / "reference.dat")
    reference = WaterClustering(
        30, output_file=reference_out, **{**options, name: value}
    )
    reference.run(_fcw_sites(2)[0])
    wc = WaterClustering(30, output_file=out, restart_data_file=dat, **options)
    if name == "water_types_to_find":
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        wc.clustering_algorithm = "OPTICS"
    setattr(wc, name, value)
    wc.run(_fcw_sites(2)[0])
    assert getattr(wc, name) == kept
    assert wc.water_type == ["O_clust", "O_clust"]
    assert Path(out).read_bytes() == Path(reference_out).read_bytes()
    # its checkpoint restarts, to the same results
    _assert_same_results(WaterClustering.restart(dat), wc)


@pytest.mark.parametrize(
    ("name", "value", "kept"),
    [
        ("nsnaps", np.int64(30), 30),
        ("xiFCW", 0.03, (0.03,)),
        ("xiHCW", [0.05, 0.01], (0.05, 0.01)),
        ("xiWCW", 0.05, (0.05,)),
        ("min_samples", None, list(range(30, 6, -1))),
        ("xis", None, (0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05)),
    ],
)
def test_more_options_set_on_the_instance_run_as_given_to_the_constructor(
    tmp_path, name, value, kept
):
    # the hydrogen xis and nsnaps too, converted as the constructor converts them
    out, reference_out = str(tmp_path / "results.dat"), str(tmp_path / "ref.dat")
    data = _fcw_sites(2)[:3]
    reference = WaterClustering(
        **{"nsnaps": 30, name: value}, output_file=reference_out
    )
    reference.run(*data)
    wc = WaterClustering(30, output_file=out, clustering_procedure="QMSRC")
    wc.clustering_procedure = "MSRC"
    setattr(wc, name, value)
    wc.run(*data)
    assert getattr(wc, name) == kept
    assert type(getattr(wc, name)) is type(kept)
    assert wc.water_type == ["FCW", "FCW"]
    assert Path(out).read_bytes() == Path(reference_out).read_bytes()


def test_plotend_set_on_the_instance_is_set_back_as_the_constructor_does(
    agg_pyplot, recwarn
):
    site = _fcw_sites(1)[0]
    wc = WaterClustering(
        30, water_types_to_find="onlyO", clustering_procedure="SC", min_samples=30
    )
    wc.debugO = wc.debugH = 2
    wc.plotend = True
    with pytest.warns(UserWarning, match="plotend set to True while debugH or"):
        wc.run(site)
    assert wc.plotend is False


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("min_samples", 20),
        ("min_samples", (25, 20)),
        ("xis", 0.05),
        ("water_types_to_find", "FCW"),
        ("water_types_to_find", ["FCW"]),
        ("nsnaps", np.int64(30)),
        ("xiFCW", 0.03),
    ],
)
@pytest.mark.parametrize("rejected", ["data", "file names"])
def test_run_rejected_keeps_options_as_set(tmp_path, name, value, rejected):
    # nothing is kept in the constructor's form unless every check passes
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    data = _fcw_sites(1)[:3]
    wc.run(*data)
    files = {path_name: path.read_bytes() for path_name, path in _files(tmp_path)}
    setattr(wc, name, value)
    if rejected == "file names":
        wc.output_file = dat
        match = "must be two files"
    else:
        data = (data[0], data[1][:5], data[2])
        match = "same length"
    with pytest.raises(ValueError, match=match):
        wc.run(*data)
    assert getattr(wc, name) is value
    assert {
        path_name: path.read_bytes() for path_name, path in _files(tmp_path)
    } == files


@pytest.mark.parametrize("rejected", ["xis", "water types", "file names"])
def test_rejected_run_leaves_a_generator_of_min_samples_unused(tmp_path, rejected):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    wc.min_samples = (m for m in (20, 25))
    if rejected == "xis":
        wc.xis, match = [2.0], "xis should be between"
    elif rejected == "water types":
        wc.water_types_to_find, match = "XYZ", "water_types_to_find supports"
    else:
        wc.output_file, match = dat, "must be two files"
    with pytest.raises(ValueError, match=match):
        wc.run(*_fcw_sites(1)[:3])
    assert list(wc.min_samples) == [20, 25]


@pytest.mark.parametrize(
    ("nsnaps", "min_samples", "accepted"),
    [
        (1, None, True),
        (1, [], True),
        (1, (), False),
        (1, range(0), False),
        (1, np.array([], dtype=int), False),
        (2, [], False),
        (30, [], False),
    ],
)
def test_only_the_placeholder_nsnaps_has_no_min_samples(nsnaps, min_samples, accepted):
    # the instance nsnaps=1 that create_from_file and restart read options into
    if accepted:
        assert WaterClustering(nsnaps, min_samples=min_samples).min_samples == []
    else:
        with pytest.raises(ValueError, match="min_samples must not be empty"):
            WaterClustering(nsnaps, min_samples=min_samples)


@pytest.mark.parametrize(
    ("restart", "grid", "procedure", "xis"),
    [
        (
            "True",
            "30 20",
            "MSRC",
            (0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05),
        ),
        (
            "False",
            "30 20",
            "QMSRC",
            (0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 1e-05),
        ),
        ("False", "30", "SC", (0.05,)),
    ],
)
def test_placeholder_xi_of_old_hdbscan_file_is_not_used(
    tmp_path, monkeypatch, restart, grid, procedure, xis
):
    seen = []

    def spy(**kwargs):
        seen.append(kwargs["xi"])
        return cluster_optics_xi(**kwargs)

    monkeypatch.setattr("ConservedWaterSearch.water_clustering.cluster_optics_xi", spy)
    path = tmp_path / "results.dat"
    # 0.5.1 saved the single xi 0.0 for HDBSCAN runs, which use none
    _write_options(str(path), 30, "HDBSCAN", grid, restart=restart == "True")
    lines = path.read_text().split("\n")
    lines[5] = "0.0"
    path.write_text("\n".join(lines))
    wc = WaterClustering.create_from_file(str(path))
    assert wc.clustering_procedure == procedure
    assert wc.xis == xis
    assert wc.min_samples == [int(m) for m in grid.split()]
    # an OPTICS run of these options scans the default xis, not 0.0
    wc.clustering_algorithm = "OPTICS"
    wc.run(*_fcw_sites(1)[:3])
    assert seen[0] == xis[0]
    assert set(seen) <= set(xis)


def test_xi_0_of_an_optics_file_is_kept(tmp_path):
    # given to an OPTICS run, it is no placeholder
    path = tmp_path / "results.dat"
    _write_options(str(path), 30, "OPTICS", "30 20")
    lines = path.read_text().split("\n")
    lines[5] = "0.0"
    path.write_text("\n".join(lines))
    assert WaterClustering.create_from_file(str(path)).xis == (0.0,)


@pytest.mark.parametrize("procedure", ["QMSRC", "SC", "msrc", "foo", None])
def test_only_msrc_starts_the_scan_again(procedure):
    wc = WaterClustering(30)
    wc.clustering_procedure = procedure
    assert wc.restart_after_find is False


@pytest.mark.parametrize(
    ("line", "value", "error", "match"),
    [
        (0, "0", ValueError, "nsnaps must be positive"),
        (1, "optics", ValueError, "clustering algorithm must be"),
        (2, "o n l y O", ValueError, "water_types_to_find supports"),
        (2, "FCW onlyO", ValueError, "onlyO cannot be used"),
        (4, "40 35 28", ValueError, "between 2 and nsnaps=30, got 40"),
        (5, "1.5", ValueError, "xis should be between 0 and 1"),
    ],
)
def test_create_from_file_refuses_what_the_constructor_refuses(
    tmp_path, line, value, error, match
):
    path = tmp_path / "results.dat"
    WaterClustering(30, clustering_procedure="SC").save_results(str(path))
    lines = path.read_text().split("\n")
    lines[line] = value
    path.write_text("\n".join(lines))
    with pytest.raises(error, match=match):
        WaterClustering.create_from_file(str(path))


@pytest.mark.parametrize("line4", ["False", "0", "None"])
def test_line_4_other_than_true_is_read_as_no_restart(tmp_path, line4):
    # as earlier versions saved a restart flag given as 0 or None
    path = tmp_path / "results.dat"
    WaterClustering(30).save_results(str(path))
    lines = path.read_text().split("\n")
    assert lines[3] == "True"
    lines[3] = line4
    path.write_text("\n".join(lines))
    wc = WaterClustering.create_from_file(str(path))
    assert (wc.clustering_procedure, wc.restart_after_find) == ("QMSRC", False)


def test_restart_and_create_from_file_make_the_class_called_on(tmp_path, monkeypatch):
    class Subclass(WaterClustering):
        pass

    out, dat, reference = _mid_run_checkpoint(tmp_path, monkeypatch)
    restarted = Subclass.restart(dat, out)
    assert type(restarted) is Subclass
    _assert_same_results(restarted, reference)
    assert type(Subclass.create_from_file(out)) is Subclass


def test_restart_and_create_from_file_called_on_an_instance(tmp_path, monkeypatch):
    # classmethods: they return a new instance, and change nothing on this one
    out, dat, reference = _mid_run_checkpoint(tmp_path, monkeypatch)
    wc = WaterClustering(12, clustering_algorithm="OPTICS")
    before = _state(wc)
    _assert_same_results(wc.restart(dat, out), reference)
    assert wc.create_from_file(out).nsnaps == 30
    _assert_state(wc, before)


def test_removed_names_are_gone():
    for name in (
        "multi_stage_reclustering",
        "quick_multi_stage_reclustering",
        "single_clustering",
        "restart_cluster",
        "create_from_files_and_restart",
        "read_and_set_water_clust_options",
        "_given",
    ):
        assert not hasattr(WaterClustering(30), name), name
    for name in ("restart_after_found", "lower_minsamp_pct", "every_minsamp"):
        with pytest.raises(TypeError, match=name):
            WaterClustering(30, **{name: 1})
    run = inspect.signature(WaterClustering.run).parameters
    assert list(run) == [
        "self",
        "oxygen_positions",
        "hydrogen1_orientations",
        "hydrogen2_orientations",
    ]
    assert run["hydrogen1_orientations"].default is None
    assert run["hydrogen2_orientations"].default is None
    restart = inspect.signature(WaterClustering.restart).parameters
    assert list(restart) == ["restart_data_file", "output_file"]
    assert restart["output_file"].default is None


def test_restart_missing_files(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    with pytest.raises(
        FileNotFoundError, match=f"data file not found: {re.escape(dat)}"
    ):
        WaterClustering.restart(dat, out)
    # rows only, as version 0.5.1 saved them: the results file is needed
    np.savetxt(dat, np.ones((1, 9)))
    # a data file of an earlier version, which needs output_file
    match = f"^{re.escape(dat)} is the data file of an earlier version .*:"
    with pytest.raises(FileNotFoundError, match=f"{match} output_file must name"):
        WaterClustering.restart(dat)
    match = f"^output_file not found: {re.escape(out)}, which {re.escape(dat)} needs"
    with pytest.raises(FileNotFoundError, match=match):
        WaterClustering.restart(dat, out)
    assert os.listdir(tmp_path) == ["data.dat"]


@pytest.fixture(scope="module")
def set1_orientations():
    return _load_cluster_dataset("set1")


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
def test_water_types_found_in_fixed_order(set1_orientations, algorithm):
    # with WCW checked first every set1 site comes out WCW, the FCW and HCW ones
    # too, so a user order that puts WCW first must not change what is found
    Odata, H1, H2 = set1_orientations
    canonical, reversed_order = (
        WaterClustering(
            30,
            clustering_algorithm=algorithm,
            water_types_to_find=water_types,
            clustering_procedure="SC",
        )
        for water_types in (["FCW", "HCW", "WCW"], ["WCW", "HCW", "FCW"])
    )
    canonical.run(Odata, H1, H2)
    reversed_order.run(Odata, H1, H2)
    assert "HCW" in canonical.water_type
    assert reversed_order.water_type == canonical.water_type
    for attr in ("waterO", "waterH1", "waterH2"):
        npt.assert_array_equal(getattr(reversed_order, attr), getattr(canonical, attr))


def test_fcw_found_before_hcw():
    # this site is HCW for the HCW test alone and FCW for the FCW test alone
    orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
    n = len(orientations) // 2
    Odata = np.random.default_rng(0).normal(scale=0.05, size=(n, 3))
    wc = WaterClustering(
        n, water_types_to_find=["HCW", "FCW"], clustering_procedure="SC"
    )
    wc.run(Odata, orientations[:n], orientations[n:])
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


@pytest.mark.parametrize("procedure", ["MSRC", "QMSRC"])
def test_failed_orientation_analysis_is_not_repeated(monkeypatch, procedure):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    calls = _spy_on_orientation_analysis(monkeypatch)
    WaterClustering(30, clustering_procedure=procedure).run(Odata, H1, H2)
    failed = [key for key, found in calls if not found]
    assert len(failed) > 0
    assert len(set(failed)) == len(failed)


@pytest.mark.parametrize("procedure", ["MSRC", "QMSRC"])
def test_skipped_failed_analyses_keep_results(monkeypatch, procedure):
    Odata, H1, H2 = _load_cluster_dataset("set2")
    calls = _spy_on_orientation_analysis(monkeypatch)
    wc = WaterClustering(30, clustering_procedure=procedure)
    runs = []
    # debug and verbose output need every analysis, so those runs skip none; the
    # last run must not reuse what the first one learned
    for debug in ({}, {"verbose": 1}, {"debugH": 1}, {}):
        wc.verbose, wc.debugH = debug.get("verbose", 0), debug.get("debugH", 0)
        calls.clear()
        wc.run(Odata, H1, H2)
        runs.append((list(calls), wc.water_type, wc.waterO, wc.waterH1, wc.waterH2))
    assert len(runs[0][0]) < len(runs[1][0]) == len(runs[2][0])
    assert runs[3][0] == runs[0][0]
    for run in runs[1:]:
        assert run[1] == runs[0][1]
        for got, expected in zip(run[2:], runs[0][2:], strict=True):
            npt.assert_array_equal(got, expected)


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
@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_sites_with_identical_orientations_are_all_found(procedure, algorithm):
    # only failed analyses are skipped: a water found at one site must not hide
    # a second site whose orientations are byte for byte the same; MSRC finds the
    # second one alone
    Odata, H1, H2, site = _fcw_sites(2)
    wc = WaterClustering(
        30, clustering_algorithm=algorithm, clustering_procedure=procedure
    )
    wc.run(Odata, H1, H2)
    assert wc.water_type == ["FCW", "FCW"]
    npt.assert_allclose(
        sorted(o[0] for o in wc.waterO), [site[:, 0].mean(), site[:, 0].mean() + 10]
    )


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_hdbscan_finds_a_lone_water(procedure):
    Odata, H1, H2, site = _fcw_sites(1)
    wc = WaterClustering(
        30, clustering_algorithm="HDBSCAN", clustering_procedure=procedure
    )
    wc.run(Odata, H1, H2)
    assert wc.water_type == ["FCW"]
    # every oxygen of the site, not only its densest ones
    npt.assert_allclose(wc.waterO[0], site.mean(axis=0))


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_hdbscan_lone_site_is_found_whole(tmp_path, procedure):
    # in the order the run sorts it into, the plain fit at min_samples 24 labels
    # 25 of the 30 oxygens: more than min_cluster_size, so it would pass the
    # size check on its own
    site = np.random.default_rng(9).normal(scale=0.3, size=(30, 3))
    site = site[np.lexsort(site.T[::-1])]
    dat = str(tmp_path / "data.dat")
    wc = WaterClustering(
        30,
        clustering_algorithm="HDBSCAN",
        water_types_to_find="onlyO",
        clustering_procedure=procedure,
        restart_data_file=dat,
    )
    assert np.count_nonzero(wc._fit_hdbscan(site, 24).labels_ == 0) == 25
    wc.run(site)
    # every oxygen of the site is in the water, and no row is left
    npt.assert_allclose(wc.waterO, [site.mean(axis=0)])
    assert _held(dat) == "# waters 1 finished"
    assert all(line.startswith("#") for line in Path(dat).read_text().splitlines())


def test_cluster_size_window_excludes_both_ends():
    # with nsnaps 30 and numbpct_oxygen 0.8 clusters of 25 to 35 oxygens are
    # accepted, 24 and 36 are not; a lone site's refit has the same window
    sizes = [24, 25, 35, 36]
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    Odata = 10.0 * np.repeat(clusters[:, None], 3, axis=1)
    # QMSRC analyses every cluster, MSRC stops at the first water
    wc = WaterClustering(
        30, water_types_to_find=["onlyO"], clustering_procedure="QMSRC"
    )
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
@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_hdbscan_lone_site_falls_back_to_its_dense_core(
    monkeypatch, procedure, algorithm
):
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
    options = {"min_samples": 30} if procedure == "SC" else {}
    wc = WaterClustering(
        30, clustering_algorithm=algorithm, clustering_procedure=procedure, **options
    )
    wc.run(site, H1, H2)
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
    wc = WaterClustering(
        30,
        clustering_algorithm=algorithm,
        water_types_to_find=["onlyO"] if onlyO else ["FCW"],
    )
    wc.run(Odata, H1, H2)
    assert wc.water_type == (["O_clust" if onlyO else "FCW"] if found else [])


def test_hdbscan_lone_site_keeps_plain_fit_when_refit_is_too_big():
    # a halo of 12 oxygens 1.5 A out: at min_samples 30 the plain fit labels the
    # 25 densest oxygens, the refit all 42, too many, so the plain fit is used
    rng = np.random.default_rng(5)
    site = rng.normal(scale=0.3, size=(30, 3))
    halo = rng.normal(size=(12, 3))
    halo *= 1.5 / np.linalg.norm(halo, axis=1, keepdims=True)
    wc = WaterClustering(
        30, clustering_algorithm="HDBSCAN", water_types_to_find="onlyO"
    )
    wc.run(np.vstack([site, halo]))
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
    wc = WaterClustering(
        30,
        clustering_algorithm="HDBSCAN",
        water_types_to_find=["FCW"],
        clustering_procedure="SC",
        min_samples=30,
        verbose=1,
    )
    wc.run(np.vstack([site, halo]), H1, H2)
    assert wc.water_type == []
    assert len(calls) == 1


def test_hdbscan_finds_a_lone_site_of_realistic_spread():
    # a conserved site spreads by about 0.3-0.6 A
    site = np.random.default_rng(0).normal(scale=0.4, size=(30, 3))
    for procedure in ("SC", "MSRC"):
        wc = WaterClustering(
            30,
            clustering_algorithm="HDBSCAN",
            water_types_to_find=["onlyO"],
            clustering_procedure=procedure,
        )
        wc.run(site)
        assert len(wc.waterO) == 1, procedure
        assert np.linalg.norm(wc.waterO[0]) < 0.5, procedure


@pytest.mark.parametrize("onlyO", [True, False])
@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN"])
@pytest.mark.parametrize("procedure", ["MSRC", "QMSRC"])
def test_site_left_with_fewer_rows_than_nsnaps_is_found(procedure, algorithm, onlyO):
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
    wc = WaterClustering(
        30,
        clustering_algorithm=algorithm,
        water_types_to_find=["onlyO"] if onlyO else ["FCW"],
        clustering_procedure=procedure,
    )
    wc.run(Odata, H1, H2)
    assert wc.water_type == ["O_clust" if onlyO else "FCW"] * 2
    npt.assert_allclose(sorted(o[0] for o in wc.waterO), [0.0, 3.0], atol=0.2)


@pytest.mark.parametrize("algorithm", ["OPTICS", "HDBSCAN", "HDBSCAN_GPU"])
@pytest.mark.parametrize("procedure", _PROCEDURES)
@pytest.mark.parametrize("n_rows", [25, 24])
def test_lone_site_with_fewer_rows_than_nsnaps(
    monkeypatch, n_rows, procedure, algorithm
):
    # with nsnaps 30, sites of more than 24 rows are accepted
    if algorithm == "HDBSCAN_GPU":
        _sklearn_as_cuml(monkeypatch)
    site = np.random.default_rng(0).normal(scale=0.3, size=(n_rows, 3))
    wc = WaterClustering(
        30,
        clustering_algorithm=algorithm,
        water_types_to_find=["onlyO"],
        clustering_procedure=procedure,
    )
    wc.run(site)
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
    wc = WaterClustering(
        30, clustering_algorithm="HDBSCAN", water_types_to_find=["onlyO"]
    )
    wc.run(site)
    assert (len(fits) > 0) == (n_rows > 24)
    assert wc.water_type == (["O_clust"] if n_rows > 24 else [])


@pytest.mark.parametrize("n_rows", [24, 25])
def test_restart_without_min_samples(tmp_path, n_rows):
    # an earlier version's grid of values below 2, which are dropped when read;
    # with nsnaps 30, more than 24 rows need one
    out, dat = _checkpointed_files(tmp_path)
    _write_options(out, 30, "HDBSCAN", "1", restart=True)
    np.savetxt(dat, np.random.default_rng(0).normal(size=(n_rows, 9)))
    if n_rows == 24:
        wc = WaterClustering.restart(dat, out)
        assert wc.min_samples == []
        assert wc.water_type == []
    else:
        with pytest.raises(ValueError, match="no min_samples of 2 or more to cluster"):
            WaterClustering.restart(dat, out)


@pytest.mark.parametrize("algorithm", ["HDBSCAN", "HDBSCAN_GPU"])
@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_hdbscan_invalid_min_cluster_size_with_few_rows(
    monkeypatch, procedure, algorithm
):
    # nsnaps * numbpct_oxygen = 1.5, so HDBSCAN would get min_cluster_size 1,
    # which sklearn rejects; 2 rows, fewer than nsnaps, are not fit
    if algorithm == "HDBSCAN_GPU":
        _sklearn_as_cuml(monkeypatch)
    Odata = np.random.default_rng(0).normal(scale=0.2, size=(2, 3))
    wc = WaterClustering(
        3,
        clustering_algorithm=algorithm,
        water_types_to_find=["onlyO"],
        clustering_procedure=procedure,
        numbpct_oxygen=0.5,
    )
    wc.run(Odata)
    assert wc.water_type == []


def test_restart_with_fewer_rows_than_nsnaps(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    site = np.random.default_rng(0).normal(scale=0.3, size=(25, 3))
    np.savetxt(dat, site)
    WaterClustering(30, water_types_to_find=["onlyO"]).save_results(out)
    wc = WaterClustering.restart(dat, out)
    assert wc.water_type == ["O_clust"]
    npt.assert_allclose(wc.waterO, [site.mean(axis=0)])


@pytest.mark.parametrize("distance", [2.5, 2.8])
@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_hdbscan_close_sites_with_few_points_left(procedure, distance):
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
    wc = WaterClustering(
        30,
        clustering_algorithm="HDBSCAN",
        water_types_to_find=["FCW"],
        clustering_procedure=procedure,
    )
    wc.run(Odata, H1, H2)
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
    wc = WaterClustering(
        30, clustering_algorithm="HDBSCAN_GPU", clustering_procedure="SC"
    )
    wc.run(Odata, H1, H2)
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
        wc.run(Odata, H1, H2)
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
    wc = WaterClustering(
        30,
        clustering_algorithm=algorithm,
        water_types_to_find=["onlyO"],
        clustering_procedure="SC",
        min_samples=30,
        debugO=1,
        plotreach=plotreach,
        **kwargs,
    )
    wc.run(Odata)
    return plotted


@pytest.mark.parametrize("plotreach", [False, True])
def test_oxygen_debug_plot_shows_labels_used(agg_pyplot, monkeypatch, plotreach):
    # xi=0.5 joins A and C, the xi=0.05 OPTICS is fit with does not
    plotted = _plot_three_sites(monkeypatch, "OPTICS", plotreach, xis=0.5)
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


def _min_samples_grid(nsnaps):
    msrc, qmsrc = (
        WaterClustering(nsnaps, clustering_procedure=p).min_samples
        for p in ("MSRC", "QMSRC")
    )
    assert msrc == qmsrc
    return msrc


def test_default_min_samples_grid():
    for nsnaps in [*range(2, 201), 10**5, 10**6]:
        lowest = max(int(0.25 * nsnaps), 2)
        full = list(range(nsnaps, lowest - 1, -1))
        grid = _min_samples_grid(nsnaps)
        # at most 30 values, evenly spread with both ends included
        assert len(grid) == min(30, len(full))
        assert grid[0] == nsnaps
        assert grid[-1] == lowest
        gaps = [a - b for a, b in itertools.pairwise(grid)]
        assert min(gaps, default=1) >= 1
        assert max(gaps, default=1) - min(gaps, default=1) <= 1
        if len(full) <= 30:
            assert grid == full


def test_default_min_samples_grid_rounding():
    assert _min_samples_grid(100) == [
        *[100, 97, 95, 92, 90, 87, 84, 82, 79, 77, 74, 72, 69, 66, 64],
        *[61, 59, 56, 53, 51, 48, 46, 43, 41, 38, 35, 33, 30, 28, 25],
    ]


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_hdbscan_run_keeps_the_xis_optics_scans(monkeypatch, procedure):
    seen = []

    def spy(**kwargs):
        seen.append(kwargs["xi"])
        return cluster_optics_xi(**kwargs)

    monkeypatch.setattr("ConservedWaterSearch.water_clustering.cluster_optics_xi", spy)
    Odata, H1, H2 = _first_snapshots(4)
    xis = [0.2] if procedure == "SC" else [0.2, 0.03]
    for algorithm in ("HDBSCAN", "OPTICS"):
        wc = WaterClustering(
            4, clustering_algorithm=algorithm, clustering_procedure=procedure, xis=xis
        )
        wc.run(Odata, H1, H2)
        assert list(wc.xis) == xis
        if algorithm == "HDBSCAN":
            assert seen == []
    # scanning stops at the first xi that finds a water
    assert seen[0] == 0.2
    assert set(seen) <= set(xis)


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
    wc = WaterClustering.restart(dat, out)
    reference = WaterClustering(4)
    reference.run(Odata, H1, H2)
    assert wc.xis == (0.0,)
    assert len(wc.water_type) > 0
    assert wc.water_type == reference.water_type
    npt.assert_allclose(wc.waterO, reference.waterO)


@pytest.mark.parametrize(
    ("procedure", "min_samples", "xis", "read"),
    [
        ("MSRC", [20, 10], [0.2, 0.03], "MSRC"),
        ("MSRC", [20], [0.2], "MSRC"),
        ("QMSRC", [20, 10], [0.2], "QMSRC"),
        ("QMSRC", [20], [0.2, 0.03], "QMSRC"),
        # QMSRC of one min_samples and one xi is a single clustering
        ("QMSRC", [20], [0.2], "SC"),
        ("SC", [20], [0.2], "SC"),
    ],
)
def test_run_uses_options_from_file(tmp_path, procedure, min_samples, xis, read):
    path = str(tmp_path / "results.dat")
    options = {
        "clustering_algorithm": "OPTICS",
        "water_types_to_find": ["FCW", "HCW"],
        "min_samples": min_samples,
        "xis": xis,
    }
    saved = WaterClustering(30, clustering_procedure=procedure, **options)
    saved.save_results(path)
    wc = WaterClustering.create_from_file(path)
    assert wc.clustering_procedure == read
    assert wc.restart_after_find == saved.restart_after_find
    read_options = {name: getattr(wc, name) for name in options}
    assert read_options == {
        **options,
        "water_types_to_find": ("FCW", "HCW"),
        "xis": tuple(xis),
    }
    assert (wc.output_file, wc.restart_data_file) == (None, None)
    data = _four_sites()
    saved.run(*data)
    wc.run(*data)
    assert len(wc.water_type) > 0
    _assert_same_results(wc, saved)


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
    "check_cut": "waters 1 finished check",
}


@pytest.mark.parametrize(
    "rejected",
    ["no_cuml", "cuml_limit", "columns", "hydrogens", "result_line", *_BAD_HEADERS],
)
def test_rejected_restart_leaves_files_unchanged(tmp_path, monkeypatch, rejected):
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
    error, match = {
        "no_cuml": (ImportError, "requires cuML"),
        "cuml_limit": (ValueError, "min_samples up to 1024"),
        "columns": (ValueError, "rows are not all of 3 or 9 finite numbers"),
        "hydrogens": (ValueError, "H1 and H2 have to be provided"),
        "result_line": (
            ValueError,
            rf"from {re.escape(out)} with .*could not convert string to float: 'x'",
        ),
        # one water in the results file, two when the data file was saved
        "fewer_waters": (ValueError, "the waters read are 1, not the 2"),
        "position_type": (ValueError, "goes on with onlyO at min_samples index 0,"),
        "position_index": (ValueError, "goes on with WCW at min_samples index 999,"),
    }.get(rejected, (ValueError, r"the line '# waters[^']*' is not '# waters N next"))
    with pytest.raises(error, match=match):
        WaterClustering.restart(dat, out)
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
@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_results_do_not_depend_on_row_order(procedure, algorithm, onlyO):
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
            clustering_procedure=procedure,
        )
        wc.run(*rows)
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
    reference.run(*data)
    files = []
    for seed in (None, 0):
        rows = data if seed is None else _permuted(data, seed)
        paths = [tmp_path / f"results{seed}.dat", tmp_path / f"data{seed}.dat"]
        out, dat = map(str, paths)
        wc = WaterClustering(
            30, clustering_algorithm=algorithm, output_file=out, restart_data_file=dat
        )
        _run_until_first_checkpoint(monkeypatch, wc.run, *rows)
        checkpoint = [path.read_bytes() for path in paths]
        restarted = WaterClustering.restart(dat, out)
        _assert_same_results(restarted, reference)
        files.append((checkpoint, [path.read_bytes() for path in paths]))
    # both runs leave the same files, when interrupted and when done
    assert files[0] == files[1]


def test_restart_data_file_rows_in_any_order(tmp_path, monkeypatch):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    # earlier versions saved the rows left in the order they were given
    rows = np.loadtxt(dat)
    np.savetxt(dat, rows[np.random.default_rng(0).permutation(len(rows))])
    _assert_same_results(WaterClustering.restart(dat, out), reference)


@pytest.mark.parametrize("first_line", ["", "#waters 1", "# other comment"])
def test_restart_from_data_file_of_earlier_versions(tmp_path, monkeypatch, first_line):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    # released versions saved only the rows, so the results file is read and
    # every water in it kept, also one written after the checkpoint
    np.savetxt(dat, np.loadtxt(dat), header=first_line, comments="")
    with open(out, "a") as f:
        f.write("FCW 0 0 0 1 0 0 0 1 0\n")
    saved = read_results(out)[0]
    assert len(saved) == 2
    wc = WaterClustering.restart(dat, out)
    assert wc.water_type == saved + reference.water_type[1:]
    # the restart saved a checkpoint, which restarts alone
    assert _head(dat) == _MARKER
    os.remove(out)
    _assert_same_results(WaterClustering.restart(dat, out), wc)


@pytest.mark.parametrize("stale", [False, True])
def test_restart_after_a_crash_before_the_first_water(tmp_path, monkeypatch, stale):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    if stale:
        # the files of a finished run of the same names
        WaterClustering(30, output_file=out, restart_data_file=dat).run(*data)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_add_water_solutions", _crash)
        with pytest.raises(_SimulatedCrashError):
            wc.run(*data)
    wc = WaterClustering.restart(dat, out)
    _assert_same_results(wc, reference)


def _other_rows():
    rows = _four_sites()
    rows[0] = rows[0] + 100
    return rows


def _earlier_pair(monkeypatch, out, dat, header):
    """Files of a QMSRC run of other rows that stopped before its first water.

    The data file is a checkpoint, or holds the rows only, as released
    versions wrote it ("no header").
    """
    wc = WaterClustering(
        30, clustering_procedure="QMSRC", output_file=out, restart_data_file=dat
    )
    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_add_water_solutions", _crash)
        with pytest.raises(_SimulatedCrashError):
            wc.run(*_other_rows())
    if header == "no header":
        np.savetxt(dat, np.loadtxt(dat))
    return {name: Path(name).read_bytes() for name in (out, dat)}


def _stopping(m, dat, at, kill, directory):
    """Stop at operation ``at`` (from 0) of those saving the checkpoint ``dat``.

    Those are creating its .tmp file, setting its mode, writing, syncing and
    renaming it; writing stops half way. A failure raises ``OSError``. A kill
    raises ``_SimulatedCrashError`` once the files in ``directory``, as a kill
    leaves them, are in the dict returned with the list of operations done.
    """
    tmp = f"{os.path.realpath(dat)}.tmp"
    done, files = [], {}
    real_open, copymode, savetxt = builtins.open, shutil.copymode, np.savetxt
    fsync, replace = os.fsync, os.replace

    def stop(name, partial=lambda: None):
        if len(done) < at:
            done.append(name)
            return
        partial()
        if not kill:
            raise OSError(errno.EIO, "injected")
        files.update((path.name, path.read_bytes()) for path in directory.iterdir())
        raise _SimulatedCrashError

    def opening(file, mode="r", *args, **kwargs):
        if file == tmp and mode == "w":
            stop("create")
        return real_open(file, mode, *args, **kwargs)

    def copying_mode(src, dst, **kwargs):
        if dst == tmp:
            stop("chmod")
        return copymode(src, dst, **kwargs)

    def saving(fname, X, *args, **kwargs):
        if fname == tmp:
            stop("write", lambda: savetxt(fname, X[: len(X) // 2], *args, **kwargs))
        return savetxt(fname, X, *args, **kwargs)

    def syncing(fd):
        if getattr(fd, "name", None) == tmp:
            stop("fsync")
        return fsync(fd)

    def renaming(src, dst):
        if src == tmp:
            stop("rename")
        return replace(src, dst)

    m.setattr(builtins, "open", opening)
    m.setattr(shutil, "copymode", copying_mode)
    m.setattr(np, "savetxt", saving)
    m.setattr(os, "fsync", syncing)
    m.setattr(os, "replace", renaming)
    return done, files


@pytest.mark.parametrize("kill", [False, True], ids=["failure", "kill"])
@pytest.mark.parametrize("start", ["run", "run over an earlier one", "restart"])
def test_checkpoint_stopped_at_any_file_operation(tmp_path, monkeypatch, start, kill):
    # a run, or a restart, stopped at any operation saving any of its checkpoints
    # leaves the earlier checkpoint whole, or none before the first, and a restart
    # from it ends as the run that saved it; a .tmp file left changes nothing
    data, other = _fcw_sites(2)[:3], list(_fcw_sites(2)[:3])
    other[0] = other[0] + 100
    references = []
    for rows in (data, other):
        references.append(WaterClustering(30))
        references[-1].run(*rows)
    out, dat = _checkpointed_files(tmp_path)
    for at in itertools.count():
        for path in tmp_path.iterdir():
            path.unlink()
        if start != "run":
            # stopped after its first water
            wc = WaterClustering(30, output_file=out, restart_data_file=dat)
            rows = data if start == "restart" else other
            _run_until_first_checkpoint(monkeypatch, wc.run, *rows)
        earlier = Path(dat).read_bytes() if start != "run" else None
        wc = WaterClustering(30, output_file=out, restart_data_file=dat)
        begin = functools.partial(wc.run, *data)
        if start == "restart":
            begin = functools.partial(WaterClustering.restart, dat, out)
        with monkeypatch.context() as m:
            done, files = _stopping(m, dat, at, kill, tmp_path)
            try:
                begin()
            except (OSError, _SimulatedCrashError):
                pass
            else:
                break
        if kill:
            for path in tmp_path.iterdir():
                path.unlink()
            for name, content in files.items():
                (tmp_path / name).write_bytes(content)
        else:
            assert not [path for path in tmp_path.iterdir() if path.suffix == ".tmp"]
        reference = references[0]
        if "rename" not in done:
            if start == "run":
                assert not os.path.exists(dat)
            else:
                assert Path(dat).read_bytes() == earlier
                reference = references[start != "restart"]
        if os.path.exists(dat):
            wc = WaterClustering.restart(dat, out)
        else:
            wc = WaterClustering(30, output_file=out, restart_data_file=dat)
            wc.run(*data)
        _assert_same_results(wc, reference)
        assert read_results(out)[0] == reference.water_type
        assert sorted(os.listdir(tmp_path)) == ["data.dat", "results.dat"]
    # it stopped at every operation of every checkpoint: the first, one after each
    # water (one left for a restart) and the last; a first with no file to replace
    # sets no mode
    n = 3 if start == "restart" else 4
    assert [name for name in done if name != "chmod"] == [
        "create",
        "write",
        "fsync",
        "rename",
    ] * n
    assert done.count("chmod") == n - (start == "run")


@pytest.mark.parametrize("results_file", ["missing", "corrupt", "of another run"])
def test_restart_does_not_read_the_results_file(tmp_path, monkeypatch, results_file):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    if results_file == "missing":
        os.remove(out)
    elif results_file == "corrupt":
        Path(out).write_text("FCW 1 2\n")
    else:
        WaterClustering(30, clustering_procedure="QMSRC", output_file=out).run(
            *_other_rows()
        )
    wc = WaterClustering.restart(dat, out)
    _assert_same_results(wc, reference)
    # which writes the results file anew
    types, waterO, waterH1, waterH2 = read_results(out)
    assert types == reference.water_type
    assert np.array_equal(waterO, reference.waterO)
    assert np.array_equal(waterH1, reference.waterH1)
    assert np.array_equal(waterH2, reference.waterH2)


def _finished_pair(tmp_path):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(
        30, plotreach=True, plotend=True, output_file=out, restart_data_file=dat
    )
    wc.run(*_four_sites())
    assert len(wc.water_type) == 8
    return out, dat, wc


def _edit_options(dat, edit):
    """Apply ``edit`` to the lines of the results file a checkpoint holds."""
    lines = Path(dat).read_text().split("\n")
    n = sum(line.startswith("#") for line in lines)
    edited = [f"# {line}" for line in edit([line[2:] for line in lines[2:n]])]
    Path(dat).write_text("\n".join([*lines[:2], *edited, *lines[n:]]))


# edits of the lines of the results file a checkpoint holds, which has 8 waters
_MALFORMED = {
    "options cut": lambda lines: lines[:12],
    "option line gone": lambda lines: [*lines[:10], *lines[11:]],
    "water line gone": lambda lines: lines[:-1],
    "nsnaps": lambda lines: ["thirty", *lines[1:]],
    "algorithm": lambda lines: [lines[0], "KMEANS", *lines[2:]],
    "water types": lambda lines: [*lines[:2], "FCW XCW", *lines[3:]],
    "xis": lambda lines: [*lines[:5], "0.1 1.5", *lines[6:]],
    "xis not floats": lambda lines: [*lines[:5], "1", *lines[6:]],
    "level": lambda lines: [*lines[:22], "x", *lines[23:]],
    "water": lambda lines: [*lines[:30], "FCW 1.0 x 3.0 0 0 1 0 1 0", *lines[31:]],
    "water cut": lambda lines: [*lines[:30], "FCW 1.0", *lines[31:]],
    "water line repeated": lambda lines: [*lines, lines[-1]],
    "water line added": lambda lines: [*lines[:27], "FCW 1 2 3", *lines[27:]],
}

# edits of its second line, which says "waters 8 rows 0 finished"
_MALFORMED_HELD = {
    "held missing": "",
    "count missing": "waters rows 0 finished",
    "count text": "waters x rows 0 finished",
    "count above": "waters 9 rows 0 finished",
    "count below": "waters 7 rows 0 finished",
    "rows missing": "waters 8 finished",
    "rows text": "waters 8 rows x finished",
    "rows other": "waters 8 rows 3 finished",
    "position cut": "waters 8 rows 0 next FCW",
    "position other": "waters 8 rows 0 done",
    "position type": "waters 8 rows 0 next onlyO 0",
    "position index": "waters 8 rows 0 next WCW 31",
}


@pytest.mark.parametrize("edit", [*_MALFORMED, *_MALFORMED_HELD])
def test_restart_rejects_a_malformed_checkpoint(tmp_path, edit):
    # with an error naming the checkpoint, not a run that ends otherwise
    out, dat, _ = _finished_pair(tmp_path)
    os.remove(out)
    assert _held(dat) == "# waters 8 finished"
    if edit in _MALFORMED:
        _edit_options(dat, _MALFORMED[edit])
    else:
        lines = Path(dat).read_text().split("\n")
        Path(dat).write_text(
            "\n".join([lines[0], f"# {_MALFORMED_HELD[edit]}", *lines[2:]])
        )
    files = {name: path.read_bytes() for name, path in _files(tmp_path)}
    with pytest.raises(ValueError, match=re.escape(dat)):
        WaterClustering.restart(dat, out)
    assert {name: path.read_bytes() for name, path in _files(tmp_path)} == files


# edits of the rows of a checkpoint
_OTHER_ROWS = {
    "last row gone": lambda rows: rows[:-1],
    "half of the rows gone": lambda rows: rows[: len(rows) // 2],
    "every row gone": lambda rows: [],
    "a row repeated": lambda rows: [*rows, rows[0]],
}


@pytest.mark.parametrize("edit", _OTHER_ROWS)
def test_restart_rejects_a_checkpoint_with_other_rows(tmp_path, monkeypatch, edit):
    # as a copy cut short leaves it: not a run that ends otherwise
    data = _four_sites()
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    lines = Path(dat).read_text().splitlines()
    n = sum(line.startswith("#") for line in lines)
    assert lines[1] == f"# waters 1 rows {len(lines) - n} next FCW 0"
    edited = [*lines[:n], *_OTHER_ROWS[edit](lines[n:])]
    Path(dat).write_text("\n".join(edited) + "\n")
    with pytest.raises(ValueError, match=re.escape(dat)):
        WaterClustering.restart(dat, out)
    assert Path(dat).read_text() == "\n".join(edited) + "\n"
    assert not os.path.exists(out)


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
    ],
    ids=["njobs and verbose", "written otherwise"],
)
def test_restart_reads_options_written_otherwise(tmp_path, edit):
    out, dat, wc = _finished_pair(tmp_path)
    _edit_options(dat, edit)
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, wc)
    assert restarted.clustering_procedure == "MSRC"
    flags = ("restart_after_find", "normalize_orientations", "plotreach", "plotend")
    assert [getattr(restarted, flag) for flag in flags] == [True] * 4


def _mid_run_checkpoint(tmp_path, monkeypatch):
    """A checkpoint of MSRC on _four_sites after its first water, and the run."""
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    return out, dat, reference


def _first_row(text, edit):
    lines = text.split("\n")
    k = sum(line.startswith("#") for line in lines)
    fields = lines[k].split()
    return "\n".join([*lines[:k], " ".join(edit(fields)), *lines[k + 1 :]])


# edits of the text of a checkpoint as an editor or a copy may leave it
_WRITTEN_OTHERWISE = {
    "CRLF": lambda text: text.replace("\n", "\r\n"),
    "byte order mark": lambda text: "\ufeff" + text,
    "blank lines above": lambda text: "\n \n" + text,
    "spaces before the first line": lambda text: "  " + text,
    "space and byte order mark": lambda text: " \ufeff" + text,
    "other spaces first": lambda text: "\xa0\f\v" + text,
    "note above the first line": lambda text: "# my note\n#\n\n" + text,
    "indented comment under the header": lambda text: re.sub(
        "\n([^#])", "\n  # my note\n\\1", text, count=1
    ),
    "spaces after the counts": lambda text: re.sub(
        "(# waters .*)\n", "\\1 \t \n", text, count=1
    ),
    "comment among the rows": lambda text: _first_row(
        text, lambda fields: [*fields, "\n# FCW 1 2 3\n#"]
    ),
    "blank line among the rows": lambda text: _first_row(
        text, lambda fields: [*fields, "\n"]
    ),
}


@pytest.mark.parametrize("edit", _WRITTEN_OTHERWISE)
def test_restart_from_a_checkpoint_written_otherwise(tmp_path, monkeypatch, edit):
    _, dat, reference = _mid_run_checkpoint(tmp_path, monkeypatch)
    text = _WRITTEN_OTHERWISE[edit](Path(dat).read_text())
    Path(dat).write_bytes(text.encode())
    _assert_same_results(WaterClustering.restart(dat), reference)


def _option(k, value):
    def edit(text):
        lines = text.split("\n")
        return "\n".join([*lines[: 2 + k], f"# {value}", *lines[3 + k :]])

    return edit


# its first line changed, as the error says it
_CHANGED = (
    "its line '# ConservedWaterSearch checkpoint' is missing or changed above"
    " '# waters 1 rows "
)

# what is wrong with a damaged checkpoint, as the error says it
_DAMAGED = {
    "row cut short": (lambda text: text[:-40], "a row is cut short or not all numbers"),
    "row not numbers": (
        lambda text: _first_row(text, lambda fields: ["abc", *fields[1:]]),
        "a row is cut short or not all numbers",
    ),
    "nan in a row": (
        lambda text: _first_row(text, lambda fields: ["nan", *fields[1:]]),
        "rows are not all of 3 or 9 finite numbers",
    ),
    "rows of 4 numbers": (
        lambda text: "\n".join(
            line if line.startswith("#") else " ".join(line.split()[:4])
            for line in text.split("\n")
        ),
        "rows are not all of 3 or 9 finite numbers",
    ),
    "header cut": (
        lambda text: "\n".join(
            line
            for k, line in enumerate(text.split("\n"))
            if k < 10 or not line.startswith("#")
        ),
        "an option or water line is missing or cut short",
    ),
    "water line cut short": (
        lambda text: re.sub("\n# FCW [-0-9][^\n]*", "\n# FCW 1.0", text, count=1),
        "an option or water line is missing or cut short",
    ),
    "marker with a trailing space": (
        lambda text: text.replace("checkpoint\n", "checkpoint \n", 1),
        _CHANGED,
    ),
    "marker in other case": (
        lambda text: text.replace("ConservedWaterSearch", "conservedwatersearch", 1),
        _CHANGED,
    ),
    "marker without its space": (
        lambda text: text.replace("# ", "#", 1),
        _CHANGED,
    ),
    "marker with text added": (
        lambda text: text.replace("checkpoint\n", "checkpoint 2\n", 1),
        _CHANGED,
    ),
    "cut short in its first line": (
        lambda text: text[:9],
        "it ends in '# Conserv', its first line '# ConservedWaterSearch checkpoint'",
    ),
    "rows not counted": (
        lambda text: re.sub(" rows [0-9]+", "", text, count=1),
        "the line '# waters 1 next FCW 0' is not '# waters N rows M next TYPE K'",
    ),
    "marker only": (
        lambda text: _MARKER,
        "the line '# ' is not '# waters N rows M next TYPE K'",
    ),
    "not text": (
        lambda text: text[:200] + "\udcff",
        "it is not text",
    ),
    "not text in a row": (
        lambda text: text[:-2] + "\udcff\n",
        "it is not text",
    ),
    "nsnaps 0": (_option(0, "0"), "nsnaps must be positive, got 0"),
    "nsnaps negative": (_option(0, "-5"), "nsnaps must be positive, got -5"),
}


@pytest.mark.parametrize("edit", _DAMAGED)
def test_restart_says_what_is_wrong_with_a_damaged_checkpoint(
    tmp_path, monkeypatch, edit
):
    _, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)
    damage, why = _DAMAGED[edit]
    text = damage(Path(dat).read_text())
    Path(dat).write_bytes(text.encode(errors="surrogateescape"))
    with pytest.raises(ValueError, match=f"^cannot restart from {re.escape(dat)}: "):
        WaterClustering.restart(dat)
    with pytest.raises(ValueError, match=re.escape(why)):
        WaterClustering.restart(dat)


@pytest.mark.parametrize(
    "edit",
    [
        "byte order mark",
        "blank lines above",
        "space and byte order mark",
        "note above the first line",
        None,
    ],
)
def test_a_checkpoint_is_no_results_file(tmp_path, monkeypatch, edit):
    _, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)
    if edit is not None:
        text = _WRITTEN_OTHERWISE[edit](Path(dat).read_text())
        Path(dat).write_bytes(text.encode())
    match = f"{re.escape(dat)} is a checkpoint, not a results file"
    with pytest.raises(ValueError, match=match):
        WaterClustering.create_from_file(dat)
    with pytest.raises(ValueError, match=match):
        read_results(dat)


@pytest.mark.parametrize("cut", [1, 2, 9, 33, 34])
def test_checkpoint_cut_in_its_first_line_is_no_data_file(tmp_path, monkeypatch, cut):
    # as a copy cut short leaves it, beside a results file: refused, not read as
    # the data file of an earlier version
    out, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)
    WaterClustering(30).save_results(out)
    text = Path(dat).read_text()
    assert text.index("\n") == 33
    Path(dat).write_text(text[:cut])
    with pytest.raises(ValueError, match=f"^cannot restart from {re.escape(dat)}: "):
        WaterClustering.restart(dat, out)
    # an empty data file stays one of an earlier version, as does one that ends
    # in a comment line under another
    for text in ("", "# my run\n#"):
        Path(dat).write_text(text)
        restarted = WaterClustering.restart(dat, out)
        assert restarted.water_type == []


@pytest.mark.parametrize(
    "comments",
    [
        "# water data of run 7\n# from my own tooling\n",
        "# a\n\n# b\n",
        "# a\n  # b\n",
        "#\n#\n#\n",
        "#\n",
        "# Conserved waters of run 7\n# more\n",
        "# ConservedWaterSearch checkpoints of run 7\n",
        "# conserved water search checkpoint data, run 7\n",
    ],
)
@pytest.mark.parametrize("header", ["none", "development"])
def test_restart_from_data_file_of_earlier_versions_with_comments(
    tmp_path, monkeypatch, header, comments
):
    # whatever comment lines it holds, a data file whose first line is not that
    # of a checkpoint restarts as an earlier version's
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *_four_sites())
    first = f"{_held(dat)}\n" if header == "development" else ""
    np.savetxt(dat, np.loadtxt(dat))
    rows, results = Path(dat).read_text(), Path(out).read_text()
    Path(dat).write_text(first + rows)
    reference = WaterClustering.restart(dat, out)
    Path(out).write_text(results)
    Path(dat).write_text(first + comments + rows)
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, reference)


@pytest.mark.parametrize(
    "options",
    [
        # floats for options that default to ints, ints among xi values
        {
            "kmeans_ang_cutoff": 120.0,
            "FCW_angdiff_cutoff": 5.0,
            "xiFCW": (0.03, 1),
            "xiHCW": [1, 0.01],
            "xiWCW": (1,),
        },
        # ints for options that default to floats; no water is found
        {
            "numbpct_oxygen": 1,
            "numbpct_hyd_orient_analysis": 1,
            "kmeans_inertia_cutoff": 1,
            "other_waters_hyd_minsamp_pct": 1,
            "weakly_explained": 1,
        },
    ],
    ids=["floats", "ints"],
)
def test_restart_saves_options_as_the_run_did(tmp_path, monkeypatch, options):
    out, dat = _checkpointed_files(tmp_path)
    checkpoints = []

    def kept_checkpoint(self, *args):
        _save_intermediate_data(self, *args)
        checkpoints.append(Path(dat).read_text())

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", kept_checkpoint)
        wc = WaterClustering(
            30,
            water_types_to_find=["onlyO"],
            output_file=out,
            restart_data_file=dat,
            **options,
        )
        # saved and read back, though oxygen clustering only uses numbpct_oxygen
        wc.run(*_four_sites())
    results = Path(out).read_bytes()
    assert len(checkpoints) >= 2
    for checkpoint in checkpoints:
        Path(dat).write_text(checkpoint)
        Path(out).unlink()
        _assert_same_results(WaterClustering.restart(dat, out), wc)
        assert Path(out).read_bytes() == results


def test_errors_of_a_restarted_scan_are_not_relabelled(tmp_path, monkeypatch):
    # only reading the files is: an error the clustering raises comes out as in
    # a fresh run
    _, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)

    def failing(self, *args):
        msg = "from the clustering"
        raise ValueError(msg)

    monkeypatch.setattr(WaterClustering, "_analyze_oxygen_clustering", failing)
    with pytest.raises(ValueError, match=r"^from the clustering$"):
        WaterClustering.restart(dat)


# a checkpoint whose first line was deleted or changed
_FIRST_LINE_CHANGED = {
    "deleted": lambda text: text.split("\n", 1)[1],
    "under a note, deleted": lambda text: "# my note\n" + text.split("\n", 1)[1],
    "a letter changed": lambda text: text.replace("Search", "Seerch", 1),
    "cut to its first word": lambda text: text.replace(" checkpoint\n", "\n", 1),
    "only its #": lambda text: "#\n" + text.split("\n", 1)[1],
}


@pytest.mark.parametrize("edit", _FIRST_LINE_CHANGED)
def test_checkpoint_with_its_first_line_changed_is_no_data_file(
    tmp_path, monkeypatch, edit
):
    # refused, also beside a results file, which it would else be restarted
    # from as the data file of an earlier version
    out, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)
    WaterClustering(30).save_results(out)
    Path(dat).write_text(_FIRST_LINE_CHANGED[edit](Path(dat).read_text()))
    match = (
        f"^cannot restart from {re.escape(dat)}: its line '# ConservedWaterSearch"
        " checkpoint' is missing or changed above '# waters 1 rows "
    )
    with pytest.raises(ValueError, match=match):
        WaterClustering.restart(dat, out)
    with pytest.raises(ValueError, match="is a checkpoint, not a results file"):
        read_results(dat)


@pytest.mark.parametrize("edit", [*_FIRST_LINE_CHANGED, "cut in its first line"])
def test_create_from_file_refuses_a_checkpoint_as_read_results_does(
    tmp_path, monkeypatch, edit
):
    _, dat, _ = _mid_run_checkpoint(tmp_path, monkeypatch)
    text = Path(dat).read_text()
    if edit == "cut in its first line":
        text = text[:9]
    else:
        text = _FIRST_LINE_CHANGED[edit](text)
    Path(dat).write_text(text)
    match = f"{re.escape(dat)} is a checkpoint, not a results file"
    with pytest.raises(ValueError, match=match):
        read_results(dat)
    with pytest.raises(ValueError, match=match):
        WaterClustering.create_from_file(dat)


def test_create_from_file_of_a_whole_first_line_is_no_cut_checkpoint(tmp_path):
    # the beginning of that line, ended, is no checkpoint cut short
    path = tmp_path / "results.dat"
    path.write_text("# Conserv\n")
    with pytest.raises(ValueError, match="fewer than 27 option lines"):
        read_results(str(path))
    with pytest.raises(ValueError, match="invalid literal for int"):
        WaterClustering.create_from_file(str(path))


def test_restart_from_a_data_file_named_as_compressed(tmp_path, monkeypatch):
    # its rows are read as the text it is, from the one handle its header is read
    # from, not by numpy from its name, which would take it as gzip
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = str(tmp_path / "results.dat"), str(tmp_path / "data.dat.gz")
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    assert _head(dat) == _MARKER
    _assert_same_results(WaterClustering.restart(dat, out), reference)


@pytest.mark.parametrize("header", ["none", "development"])
def test_restart_from_data_file_of_earlier_versions_after_a_byte_order_mark(
    tmp_path, monkeypatch, header
):
    # and blank lines, before the rows or the line of a development version
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *_four_sites())
    first = f"{_held(dat)}\n" if header == "development" else ""
    np.savetxt(dat, np.loadtxt(dat))
    # a water past the count, which only a development version's line drops
    results = Path(out).read_text() + "FCW 0 0 0 1 0 0 0 1 0\n"
    rows = Path(dat).read_text()
    Path(out).write_text(results)
    Path(dat).write_text(first + rows)
    reference = WaterClustering.restart(dat, out)
    Path(out).write_text(results)
    Path(dat).write_text(
        "\ufeff" + ("\n\n" if header == "development" else "") + first + rows
    )
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, reference)


def _head(path):
    with open(path) as f:
        return f.readline()


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_float32_rows_give_the_run_of_their_values_as_float64(
    tmp_path, monkeypatch, procedure
):
    # as get_orientations_from_positions gives them, in the dtype of the positions
    Odata, H1, H2 = _four_sites()
    coordsH = np.empty((2 * len(Odata), 3))
    coordsH[::2], coordsH[1::2] = Odata + H1, Odata + H2
    data = get_orientations_from_positions(
        Odata.astype(np.float32), coordsH.astype(np.float32)
    )
    assert {a.dtype for a in data} == {np.dtype(np.float32)}
    out, dat = _checkpointed_files(tmp_path)
    as_float64 = str(tmp_path / "float64.dat")
    reference = WaterClustering(
        30, clustering_procedure=procedure, output_file=as_float64
    )
    reference.run(*(a.astype(np.float64) for a in data))
    checkpoints = []

    def kept_checkpoint(self, *args):
        _save_intermediate_data(self, *args)
        checkpoints.append(Path(dat).read_text())

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", kept_checkpoint)
        wc = WaterClustering(
            30, clustering_procedure=procedure, output_file=out, restart_data_file=dat
        )
        wc.run(*data)
    _assert_same_results(wc, reference)
    assert Path(out).read_bytes() == Path(as_float64).read_bytes()
    # the rows read back are float64, as the run's were
    assert len(checkpoints) > 2
    for checkpoint in checkpoints:
        Path(dat).write_text(checkpoint)
        _assert_same_results(WaterClustering.restart(dat, out), reference)


def test_restart_of_a_run_with_other_numpy_print_options(tmp_path, monkeypatch):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    with np.printoptions(legacy="1.13"):
        _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, reference)


@pytest.mark.parametrize("value", [1, 0, None])
def test_restart_of_a_run_given_flags_that_are_not_bools(tmp_path, monkeypatch, value):
    data = _four_sites()
    flags = ("normalize_orientations", "plotreach", "plotend")
    options = dict.fromkeys(flags, value)
    reference = WaterClustering(30, **options)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat, **options)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, reference)
    # read back with the meaning they had
    assert [getattr(restarted, flag) for flag in flags] == [bool(value)] * 3


def test_restart_of_a_run_given_njobs_none_and_bools_for_verbose_and_debug(
    tmp_path, monkeypatch
):
    data = _four_sites()
    options = {"njobs": None, "verbose": True, "debugO": False, "debugH": False}
    reference = WaterClustering(30, **options)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat, **options)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    restarted = WaterClustering.restart(dat, out)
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


@pytest.mark.parametrize(
    "taken", ["", " digest 0123456789abcdef", " check 0123456789abcdef"]
)
def test_restart_from_data_file_of_development_versions(tmp_path, monkeypatch, taken):
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    # the rows under a line that counts the waters of the results file and says
    # where the scan goes on, which a check or digest, not read, may follow; a
    # water past the count is dropped and found again
    held = _held(dat)[2:]
    assert held == "waters 1 next FCW 0"
    np.savetxt(dat, np.loadtxt(dat), header=f"{held}{taken}")
    with open(out, "a") as f:
        f.write("FCW 0 0 0 1 0 0 0 1 0\n")
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, reference)
    assert _head(dat) == _MARKER


@pytest.mark.parametrize("named", ["as read", "relative", "through a link"])
def test_restart_saving_to_the_checkpoint_it_reads(tmp_path, monkeypatch, named):
    # each of its checkpoints replaces the one read whole, so a restart stopped
    # after one goes on from there
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    dat = _checkpointed_files(tmp_path)[1]
    wc = WaterClustering(30, restart_data_file=dat)
    _run_until_first_checkpoint(monkeypatch, wc.run, *data)
    monkeypatch.chdir(tmp_path)
    if named == "through a link":
        try:
            Path("link.dat").symlink_to("data.dat")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks not supported")
    data_file = {"relative": "data.dat", "through a link": "link.dat"}.get(named, dat)
    assert _held(dat) == "# waters 1 next FCW 0"
    _run_until_first_checkpoint(monkeypatch, WaterClustering.restart, data_file)
    # one checkpoint further
    assert re.match(r"# waters [2-7] next ", _held(dat))
    _assert_same_results(WaterClustering.restart(data_file), reference)
    assert _held(dat) == "# waters 8 finished"
    # no results file was saved, nor read
    link = ["link.dat"] if named == "through a link" else []
    assert sorted(os.listdir(tmp_path)) == ["data.dat", *link]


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
        wc.run(*_four_sites())
    with pytest.raises(ValueError, match=match):
        WaterClustering.restart(dat, out)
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
    wc.run(*_four_sites())
    assert renamed.count(out) > 1
    assert renamed.count(dat) > 2


def test_files_left_by_a_killed_run_are_replaced(tmp_path, monkeypatch):
    # a run killed while writing leaves its .tmp files: they are never read, and
    # a run or restart saving to the same names writes over them
    data = _four_sites()
    reference = WaterClustering(30)
    reference.run(*data)
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(30, output_file=out, restart_data_file=dat)
    runs = [
        functools.partial(wc.run, *data),
        functools.partial(WaterClustering.restart, dat, out),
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
        assert _held(dat) == "# waters 0 next FCW 0"
    restarted = WaterClustering.restart(dat, out)
    _assert_same_results(restarted, reference)


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_checkpoint_records_where_the_run_goes_on(tmp_path, monkeypatch, procedure):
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
        # "# waters N next TYPE K"
        held = _held(dat).split()
        checkpoints.append((held[3:6], self.water_type[-1:], fitted[-1:]))

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_fit_hdbscan", recording_fit)
        m.setattr(WaterClustering, "_save_intermediate_data", recording_checkpoint)
        wc = WaterClustering(
            30, clustering_procedure=procedure, output_file=out, restart_data_file=dat
        )
        wc.run(*_four_sites())
    # the first as the scan starts, then one after each clustering that found
    # waters and one finished
    assert len(checkpoints) > 4
    for scan, water_type, min_samples in checkpoints[1:-1]:
        k = wc.min_samples.index(min_samples[0])
        next_k = 0 if procedure == "MSRC" else k + 1
        assert scan == ["next", water_type[0], str(next_k)]


def test_restart_goes_on_from_the_recorded_min_samples(tmp_path, monkeypatch):
    out, dat = _checkpointed_files(tmp_path)
    wc = WaterClustering(
        30, clustering_procedure="SC", output_file=out, restart_data_file=dat
    )
    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_add_water_solutions", _crash)
        with pytest.raises(_SimulatedCrashError):
            wc.run(*_four_sites())
    # past its one min_samples, no FCW scan is left
    assert _held(dat) == "# waters 0 next FCW 0"
    text = Path(dat).read_text()
    Path(dat).write_text(text.replace("next FCW 0", "next FCW 1", 1))
    wc = WaterClustering.restart(dat, out)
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


@pytest.mark.parametrize("procedure", _PROCEDURES)
def test_restart_from_any_checkpoint_ends_as_the_run(tmp_path, monkeypatch, procedure):
    # a set on which scanning the rows left again from the first water type and
    # min_samples finds other waters
    data = _sites_and_noise(28)
    out, dat = _checkpointed_files(tmp_path)
    checkpoints = []

    def kept_checkpoint(self, *args):
        _save_intermediate_data(self, *args)
        checkpoints.append(Path(dat).read_text())

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", kept_checkpoint)
        wc = WaterClustering(
            30, clustering_procedure=procedure, output_file=out, restart_data_file=dat
        )
        wc.run(*data)
    results = Path(out).read_bytes()
    # the first as the scan starts, then one after each water found and one of
    # the finished run, from which a restart adds nothing
    assert len(checkpoints) >= 2
    restart = functools.partial(WaterClustering.restart, dat, out)
    for checkpoint, interrupted in itertools.product(checkpoints, [False, True]):
        # a restart reads the checkpoint only
        Path(dat).write_text(checkpoint)
        Path(out).unlink(missing_ok=True)
        if interrupted:
            # a restart that stops at its own first checkpoint, before any water
            with monkeypatch.context() as m:
                m.setattr(WaterClustering, "_add_water_solutions", _crash)
                try:
                    restart()
                except _SimulatedCrashError:
                    pass
        _assert_same_results(restart(), wc)
        # options too are saved as the run saved them
        assert Path(out).read_bytes() == results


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
        wc = WaterClustering(
            30, clustering_algorithm="HDBSCAN_GPU", clustering_procedure="SC"
        )
        wc.run(*rows)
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
        wc.run(*rows)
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
    wc = WaterClustering(30, clustering_procedure="SC", restart_data_file=dat)
    wc.run(rows[:, :3], rows[:, 3:6], rows[:, 6:])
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
        wc = WaterClustering(30, clustering_procedure="SC", restart_data_file=str(dat))
        wc.run(given[:, :3], given[:, 3:6], given[:, 6:])
        assert given.tobytes() == before.tobytes()
        runs.append(wc)
        files.append(dat.read_bytes())
    assert runs[0].water_type == ["FCW"]
    _assert_same_results(runs[1], runs[0])
    assert files[0] == files[1]


def _umbrella_sites(nsnaps=40, seed=0):
    """Oxygens and hydrogen orientations of three sites, by snapshot.

    Two sites whose second hydrogen moves freely around the first, one with
    both hydrogens fixed.
    """
    rng = np.random.default_rng(seed)
    angle = np.deg2rad(104.5)

    def on_cone(main, azimuths):
        e1 = np.cross(main, [0.3, 0.5, 0.8])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(main, e1)
        ring = np.outer(np.cos(azimuths), e1) + np.outer(np.sin(azimuths), e2)
        return np.cos(angle) * main + np.sin(angle) * ring

    oxygens, h1s, h2s = [], [], []
    for centre, main, free in (
        ([0.0, 0.0, 0.0], np.array([1.0, 0, 0]), True),
        ([6.0, 0.0, 0.0], np.array([0, 1.0, 0]), True),
        ([0.0, 6.0, 0.0], np.array([0, 0, 1.0]), False),
    ):
        oxygens.append(centre + rng.normal(0, 0.05, (nsnaps, 3)))
        azimuths = rng.uniform(0, 2 * np.pi, nsnaps) if free else np.zeros(nsnaps)
        h1 = main + rng.normal(0, 0.03, (nsnaps, 3))
        h2 = on_cone(main, azimuths) + rng.normal(0, 0.03, (nsnaps, 3))
        h1s.append(h1 / np.linalg.norm(h1, axis=1, keepdims=True))
        h2s.append(h2 / np.linalg.norm(h2, axis=1, keepdims=True))
    # snapshot by snapshot, as a trajectory gives them
    return [np.stack(a, axis=1).reshape(-1, 3) for a in (oxygens, h1s, h2s)]


def test_restart_after_each_checkpoint_of_a_run_with_umbrella_waters(
    tmp_path, monkeypatch
):
    # a run holding two HCWs whose second hydrogen moves freely (H2 equal to
    # H1), interrupted after each of its checkpoints and restarted, ends as the
    # run not interrupted
    data = _umbrella_sites()
    reference = WaterClustering(40)
    reference.run(*data)
    umbrellas = [
        t == "HCW" and np.array_equal(h1, h2)
        for t, h1, h2 in zip(
            reference.water_type, reference.waterH1, reference.waterH2, strict=True
        )
    ]
    assert sum(umbrellas) == 2
    out, dat = _checkpointed_files(tmp_path)
    counted = []

    def count(self, *rows):
        _save_intermediate_data(self, *rows)
        counted.append(len(rows[0]))

    with monkeypatch.context() as m:
        m.setattr(WaterClustering, "_save_intermediate_data", count)
        WaterClustering(40, output_file=out, restart_data_file=dat).run(*data)
    for stop in range(1, len(counted)):
        calls = []

        def crash_after(self, *rows, stop=stop, calls=calls):
            _save_intermediate_data(self, *rows)
            calls.append(1)
            if len(calls) == stop:
                raise _SimulatedCrashError

        with monkeypatch.context() as m:
            m.setattr(WaterClustering, "_save_intermediate_data", crash_after)
            with pytest.raises(_SimulatedCrashError):
                WaterClustering(40, output_file=out, restart_data_file=dat).run(*data)
        _assert_same_results(WaterClustering.restart(dat, out), reference)
