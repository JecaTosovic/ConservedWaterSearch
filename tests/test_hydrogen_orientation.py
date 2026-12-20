"""Unit and regression test for the ConservedWaterSearch package."""

# Import package, test suite, and other packages as needed
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

import inspect
import types
import warnings

import numpy as np
import pytest

import ConservedWaterSearch.hydrogen_orientation
from ConservedWaterSearch.utils import read_results
from ConservedWaterSearch.water_clustering import WaterClustering
from tests.synthetic_cluster_data import (
    WATER_ANGLE_DEG,
    _orthonormal_basis,
    _random_unit,
    _ring,
    _site,
    _spread,
)

make_ho_plots = 0


# every file in tests/data holds the two hydrogen orientations of each molecule
# in two consecutive rows (H1, then H2)
@pytest.mark.parametrize(
    "data_file",
    [
        "tests/data/conserved_sample_FCW.dat",
        "tests/data/conserved_sample_FCW2.dat",
        "tests/data/dispersed_sample_HCW.dat",
        "tests/data/dispersed_sample_HCW2.dat",
        "tests/data/circ_sample_HCW.dat",
        "tests/data/circ_sample_HCW2.dat",
        "tests/data/circ_sample_HCW3.dat",
        "tests/data/sample_WCW.dat",
        "tests/data/sample_circular_only_WCW.dat",
        "tests/data/dispersed_sample_WCW.dat",
        "tests/data/2_by_2_WCW.dat",
        "tests/data/dispersed_sample_not_conserved.dat",
        "tests/data/not_conserved.dat",
        "tests/data/rotor_sample_HCW.dat",
        "tests/data/bimodal_sample_HCW.dat",
        "tests/data/bimodal_sample_HCW2.dat",
        "tests/data/three_state_sample_WCW.dat",
        "tests/data/three_state_sample_WCW2.dat",
        "tests/data/three_state_sample_WCW3.dat",
        "tests/data/three_state_sample_WCW4.dat",
        "tests/data/three_state_sample_WCW5.dat",
    ],
)
def test_water_types_from_files(data_file):
    orientations = np.loadtxt(data_file)
    data_label = data_file.split("/")[-1].split(".")[0]
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations, debugH=make_ho_plots
    )
    if make_ho_plots > 0 and plt is not None:
        plt.show()
    # sample_circular_only_WCW: its one pair at the water angle is a single
    # water that 4 of 185 molecules have, not several preferred orientations
    if "not_conserved" in data_label or data_label == "sample_circular_only_WCW":
        assert len(res) == 0
    else:
        assert len(res) > 0
        assert res[0][2] in data_label.upper()


def test_water_types(water_data):
    orientations, expected = water_data
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations, debugH=make_ho_plots
    )
    if make_ho_plots > 0 and plt is not None:
        plt.show()
    if expected is None:
        assert len(res) == 0
    else:
        assert len(res) > 0
        if isinstance(expected, set):
            assert res[0][2] in expected
        else:
            assert res[0][2] == expected


@pytest.mark.parametrize(
    ("orientations", "expected"),
    [
        (
            np.asarray([[[1]]]),
            pytest.raises(ValueError, match="Orientations have to be a 2D array"),
        ),
        (
            np.asarray([[1, 0], [0, 1]]),
            pytest.raises(
                ValueError, match="Orientations must be vectors of dimension 3"
            ),
        ),
        (
            np.asarray([[1, 0, 0]]),
            pytest.raises(
                ValueError,
                match=(
                    "Number of orientations must be even!"
                    " Each water molecule has 2 hydrogen atoms!"
                ),
            ),
        ),
        (
            np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            pytest.raises(
                ValueError,
                match=(
                    "Number of orientations must be even!"
                    " Each water molecule has 2 hydrogen atoms!"
                ),
            ),
        ),
    ],
)
def test_invalid_orientations(orientations, expected):
    with expected:
        ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            orientations
        )


@pytest.mark.parametrize("normalize_orientations", [True, False])
def test_orientation_normalization(
    orientations_normalized, orientations_not_normalized, normalize_orientations
):
    w1 = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations_normalized
        if normalize_orientations
        else orientations_not_normalized
    )
    w2 = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations_not_normalized, normalize_orientations=normalize_orientations
    )
    assert w1 == w2


def test_orientation_valid_input():
    # a single water is valid input, but two orientations make no clusters
    orientations = np.asarray([[1, 0, 0], [0, 1, 0]])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations
    )
    assert res == []


def test_analysis_keeps_numpy_print_options():
    orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
    with np.printoptions(precision=7):
        ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            orientations
        )
        assert np.get_printoptions()["precision"] == 7


@pytest.mark.parametrize("plot", ["__plot3Dorients", "__plotreachability"])
def test_plots_without_matplotlib(monkeypatch, plot):
    monkeypatch.setattr(ConservedWaterSearch.hydrogen_orientation, "plt", None)
    plot_function = getattr(ConservedWaterSearch.hydrogen_orientation, plot)
    with pytest.raises(ImportError, match="install matplotlib"):
        plot_function(111, np.zeros(2), np.zeros((2, 3)), None)


def _turned(v, axis, angle_deg):
    """V turned by angle_deg about axis."""
    axis = axis / np.linalg.norm(axis)
    t = np.deg2rad(angle_deg)
    return (
        v * np.cos(t)
        + np.cross(axis, v) * np.sin(t)
        + axis * np.dot(axis, v) * (1 - np.cos(t))
    )


def _rotated(rng, centre, angle_deg):
    """Unit vector angle_deg away from centre, in a random direction."""
    e1, _ = _orthonormal_basis(rng, centre)
    t = np.deg2rad(angle_deg)
    return np.cos(t) * centre + np.sin(t) * e1


@pytest.mark.parametrize(("angle", "expected"), [(40.0, []), (104.5, ["FCW"])])
def test_fcw_needs_water_angle(angle, expected):
    rng = np.random.default_rng(7)
    h1 = _random_unit(rng)
    orientations = np.vstack(
        [_ring(rng, h1, 30), _ring(rng, _rotated(rng, h1, angle), 30)]
    )
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations
    )
    assert [r[2] for r in res] == expected


@pytest.mark.parametrize(("n_split", "n_tight"), [(16, 28), (14, 32)])
@pytest.mark.parametrize(("mean_angle", "expected"), [(104.5, ["FCW"]), (109.9, [])])
def test_fcw_checks_both_mean_angles(n_split, n_tight, mean_angle, expected):
    # one cluster spread evenly over 24 deg either side of mean_angle (one peak)
    # from a tight one: the mean angles seen from each side differ by ~0.6 deg,
    # so at 109.9 only one is within 5 deg of 104.5; which side is which depends
    # on the bigger cluster
    rng = np.random.default_rng(3)
    tight = _random_unit(rng)
    e1, _ = _orthonormal_basis(rng, tight)

    def at(angle):
        t = np.deg2rad(angle)
        return np.cos(t) * tight + np.sin(t) * e1

    orientations = np.vstack(
        [
            [at(mean_angle + x) for x in np.linspace(-24, 24, 2 * n_split)],
            _ring(rng, tight, n_tight),
        ]
    )
    res = ConservedWaterSearch.hydrogen_orientation.find_fully_conserved_orientations(
        orientations
    )
    assert [r[2] for r in res] == expected


def test_fcw_kmeans_is_seeded(monkeypatch):
    ho = ConservedWaterSearch.hydrogen_orientation
    kmeans = ho.KMeans
    seeds = []

    def spy(*args, **kwargs):
        seeds.append(kwargs.get("random_state"))
        return kmeans(*args, **kwargs)

    monkeypatch.setattr(ho, "KMeans", spy)
    ho.find_fully_conserved_orientations(np.random.default_rng(0).normal(size=(20, 3)))
    assert seeds
    assert None not in seeds


def test_wcw_counts_each_cluster_once():
    # hub a pairs with b and c (151 deg apart), -a is unrelated: a, b and c
    # explain 40 of 60 orientations, below weakly_explained=0.7
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    b = _rotated(rng, a, WATER_ANGLE_DEG)
    c = 2 * np.dot(a, b) * a - b
    orientations = np.vstack(
        [_ring(rng, a, 20), _ring(rng, b, 10), _ring(rng, c, 10), _ring(rng, -a, 20)]
    )
    ho = ConservedWaterSearch.hydrogen_orientation
    assert ho.find_weakly_conserved_orientations(orientations) == []
    assert ho.hydrogen_orientation_analysis(orientations) == []


@pytest.mark.parametrize("consecutive", [False, True])
def test_wcw_credits_cluster_whose_partner_is_used(consecutive):
    # hub a pairs with b and c (104.5 deg either side), d is at 104.5 deg only
    # from b, -b is unrelated: a, b, c explain 38 of 60 orientations; d, whose only
    # partner b is also paired with a, brings it to 52 > 42 and is a water with b.
    # The molecules, rows k and k + 30 or the same in consecutive rows, hold a
    # and c or d, b and d or -b: a pairs with c, the partner it shares molecules
    # with, not with b
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    e1, e2 = _orthonormal_basis(rng, a)
    t = np.deg2rad(WATER_ANGLE_DEG)
    b = np.cos(t) * a + np.sin(t) * e1
    c = np.cos(t) * a - np.sin(t) * e1
    d = np.cos(t) * b + np.sin(t) * e2
    orientations = np.vstack(
        [
            _ring(rng, a, 14),
            _ring(rng, b, 14),
            _ring(rng, c, 10),
            _ring(rng, d, 14),
            _ring(rng, -b, 8),
        ]
    )
    if consecutive:
        orientations = np.stack([orientations[:30], orientations[30:]], axis=1)
        orientations = orientations.reshape(60, 3)
    res = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations(
        orientations
    )
    names = {"a": a, "b": b, "c": c, "d": d}
    assert _pair_names(res, names) == ["ac", "bd"]
    assert {r[2] for r in res} == {"WCW"}


def test_isotropic_orientations_false_positive_bound():
    # isotropic orientations of 30 molecules labelled WCW (where the analysis
    # labels them), 120 draws: 54 with the WCW angles to the mean vector, 40
    # with the angles to the mean direction
    find = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations
    n_labelled = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        for _ in range(40):
            orientations = rng.normal(size=(60, 3))
            orientations /= np.linalg.norm(orientations, axis=1, keepdims=True)
            n_labelled += len(find(orientations, xi=0.001)) > 0
    assert n_labelled <= 47
    # and labelled conserved by the whole analysis: 17 of 40 (9 to 17 for other
    # seeds)
    rng = np.random.default_rng(0)
    analysis = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis
    n_labelled = sum(len(analysis(rng.normal(size=(60, 3)))) > 0 for _ in range(40))
    assert n_labelled <= 23


def test_all_noise_orientations_find_nothing(monkeypatch, agg_pyplot):
    ho = ConservedWaterSearch.hydrogen_orientation

    class AllNoise(ho.OPTICS):
        def fit(self, X, y=None):
            super().fit(X)
            self.labels_ = np.full(len(X), -1)
            return self

    monkeypatch.setattr(ho, "OPTICS", AllNoise)
    orientations = np.loadtxt("tests/data/dispersed_sample_HCW.dat")
    assert ho.find_half_conserved_orientations(orientations) == []
    # debug output and plots take the same path
    assert ho.find_half_conserved_orientations(orientations, verbose=2, debugH=2) == []
    assert ho.hydrogen_orientation_analysis(orientations) == []


@pytest.mark.parametrize("plotreach", [False, True])
def test_orientation_debug_plot_layout(agg_pyplot, plotreach):
    ho = ConservedWaterSearch.hydrogen_orientation
    orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
    cc = ho.OPTICS(min_samples=5).fit(orientations)
    plot = getattr(ho, "__hydrogen_orient_plots")
    plot(cc.labels_, orientations, cc, "", "", True, 1, plotreach)
    axes = agg_pyplot.gcf().axes
    # the 3D plot takes the left half next to the reachability plot, else all
    expected = [(1, 2, 0, 0), (1, 2, 1, 1)] if plotreach else [(1, 1, 0, 0)]
    assert [ax.get_subplotspec().get_geometry() for ax in axes] == expected
    assert axes[0].name == "3d"


def test_reachability_plot_shows_the_labels_used(agg_pyplot):
    # HCW plots the clusters it grew, in 3D and along the reachability
    ho = ConservedWaterSearch.hydrogen_orientation
    orientations = np.loadtxt("tests/data/conserved_sample_FCW.dat")
    cc = ho.OPTICS(min_samples=5).fit(orientations)
    grown = np.zeros(len(orientations), dtype=int)
    plot = getattr(ho, "__hydrogen_orient_plots")
    plot(grown, orientations, cc, "", "", True, 1, True)
    legend = agg_pyplot.gcf().axes[1].get_legend().get_texts()
    assert [t.get_text().split(" ")[0] for t in legend] == ["0"]


def test_water_types_do_not_depend_on_order_of_which(water_data):
    # guard only: the analysis has always checked FCW, HCW, WCW in this order
    orientations, _ = water_data
    ho = ConservedWaterSearch.hydrogen_orientation
    res = ho.hydrogen_orientation_analysis(orientations)
    res_reversed = ho.hydrogen_orientation_analysis(
        orientations, which=("WCW", "HCW", "FCW")
    )
    assert [r[2] for r in res_reversed] == [r[2] for r in res]


# sites of earlier synthetic sets whose result flipped with the order of their 30
# molecules: the HCW's shared hydrogen direction, or the (H1, H2) directions of
# the states the site was built from; and the number of waters
ORDER_SITES = {
    # the other hydrogen at evenly spread azimuths around the first: one water
    # whose second hydrogen is the first
    "rotor_sample_HCW": ([[(-0.36, -0.919, 0.157)]], 1),
    # HCW with the other hydrogen in two states (sites (24, 18, 0) of both sets)
    "bimodal_sample_HCW": (
        [
            [(-0.234, 0.214, 0.948), (-0.634, -0.729, -0.257)],
            [(-0.234, 0.214, 0.948), (0.847, -0.528, 0.058)],
        ],
        2,
    ),
    "bimodal_sample_HCW2": (
        [
            [(0.897, 0.299, 0.327), (0.201, -0.641, -0.741)],
            [(0.897, 0.299, 0.327), (-0.49, 0.847, -0.206)],
        ],
        2,
    ),
    "three_state_sample_WCW": (
        [
            [(-0.551, -0.693, -0.464), (0.037, -0.305, 0.952)],
            [(0.47, 0.636, 0.613), (-0.443, 0.587, -0.678)],
            [(0.269, 0.149, -0.951), (-0.814, -0.579, -0.058)],
        ],
        3,
    ),
    "three_state_sample_WCW2": (
        [
            [(-0.557, 0.335, -0.76), (0.305, 0.828, 0.471)],
            [(0.11, 0.747, 0.656), (0.76, 0.115, -0.64)],
            [(0.67, 0.46, -0.582), (-0.538, -0.559, -0.631)],
        ],
        3,
    ),
    "three_state_sample_WCW3": (
        [
            [(0.213, -0.314, -0.925), (0.16, -0.8, 0.578)],
            [(-0.456, -0.429, 0.78), (0.026, -0.715, -0.699)],
            [(-0.258, 0.949, 0.183), (0.953, 0.053, -0.297)],
        ],
        3,
    ),
    # OPTICS splits a direction of the second state into several clusters
    "three_state_sample_WCW4": (
        [
            [(-0.037, 0.811, 0.584), (-0.875, -0.459, 0.153)],
            [(-0.944, -0.313, -0.1), (-0.004, 0.929, -0.37)],
            [(0.912, 0.4, -0.091), (-0.346, 0.358, 0.867)],
        ],
        3,
    ),
    "three_state_sample_WCW5": (
        [
            [(0.576, -0.641, -0.507), (-0.3, 0.663, -0.685)],
            [(0.534, 0.513, -0.673), (-0.714, -0.449, -0.537)],
            [(-0.535, -0.399, -0.745), (0.916, -0.385, -0.116)],
        ],
        3,
    ),
}


def _angle(a, b):
    cos = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _molecules_in_order(h1, h2, seed):
    """The molecules in another order, half of them with H1 and H2 swapped.

    In consecutive rows for an even seed, H1s then H2s for an odd one.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(h1))
    swap = rng.random(len(h1)) < 0.5
    first = np.where(swap[:, None], h2[perm], h1[perm])
    second = np.where(swap[:, None], h1[perm], h2[perm])
    if seed % 2:
        return np.vstack([first, second])
    return np.stack([first, second], axis=1).reshape(-1, 3)


def _pair_names(res, names):
    return sorted(
        "".join(sorted(min(names, key=lambda k: _angle(v, names[k])) for v in r[:2]))
        for r in res
    )


# HCW files and the number of waters their second hydrogen gives, from its
# azimuth around the first: one peak (dispersed_sample_HCW, its few noise
# orientations no water), one broad peak (circ_sample_HCW2), a main peak and a
# smaller one (circ_sample_HCW, circ_sample_HCW3), two states
# (bimodal_sample_HCW); and whether that holds in every order of the molecules
# (in some orders dispersed_sample_HCW's main hydrogen spreads too widely for an
# HCW, and circ_sample_HCW3's smaller peak is left among noise)
BUNDLED_HCW = {
    "dispersed_sample_HCW": (1, False),
    "circ_sample_HCW": (2, True),
    "circ_sample_HCW2": (1, True),
    "circ_sample_HCW3": (2, False),
    "bimodal_sample_HCW": (2, True),
}


@pytest.mark.parametrize("name", sorted(BUNDLED_HCW))
def test_waters_of_the_bundled_hcw_files(name):
    orientations = np.loadtxt(f"tests/data/{name}.dat")
    n_waters, every_order = BUNDLED_HCW[name]
    orders = [orientations]
    if every_order:
        orders += [
            _molecules_in_order(orientations[0::2], orientations[1::2], seed)
            for seed in range(6)
        ]
    for o in orders:
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(o)
        assert [r[2] for r in res] == ["HCW"] * n_waters
        assert not any(np.array_equal(r[0], r[1]) for r in res)


@pytest.mark.parametrize("name", sorted(ORDER_SITES))
def test_same_result_in_six_orders_of_molecules(name):
    orientations = np.loadtxt(f"tests/data/{name}.dat")
    states, n_waters = ORDER_SITES[name]
    for seed in range(6):
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            _molecules_in_order(orientations[0::2], orientations[1::2], seed)
        )
        assert {r[2] for r in res} == {name.split("_")[-1][:3]}
        assert len(res) == n_waters
        if len(states[0]) == 1:
            # a free second hydrogen: one water, both hydrogens the shared one
            assert np.array_equal(res[0][0], res[0][1])
            assert _angle(res[0][0], states[0][0]) < 5
            continue
        # every water is one of the built states (no direction from noise, no
        # pair of directions from two states), and every built state is one water
        found = []
        for r in res:
            state = [
                k
                for k, (h1, h2) in enumerate(states)
                if max(_angle(r[0], h1), _angle(r[1], h2)) < 5
                or max(_angle(r[0], h2), _angle(r[1], h1)) < 5
            ]
            assert len(state) == 1
            found.append(state[0])
        assert sorted(found) == list(range(len(states)))


def test_fcw_angles_to_the_mean_vector():
    # both hydrogens on rings of 30 orientations 25.5 deg around their directions:
    # the angles of one ring to the other's mean direction spread by more than the
    # FCW cutoff of 17 deg, to its mean vector (shorter by cos 25.5) by less; the
    # FCW cutoffs are calibrated on the mean vector
    rng = np.random.default_rng(0)
    h1 = _random_unit(rng)
    h2 = _rotated(rng, h1, WATER_ANGLE_DEG)
    radius = np.tan(np.deg2rad(25.5))
    orientations = np.vstack([_ring(rng, h1, 30, radius), _ring(rng, h2, 30, radius)])
    res = ConservedWaterSearch.hydrogen_orientation.find_fully_conserved_orientations(
        orientations
    )
    assert [r[2] for r in res] == ["FCW"]


def test_hcw_angles_to_the_mean_vector():
    # the shared hydrogen on a ring of 40 orientations 20 deg around its direction,
    # the other on two rings of 20 orientations 25.5 deg around two directions on
    # its cone: their angles to the shared mean direction spread by more than the
    # HCW cutoff of 17 deg, to its mean vector (shorter by cos 20) by less; the
    # HCW cutoffs are calibrated on the mean vector
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    e1, _ = _orthonormal_basis(rng, a)
    t = np.deg2rad(WATER_ANGLE_DEG)
    radius = np.tan(np.deg2rad(25.5))
    orientations = np.vstack(
        [
            _ring(rng, a, 40, np.tan(np.deg2rad(20))),
            _ring(rng, np.cos(t) * a + np.sin(t) * e1, 20, radius),
            _ring(rng, np.cos(t) * a - np.sin(t) * e1, 20, radius),
        ]
    )
    res = ConservedWaterSearch.hydrogen_orientation.find_half_conserved_orientations(
        orientations, min_samp_data_size_pct=0.15, xi=0.05
    )
    assert [r[2] for r in res] == ["HCW", "HCW"]


# two pairs of directions at the water angle, neither near it from x or from x
# turned 104.5 deg about z
WCW_ELSEWHERE = [(0.511, -0.678, -0.529), (-0.666, 0.372, -0.647)]
WCW_ELSEWHERE += [(-0.966, 0.029, 0.258), (0.355, -0.819, 0.451)]


@pytest.mark.parametrize(("radius_deg", "n_waters"), [(30, 2), (35, 0)])
def test_wcw_pair_angles_to_the_mean_direction(radius_deg, n_waters):
    # two rings of 30 orientations around two directions at the water angle and
    # a tight pair of 30 elsewhere: at 35 deg the angles of each ring to the mean
    # direction of the other spread by more than the WCW cutoff of 22.5 deg (to
    # the shorter mean vector by less), leaving the tight pair alone, no WCW
    rng = np.random.default_rng(0)
    x, _, z = np.eye(3)
    radius = np.tan(np.deg2rad(radius_deg))
    orientations = np.vstack(
        [
            _ring(rng, x, 30, radius),
            _ring(rng, _turned(x, z, WATER_ANGLE_DEG), 30, radius),
        ]
        + [_ring(rng, d / np.linalg.norm(d), 30) for d in WCW_ELSEWHERE[:2]]
    )
    res = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations(
        orientations, xi=0.05
    )
    assert len(res) == n_waters


@pytest.mark.parametrize(("radius_deg", "n_waters"), [(30, 2), (35, 0)])
def test_wcw_triplet_angles_to_the_mean_direction(radius_deg, n_waters):
    # a ring of 30 orientations 25 deg around a, two rings of 15 around two
    # directions on its cone, either side: at 35 deg the angles of the two rings
    # together to a's mean direction spread by more than the WCW cutoff (to its
    # shorter mean vector by less); at 30 deg a is a water with each ring
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    e1, _ = _orthonormal_basis(rng, a)
    t = np.deg2rad(WATER_ANGLE_DEG)
    radius = np.tan(np.deg2rad(radius_deg))
    orientations = np.vstack(
        [
            _ring(rng, a, 30, np.tan(np.deg2rad(25))),
            _ring(rng, np.cos(t) * a + np.sin(t) * e1, 15, radius),
            _ring(rng, np.cos(t) * a - np.sin(t) * e1, 15, radius),
        ]
    )
    res = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations(
        orientations, xi=0.05
    )
    assert len(res) == n_waters


@pytest.mark.parametrize("triplet", [False, True])
def test_wcw_explained_by_angles_to_the_mean_direction(monkeypatch, triplet):
    # clusters handed to the WCW check as they are (no OPTICS): rings of 12 around
    # x and its partner at the water angle, 34 deg wide (or x 25 deg wide with two
    # rings of 6, 34 deg wide, either side on its cone), and two tight pairs of 12
    # and of 6 elsewhere. Seen from x's mean direction the rings spread by more
    # than the WCW cutoff, so only the tight pairs are explained, 36 of 60: not
    # WCW. To the shorter mean vector they spread by less (48 of 60 explained)
    ho = ConservedWaterSearch.hydrogen_orientation
    rng = np.random.default_rng(0)
    x, y, z = np.eye(3)
    wide = np.tan(np.deg2rad(34))
    if triplet:
        t = np.deg2rad(WATER_ANGLE_DEG)
        others = [(0.837, 0.545, -0.057), (0.32, -0.947, 0.039)]
        others += [(0.524, -0.547, -0.653), (0.353, 0.929, -0.111)]
        rings = [_ring(rng, x, 12, np.tan(np.deg2rad(25)))] + [
            _ring(rng, np.cos(t) * x + s * np.sin(t) * y, 6, wide) for s in (1, -1)
        ]
    else:
        others = WCW_ELSEWHERE
        rings = [_ring(rng, d, 12, wide) for d in (x, _turned(x, z, WATER_ANGLE_DEG))]
    sizes = [len(r) for r in rings] + [12, 12, 6, 6]
    orientations = np.vstack(
        rings
        + [
            _ring(rng, d / np.linalg.norm(d), m)
            for d, m in zip(others, sizes[-4:], strict=True)
        ]
    )
    labels = np.repeat(np.arange(len(sizes)), sizes)

    class Given(ho.OPTICS):
        def fit(self, X, y=None):
            self.labels_ = labels
            return self

    monkeypatch.setattr(ho, "OPTICS", Given)
    assert ho.find_weakly_conserved_orientations(orientations) == []


def test_wcw_reports_no_water_it_cannot_pair(capsys):
    # H1s around a, H2s evenly around a's cone: OPTICS finds a and the cone as two
    # clusters, the cone counts as explained (at the water angle from a), but its
    # mean points away from a, so no pair is at the water angle both ways
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    e1, e2 = _orthonormal_basis(rng, a)
    t = np.deg2rad(WATER_ANGLE_DEG)
    phi = 2 * np.pi * np.arange(30) / 30
    cone = np.cos(t) * a + np.sin(t) * (
        np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    )
    orientations = np.vstack([_ring(rng, a, 30), cone])
    ho = ConservedWaterSearch.hydrogen_orientation
    assert ho.find_weakly_conserved_orientations(orientations, verbose=1) == []
    assert "weakly found" not in capsys.readouterr().out


def test_angles_to_zero_mean_direction():
    angles = ConservedWaterSearch.hydrogen_orientation.__dict__[
        "__angles_to_mean_direction"
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = angles(
            np.array([[2.0, 0, 0], [0, 0, 0]]),
            np.array([[1.0, 0, 0], [-1, 0, 0]]),
            True,
        )
        assert res.tolist() == [90.0, 90.0]
        # the angles to the mean direction do not depend on the vector lengths
        res = angles(np.array([[0, 3.0, 0]]), np.array([[1.0, 1, 0], [1, 1, 0]]), True)
    assert res == pytest.approx([45.0])


def test_no_warning_for_a_zero_length_orientation():
    orientations = np.vstack(
        [np.loadtxt("tests/data/2_by_2_WCW.dat"), np.zeros((2, 3))]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            orientations, normalize_orientations=False
        )
    assert [r[2] for r in res] == ["WCW", "WCW"]


def test_hcw_growth_does_not_depend_on_vector_length():
    ho = ConservedWaterSearch.hydrogen_orientation
    whole = ho.__dict__["__whole_xi_clusters"]
    orientations = np.loadtxt("tests/data/three_state_sample_WCW2.dat")
    cc = ho.OPTICS(min_samples=4, xi=0.05).fit(orientations)
    grown = whole(cc, orientations, 17.0)
    assert np.count_nonzero(grown != cc.labels_)
    assert np.array_equal(whole(cc, 3 * orientations, 17.0), grown)


def test_hcw_growth_without_noise():
    # an enclosing xi cluster of two clusters 3 deg apart and no noise is one
    ho = ConservedWaterSearch.hydrogen_orientation
    a = np.array([1.0, 0, 0])
    b = _turned(a, np.array([0, 0, 1.0]), 3)
    rng = np.random.default_rng(0)
    orientations = np.vstack([_ring(rng, a, 5), _ring(rng, b, 5)])
    cc = types.SimpleNamespace(
        labels_=np.repeat([0, 1], 5),
        ordering_=np.arange(10),
        cluster_hierarchy_=np.array([[0, 4], [5, 9], [0, 9]]),
    )
    grow = ho.__dict__["__whole_xi_clusters"]
    assert grow(cc, orientations, 17.0).tolist() == [0] * 10
    # two states of 20 scattered 2 deg, 12 deg apart: within half the cutoff of
    # their mean direction, but two peaks, so not one cluster
    orientations = np.vstack(
        [_disc(a, 20, 2.0), _disc(_turned(a, np.array([0, 0, 1.0]), 12), 20, 2.0)]
    )
    cc = types.SimpleNamespace(
        labels_=np.repeat([0, 1], 20),
        ordering_=np.arange(40),
        cluster_hierarchy_=np.array([[0, 19], [20, 39], [0, 39]]),
    )
    assert grow(cc, orientations, 17.0).tolist() == cc.labels_.tolist()


def test_molecule_rows_in_either_layout():
    rows = ConservedWaterSearch.hydrogen_orientation.__dict__["__molecule_rows"]
    # 29 rigid molecules of one state turned a little: in consecutive rows, rows
    # k and k + 29 pair an H1 with an H2 of another molecule, also near the water
    # angle (by accident), the consecutive rows are nearer
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    b = _rotated(rng, a, WATER_ANGLE_DEG)
    turns = [(_random_unit(rng), rng.normal(scale=8.0)) for _ in range(29)]
    h1 = np.array([_turned(a, axis, t) for axis, t in turns])
    h2 = np.array([_turned(b, axis, t) for axis, t in turns])
    first, second = rows(np.stack([h1, h2], axis=1).reshape(58, 3), 15)
    assert first.tolist() == list(range(0, 58, 2))
    assert second.tolist() == list(range(1, 58, 2))
    first, second = rows(np.vstack([h1, h2]), 15)
    assert first.tolist() == list(range(29))
    assert second.tolist() == list(range(29, 58))
    # 5 molecules of an HCW scattered 12 deg, H1s then H2s: rows 2k, 2k + 1 have
    # more pairs near the water angle (median 1.6 deg off against 6.7), but rows
    # k, k + 5 are nearer on average (7.0 deg off against 37.6)
    dirs, _ = _site(np.random.default_rng(236), "HCW", 3, 5, 12.0)
    few = np.vstack(dirs[:, np.random.default_rng(1236).permutation(5)])
    off = [
        np.abs([_angle(few[i], few[j]) - WATER_ANGLE_DEG for i, j in pairs])
        for pairs in (
            zip(range(5), range(5, 10), strict=True),
            zip(range(0, 10, 2), range(1, 10, 2), strict=True),
        )
    ]
    assert np.median(off[1]) < np.median(off[0]) < 15
    assert np.mean(off[0]) < np.mean(off[1])
    assert rows(few, 15)[0].tolist() == list(range(5))
    # an odd number of rows leaves the last one out
    assert rows(np.vstack([h1, h2])[:-1], 15)[0].tolist() == list(range(28))
    assert rows(rng.normal(size=(60, 3)), 15) is None


def test_waters_reported_once():
    # circ_sample_HCW2: the orientations OPTICS leaves as noise point where the
    # cluster of the second hydrogen does (5 deg apart), one water
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        np.loadtxt("tests/data/circ_sample_HCW2.dat")
    )
    assert [r[2] for r in res] == ["HCW"]


def _disc(centre, n, sd_deg):
    """N unit vectors about centre, gaussian (sd_deg per axis) at fixed quantiles."""
    e1, e2 = _orthonormal_basis(np.random.default_rng(0), centre)
    k = np.arange(n)
    r = np.deg2rad(sd_deg) * np.sqrt(-2 * np.log(1 - (k + 0.5) / n))
    phi = k * np.pi * (3 - np.sqrt(5))
    pts = centre + np.tan(r)[:, None] * (
        np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    )
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


A_DIR = np.array([1.0, 0, 0])
B_DIR = _turned(A_DIR, np.array([0, 0, 1.0]), WATER_ANGLE_DEG)


def _waters_of(clusters, pairs=None, max_angle=17.0):
    """Second directions of the waters of a tight cluster 0 at A_DIR.

    Each of the given clusters 1, 2, ... of the other hydrogen is a water with 0.
    """
    ho = ConservedWaterSearch.hydrogen_orientation
    n = sum(len(c) for c in clusters)
    orientations = np.vstack([_disc(A_DIR, n, 1.0), *clusters])
    labels = np.repeat(np.arange(len(clusters) + 1), [n] + [len(c) for c in clusters])
    if pairs is None:
        pairs = [[0, k] for k in range(1, len(clusters) + 1)]
    waters = ho.__dict__["__distinct_waters"](
        orientations, labels, pairs, None, max_angle
    )
    pair = ho.__dict__["__return_normalized_orientation_pair"]
    return [pair(orientations, labels, *w, "HCW")[1] for w in waters]


def _along(angle_deg):
    """B_DIR turned by angle_deg on the cone of A_DIR."""
    return _turned(B_DIR, A_DIR, angle_deg)


def test_one_wide_state_is_one_water_at_its_mean():
    # one state scattered 10 deg, cut in two halves whose means are 16 deg apart,
    # 20 and 11 orientations: one peak, so one water at the mean of both
    state = _disc(B_DIR, 31, 10.0)
    side = (state - B_DIR) @ np.cross(B_DIR, [0, 0, 1.0]) > -0.05
    assert 15 < _angle(state[side].mean(0), state[~side].mean(0)) < 17
    assert min(_angle(state[s].mean(0), state.mean(0)) for s in (side, ~side)) > 4
    (water,) = _waters_of([state[side], state[~side]])
    assert _angle(water, state.mean(0)) < 1e-6


@pytest.mark.parametrize("apart", [10, 16])
def test_two_states_are_two_waters(apart):
    # two states of 30 scattered 2 deg, 10 or 16 deg apart (within the HCW
    # cutoff): two peaks, two waters, each at its own mean
    waters = _waters_of([_disc(B_DIR, 30, 2.0), _disc(_along(apart), 30, 2.0)])
    assert len(waters) == 2
    assert (
        sorted(min(_angle(w, d) for w in waters) for d in (B_DIR, _along(apart)))[-1]
        < 0.5
    )


@pytest.mark.parametrize("sizes", [(20, 30, 20), (30, 20, 20), (20, 20, 30)])
def test_states_in_a_row_do_not_depend_on_the_biggest(sizes):
    # three states scattered 2 deg, 14 deg apart one after the other: three
    # waters whichever state has the most molecules
    states = [_disc(_along(14 * k), m, 2.0) for k, m in enumerate(sizes)]
    waters = _waters_of(states)
    assert sorted(round(_angle(w, B_DIR) / 14) for w in waters) == [0, 1, 2]
    # the one more molecules have first
    assert round(_angle(waters[0], B_DIR) / 14) == sizes.index(30)


@pytest.mark.parametrize(("apart_sd", "n_waters"), [(2, 1), (3.5, 1), (4, 2)])
def test_one_or_two_peaks_of_two_equal_states(apart_sd, n_waters):
    # two equal states of 50 scattered 3 deg: their density has a dip from 2
    # standard deviations apart, deeper than the noise of the counts from 3.9
    # (3.2 with half the margin, 4.2 with half or twice the bandwidth); before
    # that one water at the mean of both
    waters = _waters_of(
        [_disc(B_DIR, 50, 3.0), _disc(_along(3.0 * apart_sd), 50, 3.0)],
    )
    assert len(waters) == n_waters
    if n_waters == 1:
        assert _angle(waters[0], _along(1.5 * apart_sd)) < 0.5


def test_a_state_between_two_goes_with_the_nearer():
    # 30 molecules at 18 deg, 10 at 6 deg and 30 at 0 (scattered 3 deg): the
    # small state is one peak with the big one 6 deg away, which is the closer
    # pair, and the three are two peaks
    sizes, at = (30, 10, 30), (18.0, 6.0, 0.0)
    waters = _waters_of(
        [_disc(_along(t), m, 3.0) for t, m in zip(at, sizes, strict=True)],
        max_angle=22.5,
    )
    assert sorted(_angle(w, B_DIR) for w in waters) == pytest.approx(
        [10 * 6.0 / 40, 18.0], abs=0.5
    )


def test_directions_less_than_5_degrees_apart_are_one_water():
    # two states of 30 scattered 0.5 deg, 4 deg apart: two peaks, but closer than
    # any two hydrogen directions a site can tell apart
    assert len(_waters_of([_disc(B_DIR, 30, 0.5), _disc(_along(4), 30, 0.5)])) == 1
    # two sets of identical orientations 10 deg apart are two, also when
    # rounding moves them apart by up to 1e-10
    rounding = np.random.default_rng(0).normal(0, 1e-10, (2, 5, 3))
    for noise in (0.0, 1.0):
        x = np.tile(B_DIR, (5, 1)) + noise * rounding[0]
        y = np.tile(_along(10), (5, 1)) + noise * rounding[1]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(_waters_of([x, y])) == 2


def test_water_more_molecules_have_comes_first():
    # clusters 0, 1 hold both hydrogens of 10 molecules, 2 and 3 of 5 and more
    # orientations (15 each): the water of 0 and 1 is first
    x, _, z = np.eye(3)
    dirs = [x, _turned(x, z, WATER_ANGLE_DEG), -x, _turned(-x, z, WATER_ANGLE_DEG)]
    first = [0] * 10 + [2] * 5 + [2] * 5 + [3] * 5
    second = [1] * 10 + [3] * 5 + [2] * 5 + [3] * 5
    labels = np.array(first + second)
    rng = np.random.default_rng(0)
    orientations = np.vstack([_ring(rng, dirs[k], 1, 0.01)[0] for k in labels])
    molecules = (np.arange(25), np.arange(25, 50))
    distinct = ConservedWaterSearch.hydrogen_orientation.__dict__["__distinct_waters"]
    waters = distinct(orientations, labels, [[2, 3], [0, 1]], molecules, 22.5)
    assert [list(map(sorted, w)) for w in waters] == [[[0], [1]], [[2], [3]]]


def test_pieces_of_a_tight_ring_are_one_water():
    # 20 orientations on a ring 2.5 deg around B_DIR, cut in halves 3.2 deg apart:
    # along the line through their means a ring has two peaks, but directions
    # less than 5 deg apart are one water
    ring = _ring(np.random.default_rng(0), B_DIR, 20, np.tan(np.deg2rad(2.5)))
    half = np.arange(20) < 10
    assert 3 < _angle(ring[half].mean(0), ring[~half].mean(0)) < 5
    (water,) = _waters_of([ring[half], ring[~half]])
    assert _angle(water, B_DIR) < 0.1


def test_wcw_waters_of_one_state_either_way_round():
    # each hydrogen of one state cut in halves 1, 3 and 2, 4, paired 1-2 and 4-3
    ho = ConservedWaterSearch.hydrogen_orientation
    h1, h2 = _disc(A_DIR, 40, 10.0), _disc(B_DIR, 40, 10.0)
    side = np.arange(40) % 2 == 0
    orientations = np.vstack([h1[side], h2[side], h1[~side], h2[~side]])
    labels = np.repeat([1, 2, 3, 4], 20)
    waters = ho.__dict__["__distinct_waters"](
        orientations, labels, [[1, 2], [4, 3]], None, 22.5
    )
    assert [sorted(map(sorted, w)) for w in waters] == [[[1, 3], [2, 4]]]


def test_wcw_partner_tie_broken_by_the_water_angle():
    # a holds the other hydrogen of 6 molecules with b and of 6 with c: a's
    # partner is b, nearer the water angle than c (104.5 against 112.5 deg)
    x, _, a = np.eye(3)
    b = _turned(a, x, WATER_ANGLE_DEG)
    c = _turned(a, x, -112.5)
    rng = np.random.default_rng(0)
    orientations = np.vstack([_ring(rng, d, 12) for d in (a, b, c)])
    labels = np.repeat([0, 1, 2], 12)
    molecules = (np.arange(12), np.arange(12, 24))
    best = ConservedWaterSearch.hydrogen_orientation.__dict__["__best_partner"]
    assert best(orientations, labels, 0, np.arange(3), 15, 22.5, molecules) == 1
    # more molecules shared win over the angle
    molecules = (np.arange(12), np.r_[12:18, 24:30])
    assert best(orientations, labels, 0, np.arange(3), 15, 22.5, molecules) == 1
    molecules = (np.arange(12), np.r_[12:17, 24:31])
    assert best(orientations, labels, 0, np.arange(3), 15, 22.5, molecules) == 2


def test_wcw_angle_spread_defaults():
    ho = ConservedWaterSearch.hydrogen_orientation
    for function, name in (
        (WaterClustering.__init__, "WCW_angstd_cutoff"),
        (ho.hydrogen_orientation_analysis, "WCW_angstd_cutoff"),
        (ho.find_weakly_conserved_orientations, "angstd_cutoff"),
    ):
        assert inspect.signature(function).parameters[name].default == 22.5


def test_wcw_does_not_report_cluster_counted_only_in_a_triplet():
    # the biggest cluster is counted only together with the noise and another
    # cluster (a triplet): their angles to its mean direction spread by more than
    # the WCW cutoff, so it is in no water; the one pair at the water angle is a
    # single water (4 of 185 molecules within 15 deg of it), so not WCW
    orientations = np.loadtxt("tests/data/sample_circular_only_WCW.dat")
    res = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations(
        orientations, xi=0.001
    )
    assert res == []


def test_hcw_found_at_30_molecules():
    # HCW sites of 30 molecules, the other hydrogen in two directions, scattered
    # 5 deg: OPTICS splits the shared hydrogen into clusters and noise, which the
    # HCW check takes whole; HCW in 24 of 24 here (18 to 24 for other seeds), 6
    # when only one cluster with noise or another cluster is taken whole
    found = 0
    for seed in range(24):
        dirs, _ = _site(np.random.default_rng([31, 2, 30, seed]), "HCW", 2, 30, 5.0)
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            np.vstack(dirs)
        )
        found += [r[2] for r in res[:1]] == ["HCW"]
    assert found >= 12


@pytest.mark.parametrize(("radii", "expected"), [((12, 24), 2), ((14, 28), 0)])
def test_hcw_growth_up_to_the_spread_cutoff(radii, expected):
    # the shared hydrogen on a tight ring of 10 orientations and two rings of 10
    # around it, the other on two tight rings at the water angle: OPTICS takes the
    # tight ring alone, and the HCW cluster takes in the other two while they
    # spread up to the HCW cutoff of 17 deg (rms angle to their mean direction):
    # 15.5 deg with rings at 12 and 24 deg, 18.1 with rings at 14 and 28
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    e1, _ = _orthonormal_basis(rng, a)
    t = np.deg2rad(WATER_ANGLE_DEG)
    orientations = np.vstack(
        [_ring(rng, a, 10, np.tan(np.deg2rad(2)))]
        + [_ring(rng, a, 10, np.tan(np.deg2rad(r))) for r in radii]
        + [
            _ring(rng, np.cos(t) * a + s * np.sin(t) * e1, 15, np.tan(np.deg2rad(3)))
            for s in (1, -1)
        ]
    )
    res = ConservedWaterSearch.hydrogen_orientation.find_half_conserved_orientations(
        orientations, min_samp_data_size_pct=0.15, xi=0.05
    )
    assert [r[2] for r in res] == ["HCW"] * expected


def _umbrella(n, sd_deg, arc_deg=360.0):
    """H1 and H2 orientations of n molecules whose second hydrogen moves freely.

    H1 about A_DIR, scattered sd_deg per axis at fixed quantiles; H2 on the cone
    of A_DIR at azimuths spread evenly over arc_deg (golden angle steps), the
    water angle off by up to sd_deg.
    """
    e1, e2 = _orthonormal_basis(np.random.default_rng(0), A_DIR)
    k = np.arange(n)
    phi = np.deg2rad((k * 137.508) % arc_deg)
    t = np.deg2rad(WATER_ANGLE_DEG + sd_deg * np.sin(2.4 * k))
    ring = np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    h2 = np.cos(t)[:, None] * A_DIR + np.sin(t)[:, None] * ring
    return _disc(A_DIR, n, sd_deg), h2


def _is_umbrella(res):
    return len(res) == 1 and res[0][2] == "HCW" and np.array_equal(res[0][0], res[0][1])


@pytest.mark.parametrize("n", [30, 100, 200])
@pytest.mark.parametrize("sd", [5.0, 10.0])
def test_umbrella_hcw_is_one_water(n, sd):
    # the second hydrogen evenly around the cone of the first, the molecules
    # shuffled (half with H1 and H2 swapped) in consecutive rows, then as H1s and
    # H2s: no peak on the cone, one HCW whose second hydrogen is the first
    h1, h2 = _umbrella(n, sd)
    for seed in (2, 3):
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            _molecules_in_order(h1, h2, seed)
        )
        assert _is_umbrella(res)
        assert _angle(res[0][0], A_DIR) < 3


@pytest.mark.parametrize(("n_peak", "peak"), [(6, False), (7, True)])
def test_a_peak_on_the_cone_needs_7_tight_orientations(n_peak, peak):
    # n_peak orientations at one azimuth, nothing within 51 deg either side, and
    # 20 opposite: 7 stand out by 2.5 standard errors of a count (6 only by 2.4)
    is_peak = ConservedWaterSearch.hydrogen_orientation.__dict__["__is_peak"]
    others = np.vstack([np.tile(B_DIR, (n_peak, 1)), np.tile(_along(180), (20, 1))])
    assert is_peak(others, B_DIR, A_DIR, 17.0) == peak


def test_scattered_umbrella_is_not_wcw():
    # 30 molecules scattered 10 deg at random, the second hydrogen at random
    # azimuths: OPTICS cuts the first hydrogen into pieces, which are one peak
    # and taken whole, so the site is one HCW whose second hydrogen is the first
    for seed in range(6):
        rng = np.random.default_rng([97, seed])
        h1 = _spread(rng, A_DIR, 30, 10.0)
        h2 = np.array([_turned(B_DIR, A_DIR, a) for a in rng.uniform(0, 360, 30)])
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            _molecules_in_order(h1, h2, seed)
        )
        assert _is_umbrella(res)


@pytest.mark.parametrize(
    ("n", "seed"),
    [(n, seed) for n in (60, 100, 200) for seed in range(4) if (n, seed) != (100, 2)],
)
def test_umbrella_at_random_azimuths(n, seed):
    # n molecules scattered 5 or 10 deg at random, the second hydrogen at random
    # azimuths, in another order each: one HCW whose second hydrogen is the
    # first (these sites give it in 59 or 60 of 60 orders; 100 molecules of
    # seed 2, left out, in 47 of 60 at 10 deg, see the docs)
    for sd in (5.0, 10.0):
        rng = np.random.default_rng([97, n, int(sd), seed])
        h1 = _spread(rng, A_DIR, n, sd)
        h2 = np.array([_turned(B_DIR, A_DIR, a) for a in rng.uniform(0, 360, n)])
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            _molecules_in_order(h1, h2, seed)
        )
        assert _is_umbrella(res)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_states_on_the_cone_stay_waters(k):
    # k states of 20 molecules scattered 5 deg, evenly around the cone: k
    # ordinary waters, one at each state
    states = [_along(10 + 360 * j / k) for j in range(k)]
    h1 = _disc(A_DIR, 20 * k, 5.0)
    h2 = np.vstack([_disc(d, 20, 5.0) for d in states])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, 3)
    )
    assert [r[2] for r in res] == ["HCW"] * k
    assert not any(np.array_equal(r[0], r[1]) for r in res)
    assert sorted(
        min(range(k), key=lambda j: _angle(r[1], states[j])) for r in res
    ) == (list(range(k)))
    assert max(min(_angle(r[1], d) for d in states) for r in res) < 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_close_states_on_the_cone_stay_waters(seed):
    # three states of 30 molecules scattered 2 deg, two of them 30 deg of
    # azimuth apart: the near one is a peak of its own, not beside the other;
    # three ordinary waters
    states = [_along(0), _along(30), _along(180)]
    h1 = _disc(A_DIR, 90, 2.0)
    h2 = np.vstack([_disc(d, 30, 2.0) for d in states])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"] * 3
    assert sorted(
        min(range(3), key=lambda j: _angle(r[1], states[j])) for r in res
    ) == [0, 1, 2]
    assert max(min(_angle(r[1], d) for d in states) for r in res) < 2


@pytest.mark.parametrize("extra", [0, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_close_states_of_a_hydrogen_are_not_one_fcw(seed, extra):
    # 60 molecules sharing the first hydrogen, the second in two states 20 deg
    # of azimuth apart (30 molecules each, scattered 2 deg): a dip between the
    # two states, so two waters, not one wide FCW; with 4 more molecules whose
    # second hydrogen is opposite (too few for a water) the cluster of the two
    # states is the smaller of the two FCW clusters, without them the bigger
    states = [_along(0), _along(20)]
    h1 = _disc(A_DIR, 60 + extra, 2.0)
    h2 = np.vstack(
        [_disc(d, 30, 2.0) for d in states] + [_disc(_along(180), extra, 2.0)]
    )
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"] * 2
    assert sorted(
        min(range(2), key=lambda j: _angle(r[1], states[j])) for r in res
    ) == [0, 1]
    assert max(min(_angle(r[1], d) for d in states) for r in res) < 1


@pytest.mark.parametrize("sd", [8.0, 12.0])
def test_one_wide_state_stays_fcw(sd):
    # one state of 100 molecules, both hydrogens scattered widely: one peak each
    h1, h2 = _disc(A_DIR, 100, sd), _disc(B_DIR, 100, sd)
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, 1)
    )
    assert [r[2] for r in res] == ["FCW"]
    assert _pair_names(res, {"a": A_DIR, "b": B_DIR}) == ["ab"]
    assert max(min(_angle(h, d) for d in (A_DIR, B_DIR)) for h in res[0][:2]) < 2


@pytest.mark.parametrize("seed", range(10))
def test_a_peak_and_a_diffuse_rest_give_the_peak(seed):
    # 40 molecules with the second hydrogen in one state (scattered 3 deg), 60
    # with it evenly around the cone: the state alone, an ordinary water, at the
    # mean of its cluster, which can take in some of the rest within the peak's
    # window (17 deg): within half of that of the state
    h1, h2 = _umbrella(60, 3.0)
    h1 = np.vstack([_disc(A_DIR, 40, 3.0), h1])
    h2 = np.vstack([_disc(B_DIR, 40, 3.0), h2])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"]
    assert not _is_umbrella(res)
    assert _angle(res[0][0], A_DIR) < 1
    assert _angle(res[0][1], B_DIR) < 8.5


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(("arc", "umbrella"), [(30, False), (270, True)])
def test_one_arc_on_the_cone(arc, umbrella, seed):
    # the second hydrogen evenly over an arc of the cone (100 molecules, 3 deg):
    # 30 deg is one state, one water (FCW or HCW, its hydrogens either way
    # round) at the first hydrogen and the mean of the arc; 270 deg has no peak,
    # one water whose second hydrogen is the first
    h1, h2 = _umbrella(100, 3.0, arc)
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert len(res) == 1
    assert _is_umbrella(res) == umbrella
    if not umbrella:
        assert _pair_names(res, {"a": A_DIR, "b": h2.mean(0)}) == ["ab"]
        assert (
            max(min(_angle(h, d) for d in (A_DIR, h2.mean(0))) for h in res[0][:2]) < 3
        )


def test_umbrella_through_water_clustering(tmp_path):
    # 60 snapshots of one oxygen site whose second hydrogen moves freely: one
    # HCW whose two hydrogen positions are equal, also in the results file
    h1, h2 = _umbrella(60, 5.0)
    oxygens = np.random.default_rng(0).normal(scale=0.05, size=(60, 3)) + 5.0
    wc = WaterClustering(60)
    wc.run(oxygens, h1, h2)
    assert wc.water_type == ["HCW"]
    assert np.array_equal(wc.waterH1[0], wc.waterH2[0])
    assert _angle(wc.waterH1[0] - wc.waterO[0], A_DIR) < 3
    wc.save_results(str(tmp_path / "results.dat"))
    types, _, hydrogens1, hydrogens2 = read_results(str(tmp_path / "results.dat"))
    assert types == ["HCW"]
    assert np.array_equal(hydrogens1[0], hydrogens2[0])


def _half_conserved_with_labels(monkeypatch, orientations, labels, **kwargs):
    """HCW analysis of orientations clustered as labels, nothing grown."""
    ho = ConservedWaterSearch.hydrogen_orientation

    class Given(ho.OPTICS):
        def fit(self, X, y=None):
            self.labels_ = labels
            self.ordering_ = np.arange(len(X))
            self.cluster_hierarchy_ = np.empty((0, 2), dtype=int)
            return self

    monkeypatch.setattr(ho, "OPTICS", Given)
    return ho.find_half_conserved_orientations(orientations, **kwargs)


def test_main_hydrogen_is_one_direction(monkeypatch):
    # 40 molecules, the first hydrogen tight (39 in a cluster, 1 left out), the
    # second evenly around its cone in one cluster of 40: the bigger cluster is
    # the ring, which spreads over more than half the water angle, so the main
    # hydrogen is the tight one and the site an umbrella
    h1, h2 = _umbrella(40, 3.0)
    labels = np.r_[np.zeros(39, dtype=int), -1, np.ones(40, dtype=int)]
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert _is_umbrella(res)
    assert _angle(res[0][0], A_DIR) < 3


def test_second_hydrogen_of_a_water_is_one_direction(monkeypatch):
    # 52 molecules: the second hydrogen of 40 in one state, of 12 (left out of
    # any cluster) at 65 deg of azimuth either side of it; the mean direction of
    # these 12 is on the state, but they spread over more than half the water
    # angle about it: no water of their own, only the state
    aside = [_along(s * 65) for s in (1, -1) for _ in range(6)]
    h1 = _disc(A_DIR, 52, 3.0)
    h2 = np.vstack([_disc(B_DIR, 40, 3.0), aside])
    labels = np.r_[
        np.zeros(52, dtype=int), np.ones(40, dtype=int), -np.ones(12, dtype=int)
    ]
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert [r[2] for r in res] == ["HCW"]
    assert _angle(res[0][1], B_DIR) < 3


def test_a_state_is_not_one_water_with_orientations_all_around_it(monkeypatch):
    # second hydrogen: 40 molecules in a state, and left out of any cluster 120
    # spread over 40 deg of azimuth either side of it and 30 opposite; the mean
    # direction of these 150 is near the state, but together with it they are
    # no one direction: the state is a water of its own, not merged with them
    # into a water that spreads too widely to be one, leaving an umbrella
    rest = [_along(a) for a in np.linspace(-40, 40, 120)]
    rest += [_along(a) for a in np.linspace(160, 200, 30)]
    h1 = _disc(A_DIR, 190, 2.0)
    h2 = np.vstack([_disc(B_DIR, 40, 2.0), rest])
    labels = np.r_[
        np.zeros(190, dtype=int), np.ones(40, dtype=int), -np.ones(150, dtype=int)
    ]
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert [r[2] for r in res] == ["HCW"]
    assert not _is_umbrella(res)
    assert _angle(res[0][1], B_DIR) < 1


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("step", [12, 15, 20])
def test_three_close_states_and_one_opposite_are_four_waters(step, seed):
    # the second hydrogen in three states step deg of azimuth apart one after
    # the other and one opposite (20 molecules each, scattered 2 deg): no two
    # of the three are one peak, so four waters, one at each state
    states = [_along(step * k) for k in range(3)] + [_along(180)]
    h1 = _disc(A_DIR, 80, 2.0)
    h2 = np.vstack([_disc(d, 20, 2.0) for d in states])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"] * 4
    assert sorted(
        min(range(4), key=lambda j: _angle(r[1], states[j])) for r in res
    ) == [0, 1, 2, 3]
    assert max(min(_angle(r[1], d) for d in states) for r in res) < 1


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("step", [12, 15])
def test_four_close_states_are_four_waters(step, seed):
    # as above, four states one after the other and nothing opposite, FCW not
    # searched
    states = [_along(step * k) for k in range(4)]
    h1 = _disc(A_DIR, 80, 2.0)
    h2 = np.vstack([_disc(d, 20, 2.0) for d in states])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed), which=("HCW", "WCW")
    )
    assert sorted(
        min(range(4), key=lambda j: _angle(r[1], states[j])) for r in res
    ) == [0, 1, 2, 3]


def test_orientations_with_a_dip_inside_are_not_one_peak():
    # lumps A, B, C, D of 30 scattered 1.5 deg, 20 deg apart one after the
    # other: no union of them is one peak with another, whichever way cut
    ho = ConservedWaterSearch.hydrogen_orientation
    one_peak, lumps = ho.__dict__["__one_peak"], ho.__dict__["__lumps"]
    a, b, c, d = (_disc(_along(20 * k), 30, 1.5) for k in range(4))
    assert not one_peak(a, b)
    assert not one_peak(b, np.vstack([a, c]))
    assert not one_peak(a, np.vstack([b, c]))
    assert not one_peak(np.vstack([a, b]), c)
    assert not one_peak(np.vstack([a, b]), np.vstack([c, d]))
    assert sorted(map(len, lumps(np.vstack([a, b, c, d])))) == [30] * 4
    # one state, however wide or cut, is one lump and one peak
    for n, sd in ((30, 5.0), (100, 10.0), (300, 15.0), (300, 20.0)):
        state = _disc(B_DIR, n, sd)
        assert len(lumps(state)) == 1
        side = (state - B_DIR) @ np.cross(B_DIR, [0, 0, 1.0]) > 0
        assert one_peak(state[side], state[~side])


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_three_states_of_a_hydrogen_are_not_one_fcw(seed):
    # the second hydrogen in three states 41.3 deg of azimuth (40 deg) apart,
    # 30 molecules each scattered 5 deg: three waters, not one FCW at their mean
    states = [_along(41.3 * k) for k in range(3)]
    h1 = _disc(A_DIR, 90, 5.0)
    h2 = np.vstack([_disc(d, 30, 5.0) for d in states])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"] * 3
    assert max(min(_angle(r[1], d) for d in states) for r in res) < 1


@pytest.mark.parametrize(
    ("orientations", "types"),
    [
        (np.tile([A_DIR, B_DIR], (30, 1)), ["FCW"]),
        (np.tile([A_DIR, -A_DIR], (30, 1)), []),
        (np.tile(A_DIR, (60, 1)), []),
        (
            np.stack([_disc(A_DIR, 2, 8.0), _disc(B_DIR, 2, 8.0)], axis=1).reshape(
                -1, 3
            ),
            ["FCW"],
        ),
    ],
    ids=["identical", "antiparallel", "one-direction", "two-molecules"],
)
def test_degenerate_input_without_warnings(orientations, types):
    # identical molecules are one FCW, as are two molecules of one state; no
    # warning from the clusterings whatever the input
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            orientations
        )
    assert [r[2] for r in res] == types


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize(("apart", "sd"), [(12, 3.0), (16, 3.0), (20, 5.0), (30, 8.0)])
def test_a_cluster_with_a_dip_inside_is_two_hcw_waters(apart, sd, seed):
    # 300 molecules sharing the first hydrogen, the second in two states apart
    # deg of azimuth apart (150 each, scattered sd deg): the FCW check sees the
    # dip and so does the HCW search, which takes the states one water each, not
    # one water at their common mean
    states = [_along(0), _along(apart)]
    h1 = _disc(A_DIR, 300, sd)
    h2 = np.vstack([_disc(d, 150, sd) for d in states])
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"] * 2
    assert max(min(_angle(r[1], d) for d in states) for r in res) < 1


def _states_on_the_cone(sizes, azimuths, sd):
    """H1 about A_DIR and H2 in states at azimuths on its cone, sizes each."""
    h1 = _disc(A_DIR, sum(sizes), sd)
    h2 = np.vstack(
        [_disc(_along(a), m, sd) for a, m in zip(azimuths, sizes, strict=True)]
    )
    return h1, h2


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize(
    ("sizes", "azimuths", "sd"),
    [
        ((5, 10, 15), (0, 120, 240), 5.0),
        ((8, 7, 8, 7), (0, 90, 180, 270), 6.0),
        ((15, 15, 15, 15), (0, 90, 180, 270), 6.0),
        ((6, 12, 18, 24), (0, 90, 180, 270), 5.0),
    ],
)
def test_small_tight_states_on_the_cone_are_waters(sizes, azimuths, sd, seed):
    # every second hydrogen in a tight state 90 deg or more from the next,
    # nothing diffuse, sampled evenly: each state is a water, here down to 5 or
    # 6 molecules; in random samples small states are often missed (see the
    # docs)
    h1, h2 = _states_on_the_cone(sizes, azimuths, sd)
    states = [_along(a) for a in azimuths]
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert [r[2] for r in res] == ["HCW"] * len(sizes)
    assert sorted(
        min(range(len(states)), key=lambda j: _angle(r[1], states[j])) for r in res
    ) == list(range(len(states)))


@pytest.mark.parametrize(("diffuse", "n_waters"), [(11, 3), (12, 2)])
def test_tight_states_only_while_under_15_percent_lie_outside(
    monkeypatch, diffuse, n_waters
):
    # second hydrogen: states of 30, 30 and 5 identical orientations 120 deg
    # of azimuth apart, and diffuse ones in the three gaps between them, out of
    # any cluster; 11 of 76 (14.5%) lie outside the states' windows: all three
    # states are waters; 12 of 77 (15.6%): some are diffuse, and the state of 5
    # is no peak
    sizes, azimuths = (30, 30, 5), (0, 120, 240)
    rest = [_along(60 + 120 * (i % 3) + 25 * (i // 3 % 3 - 1)) for i in range(diffuse)]
    h2 = np.vstack(
        [np.tile(_along(a), (m, 1)) for a, m in zip(azimuths, sizes, strict=True)]
        + [rest]
    )
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[np.zeros(len(h1)), np.repeat([1, 2, 3], sizes), -np.ones(diffuse)]
    res = _half_conserved_with_labels(
        monkeypatch, np.vstack([h1, h2]), labels.astype(int)
    )
    assert len(res) == n_waters
    assert not _is_umbrella(res)


@pytest.mark.parametrize(("small", "n_waters"), [(5, 3), (4, 2)])
def test_a_state_holds_5_or_more_orientations(monkeypatch, small, n_waters):
    # second hydrogen in tight states of 30, 30 and small identical orientations,
    # nothing diffuse: a state of 5 is a water, 4 are too few
    sizes, azimuths = (30, 30, small), (0, 120, 240)
    h2 = np.vstack(
        [np.tile(_along(a), (m, 1)) for a, m in zip(azimuths, sizes, strict=True)]
    )
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[np.zeros(len(h1)), np.repeat([1, 2, 3], sizes)].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert len(res) == n_waters


def test_pieces_of_an_arc_are_no_states(monkeypatch):
    # second hydrogen evenly over 120 deg of azimuth, cut in four tight pieces 30
    # deg apart: their windows overlap, so they are no separate states, and with
    # no piece standing out the second hydrogen moves freely (an umbrella)
    h2 = np.array([_along(a) for a in np.linspace(-60, 60, 100, endpoint=False)])
    h1 = _disc(A_DIR, 100, 1.0)
    labels = np.r_[np.zeros(100), np.repeat([1, 2, 3, 4], 25)].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert _is_umbrella(res)


def test_parts_of_one_state_with_a_dip_beyond_are_one_lump():
    # 100 orientations at 0 and 100 at 10 deg of azimuth (scattered 5 deg) are
    # one state, 30 at 30 deg (scattered 1.5 deg) another: two lumps, the state
    # whole however it is cut on the way
    lumps = ConservedWaterSearch.hydrogen_orientation.__dict__["__lumps"]
    x = np.vstack(
        [
            _disc(_along(0), 100, 5.0),
            _disc(_along(10), 100, 5.0),
            _disc(_along(30), 30, 1.5),
        ]
    )
    assert sorted(map(len, lumps(x))) == [30, 200]


def test_orientations_left_out_are_a_state_only_when_tight(monkeypatch):
    # second hydrogen in two wide states 60 deg of azimuth apart (scattered 10
    # deg, 40 each, nothing diffuse) and 7 of their tails OPTICS left out (one
    # side, 10 to 70 deg off): the tails spread more than angstd_cutoff (19 deg),
    # no state
    rest = [_along(a) for a in np.linspace(70, 130, 7)]
    h2 = np.vstack([_disc(_along(0), 40, 10.0), _disc(_along(60), 40, 10.0), rest])
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[np.zeros(len(h1)), np.repeat([1, 2], 40), -np.ones(7)].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert len(res) == 2
    assert max(min(_angle(r[1], _along(a)) for a in (0, 60)) for r in res) < 1


@pytest.mark.parametrize(
    ("sizes", "sds", "apart_sd", "no_dip"),
    [
        ((50, 50), (3.0, 3.0), 3.75, True),
        ((50, 50), (3.0, 3.0), 3.93, False),
        ((30, 90), (2.0, 4.0), 5.14, False),
        ((20, 100), (3.0, 3.0), 5.9, False),
    ],
)
def test_where_a_dip_begins(sizes, sds, apart_sd, no_dip):
    # two states apart_sd times 3 deg apart: the separation where their density
    # first dips deeper than two standard errors of a count lies just below or
    # above apart_sd (3.90 for two of 50 at 3 deg, 5.08 for 30 at 2 and 90 at 4,
    # 5.80 for 20 and 100 at 3); scaling the orientations changes nothing
    no_dip_of = ConservedWaterSearch.hydrogen_orientation.__dict__["__no_dip"]
    x = _disc(B_DIR, sizes[0], sds[0])
    y = _disc(_along(3.0 * apart_sd), sizes[1], sds[1])
    assert no_dip_of(x, y) == no_dip
    assert no_dip_of(3 * x, y / 2) == no_dip


def test_tight_states_6_5_degrees_apart_are_two_lumps():
    # 30 orientations each scattered 0.5 deg: 6.5 deg apart they are two peaks
    # and two lumps, 4 deg apart (scattered 0.3 deg) one lump, closer than any
    # two hydrogen directions a site can tell apart
    ho = ConservedWaterSearch.hydrogen_orientation
    x, y = _disc(B_DIR, 30, 0.5), _disc(_along(6.5), 30, 0.5)
    assert not ho.__dict__["__no_dip"](x, y)
    assert len(ho.__dict__["__lumps"](np.vstack([x, y]))) == 2
    x, y = _disc(B_DIR, 30, 0.3), _disc(_along(4), 30, 0.3)
    assert len(ho.__dict__["__lumps"](np.vstack([x, y]))) == 1


def test_wide_waters_are_one_state_while_one_direction_together():
    # two waters 10 deg apart, each scattered 30 deg: one peak, together 42 deg
    # (rms) from their mean, under half the water angle: one water
    assert len(_waters_of([_disc(B_DIR, 100, 30.0), _disc(_along(10), 100, 30.0)])) == 1


def test_a_peak_counts_the_noise_of_what_lies_beside_it():
    # 12 orientations at the peak and 3 beside it (20 deg of azimuth off): 9 more,
    # under 2.5 standard errors of the 15 counted (9.7); 14 and 3 stand out
    is_peak = ConservedWaterSearch.hydrogen_orientation.__dict__["__is_peak"]
    for near, peak in ((12, False), (14, True)):
        others = np.vstack([np.tile(B_DIR, (near, 1)), np.tile(_along(20), (3, 1))])
        assert is_peak(others, B_DIR, A_DIR, 17.0) == peak


def test_a_state_is_one_direction(monkeypatch):
    # second hydrogen in tight states of 30 at 0 and 120 deg of azimuth, and a
    # cluster of 6 split between 180 and 320 deg (67 deg from its mean, rms):
    # more than half the water angle, no state, so two waters
    sizes, azimuths = (30, 30, 3, 3), (0, 120, 180, 320)
    h2 = np.vstack(
        [np.tile(_along(a), (m, 1)) for a, m in zip(azimuths, sizes, strict=True)]
    )
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[np.zeros(len(h1)), np.repeat([1, 2, 3, 3], sizes)].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert len(res) == 2


@pytest.mark.parametrize("seed", [1, 7, 9])
def test_band_noise_gives_no_hcw(seed):
    # 1000 independent directions about a great circle (5 deg off it): OPTICS
    # takes the band as one cluster, no one direction, which is not cut into
    # half rings; whatever is reported has the water angle
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, 1000)
    lat = np.deg2rad(rng.normal(0, 5.0, 1000))
    band = np.c_[np.cos(lat) * np.cos(phi), np.cos(lat) * np.sin(phi), np.sin(lat)]
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(band)
    assert "HCW" not in [r[2] for r in res]
    assert all(80 < _angle(r[0], r[1]) < 130 for r in res)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_no_water_between_states(seed):
    # 200 molecules, the second hydrogen in six tight states 60 deg of azimuth
    # apart holding 9 to 57 molecules: the small ones are left out of every
    # cluster and are no peak beside the tight states; no water is reported
    # 15 deg or more from every state (how many states are found depends on
    # the order of the molecules)
    sizes, azimuths = (9, 19, 29, 38, 48, 57), (0, 60, 120, 180, 240, 300)
    h1, h2 = _states_on_the_cone(sizes, azimuths, 5.0)
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert res
    assert max(min(_angle(r[1], _along(a)) for a in azimuths) for r in res) < 15


def test_lumps_of_orientations_of_any_length():
    # the lumps of orientations do not depend on their lengths: four tight lumps
    # in a row, every other orientation 10 times longer, are four lumps
    lumps = ConservedWaterSearch.hydrogen_orientation.__dict__["__lumps"]
    x = np.vstack([_disc(_along(20 * k), 30, 1.5) for k in range(4)])
    x[::2] *= 10
    assert sorted(map(len, lumps(x))) == [30] * 4
    y = np.vstack(
        [
            _disc(_along(0), 100, 5.0),
            _disc(_along(10), 100, 5.0),
            _disc(_along(30), 30, 1.5),
        ]
    )
    y[::3] *= 0.1
    assert sorted(map(len, lumps(y))) == [30, 200]


def test_a_cluster_of_three_states_is_cut_into_three_waters(monkeypatch):
    # second hydrogen in three tight states 40 deg of azimuth apart (30 each,
    # scattered 2 deg) that OPTICS took as one cluster: cut into three
    # clusters, three waters
    azimuths = (0, 40, 80)
    h2 = np.vstack([_disc(_along(a), 30, 2.0) for a in azimuths])
    h1 = _disc(A_DIR, 90, 1.0)
    labels = np.r_[np.zeros(90), np.ones(90)].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert len(res) == 3
    assert max(min(_angle(r[1], _along(a)) for a in azimuths) for r in res) < 1


def test_a_wide_cluster_of_tight_states_is_cut(monkeypatch):
    # second hydrogen in two tight states 150 deg of azimuth apart (30 each)
    # that OPTICS took as one cluster, no one direction: cut into its two tight
    # lumps, two waters
    azimuths = (0, 150)
    h2 = np.vstack([_disc(_along(a), 30, 2.0) for a in azimuths])
    h1 = _disc(A_DIR, 60, 1.0)
    labels = np.r_[np.zeros(60), np.ones(60)].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert len(res) == 2
    assert max(min(_angle(r[1], _along(a)) for a in azimuths) for r in res) < 1


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_no_water_between_two_small_states(seed):
    # 45 molecules, the second hydrogen in tight states of 5, 9, 13 and 18
    # molecules (0, 60, 160 and 260 deg of azimuth): OPTICS takes the two small
    # ones as one cluster, which is no tight state and no water between them
    sizes, azimuths = (5, 9, 13, 18), (0, 60, 160, 260)
    h1, h2 = _states_on_the_cone(sizes, azimuths, 3.0)
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert len(res) >= 2
    assert max(min(_angle(r[1], _along(a)) for a in azimuths) for r in res) < 5


def test_15_percent_outside_is_diffuse(monkeypatch):
    # second hydrogen: tight states of 30, 32 and 6 identical orientations 120
    # deg of azimuth apart and 12 diffuse ones in the gaps: exactly 15% of the
    # 80 lie outside the states' windows, which counts as diffuse, and the state
    # of 6 is no peak (6 - 0 < 2.5 * sqrt(6))
    sizes, azimuths = (30, 32, 6), (0, 120, 240)
    rest = [_along(60 + 120 * (i % 3) + 25 * (i // 3 % 3 - 1)) for i in range(12)]
    h2 = np.vstack(
        [np.tile(_along(a), (m, 1)) for a, m in zip(azimuths, sizes, strict=True)]
        + [rest]
    )
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[np.zeros(len(h1)), np.repeat([1, 2, 3], sizes), -np.ones(12)]
    res = _half_conserved_with_labels(
        monkeypatch, np.vstack([h1, h2]), labels.astype(int)
    )
    assert len(res) == 2


def test_a_state_window_is_angstd_cutoff_either_side(monkeypatch):
    # tight states of 30 and 30 scattered 8 deg and 6 identical orientations 120
    # deg of azimuth apart, nothing else: the scattered states lie within their
    # windows (17 deg of azimuth either side), so nothing is diffuse and the
    # state of 6 is a water too
    h2 = np.vstack(
        [
            _disc(_along(0), 30, 8.0),
            _disc(_along(120), 30, 8.0),
            np.tile(_along(240), (6, 1)),
        ]
    )
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[np.zeros(len(h1)), np.repeat([1, 2, 3], (30, 30, 6))].astype(int)
    res = _half_conserved_with_labels(monkeypatch, np.vstack([h1, h2]), labels)
    assert len(res) == 3


def _turned_states(sep, sizes, sd):
    """H1 and H2 of two states of a water, the second turned sep deg in its plane."""
    normal = np.cross(A_DIR, B_DIR)
    a2, b2 = _turned(A_DIR, normal, sep), _turned(B_DIR, normal, sep)
    h1 = np.vstack([_disc(A_DIR, sizes[0], sd), _disc(a2, sizes[1], sd)])
    h2 = np.vstack([_disc(B_DIR, sizes[0], sd), _disc(b2, sizes[1], sd)])
    return h1, h2


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("sep", [25, 30])
def test_no_hcw_water_of_a_few_left_out_orientations(sep, seed):
    # two states of a water turned 25 or 30 deg in its plane, 150 molecules
    # each scattered 15 deg: whatever HCW waters are reported hold 5 or more
    # orientations, none of one or two orientations OPTICS left out, so every
    # one has the water angle
    h1, h2 = _turned_states(sep, (150, 150), 15.0)
    res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        _molecules_in_order(h1, h2, seed)
    )
    assert all(80 < _angle(r[0], r[1]) < 130 for r in res if r[2] == "HCW")


def _labelled_states(parts):
    """H1 tight about A_DIR and H2 in parts: (orientations, label) each; labels."""
    h2 = np.vstack([p for p, _ in parts])
    h1 = _disc(A_DIR, len(h2), 1.0)
    labels = np.r_[
        np.zeros(len(h1)), np.concatenate([np.full(len(p), k) for p, k in parts])
    ]
    return np.vstack([h1, h2]), labels.astype(int)


def test_states_follow_angstd_cutoff(monkeypatch):
    # angstd_cutoff 25: a state of 80 scattered 15 deg (21 deg rms), a tight one
    # of 30 and 6 identical orientations 120 deg of azimuth apart, nothing else:
    # the wide one is a state and its tails lie in its window (25 deg either
    # side), so nothing is diffuse and the 6 are a water too
    orientations, labels = _labelled_states(
        [
            (_disc(_along(0), 80, 15.0), 1),
            (_disc(_along(120), 30, 2.0), 2),
            (np.tile(_along(240), (6, 1)), 3),
        ]
    )
    res = _half_conserved_with_labels(
        monkeypatch, orientations, labels, angstd_cutoff=25.0
    )
    assert len(res) == 3


def test_a_wide_cluster_is_cut_into_lumps_within_angstd_cutoff(monkeypatch):
    # angstd_cutoff 25: one cluster of two states 150 deg of azimuth apart, each
    # scattered 14 deg (20 deg rms): no one direction, but its lumps are within
    # angstd_cutoff, so it is cut and gives two waters
    orientations, labels = _labelled_states(
        [(_disc(_along(0), 40, 14.0), 1), (_disc(_along(150), 40, 14.0), 1)]
    )
    res = _half_conserved_with_labels(
        monkeypatch, orientations, labels, angstd_cutoff=25.0
    )
    assert len(res) == 2


def test_states_closer_than_twice_angstd_cutoff_are_not_separate(monkeypatch):
    # angstd_cutoff 25: tight states of 30 at 0 and 40 deg of azimuth and 6 at
    # 200: the first two are closer than 50 deg, their windows overlap, so the
    # states are not taken whole and the 6 are no peak
    orientations, labels = _labelled_states(
        [
            (_disc(_along(0), 30, 2.0), 1),
            (_disc(_along(40), 30, 2.0), 2),
            (np.tile(_along(200), (6, 1)), 3),
        ]
    )
    res = _half_conserved_with_labels(
        monkeypatch, orientations, labels, angstd_cutoff=25.0
    )
    assert len(res) == 2


def test_states_38_degrees_apart_are_separate(monkeypatch):
    # tight states of 30 at 0 and 38 deg of azimuth and 6 at 200: 38 deg is
    # more than twice angstd_cutoff (34), so the windows do not overlap and the
    # 6 are a water too
    orientations, labels = _labelled_states(
        [
            (_disc(_along(0), 30, 2.0), 1),
            (_disc(_along(38), 30, 2.0), 2),
            (np.tile(_along(200), (6, 1)), 3),
        ]
    )
    assert len(_half_conserved_with_labels(monkeypatch, orientations, labels)) == 3


def test_a_cluster_of_one_direction_is_cut_into_wide_lumps(monkeypatch):
    # one cluster of two states 80 deg of azimuth apart, each scattered 14 deg
    # (20 deg rms, wider than angstd_cutoff): together 45 deg rms, one
    # direction, so it is cut whatever its lumps and gives two waters
    orientations, labels = _labelled_states(
        [(_disc(_along(0), 40, 14.0), 1), (_disc(_along(80), 40, 14.0), 1)]
    )
    res = _half_conserved_with_labels(monkeypatch, orientations, labels)
    assert len(res) == 2
    assert max(min(_angle(r[1], _along(a)) for a in (0, 80)) for r in res) < 3


@pytest.mark.parametrize(("off", "n_waters"), [(15, 3), (20, 2)])
def test_window_of_a_state_is_angstd_cutoff(monkeypatch, off, n_waters):
    # tight states of 30 at 0 and 120 deg of azimuth, 6 at 240, and 12 more
    # orientations off the two states by off deg: within 17 deg they are in the
    # states' windows (3 waters); at 20 deg they are outside, 12 of 78 (15%), so
    # some are diffuse and the 6 are no peak (2 waters)
    rest = [_along(a + s * off) for a in (0, 120) for s in (1, -1) for _ in range(3)]
    orientations, labels = _labelled_states(
        [
            (np.tile(_along(0), (30, 1)), 1),
            (np.tile(_along(120), (30, 1)), 2),
            (np.tile(_along(240), (6, 1)), 3),
            (np.array(rest), -1),
        ]
    )
    res = _half_conserved_with_labels(monkeypatch, orientations, labels)
    assert len(res) == n_waters


def test_merged_waters_need_no_dip_between_them_only():
    # cluster 1 holds two tight lumps 30 deg of azimuth apart, cluster 2 one
    # lump of 60 between them: no dip between the two clusters, so their waters
    # are one state (a dip inside cluster 1 is not looked for)
    x = np.vstack([_disc(_along(0), 30, 2.0), _disc(_along(30), 30, 2.0)])
    assert len(_waters_of([x, _disc(_along(15), 60, 2.0)])) == 1
