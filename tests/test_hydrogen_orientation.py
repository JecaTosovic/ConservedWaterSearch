"""Unit and regression test for the ConservedWaterSearch package."""

# Import package, test suite, and other packages as needed
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

import inspect
import warnings

import numpy as np
import pytest

import ConservedWaterSearch.hydrogen_orientation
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
    if "not_conserved" in data_label:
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
    # one cluster split 16 deg either side of mean_angle from a tight one: the
    # mean angles seen from each side differ by ~0.8 deg, so at 109.9 only one
    # is within 5 deg of 104.5; which side is which depends on the bigger cluster
    rng = np.random.default_rng(3)
    tight = _random_unit(rng)
    e1, _ = _orthonormal_basis(rng, tight)

    def at(angle):
        t = np.deg2rad(angle)
        return np.cos(t) * tight + np.sin(t) * e1

    orientations = np.vstack(
        [
            _ring(rng, at(mean_angle - 16), n_split),
            _ring(rng, at(mean_angle + 16), n_split),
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
# the three states a WCW was built from; and the number of waters
ORDER_SITES = {
    "rotor_sample_HCW": ([[(-0.36, -0.919, 0.157)]], 5),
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
            # every water has the shared hydrogen
            assert all(_angle(r[0], states[0][0]) < 5 for r in res)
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
    # the shared hydrogen on a ring of 30 orientations 20 deg around its direction,
    # the other on two rings of 15 orientations 25.5 deg around two directions on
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
            _ring(rng, a, 30, np.tan(np.deg2rad(20))),
            _ring(rng, np.cos(t) * a + np.sin(t) * e1, 15, radius),
            _ring(rng, np.cos(t) * a - np.sin(t) * e1, 15, radius),
        ]
    )
    res = ConservedWaterSearch.hydrogen_orientation.find_half_conserved_orientations(
        orientations, min_samp_data_size_pct=0.15, xi=0.05
    )
    assert [r[2] for r in res] == ["HCW", "HCW"]


@pytest.mark.parametrize(("radius_deg", "n_waters"), [(30, 1), (35, 0)])
def test_wcw_pair_angles_to_the_mean_direction(radius_deg, n_waters):
    # two rings of 30 orientations around two directions at the water angle: at
    # 35 deg the angles of each ring to the mean direction of the other spread by
    # more than the WCW cutoff of 22.5 deg (to the shorter mean vector by less)
    rng = np.random.default_rng(0)
    a = _random_unit(rng)
    radius = np.tan(np.deg2rad(radius_deg))
    orientations = np.vstack(
        [
            _ring(rng, a, 30, radius),
            _ring(rng, _rotated(rng, a, WATER_ANGLE_DEG), 30, radius),
        ]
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
    # of two waters pointing the same way, the one more molecules have is kept:
    # cluster 0 holds H1 of 10 molecules, 1 (3 deg off) of 4, 2 their H2s
    distinct = ConservedWaterSearch.hydrogen_orientation.__dict__["__distinct_waters"]
    a = np.array([1.0, 0, 0])
    orientations = np.vstack(
        [[a] * 10, [_turned(a, np.array([0, 0, 1.0]), 3)] * 4, [[0, 1.0, 0]] * 14]
    )
    labels = np.array([0] * 10 + [1] * 4 + [2] * 14)
    molecules = (np.arange(14), np.arange(14, 28))
    assert distinct(orientations, labels, [[1, 2], [0, 2]], molecules, 22.5) == [[0, 2]]


def test_wcw_partner_tie_broken_by_the_water_angle():
    # a holds the other hydrogen of 6 molecules with b and of 6 with c, b and c
    # that of 20 with d and e: a's water is with b, nearer the water angle than c
    # (104.5 against 112.5 deg); rings, so the clusters do not depend on a seed
    x, _, a = np.eye(3)
    b = _turned(a, x, WATER_ANGLE_DEG)
    c = _turned(a, x, -112.5)
    d = _turned(_turned(b, np.cross(b, x), WATER_ANGLE_DEG), b, 255)
    e = _turned(_turned(c, np.cross(c, x), WATER_ANGLE_DEG), c, 105)
    names = {"a": a, "b": b, "c": c, "d": d, "e": e}
    rng = np.random.default_rng(0)
    molecules = [("a", "b", 6), ("a", "c", 6), ("b", "d", 20), ("c", "e", 20)]
    h1, h2 = (
        np.vstack([_ring(rng, names[m[k]], m[2]) for m in molecules]) for k in (0, 1)
    )
    find = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations
    pairs = [
        _pair_names(find(_molecules_in_order(h1, h2, seed), xi=0.05), names)
        for seed in range(30)
    ]
    # OPTICS may leave a few orientations of a as noise, which changes the counts
    assert pairs.count(["ab", "bd", "ce"]) >= 28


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
    # the WCW cutoff, so it is in no water; the one pair at the water angle is
    orientations = np.loadtxt("tests/data/sample_circular_only_WCW.dat")
    res = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations(
        orientations, xi=0.001
    )
    assert [r[2] for r in res] == ["WCW"]


def test_hcw_found_at_30_molecules():
    # HCW sites of 30 molecules, the other hydrogen in two directions, scattered
    # 5 deg: OPTICS splits the shared hydrogen into clusters and noise, which the
    # HCW check takes whole; HCW in 24 of 24 here, 5 when only one cluster with
    # noise is taken whole, 0 when none
    found = 0
    for seed in range(24):
        dirs, _ = _site(np.random.default_rng([31, 2, 30, seed]), "HCW", 2, 30, 5.0)
        res = ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
            np.vstack(dirs)
        )
        found += [r[2] for r in res[:1]] == ["HCW"]
    assert found >= 18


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


def test_close_directions_are_not_one_hcw_cluster():
    # two states, 21 and 9 of 30 molecules scattered 8 deg, H1 of one 18 or 25 deg
    # from H2 of the other: a cluster is not grown over another direction (more
    # than half the HCW cutoff from their mean direction); HCW in 1 of 24 here, 11
    # when allowed up to the full cutoff
    found = 0
    for sep in (18, 25):
        for seed in range(12):
            rng = np.random.default_rng([71, sep, seed])
            a1 = _random_unit(rng)
            a2 = _rotated(rng, a1, WATER_ANGLE_DEG)
            b2 = _rotated(rng, a1, sep)
            b1 = _rotated(rng, b2, WATER_ANGLE_DEG)
            h1 = np.vstack([_spread(rng, a1, 21, 8.0), _spread(rng, b1, 9, 8.0)])
            h2 = np.vstack([_spread(rng, a2, 21, 8.0), _spread(rng, b2, 9, 8.0)])
            res = (
                ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
                    np.vstack([h1, h2])
                )
            )
            found += [r[2] for r in res[:1]] == ["HCW"]
    assert found <= 4
