"""Unit and regression test for the ConservedWaterSearch package."""

# Import package, test suite, and other packages as needed
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

import numpy as np
import pytest

import ConservedWaterSearch.hydrogen_orientation
from tests.synthetic_cluster_data import (
    WATER_ANGLE_DEG,
    _orthonormal_basis,
    _random_unit,
)

make_ho_plots = 0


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
    orientations = np.asarray([[1, 0, 0], [0, 1, 0]])
    ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
        orientations
    )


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


def _ring(rng, centre, n, radius=0.02):
    """Evenly spaced unit vectors on a small ring around centre."""
    e1, e2 = _orthonormal_basis(rng, centre)
    phi = 2 * np.pi * np.arange(n) / n
    pts = centre + radius * (np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2))
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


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


def test_wcw_credits_cluster_whose_partner_is_used():
    # hub a pairs with b and c (104.5 deg either side), d is at 104.5 deg only
    # from b, -b is unrelated: a, b, c explain 38 of 60 orientations; d, whose only
    # partner b is already paired, brings it to 52 > 42 without a pair of its own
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
    res = ConservedWaterSearch.hydrogen_orientation.find_weakly_conserved_orientations(
        orientations
    )
    assert [r[2] for r in res] == ["WCW", "WCW"]


def test_isotropic_orientations_false_positive_bound():
    rng = np.random.default_rng(0)
    n_classified = sum(
        len(
            ConservedWaterSearch.hydrogen_orientation.hydrogen_orientation_analysis(
                rng.normal(size=(60, 3))
            )
        )
        > 0
        for _ in range(40)
    )
    # classified of these 40: main 21, bcf4f80 11, with the WCW credit fix 21
    assert n_classified <= 23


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
