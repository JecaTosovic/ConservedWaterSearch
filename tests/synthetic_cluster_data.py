"""Synthetic water sites built from geometry alone.

Six sites 9 A apart, rows ordered by snapshot. A site's waters are a few
orientation states, each a water at the 104.5 degree angle, turned by a random
rotation; snapshot ``s`` takes state ``s % n_states``. Nothing is checked
against the library while building: what the analysis must report for a site
follows from how it is built, one water per state, given as ``pairs`` by
:func:`expected_for`. With the default options, at 30 snapshots:

- FCW: both hydrogens in one state. Two orientation clusters of 30 at 104.5
  degrees (cutoff 5), spread about 2 degrees (cutoff 17).
- HCW: the first hydrogen in one state, the second in 2 or 3 states evenly
  spaced around it on the 104.5 degree cone. Not FCW: any two groups have an
  inertia of at least 0.417 (2 states) or 0.469 (3 states) per orientation
  (cutoff 0.4); over 100 random frames KMeans finds 0.418 with centres 133.5
  degrees apart (2 states), or 0.548 to 0.595 with centres 125.7 to 136.7
  degrees apart (3 states; cutoff 120). HCW: the biggest cluster is the 30 of
  the first hydrogen (25.5 to 34.5), all others at 104.5 degrees from it
  (cutoff 15).
- WCW: the whole molecule in 2 states, the second the first turned 180 degrees
  about the normal of its plane, which reverses both hydrogens. No direction
  is shared, and the other state's hydrogens are 75.5 or 180 degrees away,
  never within 15 degrees of 104.5. Not FCW: KMeans centres 180 degrees apart
  (cutoff 120). Not HCW: the biggest cluster holds 15 (more than 25.5
  needed). WCW: two pairs of clusters of 15 (more than 10.5 needed), at 104.5
  degrees, explaining all 60 orientations (more than 42 needed).

At 30 snapshots the snapshots sharing a hydrogen direction spread it evenly on
a ring 0.05 (about 3 degrees) around it. These rings are idealised: the HCW and
WCW results hinge on OPTICS-xi with min_samples 4 taking each ring as one
cluster, with no margin against scatter. In 100 draws, dropping 5 of the 30
molecules leaves HCW correct in 1 to 2 and WCW in 35, angular jitter of 0.25
degrees HCW in none and WCW in 5, and a Gaussian or uniform spread turns nearly
every HCW into WCW; FCW is unaffected. Realistic scatter is covered by
``SCATTERED_CONFIG``: 500 snapshots, each hydrogen scattered at random by 5
degrees along each tangent axis. Oxygens are always spread at random.
"""

from __future__ import annotations

import copy
import functools

import numpy as np

WATER_ANGLE_DEG = 104.5
N_SNAPSHOTS = 30
N_WATERS = 6
BOND_LENGTH = 1.0
OXYGEN_SIGMA = 0.05
HYDROGEN_SPREAD = 0.05


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=3)
    return vec / np.linalg.norm(vec)


def _random_perpendicular(rng: np.random.Generator, u: np.ndarray) -> np.ndarray:
    vec = rng.normal(size=3)
    vec = vec - np.dot(vec, u) * u
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return _random_perpendicular(rng, u)
    return vec / norm


def _orthonormal_basis(
    rng: np.random.Generator, u: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    v = _random_perpendicular(rng, u)
    w = np.cross(u, v)
    return v, w / np.linalg.norm(w)


def _ring(rng: np.random.Generator, centre: np.ndarray, n: int, radius: float = 0.02):
    """Evenly spaced unit vectors on a small ring around centre."""
    e1, e2 = _orthonormal_basis(rng, centre)
    phi = 2 * np.pi * np.arange(n) / n
    pts = centre + radius * (np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2))
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


def _spread(rng, centre, n, scatter_deg):
    """N unit vectors around centre: an even ring, or Gaussian scatter.

    ``scatter_deg`` is the standard deviation in degrees along each of two
    tangent axes; ``None`` gives the ring.
    """
    if scatter_deg is None:
        return _ring(rng, centre, n, HYDROGEN_SPREAD)
    e1, e2 = _orthonormal_basis(rng, centre)
    tangent = rng.normal(scale=np.tan(np.deg2rad(scatter_deg)), size=(n, 2))
    pts = centre + tangent @ np.array([e1, e2])
    return pts / np.linalg.norm(pts, axis=1, keepdims=True)


def _site(rng, wtype, n_states, n_snapshots, scatter_deg):
    """Unit H1 and H2 directions of each snapshot, and the (H1, H2) states."""
    # a random frame turns the site as a whole
    u = _random_unit(rng)
    v, w = _orthonormal_basis(rng, u)
    theta = np.deg2rad(WATER_ANGLE_DEG)

    def cone(phi):
        return np.cos(theta) * u + np.sin(theta) * (np.cos(phi) * v + np.sin(phi) * w)

    if (wtype, n_states) == ("FCW", 1):
        states = [(u, cone(0.0))]
    elif wtype == "HCW" and n_states in (2, 3):
        phis = 2 * np.pi * np.arange(n_states) / n_states
        states = [(u, cone(phi)) for phi in phis]
    elif (wtype, n_states) == ("WCW", 2):
        states = [(u, cone(0.0)), (-u, -cone(0.0))]
    else:
        msg = f"No {wtype} site with {n_states} states"
        raise ValueError(msg)
    state = np.arange(n_snapshots) % len(states)
    dirs = np.empty((2, n_snapshots, 3))
    for h in (0, 1):
        centres = np.array([s[h] for s in states])
        for centre in np.unique(centres, axis=0):
            snaps = np.flatnonzero((centres[state] == centre).all(axis=1))
            dirs[h, snaps] = _spread(rng, centre, len(snaps), scatter_deg)
    return dirs, states


@functools.cache
def _build(seed, sites, n_snapshots, scatter_deg):
    rng = np.random.default_rng(seed)
    centers = np.array(
        [[24.0, 9.0 * (idx % 3), 9.0 * (idx // 3)] for idx in range(len(sites))]
    )
    built = [_site(rng, *site, n_snapshots, scatter_deg) for site in sites]
    rows = []
    for snap in range(n_snapshots):
        for center, (dirs, _) in zip(centers, built, strict=True):
            oxygen = center + rng.normal(scale=OXYGEN_SIGMA, size=3)
            h1, h2 = oxygen + BOND_LENGTH * dirs[:, snap]
            rows.append(np.concatenate([oxygen, h1, h2]))
    expected = {
        "centers": centers,
        "types": [wtype for wtype, _ in sites],
        "pairs": [states for _, states in built],
    }
    return np.asarray(rows), expected


def generate_dataset(seed, sites, n_snapshots=N_SNAPSHOTS, scatter_deg=None):
    """Rows of oxygen, H1 and H2 positions, and what each site must give.

    ``sites`` holds a (water type, number of states) pair per site. Built once
    per set of arguments for the session; callers get copies.
    """
    data, expected = _build(seed, tuple(sites), n_snapshots, scatter_deg)
    return data.copy(), copy.deepcopy(expected)


_WCW_SITES = (("WCW", 2),) * 3
DATASET_CONFIGS = {
    "set1": {"seed": 222, "sites": (("FCW", 1), ("HCW", 3), ("HCW", 3), *_WCW_SITES)},
    "set2": {"seed": 444, "sites": (("FCW", 1), ("HCW", 3), ("HCW", 2), *_WCW_SITES)},
}
# the sites of set2 with realistic scatter, which needs many more snapshots
SCATTERED_CONFIG = {
    "seed": 555,
    "sites": DATASET_CONFIGS["set2"]["sites"],
    "n_snapshots": 500,
    "scatter_deg": 5.0,
}


def expected_for(name: str) -> dict:
    """Centres, types, and per site the (H1, H2) directions of each water."""
    return generate_dataset(**DATASET_CONFIGS[name])[1]
