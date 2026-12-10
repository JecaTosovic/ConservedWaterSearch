"""Synthetic water sites built from geometry alone.

Six sites 9 A apart over 30 snapshots, rows ordered by snapshot. A site's
waters are a few orientation states, each a water at the 104.5 degree angle,
turned by a random rotation; snapshot ``s`` takes state ``s % n_states``.
Nothing is checked against the library while building: what the analysis must
report for a site follows from how it is built, one water per state, given as
``pairs`` by :func:`expected_for`. With the default options:

- FCW: both hydrogens in one state. Two orientation clusters of 30 at 104.5
  degrees (cutoff 5), spread about 2 degrees (cutoff 17).
- HCW: the first hydrogen in one state, the second in 3 states 120 degrees
  apart around it on the 104.5 degree cone. Not FCW: any two groups have an
  inertia of at least 0.47 per orientation (cutoff 0.4); KMeans finds 0.55,
  centres 137 degrees apart (cutoff 120). HCW: the biggest cluster is the 30
  of the first hydrogen (25.5 to 34.5), all others at 104.5 degrees from it
  (cutoff 15).
- WCW: the whole molecule in 2 states, the second the first turned 180 degrees
  about the normal of its plane, which reverses both hydrogens. No direction
  is shared, and the other state's hydrogens are 75.5 or 180 degrees away,
  never within 15 degrees of 104.5. Not FCW: KMeans centres 180 degrees apart
  (cutoff 120). Not HCW: the biggest cluster holds 15 (more than 25.5
  needed). WCW: two pairs of clusters of 15 (more than 10.5 needed), at 104.5
  degrees, explaining all 60 orientations (more than 42 needed).

The snapshots sharing a hydrogen direction spread it evenly on a ring 0.05
(about 3 degrees) around it, not at random: the HCW and WCW analyses cluster
orientations with min_samples 4 at 30 snapshots, and OPTICS-xi splits a
randomly spread cluster of 30 into pieces (a Gaussian or uniform spread of the
conserved hydrogen turns an HCW site into WCW in nearly every draw). Oxygens
are spread at random.
"""

from __future__ import annotations

import copy
import functools

import numpy as np

WATER_ANGLE_DEG = 104.5
N_SNAPSHOTS = 30
N_WATERS = 6
SITE_TYPES = ("FCW", "HCW", "HCW", "WCW", "WCW", "WCW")
BOND_LENGTH = 1.0
OXYGEN_SIGMA = 0.05
HYDROGEN_SPREAD = 0.05
# states of the second hydrogen of an HCW, evenly spaced around the first
HCW_STATES = 3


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


def _site(rng: np.random.Generator, wtype: str) -> tuple[np.ndarray, list]:
    """Unit H1 and H2 directions of each snapshot, and the (H1, H2) states."""
    # a random frame turns the site as a whole
    u = _random_unit(rng)
    v, w = _orthonormal_basis(rng, u)
    theta = np.deg2rad(WATER_ANGLE_DEG)
    cone = [
        np.cos(theta) * u + np.sin(theta) * (np.cos(phi) * v + np.sin(phi) * w)
        for phi in 2 * np.pi * np.arange(HCW_STATES) / HCW_STATES
    ]
    if wtype == "FCW":
        states = [(u, cone[0])]
    elif wtype == "HCW":
        states = [(u, h2) for h2 in cone]
    elif wtype == "WCW":
        states = [(u, cone[0]), (-u, -cone[0])]
    else:
        msg = f"Unknown water type: {wtype}"
        raise ValueError(msg)
    state = np.arange(N_SNAPSHOTS) % len(states)
    dirs = np.empty((2, N_SNAPSHOTS, 3))
    for h in (0, 1):
        centres = np.array([s[h] for s in states])
        for centre in np.unique(centres, axis=0):
            snaps = np.flatnonzero((centres[state] == centre).all(axis=1))
            dirs[h, snaps] = _ring(rng, centre, len(snaps), HYDROGEN_SPREAD)
    return dirs, states


@functools.cache
def _build(seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    centers = np.array(
        [[24.0, 9.0 * (idx % 3), 9.0 * (idx // 3)] for idx in range(N_WATERS)]
    )
    sites = [_site(rng, wtype) for wtype in SITE_TYPES]
    rows = []
    for snap in range(N_SNAPSHOTS):
        for center, (dirs, _) in zip(centers, sites, strict=True):
            oxygen = center + rng.normal(scale=OXYGEN_SIGMA, size=3)
            h1, h2 = oxygen + BOND_LENGTH * dirs[:, snap]
            rows.append(np.concatenate([oxygen, h1, h2]))
    expected = {
        "centers": centers,
        "types": list(SITE_TYPES),
        "pairs": [states for _, states in sites],
    }
    return np.asarray(rows), expected


def generate_dataset(seed: int) -> tuple[np.ndarray, dict]:
    """Rows of oxygen, H1 and H2 positions, and what each site must give.

    Built once per seed for the session; callers get copies.
    """
    data, expected = _build(seed)
    return data.copy(), copy.deepcopy(expected)


DATASET_CONFIGS = {"set1": {"seed": 222}, "set2": {"seed": 444}}


def expected_for(name: str) -> dict:
    """Centres, types, and per site the (H1, H2) directions of each water."""
    return generate_dataset(DATASET_CONFIGS[name]["seed"])[1]
