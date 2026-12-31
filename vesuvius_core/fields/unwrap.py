"""2-D wrapped-phase residue detection and Goldstein branch-cut phase unwrapping.

Implements integer plaquette-circulation residue detection, greedy nearest-partner
Goldstein branch-cut construction (with optional per-plaquette cut cost weighting
and border tying for unbalanced boundary-winding residues), breadth-first
flood-fill phase integration, and integer winding-turn indexing.

Every operator works on general 2-D float arrays using pure NumPy without
external MIP or min-cost-flow solvers.
"""

from __future__ import annotations

from collections import deque
import math

import numpy as np

TWO_PI = 2.0 * np.pi

__all__ = [
    "TWO_PI",
    "wrap",
    "residue_charges",
    "branch_cuts",
    "unwrap_branch_cut",
    "winding_index",
]


def wrap(x: np.ndarray) -> np.ndarray:
    """Wrap angles ``x`` (radians) into the half-open interval ``(-pi, pi]``."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.pi - np.mod(np.pi - x_arr, TWO_PI)


def residue_charges(phase: np.ndarray) -> np.ndarray:
    """Compute integer plaquette residue charges on a 2-D wrapped phase grid.

    Parameters
    ----------
    phase : (H, W) array_like
        Wrapped phase values in radians.

    Returns
    -------
    charges : (H - 1, W - 1) int64 ndarray
        Entry ``(i, j)`` is the closed-loop phase circulation around
        ``(i, j) -> (i, j+1) -> (i+1, j+1) -> (i+1, j) -> (i, j)`` divided by
        ``2 * pi`` and rounded to the nearest integer. Non-zero entries mark
        phase vortices across which path integration depends on path choice.
    """
    phase_arr = np.asarray(phase, dtype=np.float64)
    if phase_arr.ndim != 2:
        raise ValueError(f"residue_charges expects a 2-D phase array, got shape {phase_arr.shape!r}")

    top = phase_arr[:-1, :-1]
    right = phase_arr[:-1, 1:]
    bot_right = phase_arr[1:, 1:]
    bot = phase_arr[1:, :-1]

    d1 = wrap(right - top)
    d2 = wrap(bot_right - right)
    d3 = wrap(bot - bot_right)
    d4 = wrap(top - bot)

    return np.round((d1 + d2 + d3 + d4) / TWO_PI).astype(np.int64)


def _bresenham_line(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    """Return integer grid coordinates along the segment from ``(r0, c0)`` to ``(r1, c1)``."""
    points: list[tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        points.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return points


def branch_cuts(charges: np.ndarray, cost: np.ndarray | None = None) -> np.ndarray:
    """Build a boolean mask of branch-cut plaquettes pairing opposite-sign residues.

    Positive and negative residues (expanded by multiplicity ``abs(charge)`` in
    row-major order) are paired greedily. When ``cost`` is supplied (same shape
    as ``charges``, lower meaning cheaper to cut), candidate distance ``d`` is
    weighted by ``1 + mean(cost along the straight Bresenham segment)``. Any
    unmatched residues caused by non-zero outer boundary circulation are tied
    to the nearest border of the plaquette lattice.
    """
    charges_arr = np.asarray(charges)
    if charges_arr.ndim != 2:
        raise ValueError(f"branch_cuts expects a 2-D charges array, got shape {charges_arr.shape!r}")
    h, w = charges_arr.shape

    cost_arr: np.ndarray | None = None
    if cost is not None:
        cost_arr = np.asarray(cost, dtype=np.float64)
        if cost_arr.shape != charges_arr.shape:
            raise ValueError(
                f"cost shape {cost_arr.shape!r} does not match charges shape {charges_arr.shape!r}"
            )

    mask = np.zeros((h, w), dtype=bool)

    pos_positions: list[tuple[int, int]] = []
    neg_positions: list[tuple[int, int]] = []
    for i in range(h):
        for j in range(w):
            c = int(charges_arr[i, j])
            if c > 0:
                pos_positions.extend([(i, j)] * c)
            elif c < 0:
                neg_positions.extend([(i, j)] * (-c))

    neg_available = list(range(len(neg_positions)))

    for p in pos_positions:
        if not neg_available:
            break
        best_idx: int | None = None
        best_metric: float | None = None
        best_line: list[tuple[int, int]] = []
        for idx in neg_available:
            n = neg_positions[idx]
            d = math.hypot(p[0] - n[0], p[1] - n[1])
            line = _bresenham_line(p[0], p[1], n[0], n[1])
            if cost_arr is not None:
                mean_cost = float(np.mean([cost_arr[pt[0], pt[1]] for pt in line]))
                metric = d * (1.0 + mean_cost)
            else:
                metric = d
            if (
                best_metric is None
                or metric < best_metric - 1e-12
                or (abs(metric - best_metric) <= 1e-12 and best_idx is not None and idx < best_idx)
            ):
                best_metric = metric
                best_idx = idx
                best_line = line
        for pt in best_line:
            mask[pt[0], pt[1]] = True
        if best_idx is not None:
            neg_available.remove(best_idx)

    # Tie remaining unmatched residues (from non-zero outer boundary circulation)
    # to the nearest plaquette-grid border so flood-fill integration cannot loop
    # around an isolated vortex.
    leftovers = list(pos_positions[len(neg_positions) :])
    leftovers += [neg_positions[idx] for idx in neg_available]
    for i, j in leftovers:
        candidates = ((0, j), (h - 1, j), (i, 0), (i, w - 1))
        target = min(candidates, key=lambda t: (abs(t[0] - i) + abs(t[1] - j), t))
        for pt in _bresenham_line(i, j, target[0], target[1]):
            mask[pt[0], pt[1]] = True

    return mask


def unwrap_branch_cut(phase: np.ndarray, cost: np.ndarray | None = None) -> np.ndarray:
    """Unwrap a 2-D phase array by breadth-first flood-fill avoiding branch cuts.

    Starts deterministically at ``(0, 0)`` and integrates wrapped 4-neighbor
    phase differences across every edge not blocked by an adjacent cut plaquette.
    Grid cells isolated behind closed branch cuts remain ``np.nan``.
    """
    phase_arr = np.asarray(phase, dtype=np.float64)
    if phase_arr.ndim != 2 or phase_arr.shape[0] == 0 or phase_arr.shape[1] == 0:
        raise ValueError(
            f"unwrap_branch_cut expects a non-empty 2-D phase array, got shape {phase_arr.shape!r}"
        )
    h, w = phase_arr.shape
    charges = residue_charges(phase_arr)
    cuts = branch_cuts(charges, cost=cost)
    hc, wc = cuts.shape

    def is_cut(i: int, j: int) -> bool:
        if i < 0 or j < 0 or i >= hc or j >= wc:
            return False
        return bool(cuts[i, j])

    phi = np.full((h, w), np.nan, dtype=np.float64)
    visited = np.zeros((h, w), dtype=bool)
    phi[0, 0] = phase_arr[0, 0]
    visited[0, 0] = True
    dq: deque[tuple[int, int]] = deque([(0, 0)])

    while dq:
        i, j = dq.popleft()
        cur_val = phi[i, j]
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if ni < 0 or nj < 0 or ni >= h or nj >= w or visited[ni, nj]:
                continue
            if di == 0:
                jj = min(j, nj)
                blocked = is_cut(i - 1, jj) or is_cut(i, jj)
            else:
                ii = min(i, ni)
                blocked = is_cut(ii, j - 1) or is_cut(ii, j)
            if blocked:
                continue
            delta = float(wrap(phase_arr[ni, nj] - phase_arr[i, j]))
            phi[ni, nj] = cur_val + delta
            visited[ni, nj] = True
            dq.append((ni, nj))

    return phi


def winding_index(phi: np.ndarray) -> np.ndarray:
    """Convert an unwrapped phase field ``phi`` (radians) to integer turns ``round(phi / (2*pi))``."""
    phi_arr = np.asarray(phi, dtype=np.float64)
    return np.round(phi_arr / TWO_PI).astype(np.int64)
