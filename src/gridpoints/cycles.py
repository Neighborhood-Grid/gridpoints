"""
Shifts of points along long cycles of cells, that decrease the transport cost
sum_a |T(a) - a|**2, where T(a) is the point stored in the cell a.

Shifting the points of a cycle of cells a_0 -> a_1 -> ... -> a_0 changes the
cost by exactly -2 * sum_i <T(a_i), a_{i+1} - a_i>. The sorts along the lattice
directions only swap points along lines. Here we look for long cycles.

T is the sum of a gradient, that no cycle can improve, and of a rotation
rot(psi), with laplacian(psi) = curl(T). The level lines of psi are closed
curves that follow this rotation: they are the candidate cycles.

psi is given on the corners of the cells: array (S, n+1, m+1) for S slices (n, m).
"""

import math

from .array_libs import arange, astype, bincount, empty, flatnonzero, get_backend, zeros


def corners(F):
    """Views of F (S, n+1, m+1) on the 4 corners of each cell: north-west, ne, sw, se."""
    return F[:, :-1, :-1], F[:, :-1, 1:], F[:, 1:, :-1], F[:, 1:, 1:]


def stream_function(U, V):
    """Solve laplacian(psi) = curl(U, V), with psi = 0 on the border.
    U, V : components of T along the rows and the columns of the slices (S, n, m)."""
    xp, _ = get_backend(U)
    S, n, m = U.shape
    (u0, u1, u2, u3), (v0, v1, v2, v3) = corners(U), corners(V)
    curl = ((v2 + v3 - v0 - v1) - (u1 + u3 - u0 - u2)) / 2

    # The sine basis diagonalizes the laplacian
    def sine_basis(n):
        k = arange(n - 1, U.dtype, U) + 1
        return (2 / n)**.5 * xp.sin(math.pi / n * k[:, None] * k), 2 * xp.cos(math.pi / n * k) - 2
    (P, eig_p), (Q, eig_q) = sine_basis(n), sine_basis(m)
    psi = zeros((S, n + 1, m + 1), U.dtype, U)
    psi[:, 1:-1, 1:-1] = P @ (P @ curl @ Q / (eig_p[:, None] + eig_q)) @ Q
    return psi


def remove_saddles(psi, n_iter=3):
    """Raise some corners, in place, so that no level line crosses itself in a cell."""
    xp, _ = get_backend(psi)
    nw, ne, sw, se = corners(psi)
    for _ in range(n_iter):
        pass_nw = xp.minimum(nw, se)
        ne[...] = xp.where(pass_nw > xp.maximum(ne, sw), pass_nw, ne)
        pass_ne = xp.minimum(ne, sw)
        nw[...] = xp.where(pass_ne > xp.maximum(nw, se), pass_ne, nw)


def shift_level_lines(T, order, psi, cells, axes, strides, max_lines=256):
    """Shift by one cell the points along the level lines of psi, when it is a gain.
    T (cells, D) and order (cells,) are modified in place. Returns the total gain.

    cells : int array (S, n, m), index of the cells of the slices
    axes, strides : axes of the slices, and steps between two cells along them
    """
    xp, _ = get_backend(psi)
    nw, ne, sw, se = corners(psi)
    low = xp.minimum(xp.minimum(nw, ne), xp.minimum(sw, se))
    high = xp.maximum(xp.maximum(nw, ne), xp.maximum(sw, se))

    # One line per unit of psi moves the points by their full rotation. The lines are
    # processed by groups: in a group they are `gap` apart, and never share a cell.
    gap = float((high - low).max()) * (1 + 1e-6) + 1e-12
    n_lines = min(max(8, math.ceil(gap)), max_lines)
    psi, low, high = psi / gap, low / gap, high / gap
    nw, ne, sw, se = [F.reshape(-1) for F in corners(psi)]
    cells = cells.reshape(-1)
    rank = empty((len(T),), 'int64', T)
    gain = 0
    for k in range(n_lines):
        shift = (k + .5) / n_lines
        crossed = flatnonzero(xp.floor(high + shift) > xp.floor(low + shift))
        if len(crossed):
            regions = [xp.floor(F[crossed] + shift) for F in (nw, ne, sw, se)]
            gain += _shift_boundaries(T, order, regions, cells[crossed], axes, strides, rank)
    return gain


def _shift_boundaries(T, order, regions, src, axes, strides, rank):
    """Shift the points along the closed boundaries between regions, when it is a gain.

    regions : region of the 4 corners of the K cells crossed by a boundary
    src : index of these cells. rank : buffer (cells,)
    """
    xp, _ = get_backend(T)
    nw, ne, sw, se = regions
    K = len(src)

    # 1. Next cell along the boundary: the highest region is on the right
    rows = astype(sw > se, 'int64') - astype(ne > nw, 'int64')
    cols = astype(se > ne, 'int64') - astype(nw > sw, 'int64')
    valid = (abs(rows) + abs(cols) == 1) & ((nw != se) | (ne != sw))
    dest = xp.where(valid, src + rows * strides[0] + cols * strides[1], src)
    gain = xp.where(valid, rows * T[src, axes[0]] + cols * T[src, axes[1]], 0.)

    # 2. Label the cycles by their smallest cell, in log2(length) steps.
    # The paths that end in an invalid cell get the label -1.
    index = arange(K, 'int64', T)
    rank[src] = index
    ahead = rank[dest]
    label = xp.where(valid, index, -1)
    while True:
        smallest = xp.minimum(label, label[ahead])
        if bool((smallest == label).all()):
            break
        label, ahead = smallest, ahead[ahead]

    # 3. Shift the winning cycles
    total = bincount(label + 1, gain, K + 1)
    total[0] = 0
    win = total[label + 1] > 1e-6
    src, dest = src[win], dest[win]
    T[dest], order[dest] = T[src], order[src]
    return float(total[total > 1e-6].sum())