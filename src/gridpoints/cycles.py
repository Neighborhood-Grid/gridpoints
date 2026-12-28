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

from .array_libs import arange, argsort, astype, bincount, empty, flatnonzero, get_backend, zeros


def corners(F):
    """Views of F (S, n+1, m+1) on the 4 corners of each cell: north-west, ne, sw, se."""
    return F[:, :-1, :-1], F[:, :-1, 1:], F[:, 1:, :-1], F[:, 1:, 1:]


def bounds(F):
    """Lowest and highest values of F (S, n+1, m+1) on the corners of each cell."""
    xp, _ = get_backend(F)
    nw, ne, sw, se = corners(F)
    return (xp.minimum(xp.minimum(nw, ne), xp.minimum(sw, se)),
            xp.maximum(xp.maximum(nw, ne), xp.maximum(sw, se)))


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
    """Shift the points along the level lines of psi, when it is a gain.
    T (cells, D) and order (cells,) are modified in place. Returns the total gain.

    cells : int array (S, n, m), index of the cells of the slices
    axes, strides : axes of the slices, and steps between two cells along them
    """
    xp, _ = get_backend(psi)
    low, high = bounds(psi)
    m = cells.shape[2]

    # One line per unit of psi, that moves its points by one cell, gives the full rotation.
    # When there are many lines per cell, keep one line out of 2**doublings, that moves its
    # points by 2**doublings cells: same rotation, for a fraction of the work.
    doublings = max(0, math.floor(math.log2(float((high - low).mean()) + 1e-12)))

    # The lines are processed by groups: in a group they are `gap` apart, and never share
    # a cell. All the lines are traced at once, since they only depend on psi.
    gap = float((high - low).max()) * (1 + 1e-6) + 1e-12
    n_groups = min(max(8, math.ceil(gap / 2**doublings)), max_lines)
    cell, dest, label, sizes = trace_lines(
        astype(xp.floor(psi * (n_groups / gap) + .5), 'int64'), n_groups, doublings)
    cells = cells.reshape(-1)

    gain, start = 0, 0
    for K in sizes:
        a, b, cycle = [F[start:start + K] for F in (cell, dest, label)]
        cycle = xp.maximum(cycle - start + 1, zeros((1,), 'int64', T))     # 0 if not closed
        start += K
        src = cells[a]
        rows, cols = b // m - a // m, b % m - a % m
        gains = bincount(cycle, rows * T[src, axes[0]] + cols * T[src, axes[1]], K + 1)
        gains = xp.where(gains > 1e-6, gains, 0.)
        win = flatnonzero(gains[cycle])
        src, end = src[win], (src + rows * strides[0] + cols * strides[1])[win]
        T[end], order[end] = T[src], order[src]
        gain = gain + gains.sum()
    return float(gain)


def trace_lines(psi, n_groups, doublings):
    """Trace all the level lines of an integer psi (S, n+1, m+1) at once.

    The line t separates the corners psi >= t from the corners psi < t. A step is a pair
    (cell, line that crosses it). The steps are sorted by group: -line modulo n_groups.

    Returns, for each step, its cell, the cell 2**doublings steps further, and the label of
    its cycle: the smallest step on it (-1 if the line is not closed). Then the sizes of the groups.
    """
    xp, _ = get_backend(psi)
    low, high = [F.reshape(-1) for F in bounds(psi)]

    # 1. List the steps: the lines of a cell are low + 1, ..., high
    end = xp.cumsum(high - low, 0)
    first = end - high - 1                  # the step (cell, line) is at first[cell] + line
    crossed = flatnonzero(high > low)
    next_cell = zeros((int(end[-1]) + 1,), 'int64', psi)
    next_cell[end[crossed]] = 1
    cell = crossed[xp.cumsum(next_cell[:-1], 0)]
    index = arange(len(cell), 'int64', psi)
    line = index - first[cell]

    # 2. Sort them by group
    group = -line % n_groups
    sizes = bincount(group, None, n_groups)
    by_group = argsort(group)
    cell, line = cell[by_group], line[by_group]
    position = empty(index.shape, 'int64', psi)
    position[by_group] = index

    # 3. Next step along the line: the highest corners are on the right
    nw, ne, sw, se = [astype(F.reshape(-1)[cell] >= line, 'int8') for F in corners(psi)]
    rows, cols = sw * (1 - se) - ne * (1 - nw), se * (1 - ne) - nw * (1 - sw)
    move = astype(rows, 'int64') * (psi.shape[2] - 1) + cols
    ahead = position[first[cell + move] + line]
    far = ahead
    for _ in range(doublings):
        far = far[far]

    # 4. Label the cycles by their smallest step, in log2(length) iterations.
    # The paths that end in a saddle get the label -1.
    label = xp.where(move != 0, index, -1)
    while True:
        smallest = xp.minimum(label, label[ahead])
        if bool((smallest == label).all()):
            break
        label, ahead = smallest, ahead[ahead]

    return cell, cell[far], label, sizes.tolist()