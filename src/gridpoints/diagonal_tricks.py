"""
Helpers:
Diagonal trick is based on a tensor rotation that allow
to sort arrays efficiently along arbitrary diagonal fibers.

The rotation is the same permutation of the cells for all the grids: it is computed
once for each direction, then applied by simple indexing.
"""

import math

from .array_libs import arange


def fibers(shape, direction, int_dtype, reference_array):
    """
    Rotate the grid so that its fibers along `direction` are on the last axis.

    Returns
    -------
    cells : int array, the cell that comes at each place of the rotated grid
    turns : int array (or 0), broadcastable to `cells`. A diagonal that leaves the grid
        comes back on the other side, as another diagonal: a line of the rotated grid can
        contain several fibers. `turns` increases from one fiber to the next.
    """
    # the smallest axis of the direction in last position
    axes = sorted((a for a, v in enumerate(direction) if v), key=lambda a: -shape[a])
    order = [a for a, v in enumerate(direction) if not v] + axes
    along = arange(shape[axes[-1]], int_dtype, reference_array)

    cells, turns = 0, 0
    for k, a in enumerate(order):
        n = shape[a]
        i = arange(n, int_dtype, reference_array).reshape((n,) + (1,) * (len(order) - 1 - k))
        if a in axes[:-1]:
            i = i + along       # Rotation
            turns = turns + i // n
            i = i % n
        if direction[a] < 0:
            i = n - 1 - i
        cells = cells + i * math.prod(shape[a + 1:])
    return cells, turns


def sorted_flags(X):
    """Bool array of shape (B,): is each grid of the batch X sorted along its last axis?"""
    ok = X[..., 1:] >= X[..., :-1]
    return ok.reshape(len(X), math.prod(ok.shape[1:])).all(1)
