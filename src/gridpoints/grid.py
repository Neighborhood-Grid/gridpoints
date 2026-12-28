"""
Grid: a batch of point clouds, the cell of each point, and everything that has to be
computed only once to move the points (ranks along the lattice directions, ...).

The primitives `sort` and `shift_cycles` update `grid.order`, and can be chained in any
order. `grid.argsort()` gives the result.
"""

import itertools
import math

from .array_libs import (
    arange, argsort, any_true, astype, empty, get_backend, inplace_sort,
    nan_infs_to_num_and_tiebreaker, ones, precision, random, take_along_axis, take_cells,
    take_flat, zeros,
)
from .cycles import remove_saddles, shift_level_lines, stream_function
from .diagonal_tricks import fibers, sorted_flags
from .kdtree import kdtree_order


class Grid:
    """
    X : array (B, N, D), the point clouds, finite and without ties
    shape : tuple of D ints, with product N
    level : maximum order of the lattice directions
    start : int array (B, N), index of the point in each cell at the beginning

    The points are stored in the order of their first cell, so that neighbours are close
    in memory. order[b, c] is the position in this storage of the point in the cell c.
    """

    def __init__(self, X, shape, level, start, verbose=0):
        self.B, self.N, self.D = X.shape
        self.xp, _ = get_backend(X)
        self.int = precision(self.B * self.N)[1]
        self.shape = tuple(shape)
        self.set_level(level)
        self.X = take_along_axis(X, start[..., None], 1)
        self.start = start
        self.verbose = verbose
        self.order = self._identity()
        self._points = None

    def set_level(self, level):
        """Change the directions of `sort`, and keep the current order."""
        self.level = min(level, self.D)
        self.directions = lattice_directions(self.level, self.shape)
        self._loop = None

    @classmethod
    def from_points(cls, X, shape, level, init, verbose=0):
        """Grid of any point clouds X, for an init in {"kdtree", "shuffle", None}."""
        if verbose:
            print(f"[gridsort] initialisation: {init}")
        B, N, D = X.shape
        float_dtype, int_dtype = precision(N)
        X = nan_infs_to_num_and_tiebreaker(astype(X, float_dtype))
        if init == "kdtree":
            start = kdtree_order(X, shape, int_dtype)
        elif init == "shuffle":
            start = astype(argsort(random((B, N), float_dtype, X)), int_dtype)
        else:
            start = empty((B, N), int_dtype, X)
            start[:] = arange(N, int_dtype, X)
        return cls(X, shape, level, start, verbose)

    def argsort(self):
        """Index of the point in each cell: array (B, N)."""
        return take_along_axis(self.start, self.order, 1)

    def _identity(self):
        order = empty((self.B, self.N), self.int, self.X)
        order[:] = arange(self.N, self.int, self.X)
        return order

    # ============================================
    #          Sorts along the directions
    # ============================================

    @property
    def loop(self):
        """Permutations used by `sort`, built once.

        While sorting along a direction, a cell contains the rank of its point along
        this direction, and the grid is rotated to have the fibers on the last axis.
        Going to the next direction is a permutation of the ranks and of the cells.
        The ranks of the cloud b start at b * N: they are positions in flat arrays.

        Returns (point -> rank along the first direction,
                 [rank along direction k-1 -> rank along direction k],
                 rank along the last direction -> point,
                 [cells of rotation k-1 -> cells of rotation k], [turns of rotation k],
                 cells of the last rotation -> cells of the grid)
        """
        if self._loop is None:
            flat = arange(self.B * self.N, self.int, self.X)
            first_point = arange(self.B, 'int64', self.X)[:, None] * self.N
            steps, moves, turns = [], [], []
            # the last direction comes before the first one
            for k, direction in enumerate(self.directions[-1:] + self.directions):
                points = argsort(sum(v * self.X[:, :, a] for a, v in enumerate(direction) if v))
                points = points + first_point
                cells, turn = fibers(self.shape, direction, self.int, self.X)
                rank = empty(flat.shape, self.int, self.X)
                rank[points.reshape(-1)] = flat
                if k == 1:
                    first = rank.reshape(self.B, self.N)
                if k:
                    steps.append(take_flat(rank, last_points))
                    moves.append(take_flat(back, cells))
                    turns.append(turn * (self.B * self.N))
                back = empty((self.N,), self.int, self.X)
                back[astype(cells.reshape(-1), 'int64')] = flat[:self.N]
                last_points = points
            to_point = astype(points - first_point, self.int)
            self._loop = first, steps, to_point, moves, turns, back
        return self._loop

    def sort(self, n_iter=40):
        """Sort the grids along all the directions, cyclically, until nothing changes.
        Returns which clouds have converged in less than n_iter cycles."""
        first, steps, _, moves, turns, _ = self.loop
        cells = fibers(self.shape, self.directions[0], self.int, self.X)[0]
        ranks = take_cells(take_along_axis(first, self.order, 1), cells)
        order = empty((self.B, self.N), self.int, self.X)
        converged = zeros((self.B,), 'bool', self.X)
        active = arange(self.B, 'int64', self.X)    # clouds still in the loop

        for it in range(n_iter):
            if self.verbose:
                print("-", end="", flush=True)
            unchanged = ones((len(active),), 'bool', self.X)
            for k, (step, move, turn) in enumerate(zip(steps, moves, turns)):
                if it or k:
                    ranks = take_flat(step, take_cells(ranks.reshape(len(active), self.N), move))
                ranks += turn
                unchanged &= sorted_flags(ranks)
                inplace_sort(ranks, -1)
                ranks -= turn

            if any_true(unchanged):
                done, left = active[unchanged], ~unchanged
                order[done] = self._to_order(ranks[unchanged], done)
                converged[done] = True
                ranks, active = ranks[left], active[left]
                if len(active) == 0:
                    break

        if len(active):
            order[active] = self._to_order(ranks, active)
        self.order = order

        if self.verbose:
            print("")
        return converged

    def _to_order(self, ranks, clouds):
        """Points in the cells of the grid, from the ranks at the end of a cycle."""
        *_, to_point, _, _, back = self.loop
        return take_flat(to_point, take_cells(ranks.reshape(len(clouds), self.N), back))

    # ============================================
    #            Shifts along long cycles
    # ============================================

    @property
    def points(self):
        """Points centered and with the same spread as the cells: the distances
        between the points and the cells are in cell units. Flat array (B * N, D)."""
        if self._points is None:
            X = self.X - self.X.mean(1)[:, None]
            spread = sum(n**2 - 1 for n in self.shape) / 12 / self.D
            X = X * (spread / ((X**2).mean(1).mean(-1) + 1e-30))[:, None, None]**.5
            self._points = X.reshape(self.B * self.N, self.D)
        return self._points

    def cost(self):
        """Mean squared distance between the points and their cells, in cell units."""
        T = take_along_axis(self.points.reshape(self.B, self.N, self.D), self.order[..., None], 1)
        T = T.reshape(self.B, *self.shape, self.D)
        cost = 0
        for a, n in enumerate(self.shape):
            cells = arange(n, self.X.dtype, self.X) - (n - 1) / 2
            cost += ((self.xp.moveaxis(T[..., a], a + 1, -1) - cells)**2).mean()
        return float(cost)

    def shift_cycles(self):
        """Decrease the transport cost, by shifts along cycles of cells (see cycles.py).
        All the 2D slices are processed at once, for each pair of axes. Returns the gain."""
        first_point = arange(self.B, 'int64', self.X)[:, None] * self.N
        order = (self.order + first_point).reshape(-1)
        T = self.points[order]
        cells = arange(self.B * self.N, 'int64', self.X).reshape(self.B, *self.shape)
        to_slices = lambda F, p, q: self.xp.moveaxis(
            F.reshape(self.B, *self.shape), (p + 1, q + 1), (-2, -1)).reshape(-1, self.shape[p], self.shape[q])

        gain = 0
        for p, q in itertools.combinations(range(self.D), 2):
            if min(self.shape[p], self.shape[q]) < 2:
                continue
            psi = stream_function(to_slices(T[:, p], p, q), to_slices(T[:, q], p, q))
            remove_saddles(psi)
            strides = math.prod(self.shape[p + 1:]), math.prod(self.shape[q + 1:])
            gain += shift_level_lines(T, order, psi, to_slices(cells, p, q), (p, q), strides)

        self.order = astype(order.reshape(self.B, self.N) - first_point, self.int)
        return gain


# ============================================
#                   Helpers
# ============================================

def lattice_directions(level, shape):
    """Lattice directions with at most `level` non-zero entries, each in {-1, 0, 1}.
    Only one of v and -v is kept: the first non-zero entry is positive.
    The axes of size 1 are ignored: there is nothing to sort along them."""
    lattice = itertools.product(*[(-1, 0, 1) if n > 1 else (0,) for n in shape])
    dirs = [v for v in lattice
            if 0 < sum(map(abs, v)) <= level and next(x for x in v if x) > 0]
    dirs = dirs or [(1,) + (0,) * (len(shape) - 1)]     # a single cell
    return sorted(dirs, key=lambda v: sum(map(abs, v)))

