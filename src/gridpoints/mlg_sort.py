"""
Main fonctions of the library are defined here:
argsort and sort

They work on one point cloud (N, D) or on a batch of point clouds (B, N, D).
"""


import math
import warnings
from .array_libs import all_true, concatenate, get_backend, ones, take_along_axis
from .grid import Grid

# ============================================
#                   Sorting API
# ============================================

def argsort(X, gridshape, verbose = 2, level=2, init="kdtree", n_iter=40, chunk_size=None, cycle=False):
    """Compute a multi-directional monotonic sorted ordering of point clouds.

    Parameters
    ----------
    X : ndarray of shape (N, D) or (B, N, D)
        Input point cloud, or batch of B point clouds sharing the same gridshape.
    gridshape : tuple of int
        Target shape of the sorting grid. The product of the dimensions must
        equal N and its length must equal D. E.g., for X of shape (42, 2),
        `shape` can be (6, 7); for (60, 3), `shape` can be (3, 4, 5).

        Note: Point clouds can be padded with +/- infinity placeholders to reach
        a valid grid size (see `gridpoints.pad`). NaNs can also be used, but will
        be placed randomly rather than pushed to grid boundaries.
    verbose : int, default 2
        0 = silent, 1 = log progress, 2 = 1 + warn if convergence failed
    level : {1, 2, 3}, default=2
        Maximum order of lattice directions considered. Higher values improve
        grid quality at the expense of computational speed. Note that `level=3`
        is only supported if D >= 3.
    init : {'kdtree', 'shuffle'} or None, default="kdtree"
        Initialization method for the permutation order. Try init = None
        if the point cloud is already nearly sorted.
    n_iter : int, default=40
        Maximum number of optimization iterations (for each point cloud).
    chunk_size : int, optional
        Maximum number of point clouds sorted simultaneously, to limit the memory
        usage. Default: the whole batch. About (K + 16) * 4 * chunk_size * N bytes
        are needed, where K is the number of lattice directions (9 for 3D points
        with level=2).
    cycle : bool, default=False
        If True, also shift the points along long cycles of cells, to decrease the
        transport cost between the points and the grid. About 2-5 times slower.

    Returns
    -------
    order : ndarray of shape (N,) or (B, N)
        Permutation indices such that `X[order].reshape(*shape, D)` forms a
        monotonically sorted grid (`X[b][order[b]]` for the batch).
    """
    batched = X.ndim == 3
    if not batched:
        X = X[None]
    B, N, D = X.shape
    assert len(gridshape) == D, (
        f"gridshape={gridshape} has {len(gridshape)} entries but the points are {D}D: "
        "gridshape needs exactly one specified shape per axis. "
        "For example, with 3D points, (32, 32) is invalid (z shape is missing), "
        "while (32, 32, 1) is valid (z size is 1)."
    )
    assert math.prod(gridshape) == N, (
        f"a grid with given gridshape ={gridshape} contains {math.prod(gridshape)} cells "
        f"but there are N={N} points. "
        "If there are fewer points than cells, pad the points with "
        "dummy points (e.g. NaN/inf, see gridpoints.pad). "
        "If there are more points than cells, use a bigger gridshape."
    )
    level = min(level, D)
    chunk_size = chunk_size or max(B, 1)

    chunks = [_argsort_chunk(X[i:i + chunk_size], gridshape, verbose, level, init, n_iter, cycle)
              for i in range(0, B, chunk_size)]
    order = concatenate([o for o, _ in chunks])
    n_failed = sum(int((~ok).sum()) for _, ok in chunks)

    if n_failed and verbose >= 2:
        warnings.warn(
            f"Algorithm failed to converge after {n_iter} iterations "
            f"({n_failed} point cloud{'s' if n_failed > 1 else ''}).\n "
            "Consider checking if the grid structure is already suitable \n"
            "for the given task, which is higly probable, or increase the \n"
            "`n_iter` parameter if strict convergence is required.\n"
            "(to shutup this warning, run the sort with verbose <= 1)",
            category=ConvergenceWarning,
            stacklevel=2
        )
    return order if batched else order[0]

def sort(X, gridshape, verbose = 2, level=2, init="kdtree", inplace=False, n_iter=40, chunk_size=None, cycle=False):
    """Sort point clouds `X` using the monotonic Lagrangian algorithm.

    Parameters
    ----------
    X : ndarray of shape (N, D) or (B, N, D)
        Input point cloud, or batch of point clouds.
    inplace : bool, default=False
        If True, modify the point cloud `X` in place.

    See `argsort` for the other parameters.

    Returns
    -------
    X_sorted : ndarray of the shape of X, or None
        The sorted point clouds such that `X_sorted.reshape(*shape, D)` forms a
        monotonically sorted grid. Returns `None` if `inplace=True`.
    """
    order = argsort(X, gridshape, verbose=verbose, level=level, init=init,
                    n_iter=n_iter, chunk_size=chunk_size, cycle=cycle)
    X_sorted = take_along_axis(X, order[..., None], X.ndim - 2)

    if inplace:
        X[...] = X_sorted
        return None

    return X_sorted

def invert_permutation(sigma):
    """
    invert permutation helper, sigma_inv[sigma] = identity
    (along the last axis, for a batch of permutations)
    """
    xp, _ = get_backend(sigma)
    return xp.argsort(sigma)

# ============================================
#                   Helpers
# ============================================

class ConvergenceWarning(UserWarning):
    """Warning for convergence issues."""
    pass


def _argsort_chunk(X, gridshape, verbose, level, init, n_iter, cycle):
    """argsort of a batch X (B, N, D). Returns the orders and which clouds converged."""
    grid = Grid.from_points(X, gridshape, level, init, verbose)
    if init == "kdtree" and level == 1 and not cycle:
        return grid.argsort(), ones((grid.B,), 'bool', X)

    if cycle:
        cost = grid.cost()
        #for _ in range(n_iter//3):
        for _ in range(1):
            previous = cost
            grid.shift_cycles()
            grid.sort(3)
            cost = grid.cost()
            if cost > 0.999 * previous:
                break

    converged = grid.sort(n_iter)
    while grid.level > 1 and not all_true(converged):
        grid.set_level(grid.level - 1)
        converged = grid.sort(n_iter)
    return grid.argsort(), converged
