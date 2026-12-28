"""
Helpers:
anything related to kdtree

The kdtree is built for a batch of point clouds at once. Its structure only
depends on the grid shape: a node is a box of cells, given by its first cell
(`origin`), shared by all the clouds. Only the points have a batch axis:
    points : (B, nodes, n)   points of each node, for each cloud
    origin : (nodes,)        first grid cell of each node
"""

import math
from .array_libs import (
    transpose,
    arange,
    empty,
    argsort,
    argpartition,
    astype,
    partition,
    take_flat,
    take_along_axis,
    concatenate,
)


def kdtree_order_dyadic(X, int_dtype='int32'):
    """
    Sorting version for the (easy) dyadic case, were X has a power of 2**D shape.
    Mainly for pedagogical reason. It will help to understand what the general
    version do, when the number of points is not necesarily a power of two and
    we have to deal with potential median hyperplan.

    Parameters
    ----------
    X    : array-like, shape (B, N, D). Batch of point clouds

    Returns
    -------
    order : array, shape (B, N), based on the kdtree cuts, such that
        Xgrid = X[b][order[b]].reshape(*gridshape, D) is monotonic along each axis:
        Xgrid[i+1, j, k][0] >= Xgrid[i, j, k][0]
        Xgrid[i, j+1, k][1] >= Xgrid[i, j, k][1]

    """
    B, N, D = X.shape
    M = int(N**(1/D) + 0.1)
    K = int(math.log2(M))

    idx = empty((B, N), int_dtype, X)
    idx[:] = arange(N, int_dtype, X)

    for step in range(K * D):
        axis = step % D
        size = idx.shape[-1]
        mid = size // 2
        X_curr = take_along_axis(X[:, :, axis], idx.reshape(B, -1), 1).reshape(idx.shape)
        p = argpartition(X_curr, mid)
        idx = take_along_axis(idx, p, -1)
        idx = idx.reshape(*idx.shape[:-1], 2, mid)

    idx = idx.reshape(B, *[2] * (K * D))
    transpose_axes = [0] + [1 + d + k * D for d in range(D) for k in range(K)]
    idx = transpose(idx, transpose_axes)

    return idx.reshape(B, N)



def kdtree_order(X, gridshape, int_dtype='int32'):
    """
    Parameters
    ----------
    X         : array-like, shape (B, N, D). Batch of point clouds
    gridshape : sequence of int, length D, product == N

    Returns
    -------
    order : array, shape (B, N), based on the kdtree cuts, such that
        Xgrid = X[b][order[b]].reshape(*gridshape, D) is monotonic along each axis:
        Xgrid[i+1, j, k][0] >= Xgrid[i, j, k][0]
        Xgrid[i, j+1, k][1] >= Xgrid[i, j, k][1]

    Note:
    -----
    It is the natural generalisation of the kdtree_order_dyadic version.
    What make the general case more complex is simply to deal with
    the median hyperplan when cuting a non even shape of the grid hyperrectangle.
    """
    B, N, D = X.shape
    shape = tuple(int(s) for s in gridshape)
    assert math.prod(shape) == N
    assert len(shape) == D

    def next_axis(sh, start):
        for off in range(D):
            a = (start + off) % D
            if sh[a] > 1:
                return a
        return None

    # A point is a single integer: its rank along an axis (high bits) and its index
    # (low 32 bits). The index moves with the rank, so a cut is a plain partition.
    first_point = arange(B, 'int64', X)[:, None] * N
    index = arange(B * N, 'int64', X).reshape(B, N)
    keys = []
    for a in range(D):
        key = empty((B * N,), 'int64', X)
        key[(argsort(X[:, :, a]) + first_point).reshape(-1)] = index.reshape(-1) << 32
        keys.append(key + index.reshape(-1))
    low_bits = 2**32 - 1

    output = empty((B, N), int_dtype, X)
    worklist = {}

    def push(points, origin, child_shape, axis):
        if axis is None:    # a single cell
            output[:, origin] = astype((points[:, :, 0] & low_bits) - first_point, int_dtype)
        else:
            points_list, origin_list = worklist.setdefault((child_shape, axis), ([], []))
            points_list.append(points)
            origin_list.append(origin)

    push(index[:, None, :], arange(1, 'int64', X), shape, next_axis(shape, 0))

    while worklist:
        cur_shape, axis = key = next(iter(worklist))
        points_list, origin_list = worklist.pop(key)
        points, origin = concatenate(points_list, 1), concatenate(origin_list, 0)

        size = cur_shape[axis]
        half, odd = size // 2, size % 2
        slab = points.shape[-1] // size        # number of cells of a hyperplane
        stride = math.prod(shape[axis + 1:])
        left, right = half * slab, (half + odd) * slab

        # left and right halves, separated by the median hyperplane if the size is odd
        points = partition(take_flat(keys[axis], points & low_bits), sorted({left, right}))
        child = lambda n: cur_shape[:axis] + (n,) + cur_shape[axis + 1:]
        after = (axis + 1) % D
        push(concatenate([points[:, :, :left], points[:, :, right:]], 1),
             concatenate([origin, origin + (half + odd) * stride], 0),
             child(half), next_axis(child(half), after))
        if odd:
            push(points[:, :, left:right], origin + half * stride,
                 child(1), next_axis(child(1), after))

    return output
