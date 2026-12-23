"""Split a 2D or 3D point cloud into boxes holding roughly the same number of points."""
import itertools
import math

import numpy as np
import gridpoints
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve


def box_partition(X, gridshape, stride=4, n_iter=50, step=0.5, **kwargs):
    """Partition X (N, D), D = 2 or 3, into boxes of about stride^D points.

    Returns
      boxes_geom : (nboxes, 2^D, D) corner coordinates of each box (C-order)
      boxes_data : (nboxes, M) indices in X of the points of each box, -1 = padding
    """
    X = np.asarray(X, float)
    N, D = X.shape
    nb = np.maximum(-(-(np.array(gridshape) - 1) // stride), 1)   # boxes per axis
    gs, nc = tuple(nb * stride + 1), tuple(nb + 1)                # points, corners per axis
    nb = tuple(nb)
    size = int(np.prod(gs))

    # 1. Sort on a grid: one grid point every stride is a box corner.
    G = gridpoints.argsort(gridpoints.pad(X, size), gs, **{"verbose": 0, **kwargs}).reshape(gs)
    lab = np.empty(size, int)
    lab[G.ravel()] = np.ravel_multi_index(np.indices(gs).reshape(D, -1) // stride, nb, mode="clip")
    lab = lab[:N]

    P = np.pad(X, ((0, size - N), (0, 0)), constant_values=np.nan)[G]
    while np.isnan(P).any():
        P = np.where(np.isnan(P), _neighbor_mean(P), P)
    C = P[(slice(None, None, stride),) * D].reshape(-1, D)

    # 2. Topology: corners of each box, and its split into D! simplices.
    offsets = np.array(list(itertools.product((0, 1), repeat=D)))
    boxes = np.indices(nb).reshape(D, -1).T
    cid = np.ravel_multi_index(np.moveaxis(boxes[:, None] + offsets, -1, 0), nc)
    simplices = _simplices(D)

    # 3. Outer corners slide on the bounding box, dilated by half a box.
    ci = np.indices(nc).reshape(D, -1).T
    first, last = ci == 0, ci == np.array(nb)
    lo, hi = X.min(0), X.max(0)
    margin = np.where(hi > lo, hi - lo, 1) / nb / 2
    C = np.where(first, lo - margin, np.where(last, hi + margin, C))
    inner = np.flatnonzero(~(first | last).any(1))
    link = _link(cid[:, simplices].reshape(-1, D + 1), inner, len(C))

    # 4. Shrink the overfull boxes, smooth, reassign the points.
    for it in range(n_iter + 1):
        C = _tutte(C, inner, link)
        lab = _locate(X, C[cid][:, simplices], lab, nb)
        count = np.bincount(lab, minlength=len(cid))
        if it == n_iter:
            break
        V = C[cid]
        r = np.clip(count / count.mean() - 1, 0, 0.5)
        push = step * r[:, None, None] * (V.mean(1, keepdims=True) - V) / 2
        dC = np.zeros_like(C)
        np.add.at(dC, cid, push)
        C[inner] += dC[inner]

    order = np.argsort(lab, kind="stable")
    slot = np.arange(N) - np.repeat(np.cumsum(count) - count, count)
    boxes_data = np.full((len(cid), count.max()), -1)
    boxes_data[lab[order], slot] = order
    return C[cid], boxes_data


def plot_boxes(X, boxes_geom, boxes_data, ax=None, s=3, shrink=0.75, figsize=(8, 8),
               colors=("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3")):
    """Plot boxes and their points. In 3D, each box is shrunk toward its center."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    X = np.asarray(X)
    D = X.shape[1]
    if ax is None:
        ax = plt.figure(figsize=figsize).add_subplot(projection="3d" if D == 3 else None)

    index = np.unravel_index(np.arange(len(boxes_geom)), _boxes_shape(boxes_geom))
    c = np.array(colors)[np.dot([1, 2, 1][-D:], index) % len(colors)]
    box, slot = np.nonzero(boxes_data >= 0)
    P = X[boxes_data[box, slot]]

    if D == 2:
        Q = boxes_geom[:, [0, 1, 3, 2]]
        ax.add_collection(PolyCollection(Q, facecolors=c, alpha=0.18, edgecolors="none"))
        ax.add_collection(PolyCollection(Q, facecolors="none", edgecolors="0.25", lw=0.5))
        ax.scatter(*P.T, c=c[box], s=s, lw=0, zorder=2)
        ax.set_aspect("equal")
        ax.autoscale_view()
    else:
        faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
        center = boxes_geom.mean(1)
        V = center[:, None] + shrink * (boxes_geom - center[:, None])
        P = center[box] + shrink * (P - center[box])
        ax.add_collection3d(Poly3DCollection(V[:, faces].reshape(-1, 4, 3), facecolors=np.repeat(c, 6),
                                             alpha=0.08, edgecolors="0.3", linewidths=0.3))
        ax.scatter(*P.T, c=c[box], s=s, lw=0, depthshade=False)
        lo, hi = V.min((0, 1)), V.max((0, 1))
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect(hi - lo)
    ax.axis("off")
    return ax


def _simplices(D):
    """Split of a box into D! simplices along its main diagonal, consistent between neighbors."""
    return np.array([np.cumsum([0] + [1 << d for d in p]) for p in itertools.permutations(range(D))])


def _link(simplices, inner, n):
    """For each inner corner, the faces opposite to it in the simplices around it."""
    D = simplices.shape[1] - 1
    v = simplices.T.ravel()
    faces = np.concatenate([np.delete(simplices, k, 1) for k in range(D + 1)])
    keep = np.isin(v, inner)
    v, faces = v[keep], faces[keep]
    return faces[np.argsort(v, kind="stable")].reshape(len(inner), math.factorial(D + 1), D)


def _mean_value_weights(e):
    """Mean value weights of the origin w.r.t. faces e (..., D, D): Floater (2D), Ju et al. (3D)."""
    r = np.linalg.norm(e, axis=-1) + 1e-300
    u = e / r[..., None]
    if e.shape[-1] == 2:
        chord = np.linalg.norm(u[..., 0, :] - u[..., 1, :], axis=-1)
        angle = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
        return np.tan(angle / 2)[..., None] / r

    nxt, prv = [1, 2, 0], [2, 0, 1]
    chord = np.linalg.norm(u[..., nxt, :] - u[..., prv, :], axis=-1)
    th = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
    h = th.sum(-1, keepdims=True) / 2
    sin = np.sin(th)
    c = 2 * np.sin(h) * np.sin(h - th) / (sin[..., nxt] * sin[..., prv] + 1e-300) - 1
    c = np.clip(c, -1, 1)
    w = th - c[..., nxt] * th[..., prv] - c[..., prv] * th[..., nxt]
    w = w / (r * sin[..., nxt] * np.sqrt(1 - c[..., prv] ** 2) + 1e-300)
    return np.where(np.isfinite(w), w, 0)


def _tutte(C, inner, link):
    """Move each inner corner to a weighted mean of its neighbors, outer corners being fixed."""
    if len(inner) == 0:
        return C
    w = _mean_value_weights(C[link] - C[inner, None, None])
    rows = np.repeat(np.arange(len(inner)), link[0].size)
    W = csr_matrix((w.ravel(), (rows, link.ravel())), shape=(len(inner), len(C)))
    W = W.maximum(0)   # 3D weights can be negative
    W = W.multiply(1 / W.sum(1).reshape(-1, 1)).tocsr()

    outer = np.setdiff1d(np.arange(len(C)), inner)
    C = C.copy()
    C[inner] = spsolve((identity(len(inner)) - W[:, inner]).tocsc(), W[:, outer] @ C[outer])
    return C


def _locate(X, T, lab, nb, n_walk=20, tol=1e-9):
    """Box containing each point, found by walking from lab, with a global search as fallback.

    T (nboxes, D!, D + 1, D): simplices of each box."""
    E = np.swapaxes(T[:, :, 1:] - T[:, :, :1], -1, -2)
    flat = np.abs(np.linalg.det(E)) <= 1e-12 * np.abs(E).max((-1, -2)) ** len(nb)
    A = np.linalg.inv(np.where(flat[..., None, None], np.eye(len(nb)), E))

    def score(Q, b):
        """Smallest barycentric coordinate of Q in the best simplex of box b (>= 0: inside)."""
        lam = np.einsum("nsij,nsj->nsi", A[b], Q[:, None] - T[b, :, 0])
        lam = np.minimum(1 - lam.sum(-1), lam.min(-1))
        return np.where(flat[b], -np.inf, lam).max(-1)

    lab = lab.copy()
    todo = np.arange(len(X))
    for _ in range(n_walk):
        todo = todo[score(X[todo], lab[todo]) < -tol]
        if len(todo) == 0:
            return lab
        Q, start = X[todo], np.array(np.unravel_index(lab[todo], nb))
        best = np.full(len(todo), -np.inf)
        for offset in itertools.product((-1, 0, 1), repeat=len(nb)):
            b = np.ravel_multi_index(start + np.array(offset)[:, None], nb, mode="clip")
            sc = score(Q, b)
            better = sc > best
            best[better], lab[todo[better]] = sc[better], b[better]

    for q in todo[score(X[todo], lab[todo]) < -tol]:
        lab[q] = score(X[q][None], np.arange(len(T))).argmax()
    return lab


def _neighbor_mean(P):
    """Mean of the non-nan axis neighbors of each point of a grid P (n0, ..., D)."""
    D = P.ndim - 1
    Q = np.pad(P, [(1, 1)] * D + [(0, 0)], constant_values=np.nan)
    core = (slice(1, -1),) * D
    nbr = np.stack([np.roll(Q, s, d)[core] for d in range(D) for s in (-1, 1)])
    ok = (~np.isnan(nbr)).sum(0)
    return np.where(ok > 0, np.nansum(nbr, 0) / np.maximum(ok, 1), np.nan)


def _boxes_shape(boxes_geom):
    """Number of boxes per axis, recovered from the corners shared by neighbor boxes."""
    n, _, D = boxes_geom.shape
    shape, step = [], 1
    for corner in (1 << d for d in range(D - 1)):
        b = np.arange(0, n - step, step)
        cut = (boxes_geom[b + step, 0] != boxes_geom[b, corner]).any(-1)
        shape.insert(0, int(np.argmax(cut)) + 1 if cut.any() else n // step)
        step *= shape[0]
    return (n // step, *shape)
