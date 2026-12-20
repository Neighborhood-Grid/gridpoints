import numpy as np
import gridpoints
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

RING = np.array([(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)])
TRI = np.array([[0, 1, 3], [0, 2, 3]])


def box_partition(X, gridshape, stride=4, n_iter=50, step=0.5, **kwargs):
    """Partition X (N, 2) into boxes of about `stride` x `stride` points.

    Returns
      boxes_geom : (nboxes, 4, 2) corner coordinates of each box (C-order)
      boxes_data : (nboxes, M) indices in X of the points of each box, -1 = padding
    """
    N = len(X)
    gs = -(-(np.array(gridshape) - 1) // stride) * stride + 1
    nb = tuple((gs - 1) // stride)
    nc = (nb[0] + 1, nb[1] + 1)
    G = gridpoints.argsort(gridpoints.pad(X, int(np.prod(gs))), tuple(gs), **kwargs).reshape(tuple(gs))

    lab = np.empty(G.size, int)
    i, j = np.indices(gs).reshape(2, -1) // stride
    lab[G.ravel()] = np.ravel_multi_index((np.minimum(i, nb[0] - 1), np.minimum(j, nb[1] - 1)), nb)
    lab = lab[:N]

    P = np.pad(X, ((0, G.size - N), (0, 0)), constant_values=np.nan)[G]
    while np.isnan(P).any():
        P = np.where(np.isnan(P), _neighbor_mean(P), P)
    C = P[::stride, ::stride].reshape(-1, 2)

    bi, bj = np.indices(nb).reshape(2, -1)
    cid = np.stack([np.ravel_multi_index((bi + a, bj + b), nc) for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]], 1)
    ci, cj = np.indices(nc).reshape(2, -1)
    bd = (ci == 0) | (cj == 0) | (ci == nc[0] - 1) | (cj == nc[1] - 1)
    inner = np.flatnonzero(~bd)
    nbr = np.ravel_multi_index((ci[inner, None] + RING[:, 0], cj[inner, None] + RING[:, 1]), nc)

    C = _boundary(X, C, nc)
    for it in range(n_iter + 1):
        C = _tutte(C, inner, nbr)
        lab = _locate(X, C[cid], lab, nb)
        if it == n_iter:
            break
        count = np.bincount(lab, minlength=len(cid))
        V = C[cid]
        r = np.clip(count / count.mean() - 1, 0, 0.5)
        push = step * r[:, None, None] * (V.mean(1, keepdims=True) - V) / 2
        dC = np.zeros_like(C)
        np.add.at(dC, cid.ravel(), push.reshape(-1, 2))
        C[inner] += dC[inner]

    count = np.bincount(lab, minlength=len(cid))
    o = np.argsort(lab, kind="stable")
    slot = np.arange(N) - np.repeat(np.cumsum(count) - count, count)
    boxes_data = np.full((len(cid), count.max()), -1)
    boxes_data[lab[o], slot] = o
    return C[cid], boxes_data


def plot_boxes(X, boxes_geom, boxes_data, ax=None, s=3, figsize=(8, 8),
               colors=("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3")):
    """Plot boxes as colored tiles, with the points of each box in its color."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    nbox = len(boxes_geom)
    ncol = np.argmax((boxes_geom[1:, 0] != boxes_geom[:-1, 1]).any(-1)) + 1
    i, j = np.divmod(np.arange(nbox), ncol)
    c = np.array(colors)[(j + 3 * i) % len(colors)]

    Q = boxes_geom[:, [0, 1, 3, 2]]
    ax.add_collection(PolyCollection(Q, facecolors=c, alpha=0.18, edgecolors="none"))
    ax.add_collection(PolyCollection(Q, facecolors="none", edgecolors="0.25", lw=0.5))

    box = np.repeat(np.arange(nbox), boxes_data.shape[1])
    idx = boxes_data.ravel()
    ax.scatter(*X[idx[idx >= 0]].T, c=c[box[idx >= 0]], s=s, lw=0, zorder=2)

    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    return ax


def _boundary(X, C, nc):
    """Place boundary corners on the convex hull of X, dilated by half a cell."""
    C = C.copy()
    p, q = nc[0] - 1, nc[1] - 1
    ring = ([(0, j) for j in range(q)] + [(i, q) for i in range(p)]
            + [(p, j) for j in range(q, 0, -1)] + [(i, 0) for i in range(p, 0, -1)])
    k = np.ravel_multi_index(np.array(ring).T, nc)

    V = X[ConvexHull(X).vertices]
    delta = np.linalg.norm(V - np.roll(V, 1, 0), axis=1).sum() / (2 * len(k))
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    V = (V[:, None] + delta * np.c_[np.cos(a), np.sin(a)]).reshape(-1, 2)
    V = V[ConvexHull(V).vertices][::-1]

    corner = np.cumsum([0, q, p, q])
    near = np.linalg.norm(V[:, None] - C[k[corner]], axis=-1).argmin(0)
    V = np.roll(V, -near[0], 0)
    V = np.r_[V, V[:1]]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(V, axis=0), axis=1))]
    ua = np.r_[t[(near - near[0]) % (len(V) - 1)], t[-1]]
    if np.any(np.diff(ua) <= 0):
        ua = np.r_[corner, len(k)] * t[-1] / len(k)
    u = np.concatenate([np.linspace(ua[a], ua[a + 1], n, endpoint=False) for a, n in enumerate([q, p, q, p])])
    C[k] = np.c_[np.interp(u, t, V[:, 0]), np.interp(u, t, V[:, 1])]
    return C


def _tutte(C, inner, nbr):
    """Tutte embedding with mean value weights computed from C (Floater)."""
    e = C[nbr] - C[inner, None]
    r = np.linalg.norm(e, axis=-1) + 1e-300
    e2 = np.roll(e, -1, 1)
    a = np.arctan2(np.abs(e[..., 0] * e2[..., 1] - e[..., 1] * e2[..., 0]), (e * e2).sum(-1))
    th = np.tan(a / 2)
    w = (th + np.roll(th, 1, 1)) / r
    w /= w.sum(1, keepdims=True)

    n = len(C)
    W = csr_matrix((w.ravel(), (np.repeat(inner, nbr.shape[1]), nbr.ravel())), shape=(n, n))
    fixed = np.ones(n, bool)
    fixed[inner] = False
    A = (identity(n, format="csr") - W)[inner][:, inner]
    rhs = W[inner][:, fixed] @ C[fixed]
    C = C.copy()
    C[inner] = spsolve(A.tocsc(), rhs)
    return C


def _locate(X, V, lab, nb, n_walk=20, tol=1e-9):
    """Box containing each point, found by walking from lab, with a global search as fallback."""
    T = V[:, TRI]
    E = np.swapaxes(T[:, :, 1:] - T[:, :, :1], -1, -2)
    A = np.linalg.pinv(E)

    def score(Q, b):
        lam = np.einsum("nsij,nsj->nsi", A[b], Q[:, None] - T[b, :, 0])
        return np.minimum(1 - lam.sum(-1), lam.min(-1)).max(-1)

    offsets = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    lab = lab.copy()
    todo = np.arange(len(X))
    for _ in range(n_walk):
        todo = todo[score(X[todo], lab[todo]) < -tol]
        if len(todo) == 0:
            return lab
        i, j = np.unravel_index(lab[todo], nb)
        cand = np.ravel_multi_index((i[:, None] + offsets[:, 0], j[:, None] + offsets[:, 1]), nb, mode="clip")
        sc = score(np.repeat(X[todo], len(offsets), 0), cand.ravel()).reshape(cand.shape)
        lab[todo] = cand[np.arange(len(todo)), sc.argmax(1)]

    for q in todo[score(X[todo], lab[todo]) < -tol]:
        lab[q] = score(np.repeat(X[q][None], len(V), 0), np.arange(len(V))).argmax()
    return lab


def _neighbor_mean(P):
    """Mean of the non-nan axis neighbors of each point of a grid P (n0, n1, 2)."""
    Q = np.pad(P, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    nbr = np.stack([Q[:-2, 1:-1], Q[2:, 1:-1], Q[1:-1, :-2], Q[1:-1, 2:]])
    ok = (~np.isnan(nbr)).sum(0)
    return np.where(ok > 0, np.nansum(nbr, 0) / np.maximum(ok, 1), np.nan)
