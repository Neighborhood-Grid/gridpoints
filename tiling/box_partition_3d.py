import itertools
import numpy as np
import gridpoints
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull

# corners of a box in C-order: k = 4a + 2b + c, (a, b, c) in {0,1}^3
# Freudenthal split: 6 tets along the diagonal 0 -> 7 (consistent between neighbor boxes)
TET = np.array([[0, 1 << (2 - p[0]), (1 << (2 - p[0])) | (1 << (2 - p[1])), 7]
                for p in itertools.permutations(range(3))])
_odd = np.array([1, 2, 5])  # odd permutations: swap two vertices -> all tets positively oriented
TET[_odd, 1], TET[_odd, 2] = TET[_odd, 2].copy(), TET[_odd, 1].copy()
# Freudenthal neighbors of a vertex (14)
RING = np.array([s * np.array(o) for o in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0),
                                            (1, 0, 1), (0, 1, 1), (1, 1, 1)] for s in (1, -1)])


def box_partition(X, gridshape, stride=4, n_iter=50, step=0.5, weights="mvc", boundary="hull", **kwargs):
    """3D port of box_partition. Returns (boxes_geom (nb, 8, 3), boxes_data, stats)."""
    N = len(X)
    gs = -(-(np.array(gridshape) - 1) // stride) * stride + 1
    nb = tuple((gs - 1) // stride)
    nc = tuple(n + 1 for n in nb)
    G = gridpoints.argsort(gridpoints.pad(X, int(np.prod(gs))), tuple(gs), verbose=0, **kwargs).reshape(tuple(gs))

    lab = np.empty(G.size, int)
    idx = np.indices(gs).reshape(3, -1) // stride
    lab[G.ravel()] = np.ravel_multi_index(tuple(np.minimum(idx[d], nb[d] - 1) for d in range(3)), nb)
    lab = lab[:N]
    lab0 = lab.copy()

    P = np.pad(X, ((0, G.size - N), (0, 0)), constant_values=np.nan)[G]
    while np.isnan(P).any():
        P = np.where(np.isnan(P), _neighbor_mean(P), P)
    C = P[::stride, ::stride, ::stride].reshape(-1, 3)

    bi = np.indices(nb).reshape(3, -1)
    cid = np.stack([np.ravel_multi_index((bi[0] + a, bi[1] + b, bi[2] + c), nc)
                    for a, b, c in itertools.product((0, 1), repeat=3)], 1)
    ci = np.indices(nc).reshape(3, -1)
    bd = np.zeros(len(C), bool)
    for d in range(3):
        bd |= (ci[d] == 0) | (ci[d] == nc[d] - 1)
    inner = np.flatnonzero(~bd)
    nbr = np.ravel_multi_index(tuple(ci[d][inner, None] + RING[:, d] for d in range(3)), nc)
    link = _link(cid, inner, len(C))

    if boundary == "hull":
        C = _boundary(X, C, bd, len(cid))
    else:  # bbox: snap boundary corners on the faces of the dilated bounding box
        lo, hi = X.min(0), X.max(0)
        pad = 0.5 * (np.prod(hi - lo) / len(cid)) ** (1 / 3)
        lo, hi = lo - pad, hi + pad
        C = np.clip(C, lo, hi)
        for d in range(3):
            C[ci[d] == 0, d] = lo[d]
            C[ci[d] == nc[d] - 1, d] = hi[d]
    stats = dict(inverted=[], backtracks=0)
    for it in range(n_iter + 1):
        C = _tutte(C, inner, nbr, link, weights)
        stats["inverted"].append(int((_tet_vol(C[cid]) <= 0).any(1).sum()))
        lab = _locate(X, C[cid], lab, nb)
        if it == n_iter:
            break
        count = np.bincount(lab, minlength=len(cid))
        V = C[cid]
        r = np.clip(count / count.mean() - 1, 0, 0.5)
        push = step * r[:, None, None] * (V.mean(1, keepdims=True) - V) / 2
        dC = np.zeros_like(C)
        np.add.at(dC, cid.ravel(), push.reshape(-1, 3))
        C[inner] += dC[inner]

    count = np.bincount(lab, minlength=len(cid))
    o = np.argsort(lab, kind="stable")
    slot = np.arange(N) - np.repeat(np.cumsum(count) - count, count)
    boxes_data = np.full((len(cid), count.max()), -1)
    boxes_data[lab[o], slot] = o
    stats["count0"] = np.bincount(lab0, minlength=len(cid))
    stats["count"] = count
    stats["outside"] = int((_score(X, C[cid], lab) < -1e-9).sum())
    return C[cid], boxes_data, stats


def _tet_vol(V):
    """Signed volumes (nb, 6) of the Freudenthal tets of boxes V (nb, 8, 3)."""
    T = V[:, TET]
    return np.linalg.det(T[:, :, 1:] - T[:, :, :1]) / 6


def _link(cid, inner, n):
    """For each inner vertex, its 24 link triangles (faces of its tets opposite to it)."""
    tets = cid[:, TET].reshape(-1, 4)
    v = tets.ravel()
    opp = np.stack([np.delete(tets, k, 1) for k in range(4)], 1).reshape(-1, 3)
    pos = np.full(n, -1)
    pos[inner] = np.arange(len(inner))
    keep = pos[v] >= 0
    v, opp = v[keep], opp[keep]
    o = np.argsort(v, kind="stable")
    return opp[o].reshape(len(inner), -1, 3)


def _mvc(x, L, C):
    """3D mean value weights (Ju et al. 2005) of x (m, 3) w.r.t. its link triangles L (m, t, 3).
    Orientation-free (sign of det forced to +), like the abs() of the 2D version."""
    p = C[L] - x[:, None, None]
    d = np.linalg.norm(p, axis=-1) + 1e-300
    u = p / d[..., None]
    l = np.linalg.norm(np.roll(u, -1, 2) - np.roll(u, 1, 2), axis=-1)
    th = 2 * np.arcsin(np.clip(l / 2, 0, 1))
    h = th.sum(-1, keepdims=True) / 2
    s1, s2 = np.sin(np.roll(th, -1, 2)), np.sin(np.roll(th, 1, 2))
    c = np.clip(2 * np.sin(h) * np.sin(h - th) / (s1 * s2 + 1e-300) - 1, -1, 1)
    s = np.sqrt(1 - c ** 2)
    w = (th - np.roll(c, -1, 2) * np.roll(th, 1, 2) - np.roll(c, 1, 2) * np.roll(th, -1, 2)) \
        / (d * s1 * np.roll(s, 1, 2) + 1e-300)
    w = np.where(np.isfinite(w), w, 0)
    rows = np.repeat(np.arange(len(x)), L.shape[1] * 3)
    return csr_matrix((w.ravel(), (rows, L.ravel())), shape=(len(x), len(C)))  # duplicates summed


def _tutte(C, inner, nbr, link, weights):
    n = len(C)
    if weights == "uniform":
        w = np.full(nbr.shape, 1.0 / nbr.shape[1])
    else:
        Wd = _mvc(C[inner], link, C)
        w = np.asarray(Wd[np.repeat(np.arange(len(inner)), nbr.shape[1]), nbr.ravel()]).reshape(nbr.shape)
        w = np.maximum(w, 0)  # negative 3D MVC weights clipped
        w /= w.sum(1, keepdims=True)
    W = csr_matrix((w.ravel(), (np.repeat(inner, nbr.shape[1]), nbr.ravel())), shape=(n, n))
    fixed = np.ones(n, bool)
    fixed[inner] = False
    A = (identity(n, format="csr") - W)[inner][:, inner]
    rhs = W[inner][:, fixed] @ C[fixed]
    C = C.copy()
    C[inner] = spsolve(A.tocsc(), rhs)
    return C


def _boundary(X, C, bd, nbox):
    """Project boundary corners radially (from the centroid) onto the convex hull of X,
    dilated by half a cell."""
    C = C.copy()
    H = ConvexHull(X)
    delta = 0.5 * (H.volume / nbox) ** (1 / 3)
    n, off = H.equations[:, :3], H.equations[:, 3] - delta
    c0 = X.mean(0)
    u = C[bd] - c0
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    nu = u @ n.T
    t = np.where(nu > 0, -(c0 @ n.T + off) / np.where(nu > 0, nu, 1), np.inf).min(1)
    C[bd] = c0 + t[:, None] * u
    return C


def _score(Q, V, b):
    """min barycentric coordinate of Q in the best tet of box b (>= 0 means inside)."""
    T = V[b][:, TET]
    E = np.swapaxes(T[:, :, 1:] - T[:, :, :1], -1, -2)
    lam = np.einsum("nsij,nsj->nsi", np.linalg.pinv(E), Q[:, None] - T[:, :, 0])
    return np.minimum(1 - lam.sum(-1), lam.min(-1)).max(-1)


def _locate(X, V, lab, nb, n_walk=20, tol=1e-9):
    offsets = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    lab = lab.copy()
    todo = np.arange(len(X))
    for _ in range(n_walk):
        todo = todo[_score(X[todo], V, lab[todo]) < -tol]
        if len(todo) == 0:
            return lab
        i = np.unravel_index(lab[todo], nb)
        cand = np.ravel_multi_index(tuple(i[d][:, None] + offsets[:, d] for d in range(3)), nb, mode="clip")
        sc = _score(np.repeat(X[todo], len(offsets), 0), V, cand.ravel()).reshape(cand.shape)
        lab[todo] = cand[np.arange(len(todo)), sc.argmax(1)]
    for q in todo[_score(X[todo], V, lab[todo]) < -tol]:
        lab[q] = _score(np.repeat(X[q][None], len(V), 0), V, np.arange(len(V))).argmax()
    return lab


def _neighbor_mean(P):
    Q = np.pad(P, ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    c = (slice(1, -1),) * 3
    nbr = []
    for d in range(3):
        for s in (slice(None, -2), slice(2, None)):
            sl = list(c); sl[d] = s
            nbr.append(Q[tuple(sl)])
    nbr = np.stack(nbr)
    ok = (~np.isnan(nbr)).sum(0)
    return np.where(ok > 0, np.nansum(nbr, 0) / np.maximum(ok, 1), np.nan)


FACES = np.array([[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]])


def plot_boxes(X, boxes_geom, boxes_data, ax=None, layer=None, shrink=0.75, s=2, figsize=(8, 8),
               colors=("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3")):
    """Exploded 3D view: each box and its points are shrunk toward the box center.
    layer=i only shows the boxes of the i-th layer along the first axis (a cut)."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if ax is None:
        ax = plt.figure(figsize=figsize).add_subplot(projection="3d")

    nbox = len(boxes_geom)
    n2 = np.argmax((boxes_geom[1:, 0] != boxes_geom[:-1, 1]).any(-1)) + 1
    b = np.arange(0, nbox - n2, n2)
    bad = (boxes_geom[b + n2, 0] != boxes_geom[b, 2]).any(-1)
    n1 = np.argmax(bad) + 1 if bad.any() else nbox // n2
    i, j, k = np.unravel_index(np.arange(nbox), (nbox // (n1 * n2), n1, n2))
    c = np.array(colors)[(k + 2 * j + 4 * i) % len(colors)]

    keep = np.arange(nbox) if layer is None else np.flatnonzero(i == layer)
    ctr = boxes_geom.mean(1, keepdims=True)
    V = ctr + shrink * (boxes_geom - ctr)
    for q in keep:
        ax.add_collection3d(Poly3DCollection(V[q][FACES], facecolors=c[q], alpha=0.08,
                                             edgecolors="0.3", linewidths=0.3))
        idx = boxes_data[q][boxes_data[q] >= 0]
        P = ctr[q, 0] + shrink * (X[idx] - ctr[q, 0])
        ax.scatter(*P.T, c=c[q], s=s, lw=0, depthshade=False)

    lo, hi = V[keep].reshape(-1, 3).min(0), V[keep].reshape(-1, 3).max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_axis_off()
    return ax
