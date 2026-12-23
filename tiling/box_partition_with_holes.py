"""2D box partition following the shape of the point cloud: free outline, holes, separate clusters.

The voids are filled with ghost points, so that box_partition sees a full rectangle. Each box then
picks a side: real boxes take all the points, void boxes are dropped.
"""
import numpy as np
from scipy.spatial import cKDTree

from box_partition import box_partition, _link, _locate, _score, _simplices, _tutte


def box_partition_boundaries(X, stride=4, n_iter=50, step=0.5, void=1.25, grade=0.1, **kwargs):
    """Partition X (N, 2) into boxes of about stride^2 points, leaving the voids uncovered.

    void : a place is empty if further from X than void * (distance to the 8th neighbor).
    grade : how fast the ghosts get sparser away from X. Smaller: cleaner voids, but slower.

    Returns
      boxes_geom : (nboxes, 4, 2) corner coordinates of each box
      boxes_data : (nboxes, M) indices in X of the points of each box, -1 = padding
      boxes_index : (nboxes, 2) position (i, j) of each box: neighbors are at (i +- 1, j +- 1)
    """
    X = np.asarray(X, float)
    N = len(X)
    if np.ptp(X, axis=0).min() == 0:
        raise ValueError("points are aligned along an axis")

    # 1. Partition the points and the ghosts.
    Y = np.concatenate([X, _ghosts(X, void, grade)])
    extent = np.ptp(X, axis=0)
    n0 = max(int(round(np.sqrt(len(Y) * extent[0] / extent[1]) / stride)), 1)
    n1 = -(-len(Y) // (n0 * stride ** 2))
    nb, nc = (n0, n1), (n0 + 1, n1 + 1)
    geom, data = box_partition(Y, (n0 * stride + 1, n1 * stride + 1), stride, n_iter, step, **kwargs)

    index = np.indices(nb).reshape(2, -1).T
    offsets = np.array([(0, 0), (0, 1), (1, 0), (1, 1)])
    cid = np.ravel_multi_index(np.moveaxis(index[:, None] + offsets, -1, 0), nc)
    C = np.empty((nc[0] * nc[1], 2))
    C[cid] = geom
    box, slot = np.nonzero(data >= 0)
    lab = np.empty(len(Y), int)
    lab[data[box, slot]] = box
    lab = lab[:N]

    # 2. Each box picks a side; the real boxes then share the points of the void ones.
    count = np.bincount(lab, minlength=len(cid))
    real = count >= stride ** 2 / 2
    simplices = _simplices(2)
    ci = np.indices(nc).reshape(2, -1).T
    inner = np.flatnonzero(((ci > 0) & (ci < nb)).all(1))
    link = _link(cid[:, simplices].reshape(-1, 3), inner, len(C))
    for it in range(n_iter):
        if it % 5 == 0 and it < n_iter / 2:
            real &= ~_crossed(X, lab, len(cid), void)
        r = np.where(real, np.clip(count / (N / max(real.sum(), 1)) - 1, 0, 0.5), np.clip(count, 0, 1))
        V = C[cid]
        dC = np.zeros_like(C)
        np.add.at(dC, cid, step * r[:, None, None] * (V.mean(1, keepdims=True) - V) / 2)
        C[inner] += dC[inner]
        C = _tutte(C, inner, link)
        lab = _locate(X, C[cid][:, simplices], lab, nb)
        count = np.bincount(lab, minlength=len(cid))
    real = count > 0

    # 3. Tighten the borders around the points.
    for _ in range(3):
        C = _fit_borders(X, C, cid, simplices, lab, real.reshape(nb))
    for k in range(6):
        C = _relax_borders(X, C, cid, simplices, lab, real.reshape(nb), reflex=k % 2 == 1)
    C = _fit_borders(X, C, cid, simplices, lab, real.reshape(nb), tips=True)

    order = np.argsort(lab, kind="stable")
    slot = np.arange(N) - np.repeat(np.cumsum(count) - count, count)
    boxes_data = np.full((len(cid), count.max()), -1)
    boxes_data[lab[order], slot] = order
    return C[cid][real], boxes_data[real], index[real]


def plot_boxes(X, boxes_geom, boxes_data, boxes_index, ax=None, s=3, figsize=(8, 8),
               colors=("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3")):
    """Plot boxes as colored tiles, with the points of each box in its color."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    X = np.asarray(X)
    if ax is None:
        ax = plt.figure(figsize=figsize).add_subplot()
    c = np.array(colors)[boxes_index @ [3, 1] % len(colors)]
    Q = boxes_geom[:, [0, 1, 3, 2]]
    ax.add_collection(PolyCollection(Q, facecolors=c, alpha=0.18, edgecolors="none"))
    ax.add_collection(PolyCollection(Q, facecolors="none", edgecolors="0.25", lw=0.5))
    box, slot = np.nonzero(boxes_data >= 0)
    ax.scatter(*X[boxes_data[box, slot]].T, c=c[box], s=s, lw=0, zorder=2)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    return ax


def _neighborhoods(X):
    """KD-tree of the distinct points, and distance from each one to its 8th neighbor."""
    X = np.unique(X, axis=0)
    tree = cKDTree(X)
    return tree, tree.query(X, min(9, len(X)))[0][:, -1]


def _crossed(X, lab, n, void):
    """Boxes crossed by a void: an empty place lies between two of their farthest points."""
    tree, r = _neighborhoods(X)

    def farthest(P):
        """Point of each box farthest from P."""
        o = np.lexsort((np.linalg.norm(X - P[lab], axis=1), lab))
        out = np.zeros(n, int)
        out[lab[o]] = o
        return out
    count = np.maximum(np.bincount(lab, minlength=n), 1)
    mean = np.stack([np.bincount(lab, x, n) for x in X.T], 1) / count[:, None]
    a = farthest(mean)
    b = farthest(X[a])
    s = np.linspace(0, 1, 16)[:, None, None]
    d, near = tree.query((1 - s) * X[a] + s * X[b])
    return (d > void * r[near]).any(0)


def _ghosts(X, void, grade, seed=0):
    """Points filling the voids of the bounding box, sparser and sparser away from X."""
    rng = np.random.default_rng(seed)
    tree, r = _neighborhoods(X)
    spacing = r * np.sqrt(np.pi / 8)

    lo, extent = X.min(0), np.ptp(X, axis=0)
    size = extent.min()
    n = np.ceil(extent / size).astype(int)
    cells = lo + (np.indices(n).reshape(2, -1).T + 0.5) * extent / n
    size = extent / n
    out = []
    while len(cells):                        # quadtree: split the cells larger than the spacing
        d, near = tree.query(cells)
        h = spacing[near] + grade * d
        split = (size.max() > h) & (d + size.max() > void * r[near])
        leaf = ~split
        keep = leaf & (rng.random(len(cells)) < size.prod() / h ** 2)
        P = cells[keep] + (rng.random((keep.sum(), 2)) - 0.5) * size
        d, near = tree.query(P)
        out.append(P[d > void * r[near]])
        size = size / 2
        cells = (cells[split][:, None] + size * (np.indices((2, 2)).reshape(2, -1).T - 0.5)).reshape(-1, 2)
    return np.concatenate(out)


def _fit_borders(X, C, cid, simplices, lab, real, tips=False, n_iter=15, t_min=0.02, tol=1e-9):
    """Slide the border corners of the real boxes inward, as long as each box keeps its points.

    tips : only move the corners belonging to a single box."""
    def det(T):
        return np.linalg.det(T[:, :, 1:] - T[:, :, :1])

    # around each corner: is the box in direction (-, -), (-, +), (+, -), (+, +) real?
    R = np.pad(real, 1)
    R = np.stack([R[:-1, :-1], R[:-1, 1:], R[1:, :-1], R[1:, 1:]], -1).reshape(-1, 4)
    direction = np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    n = R.sum(1)
    move = np.sign(R @ direction)            # toward the real boxes
    k = np.arange(len(C))
    goal = C[k + move @ [real.shape[1] + 1, 1]]
    k3 = n == 3
    row = move @ [[real.shape[1] + 1, 0], [0, 1]]
    goal[k3] = (C[k + row[:, 0]] + C[k + row[:, 1]])[k3] / 2

    sign = np.sign(det(C[cid][:, simplices]))
    t, rate = np.ones(len(C)), np.where((n == 1) if tips else (n > 0) & (n < 4), 0.5, 1.0)
    for _ in range(n_iter):
        new = np.maximum(t * rate, t_min)
        while True:   # undo the moves that break a box
            T = (goal + new[:, None] * (C - goal))[cid][:, simplices]
            bad = (det(T) * sign <= 0).any(1)
            bad[lab[_score(T)(X, lab) < -tol]] = True
            undo = np.isin(k, cid[bad]) & (new < t)
            if not undo.any():
                break
            new[undo], rate[undo] = t[undo], np.sqrt(rate[undo])
        t = new
    return goal + t[:, None] * (C - goal)


def _relax_borders(X, C, cid, simplices, lab, real, reflex, n_iter=150, tension=0.2, pull=0.02, margin=0.03, tol=1e-9):
    """Even out the borders: corners are pulled inward and toward their neighbors along the border,
    while the points push back the border edges. Unlike _fit_borders, corners can also move out.

    reflex : also move the corners between 3 boxes."""
    nc = (real.shape[0] + 1, real.shape[1] + 1)
    grid = np.arange(real.size).reshape(real.shape)
    R = np.pad(real, 1)

    # border edges (u, v), with the box they belong to
    u, v, box = [], [], []
    for (di, dj), (a, b) in {(-1, 0): (0, 1), (1, 0): (3, 2), (0, -1): (2, 0), (0, 1): (1, 3)}.items():
        k = grid[real & ~R[1 + di:R.shape[0] - 1 + di, 1 + dj:R.shape[1] - 1 + dj]]
        u.append(cid[k, a]), v.append(cid[k, b]), box.append(k)
    u, v, box = map(np.concatenate, (u, v, box))
    n_edges = np.bincount(np.r_[u, v], minlength=len(C))[:, None]

    # corners between 2 boxes slide along their common side, those of a single box move freely
    around = np.stack([R[:-1, :-1], R[:-1, 1:], R[1:, :-1], R[1:, 1:]], -1).reshape(-1, 4)
    move = np.sign(around @ np.array([(-1, -1), (-1, 1), (1, -1), (1, 1)]))
    goal = C[np.arange(len(C)) + move @ [nc[1], 1]]
    inward = goal - C
    inward /= np.linalg.norm(inward, axis=1, keepdims=True) + 1e-300
    free = (around.sum(1) == 1) | (reflex & (around.sum(1) == 3))
    slide = (around.sum(1) == 2) & (np.abs(move).sum(1) == 1)
    proj = slide[:, None, None] * inward[:, :, None] * inward[:, None] + free[:, None, None] * np.eye(2)

    # pairs (border edge, point of its box)
    order = np.argsort(lab, kind="stable")
    count = np.bincount(lab, minlength=real.size)
    start = np.cumsum(count) - count
    e = np.repeat(np.arange(len(u)), count[box])
    q = X[order[np.arange(len(e)) - np.repeat(np.cumsum(count[box]) - count[box], count[box]) + start[box[e]]]]

    def det(T):
        return np.linalg.det(T[:, :, 1:] - T[:, :, :1])

    sign = np.sign(det(C[cid][:, simplices]))
    turn = np.sign(np.median(sign[:, 1]))
    new = C.copy()
    for it in range(n_iter):
        E = new[v] - new[u]
        length = np.linalg.norm(E, axis=1, keepdims=True) + 1e-300
        normal = turn * np.c_[-E[:, 1], E[:, 0]] / length
        dC = np.zeros_like(C)
        if it < 0.7 * n_iter:
            np.add.at(dC, u, tension / 2 * E + pull * length * inward[u])
            np.add.at(dC, v, -tension / 2 * E + pull * length * inward[v])

        # farthest point beyond each edge: move the edge back over it
        h = ((q - new[u[e]]) * normal[e]).sum(1)
        o = np.lexsort((h, e))
        last = np.cumsum(count[box]) - 1
        w = q[o[last]]
        h = np.maximum(h[o[last]] + margin * length[:, 0], 0)
        a = np.clip(((w - new[u]) * E).sum(1) / np.maximum(length[:, 0] ** 2, 1e-300), 0, 1)[:, None]
        gu = (1 - a) * np.einsum("nij,nj->ni", proj[u], normal)
        gv = a * np.einsum("nij,nj->ni", proj[v], normal)
        h = h[:, None] / np.maximum((gu ** 2).sum(1) + (gv ** 2).sum(1), 0.05)[:, None]
        np.add.at(dC, u, h * gu)
        np.add.at(dC, v, h * gv)
        new += np.einsum("nij,nj->ni", proj, dC / np.maximum(n_edges, 1))

    t = np.ones(len(C))
    while True:   # shorten the moves that break a box
        T = (C + t[:, None] * (new - C))[cid][:, simplices]
        bad = (det(T) * sign <= 0).any(1)
        bad[lab[_score(T)(X, lab) < -tol]] = True
        cut = np.isin(np.arange(len(C)), cid[bad]) & (t > 0)
        if not cut.any():
            return C + t[:, None] * (new - C)
        t[cut] = np.where(t[cut] > 0.05, t[cut] / 2, 0)
