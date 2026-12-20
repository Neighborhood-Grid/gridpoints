# Gridpoints

[![PyPI](https://img.shields.io/pypi/v/gridpoints?logo=pypi&logoColor=white)](https://pypi.org/project/gridpoints/)
[![GitHub](https://img.shields.io/badge/GitHub-gridpoints-181717?logo=github)](https://github.com/Neighborhood-Grid/gridpoints)

<p align="center">
  <img src="https://raw.githubusercontent.com/Neighborhood-Grid/CubeNet/main/plots/table(1).gif">
</p>

Reorder an unstructured point cloud into a regular multidimensional grid, making neighborhood-based operations as simple as tensor indexing.

Supports **NumPy**, **PyTorch** and **CuPy**. Sorting one million points takes approximately 10 s on CPU or 0.5 s on GPU.

```python
import gridpoints as grid

order = grid.argsort(points, gridshape=(100, 100, 100))
Pgrid = points[order].reshape(100, 100, 100, 3)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/Neighborhood-Grid/CubeNet/main/plots/ballexemple.png">
</p>

## Why Gridpoints?

Point clouds are usually stored as flat arrays. Finding spatial neighbors therefore requires KD-trees, radius searches or graphs.

Gridpoints takes a different approach: it assigns exactly one point to each cell of a D-dimensional grid, sorted monotonically along every axis.

```python
Pgrid = points[order].reshape(I, J, K, D)
```

Nearby cells then approximately correspond to spatial neighbors:

```python
neighbors = Pgrid[i-R:i+R+1, j-R:j+R+1, k-R:k+R+1]
```

This turns many irregular neighborhood operations into standard grid processing: convolutions, smoothing, interpolation, clustering, and more.

- **Bijective**: no point is lost or duplicated; every cell contains exactly one point.
- **Monotonic**: each grid axis is sorted along its corresponding spatial direction.
- **Tensor-friendly**: the resulting layout works naturally with NumPy, PyTorch and CuPy.
- **Approximate neighborhoods**: exact nearest-neighbor relationships are not guaranteed within a given stencil [i+Di, j+Dj,...], but practical recall is high (~99% of the nearest neighbor within a window of size 5). Exact neighborhood searches can be implemented with [tiling](https://raw.githubusercontent.com/Neighborhood-Grid/gridpoints/main/tiling).

## Quickstart

```python
import gridpoints as grid
import numpy as np

N = 1_000_000
A = np.random.rand(N, 3)

# Point cloud -> grid
order = grid.argsort(A, gridshape=(100, 100, 100))
Bgrid = A[order].reshape(100, 100, 100, 3)

# Any grid-based operation
Cgrid = apply_something(Bgrid)

# Grid -> original point ordering
Cflat = Cgrid.reshape(N, -1)
C = Cflat[grid.invert_permutation(order)]
```

## Installation

```bash
pip install gridpoints
pip install gridpoints[demo]  # optional visualization tools
```

## Choosing a grid

The grid shape should reflect the geometry of your data.

- The product of its dimensions must equal the number of points (padding can remove this constraint).
- The relative dimensions matter more than the exact factorization: `(18, 20, 16)` and `(16, 15, 24)` behave similarly, whereas `(36, 40, 4)` may produce very different results.
- Thin surfaces benefit from flat grids, e.g. `(128, 128, 2)`, rather than cubic grids.

## Neighborhood radius

Grid monotonicity does not guarantee that nearest neighbors occupy adjacent cells.

Empirically, in 2D, a grid radius of `R = 5` captures approximately 99% of nearest neighbors on typical datasets. Sharp features and complex geometries can produce outliers.

For stricter or exact neighborhoods, see the [tiling example](https://github.com/Neighborhood-Grid/gridpoints/blob/main/tiling/README.md).

## Padding

When the number of points does not match the grid volume, use `gridpoints.pad` to add fictitious points.

- `NaN` values are placed at random positions.
- `+Inf` and `-Inf` are placed on grid borders.

This allows arbitrary point counts, including prime numbers, without requiring an exact integer factorization.

## Performance

Sorting one million points on Google Colab:

| Backend          | Time   |
|------------------|--------|
| NumPy (CPU)      | ~10 s  |
| PyTorch (T4 GPU) | ~0.5 s |
| CuPy (T4 GPU)    | ~1 s   |

CuPy's first call takes approximately 10 s due to compilation.

See the [benchmark](https://github.com/Neighborhood-Grid/gridpoints/blob/main/benchmark/README.md) folder for a comparison with `ShufflesNap`, which is the direct alternative of gridpoints in the 2d case.

## How does it work?

The algorithm has two main stages:

1. **Initialization**: a KD-tree provides a good initial point-to-cell assignment.
2. **Iterative refinement**: points are repeatedly sorted along axial and diagonal grid directions, improving grid monotonicity and neighborhood quality.

See [Cartesian-Grid-Sort](https://github.com/Neighborhood-Grid/Cartesian-Grid-Sort) for the algorithmic details.

## Limitations

**Best suited for:**

- 2D and 3D point clouds; dimensions 4–6 are also supported.
- Large datasets where repeated local operations benefit from regular memory layouts.
- Geometries that can be reasonably represented by a regular grid, including disconnected clusters and non-convex shapes.

**Less suited for:**

- High-dimensional data (particularly above ~8D).
- Small point clouds, where KD-trees or direct pairwise computations may be simpler.
- Highly irregular, anti-grid geometries such as spider webs or wind turbines, where a single grid may poorly represent the topology.

## Try it

The quickest way to evaluate Gridpoints on your own data is to run the [demo notebook](https://github.com/Neighborhood-Grid/CubeNet/blob/main/notebook.ipynb) and measure neighborhood recall for your desired radius.
