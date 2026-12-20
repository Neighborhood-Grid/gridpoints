# Gridpoints

[![PyPI](https://img.shields.io/pypi/v/gridpoints?logo=pypi&logoColor=white)](https://pypi.org/project/gridpoints/)
[![GitHub](https://img.shields.io/badge/GitHub-gridpoints-181717?logo=github)](https://github.com/Neighborhood-Grid/gridpoints)

Reorder a raw point cloud given as a **NumPy**, **PyTorch** or **CuPy** array into a regular multidimensional grid, making neighborhood-based operations as simple as tensor indexing on the grid data structure.

```python
import gridpoints as gp
import numpy as np

#fit a spatially coherent assignement from the raw point cloud to a regular grid:
order = gp.argsort(points, gridshape=(100, 100, 100)) 
#apply it:
points_grid = points[order].reshape(100, 100, 100, 3)

# Neighbor at grid offset e.g. delta = (1,1,2):
neighbor_grid = points_grid[1:, 1:, 2:]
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
- **Approximate neighborhoods**: exact nearest-neighbor relationships are not guaranteed within a given stencil [i+Di, j+Dj,...], but practical recall is high (~99% of the nearest neighbor within a window of size 5). 

## Installation

```bash
pip install gridpoints
pip install gridpoints[demo]  # optional visualization tools
```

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

## Choosing a grid shape

The grid shape should reflect the geometry of your data.

- The product of its dimensions must equal the number of points (padding can remove this constraint).
- The relative dimensions matter more than the exact factorization: `(18, 20, 16)` and `(16, 15, 24)` behave similarly, whereas `(36, 40, 4)` may produce very different results.
- Thin surfaces benefit from flat grids, e.g. `(128, 128, 2)`, rather than cubic grids.

## Padding

When the number of points does not match the grid volume, use `gridpoints.pad` to add fictitious points.

- `NaN` values are placed at random positions.
- `+Inf` and `-Inf` are placed on grid borders.

This allows arbitrary point counts, including prime numbers, without requiring an exact integer factorization.

## Tiling

Once sorted, the grid structure will remain noisy at the finest resolution due to natural density fluctuations of the point cloud. This, among other potential requirements like the need to certify prunability of a whole region for a strict neighbor search, can motivate the use of an exact partition of space at a coarser level than the particle scale. Code for a box partition method for adaptative tiling is provided in the tiling folder, still experimental.

<p align="center">
  <img src="https://raw.githubusercontent.com/Neighborhood-Grid/gridpoints/main/tiling/box_3d.jpg" width="400">
</p> 

## Performance

Sorting one million points on Google Colabs basic devices:

| Backend          | Time   |
|------------------|--------|
| NumPy (default CPU)      | ~10 s  |
| PyTorch (T4 GPU) | ~0.5 s |
| CuPy (T4 GPU)    | ~1 s   |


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
- Highly irregular shapes where a grid would poorly represent the geometry (poor fits: snowflake, swiss roll, spider web...).

## Try it

The quickest way to evaluate Gridpoints on your own data is to run the [demo notebook](https://github.com/Neighborhood-Grid/CubeNet/blob/main/demo/notebook.ipynb) and measure neighborhood recall for your desired radius.

<p align="center">
  <img src="https://raw.githubusercontent.com/Neighborhood-Grid/CubeNet/main/plots/table.gif">
</p>
