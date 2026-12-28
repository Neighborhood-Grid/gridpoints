# Gridpoints

[![PyPI](https://img.shields.io/pypi/v/gridpoints?logo=pypi&logoColor=white)](https://pypi.org/project/gridpoints/)
[![GitHub](https://img.shields.io/badge/GitHub-gridpoints-181717?logo=github)](https://github.com/Neighborhood-Grid/gridpoints)

Reorder a raw point cloud given as a **NumPy**, **CuPy** or **PyTorch**  array into a regular multidimensional grid, making neighborhood-based operations as simple as tensor indexing on the grid data structure.

```python
import numpy as np
import gridpoints 
points = np.random.rand((1_000_000,3))
# Fit the grid order:
order = gridpoints.argsort(points, gridshape=(100, 100, 100)) 
# Raw points to the grid:
points_grid = points[order].reshape(100, 100, 100, 3) 
```

## Why ?

Point clouds are usually stored as flat arrays. Finding spatial neighbors therefore requires KD-trees, radius searches or graphs.

Gridpoints takes a different approach: it assigns exactly one point to each cell of a D-dimensional grid, sorted monotonically along every axis.

<p align="center">
  <img src="https://raw.githubusercontent.com/Neighborhood-Grid/gridpoints/main/plots/ballexemple.png">
</p>

Nearby cells then approximately correspond to spatial neighbors:

```python
neighbors[i, j, k] = points_grid[i-R:i+R+1, j-R:j+R+1, k-R:k+R+1]
```

This turns many irregular neighborhood operations into standard grid processing: convolutions, smoothing, interpolation, clustering...

- **Bijective**: no point is lost or duplicated; every cell contains exactly one point.
- **Monotonic**: each grid axis is sorted along its corresponding spatial direction.
- **Tensor-friendly**: the resulting layout works naturally with NumPy, PyTorch and CuPy.
- **Approximate neighborhoods**: exact nearest-neighbor relationships are not guaranteed within a given stencil [i+Di, j+Dj,...], but practical recall is arround ~99% of the nearest neighbor within a window of size R = 5. 

## How does it work?

The algorithm has two main stages:

1. **Initialization**: a KD-tree provides a good initial point-to-cell assignment.
2. **Iterative refinement**: points are repeatedly sorted along axial and diagonal grid directions, improving grid monotonicity and neighborhood quality.

See [Cartesian-Grid-Sort](https://github.com/Neighborhood-Grid/Cartesian-Grid-Sort) for the algorithmic details.

## Installation

```bash
pip install gridpoints
```

## Quickstart

```python
import gridpoints as grid
import numpy as np

A = np.random.rand(1_000_000, 3)

# Point cloud -> grid
order = grid.argsort(A, gridshape=(100, 100, 100))
Bgrid = A[order].reshape(100, 100, 100, 3)

# Equivalently:
# Bgrid = grid.sort(A, (100, 100, 100)).reshape(100, 100, 100, 3)

# Any grid-based operation
Cgrid = apply_something(Bgrid)

# Grid -> original point ordering
Cflat = Cgrid.reshape(1_000_000, -1)
C = Cflat[grid.invert_permutation(order)]

# Switch to GPU
import torch
A = torch.rand(1_000_000, 3, device="cuda")
Bgrid = grid.sort(A, (100, 100, 100)).reshape(100, 100, 100, 3)  # same syntax

# Batch mode (vectorised, speedup x2-5)
A = np.random.rand(64, 1000, 3)
B = grid.sort(A, (10, 10, 10)) #all 64 clouds in parallel
```

## Choosing a gridshape

The product of the dimensions must equal the number of points for bijectivity. Besides that, the selected gridshape should reflect the geometry of the dataset: volumic shapes benefit from regular shapes like `(32, 32, 32)`, thin surfaces from flat shapes  like `(128, 128, 2)`.

## Cycles

Since version 2.0, gridpoints can activate a heuristic based on cycles:
```python
order = gp.argsort(X, gridshape, cycle=True)
```

The heuristic searches for long cycles of the grid that improve the solution,
based on standard tools from optimal transport (the transport map and its Helmholtz
decomposition), following an idea from
[Angenent, Haker and Tannenbaum (2003)](https://doi.org/10.1137/S0036141002410927).
It typically gives a better assignment, but is 2 to 5 times slower than the default sort.

## Padding

When the number of points do not factorize in a natural gridshape (e.g. if it is prime), use `gridpoints.pad` to complete the dataset with fictitious points up to the next factorisation. Gridpoints empty cell mechanism obey following convention:
- `NaN` ->  random positions.
- `+/-Inf` ->  left/right border.

## Tiling

Once sorted, the grid structure will remain noisy at the finest particle resolution (because of density fluctuations). This can motivate the use of an exact partition of space at a coarser level. Code for a box partition method for adaptative tiling is provided in the [tiling](https://github.com/Neighborhood-Grid/gridpoints/blob/main/tiling) folder, still experimental.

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


See the [benchmark](https://github.com/Neighborhood-Grid/gridpoints/blob/main/benchmark) folder for a comparison with `ShufflesNap`, which is the direct alternative of gridpoints in the 2d case.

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

The quickest way to evaluate Gridpoints on your own data is to run the [demo notebook](https://github.com/Neighborhood-Grid/gridpoints/blob/main/demo/notebook.ipynb) on it.

<p align="center">
  <img src="https://raw.githubusercontent.com/Neighborhood-Grid/gridpoints/main/plots/table.gif">
</p>
