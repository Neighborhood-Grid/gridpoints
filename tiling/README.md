# Box partition

Box partition builds upon gridpoints to split a point cloud into quadrilateral boxes holding roughly the same number of points.

1. Points are sorted on a grid with gridpoints, and one grid point every stride becomes a box corner: a rough quad partition.
2. The quads are then refined so that each point ends up inside its own box.

```python
import numpy as np
from box_partition import box_partition, plot_boxes

X = np.random.default_rng(0).normal(size=(1000, 2))
boxes_geom, boxes_data = box_partition(X, gridshape=(32, 32), stride=4)
plot_boxes(X, boxes_geom, boxes_data)
```


- 2D version, tile partition:
  
![Box partition](box_france.png)

- 2d, with holes:

![Box partition](box_holes.jpg)

- 3D version, shattered for better visualisation:

![Box 3d](box_3d.jpg)
