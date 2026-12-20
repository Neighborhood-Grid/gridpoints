The provided notebook compares ShuffleSnap and Gridpoints on assigning 2D Gaussian-distributed points (from 1k to 1M points) to an $n \times n$ grid:
- **ShuffleSnap** is slightly more accurate and can optimise the placement of empty cells when padding is needed, but is limited to 2D.
- **Gridpoints** is 5–10× faster on a default Google Colab CPU; on GPU, both perform similarly.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1smchYGg7wLMQGaIaZ63Q8WTdc13IC9sX)
[View on GitHub](https://github.com/Neighborhood-Grid/gridpoints/blob/main/benchmark/shufflesnap_and_gridpoints.ipynb)
