The provided notebook compares [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap) and Gridpoints on assigning 2D Gaussian-distributed points (from 1k to 1M points) to an $n \times n$ grid:
- **ShuffleSnap** is slightly more accurate (recall, transport cost) and can optimise the placement of empty cells when padding is needed, but is limited to 2D. Shufflesnap also have a "finition" option to compute and certify the exact optimal assignement.
- **Gridpoints** on CPU (Colab) is approximately 10× faster than ShuffleSnap's default preset (`balanced`) and approximately 5× faster than its `fast` preset. On GPU (Colab T4), both have similar runtimes. In multicore environments, both ShuffleSnap and Gridpoints (using the PyTorch backend) support multithreading.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1smchYGg7wLMQGaIaZ63Q8WTdc13IC9sX)
