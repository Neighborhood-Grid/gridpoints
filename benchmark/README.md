The provided notebook compares [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap) and Gridpoints on assigning 2D Gaussian-distributed points (from 1k to 1M points) to an $n \times n$ grid:
- **ShuffleSnap** is slightly more accurate (recall, transport cost) and can optimise the placement of empty cells when padding is needed, but is limited to 2D. Shufflesnap also have a "finition" option to compute and certify the exact optimal assignement.
- **Gridpoints** is about 10× faster than ShuffleSnap's default preset (`balanced`) and about 5× faster than its `fast` preset (set `preset="fast"` in `run_ss`), on a default Google Colab CPU runtime (2 vCPUs). On GPU, shufflesnap will be faster (up to 10x faster). Both ShuffleSnap and Gridpoints (using pytorch backend) are multithreadable.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1smchYGg7wLMQGaIaZ63Q8WTdc13IC9sX)
