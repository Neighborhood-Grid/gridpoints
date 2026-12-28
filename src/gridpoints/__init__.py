"""Monotonic Lagrangian sorting for NumPy, CuPy, and PyTorch arrays.

Quick start:

import gridpoints as gp
import griddemo as demo
import time

D = 2
N = 250_000

X = demo.sample(method="france", size=(N, D))
X = gp.sort(X, gridshape = (500, 500), cycle = True) #cycle = True option since version 2.0 (slower but better)

gp.plot_mesh(X.reshape(500, 500, 2)[::4, ::4]) #requires matplotlib
"""

from .mlg_sort import argsort, sort, invert_permutation
from .padding import pad
from .plot import plot_mesh

__all__ = (
    "argsort",
    "sort",
    "invert_permutation",
    "pad",
    "plot_mesh",
)

__version__ = "2.0"
