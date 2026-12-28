"""
Plot of a 2D grid of points as a mesh. Requires matplotlib.
"""


def plot_mesh(mesh, ax=None, title=None):
    """Draw a grid of 2D points as a mesh: rows in blue, columns in orange, every 4th
    line thicker. Returns the matplotlib axes.

    mesh : numpy array (n, m, 2)
    ax : matplotlib axes, created if None
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    for lines, color in (mesh, "tab:orange"), (mesh.transpose(1, 0, 2), "tab:blue"):
        ax.plot(lines[..., 0], lines[..., 1], color=color, lw=0.3)
        ax.plot(lines[:, ::4, 0], lines[:, ::4, 1], color=color, lw=0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    return ax