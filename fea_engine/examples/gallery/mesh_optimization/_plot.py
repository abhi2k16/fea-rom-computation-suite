# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Shared matplotlib helpers for the mesh_optimization gallery."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
from matplotlib.collections import PolyCollection


def plot_tris(ax, mesh, values, cmap="viridis", title="", cbar_label="",
              vmin=None, vmax=None):
    polys = np.asarray(mesh.nodes)[np.asarray(mesh.elements)]
    coll = PolyCollection(
        polys,
        array=np.asarray(values, float),
        cmap=cmap,
        edgecolors="0.35",
        linewidths=0.25,
    )
    if vmin is not None or vmax is not None:
        coll.set_clim(vmin, vmax)
    ax.add_collection(coll)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.tick_params(labelsize=8)
    cbar = ax.figure.colorbar(coll, ax=ax, fraction=0.046, pad=0.04)
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    return coll
