# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
mesh_pictures.py -- PyVista pictures (fea_engine.visualization) with matplotlib lettering, shared by the *_meshes.py scripts of the book.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pyvista as pv
import vtk
import matplotlib
import matplotlib.pyplot as plt

from fea_engine import visualization as viz
from fea_engine.mesh import Mesh

# one meaning per colour in all chapters
UPPER, LOWER = "#3fa7dc", "#ffc84a"                                            # upper and lower arm
FIBRE_C, RESIN_C = "#6480ea", "#ffe08a"                                        # fibre, epoxy
PLATE, STEEL, LEVER = "#45c0a5", "#8b93a7", "#b79be0"                          # plate of the joint, tube; clamps, rollers, bolt; lever
RED, LOAD, CRACK = "#e3203a", "#12904a", "#ff8a1f"                             # cracks at the start and bonds; loads; grown crack
PLIES = {0: "#3fa7dc", 45: "#ffc84a", 90: "#f0739a", -45: "#6fcf6a"}
INK, FRAME = "#2b3550", "#d81b9a"                                              # element edges; frame around an enlarged region
SIZES = ["#b58cf5", "#6fb0ff", "#45d3cc", "#a5e874", "#fff06b"]                # small to large elements


class Picture:
    """A PyVista scene that also tells where a point of the model lies in the image."""

    def __init__(self, size=(1800, 900)):
        self.size, self.pl = size, pv.Plotter(off_screen=True, window_size=list(size)); self.pl.set_background("white"); self.pl.enable_anti_aliasing("ssaa")

    def view(self, direction, up=(0, 1, 0), zoom=1.0, focus=None, parallel=True):
        self.pl.camera_position = [tuple(np.asarray(direction, float) * 400), (0, 0, 0), up]
        if parallel:
            self.pl.enable_parallel_projection()
        self.pl.reset_camera()
        if focus is not None:
            d = np.array(self.pl.camera.position) - np.array(self.pl.camera.focal_point); self.pl.camera.focal_point = tuple(focus); self.pl.camera.position = tuple(np.asarray(focus, float) + d)
        self.pl.camera.zoom(zoom)

    def image(self, flat=False):
        for a in self.pl.actors.values():                                        # clear colours: little shading
            if isinstance(a, pv.Actor):
                a.prop.ambient, a.prop.diffuse, a.prop.specular = (1.0, 0.0, 0.0) if flat else (0.62, 0.45, 0.0)
        self.pl.render(); im = self.pl.screenshot(return_img=True); self.scale = im.shape[1] / self.size[0]; return im

    def at(self, p):
        c = vtk.vtkCoordinate(); c.SetCoordinateSystemToWorld(); c.SetValue(*[float(v) for v in p]); x, y = c.GetComputedDoubleDisplayValue(self.pl.renderer)
        return np.array([x, self.size[1] - y]) * self.scale


def show(ax, pic, title=None, flat=False, pad=(20, 20, 20, 20)):
    """Draw the image and cut the white margins, leaving ``pad`` = left, right, top, bottom for the lettering."""
    im = pic.image(flat); used = (im[:, :, :3].min(axis=2) < 250); i, j = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0)); ax.imshow(im, interpolation="lanczos"); ax.axis("off"); ax.set(xlim=(j[0] - pad[0], j[-1] + pad[1]), ylim=(i[-1] + pad[3], i[0] - pad[2]))
    if title:
        ax.set_title(title)
    return im


def measure(ax, pic, p, q, text, shift=(0, 0), color="k"):
    a, b = pic.at(p), pic.at(q)
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", lw=0.9, color=color, shrinkA=0, shrinkB=0)); ax.text(*(0.5 * (a + b) + np.array(shift)), text, ha="center", va="center", fontsize=11, color=color)


def arrow(pic, tip, d, length=9.0, color=LOAD):
    d = np.asarray(d, float); pic.pl.add_mesh(pv.Arrow(start=np.asarray(tip, float) - length * d, direction=d, scale=length, tip_length=0.35, tip_radius=0.13, shaft_radius=0.05), color=color)


def coloured(pic, mesh, values, colours, edges=True):
    """Mesh with one colour per element group (``values`` = index into ``colours``)."""
    viz.plot_field(mesh, np.asarray(values, float), cmap=list(colours), clim=(0, len(colours) - 1), show_edges=edges, edge_color=INK, scalar_bar_title=" ", title=" ",
                   show=False, plotter=pic.pl)
    for name in list(pic.pl.scalar_bars.keys()):
        pic.pl.remove_scalar_bar(name)


def by_size(pic, mesh):
    """Mesh coloured by element size, small (violet) to large (yellow), on a logarithmic scale."""
    q = viz.to_pyvista(mesh).compute_cell_sizes(); s = np.log(np.asarray(q["Volume" if mesh.dim == 3 else "Area"]))
    viz.plot_field(mesh, s, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("size", SIZES), show_edges=True, edge_color=INK, scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl)
    for name in list(pic.pl.scalar_bars.keys()):
        pic.pl.remove_scalar_bar(name)


def flat_view(pic, focus, half):
    """Look at the x-y plane; the picture is ``2 half`` high."""
    pic.view((0, 0, 1)); c = pic.pl.camera; c.focal_point = (focus[0], focus[1], 0.0); c.position = (focus[0], focus[1], 400.0); c.parallel_scale = half


def pointer(ax, pic, p, q, text, color=RED):
    """Text at the model point ``q`` with an arrow to ``p``."""
    ax.annotate(text, pic.at(p), pic.at(q), color=color, fontsize=11.5, ha="center", va="center", arrowprops=dict(arrowstyle="->", color=color, lw=1.4), bbox=dict(fc="w", ec="none", alpha=0.9, pad=1.5))
