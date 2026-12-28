# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
real_scene.py -- shaded scenes for real_materials.py and real_tests.py: metal, rubber, resin and fibre plies with light, outlines and a transparent
background.  Lengths are those of the model; z points upwards.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pyvista as pv
from matplotlib.colors import to_rgb

from mesh_pictures import Picture
from real_figures import clear, mix, photo

LINE = "#1b2430"
LOOK = dict(metal=dict(ambient=0.42, diffuse=0.66, specular=0.35, specular_power=24), matt=dict(ambient=0.50, diffuse=0.60, specular=0.05, specular_power=8),
            shiny=dict(ambient=0.42, diffuse=0.66, specular=0.75, specular_power=38), flat=dict(ambient=1.0, diffuse=0.0, specular=0.0), paper=dict(ambient=0.72, diffuse=0.32, specular=0.0))
CARBON, RESIN, FIBRE, STEEL, ALU, DARK = "#3a424c", "#f0c25a", "#4a6fb5", "#aeb7c1", "#cfd6dd", "#59636f"


class Scene(Picture):
    """Scene in which every body keeps its own look."""
    def image(self, flat=False):
        self.pl.render(); im = self.pl.screenshot(return_img=True); self.scale = im.shape[1] / self.size[0]; return im

    def put(self, m, col=STEEL, look="metal", lines=2.0, angle=35, opacity=1.0, round_=True, line=LINE, **k):
        """Add a body; lines: width of its outline and its sharp edges (0: none)."""
        m = m.extract_surface(algorithm="dataset_surface") if not isinstance(m, pv.PolyData) else m
        if lines:
            e = m.clean().extract_feature_edges(feature_angle=angle, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)
            if e.n_cells:
                self.pl.add_mesh(e, color=line, line_width=lines, lighting=False)
            if opacity > 0.99 and m.n_cells > 12:
                self.pl.add_silhouette(pv.PolyData(m.points, m.faces).triangulate().clean(), color=line, line_width=lines, feature_angle=None)
        self.pl.add_mesh(m, color=col, smooth_shading=round_, split_sharp_edges=round_, feature_angle=angle, opacity=opacity, show_edges=False, **LOOK[look], **k); return m

    def sheet(self, P, tex, look="paper", u=None):
        """Structured surface P (n, m, 3) with a picture on it; the picture runs along the first index."""
        n, m = P.shape[:2]; g = np.arange(n * m).reshape(n, m); f = np.c_[np.full((n - 1) * (m - 1), 4), g[:-1, :-1].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel(), g[:-1, 1:].ravel()]; q = pv.PolyData(P.reshape(-1, 3), f.ravel()); u, v = np.meshgrid(np.linspace(0, 1, n) if u is None else u, np.linspace(0, 1, m), indexing="ij"); q.active_texture_coordinates = np.c_[u.ravel(), v.ravel()].astype(np.float32); self.pl.add_mesh(q, texture=pv.numpy_to_texture(tex), **LOOK[look])

    def line(self, p, col=LINE, width=2.0):
        p = np.asarray(p, float); self.pl.add_mesh(pv.lines_from_points(p), color=col, line_width=width, lighting=False)

    def cord(self, p, r, col, look="matt"):
        """Round cord along the points."""
        self.pl.add_mesh(pv.Spline(np.asarray(p, float), 60).tube(radius=r, n_sides=16), color=col, smooth_shading=True, **LOOK[look])

    def arrow(self, tip, d, length, col, r=0.05):
        d = np.asarray(d, float) / np.linalg.norm(d); tip = np.asarray(tip, float); self.pl.add_mesh(pv.Arrow(start=tip - length * d, direction=d, scale=length, tip_length=0.34, tip_radius=2.6 * r, shaft_radius=r, tip_resolution=40, shaft_resolution=40), color=col, smooth_shading=True, split_sharp_edges=True, **LOOK["matt"])

    def see(self, d, zoom=1.0, up=(0, 0, 1), focus=None, half=None):
        """Parallel view from the direction d; half: half the height of the picture in lengths of the model."""
        self.view(d, up, zoom, focus)
        if half:
            self.pl.camera.parallel_scale = half
        self.pl.renderer.ResetCameraClippingRange()


def box(lo, hi):
    return pv.Box((lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]), quads=True)


def rod(p, d, r, h, n=80):
    """Cylinder that starts at p."""
    d = np.asarray(d, float) / np.linalg.norm(d); return pv.Cylinder(center=np.asarray(p, float) + 0.5 * h * d, direction=d, radius=r, height=h, resolution=n)


def turned(profile, a0=0.0, a1=2 * np.pi, n=121, centre=(0, 0)):
    """Body of revolution about z between two angles; profile: closed outline (r, z)."""
    p = np.asarray(profile, float); t = np.linspace(a0, a1, n); full = abs(a1 - a0 - 2 * np.pi) < 1e-9; k = len(p); X = np.array([[r * np.cos(s) + centre[0], r * np.sin(s) + centre[1], z] for s in t for r, z in p]); f = []
    for i in range(n - 1):
        for j in range(k):
            f.append([4, i * k + j, (i + 1) * k + j, (i + 1) * k + (j + 1) % k, i * k + (j + 1) % k])
    faces = np.array(f).ravel().tolist()
    if not full:
        faces += [k, *range(k)] + [k, *range((n - 1) * k, n * k)]
    return pv.PolyData(X, np.array(faces)).triangulate().clean().compute_normals(auto_orient_normals=True, consistent_normals=True, split_vertices=False)


def prism(xy, z0, z1):
    """Extruded outline."""
    n = len(xy); q = pv.PolyData(np.c_[xy, np.full(n, float(z0))], np.r_[n, np.arange(n)]).triangulate(); return q.extrude((0, 0, z1 - z0), capping=True).compute_normals(auto_orient_normals=True, consistent_normals=True, split_vertices=False)


def hexagon(r, z0, z1, turn=0.0, centre=(0, 0)):
    t = np.radians(np.arange(0, 360, 60)) + turn; return prism(np.c_[centre[0] + r * np.cos(t), centre[1] + r * np.sin(t)], z0, z1)


def thread(r, pitch, z0, z1, n=72, depth=0.6):
    """Surface of a screw thread along z."""
    m = int(8 * (z1 - z0) / pitch) + 1; t = np.linspace(0, 2 * np.pi, n); z = np.linspace(z0, z1, m); T, Z = np.meshgrid(t, z, indexing="ij"); s = np.mod(Z / pitch - T / (2 * np.pi), 1.0); R = r - depth * pitch * np.abs(2 * s - 1); return pv.StructuredGrid(R * np.cos(T), R * np.sin(T), Z).extract_surface(algorithm="dataset_surface")


def socket_screw(s, p, r, h=None, col="#c9d0d7", up=(0, 0, 1)):
    """Head of a screw with hexagon socket on a surface."""
    h = h or 0.9 * r; up = np.asarray(up, float); s.put(rod(p, up, r, h, 48), col, "metal", 1.4); s.pl.add_mesh(pv.Disc(center=np.asarray(p, float) + 1.02 * h * up, inner=0, outer=0.52 * r, normal=up, c_res=6), color="#20262d", **LOOK["flat"])


# ------------------------------------------------------------------------------------------------------------- plies
def fibres(w, h, angle, col, px=26, seed=0, size=0.085):
    """Picture of a ply of w x h lengths; angle: between the fibres and the normal of the surface (90: fibres lie in the surface)."""
    rng = np.random.default_rng(seed); W, H = max(int(w * px), 8), max(int(h * px), 8); base, dark, lite = (np.array(to_rgb(q)) for q in (mix(col, "#ffffff", 0.10), mix(col, "#10151b", 0.52), mix(col, "#ffffff", 0.45))); im = np.ones((H, W, 3)) * base
    if angle > 80:                                              # lines along the ply
        n = int(h / (1.25 * size)); y = (np.arange(H) + 0.5) / px
        for k in range(n):
            c = (k + 0.5 + rng.uniform(-0.25, 0.25)) * h / n; t = (y - c) / (0.5 * size); on = np.abs(t) < 1; im[on] = dark + (lite - dark) * (np.clip(1 - np.abs(t[on] - 0.25) * 1.7, 0, 1) ** 2 * rng.uniform(0.3, 0.8))[:, None, None]
        im *= 1 + 0.05 * np.cumsum(rng.normal(size=W))[None, :, None] / np.sqrt(W)
    else:
        e = 1 / np.cos(np.radians(angle)); a, b = 0.62 * size * e, 0.62 * size; dx, dy = 2.45 * a, 1.8 * size; X, Y = np.meshgrid((np.arange(W) + 0.5) / px, (np.arange(H) + 0.5) / px); m = max(int(round(h / dy)), 1)
        for j in range(m):
            for i in range(-1, int(w / dx) + 2):
                cx, cy = (i + 0.5 * (j % 2)) * dx + rng.uniform(-0.18, 0.18) * a, (j + 0.5) * h / m + rng.uniform(-0.15, 0.15) * b; x0, x1 = int(max((cx - a) * px - 1, 0)), int(min((cx + a) * px + 2, W))
                if x1 <= x0:
                    continue
                y0, y1 = int(max((cy - b) * px - 1, 0)), int(min((cy + b) * px + 2, H)); q = np.hypot((X[y0:y1, x0:x1] - cx) / a, (Y[y0:y1, x0:x1] - cy) / b); al = np.clip((1 - q) * b * px + 0.5, 0, 1)[:, :, None]; im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - al) + dark * al
    return (255 * np.clip(im, 0, 1)).astype(np.uint8)


def slanted(w, h, angle, col, px=26, seed=0, size=0.12):
    """Picture of the top of a ply with fibres under an angle to the first direction."""
    rng = np.random.default_rng(seed); W, H = int(w * px), int(h * px); X, Y = np.meshgrid((np.arange(W) + 0.5) / px, (np.arange(H) + 0.5) / px); t = np.radians(angle); s = (-X * np.sin(t) + Y * np.cos(t)) / size + 1000; k = np.floor(s).astype(int); f = s - k; tone = np.random.default_rng(3 + seed).uniform(0.3, 0.9, 4000)[k % 4000]; dark, lite = np.array(to_rgb(mix(col, "#10151b", 0.38))), np.array(to_rgb(mix(col, "#ffffff", 0.40))); g = np.clip(1 - np.abs(f - 0.42) * 2.1, 0, 1) * tone; im = dark + (lite - dark) * g[:, :, None]; return (255 * np.clip(im + rng.normal(0, 0.006, im.shape), 0, 1)).astype(np.uint8)


def ply(s, lo, hi, depth, angle, col, seed=0, lines=2.0, top=True, ends=(True, True), size=0.16, px=40):
    """Ply between two curves (x, z) in the plane y = 0, drawn backwards over the depth; angle: of the fibres to the direction along the curves."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); mid = 0.5 * (lo + hi); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; L = d[-1]; u = d / L; t = np.linalg.norm(hi - lo, axis=1).max(); at = lambda q, y: np.c_[q[:, 0], np.full(len(q), float(y)), q[:, 1]]
    s.sheet(np.stack([at(lo, 0), at(hi, 0)], 1), fibres(L, t, 90 - abs(angle), col, px, seed, size)[::-1], u=u)
    skin = slanted(L, depth, angle, col, px, seed, size)[::-1]
    if top:
        s.sheet(np.stack([at(hi, 0), at(hi, depth)], 1), skin, u=u)
    s.sheet(np.stack([at(lo, 0), at(lo, depth)], 1), skin, u=u)
    for k, on in zip((0, -1), ends):
        if on:
            s.sheet(np.stack([np.stack([at(lo[k:][:1], y)[0], at(hi[k:][:1], y)[0]]) for y in (0, depth)]), fibres(depth, t, abs(angle), col, px, seed + 7, size)[::-1])
    if lines:
        e = 0.004 * depth; [s.line(at(q, y), width=lines) for q in (lo, hi) for y in (-e, depth)]; [s.line(np.vstack([at(q[k:][:1], -e), at(q[k:][:1], depth)]), width=lines) for q in (lo, hi) for k in (0, -1)]; [s.line(np.vstack([at(lo[k:][:1], y), at(hi[k:][:1], y)]), width=lines) for k in (0, -1) for y in (-e, depth)]


def place(fig, W, H, box_, s, pad=(0, 0, 0, 0), anchor="C", crop=True):
    """Axes at box_ = left, bottom, width, height (inches) with the picture of a scene; returns the axes and the map from the model to them."""
    im = photo(s) if crop else clear(s); o = s.corner if crop else np.zeros(2); a = fig.add_axes([box_[0] / W, box_[1] / H, box_[2] / W, box_[3] / H]); a.imshow(im, interpolation="hanning"); a.set(xlim=(-pad[0], im.shape[1] + pad[1]), ylim=(im.shape[0] + pad[3], -pad[2])); a.axis("off"); a.set_anchor(anchor); return a, lambda p: s.at(p) - o


__all__ = [n for n in dir() if not n.startswith("__")]
