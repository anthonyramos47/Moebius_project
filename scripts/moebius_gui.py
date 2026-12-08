"""
Interactive Möbius transformation of an optimised sphere mesh.

A Möbius transformation is composed of up to N_INVERSIONS consecutive sphere
inversions x -> o + rho^2 (x - o)/|x - o|^2. In the kayviz panel each
inversion has an on/off box, its centre (x, y, z) and its radius; the
transformed mesh, the inversion spheres and the centres of the transformed
spheres (joined along neighbouring faces) update live. The source run is
shown on the input mesh too: its panels, its sphere centres and, as a colour
on the input mesh, the largest intersection angle of each face. "Apply and fit"
transforms the mesh and the spheres of the chosen source run, uses them as the
initialisation on the transformed mesh and optimises: E_sphere + E_unit, and
with "angle term" on also E_angle at the target angle (paper weights). A
Möbius transformation preserves intersection angles, so the transformed
spheres start with the angles of the source run. It then shows the panels and
exports like the other STriangle scripts.

Units: centres and radii are given relative to the input mesh's bounding box
— centre = box centre + (x, y, z) * diagonal, radius = r * diagonal — and
every inversion acts on the result of the previous ones, in the order listed.

Steps 1-2 can run in the GUI ("Steps 1-2" section): initial spheres — the
discrete central (mean curvature) spheres of a circular quad mesh (paper Sec.
6.1), or spheres of one constant radius set by a slider in edge lengths, all
centres on the normal side — then the optimisation with the target angle on
the input mesh. Its result is the source "computed" (and is exported to
<mesh>/gui_<init>_angle<deg>/). The same target angle is used in step 6.

Other source runs are the folders output/scripts/sqmesh/<mesh>/<run>/ holding
spheres.dat and mesh.obj (e.g. angle0, angle45 from torus_moebius.py). The
result goes to output/scripts/sqmesh/<mesh>/moebius_<run>_<name>/:
sphere_panels.obj, panel_boundaries.obj, spheres.dat, mesh.obj and
moebius.txt (the inversions, input units). "Save input, transformed and
fitted" writes the input sphere mesh, its transform (before any fit) and the
last fit to <mesh>/saved_<name>/input/, .../transformed/ and .../fitted/ in
the same format.

    python scripts/moebius_gui.py
    python scripts/moebius_gui.py --mesh torus_inverted_gui_circular --inversions 3
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))

import kayviz as kv  # noqa: E402
from hanan.geometry.construction import merge_curves  # noqa: E402
from hanan.geometry.io import read_obj  # noqa: E402

import moebius.striangle as stri  # noqa: E402
from moebius.glyphs import panels_from_spheres  # noqa: E402
from moebius.utils.spheres import (  # noqa: E402
    center_radius_from_implicit, implicit_sphere_from_center_radius,
)

BOX = 4.0
# energy weights as the paper's lambdas (w = lambda^2): its values, E_reg off
# (the paper uses lambda_reg = 3.5 with the support structure); sliders, range
LAMBDAS = {"sphere": (1.0, 5.0), "unit": (10.0, 30.0), "angle": (0.1, 1.0),
           "reg": (0.0, 5.0)}
ADAPTIVE_MU = False                                  # adaptive LM damping
INIT_OPTIONS = ["central (mean) spheres", "constant radius"]
PANEL_METHODS = ["bisector", "centres", "circles", "corners"]   # cutting planes (Panels)
PANEL_TRIANGLES = 30
SPHERE_COLORS = [(0.9, 0.3, 0.2), (0.2, 0.5, 0.9), (0.2, 0.7, 0.3),
                 (0.8, 0.6, 0.1), (0.6, 0.3, 0.8)]


# ── input ────────────────────────────────────────────────────────────────────

def read_spheres_dat(path):
    """(centres, radii) from the "s cx cy cz r" rows of a spheres.dat."""
    rows = [line.split() for line in open(path) if line.startswith("s ")]
    S = np.array([[float(x) for x in r[1:5]] for r in rows])
    return S[:, :3], S[:, 3]


def source_runs(mesh_root):
    """Runs under mesh_root with spheres.dat and mesh.obj, Möbius results excluded."""
    if not os.path.isdir(mesh_root):
        return []
    return sorted(d for d in os.listdir(mesh_root)
                  if not d.startswith("moebius_")
                  and os.path.isfile(os.path.join(mesh_root, d, "spheres.dat"))
                  and os.path.isfile(os.path.join(mesh_root, d, "mesh.obj")))


def intersection_angles(A, B, C, f1, f2):
    """Angle (deg, in [0, 90]) at which the spheres f1, f2 meet; nan where
    they do not meet in a real circle."""
    p = np.einsum("ij,ij->i", B[f1], B[f2]) - 2.0 * (A[f2] * C[f1] + A[f1] * C[f2])
    u = np.einsum("ij,ij->i", B, B) - 4.0 * A * C
    c = np.abs(p) / np.sqrt(np.maximum(u[f1] * u[f2], 1e-300))
    ang = np.full(len(c), np.nan)
    ang[c <= 1.0] = np.degrees(np.arccos(c[c <= 1.0]))
    return ang


def circle_tilt(V, F, A, B, u, w, f1, f2):
    """Angle (deg) between the plane of the circle s_f1 ∩ s_f2 (normal c_f2 -
    c_f1) and the bisector plane of f1, f2 (through the edge u w, containing
    n_f1 + n_f2): what E_reg (paper p. 184:8) drives to 0."""
    P = V[F]                                           # Newell: any polygon
    n = np.cross(P, np.roll(P, -1, axis=1)).sum(axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = A[f1, None] * B[f2] - A[f2, None] * B[f1]       # parallel to c_f2 - c_f1
    m = np.cross(V[u] - V[w], n[f1] + n[f2])           # bisector plane normal
    c = np.abs(np.einsum("ij,ij->i", d, m)) / np.maximum(
        np.linalg.norm(d, axis=1) * np.linalg.norm(m, axis=1), 1e-300)
    return np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))


def per_face_max(values, f1, f2, nf):
    out = np.zeros(nf)
    np.maximum.at(out, f1, values)
    np.maximum.at(out, f2, values)
    return out


def uv_sphere(c, r, n_lat=12, n_lon=24):
    """A triangulated sphere for display."""
    th = np.linspace(0, np.pi, n_lat + 1)
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    V = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    F = []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            c_, d = a + n_lon, b + n_lon
            F += [[a, c_, b], [b, c_, d]]
    return c + r * V, np.array(F)


# ── the tool ─────────────────────────────────────────────────────────────────

class MoebiusTool:

    def __init__(self, mesh: str, n_inversions: int):
        self.mesh = mesh
        self.root = os.path.join(str(stri.SQMESH_DIR), mesh)
        self.mesh_dir = next((d for d in (stri.QMESH_DIR, stri.TRIMESH_DIR)
                              if os.path.isfile(os.path.join(str(d), mesh + ".obj"))), None)
        if self.mesh_dir is None:
            raise SystemExit(f"{mesh}.obj not found in {stri.QMESH_DIR} or {stri.TRIMESH_DIR}")
        # "computed": steps 1-2 run in this GUI; the others: exported runs
        self.runs = ["computed"] + source_runs(self.root)
        self.n = n_inversions
        self.state = {"source": "computed", "name": "gui", "iters": 200,
                      "angle_term": True, "alpha": 0.0,
                      "init": INIT_OPTIONS[0], "R_edges": 3.0, "src_iters": 200,
                      "show_input": True, "show_spheres": True, "show_centres": True,
                      "show_source_panels": True, "show_source_centres": True,
                      "show_initial": False, "panel_method": PANEL_METHODS[0]}
        self.state.update({f"lam_{k}": v for k, (v, _) in LAMBDAS.items()})
        self.initial = None
        self.fitted = None                      # (V, F, A, B, C) of the last fit, input units
        self.last_fit = None                    # same, kept for saving, and its run folder
        self.computed = None                    # (V, F, A, B, C, initial) of "computed"
        for i in range(self.n):
            on = i == 0
            self.state.update({f"on{i}": on, f"x{i}": 0.6, f"y{i}": 0.4, f"z{i}": 0.6,
                               f"r{i}": 1.0})
        self.compute_source()

    @staticmethod
    def source_angle(run):
        """The target angle of a run named angle<deg>[_...], else 0."""
        import re
        m = re.match(r"angle(\d+(?:\.\d+)?)", run)
        return float(m.group(1)) if m else 0.0

    def load_source(self, run):
        """An exported run: its mesh.obj and spheres.dat."""
        if run == "computed":
            if self.computed is None:
                self.compute_source()
            else:                               # restore, do not recompute
                self.initial = self.computed[-1]
                self.set_source("computed", *self.computed[:-1])
            return
        d = os.path.join(self.root, run)
        V, F = read_obj(os.path.join(d, "mesh.obj"))
        c, r = read_spheres_dat(os.path.join(d, "spheres.dat"))
        if not np.all(np.isfinite(r)):
            raise SystemExit(f"{run}: spheres.dat holds planes; not supported here")
        self.initial = None
        self.set_source(run, V, F, *implicit_sphere_from_center_radius(c, r))

    def compute_source(self):
        """Steps 1-2 on the input mesh: initial spheres (central/mean spheres,
        or one constant radius) and the optimisation with the target angle."""
        s = self.state
        st = stri.load_trimesh(self.mesh, "gui_source", mesh_dir=self.mesh_dir, box=BOX)
        L = np.median(np.linalg.norm(st.V[st.e_u] - st.V[st.e_w], axis=1))
        if s["init"] == "constant radius":
            stri.init_spheres(st, fit="radius", radius=float(s["R_edges"]) * L)
            tag = f"R{float(s['R_edges']):g}"
        elif st.F.shape[1] == 4:
            stri.init_spheres(st, fit="central")
            tag = "central"
        else:
            print("[moebius] central spheres need quads; using the least-squares fit",
                  flush=True)
            stri.init_spheres(st, fit="paper")
            tag = "lsq"
        stri.setup_optimizer(st, alpha_deg=float(s["alpha"]), **self.weights())
        stri.run_optimizer(st, max_iter=int(s["src_iters"]))
        print()
        stri.report(st, "initial:   ", st.A0, st.B0, st.C0)
        stri.report(st, "optimised: ")
        V = st.V / st.scale + st.offset
        self.initial = stri.unscaled_spheres(st, st.A0, st.B0, st.C0)
        # keep a record like the other runs (not listed as a source until restart)
        st.save_path = os.path.join(self.root, f"gui_{tag}_angle{float(s['alpha']):g}")
        stri.export_results(st, self.state["panel_method"], PANEL_TRIANGLES)
        self.computed = (V, st.F, *stri.unscaled_spheres(st), self.initial)
        self.set_source("computed", *self.computed[:-1])

    def set_source(self, run, V, F, A, B, C):
        """Mesh and source spheres (input units), and what is drawn from them."""
        self.V, self.F = np.asarray(V, float), np.asarray(F, dtype=np.int32)
        self.A, self.B, self.C = A, B, C
        self.last_fit = None                    # a fit belongs to its source
        # neighbouring faces, to join their sphere centres
        u, w, f1, f2, _, _ = stri._edges(self.F)
        self.edges = (u, w, f1, f2)
        self.centre_edges = np.column_stack([f1, f2])
        # the source run on the input mesh: its panels and intersection angles
        self.source_panels = self.panels(self.V, self.F, self.A, self.B, self.C)
        self.source_angles = intersection_angles(self.A, self.B, self.C, f1, f2)
        self.source_face_angle = np.zeros(len(self.F))
        a = np.nan_to_num(self.source_angles, nan=90.0)
        np.maximum.at(self.source_face_angle, f1, a)
        np.maximum.at(self.source_face_angle, f2, a)
        tilt = circle_tilt(self.V, self.F, self.A, self.B, *self.edges)
        self.source_face_tilt = per_face_max(tilt, f1, f2, len(self.F))
        ok = np.isfinite(self.source_angles)
        print(f"[moebius] source {run}: intersection angle mean "
              f"{self.source_angles[ok].mean():.2f}°, max {self.source_angles[ok].max():.2f}°; "
              f"circle vs bisector plane median {np.median(tilt):.2f}°, max {tilt.max():.2f}°",
              flush=True)
        lo, hi = self.V.min(axis=0), self.V.max(axis=0)
        self.ctr, self.diag = 0.5 * (lo + hi), np.linalg.norm(hi - lo)

    def weights(self, angle=True):
        """setup_optimizer weights from the lambda sliders (w = lambda^2)."""
        s = self.state
        w = {f"w_{k}": float(s[f"lam_{k}"]) ** 2 for k in LAMBDAS}
        if not angle:
            w["w_angle"] = 0.0
        return dict(w, adaptive_mu=ADAPTIVE_MU)

    def inversions(self):
        """Enabled (centre, radius), input units, in order."""
        out = []
        for i in range(self.n):
            if self.state[f"on{i}"]:
                o = self.ctr + self.diag * np.array([self.state[f"{a}{i}"] for a in "xyz"])
                out.append((i, o, self.state[f"r{i}"] * self.diag))
        return out

    def transform(self):
        """Mesh and spheres under the composition, and the closest approach of
        the mesh to each inversion centre (in diagonals)."""
        V, A, B, C = self.V, self.A, self.B, self.C
        near = []
        for i, o, rho in self.inversions():
            near.append((i, np.linalg.norm(V - o, axis=1).min() / self.diag))
            V = stri.moebius_inversion(V, o, rho)
            A, B, C = stri.invert_spheres(A, B, C, o, rho)
        return V, (A, B, C), near

    # ── drawing ──────────────────────────────────────────────────────────────

    def show_centres(self, name, A, B, C, color):
        """Sphere centres as points, joined along neighbouring faces; planes
        (no centre) are left out."""
        c, _, plane = center_radius_from_implicit(A, B, C)
        keep = ~plane & np.all(np.isfinite(c), axis=1)
        idx = -np.ones(len(c), dtype=int)
        idx[keep] = np.arange(keep.sum())
        E = idx[self.centre_edges]
        E = E[(E >= 0).all(axis=1)]
        kv.register_point_cloud(f"{name}", c[keep], color=color, radius=0.004 * self.diag)
        kv.register_curve_network(f"{name}: neighbours", c[keep], E, color=color, radius=0)
        if plane.any():
            print(f"[moebius] {name}: {int(plane.sum())} plane(s) without a centre", flush=True)

    def panels(self, V, F, A, B, C):
        """Panels and merged boundary curves with the chosen cutting planes."""
        pV, pF, curves = panels_from_spheres(V, F, A, B, C, method=self.state["panel_method"],
                                             target_triangles=PANEL_TRIANGLES,
                                             return_boundaries=True)
        return (pV, pF, *merge_curves(curves))

    def render(self, panels=None):
        if panels is None:
            self.fitted = None                  # the fitted panels are not redrawn
        kv.clear()
        src = self.state["source"]
        if self.state["show_input"]:
            kv.register_surface_mesh("input mesh", self.V, self.F, color=(0.75, 0.75, 0.75),
                                     show_edges=True, opacity=0.6)
            kv.add_scalar_quantity("input mesh", f"{src}: max intersection angle (deg)",
                                   self.source_face_angle, defined_on="faces",
                                   cmap="inferno", show=False)
            kv.add_scalar_quantity("input mesh", f"{src}: max circle tilt vs bisector (deg)",
                                   self.source_face_tilt, defined_on="faces",
                                   cmap="viridis", show=False)
        if self.state["show_source_panels"]:
            pV, pF, bV, bE = self.source_panels
            kv.register_surface_mesh(f"{src}: panels", pV, pF, color=(0.55, 0.7, 0.9))
            kv.register_curve_network(f"{src}: panel boundaries", bV, bE,
                                      color=(0.1, 0.1, 0.1), radius=0)
        if self.state["show_source_centres"]:
            self.show_centres(f"{src}: sphere centres", self.A, self.B, self.C, (0.1, 0.35, 0.8))
        if self.state["show_initial"] and self.initial is not None:
            Ai, Bi, Ci = self.initial
            pV, pF, bV, bE = self.panels(self.V, self.F, Ai, Bi, Ci)
            kv.register_surface_mesh("initial spheres: panels", pV, pF, color=(0.8, 0.8, 0.8))
            kv.register_curve_network("initial spheres: panel boundaries", bV, bE,
                                      color=(0.1, 0.1, 0.1), radius=0)
            self.show_centres("initial sphere centres", Ai, Bi, Ci, (0.4, 0.4, 0.4))
        V, (A, B, C), near = self.transform()
        kv.register_surface_mesh("transformed mesh", V, self.F, color=(0.95, 0.8, 0.45),
                                 show_edges=True)
        if panels is not None:
            Af, Bf, Cf = panels[-1]
            u, w, f1, f2 = self.edges
            tilt = circle_tilt(V, self.F, Af, Bf, *self.edges)
            kv.add_scalar_quantity("transformed mesh", "fitted: max circle tilt vs bisector (deg)",
                                   per_face_max(tilt, f1, f2, len(self.F)), defined_on="faces",
                                   cmap="viridis", show=False)
            ang = np.nan_to_num(intersection_angles(Af, Bf, Cf, f1, f2), nan=90.0)
            kv.add_scalar_quantity("transformed mesh", "fitted: max intersection angle (deg)",
                                   per_face_max(ang, f1, f2, len(self.F)), defined_on="faces",
                                   cmap="inferno", show=False)
            print(f"[moebius] fitted: circle vs bisector plane median {np.median(tilt):.2f}°, "
                  f"max {tilt.max():.2f}°", flush=True)
        if self.state["show_centres"]:
            self.show_centres("transformed sphere centres", A, B, C, (0.6, 0.02, 0.8))
        if self.state["show_spheres"]:
            for i, o, rho in self.inversions():
                sV, sF = uv_sphere(o, rho)
                kv.register_surface_mesh(f"inversion {i + 1}", sV, sF, opacity=0.25,
                                         color=SPHERE_COLORS[i % len(SPHERE_COLORS)])
                kv.register_point_cloud(f"inversion {i + 1}: centre", o[None],
                                        color=SPHERE_COLORS[i % len(SPHERE_COLORS)],
                                        radius=0.01 * self.diag)
        if panels is not None:
            pV, pF, bV, bE, (Af, Bf, Cf) = panels
            if self.state["show_centres"]:
                self.show_centres("fitted sphere centres", Af, Bf, Cf, (0.1, 0.55, 0.3))
            kv.register_surface_mesh("fitted panels", pV, pF, color=(0.85, 0.75, 0.4))
            kv.register_curve_network("fitted panel boundaries", bV, bE,
                                      color=(0.1, 0.1, 0.1), radius=0)
        for i, d in near:
            if d < 0.05:
                print(f"[moebius] inversion {i + 1}: centre {d:.3f} diagonals from the mesh "
                      "— the image blows up", flush=True)

    # ── apply ────────────────────────────────────────────────────────────────

    def apply_and_fit(self):
        inv = self.inversions()
        if not inv:
            print("[moebius] no inversion enabled", flush=True)
            return
        V, (A, B, C), _ = self.transform()
        run = f"moebius_{self.state['source']}_{self.state['name'] or 'gui'}"
        st = stri.state_from_mesh(self.mesh, V, self.F, run, out_dir=stri.SQMESH_DIR, box=BOX)
        st.A0, st.B0, st.C0 = stri.scaled_spheres(st, A, B, C)
        stri.setup_optimizer(st, alpha_deg=float(self.state["alpha"]),
                             **self.weights(angle=self.state["angle_term"]))
        stri.run_optimizer(st, max_iter=int(self.state["iters"]))
        print()
        stri.report(st, "transformed: ", st.A0, st.B0, st.C0)
        stri.report(st, "fitted:      ")
        stri.export_results(st, self.state["panel_method"], PANEL_TRIANGLES)
        self.write_inversions(st.save_path, inv)
        with open(os.path.join(st.save_path, "moebius.txt"), "a") as fh:
            fh.write("fit: E_sphere + E_unit"
                     + (" + E_reg" if self.state["lam_reg"] else "")
                     + (f" + E_angle (target {self.state['alpha']:g} deg)"
                        if self.state["angle_term"] else ", no angle term")
                     + f", {int(self.state['iters'])} iterations\n")
            fh.write("lambdas (w = lambda^2): " + ", ".join(
                f"{k} {float(self.state[f'lam_{k}']):g}" for k in LAMBDAS) + "\n")
        # draw the fitted panels in the input units
        Vu = st.V / st.scale + st.offset
        Au, Bu, Cu = stri.unscaled_spheres(st)
        self.fitted = (Vu, st.F, Au, Bu, Cu)
        self.last_fit = (self.fitted, st.save_path)
        self.render(panels=(*self.panels(*self.fitted), (Au, Bu, Cu)))

    def write_inversions(self, path, inv):
        with open(os.path.join(path, "moebius.txt"), "w") as fh:
            fh.write(f"source {self.state['source']}\n")
            fh.write("composition of inversions x -> o + rho^2 (x - o)/|x - o|^2, "
                     "in this order, input units\n")
            for i, o, rho in inv:
                fh.write(f"inversion {i + 1}: o {o[0]:.12g} {o[1]:.12g} {o[2]:.12g} "
                         f"rho {rho:.12g}\n")

    def save_input_and_transformed(self):
        """The input sphere mesh (input mesh, source spheres), the transformed
        one (current inversions applied to both, before any fit) and the last
        fit of this source, input units: <mesh>/saved_<name>/input/,
        .../transformed/ and .../fitted/."""
        root = os.path.join(self.root, f"saved_{self.state['name'] or 'gui'}")
        stri.export_sphere_mesh(os.path.join(root, "input"), self.V, self.F,
                                self.A, self.B, self.C, self.state["panel_method"], PANEL_TRIANGLES,
                                name=f"{self.mesh} input ({self.state['source']})")
        inv = self.inversions()
        V, (A, B, C), _ = self.transform()
        path = os.path.join(root, "transformed")
        stri.export_sphere_mesh(path, V, self.F, A, B, C, self.state["panel_method"], PANEL_TRIANGLES,
                                name=f"{self.mesh} transformed ({len(inv)} inversion(s))")
        self.write_inversions(path, inv)
        if self.last_fit is None:
            print("[moebius] no fit yet for this source: fitted/ not written "
                  "(press 'Apply and fit' first)", flush=True)
            return
        (Vf, Ff, Af, Bf, Cf), run_path = self.last_fit
        path = os.path.join(root, "fitted")
        stri.export_sphere_mesh(path, Vf, Ff, Af, Bf, Cf, self.state["panel_method"],
                                PANEL_TRIANGLES, name=f"{self.mesh} fitted")
        # the fit's record: its inversions, energies and weights
        shutil.copyfile(os.path.join(run_path, "moebius.txt"), os.path.join(path, "moebius.txt"))

    # ── panel ────────────────────────────────────────────────────────────────

    def gui(self):
        s = self.state
        redraw = False
        with kv.imgui.header("Weights (paper lambdas, w = lambda^2; used by both optimisations)"):
            for k, (_, hi) in LAMBDAS.items():
                kv.imgui.slider_float(f"lambda {k}", s, f"lam_{k}", 0.0, hi,
                                      0.005 if hi <= 1.0 else 0.05)
            if kv.imgui.button("paper values (E_reg off)"):
                s.update({f"lam_{k}": v for k, (v, _) in LAMBDAS.items()})
            if kv.imgui.button("lambda reg = 3.5 (paper)"):
                s["lam_reg"] = 3.5
        with kv.imgui.header("Steps 1-2: initial spheres and optimisation (input mesh)"):
            kv.imgui.dropdown("initial spheres", s, "init", INIT_OPTIONS)
            kv.imgui.slider_float("constant radius (edge lengths)", s, "R_edges", 0.5, 20.0, 0.1)
            kv.imgui.slider_float("target angle (deg)", s, "alpha", 0.0, 90.0, 1.0)
            kv.imgui.slider_int("iterations (steps 1-2)", s, "src_iters", 10, 1000, 10)
            if kv.imgui.button("Initialise and optimise"):
                s["source"] = "computed"
                self.compute_source()
                redraw = True
        with kv.imgui.header("Source"):
            changed, run = kv.imgui.dropdown("run", s, "source", self.runs)
            if changed:
                if run != "computed":
                    s["alpha"] = self.source_angle(run)
                self.load_source(run)
                redraw = True
        for i in range(self.n):
            with kv.imgui.header(f"Inversion {i + 1}"):
                redraw |= kv.imgui.checkbox(f"on {i + 1}", s, f"on{i}")[0]
                for a in "xyz":
                    redraw |= kv.imgui.slider_float(f"centre {a} {i + 1}", s, f"{a}{i}",
                                                    -2.0, 2.0, 0.01)[0]
                redraw |= kv.imgui.slider_float(f"radius {i + 1}", s, f"r{i}", 0.05, 3.0, 0.01)[0]
        with kv.imgui.header("Panels"):
            changed_panels = kv.imgui.dropdown("cutting planes", s, "panel_method",
                                               PANEL_METHODS)[0]
            if changed_panels:
                self.source_panels = self.panels(self.V, self.F, self.A, self.B, self.C)
                redraw = True                   # with the fitted panels, if any
        with kv.imgui.header("Show"):
            redraw |= kv.imgui.checkbox("input mesh", s, "show_input")[0]
            redraw |= kv.imgui.checkbox("inversion spheres", s, "show_spheres")[0]
            redraw |= kv.imgui.checkbox("sphere centres", s, "show_centres")[0]
            redraw |= kv.imgui.checkbox("source panels (input mesh)", s, "show_source_panels")[0]
            redraw |= kv.imgui.checkbox("source sphere centres (input mesh)", s,
                                        "show_source_centres")[0]
            redraw |= kv.imgui.checkbox("initial spheres (computed source)", s,
                                        "show_initial")[0]
        with kv.imgui.header("Fit"):
            kv.imgui.text_input("result name", s, "name")
            kv.imgui.checkbox("angle term (same target angle)", s, "angle_term")
            kv.imgui.slider_int("iterations", s, "iters", 10, 1000, 10)
            if kv.imgui.button("Apply and fit"):
                self.apply_and_fit()            # draws the scene with the fitted panels
            if kv.imgui.button("Save input, transformed and fitted"):
                self.save_input_and_transformed()
        # no early return above: kayviz builds the panel from the widgets declared
        # in this call, so any widget skipped would vanish from it
        if redraw:
            if self.fitted is not None and changed_panels:
                self.render(panels=(*self.panels(*self.fitted), self.fitted[2:]))
            else:
                self.render()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", default="torus_inverted_gui_circular")
    ap.add_argument("--inversions", type=int, default=3,
                    help="number of inversion slots in the panel (default 3)")
    args = ap.parse_args()
    tool = MoebiusTool(args.mesh, args.inversions)
    kv.init()
    kv.set_user_callback(tool.gui, app_name="moebius", on_load=tool.render)
    kv.show()


if __name__ == "__main__":
    main()
