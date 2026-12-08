"""
Hexagonal sphere meshes (SHex-meshes, Kilian et al. 2023, Sec. 7) in a kayviz
panel.

One sphere per vertex of a triangle mesh from data/trimeshes, tangent to the
surface there (centre v + lam n, radius |lam|). The spheres start small and
equal on one side of the surface and evolve towards the curvature spheres (E_cs) while the node
axes stay within delta of the surface normal (E_ortho) and the mesh of
centres stays fair (E_fair, hanan's Laplacian fairness). The spherical
hexagons are cut out of neighbouring spheres; at the mesh boundary they are
closed by the planes through the boundary edges orthogonal to the surface.

Panel sections
--------------
Mesh       mesh dropdown, Prev / Next, Flip side
           (the default side is the one most smallest curvature radii point
           to), initial radius (x the smallest principal radius), flat radius
Weights    log10 of w_cs, w_ortho, w_fair, w_line (the normal-line coupling
           c = v + lam n), delta, fairness damping, iterations;
           Initialise, Optimise (continues from the current spheres)
Show       mesh (scalars: K, rho, lam/rho, node-axis angle), mesh of centres,
           hex panels and boundaries, node axes, spheres, boundary cut
Save       output/scripts/sh_meshes/<mesh>/<name>/ (moebius.hsmesh.export_hsmesh)
Animation  restarts from the initial spheres with the current settings and
           writes a frame every k iterations to
           output/scripts/sh_meshes/animation/<mesh>/<name>/ (for Blender):
           mesh.obj, panels/, boundaries/, centres/, spheres/, frames.txt

    python scripts/hsmesh_gui.py [--mesh catenoid]
"""

import argparse
import contextlib
import io
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for sub in ("hanan/src", "kayviz/src"):
    sys.path.insert(0, str(ROOT / "Chakana_Geo" / sub))

import kayviz as kv  # noqa: E402
from hanan.geometry.construction import merge_curves  # noqa: E402

import moebius.hsmesh as hs  # noqa: E402

TEST_MESHES = ["catenoid", "yas_input", "dome1_hex_dual"]
MAX_SPHERES = 400          # spheres drawn (every k-th vertex above that)


def mesh_names():
    names = sorted(p.stem for p in Path(hs.TRIMESH_DIR).glob("*.obj"))
    return [n for n in TEST_MESHES if n in names] + [n for n in names if n not in TEST_MESHES]


def uv_sphere(c, r, n_lat=8, n_lon=16):
    th = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    P = [[0, 0, 1]] + [[np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)]
                       for a in th for b in ph] + [[0, 0, -1]]
    P = c + r * np.array(P)
    F = [[0, 1 + (j + 1) % n_lon, 1 + j] for j in range(n_lon)]
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a, b = 1 + i * n_lon + j, 1 + i * n_lon + (j + 1) % n_lon
            F += [[a, b, b + n_lon], [a, b + n_lon, a + n_lon]]
    last = len(P) - 1
    base = 1 + (n_lat - 2) * n_lon
    F += [[last, base + j, base + (j + 1) % n_lon] for j in range(n_lon)]
    return P, np.array(F)


class HSGUI:

    def __init__(self, mesh=None):
        self.names = mesh_names()
        if not self.names:
            raise SystemExit(f"no mesh in {hs.TRIMESH_DIR}")
        self.s = {
            "mesh": mesh if mesh in self.names else self.names[0],
            "init_factor": 0.01, "flat_factor": 1.0,
            "lw_cs": -4.0, "lw_ortho": 0.0, "lw_fair": -1.0, "lw_line": 2.0,
            "delta": 10.0, "fair_damp": 1.0, "fair_damp_iters": 1000, "iters": 100,
            "show_mesh": True, "show_centres": True, "show_panels": True,
            "show_boundaries": True, "show_axes": False, "show_spheres": False,
            "cut_boundary": True, "name": "gui", "frames": 200, "iters_per_frame": 1,
            "step_scale": 0.03,
        }
        self.panels = None
        self.load()

    # ── pipeline ─────────────────────────────────────────────────────────────

    def load(self):
        self.st = hs.load_hsmesh(self.s["mesh"])
        self.side = hs.choose_side(self.st)
        self.initialise()

    def initialise(self):
        st = self.st
        hs.init_spheres(st, side=self.side, init_factor=float(self.s["init_factor"]),
                        r_flat=float(self.s["flat_factor"]) * hs._bbox_diag(st))
        hs.report(st, float(self.s["delta"]), "[hs] initial: ")
        self.update_panels()

    def weights(self):
        s = self.s
        return dict(w_cs=10 ** s["lw_cs"], w_ortho=10 ** s["lw_ortho"],
                    w_fair=10 ** s["lw_fair"], w_line=10 ** s["lw_line"],
                    delta_deg=float(s["delta"]), fair_damp=float(s["fair_damp"]),
                    fair_damp_iters=int(s["fair_damp_iters"]))

    def optimise(self):
        st = self.st
        t = time.time()
        hs.setup_optimizer(st, **self.weights())
        with contextlib.redirect_stdout(io.StringIO()):
            hs.run_optimizer(st, int(self.s["iters"]))
        print(f"[hs] {st.opt.it} iterations in {time.time() - t:.1f}s", flush=True)
        hs.report(st, float(self.s["delta"]), "[hs] optimised: ")
        self.update_panels()

    def update_panels(self):
        pV, pF, curves, n_built, n_failed = hs.hex_panels(
            self.st, cut_boundary=bool(self.s["cut_boundary"]))
        self.panels = (pV, pF, curves)
        if n_built == 0:
            print("[hs] no panels yet: the spheres do not meet their neighbours "
                  "(small initial spheres) - optimise", flush=True)
        elif n_failed:
            print(f"[hs] panels: {n_built} built, {n_failed} vertices without a panel "
                  "(their spheres do not meet all neighbours)", flush=True)

    def save(self):
        st = self.st
        path = os.path.join(str(hs.HSMESH_DIR), st.name, self.s["name"] or "gui")
        params = dict(self.weights(), init_factor=self.s["init_factor"],
                      flat_factor=self.s["flat_factor"],
                      iterations=0 if st.opt is None else st.opt.it,
                      cut_boundary=self.s["cut_boundary"])
        hs.export_hsmesh(st, path, self.panels, params)
        with open(os.path.join(path, "hsmesh.txt"), "a") as fh:
            fh.write(hs.report(st, float(self.s["delta"])) + "\n")

    def record(self):
        st, s = self.st, self.s
        root = os.path.join(str(hs.ANIMATION_DIR), st.name, s["name"] or "gui")
        hs.record_animation(st, root, n_frames=int(s["frames"]),
                            iters_per_frame=int(s["iters_per_frame"]),
                            step_scale=float(s["step_scale"]),
                            cut_boundary=bool(s["cut_boundary"]), **self.weights())
        hs.report(st, float(s["delta"]), "[hs] last frame: ")
        self.update_panels()

    # ── drawing ──────────────────────────────────────────────────────────────

    def render(self):
        st, s = self.st, self.s
        kv.clear()
        c = hs.centres(st)
        ang, _ = hs.node_axis_angles(st)
        if s["show_mesh"]:
            kv.register_surface_mesh("mesh", st.V, st.F, color=(0.8, 0.8, 0.8),
                                     show_edges=True, opacity=0.5)
            kv.add_scalar_quantity("mesh", "K", st.k1 * st.k2, defined_on="vertices", show=False)
            kv.add_scalar_quantity("mesh", "rho (target radius)", st.rho,
                                   defined_on="vertices", show=False)
            kv.add_scalar_quantity("mesh", "lam / rho", st.lam / st.rho,
                                   defined_on="vertices", show=False)
            kv.add_scalar_quantity("mesh", "node axis vs normal (deg)", ang,
                                   defined_on="faces", cmap="inferno", show=False)
        if s["show_centres"]:
            kv.register_surface_mesh("mesh of centres", c, st.F, color=(0.2, 0.7, 0.3),
                                     show_edges=True, opacity=0.6)
            kv.add_scalar_quantity("mesh of centres", "node axis vs normal (deg)", ang,
                                   defined_on="faces", cmap="inferno", show=False)
        pV, pF, curves = self.panels
        if s["show_panels"] and len(pF):
            kv.register_surface_mesh("hex panels", pV, pF, color=(0.55, 0.7, 0.9))
        if s["show_boundaries"] and curves:
            kv.register_curve_network("panel boundaries", *merge_curves(curves),
                                      color=(0.1, 0.1, 0.1), radius=0)
        if s["show_axes"]:
            A, E = hs.node_axes(st)
            kv.register_curve_network("node axes", A, E, color=(0.8, 0.2, 0.1), radius=0)
        if s["show_spheres"]:
            step = max(1, len(st.V) // MAX_SPHERES)
            Vs, Fs, off = [], [], 0
            for i in range(0, len(st.V), step):
                P, F = uv_sphere(c[i], abs(st.lam[i]))
                Vs.append(P); Fs.append(F + off); off += len(P)
            kv.register_surface_mesh(f"spheres (every {step})", np.vstack(Vs), np.vstack(Fs),
                                     color=(0.9, 0.6, 0.3), opacity=0.25)

    # ── panel ────────────────────────────────────────────────────────────────

    def gui(self):
        s = self.s
        redraw = False
        # no early return: kayviz builds the panel from the widgets declared in
        # this call, so a skipped widget would vanish from it
        try:
            with kv.imgui.header("Mesh"):
                changed = kv.imgui.dropdown("mesh", s, "mesh", self.names)[0]
                k = self.names.index(s["mesh"])
                if kv.imgui.button("Prev"):
                    s["mesh"] = self.names[(k - 1) % len(self.names)]
                    changed = True
                if kv.imgui.button("Next"):
                    s["mesh"] = self.names[(k + 1) % len(self.names)]
                    changed = True
                if changed:
                    self.load()
                    redraw = True
                if kv.imgui.button("Flip side"):
                    self.side = -self.side
                    self.initialise()
                    redraw = True
                kv.imgui.slider_float("initial radius (x smallest principal radius)", s,
                                      "init_factor", 0.001, 0.2, 0.001)
                kv.imgui.slider_float("flat above (x bbox diagonal)", s, "flat_factor",
                                      0.1, 10.0, 0.1)
            with kv.imgui.header("Weights and optimisation"):
                kv.imgui.slider_float("log10 w_cs", s, "lw_cs", -8.0, 0.0, 0.1)
                kv.imgui.slider_float("log10 w_ortho", s, "lw_ortho", -3.0, 3.0, 0.1)
                kv.imgui.slider_float("log10 w_fair", s, "lw_fair", -5.0, 1.0, 0.1)
                kv.imgui.slider_float("log10 w_line (c = v + lam n)", s, "lw_line", 0.0, 5.0, 0.1)
                kv.imgui.slider_float("delta (deg)", s, "delta", 1.0, 45.0, 0.5)
                kv.imgui.slider_float("fairness damping (1 = constant)", s, "fair_damp",
                                      0.5, 1.0, 0.01)
                kv.imgui.slider_int("fairness off after (iterations)", s, "fair_damp_iters",
                                    1, 1000, 1)
                kv.imgui.slider_int("iterations", s, "iters", 10, 1000, 10)
                if kv.imgui.button("Initialise"):
                    self.initialise()
                    redraw = True
                if kv.imgui.button("Optimise (from the current spheres)"):
                    self.optimise()
                    redraw = True
            with kv.imgui.header("Show"):
                for key, label in (("show_mesh", "triangle mesh"),
                                   ("show_centres", "mesh of centres"),
                                   ("show_panels", "hex panels"),
                                   ("show_boundaries", "panel boundaries"),
                                   ("show_axes", "node axes"),
                                   ("show_spheres", "spheres")):
                    redraw |= kv.imgui.checkbox(label, s, key)[0]
                if kv.imgui.checkbox("cut boundary panels", s, "cut_boundary")[0]:
                    self.update_panels()
                    redraw = True
            with kv.imgui.header("Save"):
                kv.imgui.text_input("name", s, "name")
                if kv.imgui.button("Save"):
                    self.save()
            with kv.imgui.header("Animation (frames for Blender)"):
                kv.imgui.slider_int("frames", s, "frames", 5, 500, 1)
                kv.imgui.slider_int("iterations per frame", s, "iters_per_frame", 1, 50, 1)
                kv.imgui.slider_float("step scale (slower growth)", s, "step_scale", 0.005, 1.0, 0.005)
                if kv.imgui.button("Record animation (from the initial spheres)"):
                    self.record()
                    redraw = True
            if redraw:
                self.render()
        except Exception:
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", default=None, help="mesh in data/trimeshes to start with")
    args = ap.parse_args()
    app = HSGUI(args.mesh)
    kv.init()
    kv.set_user_callback(app.gui, app_name="hsmesh", on_load=app.render)
    kv.show()


if __name__ == "__main__":
    main()
